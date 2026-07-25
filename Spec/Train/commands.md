# PMDETR command reference

Run these commands with `uv`. Full calibration and COCO experiments belong on
the server; local development should run only help, imports and fake-model
smoke tests.

**Full/Light FFN、标定复用流水线、epoch/环境与验收说明**见：

- [`backbone-ffn-and-calib-reuse-guide.md`](backbone-ffn-and-calib-reuse-guide.md)

**在另一台机器上 clone / 切分支 / 配环境 / 最小跑通**见：

- [`multi-machine-setup.md`](multi-machine-setup.md)

正式训练、质量标定和目标设备 Pair 测试必须使用 CUDA。项目的 `uv` 依赖已固定为
官方 PyTorch CUDA 12.6 wheel；同步后先确认 GPU 可见：

```powershell
uv sync --group dev
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
```

## 1. Server QualityTable

```powershell
uv run python -m RLUpdate.src.calibrate_quality --model-size medium --base-detector-pth C:\weights\rf-detr-medium.pth --dataset-dir C:\datasets\coco2017 --batch-size 1 --output-csv C:\artifacts\quality_grid.csv --output-table C:\artifacts\quality_table.json
```

Run once per detector artifact, precision, input resolution and validation
protocol. This is the accuracy source for all target devices.

## 2. Target-device LatencyTable

```powershell
uv run python -m RLUpdate.src.calibrate --model-size medium --base-detector-pth C:\weights\rf-detr-medium.pth --dataset-dir C:\datasets\coco2017 --device cuda --batch-size 1 --output-table C:\artifacts\device_latency_table.json
```

Run once per device/runtime/precision. It times one fixed Pair forward and
records P50/P95/FPS.

## 3. Build ActionCatalog

```powershell
uv run python -m RLUpdate.catalog.cli build --quality-table C:\artifacts\quality_table.json --latency-table C:\artifacts\device_latency_table.json --output C:\artifacts\action_catalog.json
```

## 4. Optional CCM pre-training

```powershell
uv run python -m RLUpdate.train --mode ccm_pretrain --model-size medium --dataset-dir C:\datasets\coco2017 --base-detector-pth C:\weights\rf-detr-medium.pth --device cuda --ccm-epochs 50
```

## 5. FP32 TierPPO

```powershell
uv run python -m RLUpdate.train --mode tier_ppo --model-size medium --catalog-json C:\artifacts\action_catalog.json --dataset-dir C:\datasets\coco2017 --base-detector-pth C:\weights\rf-detr-medium.pth --device cuda --epochs 20
```

Use repeated `--catalog-json` arguments to train across multiple compatible
target-device catalogs. `--dry-run` validates Catalog hashes without loading
the detector or COCO data. `tier_router_training_best.pt` is selected only by
the training reward and must pass deterministic evaluation before it is used as
an experimental result.

## 6. Deterministic evaluation

```powershell
uv run python -m RLUpdate.evaluation.cli --detector C:\weights\rf-detr-medium.pth --router C:\artifacts\tier_router_training_best.pt --catalog C:\artifacts\action_catalog.json --route balanced --dataset-dir C:\datasets\coco2017 --output C:\results\balanced_eval.json --device cuda
```

## 7. Local smoke

```powershell
uv run pytest tests/backbone/test_ffn_routing.py tests/ccm_moe/test_es_moe_block.py tests/ccm_moe/test_es_moe_ccm.py -q
uv run python scripts/smoke_full_light_ffn.py
uv run python scripts/smoke_ccm_sparse_moe.py

uv run pytest tests/catalog tests/calibration tests/policy tests/runtime tests/train tests/evaluation tests/test_calibrate_quality.py tests/test_import_boundaries.py -q
uv run python -m RLUpdate.train --mode tier_ppo --catalog-json C:\artifacts\action_catalog.json --model-size medium --dry-run
```

Linux 服务器的固定实验口径、环境变量、日志目录，以及可复制的 tmux
启动/查看/恢复命令见
[`multi-machine-setup.md`](multi-machine-setup.md#5-linux-服务器实验配置)。

注意：上述 Backbone/CCM Smoke 只证明路由梯度、窗口共享、稀疏调用和数值一致性。
`scripts/run_full_light_ffn_pipeline.py` 仍是随机 tiny 模型；当前 `ccm_moe` 也未接入
正式训练 CLI，因此这些命令不能替代 RF-DETR Medium + COCO val2017 的 AP 和
wall-clock 对照实验。

训练和学术评估不需要量化或部署工件；当前正式口径固定为 FP32。若后续需要打包到
目标设备，再单独验证可选部署层：

```powershell
uv run pytest tests/deployment -q
uv run python -m RLUpdate.deployment.cli --help
```

## 8. 外部 `action_space.json` 的稀疏 Pair 质量测试

当已有的动作空间不是 PMDETR `ActionCatalog`，而是 profile 下的稀疏 `(D,Q)` Pair
列表时，不要伪造 Catalog 或补全 `depth × query` 网格。先生成一次性设置：

```powershell
uv run python scripts/prepare_external_action_space_test.py `
  --action-space D:\datasets\同步数据\action_space.json `
  --detector D:\datasets\WEIGHTS\rf-detr-medium.pth `
  --dataset-dir D:\datasets\COCO2017 `
  --output D:\datasets\同步数据\pmdetr_sparse_pair_settings.json
```

先进行不加载模型的完整性检查；它会校验动作空间和权重哈希、FP32/batch=1 口径以及
全部 Pair 是否落在该模型的 decoder 容量内：

```powershell
uv run python scripts/run_sparse_pair_quality_test.py `
  --settings D:\datasets\同步数据\pmdetr_sparse_pair_settings.json `
  --output-dir D:\datasets\同步数据\pmdetr_sparse_pair_results `
  --dry-run
```

在有 CUDA 的服务器上去掉 `--dry-run` 执行正式 COCO val2017 质量测试。结果会写出
逐 Pair CSV 与一个稀疏 QualityTable；该流程不训练 Router、不构建 Catalog、也不涉及
量化或部署。每个 Pair 完成后，终端会立即打印一行稳定摘要，例如：

```text
[result] external-action-space pair=d3_q256 completed=4/36 ap=0.543 ap50=0.732 ap75=0.588 pair_elapsed=157.0s profiles=strict;balanced
```

若正式任务以后台方式运行且 stdout 被重定向到日志，可在另一个 PowerShell 终端实时查看：

```powershell
Get-Content -LiteralPath D:\datasets\同步数据\pmdetr_sparse_pair_quality_<timestamp>.stdout.log -Tail 40 -Wait
```

该摘要的目的仅是让研究者实时确认精度与完成进度；最终可复现实验数据仍以逐 Pair CSV
和封存后的稀疏 QualityTable 为准。
