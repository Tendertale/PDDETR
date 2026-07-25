# Full/Light FFN 与标定复用 — 工作说明与运行指南

状态：与分支 `plan/backbone-full-light-ffn` 同步  
适用：开发机（CUDA）功能验证；全量 COCO 学术结论另按服务器协议执行。

---

## 1. 本次做了什么（变更摘要）

### 1.1 目标

1. **Backbone Full/Light FFN**：在 DINOv2 windowed backbone 的选定层上支持  
   - **Fixed-Light**（固定窄 FFN，无 Router）  
   - **Dynamic Top-1**（Full/Light 真稀疏动态路径）  
   用于后续「轻路径是否加速」与「动态折中」验证（见 `Spec/Plan/backbone-full-light-ffn-plan.md`）。
2. **标定复用**：用已有 **精度 CSV** + **设备 LatencyTable** 密封生成 QualityTable / ActionCatalog，并短跑 TierPPO，验证 **表 → Catalog → 训练** 接缝。
3. **工程规范**：功能分支 + PR；大 `Outputs/` 与 `*.pth` 不进库；密封工件进 `artifacts/calibration/`。

### 1.2 新增 / 修改的主要路径

| 路径 | 作用 |
|---|---|
| `src/rfdetr/models/backbone/ffn_routing.py` | Fixed-Light / Dynamic FFN、P0 微剖析 API |
| `scripts/smoke_full_light_ffn.py` | 无权重 FFN smoke |
| `scripts/run_full_light_ffn_pipeline.py` | P0→P0.5→P1 流水线（合成数据，可设 epochs） |
| `scripts/import_quality_csv_and_run_catalog_flow.py` | 精度 CSV → QualityTable → Catalog |
| `tests/backbone/test_ffn_routing.py` | FFN 单元测试 |
| `RLUpdate/src/ccm_moe/` | 实验性 CCM 侧 ES-MoE（**非** backbone 主路径） |
| `tests/ccm_moe/` | CCM-MoE 单测 |
| `标定数据/Medium质量标定.csv` | Medium 精度网格 CSV |
| `artifacts/calibration/medium_rtx4070_20260724/` | 密封 latency / quality / catalog / 报告 |
| `Spec/Plan/backbone-full-light-ffn-plan.md` | 实验决策树权威计划 |
| `moe_innovation_migration_plan.md` | YOLO-Master MoE 迁移参考（裁剪用） |

### 1.3 明确未做 / 勿过度解读

- 未改 **Decoder** 结构。  
- 未做 **全网格重新测 AP / 延迟**（复用既有标定）。  
- TierPPO **1 epoch + 短 rollout** 仅证明管道，**不是**上线策略。  
- Full/Light FFN 默认在 **tiny 随机 backbone** 上 smoke；真实 `rf-detr-medium.pth` 的 FFN 替换与长训另开实验。

---

## 2. Torch / 训练环境配置（标准化）

### 2.1 版本锁定（以仓库为准）

| 组件 | 要求 |
|---|---|
| Python | `>=3.12,<3.13`（见 `pyproject.toml`） |
| 包管理 | **uv**（推荐） |
| PyTorch | `torch==2.6.0` |
| torchvision | `torchvision==0.21.0` |
| CUDA wheel 源 | 官方 **cu126**（`tool.uv.sources` + `pytorch-cu126` index） |
| 其他关键依赖 | `transformers==4.47.1` 等，见 `pyproject.toml` |
| 开发组 | `pytest`、`pytest-cov`（`dependency-groups.dev`） |

### 2.2 首次环境同步（Windows PowerShell）

在仓库根目录：

```powershell
cd C:\Users\Ardeon\Documents\PMDETR

# 安装/同步依赖（含 dev 测试组）
uv sync --group dev

# 确认 CUDA 可见（正式标定与 TierPPO 需要）
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

预期示例：

```text
2.6.0+cu126 12.6 NVIDIA GeForce RTX ...
```

若 `cuda.is_available()` 为 False：不要跑正式标定/TierPPO；可先跑 CPU 上的 FFN unit/smoke（延迟数字无参考价值）。

### 2.3 本机数据与权重约定（本机实测路径）

| 用途 | 本机路径示例 |
|---|---|
| COCO2017 | `D:\datasets\COCO2017`（含 `train2017` / `val2017` / `annotations`） |
| 检测器权重 | `D:\datasets\WEIGHTS\rf-detr-medium.pth` |
| 精度 CSV | 仓库内 `标定数据/Medium质量标定.csv` |
| 延迟表 | `artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json`  
  或历史 `Outputs/local_rtx4070_medium/latency_full_grid/rtx4070_medium_latency_table.json` |

权重 **不进 git**（`*.pth` ignore）。换机器时请自备同 hash 权重：

`749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8`

### 2.4 运行约定

- 一律用 **`uv run ...`**，避免系统 Python 混用。  
- 正式 Pair 相关：`batch_size=1`，精度 **fp32**。  
- 结果写 `Outputs/`（本地，ignore）或密封拷贝到 `artifacts/calibration/`（可进 git）。

---

## 3. 新代码怎么跑

### 3.1 单元测试

```powershell
# Full/Light FFN
uv run pytest tests/backbone/test_ffn_routing.py -q

# 实验性 CCM-MoE（可选）
uv run pytest tests/ccm_moe -q

# 较广回归（不含长训练）
uv run pytest tests/catalog tests/calibration tests/policy tests/runtime tests/train -q
```

### 3.2 Full/Light FFN — 快速 Smoke（无预训练、无 COCO）

```powershell
uv run python scripts/smoke_full_light_ffn.py
```

**预期：** 打印 `[smoke] PASS`；验证 baseline 前向、Fixed-Light、Dynamic Top-1 稀疏（未选路径 forward 次数为 0）、一步 backward。

### 3.3 Full/Light FFN — 流水线（可设 epoch）

```powershell
# 默认 epochs=1，合成数据，结果写入 Outputs/full_light_ffn/<timestamp>_epN/
uv run python scripts/run_full_light_ffn_pipeline.py --epochs 1

# 自定义
uv run python scripts/run_full_light_ffn_pipeline.py `
  --epochs 1 `
  --steps-per-epoch 8 `
  --batch-size 2 `
  --num-layers 4 `
  --last-n 2 `
  --light-scale 0.5 `
  --lr 1e-3 `
  --warmup 5 `
  --timing-runs 20 `
  --output-dir Outputs/full_light_ffn/manual_ep1
```

| 参数 | 默认 | 含义 |
|---|---|---|
| `--epochs` | 1 | 合成训练轮数 |
| `--steps-per-epoch` | 8 | 每轮 step 数 |
| `--batch-size` | 2 | 合成 batch（仅 tiny 模型训练；部署口径仍为 1） |
| `--num-layers` | 4 | tiny ViT 层数 |
| `--last-n` | 2 | 默认候选层：最后 n 层 FFN |
| `--light-scale` | 0.5 | Light 宽度 = full_mlp_ratio × scale |
| `--lr` | 1e-3 | AdamW 学习率 |
| `--warmup` / `--timing-runs` | 3 / 15 | e2e 计时 |

**产出（每份 run）：** `provenance.json`、`p0_profile.json`、`p05_fixed_light.json`、`p1_dynamic.json`、`summary.md`。

**API 嵌入真实 backbone（代码级）：**

```python
from rfdetr.models.backbone.ffn_routing import (
    apply_fixed_light_ffn,
    apply_dynamic_full_light_ffn,
    default_last_n_layers,
    profile_backbone_ffn,
)

# backbone: WindowedDinov2* / DinoV2 包装均可（可解析 encoder.layer）
S = default_last_n_layers(num_layers, 2)
apply_fixed_light_ffn(backbone, S, light_scale=0.5)
# 或
apply_dynamic_full_light_ffn(backbone, S, light_scale=0.5, router_noise_std=0.0)
```

---

## 4. 全流程运行命令（标定复用 → Catalog → TierPPO）

### 4.1 流程总览

```text
精度 CSV + 延迟 JSON + 检测器权重
  → import 密封 QualityTable
  → join 密封 ActionCatalog
  → (可选) tier_ppo --dry-run
  → (可选) tier_ppo --epochs 1 短训
  → 密封工件可拷贝到 artifacts/calibration/
```

### 4.2 一步导入并建 Catalog（推荐入口）

```powershell
uv run python scripts/import_quality_csv_and_run_catalog_flow.py `
  --quality-csv "标定数据/Medium质量标定.csv" `
  --latency-table "artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json" `
  --detector "D:\datasets\WEIGHTS\rf-detr-medium.pth"
```

默认输出：`Outputs/calib_reuse_run/<UTC时间戳>/`

**预期：**

- `identity_match=true`，`grid_match=true`（1200 pairs）  
- 生成 `quality_table.json`、`action_catalog.json`、`provenance.json`、`summary.md`  
- Catalog 候选数 **&lt; 1200**（Pareto/跳变子集，历史跑约为 307）

### 4.3 仅用 catalog CLI 重建（校验密封表）

```powershell
uv run python -m RLUpdate.catalog.cli build `
  --quality-table artifacts/calibration/medium_rtx4070_20260724/reuse_run/quality_table.json `
  --latency-table artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json `
  --output Outputs/catalog_rebuild_check.json `
  --overwrite
```

### 4.4 TierPPO dry-run（不加载长训练，校验 hash）

```powershell
$cat = "artifacts/calibration/medium_rtx4070_20260724/reuse_run/action_catalog.json"

uv run python -m RLUpdate.train `
  --mode tier_ppo `
  --catalog-json $cat `
  --model-size medium `
  --base-detector-pth "D:\datasets\WEIGHTS\rf-detr-medium.pth" `
  --dataset-dir "D:\datasets\COCO2017" `
  --device cuda `
  --epochs 1 `
  --dry-run
```

**预期 JSON：** `"status": "ready"`，`detector_artifact_hash` 与表一致，`epochs: 1`。

### 4.5 TierPPO 短训（功能回归，非学术结论）

```powershell
$cat = "artifacts/calibration/medium_rtx4070_20260724/reuse_run/action_catalog.json"
$out = "Outputs/tier_ppo_functional_ep1"

uv run python -m RLUpdate.train `
  --mode tier_ppo `
  --catalog-json $cat `
  --model-size medium `
  --base-detector-pth "D:\datasets\WEIGHTS\rf-detr-medium.pth" `
  --dataset-dir "D:\datasets\COCO2017" `
  --device cuda `
  --epochs 1 `
  --rollout-steps-per-update 8 `
  --ppo-minibatch-size 4 `
  --num-workers 2 `
  --print-freq 1 `
  --output-dir $out
```

#### TierPPO / 训练相关参数（本仓库 CLI）

| 参数 | 功能回归示例 | 更长实验可调 | 说明 |
|---|---|---|---|
| `--mode` | `tier_ppo` | 同左 / `ccm_pretrain` | 训练模式 |
| `--epochs` | **1** | 20+ | TierPPO 轮数 |
| `--rollout-steps-per-update` | **8** | 64（默认量级） | 每轮 rollout 步数 |
| `--ppo-minibatch-size` | **4** | 16 | PPO 更新 batch |
| `--learning-rate` | 默认 `3e-4` | 可扫 | 策略学习率 |
| `--ccm-variant` | `baseline` | `token_pool` / `light_conv` / `slim_dilated` | CCM 结构（无 CCM-MoE 时） |
| `--complexity-input-source` | `flatten_token` | `projector_p4` | CCM 输入源 |
| `--device` | `cuda` | `cuda` | 正式路径需 GPU |
| `--seed` | 默认 42 | 多 seed | 可复现 |
| `--num-workers` | 2 | 4+ | DataLoader |
| `--print-freq` | 1 | 10 | 日志频率 |
| `--output-dir` | 自定义 | 自定义 | 运行目录 |
| `--dry-run` | 校验用 | — | 不训练 |

**预期：** `status: completed`；`fallback_count: 0`；`pair_distribution` 落在 Catalog；产物含 `tier_router_training_best.pt`（本地，默认不进 git）。

### 4.6 （可选）CCM 独立预训练

```powershell
uv run python -m RLUpdate.train `
  --mode ccm_pretrain `
  --model-size medium `
  --dataset-dir "D:\datasets\COCO2017" `
  --base-detector-pth "D:\datasets\WEIGHTS\rf-detr-medium.pth" `
  --device cuda `
  --ccm-epochs 1 `
  --ccm-train-batches 50 `
  --ccm-val-batches 10
```

| 参数 | 说明 |
|---|---|
| `--ccm-epochs` | CCM 预训练轮数 |
| `--ccm-batch-size` | 预训练 batch（特征提取侧；与部署 bs=1 不同） |
| `--ccm-learning-rate` / `--ccm-weight-decay` | 优化器 |
| `--ccm-train-batches` / `--ccm-val-batches` | 限制步数做 smoke |

### 4.7 （可选）确定性评估

需已有 RouterArtifact + Catalog：

```powershell
uv run python -m RLUpdate.evaluation.cli `
  --detector "D:\datasets\WEIGHTS\rf-detr-medium.pth" `
  --router "PATH\to\tier_router_training_best.pt" `
  --catalog "artifacts/calibration/medium_rtx4070_20260724/reuse_run/action_catalog.json" `
  --route balanced `
  --dataset-dir "D:\datasets\COCO2017" `
  --output "Outputs/eval_balanced.json" `
  --device cuda
```

---

## 5. 密封标定工件说明

目录：`artifacts/calibration/medium_rtx4070_20260724/`

详见该目录 `README.md`。核心文件：

- `source_latency/rtx4070_medium_latency_table.json`  
- `reuse_run/quality_table.json`  
- `reuse_run/action_catalog.json`  
- `reuse_run/provenance.json` / `summary.md`  

**身份摘要：**

- model: medium · precision: fp32 · resolution: **576** · batch: **1**  
- detector hash: `749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8`

---

## 6. 如何证明「正确运行」（验收清单）

| 检查 | 方法 |
|---|---|
| 表身份一致 | `import_report.json` → `identity_match: true` |
| 网格全等 | `grid_match: true`，两侧 1200 pairs |
| Catalog 可加载 | `load_action_catalog` 无 hash 错误 |
| 三 route × 四 tier | `catalog_report.json` |
| TierPPO 吃对表 | 结果里 `catalog_hashes` / `detector_artifact_hash` 一致 |
| 动作合法 | `fallback_count=0`，pair 在 Catalog 内 |
| 来源可追溯 | `provenance.json` 写明 CSV / latency / 权重路径 |

**可说明：** 标定复用与训练接缝正确。  
**不可单凭短训说明：** AP 提升或端到端加速。

---

## 7. Git 工作流（推荐，已采用）

```text
功能分支 plan/backbone-full-light-ffn
  → push origin
  → PR → main
  → 问题：Revert merge（勿对 main force-push）
```

| 进 git | 不进 git |
|---|---|
| 源码、脚本、测试、Spec | `Outputs/` 原始运行目录 |
| `标定数据/*.csv` | `*.pth` / `*.pt` 大权重与完整 PPO ckpt |
| `artifacts/calibration/**` 密封表与报告 | 本地 `.venv/` |

PR：https://github.com/Tendertale/PMDETR/pull/1

---

## 8. 推荐最小复现序列（复制即用）

```powershell
cd C:\Users\Ardeon\Documents\PMDETR
uv sync --group dev
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"

uv run pytest tests/backbone/test_ffn_routing.py -q
uv run python scripts/smoke_full_light_ffn.py
uv run python scripts/run_full_light_ffn_pipeline.py --epochs 1

uv run python scripts/import_quality_csv_and_run_catalog_flow.py `
  --quality-csv "标定数据/Medium质量标定.csv" `
  --latency-table "artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json" `
  --detector "D:\datasets\WEIGHTS\rf-detr-medium.pth"

# 将上一命令打印的 catalog 路径代入：
uv run python -m RLUpdate.train --mode tier_ppo `
  --catalog-json "PATH\to\action_catalog.json" `
  --model-size medium `
  --base-detector-pth "D:\datasets\WEIGHTS\rf-detr-medium.pth" `
  --dataset-dir "D:\datasets\COCO2017" `
  --device cuda --epochs 1 --rollout-steps-per-update 8 --ppo-minibatch-size 4 --dry-run
```

---

## 9. 相关文档索引

| 文档 | 内容 |
|---|---|
| `Spec/Plan/backbone-full-light-ffn-plan.md` | P0 / P0.5 / P1 决策与验收 |
| `Spec/Train/commands.md` | 通用服务器标定与训练命令 |
| `Spec/Plan/device-catalog-tier-routing-design.md` | Catalog / Tier 设计 |
| `artifacts/calibration/medium_rtx4070_20260724/README.md` | 本包工件说明 |
| `CONTEXT.md` | 术语与不可破边界 |

---

## 10. 变更责任边界（给审阅者）

| 模块 | 状态 |
|---|---|
| Decoder | 未改 |
| Quality/Latency **测量逻辑** | 未改；复用外部结果 |
| Catalog builder | 调用既有逻辑 |
| Backbone FFN 替换 | **新增**可选路径 |
| CCM-MoE | 实验脚手架；非 backbone 主线 |
