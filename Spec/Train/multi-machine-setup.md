# 多机部署与运行操作手册

本文说明如何在**另一台机器**上拉取本仓库、配置环境并跑通当前功能分支上的代码。  
更细的参数表、验收标准与变更说明见：

- [`backbone-ffn-and-calib-reuse-guide.md`](backbone-ffn-and-calib-reuse-guide.md)
- [`commands.md`](commands.md)
- [`../Plan/backbone-full-light-ffn-plan.md`](../Plan/backbone-full-light-ffn-plan.md)

---

## 0. 读之前先记住三件事

1. **PR 未合并前**，完整能力在分支 `plan/backbone-full-light-ffn`，**不要只拉默认 `main` 就当最新**。  
2. **大文件不在 git 里**：检测器 `*.pth`、完整 PPO checkpoint、本地 `Outputs/` 运行垃圾需自备或另拷。  
3. **一律用 `uv run`**，与仓库锁定的 Torch CUDA 版本一致。

| 仓库 | `https://github.com/Tendertale/PMDETR` |
|---|---|
| 功能分支（PR #1） | `plan/backbone-full-light-ffn` |
| PR | https://github.com/Tendertale/PMDETR/pull/1 |
| Python | 3.12.x |
| Torch | 2.6.0 + **CUDA 12.6** wheels（见 `pyproject.toml`） |

---

## 1. 安装前置（新机器）

### 1.1 系统与工具

- Windows / Linux 均可；下列以 **PowerShell** 为例（Linux 把路径改成自己的即可）。
- 已安装 **Git**。
- 已安装 **uv**（[Astral uv](https://github.com/astral-sh/uv)）。
- 跑正式标定 / TierPPO：需要 **NVIDIA GPU** 与可用驱动；仅 FFN 单测/smoke 可用 CPU。

检查：

```powershell
git --version
uv --version
nvidia-smi   # 可选，有 GPU 时
```

### 1.2 可选：SSH 访问 GitHub

```powershell
# 已配置 ssh key 时用 SSH 地址；否则用 HTTPS
```

---

## 2. 获取代码（Git 操作）

### 2.1 首次 clone

```powershell
# SSH
git clone git@github.com:Tendertale/PMDETR.git
cd PMDETR

# 或 HTTPS
# git clone https://github.com/Tendertale/PMDETR.git
# cd PMDETR
```

### 2.2 切换到功能分支（PR 合并前必做）

```powershell
git fetch origin
git checkout plan/backbone-full-light-ffn
git pull origin plan/backbone-full-light-ffn
```

确认提交历史中包含文档与标定包相关提交（示例）：

```powershell
git log -5 --oneline
# 预期可见类似：
# b3533f1 Document Full/Light FFN and calibration-reuse runbook
# 8b9cd4e Add sealed Medium/RTX4070 calibration artifact package ...
# 10077a5 Add Full/Light FFN routing prototype ...
```

### 2.3 若 PR 已合并进 main

```powershell
git checkout main
git pull origin main
```

### 2.4 以后同步更新

```powershell
cd PMDETR
git checkout plan/backbone-full-light-ffn   # 或 main
git pull
uv sync --group dev
```

### 2.5 不要做的事

| 避免 | 原因 |
|---|---|
| 只 `clone` 后停在旧 `main` 就训练 | 可能没有 FFN / artifacts / 本指南 |
| 对 `main` `push --force` | 破坏协作与回滚 |
| 把整份本机 `Outputs/` 盲目 force-add | 大、乱；密封表已在 `artifacts/` |

---

## 3. Python / Torch 环境

在仓库根目录：

```powershell
cd PMDETR
uv sync --group dev
```

验证 CUDA（正式训练/标定需要）：

```powershell
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA required for formal runs'; print('torch', torch.__version__); print('cuda', torch.version.cuda); print('gpu', torch.cuda.get_device_name(0))"
```

预期形态：`2.6.0+cu126` 且 `cuda.is_available() == True`。

仅验证 import（无 GPU 时）：

```powershell
uv run python -c "import torch; print(torch.__version__, 'cuda?', torch.cuda.is_available())"
```

依赖权威来源：根目录 `pyproject.toml`、`uv.lock`。

---

## 4. 本机需要自备的数据与权重

### 4.1 Git 已提供

| 内容 | 路径 |
|---|---|
| Medium 精度 CSV | `标定数据/Medium质量标定.csv` |
| 密封 Latency 全表 | `artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json` |
| 密封 Quality / Catalog / 报告 | `artifacts/calibration/medium_rtx4070_20260724/reuse_run/` |
| 工件说明 | `artifacts/calibration/medium_rtx4070_20260724/README.md` |

### 4.2 需自行准备（不在 git）

| 内容 | 示例路径（按你机器改） | 用途 |
|---|---|---|
| RF-DETR Medium 权重 | `D:\datasets\WEIGHTS\rf-detr-medium.pth` 或 `/data/weights/rf-detr-medium.pth` | Catalog 身份 hash、TierPPO、标定 |
| COCO 2017 | 含 `train2017/`、`val2017/`、`annotations/` | TierPPO / eval / 正式标定 |

**权重哈希**（与密封表一致时才能 join 当前 Medium 包）：

```text
749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8
```

校验示例：

```powershell
uv run python -c "from pathlib import Path; from RLUpdate.catalog.provenance import sha256_file; print(sha256_file(Path(r'D:\datasets\WEIGHTS\rf-detr-medium.pth')))"
```

### 4.3 路径变量建议

在新机器上先设变量，后面命令统一替换：

```powershell
$ROOT = "C:\path\to\PMDETR"          # 仓库根
$DET  = "D:\datasets\WEIGHTS\rf-detr-medium.pth"
$COCO = "D:\datasets\COCO2017"
$CAT  = "$ROOT\artifacts\calibration\medium_rtx4070_20260724\reuse_run\action_catalog.json"
cd $ROOT
```

---

## 5. 分阶段运行命令

### 5.1 最小验证（无权重、无 COCO 也可）

```powershell
uv run pytest tests/backbone/test_ffn_routing.py -q
uv run python scripts/smoke_full_light_ffn.py
```

预期：测试通过；smoke 打印 `[smoke] PASS`。

可选 FFN 流水线（合成数据，`epochs=1`）：

```powershell
uv run python scripts/run_full_light_ffn_pipeline.py --epochs 1
```

结果默认在本地 `Outputs/full_light_ffn/...`（被 gitignore）。

### 5.2 密封表校验（用仓库内 artifacts）

```powershell
uv run python -m RLUpdate.catalog.cli build `
  --quality-table artifacts/calibration/medium_rtx4070_20260724/reuse_run/quality_table.json `
  --latency-table artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json `
  --output Outputs/catalog_rebuild_check.json `
  --overwrite
```

预期：成功写出 Catalog，无 identity/grid 错误。

### 5.3 从 CSV + 延迟表重新导入（需要正确权重 hash）

```powershell
uv run python scripts/import_quality_csv_and_run_catalog_flow.py `
  --quality-csv "标定数据/Medium质量标定.csv" `
  --latency-table "artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json" `
  --detector $DET
```

预期：`Outputs/calib_reuse_run/<时间戳>/`，日志 `[calib-flow] OK`。

### 5.4 TierPPO dry-run（需要权重路径存在；不真训）

```powershell
uv run python -m RLUpdate.train `
  --mode tier_ppo `
  --catalog-json $CAT `
  --model-size medium `
  --base-detector-pth $DET `
  --dataset-dir $COCO `
  --device cuda `
  --epochs 1 `
  --dry-run
```

预期：`"status": "ready"`，hash 与密封表一致。

### 5.5 TierPPO 短训（需要 GPU + 权重 + COCO）

功能回归示例（**非**学术长训）：

```powershell
uv run python -m RLUpdate.train `
  --mode tier_ppo `
  --catalog-json $CAT `
  --model-size medium `
  --base-detector-pth $DET `
  --dataset-dir $COCO `
  --device cuda `
  --epochs 1 `
  --rollout-steps-per-update 8 `
  --ppo-minibatch-size 4 `
  --num-workers 2 `
  --print-freq 1 `
  --output-dir Outputs/tier_ppo_functional_ep1
```

| 参数 | 短跑建议 | 说明 |
|---|---|---|
| `--epochs` | 1 | 轮数 |
| `--rollout-steps-per-update` | 8 | 每轮 rollout 步数（默认量级更大） |
| `--ppo-minibatch-size` | 4 | PPO 更新 batch |
| `--learning-rate` | 默认 3e-4 | 可省略 |
| `--device` | `cuda` | 正式路径 |

预期：`status: completed`；本地生成 router checkpoint（**默认不进 git**）。

---

## 6. 推荐检查清单（新机器“算跑通了”）

- [ ] `git branch` 为 `plan/backbone-full-light-ffn` 或已含功能的 `main`  
- [ ] `uv sync --group dev` 成功  
- [ ] `torch.cuda.is_available()` 为 True（若要训/标定）  
- [ ] `smoke_full_light_ffn.py` → PASS  
- [ ] catalog build / import 无 identity 错误  
- [ ] （可选）TierPPO dry-run `ready`  
- [ ] （可选）TierPPO ep1 `completed`  

详细验收含义见 `backbone-ffn-and-calib-reuse-guide.md` 第 6 节。

---

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| 代码里没有 `ffn_routing` / `artifacts/calibration` | 未 checkout 功能分支或未 `pull` |
| `CUDA not available` | 装驱动；确认 uv 装的是 cu126 的 torch；`uv sync` 后勿用系统 pip 混装 |
| Quality/Latency identity mismatch | 权重文件 hash 与表不一致；换对 `rf-detr-medium.pth` |
| 找不到 COCO | 检查 `dataset-dir` 下是否有 `annotations` 与图像目录 |
| 想只要 main | 等 PR #1 merge，或自行 merge 后再只维护 main |
| 从旧机器迁 Outputs | 密封结果以 `artifacts/calibration/...` 为准；大 pth 单独拷贝 |

---

## 8. 与 Git 回滚的关系（多机也适用）

- 开发机：功能分支 + PR，问题用 **Revert merge**，不对 `main` force-push。  
- 实验机：固定在某一 `git rev-parse HEAD`，结果写本地 `Outputs/`，需要复现时在文档/provenance 里记下 **commit**。  
- 密封标定包在仓内，换机 `pull` 即可对齐表与 Catalog。

---

## 9. 一页复制区（最短路径）

```powershell
git clone git@github.com:Tendertale/PMDETR.git
cd PMDETR
git fetch origin
git checkout plan/backbone-full-light-ffn
git pull origin plan/backbone-full-light-ffn

uv sync --group dev
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

uv run pytest tests/backbone/test_ffn_routing.py -q
uv run python scripts/smoke_full_light_ffn.py

# 下列两项：把路径改成新机器上的权重与 COCO
# $DET = "..."
# $COCO = "..."
# $CAT = "$PWD\artifacts\calibration\medium_rtx4070_20260724\reuse_run\action_catalog.json"
# uv run python -m RLUpdate.train --mode tier_ppo --catalog-json $CAT --model-size medium --base-detector-pth $DET --dataset-dir $COCO --device cuda --epochs 1 --dry-run
```

更全的参数与「做了什么」说明：`Spec/Train/backbone-ffn-and-calib-reuse-guide.md`。
