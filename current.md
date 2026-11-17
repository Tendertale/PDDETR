# 当前任务

## 已固化阶段成果（2026-11-16）

本轮完成「**Encoder 白化 SVD + Decoder TierPPO 修复 + 树莓派 5 方案 A (`int8_dynamic`) 与 Plan 3+1 核隔离**」全链路验证：

1. **Encoder Stage 2 白化 SVD（`stage2_svd_v2`）**：
   - `rf-detr-medium` 基线（33.69M / enc 22.10M）→ Stage 1 MLP 剪枝恢复（enc 18.50M, `53.2770 AP`）→ Stage 2 QK & V-O 白化 SVD + Ridge 重拟合 + sensitivity-guarded `gamma` 二分（`encoder_compensation.py`、`encoder_attention_budget.py`）。
   - COCO `val2017`（5000 张）：剪枝直测 `X3 = 51.6184 AP`（较旧版硬切片 `41.8376` 提升 `+9.78`），10ep 恢复后 **`X4 = 52.8114 AP`**（较旧版 `51.9830` 提升 `+0.8284`；相对基线 `54.7428` 仅 `-1.9314`）；Encoder 参数量 `16,472,816`（`-25.45%`），总参数 `28.06M`，576 计算量 `25.59 GMACs`（`-26.47%`）。

2. **Decoder `TierPPO` 训练修复（`decoder_v1_20261111`）**：
   - 修复单图 `done=True` 1-step bandit（`RLUpdate/train/tier/workflow.py`）、分段开销惩罚（`RLUpdate/policy/pair_reward.py`）与部署期 `TierInferencePolicy`（`scripts/run_decoder_pipeline.py`，路由开销 `0.7129 → 0.382 ms`）。
   - 消除旧版 `d4_q256` 策略坍缩：4090 上形成有效三档分化（`accuracy`: `0.5158 AP / 6.140 ms`；`balanced`: `0.5153 AP / 6.130 ms`；`latency`: `0.5064 AP / 5.730 ms`）。

3. **边缘部署：方案 A（`int8_dynamic`）+ Plan 3+1 核隔离（Pi 5 实测）**：
   - 固化脚本：`scripts/quantize_edge_int8.py`、`deploy/rpi5/edge_runtime.py`、`deploy/rpi5/bench_rpi.py`、`deploy/rpi5/run_rpi.sh`。
   - 淘汰保留重 MLP 的 `int8_mixed_v3`（61.70 MB / 1661.63 ms）与破坏 NEON 融合且掉点的静态 `int8_full`（49.91 AP / 1623.03 ms）；采用 Encoder 线性层全覆盖动态 INT8（`int8_dynamic`），并绑定 `Core 1,2,3` 执行 ORT（`intra_op=3, spinning=False`）、隔离预留 `Core 0` 给视频采集/前处理/Qt 后端：
     - **`stage2_576_int8_dynamic`**：**34.88 MB**（`-64.6%`）、**391 MB RSS**、COCO `val1000` **52.17 AP**（仅低于 FP32 的 52.37 0.20 AP）、forward **1490.63 ms / `pinned31` 0.6680 FPS**（比 FP32 `1849.90 ms` 快 `1.24×`，2 线程下可达 `1470.39 ms`）；异步流水线 `pinned31` 比共享 4 核 `shared4` 快 **+7.1%**（`1497.40 vs 1605.21 ms`）。
     - **`stage2_384_int8_dynamic`**（576 权重免微调直缩）：**33.77 MB**、**233 MB RSS**、forward **479.62 ms / `pinned31` 2.0337 FPS**、`val1000` `43.73 AP`（延迟已超越 `RF-DETR Nano` FP32 638.16 ms 及混合 INT8 566–608.91 ms）。

---

## GitHub 与并行分支对比状态（2026-11-16）

- **本地 `2Prune-Pi5`（HEAD `e996216`）**：工作区干净，领先 GitHub `origin/2Prune-Pi5`（`4c436d9`）**4 个本地提交**（`98b918f` Encoder、`da2e357` Decoder、`fc19d2e` Deploy、`e996216` Docs），**尚未 `git push`**。
- **本地并行工作树 `feat/t4-rpi5-runtime-verification`（`cc339f7`）**：ViT 三区混合 INT8（`edge_quantize.py`）与方案 A 思路重叠互补；其独有的 **`edge_surgeon.py`（LayerScale Folding / 早退）** 与 **`onnxruntime.transformers.optimizer` Attention 融合** 值得后续借鉴合入。
- **GitHub 非重叠互补分支**：
  - `origin/feat/router-lite`（`909267f`）与 `origin/feat/no-fallback-light-ccm-catalog-baked`（`6bf216b`）：Decoder 路由预烘焙推理快路径（与本分支训练侧修复互补）。
  - `origin/feat/quantized-deployment`（`533f830`）：TensorRT FP16 固定 Pair 运行时与 L1 Schema（可复用于 TensorRT 设备感知 Stage 2）。
  - `codex/router-latency-opt`（`e5d4712`）：`round1_dynamic.py`（无冲突）。

---

## 下一步进度规划（Next Steps）

1. **【主线 A】启动「设备感知 Stage 2 改造」（Device-Aware Stage 2）**：
   - 将当前依赖 4090 GPU Batch LUT 的预算分配器改造为面向目标端（**ONNX Runtime ARM CPU / TensorRT / PyTorch `.pth`**）的统一延迟标定器；
   - 拓展剪枝粒度与约束：纳入硬件友好通道对齐（8/16 倍数）、MLP 二次裁剪及 Window/Global Attention 与整头剪枝协同；复用本轮验证稳定的 **QK & V-O 白化 SVD + Ridge 重拟合** 作为零微调保精度底座；
   - 预估周期：代码改造与验证 `1.5~2.5 天`，目标设备 LUT 采集 `20~45 分钟`，4090 10ep 恢复 `~12 小时`。
2. **【主线 B】启动「384 / 448 端侧高帧率微调分支」**：
   - 基于 `stage2_svd_v2` 权重开展 **384×384 / 448×448** 端侧蒸馏恢复微调，并酌情合入 `cc339f7` 的 LayerScale Folding 与 Attention 算子融合，冲击树莓派 5 **稳定 ≥ 2.0 FPS（~480 ms）且 ~50 AP**（全面超越 RF-DETR Nano）。

---

## 按需读取实验与产物

- **完整综合报告**：`outputs/PMDETR_实验结果与对比汇总报告_20261116.docx`（及对应 Google Docs 在线报告）。
- **历史实验、失效结论的来由与旧执行记录**：[完整归档](实验结果/归档/current_实验与历史记录_20261031.md)。先按日期/标题定位片段，不默认全文加载；
- **SSH 服务器目录（4090）**：`/home/ardeon/ComputerVision/PMDETR_agent_runs/`：
  - 本轮 Encoder：`pipeline_v2_20261111/stage2_svd_v2/`（`status.json`、`stage2_summary` 等）；
  - 本轮 Decoder：`decoder_v1_20261111/selection_report.json`；
  - 边缘 ONNX 与 Pi 5 实测：`edge_rpi5_20261116/` 与 `rpi5:/home/ubuntu/rpi5_bench_20261116/bench_out_plan31/`（`full/`、`sweep/`、`pipeline_ab/`）；
  - 历史对照：`pipeline_v2_20261023/`、`实验结果/rpi5_bench_20261029/`。
- 需要续训或复测时，再核对实际代码、配置、起点权重与产物；旧 PID、GPU 空闲和磁盘余量不作为实时状态。

## 后续如何保持精简

- 完成一轮后，只留影响下一轮决策的信息，不连续追加工作流水账。
- 一轮实验后的最终 AP/延迟明细、消融矩阵放在对应实验产物或 `实验结果/`；本文只留结论、适用范围和证据入口。
- 默认上下文使用 `AGENTS.md`、本文和相关代码；上传代码包时省略 `实验结果/`、`outputs/`、`标定数据/`、`Spec/Archive/` 等数据与归档目录。涉及实验分析时，再补充指定报告或数据片段。
