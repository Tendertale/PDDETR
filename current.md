# 当前任务

更新：2026-10-31（Asia/Shanghai）。面向代码改进与模型训练智能体的接手摘要。
研究状态依据原文截至 2026-10-29 的记录及本地 Pi 测试报告；本轮未复核远端运行状态。

## 本轮目标与项目状态

- 本轮已完成：精简本文，将详细实验数据、过程记录和历史待办移入[实验与历史归档](实验结果/归档/current_实验与历史记录_20261031.md)。
- 项目目标：保持 RF-DETR 外部接口，通过 Encoder 结构化剪枝降低固定计算量，通过 Decoder 按图选择 `(D,Q)` 降低可变计算量。
- 工作范围以用户当轮要求为准；以下状态和后续方向用于接手，不自动触发训练、部署或历史任务。

| 方向 | 最近可确认状态 | 对后续工作的影响 |
|---|---|---|
| Encoder Pipeline v2 | Stage 1、Stage 2 与各自恢复均已完成正式运行 | 流程跑通，但精度损失仍在、实测延迟未达原目标；LUT 曾出现负延迟预测，不能据其宣称达标 |
| 固定 Decoder 端侧推理 | ONNX 导出、量化修复、v3 打包已有记录；本地已有 Pi 的 full / pipeline_ab 报告 | 以已有 Pi 结果继续分析；旧文“等待首次上 Pi 测试”已过时 |
| Decoder 动态路由 | 已有 `RLUpdate/` 和固定 Pair 执行接口 | 与共享 Encoder + 固定 Pair Decoder ONNX 的接入仍是原记录待续方向 |

## 实现与训练续接要点

- **Encoder 是串行两阶段**：Stage 1 做 MLP 迭代剪枝、稠密化、fc2 岭回归补偿与恢复；Stage 2 从 Stage 1 恢复后的稠密权重出发，做 Attention QK/V 剪枝、O 投影补偿与恢复。QK/V 宽度独立选择，保持 head、hidden size、四个输出及下游接口兼容。
- **剪枝与恢复当前配置**：恢复采用 R3（含 `output_kd`），两阶段各 10 epoch；  batch size 8、梯度累积=3。
配置入口见下表，其他超参数、数据与初始权重路径直接读配置 
- **阶段命名**：
    X1=Stage 1 剪枝/补偿后，X2=Stage 1 恢复后，X3=Stage 2 剪枝/补偿后，X4=最终恢复后； 
- **量化修复**：节点选择/排除必须基于 `quant_pre_process` 后的图，保留量化后节点统计校验。 
    整体ENCODER+DECODER的配置为 PRUNED Encoder(qkv,o) + Projector +rl routed Decoder 组、MinMax；各模型精度表现需分别查报告。
- **结果口径**：通过AP区分完整 val2017 与子集，并统一标度后报告 pp；预测匹配率不等于 AP。LUT 预测、GPU/x86/Pi 实测以及不同 batch、精度和计时边界分别解释。

## 按任务定位代码

以下均为仓库相对路径；从当前任务相关入口读取，不要求通读全仓库。

| 任务 | 入口 |
|---|---|
| 整条 Encoder 流程、配置与断点续接 | `scripts/run_encoder_pipeline.py`；`configs/encoder_pipeline_v2_remote.json` |
| Stage 1 剪枝与恢复 | `scripts/run_encoder_stage1.py`；`src/rfdetr/models/backbone/encoder_iterative.py`、`encoder_scores.py`、`encoder_pruning.py` |
| Stage 2 与预算分配 | `scripts/run_encoder_stage2.py`；`src/rfdetr/models/backbone/encoder_attention_budget.py`、`encoder_budget_allocator.py` |
| 误差诊断与实际延迟 | `scripts/run_encoder_diagnostics.py`、`scripts/measure_encoder_latency.py`；`src/rfdetr/models/backbone/encoder_diagnostics.py` |
| ONNX 导出、量化、评价与 Pi 运行 | `src/rfdetr/deploy/edge_export.py`；`scripts/export_edge_onnx.py`、`scripts/quantize_edge_int8.py`、`scripts/eval_edge_onnx_coco.py`；`deploy/rpi5/` |
| Decoder 路由与训练 | `RLUpdate/catalog/`、`RLUpdate/policy/`、`RLUpdate/train/tier/workflow.py`；`src/rfdetr/models/decoder_execution.py` |
| 训练进度与可选记录 | `src/rfdetr/util/training_progress.py`、`src/rfdetr/util/experiment_tracking.py`；MLflow 按环境配置启用 |

## 按需读取实验与产物

- **历史实验、失效结论的来由与旧执行记录**：[完整归档](实验结果/归档/current_实验与历史记录_20261031.md)。先按日期/标题定位片段，不默认全文加载；其中“当前”“下一步”“待确认”均属历史。
- **Pi 已有结果**：[完整模型对比](实验结果/rpi5_bench_20261029/full/bench_summary.md)、[管道对比](实验结果/rpi5_bench_20261029/pipeline_ab/bench_summary.md)；对应原始数据为各目录下同名 JSON。它们是基准测试记录，不是完整 COCO AP 评价。
- **早期 Encoder 诊断**：[D1–D9 记录](实验结果/Encoder诊断_20261019.md)，仅涉及对应问题时读取。
- **远端产物根目录**：`/home/ardeon/ComputerVision/PMDETR_agent_runs/`。v2 在 `pipeline_v2_20261023/`，查 `pipeline_report.json`、`pipeline_status.json`、`latency_final/latency_report.json` 及 `stage1/`、`stage2/` 权重；端侧在 `edge_rpi5_20261028/`，原记录最新包为 `rpi5_bundle_v3.tar.gz`。
- 需要续训或复测时，再核对实际代码、配置、起点权重与产物；旧 PID、GPU 空闲和磁盘余量不作为实时状态。

## 下一步（按用户当轮目标选择）

1. **Encoder 改进**：从已完成的 v2 产物定位 LUT 预测与实测延迟落差，以及精度损失来源；无需重新搭建已完成的管线。
2. **Pi 推理优化**：基于已有 full / pipeline_ab 结果选定模型、分辨率、精度与执行方式，再开展指定优化。
3. **Decoder 接入**：继续共享 Encoder 引擎与固定 Pair Decoder ONNX 的动态路由接入；实际接口以当前代码为准。

## 后续如何保持精简

- 完成一轮后，只留影响下一轮决策的信息，不连续追加工作流水账。
- 一轮实验后的最终 AP/延迟明细、消融矩阵放在对应实验产物或 `实验结果/`；本文只留结论、适用范围和证据入口。
- 默认上下文使用 `AGENTS.md`、本文和相关代码；上传代码包时省略 `实验结果/`、`outputs/`、`标定数据/`、`Spec/Archive/` 等数据与归档目录。涉及实验分析时，再补充指定报告或数据片段。
 