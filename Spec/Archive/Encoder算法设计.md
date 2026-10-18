# Encoder 剪枝：两阶段设计

更新：2026-10-14（Asia/Shanghai）。状态：**第一阶段已实现并于 20261014 运行**（结果见 [current.md](../../current.md) 与两份结果报告）；教师恢复之后的**第二阶段 QK/V 剪枝待实现**。后续改进依据见 [Stage1改进指令](../Project/Stage1改进指令_20261014.md)。

## 1. 运行顺序与边界

1. 从完整 RF-DETR Medium 权重加载 DINOv2 Small 学生；同一权重的未剪模型作教师。
2. **第一阶段只剪 MLP**：训练中逐 optimizer step 累计 MLP 通道任务评分，按窗口更新 EMA，周期性删除 EMA 最低分的合法组（mask）；到达 LUT 预测延迟目标，或预算 / 最小宽度 / 轮数 / 步数上限时停止。
3. 在阶段边界按保留索引一次性物理裁切为稠密小模型，核对四输出并统计参数；稠密化后的实测延迟不决定是否进入后续步骤。
4. 用教师四输出特征 + 检测损失蒸馏恢复（固定结构）。
5. **第二阶段只剪成对 QK 与独立 V**（待实现）：恢复后用任务敏感度分配剩余预算，SNP 评分决定索引，物理裁切后再做一次固定结构恢复。

固定各层 head 数与原始 head 索引；保留 hidden size、tokens、四输出、Projector 和原始 Decoder 结构。第一阶段不裁 Attention，第二阶段不再裁 MLP。训练更新 Encoder（含 Attention 的 QK/V、embedding、norm），Projector / Decoder / 检测头参数冻结，但前向保留对 Encoder 的梯度。

方法来源：NViT（Hessian 推导的一阶重要性、训练中周期剪枝、教师监督）与 SNP（QK 注意力保持评分、V 余弦冗余）。本项目是适配而非完整复现；来源链接与本地差异见[归档的方法参考](../Archive/剪枝方法参考.md)。

## 2. 预算与停止

- `P0` 为原始 Encoder 参数数（22,097,664）。总删除预算 `B_P = round(P0 * target_param_reduction_ratio)`；其中一部分预留给 Attention（`attention_reserve_fraction_of_deletion_budget`），其余为第一阶段 MLP 额度。预算分母是原始 Encoder 参数量。
- 延迟目标为 `target_latency_ratio`（相对 `baseline_latency_mean_ms`，口径记录在 `baseline_context`）。LUT 在目标设备上按精确宽度点测各层 MLP 前向延迟，不插值外推：`T_current = T0 + Σ_i [LUT_i(width_i) - LUT_i(original_width)]`。
- LUT 预测只用于剪枝期停止判断，输出标 `DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT`；最终延迟另行实测，两者各用自己的基线，不交叉相除。
- `alpha/beta` 目前只用于记录归一化设计代价 `α·T/T0 + β·P/P0`，**不参与删除决策**。删除顺序只按 EMA 评分。
- 停止原因：目标达到；`TARGET_UNREACHABLE_*`（预算、最小宽度、无合法动作、轮数 / 步数上限）。不放宽最小宽度或预算。
- 阶段 1 稠密化后：`D_M = P0 - P1`，`B_remaining = B_P - D_M`，同时记录 `D_M/P0` 与 `D_M/B_P`。第二阶段只消费剩余量。

## 3. 第一阶段：训练中评分与删除

- **MLP unit**：`fc1` 一行及 bias + `fc2` 对应一列；D=384 时删一个 unit 减 `384+1+384=769` 参数。一组 16 通道成本 12,304。
- **评分**（`nvit_mlp_squared_weight_gradient`）：每个样本 `d_i = Σ fc1.weight[i]·grad[i] + fc1.bias[i]·grad_bias[i]`，评分 `d_i²`；先对样本平方再平均，不先求和再平方。组评分为成员 EMA 之和。
- **EMA**：每个 `score_window_steps` 窗口得窗口均值，首窗直接初始化，之后 `E = m·E + (1-m)·窗口均值`（`score_ema_decay`）。删除后只清窗口累计，保留存活通道 EMA。
- **删除**：每个窗口末，对合法组（受 `granularity_mlp`、`min_mlp_width`、预算与预留约束）按 EMA 从低到高选 `max_groups_per_round` 组。实际发生删除才算一轮剪枝；训练步数、评分窗口与剪枝轮数分别记录。
- **每步顺序**：前向（检测损失 + 教师特征损失）→ backward → 读取未裁剪梯度累计评分 → clip → optimizer.step → 重新施加 mask。mask 同时作用于权重、梯度和 AdamW 动量，按结构索引而非数值零判断。
- **稠密化**：调用 `prune_encoder` 一次生成小矩阵，保存实际宽度与原始保留索引；之后重建优化器。

## 4. 教师蒸馏

教师固定、eval、no_grad；学生为稠密小模型。特征损失为四个 Encoder 输出的相对 MSE：`mean_j ‖F_s,j - F_t,j‖² / (‖F_t,j‖² + eps)`，总损失 `L_det + λ·L_feature`（λ=1，剪枝期与恢复期均使用）。同一增强图像、同分辨率与 tap 顺序，教师输出 detach。不做分类 logit 蒸馏（sigmoid 分类 + query 集合，需匹配后才可用）。当前沿用 `model.eval/criterion.eval`，Encoder 仍执行 backward 与 optimizer.step。

## 5. 第二阶段设计（待实现）

| 类型 | unit | 分组动作 | 成本 |
|---|---|---|---:|
| QK | Q/K 同索引行及 bias | 六个 head 各删 4 对 | 18,480 |
| V | V 行/bias 与 O 对应列 | 六个 head 各删 4 个 | 18,456 |

- **QK 评分**：Q/K hook 采集激活，按 head 计算 `A=QK^T` 主奇异方向，求通道对与方向的绝对余弦相关性；低分先删。当前是数值非零秩，**VBMF 选秩未实现**。采集不使用 `output_attentions`，使用 eval 模式。
- **V 评分**（`snp_value_scores`）：同层各 head V 权重行归一化，`Σ(1-|cos|)`，低分冗余高；每 head 等数量删除并裁 O 对应列。
- **预算分配**：恢复后用 `L_det` 重新采 QK/V 任务敏感度，SNP 给索引；两类分数不直接相加或混排，只生成一个剩余预算计划，一次真实物理裁切（更新 `qk_head_size`、`value_head_size`、V/O 形状及 `1/sqrt(qk_head_size)` 缩放）。裁切后固定结构再恢复，不再剪枝。

## 6. 实际运行配置

以 [encoder_stage1_remote_10ep.json](../../configs/encoder_stage1_remote_10ep.json) 为准；模板为 [encoder_stage1.example.json](../../configs/encoder_stage1.example.json)。命令：`python scripts/run_encoder_stage1.py --config <配置.json>`，`action` 取 `profile-lut / prune / densify / evaluate-before / distill / evaluate-after / run-all`。

| 项 | 20261014 实际值 |
|---|---|
| 目标 | latency ratio 0.75；总删参 20%，Attention 预留 25% |
| 剪枝 | MLP only；粒度 16；每轮 1 组；最小宽度 1152；窗口 100 步；EMA 0.9；score 为 `nvit_mlp_squared_weight_gradient` |
| 剪枝期训练 | batch 1，累积 1，AdamW lr 1.5e-5，layer_decay 0.8，component_decay 0.7，常数 lr，student eval |
| 恢复 | 10 epoch，batch 1，累积 4，cosine，λ=1 |
| 评价 | 完整 val2017 5,000 图，COCO AP |

## 7. 代码职责

| 文件 | 职责 |
|---|---|
| [encoder_scores.py](../../src/rfdetr/models/backbone/encoder_scores.py) | NViT MLP 评分、SNP QK/V 评分 |
| [encoder_iterative.py](../../src/rfdetr/models/backbone/encoder_iterative.py) | LUT 预测、预算、窗口 EMA、分组选择、mask、停止状态 |
| [encoder_pruning.py](../../src/rfdetr/models/backbone/encoder_pruning.py) | 物理裁切、阶段 1 稠密重建、checkpoint 保存 / strict 重载 |
| [run_encoder_stage1.py](../../scripts/run_encoder_stage1.py) | 统一入口：LUT、剪枝、稠密化、蒸馏、AP 评价、`run-all` |
| [check_encoder_stage1.py](../../scripts/check_encoder_stage1.py) | 配置与状态原语检查 |

待实现：`distill_encoder`（第二阶段前恢复入口）、`build_snp_actions`、`allocate_remaining_param_budget`、VBMF 选秩。

## 8. 已知结论（20261014 运行，详见 [Stage1改进指令](../Project/Stage1改进指令_20261014.md) §1）

- 只裁 MLP 时 MACs 最多约减 13.4%（估算）；LUT 设计预测比例 0.922，实测 Encoder 比例 0.946。0.75 目标在当前边界下事先不可达，运行前未检查（M1）。
- 每次删除前仅用 batch 1 × 100 步（100 张图），远小于 NViT 每次约 51,200 张；剪枝后立即掉 5.20 pp（M2）。
- 当前评分用的是 fc1 行的 `w·g`，不是“删除通道”的精确一阶项；fc2 列 `Σ w·g` 才是（M3）。
- 恢复配方与官方差距大：lr 1.5e-5（官方 1.5e-4）、student eval 使 group_detr 退化为 1、有效 batch 4；`num_layers=13` 时第 0 层系数为 0.8^13 × 0.7²（M4）。
- 12 层中 9 层停在 1152，结果接近均匀裁剪；没有对照组，评分是否有效无法归因（M6）。
- 官方 RF-DETR-S 为 53.0 AP / T4 FP16 3.5 ms，Medium 为 54.7 AP / 4.4 ms（官方数字，口径与本项目不同）；本项目尚未同口径比较（M7）。
- 新配置须显式填写 `budget.allow_infeasible_target`（WP1 实现后）。
