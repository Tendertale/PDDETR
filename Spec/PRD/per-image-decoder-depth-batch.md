# PRD: Batch 推理支持 Per-Image Decoder Depth

## Problem Statement

当前 `LWDetr` 的 decoder 深度选择在 batch 推理时对所有图像取最大值：

```python
# lwdetr.py:250
run_layers = int(executed_layers.max().item())
```

这意味着 batch 内只要有一张复杂图像需要 depth=3，所有图像都跑 3 层 decoder。Stage A 训练的 per-image depth 策略在 batch>1 的推理场景下**无法产生实际延迟收益**——浅层图像被迫跑深层计算。

### 影响范围

- **训练/验证期间不影响**：PPO rollout 和 COCO eval 均使用 batch_size=1，每张图像独立处理
- **部署推理期间影响**：batch_size>1 时，per-image depth 选择被 batch max 覆盖，延迟收益消失
- **ONNX 导出不受影响**：`forward_export` 路径不使用 RL agent，固定跑全部 decoder 层

### 量化影响

以 Stage A 20 epochs 收敛结果为例：mean_executed_layers=1.38，depth 分布在 {1,2,3} 上。当前 batch max 策略下，实际执行的层数是 E[max(depth_1, ..., depth_B)]，该期望随 batch_size 增大向 3 靠拢。以 batch_size=4 为例，假设 depth 独立同分布，E[max(depth)] ≈ 2.5-3.0（取决于分布形状），即平均每张图多跑约 1.1-1.6 个 decoder 层。3 / 1.38 ≈ 2.17x 仅是 decoder 层计算量的上界近似，不是端到端 latency 提升——backbone、encoder、proposal/topk、detection head 和分组开销均不随 decoder depth 缩放。

### Paper 指标影响

若 paper 核心指标包含 batch 推理延迟 / 吞吐 / speed-accuracy tradeoff，**必须完成本 PRD**。不做 dispatch 时，三个核心指标均无法真实反映 per-image depth 策略的收益：

| 指标 | 不做 dispatch | 做 dispatch |
|------|-------------|-----------|
| batch latency | 被 batch max 拉高，浅层图白跑深层 | 真实反映 per-image decoder 节省 |
| throughput | 接近 baseline（每次均跑满全部层） | 分组后总 decoder 计算量下降 |
| speed-accuracy curve | 曲线右移（实际慢于纸面声称） | 曲线可信，与 per-image 策略对齐 |

唯一例外：若 paper 仅报告 batch_size=1 的延迟（回避 batch 推理场景），可暂不做。但 reviewer 大概率会要求补充 batch throughput 数据，届时仍需实现。

## Solution

在 batch 推理时，将图像按 RL controller 分配的 depth 分组，每组独立调用 decoder（使用对应层数），输出按原始 batch 顺序拼接。

### 核心思路

```
batch [img_a(d=1), img_b(d=3), img_c(d=1), img_d(d=2)]

  ┌── Group d=1: [img_a, img_c] → transformer(run_layers=1) → outputs for idx 0,2
  ├── Group d=2: [img_d]        → transformer(run_layers=2) → output  for idx 3
  └── Group d=3: [img_b]        → transformer(run_layers=3) → output  for idx 1

  → 按原始 batch 顺序拼接: [out_a, out_b, out_c, out_d]
```

### 关键约束

1. **Baseline 检测器完全不动**：`transformer.py`（Transformer / TransformerDecoder / TransformerDecoderLayer）零改动
2. **全部改动在 lwdetr.py 单个文件**：在 `self.transformer()` 调用前后插入分组/拼接逻辑
3. **batch_size=1 路径完全等价**：分组逻辑在 unique depths == 1 时退化为原始单次调用
4. **ONNX 路径不受影响**：`forward_export` 不经过 RL agent 分支
5. **Detector baseline 和 batch=1 训练/评估协议不变**：batch_size=1 时 `executed_layers.max() == executed_layers[0]`，等价退化。batch>1 的 RL 推理语义从 batch-max depth 改为 per-image depth，主输出应与逐图推理对齐，延迟收益需按真实 depth 分布和端到端 benchmark 验证

## User Stories

1. 作为部署工程师，我希望 batch 推理时每张图像使用 RL 控制器分配的独立 decoder depth，以便不再因 batch 内单张复杂图像而迫使同 batch 所有图像跑满全部 decoder 层
2. 作为算法研究员，我希望 batch_size=1 的训练/验证行为完全不变，以便 Stage A/B/C 训练结果可复现
3. 作为 ONNX 导出用户，我希望 `forward_export` 路径不受影响，以便导出的静态图继续工作
4. 作为代码审查者，我希望改动不触及 `transformer.py`，以便 decoder 核心逻辑的稳定性不引入新风险
5. 作为测试工程师，我希望 batch_size 变化时输出结果与 batch_size=1 逐张推理的结果一致（数值精度内）
6. 作为性能调优者，我希望分组开销（indices 计算 + 至多 3 次 decoder 调用）远小于节省的 decoder 层计算，以便 net latency 下降
7. 作为 RL 训练流程维护者，我希望 per-image depth 语义在训练（batch=1）和推理（batch≥1）之间一致，以便 Stage A 训练的 policy 能直接用于部署

## Implementation Decisions

### 决策 1：改动仅限 lwdetr.py

**原因：** transformer.py 是 RF-DETR baseline 的核心模块，包含 Transformer、TransformerDecoder、TransformerDecoderLayer。修改它会增加回归风险，且这些类不需要感知 per-image depth 语义——它们只需接受 `run_layers` 标量参数，由调用方决定何时以何种参数调用。

### 决策 2：分组策略 — 按 unique depth 分组，多次调用 transformer

与在 decoder 内部做 per-sample mask（masked decoder）相比：
- **masked decoder** 无法实际跳过计算：self-attention 和 FFN 对全部 batch 统一执行，gate 只能控制"保留哪层输出"
- **分组 dispatch** 真正节省计算：depth=1 的组只跑 1 层 decoder 的 attention + FFN

分组开销（至多 3 次 transformer 调用）仅发生在 batch 内存在多种 depth 时。最坏情况（d=1,2,3 都有）产生 3 次调用，但每次调用的 batch 更小且层数更少，总计算量 < 全部跑 3 层。

### 决策 3：backward pass 兼容性

训练时 batch_size=1，`executed_layers.max() == executed_layers[0]`，分组逻辑退化为单次调用。PPO 的 log_prob/value/entropy 计算路径不受影响。`rl_meta` 中记录的 `executed_layers` 仍是 per-image tensor，仅 decoder 层数选择语义不变。

### 决策 4：需要拆分的张量

transformer 需要的 batch 维张量：
- `srcs`: List[Tensor[B, HW, 256]] — 多级 encoder 特征
- `masks`: List[Tensor[B, HW]] — 多级 mask
- `poss`: List[Tensor[B, HW, 256]] — 位置编码

不需要拆分的张量（跨 batch 共享）：
- `refpoint_embed_weight`: [num_queries, 256]
- `query_feat_weight`: [num_queries, 256]

返回值需要拼接：
- `hs`: [num_layers, B, num_queries, 256] — 各 decoder 层输出
- `references`: reference points per layer

### 决策 5：输出拼接策略

不同 depth 组产生的 `hs` 在 layer 维度上长度不同（depth=1 出 1 层，depth=3 出 3 层）。batch 拼接时用该组中最浅的层数填充（对于不需要的更深层输出，使用最后一层输出重复填充，使所有组在 layer 维度对齐）。下游 `bbox_embed` 和 `class_embed` 取 `hs[-1]`（`lwdetr.py:307`），因此在推理模式下主输出 `pred_logits`、`pred_boxes` 不受填充影响。但需注意：若 `aux_loss=True`，重复层会改变 `aux_outputs` 的语义——填充产生的辅助输出不再是真实 decoder 层的计算结果。`valid_layer_mask` 可以标记有效层，但当前 criterion 是否消费该 mask 需单独确认。本 PRD 限定填充策略仅保证推理主输出一致，不泛化到训练阶段的 aux loss。

### 决策 6：退化路径

当 `len(unique_depths) == 1` 时，走原始单次调用路径。这是训练和单 depth batch 推理的常见情况。

### 决策 7：与 query budget dispatch 的关系

`resolved_executed_queries` 同样面临 `selected_queries = int(executed_queries.max().item())` 的 batch max 问题。本次 PRD 暂不处理 query budget 的 per-image dispatch，因为它涉及 group_detr × query selection 的复杂交互。depth 和 query 的分组可以后续统一为单个 dispatch 循环（按 `(depth, query_bucket)` 对分组），但当前优先解决 depth 问题。

## Testing Decisions

### 验证策略

1. **数值等价性测试（最高优先级）**：对 batch_size ∈ {1, 2, 4}，在 `model.eval()`、RL action deterministic（`deterministic=True`）、相同 query budget 条件下，固定每张图像的 depth 分配，验证 `pred_logits` 和 `pred_boxes` 与 batch_size=1 逐张推理的输出一致（tolerance=1e-5）。若使用 stochastic eval sampling，不同 batch 的 RNG 消耗顺序不同，action 可能不同，此时只能验证统计分布一致性而非 bit-level 一致
2. **梯度等价性测试**：对 batch_size=1，验证改前后的 loss 和梯度完全一致
3. **训练烟雾测试**：运行 depth_ppo 1 epoch，验证 loss 曲线、mAP 与改动前一致
4. **COCO eval 一致性测试**：对固定 checkpoint，在 fixed action / deterministic policy 条件下，验证 batch_size=1 和 batch_size=4 的 mAP 一致。若使用采样 policy，只能比较统计一致性（相同 seed 下多次运行的 mAP 均值/方差重叠），不能要求严格 mAP 相等

### 测试类型

- **不需要测试**：transformer 内部逻辑（未改动）、ONNX 导出（未改动）、CCM 复杂度（未改动）
- **仅需烟雾测试**：PPO 训练全流程（改动仅影响 decoder 调用方式，不改变训练逻辑）
- **需要精确单元测试**：分组/拼接的 batch 顺序正确性和数值等价性

### 参考测试规范

遵循 `Agents.md` 的测试约束：小样本 smoke test，验证流程可运行。指标类修改必须有最小可解释样例。具体测试用例对齐 `tests/RLUpdate/test_depth_eval_sampling.py` 的风格（构造小 batch + mock detector 验证分组行为）。

## Out of Scope

- **Query budget per-image dispatch**：`resolved_executed_queries` 的 batch max 问题暂不处理
- **ONNX 导出支持 per-image depth**：`forward_export` 持续使用固定全部 decoder 层
- **训练阶段 batch_size > 1**：PPO rollout 保持 batch_size=1
- **Decoder 架构修改**：不改动 transformer.py 中任何类
- **推理性能 benchmark**：本次改动验证正确性，延迟数据由后续 calibrate 脚本测量

## Further Notes

- 该改动使 Stage A 训练的 depth policy 的延迟收益在 batch 推理中首次生效，是 RL 训练到部署的关键闭环
- 分组实现时注意 `torch.split` / index_select 的 device 一致性，避免 CPU-GPU 同步开销
- 若未来 query budget 也做 per-image dispatch，可将 depth 和 query 分组统一为一个 joint dispatch 循环
- CCM 的 `complexity_input` 已是 per-image 计算，分组 dispatch 不影响其语义
