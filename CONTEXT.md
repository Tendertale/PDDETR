# VibeRDP

VibeRDP 的上下文围绕“动态 decoder 深度控制”展开。这里的核心问题不是单纯预测精度，而是在评估和部署前的推理链路中平衡端到端延迟与检测质量。

## Language

**原样拼 Batch**:
请求按到达顺序直接组成推理 batch，不因预测复杂度或候选 depth 重新排序。
_Avoid_: 重排 batch, 分桶 batch

**复杂度类**:
CCM 为单张图像给出的离散复杂度分组，用于约束后续 depth 决策空间。
_Avoid_: 难度桶, 平均复杂度

**Depth 策略**:
为单张图像或一组图像决定 decoder 执行层数的在线规则。
_Avoid_: 纯贪心, 固定层数

**Grouped Dispatch**:
同一 batch 内出现多个 depth 时，按 depth 拆成多个子组分别执行 decoder 再回拼结果的运行方式。
_Avoid_: 普通 batch 推理, 单次 decoder

**双约束延迟**:
同时用平均端到端延迟和 p95 端到端延迟约束候选 depth 的评估口径。
_Avoid_: 单一延迟分数, 仅均值延迟

**Batch 级 Depth 策略**:
先为 batch 内每张图生成复杂度类，再由 controller 为整个 batch 统一选择一个 decoder depth 的在线规则。
_Avoid_: 逐图 depth 策略, 类内独立 depth

**可迁移动态深度控制框架**:
在不同 detector/backbone 设定下复用“复杂度感知 + depth 决策”机制，并以端到端延迟收益为主要目标的方法框架。
_Avoid_: 仅某个 backbone 专用技巧, 单次实验调参

**静态子网**:
由固定结构超参数定义的可独立导出模型实例，例如固定最大 decoder 层数后的 detector 结构。
_Avoid_: 训练期超网本体, 运行时 depth 动作

**基础精度标定**:
基础 detector 权重在固定数据集和评估协议下生成的完整 `(depth, query)` 质量表，作为后续
筛选、训练和推理可复用的质量先验。
_Avoid_: 每轮训练即时精度, 当前 checkpoint 最终精度

**检测器延迟标定**:
在目标设备上通过通用 detector eval 路径测量固定 `(depth, query)` 的模型推理延迟，不包含
controller、CCM、state encoder、actor 或策略采样开销。
_Avoid_: controller 延迟, 策略端到端延迟

**目标路由**:
统一规定精度和检测器延迟如何参与动作筛选、reward、checkpoint 选择和 eval gate 的目标配置；
当前包含 accuracy、balanced、latency 三种路由。
_Avoid_: profile 松紧档位, 散落的 speed_coef

**动作目录**:
由标定资产和 Pareto 筛选生成的合法稀疏 `(depth, query)` Pair 集合，是训练、评估和部署
可选择动作的唯一来源。
_Avoid_: depth/query 候选笛卡尔积, 临时动作列表

## Relationships

- **原样拼 Batch** 下，同一 batch 可能包含多个 **复杂度类**
- **复杂度类** 会约束 **Depth 策略** 的候选空间
- 同一 batch 若出现多个最终 depth，会触发 **Grouped Dispatch**
- **双约束延迟** 用于筛选 **Depth 策略** 是否可接受
- **Batch 级 Depth 策略** 在 **原样拼 Batch** 下强制 `unique depth = 1`
- **可迁移动态深度控制框架** 要求 **Depth 策略** 可随 detector/backbone 迁移而重训或重蒸馏
- **静态子网** 决定模型参数量和理论 FLOPs 上界
- **Depth 策略** 只决定在给定 **静态子网** 内实际执行到多少层
- **基础精度标定** 与 **检测器延迟标定** 共同生成 **动作目录**
- **目标路由** 决定如何从 **动作目录** 中排序和选择 Pair
- 当前 checkpoint 的最终质量由通用评估给出，不改写 **基础精度标定**
- **检测器延迟标定** 不包含策略或 controller 开销

## Example dialogue

> **Dev:** “如果我们坚持 **原样拼 Batch**，那减少延迟是不是只能靠把 controller 做小？”
> **Domain expert:** “不够，还要看 **Depth 策略** 会不会让同一 batch 产生多个 depth；一旦产生多个 depth，就会进入 **Grouped Dispatch**。”

## Flagged ambiguities

- “贪心决策”曾被同时用来指“逐图 argmax 选 depth”和“每个复杂度类固定映射一个 depth”——当前将两者区分为不同类型的 **Depth 策略**
- “统一 depth”曾被同时用来指“类内统一 depth”和“整个 batch 统一一个 depth”——当前固定为 **Batch 级 Depth 策略**
- “轻量化”曾被同时用来指“参数/权重变小”和“运行时计算变少”——当前要求明确区分 **静态子网** 与 **Depth 策略**
