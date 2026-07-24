# 当前实施口径

权威设计见 `device-catalog-tier-routing-design.md`。PMDETR 的当前目标是验证：
同一个 RF-DETR 检测器在不同设备、运行时和精度条件下，固定解码器 `(D,Q)`
配置具有可标定的性能跳变点；图像复杂度只决定四个抽象 tier 之一。

## 已固定的边界

- `QualityTable` 在服务器上针对一个检测器工件生成一次；它提供每个 Pair 的
  COCO 质量指标。
- 每个目标设备单独生成 `LatencyTable`；与 QualityTable join 后产生该设备的
  `ActionCatalog`，无需重新训练 Router。
- Detector 前向、训练 rollout、评估和部署均为 batch size 1。每张图像只执行
  Catalog 解析出的一个 Pair，没有重新分组或最大深度补偿。
- TierPPO 仅训练现有 CCM、TierRouter 与训练期 Critic；检测器冻结并使用 FP32。
- 评估与部署只加载 RouterArtifact 和 Catalog，使用确定性 argmax 与单层置信度
  提升，不创建 Critic、优化器、奖励或 rollout 状态。

## 本轮非目标

- 不在本机复现实验基线、全量 COCO、设备延迟标定或长训练；本机只做 `uv` 下的
  import、单元测试和 fake-model smoke。
- 不实现 PTQ、QAT、ONNX、TensorRT 或其他量化转换。量化配置目前仅通过工件
  身份字段声明，量化模型将来需要重新生成 QualityTable 和 LatencyTable。

## Backbone Full/Light FFN 验证轮（当前）

权威执行计划见 **`backbone-full-light-ffn-plan.md`**。

摘要：

- **P0** 性能剖析定候选 FFN 层 \(S\)（默认从 last-2 看，结果可改 \(S\)）。
- **P0.5** `baseline` vs **Fixed-Light**（无 Router；不默认单独 Fixed-Full）。
- 固定 Light 不能 wall-clock 加速或 AP 不可接受 → **停止**，不做动态路由。
- **P1** Full/Light Top-1 真稀疏；验收为 **精度–延迟折中**，非同时优于 Full 与 Light。
- **P2+**（仅 P1 Go）：冻结 backbone → 重标定 → CCM（用户选一种变体，无 CCM-MoE）→ Catalog。
- Decoder 不改；本期不做全网格标定与 CCM 接入。
