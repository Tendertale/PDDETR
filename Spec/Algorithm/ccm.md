# CCM 在 TierPPO 中的边界

CCM 保持既有的 encoder-feature 输入、连续 embedding 输出和预训练网络结构。
本轮不以它直接决定 `(D,Q)`；它只为图像级 TierRouter 提供复杂度表征。

```text
encoder feature
  -> existing CCM
  -> continuous complexity embedding
  -> image state encoder
  -> TierRouter (four logits)
  -> ActionCatalog[route][tier]
  -> one fixed (D,Q) Pair
```

## 输入和输出

- `flatten_token`：第一层 encoder memory 及其空间形状；
- `projector_p4`：既有的空间特征图；
- `embedding`：拼接到 Router 的图像状态；
- `score`：用于记录和可选的低复杂度确定性提升；
- `aux_loss`：只在训练时由 COCO targets 构造的辅助回归损失。

CCM 不能接收设备标识、延迟、Pair ID 或路由模式。训练时的 target 只用于
辅助监督，不得作为评估或部署动作的输入。

## 训练和部署

CCM 可独立预训练，也可与 Router/训练期 Critic 一起参与 FP32 TierPPO；检测器
始终冻结。RouterArtifact 保存 Router 和 CCM 参数，不保存 Critic、优化器、
奖励状态或训练样本。部署时以同一 CCM 结构生成 embedding，再以 argmax tier
解析 Catalog。
