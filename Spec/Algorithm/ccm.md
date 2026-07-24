# CCM 在 TierPPO 中的边界

CCM 从 encoder 特征估计**图像复杂度表征**，不直接决定 `(D,Q)`；
TierRouter 将 embedding 映射为四档 tier，再由 ActionCatalog 解析固定 Pair。

```text
encoder feature
  -> CCM  (baseline / LightCCM / ES-MoE LightConv)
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
- `aux_loss`：训练时辅助损失；评估/部署为 `None`。

CCM 不能接收设备标识、延迟、Pair ID 或路由模式。训练时的 target 只用于
辅助监督，不得作为评估或部署动作的输入。

## 变体

| variant | 说明 |
|---|---|
| `baseline` | `CountingComplexityModule` 空洞卷积栈 |
| `token_pool` | 全局池化 + MLP |
| `light_conv` | 单层 3×3 + pool + MLP |
| `slim_dilated` | 压缩空洞卷积 |
| `es_moe_light_conv`（别名 `es_moe`） | **YOLO-Master ES-MoE 思路**：UltraEfficient 式 router + 多样专家 Top-K 混合，再 pool/回归 |

### ES-MoE CCM 行为

- Router：深度可分离卷积 + 降采样 + 训练噪声 + temperature softmax + 全局 Top-K。
- Experts：pointwise / depthwise spatial / dilated / ghost 风格（GroupNorm，batch=1 安全）。
- 可选 shared expert 残差支路。
- 训练 aux = `0.1 * COCO-MSE(aux_head)` + `λ * (balance + z-loss)`；eval 清零。
- 专家选择服务**更好的复杂度 embedding**；档位仍由 TierRouter 判定，Pair 仍由 Catalog 解析。

实现：`RLUpdate/src/ccm_moe/`，工厂：`RLUpdate/policy/ccm_factory.py`。

## 训练和部署

CCM 可独立预训练，也可与 Router/训练期 Critic 一起参与 FP32 TierPPO；检测器
始终冻结。RouterArtifact 保存 Router 和 CCM 参数，不保存 Critic、优化器、
奖励状态或训练样本。部署时以同一 CCM 结构生成 embedding，再以 argmax tier
解析 Catalog。

选择 ES-MoE 变体时，`ccm_variant` 必须与 checkpoint 结构一致；
`infer_light_ccm_variant` 可根据 `moe.*` 键名识别。
