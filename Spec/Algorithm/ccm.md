# CCM 复杂度模块设计

## 架构

```
encoder memory [B, HW, 256]
  → _as_feature_map → [B, 256, 40, 40]
  → proj (Conv 1×1, 512) → [B, 512, 40, 40]
  → counter (3 层膨胀卷积Dilated Conv, dil=2) → [B, 256, 40, 40]
  → AdaptiveAvgPool2d(1,1) → [B, 256]
  → regressor (Linear 256→8) → embedding [B, 8]
     ├──→ aux_head (Linear 8→3) → [eff_norm, small_ratio, medium_ratio]
     └──→ complexity_head (Linear 8→1, detached) → complexity_scalar
```

## 输入

- `complexity_memory`: encoder 多层级特征 flatten 后的 memory
- `complexity_spatial_shapes`: 空间形状信息
- `targets`: COCO GT 标注（仅训练时，用于计算 aux_loss）

## 输出

- `embedding [B, 8]`: 拼入 agent state encoder 作为辅助复杂度特征
- `score [B]`: embedding.mean(-1)，日志用标量
- `aux_loss`: MSE(aux_head(embedding), GT_aux) * 0.1
- `complexity_loss`: MSE(complexity_head(embedding.detach()), GT_complexity) * 0.1

## GT/CCM 角色分工 (方案 A 架构 + 方案 C 训练)

```
训练时:
  GT oracle → complexity_score (给 alignment reward)
  GT oracle → aux_loss + complexity_loss (训练 CCM)
  CCM embedding → state encoder → actor (参与决策，不影响 reward)

推理时:
  CCM → complexity_pred → alignment reward (替代 GT oracle)
  CCM embedding → state encoder → actor (保持不变)
```

## CCM 预训练

独立模块 `RLUpdate/train/ccm/pretrain.py`:
- 冻结 backbone+encoder，只训练 CCM
- batch=16, epochs=50, optimizer=AdamW lr=1e-3
- loss = MSE(aux_pred, GT_aux) * 1.0 + MSE(complexity_pred, GT_complexity) * 1.0

## CCM 就绪标准 (Swap Test)

每 5 epoch:
- 同一 rollout 双通道 (GT oracle vs CCM complexity)
- depth_agreement ≥ 85% → CCM 可作为参考
- mAP(CCM-guided) - mAP(GT-oracle) ≤ 0.005 → CCM 功能等价
