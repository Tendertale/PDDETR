# 算法在网络中的生效位置

## 整体数据流

```
图像 → Backbone (DinoV2-S, windowed, 560→40×40, 冻结)
     → Encoder (Transformer, 冻结)
     → memory [B, HW, 256]
        ├──→ CCM (3 层膨胀 Conv + regressor) → embedding [B, 8]
        │       └──→ State Encoder (拼接)
        │               ├──→ Depth Actor → depth ∈ {1,2,3}
        │               └──→ Depth Critic → V(s)
        └──→ Decoder (depth 层, query 条)
               └──→ pred_logits + pred_boxes
```

## RL Agent 介入点

**文件**: `src/rfdetr/models/lwdetr.py:217-261`

```python
# lwdetr.py:217 — 在 backbone + encoder 之后，decoder 之前
if getattr(self, "rl_agent", None) is not None:
    top_feature = features[-1].tensors
    complexity_memory, _, _, complexity_spatial_shapes = flatten_multi_level_features(srcs, masks=masks)

    # 调用 RL agent，传入 encoder memory + GT targets
    action_dict, log_prob, value, entropy = self.rl_agent.get_action(
        top_feature,
        complexity_input=complexity_memory,
        complexity_spatial_shapes=complexity_spatial_shapes,
        targets=targets,
    )

    # action_dict 包含: num_layers, num_queries, raw_depth_action, raw_query_action
    # log_prob: {depth, query}
    # value: {depth, query}
```

## Agent 内部结构

**文件**: `RLUpdate/src/agents.py`

```
IndependentRLController.get_action()
  ├── IndependentDepthPPOAgent.get_action()
  │     └── StateEncoder (2×Conv + 2×Linear + CCM embedding 拼接)
  │           ├── Actor (Linear → Categorical → depth)
  │           └── Critic (Linear → scalar value)
  └── IndependentQueryPPOAgent.get_action()  [当前 query_agent=None] --->目前不再使用该构造器
        └── StateEncoder
              ├── Actor (Linear → Categorical → query budget)
              └── Critic (Linear → scalar value)
```

## Reward 注入点

**文件**: `RLUpdate/train/depth/workflow.py:363-371`

```python
# 在 rollout 中，每张图 forward 后立即计算 reward
reward = compute_ppo_rewards(
    actions=executed_layers,
    executed_depth=executed_layers,
    max_depth=config.model.dec_layers,
    min_depth=min(config.depth.candidates),
    speed_coef=config.depth.speed_coef,
    complexity_score=complexity_score,       # from GT oracle or CCM
    complexity_coef=config.depth.complexity_coef,
    executed_query=executed_query,           # for real latency lookup
    latency_map=latency_map,                 # (depth,query) → ms
)
```

## PPO Update 流程

```
rollout 64 transitions → buffer
  → compute_gae(rewards - collapse_penalty, values, dones)
  → for minibatch in buffer:
      evaluate_actions(state, raw_action) → new_log_prob, values, entropy
      ppo_clipped_actor_critic_loss(...) → total_loss
      backward → clip_grad_norm → optimizer.step
```

## CCM 训练流程

```
PPO update 中 (single CCM forward):
  ccm_out = agent.infer_complexity_from_input(state, complexity_input, spatial_shapes)
  embedding = ccm_out.embedding
  aux_loss = MSE(aux_head(embedding), aux_target) * 0.01
  complexity_loss = MSE(complexity_head(embedding.detach()), GT_complexity) * 0.1
  total_loss = ppo_loss + complexity_loss_coef * (aux_loss + complexity_loss)
```

## Decoder Depth 执行语义

**当前行为** (`lwdetr.py:250`):

```python
run_layers = int(executed_layers.max().item())
```

Decoder 层数取 batch 内最大 depth。batch_size=1 时每张图独立，不受影响。batch_size>1 时，一张复杂图（depth=3）会迫使同 batch 所有图跑满 3 层，per-image depth 选择失效。

**已实现方案**: 按 depth 分组 dispatch（`Spec/PRD/per-image-decoder-depth-batch.md`），改动仅限 `lwdetr.py`，`transformer.py` 不动。Stage B 期间 RL controller 通过 `build_stageb_depth_controller` 构建，在 training 模式下执行 stochastic 采样（保留 Stage A 的完整分布形态），不再使用 `GreedyDepthPolicy`（已于 2026-05-27 移除，见 `Spec/PRD/stageb-distribution-checkpoint-experiments.md`）。

## 部署推理路径（ONNX）

`forward_export`（`lwdetr.py:362`）**不经过 RL agent 分支**：始终以固定全部 decoder 层执行，per-image depth 深度选择和 CCM 复杂度均未接入。当前状态：未能适配 RL 优化。
