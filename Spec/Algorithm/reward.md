# Reward 公式与演进

## 当前版本: v10 (2026-05-28)

### 公式

```
R = 1.0 + speed_coef * speed_delta * layer_weight + complexity_coef * (1 - |norm_depth - c|)₊ - accuracy_coef * 2 * (1 - quality)

layer_weight = 0.4 + 0.6 * depth_saving ∈ [0.4, 1.0]
depth_saving = (max_depth - executed_depth) / range ∈ [0, 1]
norm_depth   = (executed_depth - min_depth) / range ∈ [0, 1]
```

### 各分量语义

| 分量 | 范围 | 含义 |
|------|------|------|
| Base | 1.0 (常数) | 统一基准线，所有层都有正向基础 reward |
| Speed bonus | [0.04, 0.10] × speed_coef | 速度激励，每层都有正值，层间差距小 |
| Complexity alignment | [0, complexity_coef] | 内容感知：深度匹配图像复杂度 |
| Accuracy penalty | [0, 0.2] (accuracy_coef=0.1×2) | 检测质量损失惩罚 |

### 每层 Speed Reward (speed_coef=1.0, speed_delta=0.10)

| Depth | layer_weight | speed_reward | 真实延迟 (ms) | 延迟节省 |
|-------|-------------|-------------|-------------|---------|
| 1 | 1.00 | 1.100 | 8.136 | — |
| 2 | 0.70 | 1.070 | 8.631 | +0.495 ms (6.1%) |
| 3 | 0.40 | 1.040 | 9.087 | +0.951 ms (11.7%) |
| **Spread** | — | **0.060 (5.8%)** | — | **11.7%** |

Speed reward 的 spread (5.8%) **有意低于真实延迟节省 (11.7%)**，为 accuracy penalty 和 complexity alignment 留出决策空间。

### v10 vs v8/v9 关键变化

| 维度 | v8/v9 | v10 |
|------|-------|-----|
| Base | 0.70 | **1.00** |
| Speed 范围 | [0.7, 1.0] × coef (spread 0.30) | [1.04, 1.10] (spread 0.06) |
| Depth=3 速度激励 | 0.70 (最低) | **1.040** (有正向激励) |
| Accuracy | 无 (仅 epoch 边界 COCO mAP) | **per-step penalty** (detection quality proxy) |
| Accuracy coef | 0.0 (废弃) | **0.1 → 有效 0.2** (2× 放大) |

### 代码路径

```python
# RLUpdate/src/reward.py::compute_ppo_rewards (v10 分支: accuracy_proxy is not None)
speed_reward  = 1.0 + speed_coef * speed_delta * (0.4 + 0.6 * depth_saving)
accuracy_penalty = accuracy_coef * 2 * (1.0 - detection_quality)  # accuracy_coef=0.1, 有效值 0.2

# RLUpdate/train/depth/workflow.py::collect_depth_rollout
accuracy_proxy = compute_batch_detection_proxy(outputs, targets)
reward = compute_ppo_rewards(..., accuracy_proxy=accuracy_proxy, accuracy_coef=config.depth.accuracy_coef * 2)
```

---

## 标定数据验证 (latencyProfileavg.csv)

### 真实延迟特征

| 指标 | Depth 1 | Depth 2 | Depth 3 |
|------|---------|---------|---------|
| 平均延迟 (ms) | 8.136 | 8.631 | 9.087 |
| 层间 delta | — | +0.495 ms | +0.456 ms |
| Controller overhead | 1.182 ms | 1.186 ms | 1.170 ms |
| Query 波动 (52→300) | 0.066 ms | 0.046 ms | 0.057 ms |

**三个事实：**

1. **延迟与层数线性相关** — 每增加一层 ~0.48 ms。证明 reward 中用线性 `depth_saving` 建模正确。
2. **Query budget 对延迟几乎无影响** — 同深度下 query 52→300 波动仅 0.05-0.07 ms。Decoder self-attention O(Q²) 在总耗时中占比很低。
3. **Controller overhead 恒定** — ~1.18 ms，与 depth/query 无关。

### Accuracy Penalty 触发阈值

```
Speed spread 1↔3 = 0.060
Accuracy penalty max = 0.2
覆盖条件: quality_drop > 0.06/0.2 = 30%  (q < 0.70)
```

当降层导致检测质量跌至 0.70 以下时，accuracy penalty 完全抵消 speed bonus。

### 极端场景验证

**复杂图像 (c=0.85, 小物体多)**

| depth | speed | complexity (×0.75) | accuracy (q) | R_total |
|-------|-------|---------------------|-------------|---------|
| 1 | 1.100 | 0.112 | q=0.65 | 1.142 |
| 2 | 1.070 | 0.488 | q=0.82 | 1.522 |
| 3 | 1.040 | 0.750 | q=0.90 | **1.770** |

→ 3 层胜出。Accuracy penalty 0.07 + complexity alignment 0.64 远超 speed spread 0.06。

**简单图像 (c=0.2, 大物体为主)**

| depth | speed | complexity (×0.75) | accuracy (q) | R_total |
|-------|-------|---------------------|-------------|---------|
| 1 | 1.100 | 0.600 | q=0.90 | **1.680** |
| 2 | 1.070 | 0.525 | q=0.92 | 1.559 |
| 3 | 1.040 | 0.150 | q=0.93 | 1.162 |

→ 1 层胜出。简单图上 depth 增加带来的 accuracy 提升微弱，不足以弥补 speed+complexity 差距。

---

## Depth PPO 实验分析 (20 组 depth-only 实验, 2026-05-27~28)

### 实验设计

所有实验 `candidates=[1,2,3]`, `epochs=20`, `enable_latency_reward=false`。变量:

| 实验组 | 变量 | 范围 |
|--------|------|------|
| 02-04 | complexity_loss_coef | 0.1, 1.0, 2.0 |
| 05-07 | complexity_coef | 0.25, 0.5, 1.0 |
| 08-10 | speed_coef | 0.3, 0.5, 2.0 |
| 11-13 | entropy_coef | 0.005, 0.03, 0.05 |
| 14-15 | collapse_penalty_coef | 0.05, 0.2 |
| 16-17 | learning_rate | 1e-4, 1e-3 |
| 18-20 | 组合探索 | high cmplx + low speed |

Baseline (01): `speed=1.0, cmplx=0.75, cmplx_loss=0.5, collapse=0.1, entropy=0.01, lr=0.0003`

### 核心发现

**1. 所有实验坍缩到 1-2 层，从不选 3 层**

20 个实验的 `final_unique_actions` 几乎全为 2（仅 collapse_high=3），说明 v8 公式下 3 层在 reward 结构中不具备竞争力。

**2. 参数影响力排名**

| 参数 | 对 depth 影响 | 对 mAP 影响 | 结论 |
|------|-------------|-----------|------|
| speed_coef | **最强**：2.0→1.02 层, 0.3→1.67 层 | 低 | 直接控制降层速度 |
| complexity_loss_coef | **强**：2.0 时从未跌破 1.25 层 | 低 | 阻止坍缩的最有效参数 |
| collapse_penalty_coef | **强**：0.2 时 unique=3, mAP 最高 | 0.2→0.713, 0.05→0.701 | 唯一的恢复机制 |
| complexity_coef | 中 | 低值损失大 (0.25→0.701) | 需要 ≥0.5 |
| entropy_coef | 弱 | 均 <0.704 | 效果不显著 |
| lr | 弱 | 无显著差异 | — |

**3. 坍缩→恢复循环 (collapse_penalty 机制)**

```
01_baseline 逐 epoch 轨迹:
  epoch 7:  depth=1.03, unique=2, collapse=0.028  ← 趋于坍缩
  epoch 8:  depth=1.00, unique=1, collapse=0.035  ← 完全坍缩!
  epoch 9:  depth=2.17, unique=3, collapse=0.000  ← 强制恢复!
  epoch 20: depth=1.16, unique=2, collapse=0.000  ← 再次趋于坍缩
```

Collapse penalty 是 **反模式坍缩的正则化器**：当策略永远选同一 action，惩罚累积→强制重新探索→惩罚清零→新循环。collapse=0.05 时惩罚太弱无法触发恢复，mAP 垫底 (0.701)；collapse=0.2 时策略从未跌破 1.19 层，mAP 最高 (0.713)。

**4. 最佳实验 Top-3 (mAP50)**

| 实验 | mAP50 | depth 1st→final | 关键配置 |
|------|-------|-----------------|---------|
| 15_collapse_high | 0.7133 | 2.50→1.53 | collapse=0.2 |
| 09_speed_mid | 0.7130 | 2.30→1.47 | speed=0.5 |
| 18_depth3_explore_a | 0.7130 | 2.09→1.67 | speed=0.3 + cmplx=1.0 |

---

## 演进历史

| 版本 | 公式 | 塌缩 | 关键教训 |
|------|------|------|---------|
| v3 | pair_score proxy + speed[0.5,1.0] | 4ep | speed 250:1 |
| v4 | 收窄 speed[0.7,1.0] + acc×0.3 | 7ep | acc_proxy 区分度不够 |
| v5 | focal matching cost | 5ep | 区分度仅 2x |
| v6 | full loss (matched+unmatched) | 4ep | unmatched 噪声淹没信号 |
| v7 | speed-only + COCO mAP 验证 | 4ep | mAP 对 depth 不敏感 |
| v8 | speed + alignment (GT oracle) | 6ep | 内容感知可行，复杂度分布窄 |
| v9 | 7:2:1 + 三因子 + coef 0.75 | 8ep | depth=3 仍坍缩，spread 过大 |
| **v10** | **base=1.0 + 小 speed spread + per-step accuracy penalty** | **待验证** | **3 层保留速度激励，accuracy 信号闭环** |

---

## 关键接口

```python
# RLUpdate/src/reward.py
compute_ppo_rewards(*, actions, executed_depth, max_depth, min_depth,
    speed_coef, complexity_score, complexity_coef,
    executed_query=None, latency_map=None,
    accuracy_proxy=None,     # v10 新增: 检测质量 [0,1]
    accuracy_coef=0.0,       # v10 新增: 精度惩罚权重 (depth PPO 传入 ×2)
) -> Tensor

compute_image_complexity_from_targets(targets) -> Tensor       # GT oracle
compute_batch_detection_proxy(outputs, targets) -> Tensor      # detection quality proxy
compute_action_distribution_collapse_penalty(actions, ...) -> Tensor  # buffer 级别
compute_query_speed_from_latency(executed_query, executed_depth, ...) -> Tensor  # O(Q²) 感知
```

## Collapse Penalty

```python
# RLUpdate/src/reward.py
compute_action_distribution_collapse_penalty(
    actions, action_candidates, min_normalized_entropy=0.35, penalty_coef=0.1
) -> Tensor
```

在 buffer 级别计算，从 reward 中扣除后再送入 GAE。详见 [collapse 机制分析](#2-坍缩恢复循环-collapse_penalty-机制)。
