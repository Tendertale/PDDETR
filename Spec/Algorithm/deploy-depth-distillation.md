# Depth 部署态蒸馏控制器方案

## 目标

把当前 `训练期 RL 搜索 + 推理期完整 PPO 控制器` 改成两阶段方案：

1. 训练期：保留 `depth_ppo` 作为 teacher policy，负责搜索策略
2. 推理期：不再保留完整 PPO，而是使用 `LightCCM + deploy depth controller`

核心约束：

- 只做 `depth-only`，不做 query 决策
- 推理阶段避免 `softmax -> argmax` 的贪婪分类
- 部署控制器必须显著轻于当前 PPO 推理路径

---

## 总流程

```text
Stage A: depth_ppo 训练 teacher
  -> 导出 teacher depth 数据集
  -> 训练 deploy depth controller
  -> 用 deploy controller 替代 PPO 推理控制器
  -> 评估 static baseline / PPO online / deploy controller
```

更细的执行顺序：

1. 继续训练 `depth_ppo`
2. 用 teacher 在数据集上枚举全部 `depth_candidates`
3. 记录每张图在不同 depth 下的:
   - latency
   - quality proxy
   - complexity score
   - teacher logits / chosen action
4. 将上述结果蒸馏到一个极小部署控制器
5. 推理时只保留:
   - `LightCCM`
   - `DeployDepthController`
   - `margin-based fallback`

---

## 为什么这样做

当前推理阶段的额外开销不只来自 CCM，还来自：

- PPO actor/critic 前向
- log_prob / entropy / value 等训练态输出
- depth 路由与 batch 分组 dispatch

因此，哪怕 `light_conv` 比 baseline CCM 更轻，只要推理期仍保留完整 PPO 控制链，端到端 latency 改善依旧可能不明显。

本方案的核心思想是：

- RL 只负责 `训练期搜索`
- 真正上线的不是 PPO，而是 `PPO 搜索出的策略的蒸馏版本`

---

## 训练态与部署态职责拆分

### 训练态

- `depth_ppo` 负责搜索最优 depth 决策
- `LightCCM / baseline CCM` 提供复杂度特征
- PPO 优化目标仍然是：
  - speed reward
  - complexity alignment reward
  - accuracy penalty

### 部署态

- 不保留 critic
- 不保留 log_prob / entropy / value
- 不做 PPO 采样
- 只输出每个候选 depth 的 utility

---

## 部署控制器结构

### 输入

- `embedding = LightCCM(complexity_input)`
- 记 embedding 维度为 `h`

### 输出

- `u(x) ∈ R^K`
- `K = len(depth_candidates)`

其中每个 `u_i` 表示样本在 depth `d_i` 下的 utility 分数。

### 建议网络结构

```text
LightCCM embedding [B, h]
  -> Linear(h, h/2)
  -> GELU
  -> Linear(h/2, K)
  -> utility logits
```

最小实现建议：

- `h = 4 / 8`（视当前 CCM embedding 实际维度）
- hidden 取 `max(16, h // 2)`

---

## Teacher 数据导出

对每张图枚举所有 `depth_candidates`：

```text
for image in dataset:
  for d in depth_candidates:
    固定 query，不挂 deploy controller
    强制执行 depth=d
    记录 latency / quality / complexity / teacher logits
```

### 导出字段

每条样本建议保存：

```json
{
  "image_id": 123,
  "embedding": "...",
  "teacher_logits": [0.2, 0.8, -0.1, -0.4],
  "depth_candidates": [1, 2, 3, 4],
  "latency_ms": [8.95, 9.46, 10.06, 10.18],
  "quality": [0.49, 0.53, 0.54, 0.55],
  "complexity_score": 0.37,
  "utility": [0.81, 0.86, 0.73, 0.68]
}
```

---

## Utility 定义

对第 `i` 个候选 depth `d_i`，定义：

### 1. 延迟归一化

```math
\tilde{L}_i = \frac{L_i - L_{\min}}{L_{\max} - L_{\min} + \epsilon}
```

其中：

- `L_i`：该 depth 下的 latency
- `L_min, L_max`：同一张图所有候选 depth 的最小/最大 latency

### 2. depth 位置归一化

```math
\hat{d}_i = \frac{d_i - d_{\min}}{d_{\max} - d_{\min}}
```

### 3. 复杂度对齐项

```math
A_i = 1 - |c(x) - \hat{d}_i|
```

其中：

- `c(x)`：teacher/CCM 给出的复杂度分数

### 4. 最终 utility

```math
U_i = \alpha Q_i - \beta \tilde{L}_i + \gamma A_i
```

其中：

- `Q_i`：质量分数
- `\tilde{L}_i`：归一化 latency
- `A_i`：复杂度对齐奖励

推荐初始系数：

- `α = 1.0`
- `β = 0.6`
- `γ = 0.4`

---

## 蒸馏训练目标

不要用 one-hot 分类，而要保留 teacher 的排序和软分布。

最终损失：

```math
\mathcal L = \lambda_{kl}\mathcal L_{KL} + \lambda_{rank}\mathcal L_{rank} + \lambda_{reg}\mathcal L_{reg}
```

### 1. Soft policy distillation

teacher logits 记为 `z_T`，student utility 记为 `u_S`：

```math
p_i^{(T)} = softmax(z_i^{(T)} / \tau)
```

```math
p_i^{(S)} = softmax(u_i^{(S)} / \tau)
```

```math
\mathcal L_{KL} = \sum_i p_i^{(T)} \log \frac{p_i^{(T)}}{p_i^{(S)}}
```

推荐：

- `τ = 2.0`

### 2. Pairwise ranking loss

若 `U_i > U_j`，则约束 `u_i > u_j`：

```math
\mathcal L_{rank} = \log(1 + \exp(-(u_i - u_j)))
```

这项用于保留“次优动作”的结构信息。

### 3. Utility regression

将 teacher utility 做归一化后回归：

```math
\mathcal L_{reg} = \frac{1}{K} \sum_i (u_i - \tilde{U}_i)^2
```

推荐损失权重：

- `λ_kl = 1.0`
- `λ_rank = 1.0`
- `λ_reg = 0.25`

---

## 推理决策规则

### 禁止的方案

不要直接：

```math
d^* = \arg\max_i u_i
```

因为这会退化成贪婪分类头。

### 推荐方案：margin-based fallback

1. 对 utility 排序，得到 `u_(1) >= u_(2) >= ...`
2. 计算：

```math
m = u_{(1)} - u_{(2)}
```

3. 若 `m >= \delta`，直接选 top1
4. 若 `m < \delta`，认为当前不确定，触发保守回退

### 保守回退策略

推荐：

```math
d_{safe} = \max(d_{(1)}, d_{(2)})
```

即：

- top1/top2 差距不大时，选两者中更深的 depth
- 避免误选过浅层导致精度剧烈下降

推荐初始值：

- `margin_threshold = 0.08`

---

## 推理路径改造

目标：

- 保留现有 PPO 路径用于对比
- 新增 deploy controller 路径用于上线

### 新路径

```text
complexity_input
  -> LightCCM
  -> DeployDepthController
  -> select_depth_with_margin_fallback
  -> run_layers = selected_depth
```

### 必须删除的推理期开销

部署态不得保留：

- critic
- entropy
- log_prob
- PPO transition metadata

---

## 新增文件清单

- `RLUpdate/src/deploy_depth_controller.py`
- `RLUpdate/train/distill_depth.py`
- `RLUpdate/src/deploy_checkpoint.py`
- `RLUpdate/src/deploy_eval.py`
- `RLUpdate/train/defaults/distill_depth_medium.json`
- `RLUpdate/train/defaults/distill_depth_large.json`

---

## 每个文件的核心函数签名

### `RLUpdate/src/deploy_depth_controller.py`

```python
@dataclass(frozen=True)
class DeployDepthDecision:
    selected_depth: torch.Tensor
    top1_index: torch.Tensor
    top2_index: torch.Tensor
    margin: torch.Tensor
    fallback_used: torch.Tensor
    utility: torch.Tensor


class DeployDepthController(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        depth_candidates: tuple[int, ...],
        margin_threshold: float = 0.08,
        safe_fallback: str = "deeper_of_top2",
    ) -> None: ...

    def forward(self, embedding: torch.Tensor) -> torch.Tensor: ...
    def decide(self, embedding: torch.Tensor) -> DeployDepthDecision: ...


def select_depth_with_margin_fallback(
    utility: torch.Tensor,
    depth_candidates: tuple[int, ...],
    margin_threshold: float,
    safe_fallback: str = "deeper_of_top2",
) -> DeployDepthDecision: ...
```

### `RLUpdate/train/distill_depth.py`

```python
@dataclass(frozen=True)
class DistillSample:
    image_id: int | None
    embedding: torch.Tensor
    teacher_logits: torch.Tensor
    depth_candidates: tuple[int, ...]
    latency_ms: torch.Tensor
    quality: torch.Tensor
    utility: torch.Tensor


def export_teacher_depth_dataset(
    *,
    config: TrainConfig,
    teacher_checkpoint: str | Path,
    output_path: str | Path,
    max_images: int | None = None,
) -> Path: ...


def compute_teacher_utility(
    *,
    latency_ms: torch.Tensor,
    quality: torch.Tensor,
    complexity_score: torch.Tensor,
    depth_candidates: tuple[int, ...],
    alpha: float,
    beta: float,
    gamma: float,
) -> torch.Tensor: ...


def train_deploy_depth_controller(
    *,
    config: TrainConfig,
    teacher_dataset_path: str | Path,
) -> dict[str, Any]: ...


def run_distill_depth(config: TrainConfig) -> dict[str, Any]: ...
```

### `RLUpdate/src/deploy_checkpoint.py`

```python
def build_deploy_depth_checkpoint_payload(
    *,
    model_size: str,
    ccm_variant: str,
    depth_candidates: tuple[int, ...],
    light_ccm_state: dict[str, torch.Tensor],
    controller_state: dict[str, torch.Tensor],
    margin_threshold: float,
) -> dict[str, Any]: ...


def load_deploy_depth_controller_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device,
) -> tuple[nn.Module, dict[str, Any]]: ...
```

### `RLUpdate/src/deploy_eval.py`

```python
def run_deploy_depth_eval(args: argparse.Namespace) -> dict[str, Any]: ...
def attach_deploy_depth_controller(model: nn.Module, controller: nn.Module | None) -> None: ...
```

---

## 需要改动的现有文件

- `RLUpdate/src/LightCCM.py`
  - 暴露稳定 embedding 接口
- `RLUpdate/src/modeling.py`
  - 增加 deploy controller wrapper 构建
- `src/rfdetr/models/lwdetr.py`
  - 新增 `set_deploy_depth_controller()`
  - forward 优先支持部署态控制器
- `RLUpdate/train/cli.py`
  - 增加 `distill_depth` mode
- `RLUpdate/train/dispatch.py`
  - 注册 `distill_depth`
- `RLUpdate/src/eval.py`
  - 增加 deploy controller 对比评估

---

## 最小可落地 PR 切分

### PR1：部署控制器骨架

内容：

- 新增 `deploy_depth_controller.py`
- 实现 margin fallback
- 在 `lwdetr.py` 中增加部署态 controller 挂载接口

目标：

- 不接训练，只确保部署控制器可单独前向

### PR2：teacher 数据导出

内容：

- 新增 `distill_depth.py`
- 导出每张图在全部 depth 候选上的 latency / quality / utility

目标：

- 跑通 teacher dataset 导出

### PR3：蒸馏训练

内容：

- 训练 `DeployDepthController`
- 增加 `distill_depth` mode
- 落 `deploy_best.pth`

目标：

- 得到可推理 checkpoint

### PR4：部署评估

内容：

- 新增 `deploy_eval.py`
- 对比：
  - static baseline
  - PPO online
  - deploy controller

目标：

- 形成完整评估链

### PR5：部署接线与收尾

内容：

- 在 detector 推理路径中接通 deploy controller
- 输出最终 `mAP / latency / fallback ratio`

目标：

- 形成可上线的部署态推理路径

---

## 推荐先做的对象

优先顺序：

1. `large`
2. `medium`

原因：

- `large + light_conv` 已经出现“动态 depth 收益不明显”的现象
- 更适合先验证部署态蒸馏是否能真正减少控制开销

---

## 评估要求

最终至少比较四个对象：

- `static baseline detector`
- `PPO online controller`
- `distilled deploy controller`
- `oracle best-depth upper bound`

核心指标：

- `mAP50`
- `mAP50:95`
- `latency_ms_mean`
- `per_action_latency_ms`
- `fallback_ratio`
- `controller_overhead_ms`（若可拆）

---

## 结论

本方案的关键不是“让 PPO 更聪明”，而是：

- 用 PPO 找到策略
- 用蒸馏把策略压缩成真正可部署的极简控制器

对于当前 VibeRDP，只有这样才有机会让：

- depth 动态执行的收益
- 真正超过控制链本身的额外开销
