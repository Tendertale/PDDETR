# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""供独立 RLUpdate 训练使用的单策略 PPO 数学组件。

此模块只处理与检测器无关的轨迹损失，避免把策略优化细节混入固定 Pair 执行路径。
"""

from __future__ import annotations

import torch


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor | float = 0.0,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从已收集的单图像路由轨迹计算 GAE 优势与价值回报。

    检测器前向始终按 batch-size=1 执行；这里可以在轨迹收集后批量计算 PPO 数学量，
    不会重新分配图像或改变已测得的 Pair 语义。
    """
    rewards = rewards.reshape(-1)
    values = values.reshape(-1)
    dones = dones.reshape(-1).to(dtype=rewards.dtype, device=rewards.device)
    if rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError("rewards, values, and dones must have matching flattened shapes")
    _require_finite("rewards", rewards)
    _require_finite("values", values)
    _require_finite("dones", dones)
    next_value_tensor = torch.as_tensor(next_value, dtype=rewards.dtype, device=rewards.device).reshape(-1)
    if next_value_tensor.numel() != 1:
        raise ValueError("next_value must be scalar")
    _require_finite("next_value", next_value_tensor)
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    next_val = next_value_tensor.squeeze(0)
    for step in reversed(range(rewards.numel())):
        mask = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_val * mask - values[step]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[step] = gae
        next_val = values[step]
    return advantages, advantages + values


def ppo_clipped_actor_critic_loss(
    *,
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    values: torch.Tensor,
    entropy: torch.Tensor,
    clip_coef: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
) -> dict[str, torch.Tensor]:
    """计算带裁剪的 Actor-Critic PPO 损失及用于训练监控的统计量。

    旧策略概率来自实际执行的离散档位，裁剪限制单次更新幅度，以免路由器为追逐短期
    奖励而突然跨越多个已标定的性能节点。
    """
    new_log_prob = new_log_prob.reshape(-1)
    old_log_prob = old_log_prob.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    advantages = advantages.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    returns = returns.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    values = values.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    entropy = entropy.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    for name, tensor in (
        ("new_log_prob", new_log_prob),
        ("old_log_prob", old_log_prob),
        ("advantages", advantages),
        ("returns", returns),
        ("values", values),
        ("entropy", entropy),
    ):
        if tensor.shape != new_log_prob.shape:
            raise ValueError(f"{name} must have shape {tuple(new_log_prob.shape)}, got {tuple(tensor.shape)}")
        _require_finite(name, tensor)

    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    ratio = torch.exp(new_log_prob - old_log_prob)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages
    policy_loss = -torch.min(unclipped, clipped).mean()
    value_loss = 0.5 * (returns - values).pow(2).mean()
    entropy_loss = -entropy.mean()
    loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss
    with torch.no_grad():
        approx_kl = (old_log_prob - new_log_prob).mean()
        clip_fraction = ((ratio - 1.0).abs() > clip_coef).to(dtype=new_log_prob.dtype).mean()
    return {
        "loss": loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy_loss": entropy_loss,
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }
