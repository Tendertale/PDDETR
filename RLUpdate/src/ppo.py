# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Single-policy PPO helpers for independent RLUpdate training."""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor | float = 0.0,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    rewards = rewards.reshape(-1)
    values = values.reshape(-1)
    dones = dones.reshape(-1).to(dtype=rewards.dtype, device=rewards.device)
    if rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError("rewards, values, and dones must have matching flattened shapes")
    next_value_tensor = torch.as_tensor(next_value, dtype=rewards.dtype, device=rewards.device).reshape(-1)
    if next_value_tensor.numel() != 1:
        raise ValueError("next_value must be scalar")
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
    new_log_prob = new_log_prob.reshape(-1)
    old_log_prob = old_log_prob.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    advantages = advantages.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    returns = returns.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    values = values.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    entropy = entropy.reshape(-1).to(device=new_log_prob.device, dtype=new_log_prob.dtype)
    for name, tensor in (
        ("old_log_prob", old_log_prob),
        ("advantages", advantages),
        ("returns", returns),
        ("values", values),
        ("entropy", entropy),
    ):
        if tensor.shape != new_log_prob.shape:
            raise ValueError(f"{name} must have shape {tuple(new_log_prob.shape)}, got {tuple(tensor.shape)}")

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
