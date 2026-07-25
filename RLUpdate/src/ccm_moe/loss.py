"""YOLO-Master / Switch-GShard 风格的 MoE 辅助损失（CCM 精简版）。"""

from __future__ import annotations

from typing import Any

import torch


def compute_moe_aux_loss(
    *,
    router_probs: torch.Tensor,
    usage_frequency: torch.Tensor,
    z_loss: torch.Tensor | None,
    num_experts: int,
    balance_loss_coeff: float = 0.05,
    router_z_loss_coeff: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """计算 balance + z-loss，并返回可日志化的分项。

    balance 采用 ``N * sum(importance * usage)``：
    - importance = mean(router_probs) 保留对 router 的梯度；
    - usage 使用离散 Top-K 频率并 detach。
    """
    if router_probs.dim() != 2 or router_probs.shape[1] != int(num_experts):
        raise ValueError(f"router_probs must be [B, {num_experts}], got {tuple(router_probs.shape)}")
    if usage_frequency.numel() != int(num_experts):
        raise ValueError(f"usage_frequency must have {num_experts} entries")

    importance = router_probs.float().mean(dim=0)
    importance = importance / importance.sum().clamp_min(1e-6)
    usage = usage_frequency.float().detach()
    usage = usage / usage.sum().clamp_min(1e-6)

    balance = float(num_experts) * torch.sum(importance * usage)
    z_term = z_loss.float() if z_loss is not None else balance.new_zeros(())
    total = float(balance_loss_coeff) * balance + float(router_z_loss_coeff) * z_term
    if not torch.isfinite(total):
        total = torch.zeros((), device=router_probs.device, dtype=router_probs.dtype)

    breakdown = {
        "moe_balance": float(balance.detach().item()),
        "moe_z": float(z_term.detach().item()) if z_loss is not None else 0.0,
        "moe_aux": float(total.detach().item()),
        "usage": usage.detach().cpu().tolist(),
        "importance": importance.detach().cpu().tolist(),
    }
    return total.type_as(router_probs), breakdown


__all__ = ["compute_moe_aux_loss"]
