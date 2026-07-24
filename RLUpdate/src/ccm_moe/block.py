"""CCM 内 ES-MoE 块：router + 专家混合 + aux。"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from RLUpdate.src.ccm_moe.experts import build_default_experts
from RLUpdate.src.ccm_moe.loss import compute_moe_aux_loss
from RLUpdate.src.ccm_moe.router import CcmUltraEfficientRouter


class CcmEsMoEBlock(nn.Module):
    """对 ``[B,C,H,W]`` 特征做 Top-K 专家混合，shape 保持不变。"""

    def __init__(
        self,
        channels: int,
        *,
        num_experts: int = 4,
        top_k: int = 2,
        noise_std: float = 1.0,
        temperature: float = 1.0,
        pool_scale: int = 8,
        balance_loss_coeff: float = 0.05,
        router_z_loss_coeff: float = 1e-3,
        use_shared_expert: bool = True,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        self.channels = int(channels)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.balance_loss_coeff = float(balance_loss_coeff)
        self.router_z_loss_coeff = float(router_z_loss_coeff)

        self.router = CcmUltraEfficientRouter(
            in_channels=self.channels,
            num_experts=self.num_experts,
            top_k=self.top_k,
            noise_std=noise_std,
            temperature=temperature,
            pool_scale=pool_scale,
        )
        self.experts = build_default_experts(self.channels, self.num_experts)
        self.shared_expert = (
            nn.Sequential(
                nn.Conv2d(self.channels, self.channels, 1, bias=False),
                nn.GroupNorm(1, self.channels),
                nn.SiLU(inplace=True),
            )
            if use_shared_expert
            else None
        )

        self._last_aux: torch.Tensor | None = None
        self._last_snapshot: dict[str, Any] = {}

    @property
    def aux_loss(self) -> torch.Tensor | None:
        """训练态返回最近一次 forward 的 MoE 辅助损失；eval 为 None。"""
        return self._last_aux

    def routing_snapshot(self) -> dict[str, Any]:
        """诊断信息：usage / importance / top-k 等。"""
        return dict(self._last_snapshot)

    def set_temperature(self, temperature: float) -> None:
        self.router.set_temperature(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.channels:
            raise ValueError(f"expected [B,{self.channels},H,W], got {tuple(x.shape)}")

        route = self.router(x, top_k=self.top_k)
        batch = x.shape[0]
        mixed = x.new_zeros(x.shape)

        # Dense Top-K combine：CCM 特征图小，实现简单且 batch=1 友好。
        for expert_index, expert in enumerate(self.experts):
            expert_out = expert(x)
            # weights for this expert across batch slots where it was selected
            slot_mask = route.topk_indices.eq(expert_index)  # [B, K]
            if not slot_mask.any():
                # Still run expert under training so unused params get zero grads
                # via multiply-by-zero path only when never selected: skip ok for
                # non-DDP single-GPU CCM; for stability always accumulate 0 * out.
                mixed = mixed + expert_out * 0.0
                continue
            weight = (route.topk_weights * slot_mask.to(route.topk_weights.dtype)).sum(dim=1)
            mixed = mixed + expert_out * weight.view(batch, 1, 1, 1)

        if self.shared_expert is not None:
            mixed = mixed + self.shared_expert(x)

        if self.training and route.usage_frequency is not None and route.importance is not None:
            aux, breakdown = compute_moe_aux_loss(
                router_probs=route.router_probs,
                usage_frequency=route.usage_frequency,
                z_loss=route.z_loss,
                num_experts=self.num_experts,
                balance_loss_coeff=self.balance_loss_coeff,
                router_z_loss_coeff=self.router_z_loss_coeff,
            )
            self._last_aux = aux
            self._last_snapshot = {
                **breakdown,
                "topk_indices": route.topk_indices.detach().cpu().tolist(),
                "topk_weights": route.topk_weights.detach().cpu().tolist(),
            }
        else:
            self._last_aux = None
            self._last_snapshot = {
                "topk_indices": route.topk_indices.detach().cpu().tolist(),
                "topk_weights": route.topk_weights.detach().cpu().tolist(),
            }

        return mixed


__all__ = ["CcmEsMoEBlock"]
