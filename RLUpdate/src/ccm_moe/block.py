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
        self._last_topk_indices: torch.Tensor | None = None
        self._last_topk_weights: torch.Tensor | None = None

    @property
    def aux_loss(self) -> torch.Tensor | None:
        """训练态返回最近一次 forward 的 MoE 辅助损失；eval 为 None。"""
        return self._last_aux

    def routing_snapshot(self) -> dict[str, Any]:
        """诊断信息：usage / importance / top-k 等。"""
        snapshot = dict(self._last_snapshot)
        if self._last_topk_indices is not None:
            snapshot["topk_indices"] = self._last_topk_indices.cpu().tolist()
        if self._last_topk_weights is not None:
            snapshot["topk_weights"] = self._last_topk_weights.cpu().tolist()
        return snapshot

    def set_temperature(self, temperature: float) -> None:
        self.router.set_temperature(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.channels:
            raise ValueError(f"expected [B,{self.channels},H,W], got {tuple(x.shape)}")

        route = self.router(x, top_k=self.top_k)
        mixed = x.new_zeros(x.shape)

        # Dispatch only the samples that selected each expert.  Besides avoiding
        # needless kernels, index_add keeps the original dense weighted result.
        for expert_index, expert in enumerate(self.experts):
            selected_batch, selected_slot = torch.where(route.topk_indices.eq(expert_index))
            if selected_batch.numel() == 0:
                continue
            expert_output = expert(x.index_select(0, selected_batch))
            weights = route.topk_weights[selected_batch, selected_slot]
            contribution = expert_output * weights.reshape(-1, 1, 1, 1)
            mixed = mixed.index_add(0, selected_batch, contribution)

        if self.shared_expert is not None:
            mixed = mixed + self.shared_expert(x)

        self._last_topk_indices = route.topk_indices.detach()
        self._last_topk_weights = route.topk_weights.detach()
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
            self._last_snapshot = dict(breakdown)
        else:
            self._last_aux = None
            self._last_snapshot = {}

        return mixed


__all__ = ["CcmEsMoEBlock"]
