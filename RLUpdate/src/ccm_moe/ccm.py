"""ES-MoE LightConv CCM：用 YOLO-Master MoE 思路改造的复杂度模块。"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from RLUpdate.src.ccm_moe.block import CcmEsMoEBlock
from RLUpdate.src.complexity import ComplexityOutput, compute_ccm_aux_targets


def _resolve_embedding_dim(num_buckets: int, embedding_dim: int | None) -> int:
    return int(num_buckets if embedding_dim is None else embedding_dim)


class EsMoeLightConvCCM(nn.Module):
    """在 LightConv 路径上插入 ES-MoE，输出与既有 CCM 相同的 ComplexityOutput。

    流程::

        feature map -> stem 1x1 -> ES-MoE experts -> GAP -> MLP embedding
        训练时 aux = 0.1 * COCO-MSE + moe_balance_z
    """

    EMBEDDING_DIM = 8

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_buckets: int = 4,
        embedding_dim: int | None = None,
        *,
        num_experts: int = 4,
        top_k: int = 2,
        noise_std: float = 1.0,
        temperature: float = 1.0,
        balance_loss_coeff: float = 0.05,
        router_z_loss_coeff: float = 1e-3,
        moe_loss_coef: float = 1.0,
        use_shared_expert: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be > 0, got {hidden_channels}")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_buckets = int(num_buckets)
        self.embedding_dim = _resolve_embedding_dim(num_buckets, embedding_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.moe_loss_coef = float(moe_loss_coef)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, self.hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.moe = CcmEsMoEBlock(
            self.hidden_channels,
            num_experts=self.num_experts,
            top_k=self.top_k,
            noise_std=noise_std,
            temperature=temperature,
            balance_loss_coeff=balance_loss_coeff,
            router_z_loss_coeff=router_z_loss_coeff,
            use_shared_expert=use_shared_expert,
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        mlp_hidden = max(32, self.hidden_channels // 2)
        self.regressor = nn.Sequential(
            nn.Linear(self.hidden_channels, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, self.embedding_dim),
        )
        self.aux_head = nn.Linear(self.embedding_dim, 3)
        self.complexity_head = nn.Linear(self.embedding_dim, 1)
        self.last_loss_breakdown: dict[str, Any] = {}

    def set_temperature(self, temperature: float) -> None:
        self.moe.set_temperature(temperature)

    def routing_snapshot(self) -> dict[str, Any]:
        return self.moe.routing_snapshot()

    def _as_feature_map(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None,
    ) -> torch.Tensor:
        if features.dim() == 4:
            if features.shape[1] != self.in_channels:
                raise ValueError(f"Expected feature channels {self.in_channels}, got {features.shape[1]}")
            return features
        if features.dim() != 3:
            raise ValueError(f"features must be [B,C,H,W] or [B,HW,C], got {tuple(features.shape)}")
        if spatial_shapes is None:
            raise ValueError("spatial_shapes is required when features are flattened memory")
        first_shape = torch.as_tensor(spatial_shapes, device=features.device)[0]
        height = int(first_shape[0].item())
        width = int(first_shape[1].item())
        token_count = height * width
        if token_count <= 0 or token_count > features.shape[1]:
            raise ValueError(f"invalid spatial shape {(height, width)} for {features.shape[1]} tokens")
        if features.shape[2] != self.in_channels:
            raise ValueError(f"Expected channel dim {self.in_channels}, got {features.shape[2]}")
        return features[:, :token_count, :].transpose(1, 2).reshape(
            features.shape[0], self.in_channels, height, width
        )

    def _compute_aux_targets(self, targets: list[dict]) -> torch.Tensor | None:
        """与 CountingComplexityModule 对齐，便于 pretrain 复用。"""
        return compute_ccm_aux_targets(targets)

    def forward(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        feature_map = self._as_feature_map(features, spatial_shapes)
        stem_out = self.stem(feature_map)
        mixed = self.moe(stem_out)
        pooled = self.pool(mixed).flatten(1)
        embedding = self.regressor(pooled)
        score = embedding.mean(dim=-1)

        breakdown: dict[str, Any] = {}
        aux_loss: torch.Tensor | None = None

        if targets is not None:
            aux_targets = compute_ccm_aux_targets(targets)
            if aux_targets is not None:
                aux_targets = aux_targets.to(device=embedding.device, dtype=embedding.dtype)
                ccm_mse = F.mse_loss(self.aux_head(embedding), aux_targets) * 0.1
                aux_loss = ccm_mse
                breakdown["ccm_mse"] = float(ccm_mse.detach().item())

        if self.training and self.moe.aux_loss is not None:
            moe_term = self.moe.aux_loss * self.moe_loss_coef
            aux_loss = moe_term if aux_loss is None else aux_loss + moe_term
            snapshot = self.moe.routing_snapshot()
            breakdown.update(
                {
                    "moe_balance": snapshot.get("moe_balance", 0.0),
                    "moe_z": snapshot.get("moe_z", 0.0),
                    "moe_aux": snapshot.get("moe_aux", 0.0),
                }
            )
        elif not self.training:
            # Clear train-time residue so eval never reuses previous aux.
            self.moe._last_aux = None

        self.last_loss_breakdown = breakdown
        return ComplexityOutput(
            embedding=embedding,
            score=score,
            aux_loss=aux_loss,
            feature_map=mixed,
        )


__all__ = ["EsMoeLightConvCCM"]
