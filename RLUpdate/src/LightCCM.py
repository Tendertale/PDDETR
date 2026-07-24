"""既有轻量 CCM 变体及其按配置构建入口。

这些变体保持独立于 Catalog 和 Pair 决策：它们只输出图像复杂度表征，确保更换设备
时无需改变 CCM 或重新训练 Router。
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from RLUpdate.src.complexity import ComplexityOutput, compute_ccm_aux_targets


def _resolve_embedding_dim(num_buckets: int, embedding_dim: int | None) -> int:
    """统一处理显式 embedding 维度与沿用桶数的默认行为。"""
    return int(num_buckets if embedding_dim is None else embedding_dim)


class TokenPoolCCM(nn.Module):
    """对 encoder token 直接做全局池化，再用小 MLP 生成复杂度 embedding。"""

    EMBEDDING_DIM = 8

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_buckets: int = 4,
        embedding_dim: int | None = None,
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
        self.mlp = nn.Sequential(
            nn.Linear(self.in_channels, self.hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_channels, self.embedding_dim),
        )
        self.aux_head = nn.Linear(self.embedding_dim, 3)
        self.complexity_head = nn.Linear(self.embedding_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        """对空间特征或 token 平均池化，输出轻量复杂度表征与可选辅助损失。"""
        del spatial_shapes
        if features.dim() == 4:
            pooled = features.mean(dim=(2, 3))
        elif features.dim() == 3:
            if features.shape[2] != self.in_channels:
                raise ValueError(f"Expected token dim {self.in_channels}, got {features.shape[2]}")
            pooled = features.mean(dim=1)
        else:
            raise ValueError(f"features must be [B,C,H,W] or [B,HW,C], got {tuple(features.shape)}")

        embedding = self.mlp(pooled)
        score = embedding.mean(dim=-1)

        aux_loss = None
        if targets is not None:
            aux_targets = compute_ccm_aux_targets(targets)
            if aux_targets is not None:
                aux_targets = aux_targets.to(device=embedding.device, dtype=embedding.dtype)
                aux_pred = self.aux_head(embedding)
                aux_loss = F.mse_loss(aux_pred, aux_targets) * 0.1

        return ComplexityOutput(
            embedding=embedding,
            score=score,
            aux_loss=aux_loss,
            feature_map=None,
        )


class LightConvCCM(nn.Module):
    """保留一层轻量卷积做最小空间聚合，再做池化和回归。"""

    EMBEDDING_DIM = 8

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_buckets: int = 4,
        embedding_dim: int | None = None,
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
        self.conv = nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        mlp_hidden = max(32, self.hidden_channels // 2)
        self.regressor = nn.Sequential(
            nn.Linear(self.hidden_channels, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, self.embedding_dim),
        )
        self.aux_head = nn.Linear(self.embedding_dim, 3)
        self.complexity_head = nn.Linear(self.embedding_dim, 1)

    def _as_feature_map(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None,
    ) -> torch.Tensor:
        """把 P4 特征或展平 memory 统一为卷积可消费的特征图。"""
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

    def forward(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        """执行轻量空间聚合并返回路由所需 embedding。"""
        feature_map = self._as_feature_map(features, spatial_shapes)
        conv_out = F.relu(self.conv(feature_map))
        pooled = self.pool(conv_out).flatten(1)
        embedding = self.regressor(pooled)
        score = embedding.mean(dim=-1)

        aux_loss = None
        if targets is not None:
            aux_targets = compute_ccm_aux_targets(targets)
            if aux_targets is not None:
                aux_targets = aux_targets.to(device=embedding.device, dtype=embedding.dtype)
                aux_pred = self.aux_head(embedding)
                aux_loss = F.mse_loss(aux_pred, aux_targets) * 0.1

        return ComplexityOutput(
            embedding=embedding,
            score=score,
            aux_loss=aux_loss,
            feature_map=conv_out,
        )


class SlimDilatedCCM(nn.Module):
    """保守回退版：保留 3 层膨胀卷积，但把通道数压缩。"""

    EMBEDDING_DIM = 8

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        num_buckets: int = 4,
        embedding_dim: int | None = None,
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
        self.proj_channels = self.hidden_channels
        mid_channels = max(64, self.hidden_channels // 2)
        self.proj = nn.Conv2d(self.in_channels, self.proj_channels, kernel_size=1)
        self.counter = nn.Sequential(
            nn.Conv2d(self.proj_channels, self.proj_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.proj_channels, mid_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Linear(mid_channels, self.embedding_dim)
        self.aux_head = nn.Linear(self.embedding_dim, 3)
        self.complexity_head = nn.Linear(self.embedding_dim, 1)

    def _as_feature_map(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None,
    ) -> torch.Tensor:
        """把 P4 特征或展平 memory 统一为膨胀卷积可消费的特征图。"""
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

    def forward(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        """以压缩的空洞卷积提取保守回退用的复杂度 embedding。"""
        feature_map = self._as_feature_map(features, spatial_shapes)
        encoded = self.counter(self.proj(feature_map))
        pooled = self.pool(encoded).flatten(1)
        embedding = self.regressor(pooled)
        score = embedding.mean(dim=-1)

        aux_loss = None
        if targets is not None:
            aux_targets = compute_ccm_aux_targets(targets)
            if aux_targets is not None:
                aux_targets = aux_targets.to(device=embedding.device, dtype=embedding.dtype)
                aux_pred = self.aux_head(embedding)
                aux_loss = F.mse_loss(aux_pred, aux_targets) * 0.1

        return ComplexityOutput(
            embedding=embedding,
            score=score,
            aux_loss=aux_loss,
            feature_map=feature_map,
        )


def build_light_ccm(
    variant: str,
    *,
    in_channels: int,
    hidden_channels: int,
    num_buckets: int,
    embedding_dim: int | None = None,
    num_experts: int = 4,
    top_k: int = 2,
) -> nn.Module:
    """按显式变体名创建既有轻量 CCM，避免训练与部署选择不同网络结构。"""
    normalized = str(variant).strip().lower()
    if normalized == "token_pool":
        return TokenPoolCCM(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_buckets=num_buckets,
            embedding_dim=embedding_dim,
        )
    if normalized == "light_conv":
        return LightConvCCM(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_buckets=num_buckets,
            embedding_dim=embedding_dim,
        )
    if normalized == "slim_dilated":
        return SlimDilatedCCM(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_buckets=num_buckets,
            embedding_dim=embedding_dim,
        )
    if normalized in {"es_moe_light_conv", "es_moe"}:
        from RLUpdate.src.ccm_moe import EsMoeLightConvCCM

        return EsMoeLightConvCCM(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_buckets=num_buckets,
            embedding_dim=embedding_dim,
            num_experts=num_experts,
            top_k=top_k,
        )
    raise ValueError(f"Unsupported LightCCM variant: {variant}")


def infer_light_ccm_variant(state: dict[str, torch.Tensor]) -> str | None:
    """从 checkpoint 键名识别轻量 CCM 变体，用于安全恢复已有权重。"""
    keys = set(state)
    if any(key.startswith("complexity_module.moe.") or key.startswith("moe.") for key in keys):
        return "es_moe_light_conv"
    if "complexity_module.mlp.0.weight" in state:
        return "token_pool"
    if "complexity_module.conv.weight" in state:
        return "light_conv"
    if "complexity_module.proj.weight" in state and "complexity_module.counter.0.weight" in state:
        return "slim_dilated"
    return None
