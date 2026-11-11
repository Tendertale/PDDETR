"""供已标定 TierPPO 复用的 Encoder 特征复杂度侧通道。

CCM 只为每张图像提取路由状态；它不直接选择 ``(D,Q)``，实际 Pair 始终由 Catalog
将抽象档位映射得到，从而保留设备相关的部署边界。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn



@dataclass(frozen=True)
class ComplexityOutput:
    """连续复杂度嵌入、日志分数及可选的监督辅助损失。"""

    embedding: torch.Tensor       # [B, embedding_dim] 连续向量
    score: torch.Tensor           # [B] 标量复杂度 (embedding mean), 用于日志
    aux_loss: torch.Tensor | None  # 辅助回归 MSE loss, 训练时从 targets 计算
    feature_map: torch.Tensor | None = None

def first_spatial_shape(
    spatial_shapes: torch.Tensor | Sequence[Sequence[int]],
) -> tuple[int, int]:
    """读取第一层特征的 ``(H, W)``，避免为非计算用途搬运 device 张量。"""
    if torch.is_tensor(spatial_shapes):
        first = spatial_shapes[0]
        if first.device.type == "cpu":
            return int(first[0]), int(first[1])
        values = first.tolist()
        return int(values[0]), int(values[1])
    return int(spatial_shapes[0][0]), int(spatial_shapes[0][1])


def compute_ccm_aux_targets(targets: list[dict]) -> torch.Tensor | None:
    """从 COCO 标注计算 CCM v2 的辅助回归目标。

    CCM 预训练和 TierPPO 共用此函数，确保两阶段遵循完全相同的图像复杂度监督口径。
    返回 ``[B, 3]``：归一化有效目标数、小目标比例和中目标比例。
    """
    if not targets:
        return None
    batch_targets = []
    for target in targets:
        areas = target.get("area")
        if areas is None or areas.numel() == 0:
            batch_targets.append([0.0, 0.0, 0.0])
            continue
        small = (areas < 1024).float()
        medium = ((areas >= 1024) & (areas < 9216)).float()
        large = (areas >= 9216).float()
        effective_count = (small * 2.0 + medium * 1.0 + large * 0.5).sum()
        total = max(1, areas.numel())
        batch_targets.append([
            float(effective_count / (total * 2.0)),
            float(small.sum() / total),
            float(medium.sum() / total),
        ])
    return torch.tensor(batch_targets, dtype=torch.float32)


class CountingComplexityModule(nn.Module):
    """现有的空洞卷积 CCM，以连续嵌入表达图像复杂度。

    保持既有 CCM 结构不变，只将其输出作为四档路由器的输入，避免本轮修改扩大为
    复杂度模块或量化模块的重新设计。
    """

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
        self.embedding_dim = int(num_buckets if embedding_dim is None else embedding_dim)
        self.proj_channels = self.hidden_channels
        mid_channels = max(16, self.hidden_channels // 2)
        self.proj = nn.Conv2d(self.in_channels, self.proj_channels, kernel_size=1)
        self.counter = self._make_dilated_stack(
            (self.hidden_channels, mid_channels, mid_channels),
            in_channels=self.proj_channels,
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Linear(mid_channels, self.embedding_dim)
        self.aux_head = nn.Linear(self.embedding_dim, 3)
        self.complexity_head = nn.Linear(self.embedding_dim, 1)

    def _make_dilated_stack(
        self,
        channels: Sequence[int],
        *,
        in_channels: int,
        dilation: int = 2,
    ) -> nn.Sequential:
        layers = []
        current_channels = int(in_channels)
        for next_channels in channels:
            layers.append(
                nn.Conv2d(
                    current_channels,
                    int(next_channels),
                    kernel_size=3,
                    padding=int(dilation),
                    dilation=int(dilation),
                )
            )
            layers.append(nn.ReLU(inplace=True))
            current_channels = int(next_channels)
        return nn.Sequential(*layers)

    def _as_feature_map(self, features: torch.Tensor, spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None) -> torch.Tensor:
        if features.dim() == 4:
            return features
        if features.dim() != 3:
            raise ValueError(f"features must be [B,C,H,W] or [B,HW,C], got {tuple(features.shape)}")
        if spatial_shapes is None:
            raise ValueError("spatial_shapes is required when features are flattened memory")
        height, width = first_spatial_shape(spatial_shapes)
        token_count = height * width
        if token_count <= 0 or token_count > features.shape[1]:
            raise ValueError(f"invalid first spatial shape {(height, width)} for memory shape {tuple(features.shape)}")
        if features.shape[2] != self.in_channels:
            raise ValueError(f"Expected memory channel dim {self.in_channels}, got {features.shape[2]}")
        return features[:, :token_count, :].transpose(1, 2).reshape(features.shape[0], self.in_channels, height, width)

    def _compute_aux_targets(self, targets: list[dict]) -> torch.Tensor | None:
        """委托共享函数生成 COCO 辅助目标，避免预训练与 PPO 目标定义漂移。"""
        return compute_ccm_aux_targets(targets)

    def forward(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        """从 P4 特征或展平 Encoder memory 提取连续复杂度状态。

        训练传入标注时额外输出辅助损失；评估和部署不需要标注，因此不会依赖监督信息。
        """
        feature_map = self._as_feature_map(features, spatial_shapes)
        if feature_map.shape[1] != self.in_channels:
            raise ValueError(f"Expected feature channels {self.in_channels}, got {feature_map.shape[1]}")
        encoded = self.counter(self.proj(feature_map))
        pooled = self.pool(encoded).flatten(1)
        embedding = self.regressor(pooled)
        score = embedding.mean(dim=-1)

        aux_loss = None
        if targets is not None:
            aux_targets = self._compute_aux_targets(targets)
            if aux_targets is not None:
                aux_targets = aux_targets.to(device=embedding.device)
                pred = self.aux_head(embedding)  # gradient flows through regressor into conv stack
                aux_loss = F.mse_loss(pred, aux_targets) * 0.1

        return ComplexityOutput(
            embedding=embedding,
            score=score,
            aux_loss=aux_loss,
            feature_map=feature_map,
        )
