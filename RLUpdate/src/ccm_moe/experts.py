"""YOLO-Master 风格的轻量 CCM 专家族。

全部使用 GroupNorm，避免 Top-K 后 batch=1 / 小样本时 BatchNorm 统计失效。
专家差异体现在感受野与通道混合方式，便于 router 按图像复杂度分流。
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _safe_groups(num_channels: int, preferred: int = 8) -> int:
    channels = max(1, int(num_channels))
    groups = min(int(preferred), channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(1, groups)


class PointwiseExpert(nn.Module):
    """1×1 expand-project 专家：偏全局/通道混合，适合低复杂度图。"""

    def __init__(self, channels: int, expand_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = max(1, int(channels * expand_ratio))
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(_safe_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.GroupNorm(_safe_groups(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialDepthwiseExpert(nn.Module):
    """Depthwise 3×3 空间专家：捕捉局部纹理与小目标模式。"""

    def __init__(self, channels: int, expand_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = max(1, int(channels * expand_ratio))
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(_safe_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GroupNorm(_safe_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.GroupNorm(_safe_groups(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DilatedSpatialExpert(nn.Module):
    """空洞 DW 专家：更大感受野，服务中高复杂度场景。"""

    def __init__(self, channels: int, dilation: int = 2, expand_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = max(1, int(channels * expand_ratio))
        pad = int(dilation)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(_safe_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=pad, dilation=pad, groups=hidden, bias=False),
            nn.GroupNorm(_safe_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.GroupNorm(_safe_groups(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GhostStyleExpert(nn.Module):
    """Ghost 风格专家：主卷积 + cheap DW 分支，参数更省。"""

    def __init__(self, channels: int, ratio: int = 2) -> None:
        super().__init__()
        init_channels = max(1, math.ceil(channels / ratio))
        new_channels = init_channels * (ratio - 1)
        self.out_channels = channels
        self.primary = nn.Sequential(
            nn.Conv2d(channels, init_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_safe_groups(init_channels), init_channels),
            nn.SiLU(inplace=True),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, 3, padding=1, groups=init_channels, bias=False),
            nn.GroupNorm(_safe_groups(max(1, new_channels)), max(1, new_channels)) if new_channels > 0 else nn.Identity(),
            nn.SiLU(inplace=True) if new_channels > 0 else nn.Identity(),
        )
        self._new_channels = new_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary(x)
        if self._new_channels > 0:
            cheap = self.cheap(primary)
            out = torch.cat([primary, cheap], dim=1)
        else:
            out = primary
        return out[:, : self.out_channels]


def build_default_experts(channels: int, num_experts: int) -> nn.ModuleList:
    """按 YOLO-Master 多样性原则构造默认专家集合。

    专家顺序固定以便 checkpoint 对齐：pointwise / spatial / dilated / ghost，
    超出 4 个时循环复用空间与空洞专家变体。
    """
    if num_experts < 1:
        raise ValueError(f"num_experts must be >= 1, got {num_experts}")
    catalog = [
        lambda: PointwiseExpert(channels),
        lambda: SpatialDepthwiseExpert(channels),
        lambda: DilatedSpatialExpert(channels, dilation=2),
        lambda: GhostStyleExpert(channels),
        lambda: DilatedSpatialExpert(channels, dilation=3),
        lambda: SpatialDepthwiseExpert(channels, expand_ratio=1.5),
    ]
    experts: list[nn.Module] = []
    for index in range(int(num_experts)):
        experts.append(catalog[index % len(catalog)]())
    return nn.ModuleList(experts)


__all__ = [
    "DilatedSpatialExpert",
    "GhostStyleExpert",
    "PointwiseExpert",
    "SpatialDepthwiseExpert",
    "build_default_experts",
]
