"""YOLO-Master UltraEfficientRouter 思路的 CCM 侧轻量路由器。

机制对齐 YOLO-Master：
- 深度可分离卷积 + 通道压缩
- 大图先池化降采样
- 训练注入噪声；logits clamp + temperature softmax
- 全局 Top-K 选择专家，并返回 usage / importance / z-loss 指标
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _safe_groups(num_channels: int, preferred: int = 8) -> int:
    channels = max(1, int(num_channels))
    groups = min(int(preferred), channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(1, groups)


@dataclass(frozen=True)
class RouterOutput:
    """Top-K 路由结果与可选训练诊断量。"""

    topk_weights: torch.Tensor  # [B, K]
    topk_indices: torch.Tensor  # [B, K]
    router_probs: torch.Tensor  # [B, E] 全局专家概率
    router_logits: torch.Tensor  # [B, E]
    usage_frequency: torch.Tensor | None  # [E] train only
    importance: torch.Tensor | None  # [E] train only
    z_loss: torch.Tensor | None  # scalar train only


class CcmUltraEfficientRouter(nn.Module):
    """按输入特征图内容选择 Top-K CCM 专家。"""

    def __init__(
        self,
        in_channels: int,
        num_experts: int,
        *,
        top_k: int = 2,
        reduction: int = 16,
        noise_std: float = 1.0,
        temperature: float = 1.0,
        pool_scale: int = 8,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if not 1 <= int(top_k) <= int(num_experts):
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
        if reduction < 1:
            raise ValueError(f"reduction must be >= 1, got {reduction}")
        if pool_scale < 1:
            raise ValueError(f"pool_scale must be >= 1, got {pool_scale}")

        self.in_channels = int(in_channels)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.noise_std = float(noise_std)
        self.temperature = max(float(temperature), 1e-3)
        self.pool_scale = int(pool_scale)

        reduced = max(self.in_channels // int(reduction), 4)
        self.router = nn.Sequential(
            nn.Conv2d(self.in_channels, self.in_channels, 3, padding=1, groups=self.in_channels, bias=False),
            nn.GroupNorm(_safe_groups(self.in_channels, 8), self.in_channels),
            nn.SiLU(inplace=False),
            nn.Conv2d(self.in_channels, reduced, 1, bias=False),
            nn.GroupNorm(_safe_groups(reduced, 4), reduced),
            nn.SiLU(inplace=False),
            nn.Conv2d(reduced, self.num_experts, 1, bias=True),
        )

    def set_temperature(self, temperature: float) -> None:
        """训练日程可调用的温度退火入口。"""
        self.temperature = max(float(temperature), 1e-3)

    def forward(self, x: torch.Tensor, top_k: int | None = None) -> RouterOutput:
        if x.dim() != 4:
            raise ValueError(f"router input must be [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {x.shape[1]}")
        if not torch.isfinite(x).all():
            raise ValueError("router input contains NaN/Inf")

        batch = x.shape[0]
        height, width = int(x.shape[2]), int(x.shape[3])
        current_top_k = max(1, min(int(self.top_k if top_k is None else top_k), self.num_experts))

        if height > self.pool_scale and width > self.pool_scale:
            x_down = F.avg_pool2d(x, kernel_size=self.pool_scale, stride=self.pool_scale)
        else:
            x_down = x

        logits = self.router(x_down)  # [B, E, H', W']
        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        logits_clamped = logits.clamp(-30.0, 30.0)
        scaled = logits_clamped / self.temperature
        global_logits = scaled.float().mean(dim=(2, 3))  # [B, E]

        z_loss = None
        if self.training:
            z_loss = torch.logsumexp(global_logits, dim=1).pow(2).mean()

        weights = F.softmax(global_logits, dim=1).type_as(x)
        topk_vals, topk_indices = torch.topk(weights, current_top_k, dim=1)
        topk_vals = topk_vals / topk_vals.sum(dim=1, keepdim=True).clamp_min(1e-6)

        usage = None
        importance = None
        if self.training:
            importance = weights.mean(dim=0)
            one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).float()
            usage = one_hot.sum(dim=(0, 1)) / float(batch * current_top_k)

        return RouterOutput(
            topk_weights=topk_vals,
            topk_indices=topk_indices,
            router_probs=weights,
            router_logits=global_logits.type_as(x),
            usage_frequency=usage,
            importance=importance,
            z_loss=z_loss,
        )


__all__ = ["CcmUltraEfficientRouter", "RouterOutput"]
