# ------------------------------------------------------------------------
#todo:当前 CCM 更像“用分割式 head 做图像级 summarization”。如果没有 ablation 证明这 3 层 dilated conv 明显优于 GAP + MLP 或 轻量 1-2 层 conv + pool，那默认应视为过设计
# ------------------------------------------------------------------------

"""DQ-DETR-inspired content complexity side-channel for RLUpdate.

CCM v2 (2026-05-13): 连续 embedding 回归替代 hard bucket 分类.
方案 B — 输出 8 维连续向量, 直接拼入 agent state encoder.
辅助 head 回归 size-weighted effective count + COCO small/medium ratios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ComplexityBuckets:
    """Object-count thresholds (保留用于日志和方案A备选)."""

    thresholds: tuple[int, ...] = (2, 5, 10)

    def __post_init__(self) -> None:
        if not self.thresholds:
            raise ValueError("thresholds must not be empty")
        previous = -1
        for threshold in self.thresholds:
            if int(threshold) <= previous:
                raise ValueError("thresholds must be strictly increasing")
            previous = int(threshold)

    @property
    def num_buckets(self) -> int:
        return len(self.thresholds) + 1


@dataclass(frozen=True)
class ComplexityOutput:
    """CCM v2 输出: 连续 embedding + 可选 aux_loss (hard bucket 已移除)."""

    embedding: torch.Tensor       # [B, embedding_dim] 连续向量
    score: torch.Tensor           # [B] 标量复杂度 (embedding mean), 用于日志
    aux_loss: torch.Tensor | None  # 辅助回归 MSE loss, 训练时从 targets 计算
    feature_map: torch.Tensor | None = None

    @property
    def logits(self) -> torch.Tensor:
        """兼容 CCM v1 测试口径：embedding 作为连续 logits 视图。"""
        return self.embedding

    @property
    def bucket(self) -> torch.Tensor:
        """兼容旧 bucket 分类接口，按 score 分段映射。"""
        score = self.score.detach().reshape(-1)
        normalized = score.sigmoid().clamp(0.0, 1.0 - torch.finfo(score.dtype).eps)
        bucket = torch.clamp((normalized * self.embedding.shape[1]).to(dtype=torch.long), min=0, max=self.embedding.shape[1] - 1)
        return bucket.reshape(self.score.shape)


def build_count_bucket_targets(counts: torch.Tensor, buckets: ComplexityBuckets) -> torch.Tensor:
    """Map object counts to inclusive threshold buckets (方案A 备选, 注释保留)."""

    counts = counts.reshape(-1).to(dtype=torch.long)
    targets = torch.zeros_like(counts)
    for threshold in buckets.thresholds:
        targets = targets + (counts > int(threshold)).to(dtype=torch.long)
    return targets


def map_complexity_bucket_to_query_budget(
    bucket: torch.Tensor,
    query_budgets: Sequence[int],
) -> torch.Tensor:
    """把复杂度 bucket 索引映射到 query budget 调度表。

    兼容旧测试与旧调用口径：bucket 已经是离散索引时，直接按位置取值。
    """
    budgets = tuple(int(value) for value in query_budgets)
    if not budgets:
        raise ValueError("query_budgets must not be empty")
    indices = bucket.to(dtype=torch.long).reshape(-1)
    if torch.any(indices < 0) or torch.any(indices >= len(budgets)):
        raise ValueError(
            f"bucket indices must be in [0, {len(budgets) - 1}], got {indices.tolist()}"
        )
    table = torch.tensor(budgets, dtype=torch.long, device=bucket.device)
    return table[indices].reshape(bucket.shape)


def compute_ccm_aux_targets(targets: list[dict]) -> torch.Tensor | None:
    """Compute CCM v2 aux regression targets from COCO GT targets.

    2026-05-20: shared by CCM forward, depth PPO, and mix rollout so PPO
    buffers store aux_target while the update step owns aux_loss construction.
    Returns [B, 3]: normalized_effective_count, small_ratio, medium_ratio.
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


# [方案A 备选] 多维联合分桶: effective_count × small_ratio → 联合 bucket
# 实现为独立函数, 注释保留. 通过运行时 config.ccm_mode 切换对比.
#
# def _build_multi_dim_bucket_targets(effective_counts, small_ratios, ...):
#     """3x3 joint bucketing for A/B comparison."""
#     ...


class CountingComplexityModule(nn.Module):
    """CCM v2: 连续 embedding 回归, 无 hard bucket, 无 CE loss (Plan Q6/Q7, 2026-05-13).

    [历史代码] CCM v1: 6 层膨胀卷积 → classifier(256,4) → CE(计数bucket).
    替换原因: 单峰分布导致大部分图挤在 bucket 2, 纯计数无法区分
    '5 个 large easy' vs '5 个 small hard'.
    """

    EMBEDDING_DIM = 8

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        num_buckets: int = 4,     # 保留兼容, v2 忽略
        embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be > 0, got {hidden_channels}")
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_buckets = int(num_buckets)                     #让推理时的 depth/query 联动能工作，保留旧的 bucket 语义兼容
        self.embedding_dim = int(num_buckets if embedding_dim is None else embedding_dim)
        self.proj_channels = 512
        self.proj = nn.Conv2d(self.in_channels, self.proj_channels, kernel_size=1)
        self.counter = self._make_dilated_stack((512, 256, 256), in_channels=self.proj_channels)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Linear(256, self.embedding_dim)       # 主输出
        self.aux_head = nn.Linear(self.embedding_dim, 3)          # 辅助回归: [eff_count, small_ratio, medium_ratio]
        self.complexity_head = nn.Linear(self.embedding_dim, 1)   # 直接预测 GT complexity (detach, 不回传 regressor)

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
        first_shape = torch.as_tensor(spatial_shapes, device=features.device)[0]
        height = int(first_shape[0].item())
        width = int(first_shape[1].item())
        token_count = height * width
        if token_count <= 0 or token_count > features.shape[1]:
            raise ValueError(f"invalid first spatial shape {(height, width)} for memory shape {tuple(features.shape)}")
        if features.shape[2] != self.in_channels:
            raise ValueError(f"Expected memory channel dim {self.in_channels}, got {features.shape[2]}")
        return features[:, :token_count, :].transpose(1, 2).reshape(features.shape[0], self.in_channels, height, width)

    def _compute_aux_targets(self, targets: list[dict]) -> torch.Tensor | None:
        """从 COCO GT targets 计算辅助回归目标.

        2026-05-20: delegate to shared PPO/CCM aux_target helper so mix and
        depth paths cannot diverge on target semantics.
        """
        return compute_ccm_aux_targets(targets)

    def forward(
        self,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor | Sequence[Sequence[int]] | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        feature_map = self._as_feature_map(features, spatial_shapes)
        if feature_map.shape[1] != self.in_channels:
            raise ValueError(f"Expected feature channels {self.in_channels}, got {feature_map.shape[1]}")
        encoded = self.counter(self.proj(feature_map))
        pooled = self.pool(encoded).flatten(1)
        embedding = self.regressor(pooled)               # [B, 8] 连续
        score = embedding.mean(dim=-1)                    # [B] 日志用标量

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


def reduce_query_budgets_for_buckets(
    query_budgets: Sequence[int],
    *,
    num_buckets: int,
) -> tuple[int, ...]:
    """把任意长度的 query 候选压缩成与复杂度 bucket 数一致的调度表。"""
    budgets = tuple(sorted({int(value) for value in query_budgets}))
    if not budgets:
        raise ValueError("query_budgets must not be empty")
    if num_buckets < 2:
        raise ValueError(f"num_buckets must be >= 2, got {num_buckets}")
    if len(budgets) < num_buckets:
        raise ValueError(
            f"Need at least {num_buckets} query budgets to cover complexity buckets, got {budgets}"
        )
    if len(budgets) == num_buckets:
        return budgets
    positions = torch.linspace(0, len(budgets) - 1, steps=num_buckets).round().to(dtype=torch.long).tolist()
    reduced = tuple(budgets[index] for index in positions)
    if len(set(reduced)) != len(reduced):
        raise ValueError(f"Reduced query budgets must stay unique, got {reduced} from {budgets}")
    return reduced
