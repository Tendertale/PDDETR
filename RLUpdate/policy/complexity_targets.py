"""由 COCO 标注构造、供 CCM 预训练和 TierPPO 共用的复杂度监督。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


def compute_image_complexity_from_targets(
    targets: Sequence[Mapping[str, torch.Tensor]],
) -> torch.Tensor:
    """将数量与尺寸分布压缩为连续复杂度分数，仅用于训练期辅助监督。"""

    scores: list[float] = []
    for target in targets:
        areas = target.get("area")
        if areas is None or areas.numel() == 0:
            scores.append(0.0)
            continue
        small = (areas < 1024).float()
        medium = ((areas >= 1024) & (areas < 9216)).float()
        large = (areas >= 9216).float()
        small_count = float(small.sum())
        medium_count = float(medium.sum())
        large_count = float(large.sum())
        total = small_count + medium_count + large_count
        if total <= 0.0:
            scores.append(0.0)
            continue
        effective_density = (
            small_count * 7.0 + medium_count * 2.0 + large_count
        ) / (total * 7.0)
        small_ratio = (small_count / total) ** 0.6
        count_factor = min(1.0, total / 10.0) ** 0.5
        scores.append(
            max(0.0, min(1.0, 0.3 * effective_density + 0.4 * small_ratio + 0.3 * count_factor))
        )
    return torch.tensor(scores, dtype=torch.float32)
