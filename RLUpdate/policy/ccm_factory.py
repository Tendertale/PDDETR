"""按 RouterArtifact 的显式配置复用既有 CCM 变体。"""

from __future__ import annotations

from torch import nn

from RLUpdate.catalog.models import TIER_COUNT
from RLUpdate.src.LightCCM import build_light_ccm
from RLUpdate.src.complexity import CountingComplexityModule


def build_existing_ccm(
    *,
    feature_dim: int,
    variant: str,
    hidden_channels: int | None,
    use_ccm: bool,
) -> nn.Module | None:
    """构建既有 CCM，但不改变卷积、池化或预训练语义。

    统一工厂可确保训练、评估和部署从相同配置重建 CCM，避免三处复制网络装配逻辑。
    """

    if not use_ccm:
        return None
    normalized = str(variant).strip().lower()
    if normalized == "baseline":
        return CountingComplexityModule(
            in_channels=int(feature_dim),
            hidden_channels=int(hidden_channels) if hidden_channels is not None else max(64, int(feature_dim) // 2),
            num_buckets=TIER_COUNT,
        )
    defaults = {"token_pool": 128, "light_conv": 64, "slim_dilated": 256}
    if normalized not in defaults:
        raise ValueError(f"unsupported CCM variant: {variant}")
    return build_light_ccm(
        normalized,
        in_channels=int(feature_dim),
        hidden_channels=int(hidden_channels) if hidden_channels is not None else defaults[normalized],
        num_buckets=TIER_COUNT,
    )
__all__ = ["build_existing_ccm"]
