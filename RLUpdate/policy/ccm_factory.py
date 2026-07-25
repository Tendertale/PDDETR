"""按 RouterArtifact 的显式配置复用既有 CCM 变体。"""

from __future__ import annotations

from torch import nn

from RLUpdate.catalog.models import TIER_COUNT
from RLUpdate.src.LightCCM import build_light_ccm
from RLUpdate.src.complexity import CountingComplexityModule

# 含 YOLO-Master 风格 ES-MoE 变体；别名 es_moe 与 es_moe_light_conv 等价。
_LIGHT_DEFAULTS = {
    "token_pool": 128,
    "light_conv": 64,
    "slim_dilated": 256,
    "es_moe_light_conv": 64,
    "es_moe": 64,
}


def build_existing_ccm(
    *,
    feature_dim: int,
    variant: str,
    hidden_channels: int | None,
    use_ccm: bool,
    num_experts: int = 4,
    top_k: int = 2,
) -> nn.Module | None:
    """构建 CCM（含 ES-MoE 变体），训练/评估/部署共用同一装配入口。"""

    if not use_ccm:
        return None
    normalized = str(variant).strip().lower()
    if normalized == "baseline":
        return CountingComplexityModule(
            in_channels=int(feature_dim),
            hidden_channels=int(hidden_channels) if hidden_channels is not None else max(64, int(feature_dim) // 2),
            num_buckets=TIER_COUNT,
        )
    if normalized not in _LIGHT_DEFAULTS:
        raise ValueError(f"unsupported CCM variant: {variant}")
    return build_light_ccm(
        normalized,
        in_channels=int(feature_dim),
        hidden_channels=int(hidden_channels) if hidden_channels is not None else _LIGHT_DEFAULTS[normalized],
        num_buckets=TIER_COUNT,
        num_experts=num_experts,
        top_k=top_k,
    )


__all__ = ["build_existing_ccm"]
