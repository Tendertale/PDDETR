"""不依赖真实数据集的四档已标定 Pair 解析 smoke 测试。"""

from __future__ import annotations

import torch

from RLUpdate.catalog.models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    ActionCatalog,
    CatalogMetadata,
    CatalogPair,
    ObjectiveRoute,
    PairKey,
    RouteTierMap,
)
from RLUpdate.policy.router import TierInferencePolicy, TierRouter
from RLUpdate.runtime.controller import TierPairController


def run_tier_smoke() -> dict[str, int]:
    """将一个复杂度特征解析为合法固定 Pair，验证核心依赖装配而非模型精度。"""

    pairs = (
        CatalogPair(PairKey(1, 64), 0.45, 0.55, 0.42, 0.06, 1.0, 1.2, 4.0, True, False),
        CatalogPair(PairKey(1, 128), 0.47, 0.57, 0.44, 0.04, 1.5, 1.7, 2.7, True, False),
        CatalogPair(PairKey(2, 128), 0.49, 0.60, 0.46, 0.02, 2.0, 2.3, 2.0, True, False),
        CatalogPair(PairKey(3, 256), 0.51, 0.63, 0.49, 0.00, 3.0, 3.5, 1.0, True, False),
    )
    pair_ids = tuple(pair.key.pair_id for pair in pairs)
    catalog = ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=CatalogMetadata(
            model_size="medium",
            detector_artifact_hash="smoke-detector",
            precision="fp32",
            quantization_profile_hash=None,
            input_resolution=640,
            batch_size=1,
            device_fingerprint="smoke-device",
            runtime_name="pytorch",
            runtime_version="smoke",
            quality_source_hash="smoke-quality",
            latency_source_hash="smoke-latency",
        ),
        pairs=pairs,
        routes={route: RouteTierMap(route, pair_ids, 0.1, pair_ids[-1]) for route in ObjectiveRoute},
        catalog_hash="smoke-catalog",
    )
    router = TierRouter(feature_dim=4, hidden_dim=8)
    with torch.no_grad():
        router.actor.weight.zero_()
        router.actor.bias.copy_(torch.tensor([0.0, 0.0, 5.0, 0.0]))
    controller = TierPairController(
        agent=TierInferencePolicy(router).eval(),
        catalog=catalog,
        route=ObjectiveRoute.BALANCED,
        margin_threshold=0.0,
    ).eval()
    action, _, _, _ = controller.get_action(torch.ones((1, 4, 2, 2)), deterministic=True)
    return {
        "tier": int(action["executed_tier"].item()),
        "depth": int(action["depth"].item()),
        "query": int(action["query"].item()),
    }


__all__ = ["run_tier_smoke"]
