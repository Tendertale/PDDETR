from __future__ import annotations

import pytest

from RLUpdate.catalog.models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    ActionCatalog,
    CatalogMetadata,
    CatalogPair,
    ObjectiveRoute,
    PairKey,
    RouteConfig,
    RouteTierMap,
    TIER_COUNT,
)


def _pair(depth: int = 2, query: int = 128, ap: float = 0.49) -> CatalogPair:
    return CatalogPair(
        key=PairKey(depth, query),
        ap=ap,
        ap50=0.68,
        ap75=0.52,
        ap_drop=0.01,
        latency_p50_ms=4.0,
        latency_p95_ms=4.5,
        speedup_vs_reference=1.5,
        is_pareto=True,
        is_jump_boundary=False,
    )


def _metadata(batch_size: int = 1) -> CatalogMetadata:
    return CatalogMetadata(
        model_size="medium",
        detector_artifact_hash="detector-hash",
        precision="fp32",
        quantization_profile_hash=None,
        input_resolution=640,
        batch_size=batch_size,
        device_fingerprint="device-hash",
        runtime_name="pytorch",
        runtime_version="2.5.1",
        quality_source_hash="quality-hash",
        latency_source_hash="latency-hash",
    )


def _route(pair_id: str) -> RouteTierMap:
    return RouteTierMap(
        route=ObjectiveRoute.BALANCED,
        pair_ids_by_tier=(pair_id,) * TIER_COUNT,
        max_ap_drop=0.01,
        fallback_pair_id=pair_id,
    )


def test_pair_key_is_positive_and_stable() -> None:
    assert PairKey(2, 128).pair_id == "d2_q128"

    with pytest.raises(ValueError, match="positive"):
        PairKey(0, 128)


def test_catalog_resolves_exact_tier_pair() -> None:
    pair = _pair()
    catalog = ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=_metadata(),
        pairs=(pair,),
        routes={ObjectiveRoute.BALANCED: _route(pair.key.pair_id)},
        catalog_hash="test-hash",
    )

    assert catalog.resolve(ObjectiveRoute.BALANCED, 3) == pair

    with pytest.raises(ValueError, match="tier"):
        catalog.resolve(ObjectiveRoute.BALANCED, 4)


def test_catalog_canonicalizes_pair_order_and_rejects_unknown_pair() -> None:
    lower = _pair(depth=1, query=64, ap=0.40)
    higher = _pair(depth=2, query=128, ap=0.49)
    catalog = ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=_metadata(),
        pairs=(higher, lower),
        routes={ObjectiveRoute.BALANCED: _route(higher.key.pair_id)},
        catalog_hash="test-hash",
    )

    assert tuple(pair.key for pair in catalog.pairs) == (lower.key, higher.key)

    with pytest.raises(ValueError, match="unknown Pair"):
        ActionCatalog(
            schema_version=ACTION_CATALOG_SCHEMA_VERSION,
            metadata=_metadata(),
            pairs=(higher,),
            routes={
                ObjectiveRoute.BALANCED: RouteTierMap(
                    route=ObjectiveRoute.BALANCED,
                    pair_ids_by_tier=("d1_q64",) * TIER_COUNT,
                    max_ap_drop=0.01,
                    fallback_pair_id="d1_q64",
                )
            },
            catalog_hash="test-hash",
        )


def test_catalog_requires_batch_size_one_and_ordered_route_quality() -> None:
    with pytest.raises(ValueError, match="batch_size=1"):
        _metadata(batch_size=2)

    lower_quality = _pair(depth=1, query=64, ap=0.40)
    higher_quality = _pair(depth=2, query=128, ap=0.49)
    with pytest.raises(ValueError, match="nondecreasing"):
        ActionCatalog(
            schema_version=ACTION_CATALOG_SCHEMA_VERSION,
            metadata=_metadata(),
            pairs=(lower_quality, higher_quality),
            routes={
                ObjectiveRoute.BALANCED: RouteTierMap(
                    route=ObjectiveRoute.BALANCED,
                    pair_ids_by_tier=(
                        higher_quality.key.pair_id,
                        lower_quality.key.pair_id,
                        higher_quality.key.pair_id,
                        higher_quality.key.pair_id,
                    ),
                    max_ap_drop=0.01,
                    fallback_pair_id=higher_quality.key.pair_id,
                )
            },
            catalog_hash="test-hash",
        )


def test_route_config_requires_normalized_nonnegative_weights() -> None:
    RouteConfig(quality_weight=0.5, latency_weight=0.5, max_ap_drop=0.01)

    with pytest.raises(ValueError, match="sum to 1"):
        RouteConfig(quality_weight=0.5, latency_weight=0.4, max_ap_drop=0.01)

    with pytest.raises(ValueError, match="nonnegative"):
        RouteConfig(quality_weight=-0.1, latency_weight=1.1, max_ap_drop=0.01)
