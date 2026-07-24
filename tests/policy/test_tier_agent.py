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
from RLUpdate.policy.catalog_context import CATALOG_CONTEXT_DIM, build_catalog_context
from RLUpdate.policy.tier_agent import TIER_COUNT, TierPPOAgent


def _catalog(*, shifted: bool) -> ActionCatalog:
    pairs = (
        CatalogPair(
            key=PairKey(1, 64),
            ap=0.44 if shifted else 0.47,
            ap50=0.60,
            ap75=0.45,
            ap_drop=0.06 if shifted else 0.03,
            latency_p50_ms=1.0,
            latency_p95_ms=1.2,
            speedup_vs_reference=3.0,
            is_pareto=True,
            is_jump_boundary=False,
        ),
        CatalogPair(
            key=PairKey(1, 128),
            ap=0.48,
            ap50=0.63,
            ap75=0.48,
            ap_drop=0.02,
            latency_p50_ms=1.5 if not shifted else 1.1,
            latency_p95_ms=1.8,
            speedup_vs_reference=2.0,
            is_pareto=True,
            is_jump_boundary=False,
        ),
        CatalogPair(
            key=PairKey(2, 128),
            ap=0.49,
            ap50=0.65,
            ap75=0.50,
            ap_drop=0.01,
            latency_p50_ms=2.0,
            latency_p95_ms=2.4,
            speedup_vs_reference=1.5,
            is_pareto=True,
            is_jump_boundary=False,
        ),
        CatalogPair(
            key=PairKey(3, 256),
            ap=0.50,
            ap50=0.67,
            ap75=0.52,
            ap_drop=0.0,
            latency_p50_ms=3.0,
            latency_p95_ms=3.5,
            speedup_vs_reference=1.0,
            is_pareto=True,
            is_jump_boundary=False,
        ),
    )
    ids = tuple(pair.key.pair_id for pair in pairs)
    routes = {
        route: RouteTierMap(
            route=route,
            pair_ids_by_tier=ids,
            max_ap_drop=0.10,
            fallback_pair_id=ids[-1],
        )
        for route in ObjectiveRoute
    }
    return ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=CatalogMetadata(
            model_size="medium",
            detector_artifact_hash="detector-hash",
            precision="fp32",
            quantization_profile_hash=None,
            input_resolution=640,
            batch_size=1,
            device_fingerprint="device-b" if shifted else "device-a",
            runtime_name="pytorch",
            runtime_version="2.6.0",
            quality_source_hash="quality-hash",
            latency_source_hash="latency-b" if shifted else "latency-a",
        ),
        pairs=pairs,
        routes=routes,
        catalog_hash="catalog-b" if shifted else "catalog-a",
    )


def test_actor_is_four_way_and_catalog_independent_while_critic_uses_context() -> None:
    torch.manual_seed(0)
    agent = TierPPOAgent(feature_dim=4, hidden_dim=8).eval()
    image = torch.ones((1, 4, 2, 2))
    context_a = build_catalog_context(_catalog(shifted=False), ObjectiveRoute.BALANCED, like=image)
    context_b = build_catalog_context(_catalog(shifted=True), ObjectiveRoute.BALANCED, like=image)
    assert context_a.shape == (CATALOG_CONTEXT_DIM,)
    assert context_a.dtype is image.dtype
    assert not torch.equal(context_a, context_b)

    with torch.no_grad():
        first = agent.critic.network[0]
        last = agent.critic.network[2]
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0, agent.router.hidden_dim + 3] = 1.0
        last.weight.zero_()
        last.bias.zero_()
        last.weight[0, 0] = 1.0

    output_a = agent.get_action(image, catalog_context=context_a, deterministic=True)
    output_b = agent.get_action(image, catalog_context=context_b, deterministic=True)
    assert output_a.logits.shape == (1, TIER_COUNT)
    assert torch.equal(output_a.logits, output_b.logits)
    assert not torch.equal(output_a.value, output_b.value)


def test_critic_context_requires_exact_width() -> None:
    agent = TierPPOAgent(feature_dim=4, hidden_dim=8)
    embedding = torch.zeros((1, 8))
    try:
        agent.critic(embedding, torch.zeros((1, CATALOG_CONTEXT_DIM - 1)))
    except ValueError as error:
        assert "width" in str(error)
    else:
        raise AssertionError("TierCritic accepted a malformed catalog context")
