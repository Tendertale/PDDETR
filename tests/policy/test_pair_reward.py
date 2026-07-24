from __future__ import annotations

import pytest
import torch

from RLUpdate.catalog.models import RouteConfig
from RLUpdate.policy.pair_reward import compute_pair_reward


def _route() -> RouteConfig:
    return RouteConfig(quality_weight=0.5, latency_weight=0.5, max_ap_drop=0.01)


def test_pair_reward_uses_reference_loss_and_catalog_latency() -> None:
    reward = compute_pair_reward(
        selected_loss=torch.tensor([1.0]),
        reference_loss=torch.tensor([1.0]),
        selected_latency_ms=2.0,
        reference_latency_ms=4.0,
        fastest_latency_ms=2.0,
        route=_route(),
        quality_temperature=0.1,
        image_quality_tolerance=0.05,
        quality_penalty_coef=2.0,
    )
    assert reward.quality_score.item() == pytest.approx(1.0)
    assert reward.latency_score.item() == pytest.approx(1.0)
    assert reward.quality_violation.item() == pytest.approx(0.0)


def test_pair_reward_clamps_slow_pairs_and_penalizes_quality_violation() -> None:
    reward = compute_pair_reward(
        selected_loss=torch.tensor([1.3]),
        reference_loss=torch.tensor([1.0]),
        selected_latency_ms=5.0,
        reference_latency_ms=4.0,
        fastest_latency_ms=4.0,
        route=_route(),
        quality_temperature=0.1,
        image_quality_tolerance=0.05,
        quality_penalty_coef=2.0,
    )
    assert reward.latency_score.item() == pytest.approx(0.0)
    assert reward.quality_violation.item() == pytest.approx(0.25)
    assert reward.reward.item() < reward.quality_score.item()


def test_pair_reward_handles_zero_latency_range_and_rejects_bad_inputs() -> None:
    reward = compute_pair_reward(
        selected_loss=torch.tensor([1.0]),
        reference_loss=torch.tensor([1.0]),
        selected_latency_ms=4.0,
        reference_latency_ms=4.0,
        fastest_latency_ms=4.0,
        route=_route(),
        quality_temperature=0.1,
        image_quality_tolerance=0.0,
        quality_penalty_coef=0.0,
    )
    assert reward.latency_score.item() == pytest.approx(0.0)

    with pytest.raises(ValueError, match="finite"):
        compute_pair_reward(
            selected_loss=torch.tensor([float("nan")]),
            reference_loss=torch.tensor([1.0]),
            selected_latency_ms=2.0,
            reference_latency_ms=4.0,
            fastest_latency_ms=2.0,
            route=_route(),
            quality_temperature=0.1,
            image_quality_tolerance=0.0,
            quality_penalty_coef=0.0,
        )
    with pytest.raises(ValueError, match="positive"):
        compute_pair_reward(
            selected_loss=torch.tensor([1.0]),
            reference_loss=torch.tensor([1.0]),
            selected_latency_ms=0.0,
            reference_latency_ms=4.0,
            fastest_latency_ms=2.0,
            route=_route(),
            quality_temperature=0.1,
            image_quality_tolerance=0.0,
            quality_penalty_coef=0.0,
        )
