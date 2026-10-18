from __future__ import annotations

import pytest
import torch

from RLUpdate.catalog.models import ObjectiveRoute
from RLUpdate.policy.router import TierInferencePolicy, TierRouter
from RLUpdate.policy.tier_agent import TierPPOAgent
from RLUpdate.runtime.controller import TierPairController
from tests.policy.test_tier_agent import _catalog


def _controller(*, shifted: bool = False, margin_threshold: float = 0.15) -> TierPairController:
    agent = TierPPOAgent(feature_dim=4, hidden_dim=8)
    return TierPairController(
        agent=agent,
        catalog=_catalog(shifted=shifted),
        route=ObjectiveRoute.BALANCED,
        margin_threshold=margin_threshold,
    )


def test_deterministic_low_margin_promotes_one_tier() -> None:
    controller = _controller().eval()
    with torch.no_grad():
        controller.agent.router.actor.weight.zero_()
        controller.agent.router.actor.bias.zero_()

    action, _, _, _ = controller.get_action(torch.ones((1, 4, 2, 2)), deterministic=True)

    assert action["requested_tier"].item() == 0
    assert action["executed_tier"].item() == 1
    assert action["fallback_used"].item() is True
    assert action["depth"].item() == 1
    assert action["query"].item() == 128


def test_training_executes_sampled_tier_without_confidence_fallback() -> None:
    controller = _controller().train()
    action, _, _, _ = controller.get_action(torch.ones((1, 4, 2, 2)), deterministic=False)

    assert action["executed_tier"].item() == action["requested_tier"].item()
    assert action["fallback_used"].item() is False


def test_same_tier_can_resolve_to_different_device_pairs() -> None:
    controller_a = _controller(shifted=False).eval()
    controller_b = _controller(shifted=True).eval()
    for controller in (controller_a, controller_b):
        with torch.no_grad():
            controller.agent.router.actor.weight.zero_()
            controller.agent.router.actor.bias.copy_(torch.tensor([0.0, 0.0, 3.0, 0.0]))

    action_a, _, _, _ = controller_a.get_action(torch.ones((1, 4, 2, 2)), deterministic=True)
    action_b, _, _, _ = controller_b.get_action(torch.ones((1, 4, 2, 2)), deterministic=True)

    assert action_a["executed_tier"].item() == action_b["executed_tier"].item() == 2
    assert action_a["depth"].item() == action_b["depth"].item() == 2
    assert action_a["query"].item() == action_b["query"].item() == 128
    assert action_a["catalog_hash"] != action_b["catalog_hash"]


def test_controller_rejects_batch_reallocation() -> None:
    with pytest.raises(ValueError, match="batch_size=1"):
        _controller().get_action(torch.ones((2, 4, 2, 2)), deterministic=True)


def test_inference_controller_does_not_materialize_training_catalog_context(monkeypatch) -> None:
    router = TierRouter(feature_dim=4, hidden_dim=8)
    controller = TierPairController(
        agent=TierInferencePolicy(router).eval(),
        catalog=_catalog(shifted=False),
        route=ObjectiveRoute.BALANCED,
    ).eval()
    monkeypatch.setattr(
        "RLUpdate.runtime.controller.build_catalog_context",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("training context must not be built")),
    )

    action, _, _, _ = controller.get_action(torch.ones((1, 4, 2, 2)), deterministic=True)

    assert action["executed_tier"].shape == (1,)


def test_inference_policy_deterministic_path_skips_categorical_distribution(monkeypatch) -> None:
    policy = TierInferencePolicy(TierRouter(feature_dim=4, hidden_dim=8)).eval()
    with torch.no_grad():
        policy.router.actor.weight.zero_()
        policy.router.actor.bias.copy_(torch.tensor([0.0, 3.0, 0.0, 0.0]))
    monkeypatch.setattr(
        TierInferencePolicy,
        "_distribution",
        staticmethod(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("distribution must not be built"))),
    )

    output = policy.get_action(torch.ones((1, 4, 2, 2)), deterministic=True)

    assert output.tier.item() == 1
    assert output.log_prob.item() == 0.0
    assert output.entropy.item() == 0.0
