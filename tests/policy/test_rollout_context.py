from __future__ import annotations

import pytest
import torch

from RLUpdate.policy.catalog_context import CATALOG_CONTEXT_DIM
from RLUpdate.src.ppo import compute_gae
from RLUpdate.src.rollout import PPOTransition, PPOTransitionBuffer


def _transition(context: torch.Tensor | None) -> PPOTransition:
    return PPOTransition(
        state=torch.zeros((4, 2, 2)),
        raw_action=torch.tensor(1),
        action=torch.tensor(1),
        old_log_prob=torch.tensor(0.0),
        value=torch.tensor(0.0),
        reward=torch.tensor(1.0),
        done=torch.tensor(0.0),
        critic_context=context,
    )


def test_rollout_collates_exact_critic_context_width() -> None:
    buffer = PPOTransitionBuffer()
    buffer.add(_transition(torch.zeros(CATALOG_CONTEXT_DIM)))
    buffer.add(_transition(torch.ones(CATALOG_CONTEXT_DIM)))

    minibatch = buffer.as_minibatch()
    assert minibatch.critic_context is not None
    assert minibatch.critic_context.shape == (2, CATALOG_CONTEXT_DIM)


def test_rollout_rejects_mixed_context_and_ppo_rejects_nonfinite_values() -> None:
    buffer = PPOTransitionBuffer()
    buffer.add(_transition(torch.zeros(CATALOG_CONTEXT_DIM)))
    buffer.add(_transition(None))
    with pytest.raises(ValueError, match="mixed"):
        buffer.as_minibatch()

    with pytest.raises(ValueError, match="finite"):
        compute_gae(
            rewards=torch.tensor([float("nan")]),
            values=torch.tensor([0.0]),
            dones=torch.tensor([1.0]),
        )
