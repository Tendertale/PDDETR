# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Rollout helpers that keep detector execution single-image while PPO batches transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass(frozen=True)
class RLBatchConfig:
    detector_rollout_batch_size: int = 1
    rollout_steps_per_update: int = 64
    ppo_minibatch_size: int = 16

    def __post_init__(self) -> None:
        if int(self.detector_rollout_batch_size) != 1:
            raise ValueError(
                "detector_rollout_batch_size must be 1 to preserve per-image dynamic query/layer execution"
            )
        if int(self.ppo_minibatch_size) < 1:
            raise ValueError("ppo_minibatch_size must be >= 1")
        if int(self.rollout_steps_per_update) < int(self.ppo_minibatch_size):
            raise ValueError("rollout_steps_per_update must be >= ppo_minibatch_size")


@dataclass(frozen=True)
class PPOTransition:
    state: torch.Tensor
    raw_action: torch.Tensor
    action: torch.Tensor
    old_log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    complexity_input: torch.Tensor | None = None
    complexity_spatial_shapes: torch.Tensor | None = None
    complexity_score: torch.Tensor | None = None
    complexity_target: torch.Tensor | None = None
    aux_target: torch.Tensor | None = None


@dataclass(frozen=True)
class PPOMinibatch:
    state: torch.Tensor
    raw_action: torch.Tensor
    action: torch.Tensor
    old_log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    complexity_input: torch.Tensor | None
    complexity_spatial_shapes: torch.Tensor | None
    complexity_score: torch.Tensor | None
    complexity_target: torch.Tensor | None
    aux_target: torch.Tensor | None


class PPOTransitionBuffer:
    def __init__(self) -> None:
        self._items: list[PPOTransition] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, transition: PPOTransition) -> None:
        self._items.append(transition)

    def clear(self) -> None:
        self._items.clear()

    def as_minibatch(self) -> PPOMinibatch:
        if not self._items:
            raise ValueError("transition buffer is empty")
        return self._collate(list(self._items))

    def iter_minibatches(self, minibatch_size: int, shuffle: bool = True) -> Iterator[PPOMinibatch]:
        if minibatch_size < 1:
            raise ValueError("minibatch_size must be >= 1")
        if not self._items:
            return
        indices = torch.arange(len(self._items))
        if shuffle:
            indices = indices[torch.randperm(indices.numel())]
        for start in range(0, indices.numel(), minibatch_size):
            selected = [self._items[int(index)] for index in indices[start : start + minibatch_size]]
            yield self._collate(selected)

    def iter_indexed_minibatches(
        self,
        minibatch_size: int,
        shuffle: bool = True,
    ) -> Iterator[tuple[torch.Tensor, PPOMinibatch]]:
        if minibatch_size < 1:
            raise ValueError("minibatch_size must be >= 1")
        if not self._items:
            return
        indices = torch.arange(len(self._items))
        if shuffle:
            indices = indices[torch.randperm(indices.numel())]
        for start in range(0, indices.numel(), minibatch_size):
            batch_indices = indices[start : start + minibatch_size]
            selected = [self._items[int(index)] for index in batch_indices]
            yield batch_indices, self._collate(selected)

    def _collate(self, transitions: list[PPOTransition]) -> PPOMinibatch:
        complexity_inputs = [item.complexity_input for item in transitions]
        complexity_input = None
        if all(value is not None for value in complexity_inputs):
            complexity_input = torch.stack([value for value in complexity_inputs if value is not None])
        complexity_shapes = [item.complexity_spatial_shapes for item in transitions]
        complexity_spatial_shapes = None
        if all(value is not None for value in complexity_shapes):
            first_shape = complexity_shapes[0]
            if first_shape is not None:
                complexity_spatial_shapes = first_shape
        complexity_values = [item.complexity_score for item in transitions]
        complexity_score = None
        if all(value is not None for value in complexity_values):
            complexity_score = torch.stack([value.reshape(()) for value in complexity_values if value is not None])
        complexity_targets = [item.complexity_target for item in transitions]
        complexity_target = None
        if all(value is not None for value in complexity_targets):
            complexity_target = torch.stack(
                [value.reshape(()).to(dtype=torch.long) for value in complexity_targets if value is not None]
            )
        aux_targets = [item.aux_target for item in transitions]
        aux_target = None
        if all(value is not None for value in aux_targets):
            aux_target = torch.stack([value.reshape(-1) for value in aux_targets if value is not None])
        return PPOMinibatch(
            state=torch.stack([item.state for item in transitions]),
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            raw_action=torch.stack([item.raw_action.reshape(()) for item in transitions]),
            action=torch.stack([item.action.reshape(()) for item in transitions]),
            old_log_prob=torch.stack([item.old_log_prob.reshape(()) for item in transitions]),
            value=torch.stack([item.value.reshape(()) for item in transitions]),
            reward=torch.stack([item.reward.reshape(()) for item in transitions]),
            done=torch.stack([item.done.reshape(()) for item in transitions]),
            complexity_score=complexity_score,
            complexity_target=complexity_target,
            aux_target=aux_target,
        )
