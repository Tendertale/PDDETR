# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""将单图像检测器执行与 PPO 轨迹批处理分离的辅助结构。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from RLUpdate.policy.catalog_context import CATALOG_CONTEXT_DIM


@dataclass(frozen=True)
class RLBatchConfig:
    """约束检测器 rollout 与 PPO 优化批次的配置。

    ``detector_rollout_batch_size`` 永远为 1，PPO 的 minibatch 只重组已经采集完成的
    转移，因而不会引入 batch 内 Pair 重分配开销。
    """
    detector_rollout_batch_size: int = 1
    rollout_steps_per_update: int = 64
    ppo_minibatch_size: int = 16

    def __post_init__(self) -> None:
        if int(self.detector_rollout_batch_size) != 1:
            raise ValueError(
                "detector_rollout_batch_size must be 1 to preserve one calibrated Pair execution per image"
            )
        if int(self.ppo_minibatch_size) < 1:
            raise ValueError("ppo_minibatch_size must be >= 1")
        if int(self.rollout_steps_per_update) < int(self.ppo_minibatch_size):
            raise ValueError("rollout_steps_per_update must be >= ppo_minibatch_size")


@dataclass(frozen=True)
class PPOTransition:
    """一张图像完成固定 Pair 执行后留下的最小 PPO 转移记录。"""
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
    critic_context: torch.Tensor | None = None


@dataclass(frozen=True)
class PPOMinibatch:
    """由多个已完成转移拼接而成的策略更新输入，不会再次执行检测器。"""
    state: torch.Tensor
    raw_action: torch.Tensor
    action: torch.Tensor
    old_log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    critic_context: torch.Tensor | None
    complexity_input: torch.Tensor | None
    complexity_spatial_shapes: torch.Tensor | None
    complexity_score: torch.Tensor | None
    complexity_target: torch.Tensor | None
    aux_target: torch.Tensor | None


class PPOTransitionBuffer:
    """保存并按需拼接轨迹，隔离 rollout 的顺序执行与 PPO 的批量更新。"""
    def __init__(self) -> None:
        self._items: list[PPOTransition] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, transition: PPOTransition) -> None:
        self._items.append(transition)

    def clear(self) -> None:
        self._items.clear()

    def as_minibatch(self) -> PPOMinibatch:
        """返回当前全部转移的拼接视图，供单次完整轨迹更新使用。"""
        if not self._items:
            raise ValueError("transition buffer is empty")
        return self._collate(list(self._items))

    def iter_minibatches(self, minibatch_size: int, shuffle: bool = True) -> Iterator[PPOMinibatch]:
        """按可选随机顺序产生 PPO 更新小批次，而不改变原始检测执行顺序。"""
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
        """产生带原轨迹索引的 PPO 小批次，便于将更新统计回写到对应转移。"""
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
        critic_context_values = [item.critic_context for item in transitions]
        critic_context = None
        if any(value is not None for value in critic_context_values):
            if not all(value is not None for value in critic_context_values):
                raise ValueError("critic_context is mixed present/missing across transitions")
            flattened_contexts = [
                value.reshape(-1) for value in critic_context_values if value is not None
            ]
            if any(value.numel() != CATALOG_CONTEXT_DIM for value in flattened_contexts):
                raise ValueError(
                    f"critic_context width must be {CATALOG_CONTEXT_DIM} for every transition"
                )
            critic_context = torch.stack(flattened_contexts)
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
            critic_context=critic_context,
            complexity_score=complexity_score,
            complexity_target=complexity_target,
            aux_target=aux_target,
        )
