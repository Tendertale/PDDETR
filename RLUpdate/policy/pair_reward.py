"""由 Catalog 延迟和选中/参考 Pair 损失构成的纯 PPO 奖励。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from RLUpdate.catalog.models import RouteConfig


@dataclass(frozen=True)
class PairReward:
    reward: Tensor
    task_delta: Tensor
    quality_score: Tensor
    latency_score: Tensor
    quality_violation: Tensor


def compute_pair_reward(
    selected_loss: Tensor,
    reference_loss: Tensor,
    selected_latency_ms: float,
    reference_latency_ms: float,
    fastest_latency_ms: float,
    route: RouteConfig,
    quality_temperature: float,
    image_quality_tolerance: float,
    quality_penalty_coef: float,
    routing_overhead_ms: float = 0.0,
) -> PairReward:
    """为一个已执行 Pair 计算奖励，不在 PPO 中测量墙钟时间。

    墙钟时间会受数据加载、GPU 争用和日志影响；奖励只使用离线标定的 Pair 延迟，
    才能与目标设备的测量协议保持同一口径。``routing_overhead_ms`` 把 Router/CCM
    自身的一次前向开销计入选中 Pair 的有效延迟；参考 Pair 不经过路由，不加该项。
    """

    if quality_temperature <= 0.0:
        raise ValueError("quality_temperature must be positive")
    if image_quality_tolerance < 0.0 or quality_penalty_coef < 0.0:
        raise ValueError("quality tolerance and penalty coefficient must be nonnegative")
    if not math.isfinite(routing_overhead_ms) or routing_overhead_ms < 0.0:
        raise ValueError("routing_overhead_ms must be finite and nonnegative")
    latency_values = (
        selected_latency_ms,
        reference_latency_ms,
        fastest_latency_ms,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in latency_values):
        raise ValueError("catalog latency values must be finite positive values")
    if selected_loss.shape != reference_loss.shape:
        raise ValueError("selected_loss and reference_loss must have matching shapes")
    if not torch.isfinite(selected_loss).all() or not torch.isfinite(reference_loss).all():
        raise ValueError("detection losses must be finite")

    task_delta = (selected_loss - reference_loss).clamp_min(0.0)
    quality_score = torch.exp(-task_delta / float(quality_temperature))
    latency_range = max(reference_latency_ms - fastest_latency_ms, 1e-12)
    raw_saving_ms = max(reference_latency_ms - selected_latency_ms, 0.0)
    effective_overhead_ms = min(routing_overhead_ms, 0.15 * raw_saving_ms)
    latency_score_value = max(raw_saving_ms - effective_overhead_ms, 0.0) / latency_range
    latency_score = torch.full_like(task_delta, min(latency_score_value, 1.0))
    quality_violation = (task_delta - float(image_quality_tolerance)).clamp_min(0.0)
    reward = (
        route.quality_weight * quality_score
        + route.latency_weight * latency_score
        - float(quality_penalty_coef) * quality_violation
    )
    return PairReward(
        reward=reward,
        task_delta=task_delta,
        quality_score=quality_score,
        latency_score=latency_score,
        quality_violation=quality_violation,
    )
