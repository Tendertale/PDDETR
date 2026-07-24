"""仅供训练期 TierCritic 使用的 Catalog 上下文编码。"""

from __future__ import annotations

import torch
from torch import Tensor

from RLUpdate.catalog.models import ActionCatalog, ObjectiveRoute, TIER_COUNT


ROUTE_ORDER = (
    ObjectiveRoute.ACCURACY,
    ObjectiveRoute.BALANCED,
    ObjectiveRoute.LATENCY,
)
ROUTE_COUNT = len(ROUTE_ORDER)
PAIR_METRICS_PER_TIER = 3
CATALOG_CONTEXT_DIM = ROUTE_COUNT + TIER_COUNT * PAIR_METRICS_PER_TIER


def _normalize(value: float, minimum: float, maximum: float) -> float:
    span = maximum - minimum
    if span <= 0.0:
        return 0.0
    return (value - minimum) / span


def build_catalog_context(
    catalog: ActionCatalog,
    route: ObjectiveRoute | str,
    *,
    like: Tensor,
) -> Tensor:
    """把 route 与四个已解析 Pair 编码为 Critic 输入。

    Actor 永远不接收此向量，避免它把设备速度或 Pair 身份误当成图像复杂度特征，
    从而破坏跨设备复用 Router 的设计目标。
    """

    if not like.is_floating_point():
        raise ValueError("catalog context requires a floating-point reference tensor")
    try:
        normalized_route = ObjectiveRoute(route)
    except ValueError as error:
        raise ValueError(f"unknown ObjectiveRoute: {route}") from error
    if normalized_route not in catalog.routes:
        raise ValueError(f"route is not available in this catalog: {normalized_route.value}")
    route_map = catalog.routes[normalized_route]
    resolved = tuple(catalog.resolve(normalized_route, tier) for tier in range(TIER_COUNT))
    latency_values = [
        value
        for pair in resolved
        for value in (pair.latency_p50_ms, pair.latency_p95_ms)
    ]
    minimum_latency = min(latency_values)
    maximum_latency = max(latency_values)
    normalized_ap_denominator = max(route_map.max_ap_drop, 1e-12)
    values: list[float] = [
        1.0 if normalized_route is candidate else 0.0 for candidate in ROUTE_ORDER
    ]
    for pair in resolved:
        values.extend(
            (
                min(pair.ap_drop / normalized_ap_denominator, 1.0),
                _normalize(pair.latency_p50_ms, minimum_latency, maximum_latency),
                _normalize(pair.latency_p95_ms, minimum_latency, maximum_latency),
            )
        )
    if len(values) != CATALOG_CONTEXT_DIM:
        raise RuntimeError(
            f"catalog context width must be {CATALOG_CONTEXT_DIM}, got {len(values)}"
        )
    return torch.tensor(values, dtype=like.dtype, device=like.device)


def expand_catalog_context(context: Tensor, batch_size: int) -> Tensor:
    """将单个 Catalog 上下文扩展到 PPO minibatch，不改变内容。"""
    if context.dim() == 1:
        if context.numel() != CATALOG_CONTEXT_DIM:
            raise ValueError(
                f"catalog context width must be {CATALOG_CONTEXT_DIM}, got {context.numel()}"
            )
        return context.unsqueeze(0).expand(batch_size, -1)
    if context.dim() == 2 and context.shape == (batch_size, CATALOG_CONTEXT_DIM):
        return context
    raise ValueError(
        f"catalog context must be [{CATALOG_CONTEXT_DIM}] or "
        f"[{batch_size}, {CATALOG_CONTEXT_DIM}], got {tuple(context.shape)}"
    )
