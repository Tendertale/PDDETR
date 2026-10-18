"""将标定证据确定性地压缩为目标设备的 ActionCatalog。"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Mapping

from .models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    TIER_COUNT,
    ActionCatalog,
    CalibrationBundle,
    CatalogMetadata,
    CatalogPair,
    LatencyTable,
    ObjectiveRoute,
    PairKey,
    QualityTable,
    RouteConfig,
    RouteTierMap,
)


DEFAULT_AP_EPSILON = 0.001
DEFAULT_LATENCY_RATIO = 0.02
DEFAULT_QUERY_JUMP_RATIO = 0.10
# Absolute adjacent step and savings vs the full Pair (max depth × max query).
DEFAULT_JUMP_ABS_DELTA_MS = 0.2
DEFAULT_JUMP_MIN_SAVE_MS = 0.2

DEFAULT_ROUTE_CONFIGS: Mapping[ObjectiveRoute, RouteConfig] = MappingProxyType(
    {
        ObjectiveRoute.ACCURACY: RouteConfig(
            quality_weight=1.0,
            latency_weight=0.0,
            max_ap_drop=0.005,
        ),
        ObjectiveRoute.BALANCED: RouteConfig(
            quality_weight=0.5,
            latency_weight=0.5,
            max_ap_drop=0.010,
        ),
        ObjectiveRoute.LATENCY: RouteConfig(
            quality_weight=0.0,
            latency_weight=1.0,
            max_ap_drop=0.030,
        ),
    }
)


def join_calibration_tables(
    quality: QualityTable,
    latency: LatencyTable,
) -> CalibrationBundle:
    """只拼接身份相同且网格完全一致的两张表。

    不取交集是为了让漏测 Pair 立即暴露；否则 Catalog 看似可用，却无法证明其
    Pareto 与跳变边界覆盖的是同一个实验空间。
    """

    if quality.identity != latency.identity:
        raise ValueError("quality and latency identities do not match")
    quality_keys = set(quality.pairs)
    latency_keys = set(latency.pairs)
    if quality_keys != latency_keys:
        raise ValueError(
            "Pair grids are not aligned: "
            f"missing_latency={sorted(quality_keys - latency_keys)}, "
            f"missing_quality={sorted(latency_keys - quality_keys)}"
        )
    return CalibrationBundle(
        identity=quality.identity,
        quality=quality.pairs,
        latency=latency.pairs,
        quality_source_hash=quality.table_hash,
        latency_source_hash=latency.table_hash,
        device_fingerprint=latency.device_fingerprint,
        runtime_name=latency.runtime_name,
        runtime_version=latency.runtime_version,
        batch_size=latency.batch_size,
    )


def dominates(
    a: CatalogPair,
    b: CatalogPair,
    ap_epsilon: float,
    latency_ratio: float,
) -> bool:
    """在允许测量噪声的前提下判断 Pair ``a`` 是否支配 ``b``。"""

    if ap_epsilon < 0.0 or latency_ratio < 0.0:
        raise ValueError("Pareto tolerances must be nonnegative")
    quality_not_worse = a.ap >= b.ap - ap_epsilon
    latency_not_worse = a.latency_p50_ms <= b.latency_p50_ms * (1.0 + latency_ratio)
    quality_strict = a.ap > b.ap + ap_epsilon
    latency_strict = a.latency_p50_ms < b.latency_p50_ms * (1.0 - latency_ratio)
    return quality_not_worse and latency_not_worse and (quality_strict or latency_strict)


def allowed_drop(max_ap_drop: float, tier: int) -> float:
    """给较保守的高 tier 收紧 AP 损失上限，保持 tier 质量单调。"""
    if tier < 0 or tier >= TIER_COUNT:
        raise ValueError(f"tier must be in [0, {TIER_COUNT - 1}]")
    difficulty = tier / (TIER_COUNT - 1)
    return max_ap_drop * (1.0 - difficulty)


def choose_tier_pair(
    candidates: tuple[CatalogPair, ...],
    max_ap_drop: float,
    tier: int,
    ap_epsilon: float,
    *,
    minimum_ap: float | None = None,
) -> CatalogPair:
    """在一个 tier 的质量约束内选出最快、再按质量稳定排序的 Pair。"""
    feasible = [
        pair
        for pair in candidates
        if pair.ap_drop <= allowed_drop(max_ap_drop, tier) + ap_epsilon
        and (minimum_ap is None or pair.ap + ap_epsilon >= minimum_ap)
    ]
    if not feasible:
        raise ValueError(f"route has no feasible Pair for tier={tier}")
    return min(
        feasible,
        key=lambda pair: (
            pair.latency_p50_ms,
            -pair.ap,
            pair.latency_p95_ms,
            pair.key.depth,
            pair.key.query,
        ),
    )


def _select_reference(bundle: CalibrationBundle) -> PairKey:
    return max(
        bundle.quality,
        key=lambda key: (
            bundle.quality[key].ap,
            bundle.quality[key].ap50,
            -key.depth,
            -key.query,
        ),
    )


def _full_pair_key(pairs: Mapping[PairKey, object]) -> PairKey:
    """Full Pair is the heaviest grid corner: max depth, then max query."""
    if not pairs:
        raise ValueError("Pair grid must not be empty")
    return max(pairs, key=lambda key: (key.depth, key.query))


def _is_nonlinear_latency_step(
    previous_ms: float,
    current_ms: float,
    *,
    jump_latency_ratio: float,
    jump_abs_delta_ms: float,
) -> bool:
    baseline = previous_ms
    absolute_change = abs(current_ms - baseline)
    relative_change = absolute_change / baseline
    return relative_change >= jump_latency_ratio or absolute_change >= jump_abs_delta_ms


def _jump_boundary_keys(
    pairs: Mapping[PairKey, CatalogPair],
    jump_latency_ratio: float,
    *,
    jump_abs_delta_ms: float = DEFAULT_JUMP_ABS_DELTA_MS,
    jump_min_save_ms: float = DEFAULT_JUMP_MIN_SAVE_MS,
    full_pair_key: PairKey | None = None,
) -> set[PairKey]:
    """Mark both ends of a same-depth Query latency jump useful vs the full Pair.

    A step is a jump when adjacent Query at fixed depth changes nonlinearly
    (relative ratio or absolute ms) **and** the faster endpoint still saves at
    least ``jump_min_save_ms`` against the full grid corner ``(max D, max Q)``.
    Depth structure is left to Pareto/route selection; scanning depth here would
    mark nearly every Pair once per-layer steps exceed ~0.2 ms.
    """

    if jump_latency_ratio <= 0.0:
        raise ValueError("jump_latency_ratio must be positive")
    if jump_abs_delta_ms < 0.0 or jump_min_save_ms < 0.0:
        raise ValueError("jump absolute thresholds must be nonnegative")
    full_key = full_pair_key if full_pair_key is not None else _full_pair_key(pairs)
    if full_key not in pairs:
        raise ValueError(f"full PairKey missing from catalog pairs: {full_key.pair_id}")
    full_latency = pairs[full_key].latency_p50_ms
    save_ceiling = full_latency - jump_min_save_ms

    by_depth: dict[int, list[CatalogPair]] = {}
    for pair in pairs.values():
        by_depth.setdefault(pair.key.depth, []).append(pair)

    boundaries: set[PairKey] = set()
    for candidates in by_depth.values():
        ordered = sorted(candidates, key=lambda pair: pair.key.query)
        for previous, current in zip(ordered, ordered[1:]):
            if not _is_nonlinear_latency_step(
                previous.latency_p50_ms,
                current.latency_p50_ms,
                jump_latency_ratio=jump_latency_ratio,
                jump_abs_delta_ms=jump_abs_delta_ms,
            ):
                continue
            if min(previous.latency_p50_ms, current.latency_p50_ms) > save_ceiling:
                continue
            boundaries.add(previous.key)
            boundaries.add(current.key)
    return boundaries


def _catalog_pairs(
    bundle: CalibrationBundle,
    *,
    ap_epsilon: float,
    latency_ratio: float,
    jump_latency_ratio: float,
    jump_abs_delta_ms: float = DEFAULT_JUMP_ABS_DELTA_MS,
    jump_min_save_ms: float = DEFAULT_JUMP_MIN_SAVE_MS,
) -> tuple[dict[PairKey, CatalogPair], PairKey]:
    reference_key = _select_reference(bundle)
    reference_quality = bundle.quality[reference_key]
    reference_latency = bundle.latency[reference_key].latency_p50_ms
    full_key = _full_pair_key(bundle.latency)
    initial: dict[PairKey, CatalogPair] = {}
    for key in sorted(bundle.quality):
        quality = bundle.quality[key]
        latency = bundle.latency[key]
        initial[key] = CatalogPair(
            key=key,
            ap=quality.ap,
            ap50=quality.ap50,
            ap75=quality.ap75,
            ap_drop=max(reference_quality.ap - quality.ap, 0.0),
            latency_p50_ms=latency.latency_p50_ms,
            latency_p95_ms=latency.latency_p95_ms,
            speedup_vs_reference=reference_latency / latency.latency_p50_ms,
            is_pareto=False,
            is_jump_boundary=False,
        )
    pareto_keys = {
        candidate.key
        for candidate in initial.values()
        if not any(
            dominates(other, candidate, ap_epsilon, latency_ratio)
            for other in initial.values()
            if other.key != candidate.key
        )
    }
    jump_keys = _jump_boundary_keys(
        initial,
        jump_latency_ratio,
        jump_abs_delta_ms=jump_abs_delta_ms,
        jump_min_save_ms=jump_min_save_ms,
        full_pair_key=full_key,
    )
    return (
        {
            key: replace(
                pair,
                is_pareto=key in pareto_keys,
                is_jump_boundary=key in jump_keys,
            )
            for key, pair in initial.items()
        },
        reference_key,
    )


def _fastest_feasible_pair(
    pairs: tuple[CatalogPair, ...],
    route: RouteConfig,
    ap_epsilon: float,
) -> CatalogPair:
    return choose_tier_pair(
        pairs,
        max_ap_drop=route.max_ap_drop,
        tier=0,
        ap_epsilon=ap_epsilon,
    )


def _candidate_union(
    all_pairs: Mapping[PairKey, CatalogPair],
    reference_key: PairKey,
    route_configs: Mapping[ObjectiveRoute, RouteConfig],
    *,
    ap_epsilon: float,
    latency_ratio: float,
) -> tuple[CatalogPair, ...]:
    values = tuple(all_pairs.values())
    selected_keys = {reference_key}
    selected_keys.update(pair.key for pair in values if pair.is_pareto)
    selected_keys.update(pair.key for pair in values if pair.is_jump_boundary)
    for route in ObjectiveRoute:
        selected_keys.add(
            _fastest_feasible_pair(values, route_configs[route], ap_epsilon).key
        )

    latency_gate = route_configs[ObjectiveRoute.LATENCY].max_ap_drop
    retained: list[CatalogPair] = []
    for key in sorted(selected_keys):
        pair = all_pairs[key]
        if pair.ap_drop > latency_gate + ap_epsilon:
            continue
        significantly_dominated = any(
            dominates(other, pair, ap_epsilon, latency_ratio)
            for other in values
            if other.key != pair.key
        )
        if significantly_dominated and not pair.is_jump_boundary and pair.key != reference_key:
            continue
        retained.append(pair)
    if not retained:
        raise ValueError("candidate union is empty after calibration filtering")
    return tuple(retained)


def _build_route_map(
    route: ObjectiveRoute,
    route_config: RouteConfig,
    candidates: tuple[CatalogPair, ...],
    ap_epsilon: float,
) -> RouteTierMap:
    selected: list[CatalogPair] = []
    minimum_ap: float | None = None
    for tier in range(TIER_COUNT):
        selected_pair = choose_tier_pair(
            candidates,
            max_ap_drop=route_config.max_ap_drop,
            tier=tier,
            ap_epsilon=ap_epsilon,
            minimum_ap=minimum_ap,
        )
        selected.append(selected_pair)
        minimum_ap = selected_pair.ap
    return RouteTierMap(
        route=route,
        pair_ids_by_tier=tuple(pair.key.pair_id for pair in selected),
        max_ap_drop=route_config.max_ap_drop,
        fallback_pair_id=selected[-1].key.pair_id,
    )


def _validate_route_configs(route_configs: Mapping[ObjectiveRoute, RouteConfig]) -> None:
    if set(route_configs) != set(ObjectiveRoute):
        raise ValueError("route_configs must define accuracy, balanced, and latency routes")
    if any(not isinstance(config, RouteConfig) for config in route_configs.values()):
        raise ValueError("route_configs values must be RouteConfig instances")


def build_action_catalog(
    quality: QualityTable,
    latency: LatencyTable,
    *,
    route_configs: Mapping[ObjectiveRoute, RouteConfig] = DEFAULT_ROUTE_CONFIGS,
    ap_epsilon: float = DEFAULT_AP_EPSILON,
    latency_ratio: float = DEFAULT_LATENCY_RATIO,
    jump_latency_ratio: float = DEFAULT_QUERY_JUMP_RATIO,
    jump_abs_delta_ms: float = DEFAULT_JUMP_ABS_DELTA_MS,
    jump_min_save_ms: float = DEFAULT_JUMP_MIN_SAVE_MS,
) -> ActionCatalog:
    """构建四 tier、三 route 的设备 Catalog，而不训练设备专属 Router。

    Catalog 保留 Pareto Pair、延迟跳变边界、各 route 的最快可行 Pair 和质量参考
    Pair；因此新设备只需补测延迟，即可复用同一图像侧 Router。
    """

    if ap_epsilon < 0.0 or latency_ratio < 0.0:
        raise ValueError("catalog tolerances must be nonnegative")
    if jump_abs_delta_ms < 0.0 or jump_min_save_ms < 0.0:
        raise ValueError("jump absolute thresholds must be nonnegative")
    _validate_route_configs(route_configs)
    bundle = join_calibration_tables(quality, latency)
    all_pairs, reference_key = _catalog_pairs(
        bundle,
        ap_epsilon=ap_epsilon,
        latency_ratio=latency_ratio,
        jump_latency_ratio=jump_latency_ratio,
        jump_abs_delta_ms=jump_abs_delta_ms,
        jump_min_save_ms=jump_min_save_ms,
    )
    candidates = _candidate_union(
        all_pairs,
        reference_key,
        route_configs,
        ap_epsilon=ap_epsilon,
        latency_ratio=latency_ratio,
    )
    routes = {
        route: _build_route_map(route, route_configs[route], candidates, ap_epsilon)
        for route in ObjectiveRoute
    }
    metadata = CatalogMetadata(
        model_size=bundle.identity.model_size,
        detector_artifact_hash=bundle.identity.detector_artifact_hash,
        precision=bundle.identity.precision,
        quantization_profile_hash=bundle.identity.quantization_profile_hash,
        input_resolution=bundle.identity.input_resolution,
        batch_size=bundle.batch_size,
        device_fingerprint=bundle.device_fingerprint,
        runtime_name=bundle.runtime_name,
        runtime_version=bundle.runtime_version,
        quality_source_hash=bundle.quality_source_hash,
        latency_source_hash=bundle.latency_source_hash,
    )
    return ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=metadata,
        pairs=candidates,
        routes=routes,
        catalog_hash="unsealed",
    )
