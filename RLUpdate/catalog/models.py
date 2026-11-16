"""标定工件的不可变领域模型。

质量与延迟指标必须同时携带检测器、精度和输入协议身份；否则服务器质量标定可能被
静默地拼接到另一份设备延迟数据上，论文中的性能结论将失去可追溯性。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, TypeVar


ACTION_CATALOG_SCHEMA_VERSION = 3
CALIBRATION_TABLE_SCHEMA_VERSION = 1
TIER_COUNT = 4

_FLOAT_TOLERANCE = 1e-9
_MetricValue = TypeVar("_MetricValue")


def _require_nonempty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")
    return value


def _require_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _require_nonnegative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a nonnegative integer")
    return value


def _require_finite(value: object, field_name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite")
    if positive and numeric <= 0.0:
        raise ValueError(f"{field_name} must be positive")
    if not positive and numeric < 0.0:
        raise ValueError(f"{field_name} must be nonnegative")
    return numeric


def _freeze_pair_mapping(
    pairs: Mapping["PairKey", _MetricValue],
    expected_value_type: type[_MetricValue],
    field_name: str,
) -> Mapping["PairKey", _MetricValue]:
    if not isinstance(pairs, Mapping) or not pairs:
        raise ValueError(f"{field_name} must be a nonempty mapping")

    normalized: dict[PairKey, _MetricValue] = {}
    for key, value in pairs.items():
        if not isinstance(key, PairKey):
            raise ValueError(f"{field_name} keys must be PairKey instances")
        if not isinstance(value, expected_value_type):
            raise ValueError(
                f"{field_name}[{key.pair_id}] must be {expected_value_type.__name__}"
            )
        normalized[key] = value
    return MappingProxyType(dict(sorted(normalized.items())))


class ObjectiveRoute(str, Enum):
    """Catalog 的三种目标偏好；route 决定 tier 到 Pair 的解析方式。"""
    ACCURACY = "accuracy"
    BALANCED = "balanced"
    LATENCY = "latency"


@dataclass(frozen=True, order=True)
class PairKey:
    """一个不可拆分的解码器配置 `(D,Q)`，而不是两个独立动作。"""
    depth: int
    query: int

    def __post_init__(self) -> None:
        _require_positive_int(self.depth, "depth")
        _require_positive_int(self.query, "query")

    @property
    def pair_id(self) -> str:
        return f"d{self.depth}_q{self.query}"


@dataclass(frozen=True)
class QualityMetrics:
    """服务器验证协议下，一个 Pair 的 COCO 质量观测值。"""
    ap: float
    ap50: float
    ap75: float

    def __post_init__(self) -> None:
        _require_finite(self.ap, "ap")
        _require_finite(self.ap50, "ap50")
        _require_finite(self.ap75, "ap75")


@dataclass(frozen=True)
class LatencyMetrics:
    """目标设备上 batch=1 固定 Pair 前向的延迟观测值。"""
    eval_latency_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    fps: float
    latency_mean_ms: float | None = None

    def __post_init__(self) -> None:
        eval_latency = _require_finite(
            self.eval_latency_ms, "eval_latency_ms", positive=True
        )
        latency_p50 = _require_finite(
            self.latency_p50_ms, "latency_p50_ms", positive=True
        )
        latency_p95 = _require_finite(
            self.latency_p95_ms, "latency_p95_ms", positive=True
        )
        _require_finite(self.fps, "fps", positive=True)
        mean = latency_p50 if self.latency_mean_ms is None else _require_finite(
            self.latency_mean_ms, "latency_mean_ms", positive=True
        )
        if not math.isclose(
            eval_latency,
            latency_p50,
            rel_tol=_FLOAT_TOLERANCE,
            abs_tol=_FLOAT_TOLERANCE,
        ):
            raise ValueError("eval_latency_ms must equal latency_p50_ms")
        if latency_p95 < latency_p50:
            raise ValueError("latency_p95_ms must be at least latency_p50_ms")
        object.__setattr__(self, "latency_mean_ms", mean)


@dataclass(frozen=True)
class CalibrationIdentity:
    """可跨质量表和延迟表比较的检测器/精度/分辨率身份。"""
    model_size: str
    detector_artifact_hash: str
    precision: str
    quantization_profile_hash: str | None
    input_resolution: int

    def __post_init__(self) -> None:
        _require_nonempty_string(self.model_size, "model_size")
        _require_nonempty_string(self.detector_artifact_hash, "detector_artifact_hash")
        _require_nonempty_string(self.precision, "precision")
        if self.quantization_profile_hash is not None:
            _require_nonempty_string(
                self.quantization_profile_hash, "quantization_profile_hash"
            )
        _require_positive_int(self.input_resolution, "input_resolution")


@dataclass(frozen=True)
class QualityTable:
    """同一检测器工件的完整 Pair 网格质量表。"""
    schema_version: int
    identity: CalibrationIdentity
    dataset_name: str
    dataset_split: str
    dataset_protocol_hash: str
    postprocess_hash: str
    num_images: int
    pairs: Mapping[PairKey, QualityMetrics]
    table_hash: str

    def __post_init__(self) -> None:
        if self.schema_version != CALIBRATION_TABLE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported QualityTable schema version: {self.schema_version}"
            )
        if not isinstance(self.identity, CalibrationIdentity):
            raise ValueError("identity must be a CalibrationIdentity")
        _require_nonempty_string(self.dataset_name, "dataset_name")
        _require_nonempty_string(self.dataset_split, "dataset_split")
        _require_nonempty_string(self.dataset_protocol_hash, "dataset_protocol_hash")
        _require_nonempty_string(self.postprocess_hash, "postprocess_hash")
        _require_positive_int(self.num_images, "num_images")
        _require_nonempty_string(self.table_hash, "table_hash")
        object.__setattr__(
            self,
            "pairs",
            _freeze_pair_mapping(self.pairs, QualityMetrics, "quality pairs"),
        )


@dataclass(frozen=True)
class LatencyTable:
    """同一 Pair 网格在一个目标设备上的延迟表。"""
    schema_version: int
    identity: CalibrationIdentity
    device_fingerprint: str
    runtime_name: str
    runtime_version: str
    batch_size: int
    warmup_iters: int
    measure_iters: int
    timing_scope: str
    pairs: Mapping[PairKey, LatencyMetrics]
    table_hash: str

    def __post_init__(self) -> None:
        if self.schema_version != CALIBRATION_TABLE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported LatencyTable schema version: {self.schema_version}"
            )
        if not isinstance(self.identity, CalibrationIdentity):
            raise ValueError("identity must be a CalibrationIdentity")
        _require_nonempty_string(self.device_fingerprint, "device_fingerprint")
        _require_nonempty_string(self.runtime_name, "runtime_name")
        _require_nonempty_string(self.runtime_version, "runtime_version")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size != 1:
            raise ValueError(
                f"LatencyTable requires batch_size=1, got {self.batch_size}"
            )
        _require_nonnegative_int(self.warmup_iters, "warmup_iters")
        _require_positive_int(self.measure_iters, "measure_iters")
        _require_nonempty_string(self.timing_scope, "timing_scope")
        _require_nonempty_string(self.table_hash, "table_hash")
        object.__setattr__(
            self,
            "pairs",
            _freeze_pair_mapping(self.pairs, LatencyMetrics, "latency pairs"),
        )


@dataclass(frozen=True)
class CalibrationBundle:
    """通过严格身份和网格校验后的质量/延迟联合证据。"""
    identity: CalibrationIdentity
    quality: Mapping[PairKey, QualityMetrics]
    latency: Mapping[PairKey, LatencyMetrics]
    quality_source_hash: str
    latency_source_hash: str
    device_fingerprint: str
    runtime_name: str
    runtime_version: str
    batch_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.identity, CalibrationIdentity):
            raise ValueError("identity must be a CalibrationIdentity")
        _require_nonempty_string(self.quality_source_hash, "quality_source_hash")
        _require_nonempty_string(self.latency_source_hash, "latency_source_hash")
        _require_nonempty_string(self.device_fingerprint, "device_fingerprint")
        _require_nonempty_string(self.runtime_name, "runtime_name")
        _require_nonempty_string(self.runtime_version, "runtime_version")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size != 1:
            raise ValueError(
                f"CalibrationBundle requires batch_size=1, got {self.batch_size}"
            )
        object.__setattr__(
            self,
            "quality",
            _freeze_pair_mapping(self.quality, QualityMetrics, "quality"),
        )
        object.__setattr__(
            self,
            "latency",
            _freeze_pair_mapping(self.latency, LatencyMetrics, "latency"),
        )


@dataclass(frozen=True)
class RouteConfig:
    """一条 route 的质量—延迟偏好与允许 AP 损失上限。"""
    quality_weight: float
    latency_weight: float
    max_ap_drop: float

    def __post_init__(self) -> None:
        quality_weight = _require_finite(self.quality_weight, "quality_weight")
        latency_weight = _require_finite(self.latency_weight, "latency_weight")
        _require_finite(self.max_ap_drop, "max_ap_drop")
        if not math.isclose(
            quality_weight + latency_weight,
            1.0,
            rel_tol=0.0,
            abs_tol=_FLOAT_TOLERANCE,
        ):
            raise ValueError("quality_weight and latency_weight must sum to 1")


@dataclass(frozen=True)
class CatalogPair:
    """被 Catalog 保留的 Pair 及其质量、延迟和候选来源标记。"""
    key: PairKey
    ap: float
    ap50: float
    ap75: float
    ap_drop: float
    latency_p50_ms: float
    latency_p95_ms: float
    speedup_vs_reference: float
    is_pareto: bool
    is_jump_boundary: bool

    def __post_init__(self) -> None:
        if not isinstance(self.key, PairKey):
            raise ValueError("key must be a PairKey")
        _require_finite(self.ap, "ap")
        _require_finite(self.ap50, "ap50")
        _require_finite(self.ap75, "ap75")
        _require_finite(self.ap_drop, "ap_drop")
        p50 = _require_finite(self.latency_p50_ms, "latency_p50_ms", positive=True)
        p95 = _require_finite(self.latency_p95_ms, "latency_p95_ms", positive=True)
        _require_finite(
            self.speedup_vs_reference, "speedup_vs_reference", positive=True
        )
        if p95 < p50:
            raise ValueError("latency_p95_ms must be at least latency_p50_ms")
        if not isinstance(self.is_pareto, bool):
            raise ValueError("is_pareto must be a bool")
        if not isinstance(self.is_jump_boundary, bool):
            raise ValueError("is_jump_boundary must be a bool")


@dataclass(frozen=True)
class RouteTierMap:
    """四个抽象 tier 到固定 Pair ID 的有序映射。"""
    route: ObjectiveRoute
    pair_ids_by_tier: tuple[str, str, str, str]
    max_ap_drop: float
    fallback_pair_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.route, ObjectiveRoute):
            raise ValueError("route must be an ObjectiveRoute")
        if isinstance(self.pair_ids_by_tier, str):
            raise ValueError("pair_ids_by_tier must be a sequence of Pair IDs")
        pair_ids = tuple(self.pair_ids_by_tier)
        if len(pair_ids) != TIER_COUNT:
            raise ValueError(
                f"pair_ids_by_tier must contain exactly {TIER_COUNT} entries"
            )
        for pair_id in pair_ids:
            _require_nonempty_string(pair_id, "pair_ids_by_tier entry")
        object.__setattr__(self, "pair_ids_by_tier", pair_ids)
        _require_finite(self.max_ap_drop, "max_ap_drop")
        _require_nonempty_string(self.fallback_pair_id, "fallback_pair_id")
        if self.fallback_pair_id not in pair_ids:
            raise ValueError("fallback_pair_id must belong to pair_ids_by_tier")
        if self.fallback_pair_id != pair_ids[-1]:
            raise ValueError("fallback_pair_id must be the highest-quality tier")


@dataclass(frozen=True)
class CatalogMetadata:
    """ActionCatalog 的设备、运行时和来源工件身份。"""
    model_size: str
    detector_artifact_hash: str
    precision: str
    quantization_profile_hash: str | None
    input_resolution: int
    batch_size: int
    device_fingerprint: str
    runtime_name: str
    runtime_version: str
    quality_source_hash: str
    latency_source_hash: str

    def __post_init__(self) -> None:
        _require_nonempty_string(self.model_size, "model_size")
        _require_nonempty_string(self.detector_artifact_hash, "detector_artifact_hash")
        _require_nonempty_string(self.precision, "precision")
        if self.quantization_profile_hash is not None:
            _require_nonempty_string(
                self.quantization_profile_hash, "quantization_profile_hash"
            )
        _require_positive_int(self.input_resolution, "input_resolution")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size != 1:
            raise ValueError(
                f"ActionCatalog requires batch_size=1, got {self.batch_size}"
            )
        _require_nonempty_string(self.device_fingerprint, "device_fingerprint")
        _require_nonempty_string(self.runtime_name, "runtime_name")
        _require_nonempty_string(self.runtime_version, "runtime_version")
        _require_nonempty_string(self.quality_source_hash, "quality_source_hash")
        _require_nonempty_string(self.latency_source_hash, "latency_source_hash")


@dataclass(frozen=True)
class ActionCatalog:
    """供训练、评估和部署共同使用的设备特定 Pair 决策表。"""
    schema_version: int
    metadata: CatalogMetadata
    pairs: tuple[CatalogPair, ...]
    routes: Mapping[ObjectiveRoute, RouteTierMap]
    catalog_hash: str

    def __post_init__(self) -> None:
        if self.schema_version != ACTION_CATALOG_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported ActionCatalog schema version: {self.schema_version}"
            )
        if not isinstance(self.metadata, CatalogMetadata):
            raise ValueError("metadata must be CatalogMetadata")
        _require_nonempty_string(self.catalog_hash, "catalog_hash")
        if not self.pairs:
            raise ValueError("pairs must not be empty")
        for pair in self.pairs:
            if not isinstance(pair, CatalogPair):
                raise ValueError("pairs must contain CatalogPair instances")
        canonical_pairs = tuple(sorted(self.pairs, key=lambda pair: pair.key))
        pair_by_id = {pair.key.pair_id: pair for pair in canonical_pairs}
        if len(pair_by_id) != len(canonical_pairs):
            raise ValueError("pairs must have unique PairKey values")
        object.__setattr__(self, "pairs", canonical_pairs)

        if not isinstance(self.routes, Mapping) or not self.routes:
            raise ValueError("routes must be a nonempty mapping")
        canonical_routes: dict[ObjectiveRoute, RouteTierMap] = {}
        for route, route_map in self.routes.items():
            if not isinstance(route, ObjectiveRoute):
                raise ValueError("routes must be keyed by ObjectiveRoute")
            if not isinstance(route_map, RouteTierMap):
                raise ValueError("routes must contain RouteTierMap values")
            if route_map.route is not route:
                raise ValueError("route key must match RouteTierMap.route")
            tier_pairs: list[CatalogPair] = []
            for pair_id in route_map.pair_ids_by_tier:
                pair = pair_by_id.get(pair_id)
                if pair is None:
                    raise ValueError(f"route references unknown Pair: {pair_id}")
                tier_pairs.append(pair)
            if any(
                later.ap + _FLOAT_TOLERANCE < earlier.ap
                for earlier, later in zip(tier_pairs, tier_pairs[1:])
            ):
                raise ValueError("route tier AP must be nondecreasing")
            canonical_routes[route] = route_map
        object.__setattr__(
            self,
            "routes",
            MappingProxyType(
                dict(sorted(canonical_routes.items(), key=lambda item: item[0].value))
            ),
        )

    def resolve(self, route: ObjectiveRoute, tier: int) -> CatalogPair:
        if isinstance(tier, bool) or not isinstance(tier, int) or not 0 <= tier < TIER_COUNT:
            raise ValueError(f"tier must be in [0, {TIER_COUNT - 1}], got {tier}")
        if route not in self.routes:
            raise ValueError(f"route is not available in this catalog: {route}")
        pair_id = self.routes[route].pair_ids_by_tier[tier]
        return next(pair for pair in self.pairs if pair.key.pair_id == pair_id)
