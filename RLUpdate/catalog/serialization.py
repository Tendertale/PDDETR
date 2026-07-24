"""标定工件的规范 JSON 序列化、哈希与严格 schema 校验。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from .models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    CALIBRATION_TABLE_SCHEMA_VERSION,
    ActionCatalog,
    CalibrationIdentity,
    CatalogMetadata,
    CatalogPair,
    LatencyMetrics,
    LatencyTable,
    ObjectiveRoute,
    PairKey,
    QualityMetrics,
    QualityTable,
    RouteTierMap,
)


def canonical_json_bytes(payload: dict[str, object]) -> bytes:
    """Return the hash representation independent of pretty-printing choices."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_payload(payload: dict[str, object], hash_field: str) -> str:
    unhashed = dict(payload)
    unhashed.pop(hash_field, None)
    return hashlib.sha256(canonical_json_bytes(unhashed)).hexdigest()


def _require_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _require_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a JSON array")
    return value


def _require_exact_keys(
    payload: Mapping[str, object], expected: set[str], context: str
) -> None:
    actual = set(payload)
    unknown = sorted(actual - expected)
    if unknown:
        raise ValueError(f"{context} has unknown fields: {', '.join(unknown)}")
    missing = sorted(expected - actual)
    if missing:
        raise ValueError(f"{context} is missing fields: {', '.join(missing)}")


def _require_schema(payload: Mapping[str, object], expected: int, context: str) -> None:
    if payload["schema_version"] != expected:
        raise ValueError(
            f"unsupported {context} schema version: {payload['schema_version']}"
        )


def _read_json_object(path: str | Path) -> tuple[Path, dict[str, object]]:
    source = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON artifact: {source}") from error
    return source, _require_object(payload, "artifact")


def _write_json_object(path: str | Path, payload: dict[str, object]) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output


def _validate_declared_hash(payload: dict[str, object], hash_field: str, context: str) -> None:
    declared = payload.get(hash_field)
    if not isinstance(declared, str) or not declared:
        raise ValueError(f"{context} must declare a nonempty {hash_field}")
    expected = sha256_payload(payload, hash_field)
    if declared != expected:
        raise ValueError(f"{context} hash mismatch")


def _validate_action_catalog_envelope(payload: dict[str, object]) -> None:
    _require_exact_keys(
        payload,
        {"schema_version", "metadata", "pairs", "routes", "catalog_hash"},
        "ActionCatalog",
    )
    _require_schema(payload, ACTION_CATALOG_SCHEMA_VERSION, "ActionCatalog")


def _validate_quality_table_envelope(payload: dict[str, object]) -> None:
    _require_exact_keys(
        payload,
        {"schema_version", "kind", "metadata", "pairs", "table_hash"},
        "QualityTable",
    )
    _require_schema(payload, CALIBRATION_TABLE_SCHEMA_VERSION, "QualityTable")
    if payload["kind"] != "quality_table":
        raise ValueError("QualityTable kind must be quality_table")


def _validate_latency_table_envelope(payload: dict[str, object]) -> None:
    _require_exact_keys(
        payload,
        {"schema_version", "kind", "metadata", "pairs", "table_hash"},
        "LatencyTable",
    )
    _require_schema(payload, CALIBRATION_TABLE_SCHEMA_VERSION, "LatencyTable")
    if payload["kind"] != "latency_table":
        raise ValueError("LatencyTable kind must be latency_table")


def _identity_to_dict(identity: CalibrationIdentity) -> dict[str, object]:
    return {
        "model_size": identity.model_size,
        "detector_artifact_hash": identity.detector_artifact_hash,
        "precision": identity.precision,
        "quantization_profile_hash": identity.quantization_profile_hash,
        "input_resolution": identity.input_resolution,
    }


def _identity_from_metadata(metadata: Mapping[str, object]) -> CalibrationIdentity:
    return CalibrationIdentity(
        model_size=metadata["model_size"],
        detector_artifact_hash=metadata["detector_artifact_hash"],
        precision=metadata["precision"],
        quantization_profile_hash=metadata["quantization_profile_hash"],
        input_resolution=metadata["input_resolution"],
    )


def _catalog_metadata_to_dict(metadata: CatalogMetadata) -> dict[str, object]:
    return {
        "model_size": metadata.model_size,
        "detector_artifact_hash": metadata.detector_artifact_hash,
        "precision": metadata.precision,
        "quantization_profile_hash": metadata.quantization_profile_hash,
        "input_resolution": metadata.input_resolution,
        "batch_size": metadata.batch_size,
        "device_fingerprint": metadata.device_fingerprint,
        "runtime_name": metadata.runtime_name,
        "runtime_version": metadata.runtime_version,
        "quality_source_hash": metadata.quality_source_hash,
        "latency_source_hash": metadata.latency_source_hash,
    }


def _catalog_metadata_from_dict(payload: Mapping[str, object]) -> CatalogMetadata:
    _require_exact_keys(
        payload,
        {
            "model_size",
            "detector_artifact_hash",
            "precision",
            "quantization_profile_hash",
            "input_resolution",
            "batch_size",
            "device_fingerprint",
            "runtime_name",
            "runtime_version",
            "quality_source_hash",
            "latency_source_hash",
        },
        "ActionCatalog metadata",
    )
    return CatalogMetadata(
        model_size=payload["model_size"],
        detector_artifact_hash=payload["detector_artifact_hash"],
        precision=payload["precision"],
        quantization_profile_hash=payload["quantization_profile_hash"],
        input_resolution=payload["input_resolution"],
        batch_size=payload["batch_size"],
        device_fingerprint=payload["device_fingerprint"],
        runtime_name=payload["runtime_name"],
        runtime_version=payload["runtime_version"],
        quality_source_hash=payload["quality_source_hash"],
        latency_source_hash=payload["latency_source_hash"],
    )


def action_catalog_to_dict(catalog: ActionCatalog) -> dict[str, object]:
    return {
        "schema_version": catalog.schema_version,
        "metadata": _catalog_metadata_to_dict(catalog.metadata),
        "pairs": [
            {
                "depth": pair.key.depth,
                "query": pair.key.query,
                "ap": pair.ap,
                "ap50": pair.ap50,
                "ap75": pair.ap75,
                "ap_drop": pair.ap_drop,
                "latency_p50_ms": pair.latency_p50_ms,
                "latency_p95_ms": pair.latency_p95_ms,
                "speedup_vs_reference": pair.speedup_vs_reference,
                "is_pareto": pair.is_pareto,
                "is_jump_boundary": pair.is_jump_boundary,
            }
            for pair in catalog.pairs
        ],
        "routes": {
            route.value: {
                "pair_ids_by_tier": list(route_map.pair_ids_by_tier),
                "max_ap_drop": route_map.max_ap_drop,
                "fallback_pair_id": route_map.fallback_pair_id,
            }
            for route, route_map in sorted(
                catalog.routes.items(), key=lambda item: item[0].value
            )
        },
        "catalog_hash": catalog.catalog_hash,
    }


def action_catalog_from_dict(payload: dict[str, object]) -> ActionCatalog:
    _validate_action_catalog_envelope(payload)
    metadata = _catalog_metadata_from_dict(
        _require_object(payload["metadata"], "ActionCatalog metadata")
    )
    pair_rows = _require_list(payload["pairs"], "ActionCatalog pairs")
    pairs: list[CatalogPair] = []
    for index, raw_row in enumerate(pair_rows):
        row = _require_object(raw_row, f"ActionCatalog pairs[{index}]")
        _require_exact_keys(
            row,
            {
                "depth",
                "query",
                "ap",
                "ap50",
                "ap75",
                "ap_drop",
                "latency_p50_ms",
                "latency_p95_ms",
                "speedup_vs_reference",
                "is_pareto",
                "is_jump_boundary",
            },
            f"ActionCatalog pairs[{index}]",
        )
        pairs.append(
            CatalogPair(
                key=PairKey(depth=row["depth"], query=row["query"]),
                ap=row["ap"],
                ap50=row["ap50"],
                ap75=row["ap75"],
                ap_drop=row["ap_drop"],
                latency_p50_ms=row["latency_p50_ms"],
                latency_p95_ms=row["latency_p95_ms"],
                speedup_vs_reference=row["speedup_vs_reference"],
                is_pareto=row["is_pareto"],
                is_jump_boundary=row["is_jump_boundary"],
            )
        )
    raw_routes = _require_object(payload["routes"], "ActionCatalog routes")
    routes: dict[ObjectiveRoute, RouteTierMap] = {}
    for route_name, raw_route in raw_routes.items():
        try:
            route = ObjectiveRoute(route_name)
        except (TypeError, ValueError) as error:
            raise ValueError(f"unknown ObjectiveRoute: {route_name}") from error
        route_data = _require_object(raw_route, f"ActionCatalog route {route_name}")
        _require_exact_keys(
            route_data,
            {"pair_ids_by_tier", "max_ap_drop", "fallback_pair_id"},
            f"ActionCatalog route {route_name}",
        )
        routes[route] = RouteTierMap(
            route=route,
            pair_ids_by_tier=tuple(
                _require_list(
                    route_data["pair_ids_by_tier"],
                    f"ActionCatalog route {route_name}.pair_ids_by_tier",
                )
            ),
            max_ap_drop=route_data["max_ap_drop"],
            fallback_pair_id=route_data["fallback_pair_id"],
        )
    return ActionCatalog(
        schema_version=payload["schema_version"],
        metadata=metadata,
        pairs=tuple(pairs),
        routes=routes,
        catalog_hash=payload["catalog_hash"],
    )


def save_action_catalog(catalog: ActionCatalog, path: str | Path) -> Path:
    """写入 Catalog 前重新计算哈希，防止调用方保存过期身份。"""
    payload = action_catalog_to_dict(catalog)
    payload["catalog_hash"] = sha256_payload(payload, "catalog_hash")
    return _write_json_object(path, payload)


def load_action_catalog(path: str | Path) -> ActionCatalog:
    """先校验 schema 与哈希，再恢复可供运行时解析的 Catalog。"""
    _, payload = _read_json_object(path)
    # Envelope validation precedes the hash so a malformed artifact is diagnosed
    # as a contract error, while arbitrary content tampering remains a hash error.
    _validate_action_catalog_envelope(payload)
    _validate_declared_hash(payload, "catalog_hash", "ActionCatalog")
    return action_catalog_from_dict(payload)


def quality_table_to_dict(table: QualityTable) -> dict[str, object]:
    metadata = _identity_to_dict(table.identity)
    metadata.update(
        {
            "dataset_name": table.dataset_name,
            "dataset_split": table.dataset_split,
            "dataset_protocol_hash": table.dataset_protocol_hash,
            "postprocess_hash": table.postprocess_hash,
            "num_images": table.num_images,
        }
    )
    return {
        "schema_version": table.schema_version,
        "kind": "quality_table",
        "metadata": metadata,
        "pairs": [
            {
                "depth": key.depth,
                "query": key.query,
                "ap": metrics.ap,
                "ap50": metrics.ap50,
                "ap75": metrics.ap75,
            }
            for key, metrics in table.pairs.items()
        ],
        "table_hash": table.table_hash,
    }


def quality_table_from_dict(payload: dict[str, object]) -> QualityTable:
    _validate_quality_table_envelope(payload)
    metadata = _require_object(payload["metadata"], "QualityTable metadata")
    _require_exact_keys(
        metadata,
        {
            "model_size",
            "detector_artifact_hash",
            "precision",
            "quantization_profile_hash",
            "input_resolution",
            "dataset_name",
            "dataset_split",
            "dataset_protocol_hash",
            "postprocess_hash",
            "num_images",
        },
        "QualityTable metadata",
    )
    pairs: dict[PairKey, QualityMetrics] = {}
    for index, raw_row in enumerate(_require_list(payload["pairs"], "QualityTable pairs")):
        row = _require_object(raw_row, f"QualityTable pairs[{index}]")
        _require_exact_keys(
            row,
            {"depth", "query", "ap", "ap50", "ap75"},
            f"QualityTable pairs[{index}]",
        )
        key = PairKey(depth=row["depth"], query=row["query"])
        if key in pairs:
            raise ValueError(f"QualityTable contains duplicate PairKey: {key.pair_id}")
        pairs[key] = QualityMetrics(ap=row["ap"], ap50=row["ap50"], ap75=row["ap75"])
    return QualityTable(
        schema_version=payload["schema_version"],
        identity=_identity_from_metadata(metadata),
        dataset_name=metadata["dataset_name"],
        dataset_split=metadata["dataset_split"],
        dataset_protocol_hash=metadata["dataset_protocol_hash"],
        postprocess_hash=metadata["postprocess_hash"],
        num_images=metadata["num_images"],
        pairs=pairs,
        table_hash=payload["table_hash"],
    )


def save_quality_table(table: QualityTable, path: str | Path) -> Path:
    """以规范字段顺序保存 QualityTable，并写入内容哈希。"""
    payload = quality_table_to_dict(table)
    payload["table_hash"] = sha256_payload(payload, "table_hash")
    return _write_json_object(path, payload)


def load_quality_table(path: str | Path) -> QualityTable:
    """加载服务器质量表，同时拒绝字段漂移或内容篡改。"""
    _, payload = _read_json_object(path)
    _validate_quality_table_envelope(payload)
    _validate_declared_hash(payload, "table_hash", "QualityTable")
    return quality_table_from_dict(payload)


def latency_table_to_dict(table: LatencyTable) -> dict[str, object]:
    metadata = _identity_to_dict(table.identity)
    metadata.update(
        {
            "device_fingerprint": table.device_fingerprint,
            "runtime_name": table.runtime_name,
            "runtime_version": table.runtime_version,
            "batch_size": table.batch_size,
            "warmup_iters": table.warmup_iters,
            "measure_iters": table.measure_iters,
            "timing_scope": table.timing_scope,
        }
    )
    return {
        "schema_version": table.schema_version,
        "kind": "latency_table",
        "metadata": metadata,
        "pairs": [
            {
                "depth": key.depth,
                "query": key.query,
                "eval_latency_ms": metrics.eval_latency_ms,
                "latency_ms_mean": metrics.latency_mean_ms,
                "latency_ms_p50": metrics.latency_p50_ms,
                "latency_ms_p95": metrics.latency_p95_ms,
                "fps": metrics.fps,
            }
            for key, metrics in table.pairs.items()
        ],
        "table_hash": table.table_hash,
    }


def latency_table_from_dict(payload: dict[str, object]) -> LatencyTable:
    _validate_latency_table_envelope(payload)
    metadata = _require_object(payload["metadata"], "LatencyTable metadata")
    _require_exact_keys(
        metadata,
        {
            "model_size",
            "detector_artifact_hash",
            "precision",
            "quantization_profile_hash",
            "input_resolution",
            "device_fingerprint",
            "runtime_name",
            "runtime_version",
            "batch_size",
            "warmup_iters",
            "measure_iters",
            "timing_scope",
        },
        "LatencyTable metadata",
    )
    pairs: dict[PairKey, LatencyMetrics] = {}
    for index, raw_row in enumerate(_require_list(payload["pairs"], "LatencyTable pairs")):
        row = _require_object(raw_row, f"LatencyTable pairs[{index}]")
        _require_exact_keys(
            row,
            {
                "depth",
                "query",
                "eval_latency_ms",
                "latency_ms_mean",
                "latency_ms_p50",
                "latency_ms_p95",
                "fps",
            },
            f"LatencyTable pairs[{index}]",
        )
        key = PairKey(depth=row["depth"], query=row["query"])
        if key in pairs:
            raise ValueError(f"LatencyTable contains duplicate PairKey: {key.pair_id}")
        pairs[key] = LatencyMetrics(
            eval_latency_ms=row["eval_latency_ms"],
            latency_mean_ms=row["latency_ms_mean"],
            latency_p50_ms=row["latency_ms_p50"],
            latency_p95_ms=row["latency_ms_p95"],
            fps=row["fps"],
        )
    return LatencyTable(
        schema_version=payload["schema_version"],
        identity=_identity_from_metadata(metadata),
        device_fingerprint=metadata["device_fingerprint"],
        runtime_name=metadata["runtime_name"],
        runtime_version=metadata["runtime_version"],
        batch_size=metadata["batch_size"],
        warmup_iters=metadata["warmup_iters"],
        measure_iters=metadata["measure_iters"],
        timing_scope=metadata["timing_scope"],
        pairs=pairs,
        table_hash=payload["table_hash"],
    )


def save_latency_table(table: LatencyTable, path: str | Path) -> Path:
    """以规范字段顺序保存目标设备的 LatencyTable。"""
    payload = latency_table_to_dict(table)
    payload["table_hash"] = sha256_payload(payload, "table_hash")
    return _write_json_object(path, payload)


def load_latency_table(path: str | Path) -> LatencyTable:
    """加载延迟表并验证它仍代表声明的单图测量协议。"""
    _, payload = _read_json_object(path)
    _validate_latency_table_envelope(payload)
    _validate_declared_hash(payload, "table_hash", "LatencyTable")
    return latency_table_from_dict(payload)
