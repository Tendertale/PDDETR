from __future__ import annotations

import json

import pytest

from RLUpdate.catalog.models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    ActionCatalog,
    CatalogMetadata,
    CatalogPair,
    ObjectiveRoute,
    PairKey,
    RouteTierMap,
    TIER_COUNT,
)
from RLUpdate.catalog.serialization import (
    load_action_catalog,
    save_action_catalog,
    sha256_payload,
)


def _catalog() -> ActionCatalog:
    slower = CatalogPair(
        key=PairKey(2, 128),
        ap=0.50,
        ap50=0.69,
        ap75=0.53,
        ap_drop=0.00,
        latency_p50_ms=4.0,
        latency_p95_ms=4.5,
        speedup_vs_reference=1.0,
        is_pareto=True,
        is_jump_boundary=False,
    )
    faster = CatalogPair(
        key=PairKey(1, 64),
        ap=0.49,
        ap50=0.68,
        ap75=0.52,
        ap_drop=0.01,
        latency_p50_ms=2.0,
        latency_p95_ms=2.3,
        speedup_vs_reference=2.0,
        is_pareto=True,
        is_jump_boundary=True,
    )
    route = RouteTierMap(
        route=ObjectiveRoute.BALANCED,
        pair_ids_by_tier=(
            faster.key.pair_id,
            faster.key.pair_id,
            slower.key.pair_id,
            slower.key.pair_id,
        ),
        max_ap_drop=0.01,
        fallback_pair_id=slower.key.pair_id,
    )
    return ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=CatalogMetadata(
            model_size="medium",
            detector_artifact_hash="detector-hash",
            precision="fp32",
            quantization_profile_hash=None,
            input_resolution=640,
            batch_size=1,
            device_fingerprint="device-hash",
            runtime_name="pytorch",
            runtime_version="2.5.1",
            quality_source_hash="quality-hash",
            latency_source_hash="latency-hash",
        ),
        pairs=(slower, faster),
        routes={ObjectiveRoute.BALANCED: route},
        catalog_hash="untrusted-construction-hash",
    )


def test_save_then_load_preserves_catalog_and_canonical_pair_order(tmp_path) -> None:
    catalog = _catalog()
    output = save_action_catalog(catalog, tmp_path / "catalog.json")

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [(row["depth"], row["query"]) for row in payload["pairs"]] == [
        (1, 64),
        (2, 128),
    ]

    loaded = load_action_catalog(output)
    assert loaded == ActionCatalog(
        schema_version=catalog.schema_version,
        metadata=catalog.metadata,
        pairs=catalog.pairs,
        routes=catalog.routes,
        catalog_hash=payload["catalog_hash"],
    )


def test_load_rejects_tampering_unknown_fields_and_unknown_schema(tmp_path) -> None:
    output = save_action_catalog(_catalog(), tmp_path / "catalog.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    payload["pairs"][0]["latency_p50_ms"] = 99.0
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_action_catalog(output)

    payload = json.loads(save_action_catalog(_catalog(), output).read_text(encoding="utf-8"))
    payload["unexpected"] = True
    payload["catalog_hash"] = sha256_payload(payload, "catalog_hash")
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_action_catalog(output)

    payload = json.loads(save_action_catalog(_catalog(), output).read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    payload["catalog_hash"] = sha256_payload(payload, "catalog_hash")
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_action_catalog(output)


def test_save_writes_utf8_without_bom(tmp_path) -> None:
    output = save_action_catalog(_catalog(), tmp_path / "catalog.json")
    assert not output.read_bytes().startswith(b"\xef\xbb\xbf")


def test_catalog_metadata_rejects_non_singleton_batch() -> None:
    with pytest.raises(ValueError, match="batch_size=1"):
        CatalogMetadata(
            model_size="medium",
            detector_artifact_hash="detector-hash",
            precision="fp32",
            quantization_profile_hash=None,
            input_resolution=640,
            batch_size=2,
            device_fingerprint="device-hash",
            runtime_name="pytorch",
            runtime_version="2.5.1",
            quality_source_hash="quality-hash",
            latency_source_hash="latency-hash",
        )
