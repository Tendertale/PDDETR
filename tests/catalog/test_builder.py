from __future__ import annotations

from dataclasses import replace

import pytest

from RLUpdate.catalog.builder import (
    DEFAULT_ROUTE_CONFIGS,
    _jump_boundary_keys,
    build_action_catalog,
    dominates,
    join_calibration_tables,
)
from RLUpdate.catalog.models import (
    CALIBRATION_TABLE_SCHEMA_VERSION,
    CalibrationIdentity,
    CatalogPair,
    LatencyMetrics,
    LatencyTable,
    ObjectiveRoute,
    PairKey,
    QualityMetrics,
    QualityTable,
)
from RLUpdate.catalog.serialization import save_action_catalog


def _identity(*, precision: str = "fp32") -> CalibrationIdentity:
    return CalibrationIdentity(
        model_size="medium",
        detector_artifact_hash="detector-hash",
        precision=precision,
        quantization_profile_hash=None,
        input_resolution=640,
    )


def _tables(*, reverse_input: bool = False) -> tuple[QualityTable, LatencyTable]:
    points = [
        (PairKey(1, 64), 0.450, 1.00),
        (PairKey(1, 128), 0.470, 1.10),
        (PairKey(1, 192), 0.485, 1.55),
        (PairKey(1, 256), 0.500, 2.10),
        (PairKey(2, 64), 0.480, 1.80),
        (PairKey(2, 128), 0.490, 2.00),
        (PairKey(2, 192), 0.495, 2.50),
        (PairKey(2, 256), 0.500, 3.00),
    ]
    if reverse_input:
        points.reverse()
    quality = {
        key: QualityMetrics(ap=ap, ap50=ap + 0.10, ap75=ap - 0.03)
        for key, ap, _ in points
    }
    latency = {
        key: LatencyMetrics(
            eval_latency_ms=latency_ms,
            latency_mean_ms=latency_ms,
            latency_p50_ms=latency_ms,
            latency_p95_ms=latency_ms * 1.10,
            fps=1000.0 / latency_ms,
        )
        for key, _, latency_ms in points
    }
    identity = _identity()
    return (
        QualityTable(
            schema_version=CALIBRATION_TABLE_SCHEMA_VERSION,
            identity=identity,
            dataset_name="coco",
            dataset_split="val2017",
            dataset_protocol_hash="protocol-hash",
            postprocess_hash="postprocess-hash",
            num_images=5000,
            pairs=quality,
            table_hash="quality-hash",
        ),
        LatencyTable(
            schema_version=CALIBRATION_TABLE_SCHEMA_VERSION,
            identity=identity,
            device_fingerprint="device-hash",
            runtime_name="pytorch",
            runtime_version="2.6.0",
            batch_size=1,
            warmup_iters=20,
            measure_iters=100,
            timing_scope="model_forward",
            pairs=latency,
            table_hash="latency-hash",
        ),
    )


def test_join_rejects_identity_and_pair_grid_mismatches() -> None:
    quality, latency = _tables()
    joined = join_calibration_tables(quality, latency)
    assert joined.quality_source_hash == "quality-hash"
    assert joined.batch_size == 1

    with pytest.raises(ValueError, match="identities"):
        join_calibration_tables(
            quality,
            replace(latency, identity=_identity(precision="fp16")),
        )

    missing_pair = next(iter(latency.pairs))
    with pytest.raises(ValueError, match="Pair grids"):
        join_calibration_tables(
            quality,
            replace(latency, pairs={key: value for key, value in latency.pairs.items() if key != missing_pair}),
        )


def test_tolerant_dominance_and_four_tier_route_maps() -> None:
    a = CatalogPair(
        key=PairKey(1, 64),
        ap=0.49,
        ap50=0.59,
        ap75=0.46,
        ap_drop=0.01,
        latency_p50_ms=2.0,
        latency_p95_ms=2.2,
        speedup_vs_reference=1.5,
        is_pareto=True,
        is_jump_boundary=False,
    )
    b = replace(a, key=PairKey(2, 128), ap=0.4895, latency_p50_ms=2.03)
    assert not dominates(a, b, ap_epsilon=0.001, latency_ratio=0.02)
    assert dominates(a, replace(b, ap=0.480, latency_p50_ms=2.2), ap_epsilon=0.001, latency_ratio=0.02)

    quality, latency = _tables()
    catalog = build_action_catalog(quality, latency)
    assert set(catalog.routes) == set(ObjectiveRoute)
    assert DEFAULT_ROUTE_CONFIGS[ObjectiveRoute.ACCURACY].max_ap_drop == pytest.approx(0.005)
    assert DEFAULT_ROUTE_CONFIGS[ObjectiveRoute.BALANCED].max_ap_drop == pytest.approx(0.010)
    assert DEFAULT_ROUTE_CONFIGS[ObjectiveRoute.LATENCY].max_ap_drop == pytest.approx(0.030)

    for route, tier_map in catalog.routes.items():
        assert len(tier_map.pair_ids_by_tier) == 4
        assert tier_map.fallback_pair_id == tier_map.pair_ids_by_tier[-1]
        selected = [catalog.resolve(route, tier) for tier in range(4)]
        assert [pair.ap for pair in selected] == sorted(pair.ap for pair in selected)
        assert all(pair.ap_drop <= tier_map.max_ap_drop + 1e-9 for pair in selected)


def test_catalog_is_deterministic_when_table_input_order_changes(tmp_path) -> None:
    quality_a, latency_a = _tables(reverse_input=False)
    quality_b, latency_b = _tables(reverse_input=True)

    catalog_a = build_action_catalog(quality_a, latency_a)
    catalog_b = build_action_catalog(quality_b, latency_b)
    output_a = save_action_catalog(catalog_a, tmp_path / "a.json")
    output_b = save_action_catalog(catalog_b, tmp_path / "b.json")

    assert output_a.read_bytes() == output_b.read_bytes()


def test_jump_boundary_requires_nonlinear_step_and_save_vs_full() -> None:
    # Full corner D1Q256=3.0ms. Absolute 0.45ms query step that still saves
    # >=0.2ms vs full is retained; tiny noise and slower-than-full cliffs are not.
    def _pair(depth: int, query: int, latency_ms: float) -> CatalogPair:
        return CatalogPair(
            key=PairKey(depth, query),
            ap=0.5,
            ap50=0.6,
            ap75=0.47,
            ap_drop=0.0,
            latency_p50_ms=latency_ms,
            latency_p95_ms=latency_ms * 1.1,
            speedup_vs_reference=3.0 / latency_ms,
            is_pareto=False,
            is_jump_boundary=False,
        )

    pairs = {
        PairKey(1, 64): _pair(1, 64, 1.00),
        PairKey(1, 128): _pair(1, 128, 1.05),  # +0.05ms noise
        PairKey(1, 192): _pair(1, 192, 1.50),  # +0.45ms absolute jump, saves vs full
        PairKey(1, 256): _pair(1, 256, 3.00),  # full corner
    }
    jump_keys = _jump_boundary_keys(
        pairs,
        jump_latency_ratio=0.10,
        jump_abs_delta_ms=0.2,
        jump_min_save_ms=0.2,
        full_pair_key=PairKey(1, 256),
    )
    assert jump_keys == {PairKey(1, 128), PairKey(1, 192)}

    # Nonlinear but both sides slower than full-0.2 → not material.
    pit = {
        PairKey(1, 64): _pair(1, 64, 2.90),
        PairKey(1, 128): _pair(1, 128, 3.50),
        PairKey(1, 256): _pair(1, 256, 3.00),
    }
    assert (
        _jump_boundary_keys(
            pit,
            jump_latency_ratio=0.10,
            jump_abs_delta_ms=0.2,
            jump_min_save_ms=0.2,
            full_pair_key=PairKey(1, 256),
        )
        == set()
    )
