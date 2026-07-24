from __future__ import annotations

import hashlib
import math

import pytest

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.serialization import load_latency_table, save_latency_table
from RLUpdate.src.calibrate import build_latency_table, summarize_latency_samples


def test_latency_table_uses_p50_as_formal_eval_latency_and_checkpoint_hash(tmp_path) -> None:
    checkpoint = tmp_path / "detector.pth"
    checkpoint.write_bytes(b"detector-weights")
    pair = PairKey(1, 64)
    metrics = summarize_latency_samples((3.0, 4.0, 5.0))
    table = build_latency_table(
        model_size="medium",
        base_detector_pth=checkpoint,
        precision="fp32",
        input_resolution=640,
        device_fingerprint="device-fingerprint",
        runtime_name="pytorch",
        runtime_version="2.6.0",
        batch_size=1,
        warmup_iters=2,
        measure_iters=3,
        timing_scope="model_forward",
        pair_metrics={pair: metrics},
        expected_pairs=(pair,),
    )
    output = save_latency_table(table, tmp_path / "latency_table.json")
    loaded = load_latency_table(output)

    assert loaded.identity.detector_artifact_hash == hashlib.sha256(
        b"detector-weights"
    ).hexdigest()
    assert loaded.pairs[pair].eval_latency_ms == loaded.pairs[pair].latency_p50_ms
    assert loaded.pairs[pair].latency_mean_ms == pytest.approx(4.0)
    assert loaded.pairs[pair].latency_p95_ms >= loaded.pairs[pair].latency_p50_ms
    assert loaded.pairs[pair].fps == pytest.approx(250.0)


def test_latency_table_rejects_nonfinite_samples_wrong_batch_and_missing_rows(tmp_path) -> None:
    with pytest.raises(ValueError, match="finite"):
        summarize_latency_samples((1.0, math.nan))

    checkpoint = tmp_path / "detector.pth"
    checkpoint.write_bytes(b"detector-weights")
    pair = PairKey(1, 64)
    kwargs = {
        "model_size": "medium",
        "base_detector_pth": checkpoint,
        "precision": "fp32",
        "input_resolution": 640,
        "device_fingerprint": "device-fingerprint",
        "runtime_name": "pytorch",
        "runtime_version": "2.6.0",
        "batch_size": 1,
        "warmup_iters": 2,
        "measure_iters": 3,
        "timing_scope": "model_forward",
        "pair_metrics": {},
        "expected_pairs": (pair,),
    }
    with pytest.raises(ValueError, match="missing"):
        build_latency_table(**kwargs)

    kwargs["pair_metrics"] = {pair: summarize_latency_samples((1.0, 2.0, 3.0))}
    kwargs["batch_size"] = 2
    with pytest.raises(ValueError, match="batch_size=1"):
        build_latency_table(**kwargs)
