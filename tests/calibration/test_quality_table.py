from __future__ import annotations

import hashlib
import json

import pytest

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.serialization import load_quality_table, save_quality_table
from RLUpdate.src.calibrate_quality import build_quality_table


def _quality_rows() -> list[dict[str, float | int]]:
    return [
        {"depth": 1, "query": 64, "ap": 0.45, "ap50": 0.64, "ap75": 0.48},
        {"depth": 2, "query": 128, "ap": 0.49, "ap50": 0.68, "ap75": 0.52},
    ]


def test_quality_table_records_checkpoint_and_protocol_identity(tmp_path) -> None:
    checkpoint = tmp_path / "detector.pth"
    checkpoint.write_bytes(b"detector-weights")
    expected_pairs = (PairKey(1, 64), PairKey(2, 128))

    table = build_quality_table(
        model_size="medium",
        base_detector_pth=checkpoint,
        precision="fp32",
        input_resolution=640,
        dataset_name="coco",
        dataset_split="val2017",
        dataset_protocol={"annotation": "instances_val2017.json", "batch_size": 1},
        postprocess={"num_select": 300, "max_dets": 100},
        num_images=5000,
        rows=_quality_rows(),
        expected_pairs=expected_pairs,
    )
    output = save_quality_table(table, tmp_path / "quality_table.json")
    loaded = load_quality_table(output)

    assert loaded.identity.detector_artifact_hash == hashlib.sha256(
        b"detector-weights"
    ).hexdigest()
    assert loaded.dataset_protocol_hash
    assert loaded.postprocess_hash
    assert loaded.pairs[PairKey(2, 128)].ap == pytest.approx(0.49)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["kind"] == "quality_table"
    assert payload["metadata"]["quantization_profile_hash"] is None


def test_quality_table_requires_singleton_batch_existing_checkpoint_and_full_grid(tmp_path) -> None:
    checkpoint = tmp_path / "detector.pth"
    checkpoint.write_bytes(b"detector-weights")

    kwargs = {
        "model_size": "medium",
        "base_detector_pth": checkpoint,
        "precision": "fp32",
        "input_resolution": 640,
        "dataset_name": "coco",
        "dataset_split": "val2017",
        "dataset_protocol": {"batch_size": 1},
        "postprocess": {"num_select": 300},
        "num_images": 5000,
        "rows": _quality_rows()[:1],
        "expected_pairs": (PairKey(1, 64), PairKey(2, 128)),
    }
    with pytest.raises(ValueError, match="missing"):
        build_quality_table(**kwargs)

    kwargs["dataset_protocol"] = {"batch_size": 2}
    kwargs["expected_pairs"] = (PairKey(1, 64),)
    with pytest.raises(ValueError, match="batch_size=1"):
        build_quality_table(**kwargs)

    kwargs["dataset_protocol"] = {"batch_size": 1}
    kwargs["base_detector_pth"] = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError):
        build_quality_table(**kwargs)
