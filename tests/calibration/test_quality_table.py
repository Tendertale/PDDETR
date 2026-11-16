from __future__ import annotations

import hashlib
import json

from types import SimpleNamespace

import pytest
import torch
from pycocotools.coco import COCO

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.serialization import load_quality_table, save_quality_table
from RLUpdate.src.calibrate_quality import (
    _evaluate_quality,
    _parse_positive_batch_size,
    build_quality_table,
)
from rfdetr.models.decoder_execution import DecoderExecution
from rfdetr.util.misc import NestedTensor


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


def test_quality_table_accepts_batched_protocol_and_validates_inputs(tmp_path) -> None:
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

    kwargs["expected_pairs"] = (PairKey(1, 64), PairKey(2, 128))
    kwargs["rows"] = _quality_rows()
    kwargs["dataset_protocol"] = {"batch_size": 16}
    batched_table = build_quality_table(**kwargs)
    assert batched_table.pairs[PairKey(2, 128)].ap == pytest.approx(0.49)

    for bad_batch in (0, -1, False):
        kwargs["dataset_protocol"] = {"batch_size": bad_batch}
        with pytest.raises(ValueError, match="batch_size"):
            build_quality_table(**kwargs)

    assert _parse_positive_batch_size("16") == 16
    with pytest.raises(Exception):
        _parse_positive_batch_size("0")

    kwargs["dataset_protocol"] = {"batch_size": 1}
    kwargs["base_detector_pth"] = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError):
        build_quality_table(**kwargs)


def test_evaluate_quality_supports_batched_fixed_pair() -> None:
    coco = COCO()
    coco.dataset = {
        "info": {},
        "images": [{"id": i, "width": 64, "height": 64, "file_name": f"{i}.jpg"} for i in (1, 2, 3)],
        "categories": [{"id": 1, "name": "obj"}],
        "annotations": [
            {"id": i, "image_id": i, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0], "area": 400.0, "iscrowd": 0}
            for i in (1, 2, 3)
        ],
    }
    coco.createIndex()

    batches = [
        (
            NestedTensor(torch.zeros((2, 3, 64, 64)), torch.zeros((2, 64, 64), dtype=torch.bool)),
            [
                {"image_id": torch.tensor(1), "orig_size": torch.tensor([64, 64])},
                {"image_id": torch.tensor(2), "orig_size": torch.tensor([64, 64])},
            ],
        ),
        (
            NestedTensor(torch.zeros((1, 3, 64, 64)), torch.zeros((1, 64, 64), dtype=torch.bool)),
            [{"image_id": torch.tensor(3), "orig_size": torch.tensor([64, 64])}],
        ),
    ]

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_batches: list[tuple[int, int, int]] = []

        def forward(self, samples, decoder_execution: DecoderExecution):
            batch_size = int(samples.tensors.shape[0])
            self.seen_batches.append((batch_size, decoder_execution.depth, decoder_execution.query))
            return {"batch_size": batch_size}

    def _postprocess(outputs, target_sizes):
        assert int(target_sizes.shape[0]) == outputs["batch_size"]
        return [
            {
                "scores": torch.tensor([0.95]),
                "labels": torch.tensor([1]),
                "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            }
            for _ in range(outputs["batch_size"])
        ]

    model = _Model()
    model_args = SimpleNamespace(eval_max_dets=100, fp16_eval=False, print_freq=10, amp=False)
    stats, _ = _evaluate_quality(
        model=model,
        postprocess=_postprocess,
        data_loader=batches,
        base_ds=coco,
        device=torch.device("cpu"),
        model_args=model_args,
        execution=DecoderExecution(depth=2, query=128),
        label="test-b2",
        num_images=3,
    )
    assert model.seen_batches == [(2, 2, 128), (1, 2, 128)]
    assert stats["coco_eval_bbox"][0] == pytest.approx(1.0)
