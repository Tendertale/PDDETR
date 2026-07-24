from __future__ import annotations

import pytest
import torch

from RLUpdate.catalog.models import PairKey
from RLUpdate.runtime.pair_executor import DetectorPairExecutor
from rfdetr.models.decoder_execution import DecoderExecution


class _Samples:
    def __init__(self, batch_size: int) -> None:
        self.tensors = torch.zeros((batch_size, 3, 8, 8))


class _Detector:
    def __init__(self) -> None:
        self.calls: list[DecoderExecution] = []

    def __call__(self, samples, *, targets, decoder_execution):
        self.calls.append(decoder_execution)
        return {"targets": targets}


def test_pair_executor_passes_one_explicit_pair_to_detector() -> None:
    detector = _Detector()
    result = DetectorPairExecutor(detector).execute(
        _Samples(batch_size=1),
        PairKey(depth=2, query=128),
        targets=[{"image_id": 1}],
    )

    assert detector.calls == [DecoderExecution(depth=2, query=128)]
    assert result["targets"] == [{"image_id": 1}]


def test_pair_executor_rejects_batch_reallocation() -> None:
    with pytest.raises(ValueError, match="batch_size=1"):
        DetectorPairExecutor(_Detector()).execute(_Samples(batch_size=2), PairKey(2, 128))
