from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.deployment.manifest import DeploymentManifest
from RLUpdate.deployment.session import TierInferenceSession
from tests.deployment.test_manifest import _bundle


@dataclass(frozen=True)
class _Samples:
    tensors: torch.Tensor

    def to(self, device: torch.device) -> "_Samples":
        return _Samples(self.tensors.to(device))


class _FakeDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.pair_controller = None
        self.calls: list[tuple[int, int, int]] = []

    def set_pair_controller(self, controller) -> None:
        self.pair_controller = controller

    def forward(self, samples: _Samples, targets=None, decoder_execution=None):
        assert targets is None
        assert decoder_execution is None
        assert self.pair_controller is not None
        action, _, _, _ = self.pair_controller.get_action(
            samples.tensors,
            deterministic=not self.pair_controller.training,
            max_depth=3,
        )
        self.calls.append(
            (
                int(samples.tensors.shape[0]),
                int(action["depth"].item()),
                int(action["query"].item()),
            )
        )
        return {"routing_meta": {"action_dict": action}}


def test_session_runs_one_batch_one_pair_without_training_components(tmp_path: Path) -> None:
    detector_path, router_path, catalog_path, catalog = _bundle(tmp_path)
    manifest = DeploymentManifest(
        schema_version=1,
        detector_path=str(detector_path),
        detector_artifact_hash=catalog.metadata.detector_artifact_hash,
        router_path=str(router_path),
        router_artifact_hash=sha256_file(router_path),
        catalog_path=str(catalog_path),
        catalog_hash=catalog.catalog_hash,
        route="balanced",
        precision="fp32",
        quantization_profile_hash=None,
        input_resolution=640,
    )
    detector = _FakeDetector()
    session = TierInferenceSession(
        manifest,
        device="cpu",
        detector_loader=lambda *_: detector,
    )

    output = session.predict(_Samples(torch.ones((1, 4, 2, 2))))

    assert output["routing_meta"]["action_dict"]["executed_tier"].shape == (1,)
    assert detector.calls == [(1, detector.calls[0][1], detector.calls[0][2])]
    assert not hasattr(session, "critic")
    assert not hasattr(session, "optimizer")
    with pytest.raises(ValueError, match="batch_size=1"):
        session.predict(_Samples(torch.ones((2, 4, 2, 2))))
