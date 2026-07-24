from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

from RLUpdate.catalog.models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    ActionCatalog,
    CatalogMetadata,
    CatalogPair,
    ObjectiveRoute,
    PairKey,
    RouteTierMap,
)
from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.catalog.serialization import load_action_catalog, save_action_catalog
from RLUpdate.evaluation.cli import TierEvaluator
from RLUpdate.policy.router import TierRouter
from RLUpdate.train.artifacts import build_router_artifact, save_router_artifact


def _catalog(detector_hash: str) -> ActionCatalog:
    pairs = tuple(
        CatalogPair(
            key=PairKey(depth, query),
            ap=0.44 + index * 0.02,
            ap50=0.54 + index * 0.02,
            ap75=0.41 + index * 0.02,
            ap_drop=0.06 - index * 0.02,
            latency_p50_ms=1.0 + index,
            latency_p95_ms=1.2 + index,
            speedup_vs_reference=4.0 - index,
            is_pareto=True,
            is_jump_boundary=False,
        )
        for index, (depth, query) in enumerate(((1, 64), (1, 128), (2, 128), (3, 256)))
    )
    pair_ids = tuple(pair.key.pair_id for pair in pairs)
    return ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=CatalogMetadata(
            model_size="medium",
            detector_artifact_hash=detector_hash,
            precision="fp32",
            quantization_profile_hash=None,
            input_resolution=640,
            batch_size=1,
            device_fingerprint="test-device",
            runtime_name="pytorch",
            runtime_version="2.6.0",
            quality_source_hash="quality-hash",
            latency_source_hash="latency-hash",
        ),
        pairs=pairs,
        routes={route: RouteTierMap(route, pair_ids, 0.1, pair_ids[-1]) for route in ObjectiveRoute},
        catalog_hash="pending",
    )


@dataclass(frozen=True)
class _Samples:
    tensors: torch.Tensor

    def to(self, device: torch.device) -> "_Samples":
        return _Samples(self.tensors.to(device))


class _FakeDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(1.0))
        self.pair_controller = None
        self.calls: list[dict[str, object]] = []

    def set_pair_controller(self, controller) -> None:
        self.pair_controller = controller

    def forward(self, samples: _Samples, targets=None, decoder_execution=None):
        assert targets is None
        assert decoder_execution is None
        assert self.pair_controller is not None
        action, log_prob, value, entropy = self.pair_controller.get_action(
            samples.tensors,
            deterministic=not self.pair_controller.training,
            max_depth=3,
        )
        self.calls.append(
            {
                "batch": int(samples.tensors.shape[0]),
                "tier": int(action["executed_tier"].item()),
                "fallback": bool(action["fallback_used"].item()),
            }
        )
        return {
            "routing_meta": {
                "action_dict": action,
                "log_prob": log_prob,
                "value": value,
                "entropy": entropy,
            }
        }


def _router_artifact(path: Path, catalog_hash: str, detector_hash: str, *, declared_detector_hash: str | None = None) -> Path:
    router = TierRouter(feature_dim=4, hidden_dim=8)
    with torch.no_grad():
        router.actor.weight.zero_()
        router.actor.bias.copy_(torch.tensor([0.0, 0.0, 6.0, 0.0]))
    artifact = build_router_artifact(
        model_size="medium",
        detector_artifact_hash=declared_detector_hash or detector_hash,
        ccm_config={
            "variant": "baseline",
            "hidden_channels": None,
            "complexity_input_source": "flatten_token",
            "use_ccm": False,
            "use_state_spatial_encoder": False,
            "complexity_bypass_threshold": None,
            "feature_dim": 4,
            "router_hidden_dim": 8,
            "margin_threshold": 0.0,
        },
        router_state=router.state_dict(),
        seen_catalog_hashes=(catalog_hash,),
    )
    return save_router_artifact(path, artifact)


def test_evaluation_is_deterministic_and_reports_distinct_latency_scopes(tmp_path: Path, monkeypatch) -> None:
    detector_path = tmp_path / "detector.pth"
    detector_path.write_bytes(b"detector")
    detector_hash = sha256_file(detector_path)
    catalog_path = save_action_catalog(_catalog(detector_hash), tmp_path / "catalog.json")
    catalog = load_action_catalog(catalog_path)
    router_path = _router_artifact(tmp_path / "router.pt", catalog.catalog_hash, detector_hash)
    detector = _FakeDetector()
    data_loader = [
        (_Samples(torch.ones((1, 4, 2, 2))), [{"image_id": torch.tensor(1)}]),
        (_Samples(torch.full((1, 4, 2, 2), 2.0)), [{"image_id": torch.tensor(2)}]),
    ]

    def metric_runner(model, loader, device, observer):
        count = 0
        for samples, targets in loader:
            model(samples.to(device))
            assert len(targets) == 1
            count += 1
        return {"num_images": count, "coco_ap": 0.51, "coco_ap50": 0.71, "coco_ap75": 0.48}

    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("optimizer")))
    report = TierEvaluator(
        detector_path=detector_path,
        router_path=router_path,
        catalog_path=catalog_path,
        route="balanced",
        device="cpu",
        detector_loader=lambda *_: detector,
        data_loader_builder=lambda *_: data_loader,
        metric_runner=metric_runner,
        warmup_images=0,
        measurement_images=2,
    ).evaluate()

    assert not detector.training
    assert all(not parameter.requires_grad for parameter in detector.parameters())
    assert report.coco_ap == pytest.approx(0.51)
    assert report.catalog_pair_latency_weighted_p50_ms == pytest.approx(3.0)
    assert report.measured_end_to_end_latency_p50_ms > 0.0
    assert report.measured_end_to_end_latency_p50_ms != report.catalog_pair_latency_weighted_p50_ms
    assert report.tier_distribution == {"2": 2}
    assert report.pair_distribution == {"d2_q128": 2}
    assert report.fallback_rate == pytest.approx(0.0)
    assert all(call["batch"] == 1 and call["tier"] == 2 for call in detector.calls)


def test_hash_mismatch_fails_before_data_loading(tmp_path: Path) -> None:
    detector_path = tmp_path / "detector.pth"
    detector_path.write_bytes(b"detector")
    detector_hash = sha256_file(detector_path)
    catalog_path = save_action_catalog(_catalog(detector_hash), tmp_path / "catalog.json")
    catalog = load_action_catalog(catalog_path)
    router_path = _router_artifact(
        tmp_path / "router.pt",
        catalog.catalog_hash,
        detector_hash,
        declared_detector_hash="wrong-detector-hash",
    )

    evaluator = TierEvaluator(
        detector_path=detector_path,
        router_path=router_path,
        catalog_path=catalog_path,
        route="balanced",
        device="cpu",
        detector_loader=lambda *_: (_ for _ in ()).throw(AssertionError("detector loaded")),
        data_loader_builder=lambda *_: (_ for _ in ()).throw(AssertionError("data loaded")),
    )
    with pytest.raises(ValueError, match="detector artifact hash"):
        evaluator.evaluate()
