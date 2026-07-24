from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
from RLUpdate.train.artifacts import load_router_artifact
from RLUpdate.train.config import DatasetConfig, ModelConfig, RuntimeConfig, TierPPOConfig, TrainConfig
from RLUpdate.train.tier.workflow import TierPPOWorkflow


def _catalog(detector_hash: str, *, shifted: bool) -> ActionCatalog:
    keys = (
        PairKey(1, 64),
        PairKey(1, 160 if shifted else 128),
        PairKey(2, 192 if shifted else 128),
        PairKey(3, 256),
    )
    pairs = tuple(
        CatalogPair(
            key=key,
            ap=0.45 + index * 0.02,
            ap50=0.55 + index * 0.02,
            ap75=0.42 + index * 0.02,
            ap_drop=0.06 - index * 0.02,
            latency_p50_ms=1.0 + index,
            latency_p95_ms=1.2 + index,
            speedup_vs_reference=4.0 - index,
            is_pareto=True,
            is_jump_boundary=False,
        )
        for index, key in enumerate(keys)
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
            device_fingerprint="device-b" if shifted else "device-a",
            runtime_name="pytorch",
            runtime_version="2.6.0",
            quality_source_hash="quality-hash",
            latency_source_hash="latency-b" if shifted else "latency-a",
        ),
        pairs=pairs,
        routes={
            route: RouteTierMap(route, pair_ids, 0.1, pair_ids[-1])
            for route in ObjectiveRoute
        },
        catalog_hash="catalog-b" if shifted else "catalog-a",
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
        self.calls: list[tuple[str, int, int, int]] = []

    def set_pair_controller(self, controller) -> None:
        self.pair_controller = controller

    def forward(self, samples: _Samples, targets=None, decoder_execution=None):
        del targets
        assert samples.tensors.shape[0] == 1
        features = samples.tensors
        routing_meta = None
        if decoder_execution is None:
            assert self.pair_controller is not None
            action, log_prob, value, entropy = self.pair_controller.get_action(
                features,
                deterministic=not self.pair_controller.training,
                max_depth=3,
            )
            depth = int(action["depth"].item())
            query = int(action["query"].item())
            self.calls.append(("selected", depth, query, int(samples.tensors.shape[0])))
            routing_meta = {
                "action_dict": action,
                "log_prob": log_prob,
                "value": value,
                "entropy": entropy,
                "state_feature": features.detach(),
                "complexity_input": None,
                "complexity_spatial_shapes": None,
            }
        else:
            depth = int(decoder_execution.depth)
            query = int(decoder_execution.query)
            self.calls.append(("reference", depth, query, int(samples.tensors.shape[0])))
        # Loss is intentionally pair-dependent so PPO observes a quality/latency trade-off.
        return {
            "loss_value": torch.tensor(1.0 + 0.01 * depth + 0.0001 * query),
            "routing_meta": routing_meta,
        }


class _FakeWrapper:
    def __init__(self, detector: _FakeDetector) -> None:
        self.model = detector


class _FakeCriterion:
    weight_dict: dict[str, float] = {}

    def __call__(self, outputs, targets):
        del targets
        return {"loss": outputs["loss_value"]}


def test_tier_ppo_freezes_detector_and_exports_router_only(tmp_path: Path) -> None:
    detector_file = tmp_path / "detector.pth"
    detector_file.write_bytes(b"frozen-detector")
    detector_hash = sha256_file(detector_file)
    catalog_a = _catalog(detector_hash, shifted=False)
    catalog_b = _catalog(detector_hash, shifted=True)
    assert catalog_a.resolve(ObjectiveRoute.BALANCED, 1).key != catalog_b.resolve(ObjectiveRoute.BALANCED, 1).key

    config = TrainConfig(
        mode="tier_ppo",
        model=ModelConfig("medium", str(detector_file), 3, 256),
        dataset=DatasetConfig("coco", tmp_path),
        runtime=RuntimeConfig(device="cpu", output_dir=tmp_path / "outputs", seed=7),
        tier_ppo=TierPPOConfig(
            catalog_paths=(tmp_path / "catalog-a.json", tmp_path / "catalog-b.json"),
            routes=("balanced",),
            epochs=1,
            rollout_steps=2,
            minibatch_size=2,
            use_ccm=False,
        ),
    )
    detector = _FakeDetector()
    initial_detector = {name: value.detach().clone() for name, value in detector.state_dict().items()}
    catalogs = {
        (tmp_path / "catalog-a.json").resolve(): catalog_a,
        (tmp_path / "catalog-b.json").resolve(): catalog_b,
    }
    loader = [
        (_Samples(torch.ones((1, 256, 2, 2))), [{"area": torch.tensor([256.0])}]),
        (_Samples(torch.full((1, 256, 2, 2), 2.0)), [{"area": torch.tensor([4096.0])}]),
    ]
    workflow = TierPPOWorkflow(
        config=config,
        catalog_loader=lambda path: catalogs[Path(path).resolve()],
        model_builder=lambda *args, **kwargs: _FakeWrapper(detector),
        data_loader_builder=lambda *_: loader,
        criterion_builder=lambda *_: _FakeCriterion(),
    )

    report = workflow.run()

    assert all(torch.equal(initial_detector[name], value) for name, value in detector.state_dict().items())
    assert len(detector.calls) == 4
    assert [call[0] for call in detector.calls].count("selected") == 2
    assert [call[0] for call in detector.calls].count("reference") == 2
    assert all(call[-1] == 1 for call in detector.calls)
    assert workflow.agent is not None
    assert workflow.agent.router.actor.out_features == 4
    assert workflow.trainable_parameters_changed
    assert report["training_precision"] == "fp32"

    router_artifact = load_router_artifact(report["training_best_router_artifact"])
    assert "critic_state" not in router_artifact
    assert "optimizer_state" not in router_artifact
    assert "pairs" not in router_artifact
