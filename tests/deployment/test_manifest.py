from __future__ import annotations

from pathlib import Path

import pytest
import torch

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
from RLUpdate.deployment.manifest import DeploymentManifest
from RLUpdate.policy.router import TierRouter
from RLUpdate.train.artifacts import build_router_artifact, save_router_artifact


def _bundle(tmp_path: Path):
    detector_path = tmp_path / "detector.pth"
    detector_path.write_bytes(b"detector")
    detector_hash = sha256_file(detector_path)
    pairs = tuple(
        CatalogPair(
            PairKey(depth, query),
            0.45 + index * 0.02,
            0.55 + index * 0.02,
            0.42 + index * 0.02,
            0.06 - index * 0.02,
            1.0 + index,
            1.2 + index,
            4.0 - index,
            True,
            False,
        )
        for index, (depth, query) in enumerate(((1, 64), (1, 128), (2, 128), (3, 256)))
    )
    pair_ids = tuple(pair.key.pair_id for pair in pairs)
    catalog_path = save_action_catalog(
        ActionCatalog(
            schema_version=ACTION_CATALOG_SCHEMA_VERSION,
            metadata=CatalogMetadata(
                model_size="medium",
                detector_artifact_hash=detector_hash,
                precision="fp32",
                quantization_profile_hash=None,
                input_resolution=640,
                batch_size=1,
                device_fingerprint="device",
                runtime_name="pytorch",
                runtime_version="2.6.0",
                quality_source_hash="quality",
                latency_source_hash="latency",
            ),
            pairs=pairs,
            routes={route: RouteTierMap(route, pair_ids, 0.1, pair_ids[-1]) for route in ObjectiveRoute},
            catalog_hash="pending",
        ),
        tmp_path / "catalog.json",
    )
    catalog = load_action_catalog(catalog_path)
    router = TierRouter(feature_dim=4, hidden_dim=8)
    router_path = save_router_artifact(
        tmp_path / "router.pt",
        build_router_artifact(
            model_size="medium",
            detector_artifact_hash=detector_hash,
            ccm_config={
                "variant": "baseline",
                "hidden_channels": None,
                "complexity_input_source": "flatten_token",
                "use_ccm": False,
                "use_state_spatial_encoder": False,
                "complexity_bypass_threshold": None,
                "feature_dim": 4,
                "router_hidden_dim": 8,
                "margin_threshold": 0.15,
            },
            router_state=router.state_dict(),
            seen_catalog_hashes=(catalog.catalog_hash,),
        ),
    )
    return detector_path, router_path, catalog_path, catalog


def test_manifest_validates_all_runtime_identity_fields(tmp_path: Path) -> None:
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
    output = manifest.save(tmp_path / "manifest.json")
    restored = DeploymentManifest.load(output)
    assert restored.batch_size == 1
    assert restored.quantization_profile_hash is None
    assert restored.catalog_hash == catalog.catalog_hash

    with pytest.raises(ValueError, match="batch_size"):
        DeploymentManifest(
            **{**manifest.as_dict(), "batch_size": 2},
        )
