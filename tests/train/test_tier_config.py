from __future__ import annotations

import pytest

from RLUpdate.catalog.models import (
    ACTION_CATALOG_SCHEMA_VERSION,
    ActionCatalog,
    CatalogMetadata,
    CatalogPair,
    ObjectiveRoute,
    PairKey,
    RouteTierMap,
)
from RLUpdate.catalog.serialization import save_action_catalog
from RLUpdate.src.rollout import RLBatchConfig
from RLUpdate.train.cli import build_parser, main
from RLUpdate.train.config import TRAIN_MODES, TierPPOConfig, resolve_config


def _catalog_file(tmp_path):
    pairs = (
        CatalogPair(PairKey(1, 64), 0.45, 0.55, 0.42, 0.04, 1.0, 1.2, 3.0, True, False),
        CatalogPair(PairKey(1, 128), 0.47, 0.58, 0.44, 0.02, 1.5, 1.7, 2.0, True, False),
        CatalogPair(PairKey(2, 128), 0.49, 0.61, 0.46, 0.01, 2.0, 2.3, 1.5, True, False),
        CatalogPair(PairKey(3, 256), 0.50, 0.63, 0.48, 0.00, 3.0, 3.5, 1.0, True, False),
    )
    pair_ids = tuple(pair.key.pair_id for pair in pairs)
    catalog = ActionCatalog(
        schema_version=ACTION_CATALOG_SCHEMA_VERSION,
        metadata=CatalogMetadata(
            model_size="medium",
            detector_artifact_hash="detector-hash",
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
        routes={
            route: RouteTierMap(route, pair_ids, 0.1, pair_ids[-1])
            for route in ObjectiveRoute
        },
        catalog_hash="pending",
    )
    return save_action_catalog(catalog, tmp_path / "catalog.json")


def test_only_tier_and_ccm_pretrain_modes_are_formal() -> None:
    assert TRAIN_MODES == ("tier_ppo", "ccm_pretrain")


def test_tier_ppo_requires_catalog_but_ccm_pretrain_does_not(tmp_path) -> None:
    parser = build_parser()

    with pytest.raises(ValueError, match="catalog"):
        resolve_config(parser.parse_args(["--mode", "tier_ppo"]))

    ccm_config = resolve_config(parser.parse_args(["--mode", "ccm_pretrain"]))
    assert ccm_config.tier_ppo.catalog_paths == ()

    catalog = _catalog_file(tmp_path)
    tier_config = resolve_config(
        parser.parse_args(["--mode", "tier_ppo", "--catalog-json", str(catalog), "--model-size", "medium"])
    )
    assert tier_config.tier_ppo.catalog_paths == (catalog.resolve(),)


def test_tier_config_locks_routes_batch_and_precision(tmp_path) -> None:
    catalog = _catalog_file(tmp_path)
    config = TierPPOConfig(catalog_paths=(catalog,))

    assert config.batch_config().detector_rollout_batch_size == 1
    assert config.training_precision == "fp32"
    with pytest.raises(ValueError, match="routes"):
        TierPPOConfig(catalog_paths=(catalog,), routes=("unknown",))
    with pytest.raises(ValueError, match="fp32"):
        TierPPOConfig(catalog_paths=(catalog,), training_precision="fp16")
    with pytest.raises(ValueError, match="batch_size"):
        RLBatchConfig(detector_rollout_batch_size=2)


def test_tier_config_accepts_trained_backbone_and_ccm_artifacts(tmp_path) -> None:
    parser = build_parser()
    catalog = _catalog_file(tmp_path)
    backbone = tmp_path / "backbone_modules.pth"
    ccm = tmp_path / "ccm_pretrained.pth"
    config = resolve_config(
        parser.parse_args(
            [
                "--mode",
                "tier_ppo",
                "--model-size",
                "medium",
                "--catalog-json",
                str(catalog),
                "--backbone-modules-pth",
                str(backbone),
                "--ccm-variant",
                "es_moe",
                "--ccm-checkpoint-pth",
                str(ccm),
            ]
        )
    )
    assert config.model.backbone_modules_pth == str(backbone.resolve())
    assert config.tier_ppo.ccm_variant == "es_moe"
    assert config.tier_ppo.ccm_checkpoint_pth == ccm.resolve()

    with pytest.raises(ValueError, match="requires use_ccm"):
        TierPPOConfig(
            catalog_paths=(catalog,),
            use_ccm=False,
            ccm_checkpoint_pth=ccm,
        )


def test_old_modes_and_flags_are_argparse_errors() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        retired_mode = "_".join(("query", "dpo"))
        parser.parse_args(["--mode", retired_mode])
    with pytest.raises(SystemExit):
        retired_flag = "--query" + "-budget-candidates"
        parser.parse_args([retired_flag, "64,128"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--training-precision", "fp16"])


def test_dry_run_validates_catalog_without_loading_detector_or_coco(tmp_path, capsys) -> None:
    catalog = _catalog_file(tmp_path)
    exit_code = main(
        [
            "--mode",
            "tier_ppo",
            "--model-size",
            "medium",
            "--catalog-json",
            str(catalog),
            "--output-dir",
            str(tmp_path / "outputs"),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "catalog_hashes" in output
    assert "detector-hash" in output
