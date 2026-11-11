"""TierPPO 与 CCM 预训练的正式命令行入口。"""

from __future__ import annotations

import argparse
import json
from typing import Any

from RLUpdate.train.artifacts import load_training_catalogs
from RLUpdate.train.config import (
    TRAIN_MODES,
    TrainConfig,
    attach_provenance_to_config,
    log_dir,
    resolve_config,
    write_resolved_config,
    write_run_summary,
)
from RLUpdate.train.dispatch import run_mode
from RLUpdate.train.git_provenance import prepare_train_provenance


def _parse_routes(value: str) -> tuple[str, ...]:
    routes = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not routes:
        raise argparse.ArgumentTypeError("--routes requires at least one route")
    return routes


def build_parser() -> argparse.ArgumentParser:
    """声明全部可复现实验参数；业务默认值仍由 JSON 配置提供。"""
    parser = argparse.ArgumentParser(description="Train PMDETR calibrated tier routing.")
    parser.add_argument("--config-json", type=str, default=None)
    parser.add_argument("--mode", choices=TRAIN_MODES, default=None)
    parser.add_argument("--model-size", choices=["nano", "base", "small", "medium", "large"], default=None)
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--dataset-file", choices=["coco"], default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--print-freq", type=int, default=None, help="emit one complete progress log every N batches")
    parser.add_argument("--dry-run", action="store_true", default=None)
    parser.add_argument("--base-detector-pth", type=str, default=None)
    parser.add_argument("--backbone-modules-pth", type=str, default=None)

    parser.add_argument("--catalog-json", action="append", default=None)
    parser.add_argument("--routes", type=_parse_routes, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--rollout-steps-per-update", type=int, default=None)
    parser.add_argument("--ppo-minibatch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--quality-temperature", type=float, default=None)
    parser.add_argument("--image-quality-tolerance", type=float, default=None)
    parser.add_argument("--quality-penalty-coef", type=float, default=None)
    parser.add_argument("--complexity-loss-coef", type=float, default=None)
    parser.add_argument("--collapse-penalty-coef", type=float, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--margin-threshold", type=float, default=None)
    parser.add_argument("--routing-overhead-ms", type=float, default=None)
    parser.add_argument("--complexity-bypass-threshold", type=float, default=None)
    parser.add_argument(
        "--ccm-variant",
        choices=[
            "baseline",
            "token_pool",
            "light_conv",
            "slim_dilated",
            "es_moe_light_conv",
            "es_moe",
        ],
        default=None,
    )
    parser.add_argument("--ccm-checkpoint-pth", type=str, default=None)
    parser.add_argument("--ccm-hidden-channels", type=int, default=None)
    parser.add_argument("--complexity-input-source", choices=["flatten_token", "projector_p4"], default=None)
    parser.add_argument("--disable-ccm", dest="use_ccm", action="store_false", default=None)
    spatial_group = parser.add_mutually_exclusive_group()
    spatial_group.add_argument("--enable-state-spatial-encoder", dest="use_state_spatial_encoder", action="store_true", default=None)
    spatial_group.add_argument("--disable-state-spatial-encoder", dest="use_state_spatial_encoder", action="store_false", default=None)

    parser.add_argument("--ccm-batch-size", type=int, default=None)
    parser.add_argument("--ccm-epochs", type=int, default=None)
    parser.add_argument("--ccm-learning-rate", type=float, default=None)
    parser.add_argument("--ccm-weight-decay", type=float, default=None)
    parser.add_argument("--ccm-train-batches", type=int, default=None)
    parser.add_argument("--ccm-val-batches", type=int, default=None)
    parser.add_argument("--ccm-swap-test-interval", type=int, default=None)
    return parser


def build_run_summary(config: TrainConfig) -> dict[str, Any]:
    """生成启动前摘要，使训练输入与 Catalog 身份可审计。"""
    summary: dict[str, Any] = {
        "status": "ready",
        "entrypoint": "python -m RLUpdate.train",
        "mode": config.mode,
        "model": {
            "size": config.model.size,
            "base_detector_pth": config.model.base_detector_pth,
            "backbone_modules_pth": config.model.backbone_modules_pth,
            "dec_layers": config.model.dec_layers,
            "num_queries": config.model.num_queries,
        },
        "dataset": {"file": config.dataset.file, "dir": str(config.dataset.dir)},
        "runtime": {
            "device": config.runtime.device,
            "output_dir": str(config.runtime.output_dir),
            "num_workers": config.runtime.num_workers,
            "seed": config.runtime.seed,
            "dry_run": config.runtime.dry_run,
            "print_freq": config.runtime.print_freq,
        },
    }
    if config.mode == "tier_ppo":
        catalogs = load_training_catalogs(
            config.tier_ppo.catalog_paths,
            expected_model_size=config.model.size,
            routes=config.tier_ppo.routes,
        )
        summary["tier_ppo"] = {
            "catalog_paths": [str(path) for path in config.tier_ppo.catalog_paths],
            "catalog_hashes": [catalog.catalog_hash for catalog in catalogs],
            "detector_artifact_hash": catalogs[0].metadata.detector_artifact_hash,
            "precision": config.tier_ppo.training_precision,
            "batch_size": config.tier_ppo.batch_config().detector_rollout_batch_size,
            "routes": list(config.tier_ppo.routes),
            "epochs": config.tier_ppo.epochs,
            "rollout_steps": config.tier_ppo.rollout_steps,
            "minibatch_size": config.tier_ppo.minibatch_size,
            "learning_rate": config.tier_ppo.learning_rate,
            "ccm_variant": config.tier_ppo.ccm_variant,
            "complexity_input_source": config.tier_ppo.complexity_input_source,
            "use_ccm": config.tier_ppo.use_ccm,
            "ccm_checkpoint_pth": (
                str(config.tier_ppo.ccm_checkpoint_pth)
                if config.tier_ppo.ccm_checkpoint_pth is not None
                else None
            ),
        }
    else:
        summary["ccm_pretrain"] = {
            "batch_size": config.ccm_pretrain.batch_size,
            "epochs": config.ccm_pretrain.epochs,
            "learning_rate": config.ccm_pretrain.learning_rate,
            "weight_decay": config.ccm_pretrain.weight_decay,
        }
    if config.provenance is not None:
        summary["git_commit"] = config.provenance.git_commit
        summary["provenance"] = config.provenance.as_dict()
    return summary


def write_startup_artifacts(config: TrainConfig, summary: dict[str, Any]) -> None:
    """在训练开始前保存解析配置和摘要，避免事后无法还原参数。"""
    log_dir(config)
    write_resolved_config(config)
    write_run_summary(config, summary)


def main(argv: list[str] | None = None) -> int:
    """解析配置、写入来源工件，并按模式运行或执行 dry-run。"""
    args = build_parser().parse_args(argv)
    config = resolve_config(args)
    config = attach_provenance_to_config(
        config,
        prepare_train_provenance(mode=config.mode, dry_run=config.runtime.dry_run),
    )
    summary = build_run_summary(config)
    write_startup_artifacts(config, summary)
    if config.runtime.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    final_report = run_mode(config)
    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    return 0


__all__ = ["build_parser", "build_run_summary", "main", "write_startup_artifacts"]
