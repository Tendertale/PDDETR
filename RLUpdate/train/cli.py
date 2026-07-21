# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
from typing import Any

from RLUpdate.src.action_spaces import DecoderDepthActionSpace
from RLUpdate.src.action_spaces import QueryBudgetActionSpace
from RLUpdate.src.complexity import reduce_query_budgets_for_buckets
from RLUpdate.train.config import attach_provenance_to_config
from RLUpdate.train.config import TRAIN_MODES
from RLUpdate.train.config import TrainConfig
from RLUpdate.train.config import log_dir
from RLUpdate.train.config import resolve_config
from RLUpdate.train.config import write_resolved_config
from RLUpdate.train.config import write_run_summary
from RLUpdate.train.dispatch import run_mode
from RLUpdate.train.git_provenance import prepare_train_provenance


def _parse_int_list(value: str) -> tuple[int, ...]:
    """把逗号分隔的整数字符串解析成元组。"""
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    try:
        return tuple(int(item) for item in items)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer list: {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    """构建 RLUpdate.train 的命令行参数。"""
    parser = argparse.ArgumentParser(description="Run the RLUpdate training entrypoint.")
    parser.add_argument("--config-json", type=str, default=None)
    parser.add_argument("--mode", choices=TRAIN_MODES, default=None)
    parser.add_argument("--model-size", choices=["nano", "base", "small", "medium", "large"], default=None)
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--dataset-file", choices=["coco"], default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--base-detector-pth", type=str, default=None)
    parser.add_argument("--decoder-depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-budget-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--rollout-steps-per-update", type=int, default=None)
    parser.add_argument("--ppo-minibatch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--detector-adapt-epochs", type=int, default=None)
    parser.add_argument("--detector-adapt-batch-size", type=int, default=None)
    parser.add_argument("--detector-adapt-grad-accum-steps", type=int, default=None)
    parser.add_argument("--detector-adapt-learning-rate", type=float, default=None)
    parser.add_argument("--detector-adapt-num-workers", type=int, default=None)
    parser.add_argument("--detector-adapt-run-test", action="store_true", default=None)
    parser.add_argument("--fixed-query-budget", type=int, default=None,
        help="Stage B: override default 300 queries with a single fixed value")
    parser.add_argument("--ccm-batch-size", type=int, default=None)
    parser.add_argument("--ccm-epochs", type=int, default=None)
    parser.add_argument("--ccm-learning-rate", type=float, default=None)
    parser.add_argument("--ccm-weight-decay", type=float, default=None)
    parser.add_argument("--ccm-train-batches", type=int, default=None)
    parser.add_argument("--ccm-val-batches", type=int, default=None)
    parser.add_argument("--ccm-swap-test-interval", type=int, default=None)
    parser.add_argument("--enable-latency-reward", dest="enable_latency_reward", action="store_true", default=None)
    parser.add_argument("--no-enable-latency-reward", dest="enable_latency_reward", action="store_false", default=None)
    parser.set_defaults(enable_latency_reward=None)
    parser.add_argument("--latency-profile-json", type=str, default=None)
    parser.add_argument("--speed-coef", type=float, default=None, help="Speed reward weight (default 1.0)")
    parser.add_argument("--complexity-coef", type=float, default=None, help="Complexity alignment reward weight (default 0.75)")
    parser.add_argument("--complexity-loss-coef", type=float, default=None, help="CCM aux+complexity loss weight (default 0.5)")
    parser.add_argument("--collapse-penalty-coef", type=float, default=None, help="Action collapse penalty weight (default 0.1)")
    parser.add_argument("--entropy-coef", type=float, default=None, help="PPO entropy bonus override (default 0.01)")
    parser.add_argument(
        "--ccm-variant",
        choices=["baseline", "token_pool", "light_conv", "slim_dilated"],
        default=None,
        help="Depth PPO 使用的 CCM 方案",
    )
    parser.add_argument("--ccm-hidden-channels", type=int, default=None,
        help="Depth PPO: 覆盖 CCM hidden_channels, 用于不同规模 CCM 对比")
    parser.add_argument(
        "--complexity-input-source",
        choices=["flatten_token", "projector_p4"],
        default=None,
        help="CCM/RL controller 使用的复杂度输入来源",
    )
    parser.add_argument("--disable-ccm", dest="use_ccm", action="store_false", default=None,
        help="Depth PPO: 不构建 CCM, StateEncoder 只使用 policy state")
    state_spatial_group = parser.add_mutually_exclusive_group()
    state_spatial_group.add_argument("--enable-state-spatial-encoder", dest="use_state_spatial_encoder",
        action="store_true", default=None,
        help="Depth PPO: 显式启用 StateEncoder 空间卷积分支，用于旧口径 ablation")
    state_spatial_group.add_argument("--disable-state-spatial-encoder", dest="use_state_spatial_encoder",
        action="store_false", default=None,
        help="Depth PPO: StateEncoder 关闭额外空间卷积分支, 只保留 GAP/GMP")
    parser.add_argument("--stage-a-checkpoint", type=str, default=None, help="Mix mode: Stage A depth agent checkpoint path")
    parser.add_argument("--stage-b-checkpoint", type=str, default=None, help="Mix mode: Stage B adapted detector checkpoint path")
    parser.add_argument("--run-stage-a", action="store_true", default=None, help="Mix mode: auto-run Stage A before Stage C")
    parser.add_argument("--run-stage-b", action="store_true", default=None, help="Mix mode: auto-run Stage B before Stage C")
    parser.add_argument("--dpo-beta", type=float, default=None, help="DPO temperature for query DPO / Mix joint training")
    parser.add_argument("--dpo-weight", type=float, default=None, help="DPO loss weight in Mix joint training")
    parser.add_argument("--freeze-ccm", action="store_true", default=None, help="Mix mode: freeze CCM during Stage C")
    return parser


def build_run_summary(config: TrainConfig) -> dict[str, Any]:
    """整理入口阶段的可读摘要。"""
    depth_space = DecoderDepthActionSpace(
        dec_layers=config.model.dec_layers,
        candidates=config.depth.candidates,
    )
    query_space = QueryBudgetActionSpace(
        model_size=config.model.size,
        num_queries=config.model.num_queries,
        candidates=config.query.candidates,
    )
    summary = {
        "status": "ready",
        "entrypoint": "python -m RLUpdate.train",
        "mode": config.mode,
        "model": {
            "size": config.model.size,
            "base_detector_pth": config.model.base_detector_pth,
            "dec_layers": config.model.dec_layers,
            "num_queries": config.model.num_queries,
        },
        "dataset": {
            "file": config.dataset.file,
            "dir": str(config.dataset.dir),
        },
        "runtime": {
            "device": config.runtime.device,
            "output_dir": str(config.runtime.output_dir),
            "num_workers": config.runtime.num_workers,
            "seed": config.runtime.seed,
            "dry_run": config.runtime.dry_run,
        },
        "depth": {
            "epochs": config.depth.epochs,
            "rollout_steps": config.depth.rollout_steps,
            "minibatch_size": config.depth.minibatch_size,
            "learning_rate": config.depth.learning_rate,
            "accuracy_coef": config.depth.accuracy_coef,
            "speed_coef": config.depth.speed_coef,
            "complexity_coef": config.depth.complexity_coef,
            "complexity_loss_coef": config.depth.complexity_loss_coef,
            "collapse_penalty_coef": config.depth.collapse_penalty_coef,
            "candidates": list(config.depth.candidates),
            "action_dim": depth_space.action_dim,
            "ccm_variant": config.depth.ccm_variant,
            "ccm_hidden_channels": config.depth.ccm_hidden_channels,
            "complexity_input_source": config.depth.complexity_input_source,
            "use_ccm": config.depth.use_ccm,
            "use_state_spatial_encoder": config.depth.use_state_spatial_encoder,
        },
        "query": {
            "mode": "query_dpo",
            "candidates": list(query_space.candidates),
            "epochs": config.query.epochs,
            "dpo_beta": config.query.dpo_beta,
            "pair_construction": config.query.pair_construction,
            "images_per_epoch": config.query.images_per_epoch,
            "dynamic_budgets": list(
                reduce_query_budgets_for_buckets(
                    query_space.candidates,
                    num_buckets=4,
                )
            ),
            "action_dim": query_space.action_dim,
        },
        "adapt": {
            "epochs": config.adapt.epochs,
            "batch_size": config.adapt.batch_size,
            "grad_accum_steps": config.adapt.grad_accum_steps,
            "learning_rate": config.adapt.learning_rate,
            "num_workers": config.adapt.num_workers,
            "run_test": config.adapt.run_test,
            "fixed_query_budget": config.adapt.fixed_query_budget,
        },
        "ccm_pretrain": {
            "batch_size": config.ccm_pretrain.batch_size,
            "epochs": config.ccm_pretrain.epochs,
            "learning_rate": config.ccm_pretrain.learning_rate,
            "weight_decay": config.ccm_pretrain.weight_decay,
            "train_batches": config.ccm_pretrain.train_batches,
            "val_batches": config.ccm_pretrain.val_batches,
            "swap_test_interval": config.ccm_pretrain.swap_test_interval,
        },
        "mix": {
            # 2026-05-16: dry-run 摘要显式暴露 mix_train 的阶段来源，
            # 便于确认本次是重跑 A/B 还是复用现有 checkpoint 直接进入 Stage C。
            "skip_stage_a": config.mix.skip_a,
            "skip_stage_b": config.mix.skip_b,
            "stage_a_checkpoint": config.mix.stage_a_checkpoint,
            "stage_b_checkpoint": config.mix.stage_b_checkpoint,
        },
    }
    if config.provenance is not None:
        summary["git_commit"] = config.provenance.git_commit
        summary["provenance"] = config.provenance.as_dict()
    return summary


def write_startup_artifacts(config: TrainConfig, summary: dict[str, Any]) -> None:
    """写出运行前的配置和摘要文件。"""
    log_dir(config)
    write_resolved_config(config)
    write_run_summary(config, summary)


def main(argv: list[str] | None = None) -> int:
    """执行 train 入口主流程。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    config = resolve_config(args)
    provenance = prepare_train_provenance(
        mode=config.mode,
        dry_run=config.runtime.dry_run,
    )
    config = attach_provenance_to_config(config, provenance)
    summary = build_run_summary(config)
    write_startup_artifacts(config, summary)
    if config.runtime.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    final_report = run_mode(config)
    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "build_parser",
    "build_run_summary",
    "main",
    "write_startup_artifacts",
]
