"""部署态 depth controller 评估入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


def _resolve_repo_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in current.parents:
        if (candidate / "RLUpdate").is_dir() and (candidate / "src" / "rfdetr").is_dir():
            return candidate
    raise RuntimeError(f"Could not resolve VibeRDP repo root from {current}")


REPO_ROOT = _resolve_repo_root()
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from RLUpdate.src.checkpoint_adapter import build_independent_controller_from_checkpoints
from RLUpdate.src.deploy_checkpoint import load_deploy_depth_controller_from_checkpoint
from RLUpdate.src.eval import (
    _attach_rl_agent,
    _benchmark_speed,
    _build_eval_loader,
    _configure_eval_args,
    _detect_dataset_file,
    _extract_main_metrics,
    _resolve_num_classes,
    _resolve_path,
)
from RLUpdate.src.eval_ccm_direct import CCMDirectDepthController
from RLUpdate.src.modeling import build_model_wrapper, get_default_dec_layers
from rfdetr.engine import evaluate
from rfdetr.models import build_criterion_and_postprocessors


def _parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one integer")
    return [int(item) for item in items]


def _build_policy(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    if args.deploy_depth_checkpoint is not None:
        policy, meta = load_deploy_depth_controller_from_checkpoint(args.deploy_depth_checkpoint, device=device)
        return policy, {
            "policy_type": "deploy_depth_checkpoint",
            **meta,
        }

    if args.rl_depth_checkpoint is None:
        raise ValueError("Either --deploy-depth-checkpoint or --rl-depth-checkpoint is required.")
    controller, dims = build_independent_controller_from_checkpoints(
        depth_checkpoint_path=str(_resolve_path(args.rl_depth_checkpoint)),
        detector_feature_dim=int(args.hidden_dim),
        device=device,
        fixed_query_budget=args.fixed_query_budget,
    )
    if controller.depth_agent is None:
        raise ValueError("Depth checkpoint did not produce a depth PPO agent.")
    if not args.bucket_to_depth:
        raise ValueError("--bucket-to-depth is required when using --rl-depth-checkpoint fallback mode.")
    policy = CCMDirectDepthController(
        depth_agent=controller.depth_agent,
        bucket_to_depth=tuple(args.bucket_to_depth),
        fixed_query_budget=args.fixed_query_budget,
    ).to(device)
    policy.eval()
    return policy, {
        "policy_type": "bucket_map_fallback",
        "rl_depth_checkpoint": str(_resolve_path(args.rl_depth_checkpoint)),
        "bucket_to_depth": list(args.bucket_to_depth),
        "fixed_query_budget": args.fixed_query_budget,
        "feature_dim": dims.get("feature_dim"),
        "hidden_dim": dims.get("hidden_dim"),
        "depth_action_dim": dims.get("depth_action_dim"),
    }


def run_deploy_depth_eval(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = _resolve_path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")
    dataset_file = _detect_dataset_file(dataset_dir, args.dataset_file)
    num_classes = _resolve_num_classes(dataset_file, dataset_dir)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dec_layers = args.dec_layers if args.dec_layers is not None else get_default_dec_layers(args.model_size)
    base_detector_pth = args.base_detector_pth

    base_wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=base_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )
    deploy_wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=base_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )
    base_args = _configure_eval_args(base_wrapper, dataset_file, dataset_dir, device, args)
    deploy_args = _configure_eval_args(deploy_wrapper, dataset_file, dataset_dir, device, args)
    data_loader_val, base_ds = _build_eval_loader(base_args, base_wrapper.model.resolution)
    criterion, postprocess = build_criterion_and_postprocessors(base_args)
    criterion = criterion.to(device)
    policy, policy_meta = _build_policy(args, device)

    base_model = base_wrapper.model.model.to(device)
    deploy_model = deploy_wrapper.model.model.to(device)

    _attach_rl_agent(base_model, None)
    base_stats, _ = evaluate(base_model, criterion, postprocess, data_loader_val, base_ds, device, base_args)
    base_speed = _benchmark_speed(
        base_model,
        data_loader_val,
        device,
        warmup_iters=args.speed_warmup_iters,
        measure_iters=args.speed_measure_iters,
    )

    _attach_rl_agent(deploy_model, policy)
    try:
        deploy_stats, _ = evaluate(deploy_model, criterion, postprocess, data_loader_val, base_ds, device, deploy_args)
        deploy_speed = _benchmark_speed(
            deploy_model,
            data_loader_val,
            device,
            warmup_iters=args.speed_warmup_iters,
            measure_iters=args.speed_measure_iters,
        )
    finally:
        _attach_rl_agent(deploy_model, None)

    base_metrics = _extract_main_metrics(base_stats)
    deploy_metrics = _extract_main_metrics(deploy_stats)
    base_latency = base_speed["latency_ms_mean"]
    deploy_latency = deploy_speed["latency_ms_mean"]
    base_fps = base_speed["fps"]
    deploy_fps = deploy_speed["fps"]
    report = {
        "mode": "deploy_depth_eval",
        "model_size": args.model_size,
        "dataset_file": dataset_file,
        "dataset_dir": str(dataset_dir),
        "base_detector_pth": str(base_detector_pth),
        "batch_size": int(args.batch_size),
        "device": str(device),
        "dec_layers": int(dec_layers),
        "policy": policy_meta,
        "base_metrics": base_metrics,
        "deploy_metrics": deploy_metrics,
        "delta_deploy_minus_base": {key: deploy_metrics[key] - base_metrics[key] for key in deploy_metrics},
        "base_speed": base_speed,
        "deploy_speed": deploy_speed,
        "delta_speed_deploy_minus_base": {
            "latency_ms_mean": deploy_latency - base_latency,
            "fps": deploy_fps - base_fps,
        },
        "latency_drop_ratio": ((base_latency - deploy_latency) / base_latency) if base_latency > 0 else float("nan"),
        "fps_gain_ratio": (deploy_fps / base_fps - 1.0) if base_fps > 0 else float("nan"),
    }
    output_path = _resolve_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate deploy-time depth controller overhead.")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--dataset-file", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--model-size", type=str, choices=["base", "nano", "small", "medium", "large"], required=True)
    parser.add_argument("--base-detector-pth", type=str, required=True)
    parser.add_argument("--deploy-depth-checkpoint", type=str, default=None)
    parser.add_argument("--rl-depth-checkpoint", type=str, default=None)
    parser.add_argument("--bucket-to-depth", type=_parse_int_list, default=[])
    parser.add_argument("--fixed-query-budget", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--eval-max-dets", type=int, default=100)
    parser.add_argument("--fp16-eval", action="store_true")
    parser.add_argument("--speed-warmup-iters", type=int, default=20)
    parser.add_argument("--speed-measure-iters", type=int, default=120)
    parser.add_argument("--square-resize-div-64", dest="square_resize_div_64", action="store_true")
    parser.add_argument("--no-square-resize-div-64", dest="square_resize_div_64", action="store_false")
    parser.set_defaults(square_resize_div_64=True)
    parser.add_argument("--hidden-dim", type=int, default=256)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_deploy_depth_eval(args)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
