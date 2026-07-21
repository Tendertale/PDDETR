"""CCM-direct depth diagnostic evaluation entrypoint.

This module provides an inference-only diagnostic path that keeps the existing
detector / dataset / COCO eval stack intact, but replaces the learned PPO
depth policy with a lightweight controller:

    CCM score -> bucket -> fixed depth

The goal is to answer whether the deployment overhead mainly comes from the
Depth Agent's StateEncoder + Actor/Critic, without changing any training-time
behaviour.
"""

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
from RLUpdate.src.eval import (  # reuse the existing eval stack
    _attach_rl_agent,
    _benchmark_speed,
    _build_eval_loader,
    _configure_eval_args,
    _detect_dataset_file,
    _extract_main_metrics,
    _resolve_num_classes,
    _resolve_path,
)
from RLUpdate.src.modeling import build_model_wrapper, get_default_dec_layers
from rfdetr.detr import RFDETR
from rfdetr.engine import evaluate
from rfdetr.models import build_criterion_and_postprocessors


class CCMDirectDepthController(torch.nn.Module):
    """Inference-only depth controller: complexity bucket -> fixed depth.

    This wrapper reuses the Stage A checkpoint's CCM module to produce
    complexity features / score, but bypasses the learned actor-critic head.
    """

    def __init__(
        self,
        *,
        depth_agent: torch.nn.Module,
        bucket_to_depth: tuple[int, ...],
        fixed_query_budget: int | None = None,
    ) -> None:
        super().__init__()
        if not bucket_to_depth:
            raise ValueError("bucket_to_depth must not be empty")
        self.depth_agent = depth_agent
        self.bucket_to_depth = tuple(int(v) for v in bucket_to_depth)
        self.fixed_query_budget = int(fixed_query_budget) if fixed_query_budget is not None else None
        self.complexity_input_source = str(
            getattr(depth_agent, "complexity_input_source", "flatten_token")
        ).strip().lower()

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        max_layers: int | None = None,
        temperature: float | None = None,
        complexity_features: torch.Tensor | None = None,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del deterministic, temperature, complexity_features
        complexity_output = self.depth_agent.infer_complexity_from_input(
            x,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        if complexity_output is None:
            raise ValueError("Depth agent checkpoint does not contain a CCM module; cannot build CCM-direct policy.")

        score = complexity_output.score.detach().reshape(-1)
        bucket = self.depth_agent._score_to_complexity_bucket(score)  # reuse existing bucket semantics
        if bucket is None:
            raise ValueError("Depth agent checkpoint did not expose a valid complexity bucket mapping.")

        table = torch.tensor(self.bucket_to_depth, device=score.device, dtype=torch.long)
        max_bucket = int(bucket.max().item()) if bucket.numel() > 0 else -1
        if max_bucket >= int(table.numel()):
            raise ValueError(
                "bucket_to_depth length must cover all CCM buckets: "
                f"max bucket={max_bucket}, table={list(self.bucket_to_depth)}"
            )

        selected_depth = table[bucket.to(dtype=torch.long)]
        selected_depth = selected_depth.clamp(min=1)
        if max_layers is not None:
            selected_depth = selected_depth.clamp(max=int(max_layers))

        action: dict[str, torch.Tensor] = {
            "num_layers": selected_depth,
            "requested_num_layers": selected_depth,
            "raw_depth_action": bucket.to(dtype=torch.long),
            "complexity_score": score,
            "complexity_bucket": bucket.to(dtype=torch.long),
        }

        if self.fixed_query_budget is not None:
            batch_size = int(x.shape[0])
            q = torch.full((batch_size,), int(self.fixed_query_budget), device=score.device, dtype=torch.long)
            action["num_queries"] = q
            action["requested_num_queries"] = q
            action["raw_query_action"] = torch.zeros(batch_size, device=score.device, dtype=torch.long)

        zeros = torch.zeros(score.shape[0], device=score.device)
        log_prob = {"depth": zeros}
        value = {"depth": zeros.unsqueeze(-1)}
        entropy = {"depth": zeros}
        if self.fixed_query_budget is not None:
            log_prob["query"] = zeros
            value["query"] = zeros.unsqueeze(-1)
            entropy["query"] = zeros
        return action, log_prob, value, entropy


def _parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one integer")
    return [int(item) for item in items]


def run_ccm_direct_eval(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = _resolve_path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")
    depth_checkpoint_path = _resolve_path(args.rl_depth_checkpoint)
    if not depth_checkpoint_path.exists():
        raise FileNotFoundError(f"RL depth checkpoint not found: {depth_checkpoint_path}")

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
    direct_wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=base_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )

    base_args = _configure_eval_args(base_wrapper, dataset_file, dataset_dir, device, args)
    direct_args = _configure_eval_args(direct_wrapper, dataset_file, dataset_dir, device, args)
    data_loader_val, base_ds = _build_eval_loader(base_args, base_wrapper.model.resolution)
    criterion, postprocess = build_criterion_and_postprocessors(base_args)
    criterion = criterion.to(device)

    controller, dims = build_independent_controller_from_checkpoints(
        depth_checkpoint_path=str(depth_checkpoint_path),
        detector_feature_dim=int(direct_args.hidden_dim),
        device=device,
        fixed_query_budget=args.fixed_query_budget,
    )
    if controller.depth_agent is None:
        raise ValueError("Depth checkpoint did not produce a depth PPO agent.")

    direct_controller = CCMDirectDepthController(
        depth_agent=controller.depth_agent,
        bucket_to_depth=tuple(args.bucket_to_depth),
        fixed_query_budget=args.fixed_query_budget,
    ).to(device)
    direct_controller.eval()

    base_model = base_wrapper.model.model.to(device)
    direct_model = direct_wrapper.model.model.to(device)

    _attach_rl_agent(base_model, None)
    base_stats, _ = evaluate(base_model, criterion, postprocess, data_loader_val, base_ds, device, base_args)
    base_speed = _benchmark_speed(
        base_model,
        data_loader_val,
        device,
        warmup_iters=args.speed_warmup_iters,
        measure_iters=args.speed_measure_iters,
    )

    _attach_rl_agent(direct_model, direct_controller)
    try:
        direct_stats, _ = evaluate(direct_model, criterion, postprocess, data_loader_val, base_ds, device, direct_args)
        direct_speed = _benchmark_speed(
            direct_model,
            data_loader_val,
            device,
            warmup_iters=args.speed_warmup_iters,
            measure_iters=args.speed_measure_iters,
        )
    finally:
        _attach_rl_agent(direct_model, None)

    base_metrics = _extract_main_metrics(base_stats)
    direct_metrics = _extract_main_metrics(direct_stats)
    base_latency = base_speed["latency_ms_mean"]
    direct_latency = direct_speed["latency_ms_mean"]
    base_fps = base_speed["fps"]
    direct_fps = direct_speed["fps"]
    report = {
        "mode": "ccm_direct_depth_eval",
        "model_size": args.model_size,
        "dataset_file": dataset_file,
        "dataset_dir": str(dataset_dir),
        "base_detector_pth": str(base_detector_pth),
        "rl_depth_checkpoint": str(depth_checkpoint_path),
        "batch_size": int(args.batch_size),
        "device": str(device),
        "dec_layers": int(dec_layers),
        "bucket_to_depth": list(args.bucket_to_depth),
        "fixed_query_budget": args.fixed_query_budget,
        "depth_agent_shape": {
            "feature_dim": dims.get("feature_dim"),
            "hidden_dim": dims.get("hidden_dim"),
            "depth_action_dim": dims.get("depth_action_dim"),
        },
        "base_metrics": base_metrics,
        "ccm_direct_metrics": direct_metrics,
        "delta_ccm_direct_minus_base": {key: direct_metrics[key] - base_metrics[key] for key in direct_metrics},
        "base_speed": base_speed,
        "ccm_direct_speed": direct_speed,
        "delta_speed_ccm_direct_minus_base": {
            "latency_ms_mean": direct_latency - base_latency,
            "fps": direct_fps - base_fps,
        },
        "latency_drop_ratio": ((base_latency - direct_latency) / base_latency) if base_latency > 0 else float("nan"),
        "fps_gain_ratio": (direct_fps / base_fps - 1.0) if base_fps > 0 else float("nan"),
    }
    output_path = _resolve_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate CCM-direct depth policy against a fixed detector baseline.")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--dataset-file", type=str, default="auto")
    parser.add_argument("--model-size", type=str, default="base")
    parser.add_argument("--base-detector-pth", type=str, default="/home/ardeon/datasets/weights/rf-detr-base.pth")
    parser.add_argument("--rl-depth-checkpoint", type=str, required=True)
    parser.add_argument("--bucket-to-depth", type=_parse_int_list, default=[1, 2, 3, 3])
    parser.add_argument("--fixed-query-budget", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--square-resize-div-64", action="store_true", default=True)
    parser.add_argument("--eval-max-dets", type=int, default=100)
    parser.add_argument("--fp16-eval", action="store_true", default=False)
    parser.add_argument("--speed-warmup-iters", type=int, default=200)
    parser.add_argument("--speed-measure-iters", type=int, default=120)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--output-json", type=str, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_ccm_direct_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
