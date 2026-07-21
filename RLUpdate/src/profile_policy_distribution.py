"""Profile policy action distribution on the validation set.

This is a diagnostics-only entrypoint that runs a detector with an attached
controller and records:

- executed layer distribution
- mean executed layers
- unique action count
- executed query distribution
- optional per-image action records

The implementation is intentionally isolated from the existing eval / training
entrypoints so that it does not change the current experiment semantics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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
from RLUpdate.src.eval import (
    _attach_rl_agent,
    _build_eval_loader,
    _configure_eval_args,
    _detect_dataset_file,
    _resolve_num_classes,
    _resolve_path,
)
from RLUpdate.src.modeling import build_model_wrapper, get_default_dec_layers


def _counter_to_ratio_dict(values: list[int]) -> dict[str, dict[str, float]]:
    counts = Counter(int(v) for v in values)
    total = max(1, sum(counts.values()))
    return {
        str(k): {"count": int(v), "ratio": round(v / total, 4)}
        for k, v in sorted(counts.items())
    }


def run_profile(args: argparse.Namespace) -> dict[str, Any]:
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

    wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=args.base_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )
    model_args = _configure_eval_args(wrapper, dataset_file, dataset_dir, device, args)
    data_loader_val, _ = _build_eval_loader(model_args, wrapper.model.resolution)
    model = wrapper.model.model.to(device)

    controller, dims = build_independent_controller_from_checkpoints(
        depth_checkpoint_path=str(depth_checkpoint_path),
        detector_feature_dim=int(model_args.hidden_dim),
        device=device,
        fixed_query_budget=args.fixed_query_budget,
    )
    _attach_rl_agent(model, controller)

    executed_layers: list[int] = []
    executed_queries: list[int] = []
    per_image: list[dict[str, Any]] = []

    model.eval()
    with torch.no_grad():
        seen = 0
        for samples, targets in data_loader_val:
            samples = samples.to(device)
            outputs = model(samples)

            depth_tensor = outputs.get("executed_layers")
            if torch.is_tensor(depth_tensor):
                depths = [int(v) for v in depth_tensor.detach().cpu().reshape(-1).tolist()]
                executed_layers.extend(depths)
            else:
                depths = []

            query_tensor = outputs.get("executed_queries")
            if torch.is_tensor(query_tensor):
                queries = [int(v) for v in query_tensor.detach().cpu().reshape(-1).tolist()]
                executed_queries.extend(queries)
            else:
                queries = []

            image_ids: list[int | None] = []
            for target in targets:
                image_id = target.get("image_id")
                if torch.is_tensor(image_id):
                    image_ids.append(int(image_id.reshape(-1)[0].item()))
                elif image_id is None:
                    image_ids.append(None)
                else:
                    image_ids.append(int(image_id))
            for idx, image_id in enumerate(image_ids):
                row: dict[str, Any] = {"image_id": image_id}
                if idx < len(depths):
                    row["depth"] = depths[idx]
                if idx < len(queries):
                    row["query"] = queries[idx]
                per_image.append(row)
            seen += len(image_ids)
            if args.max_images is not None and seen >= int(args.max_images):
                break

    report = {
        "mode": "profile_policy_distribution",
        "model_size": args.model_size,
        "base_detector_pth": str(args.base_detector_pth),
        "rl_depth_checkpoint": str(depth_checkpoint_path),
        "dataset_dir": str(dataset_dir),
        "dataset_file": dataset_file,
        "device": str(device),
        "dec_layers": int(dec_layers),
        "fixed_query_budget": args.fixed_query_budget,
        "depth_agent_shape": dims,
        "num_samples": len(per_image),
        "mean_executed_layers": (sum(executed_layers) / len(executed_layers)) if executed_layers else 0.0,
        "num_unique_actions": len(set(executed_layers)),
        "executed_layer_distribution": _counter_to_ratio_dict(executed_layers),
        "executed_query_distribution": _counter_to_ratio_dict(executed_queries),
        "per_image": per_image if args.record_per_image else [],
    }
    output_path = _resolve_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile validation-set action distribution for a depth PPO checkpoint.")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--dataset-file", type=str, default="auto")
    parser.add_argument("--model-size", type=str, default="base")
    parser.add_argument("--base-detector-pth", type=str, default="/home/ardeon/datasets/weights/rf-detr-base.pth")
    parser.add_argument("--rl-depth-checkpoint", type=str, required=True)
    parser.add_argument("--fixed-query-budget", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--square-resize-div-64", action="store_true", default=True)
    parser.add_argument("--eval-max-dets", type=int, default=100)
    parser.add_argument("--fp16-eval", action="store_true", default=False)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--record-per-image", action="store_true")
    parser.add_argument("--output-json", type=str, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_profile(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
