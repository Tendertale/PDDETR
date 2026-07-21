"""使用统一 eval 口径标定固定 ``(depth, query)`` 动作的延迟。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from RLUpdate.src.calibrate import FixedActionController, _build_model, _build_data_loader, _parse_int_list, _resolve_path
from RLUpdate.src.action_space_manifest import load_pruned_action_space
from RLUpdate.src.eval import _benchmark_speed
from RLUpdate.src.modeling import get_model_spec


def _resolve_query_candidates(args: argparse.Namespace, max_queries: int) -> list[int]:
    """解析显式候选或连续 Query 网格。"""
    if args.query_candidates is not None:
        candidates = [int(value) for value in args.query_candidates]
    else:
        start = int(args.query_grid_start)
        end = int(args.query_grid_end)
        stride = int(args.query_grid_stride)
        if stride <= 0:
            raise ValueError("--query-grid-stride must be positive")
        stop = end - 1 if start >= end else end + 1
        signed_stride = -stride if start >= end else stride
        candidates = list(range(start, stop, signed_stride))
    if not candidates:
        raise ValueError("query candidate grid is empty")
    invalid = [value for value in candidates if value < 1 or value > int(max_queries)]
    if invalid:
        raise ValueError(f"query candidates must be in [1, {max_queries}], got {invalid[:10]}")
    return candidates


def run_reference_calibration(
    *,
    model_size: str,
    base_detector_pth: str,
    dataset_dir: str,
    depth_candidates: list[int],
    query_candidates: list[int],
    warmup: int,
    measure: int,
    device_str: str,
    num_workers: int,
    output_json: str,
    overwrite: bool = False,
    action_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    if str(device_str).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device_str}")
    device = torch.device(device_str)
    model_cfg = get_model_spec(model_size).config_cls()()
    model = _build_model(model_size, base_detector_pth, str(device)).to(device)
    loader = _build_data_loader(
        dataset_dir,
        num_workers,
        int(model_cfg.resolution),
        max_samples=warmup + measure,
        model_size=model_size,
    )
    eval_latency: dict[str, float] = OrderedDict()
    eval_diagnostics: dict[str, dict[str, float]] = OrderedDict()
    errors: list[str] = []

    resolved_pairs = action_pairs or [
        (int(depth), int(query))
        for depth in depth_candidates
        for query in query_candidates
    ]
    for depth, query in resolved_pairs:
            key = f"{depth}_{query}"
            controller = FixedActionController(num_layers=depth, num_queries=query).to(device)
            model.set_rl_agent(controller)
            model.eval()
            try:
                speed = _benchmark_speed(
                    model,
                    loader,
                    device,
                    warmup_iters=warmup,
                    measure_iters=measure,
                )
                # 正式指标固定为 eval benchmark 的 P50，降低偶发抖动对 Pareto 的影响。
                eval_latency[key] = round(float(speed["latency_ms_p50"]), 4)
                eval_diagnostics[key] = {
                    "latency_ms_mean": round(float(speed["latency_ms_mean"]), 4),
                    "latency_ms_p50": round(float(speed["latency_ms_p50"]), 4),
                    "latency_ms_p90": round(float(speed["latency_ms_p90"]), 4),
                    "latency_ms_p95": round(float(speed["latency_ms_p95"]), 4),
                    "fps": round(float(speed["fps"]), 4),
                }
            except Exception as exc:
                errors.append(f"{key}: {exc}")
                eval_latency[key] = float("nan")
                eval_diagnostics[key] = {
                    "latency_ms_mean": float("nan"),
                    "latency_ms_p50": float("nan"),
                    "latency_ms_p90": float("nan"),
                    "latency_ms_p95": float("nan"),
                    "fps": float("nan"),
                }
            finally:
                model.set_rl_agent(None)

    report = {
        "mode": "eval_latency_calibration",
        "model_size": model_size,
        "base_detector_pth": base_detector_pth,
        "dataset_dir": str(dataset_dir),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "resolution": int(model_cfg.resolution),
        "batch_size": 1,
        "precision": "fp32",
        "num_workers": int(num_workers),
        "depth_candidates": list(depth_candidates),
        "query_candidates": list(query_candidates),
        "selected_action_pairs": [
            {"depth": int(depth), "query": int(query)} for depth, query in resolved_pairs
        ],
        "warmup_iters": int(warmup),
        "measure_iters": int(measure),
        "latency_metric": {
            "name": "eval_latency_ms",
            "source": "RLUpdate.src.eval._benchmark_speed.latency_ms_p50",
            "aggregation": "p50",
            "scope": "model_forward",
            "includes_data_loading": False,
            "includes_postprocess": False,
        },
        "eval_latency": eval_latency,
        "eval_diagnostics": eval_diagnostics,
        "errors": errors,
    }
    output_path = _resolve_path(output_json)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="使用 eval benchmark 标定固定 depth/query 动作延迟。")
    parser.add_argument("--model-size", type=str, default="base")
    parser.add_argument("--base-detector-pth", type=str, default="/home/ardeon/datasets/weights/rf-detr-base.pth")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-grid-start", type=int, default=300)
    parser.add_argument("--query-grid-end", type=int, default=1)
    parser.add_argument("--query-grid-stride", type=int, default=1)
    parser.add_argument("--action-space-json", type=str, default=None)
    parser.add_argument("--profile", type=str, default="balanced")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--measure", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--output-json", type=str, default="eval_latency.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_cfg = get_model_spec(args.model_size).config_cls()()
    action_pairs: list[tuple[int, int]] | None = None
    if args.action_space_json:
        if args.depth_candidates is not None or args.query_candidates is not None:
            raise ValueError("--action-space-json cannot be combined with explicit depth/query candidates")
        action_space = load_pruned_action_space(
            args.action_space_json,
            profile=args.profile,
            expected_model_size=args.model_size,
        )
        action_pairs = list(action_space.selected_pairs)
        depth_candidates = sorted({depth for depth, _ in action_pairs})
        query_candidates = sorted({query for _, query in action_pairs}, reverse=True)
    else:
        depth_candidates = args.depth_candidates or list(range(1, int(model_cfg.dec_layers) + 1))
        query_candidates = _resolve_query_candidates(args, int(model_cfg.num_queries))
    report = run_reference_calibration(
        model_size=args.model_size,
        base_detector_pth=args.base_detector_pth,
        dataset_dir=args.dataset_dir,
        depth_candidates=depth_candidates,
        query_candidates=query_candidates,
        warmup=args.warmup,
        measure=args.measure,
        device_str=args.device,
        num_workers=args.num_workers,
        output_json=args.output_json,
        overwrite=args.overwrite,
        action_pairs=action_pairs,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
