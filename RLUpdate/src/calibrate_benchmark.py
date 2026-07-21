"""Benchmark-style offline latency calibration for RF-DETR actions.

该入口对齐 POMT 的计时方式：使用 torch.utils.benchmark.Timer 对固定输入
执行 blocked_autorange。输出 JSON 兼容 calibration_utility.py。
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.utils.benchmark as bench

from RLUpdate.src.calibrate import (
    FixedActionController,
    ShadowController,
    _build_data_loader,
    _build_model,
    _build_real_controller,
    _parse_int_list,
)
from RLUpdate.src.action_space_manifest import load_pruned_action_space


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _first_batch(loader, device: torch.device) -> Any:
    samples, _ = next(iter(loader))
    return samples.to(device)


def _resolve_query_candidates(
    explicit_candidates: list[int] | None,
    *,
    max_queries: int,
    grid_start: int | None,
    grid_end: int | None,
    grid_stride: int,
) -> list[int]:
    """按 POMT token grid 风格解析 query budget 网格。"""
    if explicit_candidates is not None:
        candidates = [int(value) for value in explicit_candidates]
    else:
        start = int(max_queries if grid_start is None else grid_start)
        end = int(1 if grid_end is None else grid_end)
        stride = int(grid_stride)
        if stride <= 0:
            raise ValueError("--query-grid-stride must be positive")
        if start >= end:
            candidates = list(range(start, end - 1, -stride))
        else:
            candidates = list(range(start, end + 1, stride))
    if not candidates:
        raise ValueError("query candidate grid is empty")
    invalid = [value for value in candidates if value <= 0 or value > int(max_queries)]
    if invalid:
        raise ValueError(f"query candidates must be in [1, {max_queries}], got {invalid[:10]}")
    return candidates


def benchmark_forward_ms(model: torch.nn.Module, samples: Any, *, min_run_time: float) -> dict[str, float]:
    """用 torch benchmark 统计固定输入上的 detector forward median latency。"""

    def forward_once() -> None:
        with torch.no_grad():
            _ = model(samples)

    timer = bench.Timer(
        stmt="forward_once()",
        globals={"forward_once": forward_once},
        num_threads=1,
    )
    measurement = timer.blocked_autorange(min_run_time=float(min_run_time))
    return {
        "median_ms": round(float(measurement.median * 1000.0), 4),
        "iqr_ms": round(float(measurement.iqr * 1000.0), 4),
        "number_per_run": int(measurement.number_per_run),
    }


def run_benchmark_calibration(
    model_size: str = "base",
    base_detector_pth: str = "/home/ardeon/datasets/weights/rf-detr-base.pth",
    dataset_dir: str = "",
    depth_candidates: list[int] | None = None,
    query_candidates: list[int] | None = None,
    device_str: str = "cuda",
    num_workers: int = 0,
    min_run_time: float = 2.0,
    output_json: str = "latency_profile_benchmark.json",
    query_grid_start: int | None = None,
    query_grid_end: int | None = None,
    query_grid_stride: int = 1,
    measure_real: bool = True,
    action_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    using_action_pairs = action_pairs is not None
    explicit_query_candidates = query_candidates is not None or action_pairs is not None
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    from RLUpdate.src.modeling import get_model_spec

    model_cfg = get_model_spec(model_size).config_cls()()
    model = _build_model(model_size, base_detector_pth, str(device)).to(device)
    model_dec_layers = int(getattr(getattr(model, "transformer", None), "dec_layers", model_cfg.dec_layers))
    if action_pairs is not None:
        if not action_pairs:
            raise ValueError("action_pairs must not be empty")
        normalized_pairs = [(int(depth), int(query)) for depth, query in action_pairs]
        if len(set(normalized_pairs)) != len(normalized_pairs):
            raise ValueError("action_pairs must not contain duplicates")
        invalid = [
            pair
            for pair in normalized_pairs
            if pair[0] < 1
            or pair[0] > model_dec_layers
            or pair[1] < 1
            or pair[1] > int(model_cfg.num_queries)
        ]
        if invalid:
            raise ValueError(f"action_pairs are outside model limits: {invalid[:10]}")
        action_pairs = normalized_pairs
        depth_candidates = sorted({depth for depth, _ in action_pairs})
        query_candidates = sorted({query for _, query in action_pairs}, reverse=True)
    else:
        if depth_candidates is None:
            depth_candidates = list(range(1, model_dec_layers + 1))
        query_candidates = _resolve_query_candidates(
            query_candidates,
            max_queries=int(model_cfg.num_queries),
            grid_start=query_grid_start,
            grid_end=query_grid_end,
            grid_stride=query_grid_stride,
        )
        action_pairs = [
            (int(depth), int(query))
            for depth in depth_candidates
            for query in query_candidates
        ]

    loader = _build_data_loader(
        dataset_dir,
        num_workers,
        int(model_cfg.resolution),
        max_samples=1,
        model_size=model_size,
    )
    samples = _first_batch(loader, device)

    detector_hidden_dim = int(model_cfg.hidden_dim)
    real_controller = _build_real_controller(
        model_size,
        detector_hidden_dim,
        device,
        dec_layers=model_dec_layers,
    ).to(device) if measure_real else None

    raw_latency: dict[str, float] = OrderedDict()
    real_latency: dict[str, float] = OrderedDict()
    benchmark_meta: dict[str, dict[str, float | int]] = OrderedDict()
    errors: list[str] = []

    print(f"Device: {device}")
    print(f"Depth candidates: {depth_candidates}")
    print(f"Query candidates: {query_candidates}")
    print(f"Action pair count: {len(action_pairs)}")
    print(f"Benchmark min_run_time: {min_run_time}")
    print(f"Fixed benchmark batch size: 1")
    print(f"Measure real controller path: {measure_real}")

    for depth, query in action_pairs:
        key = f"{depth}_{query}"
        print(f"  {key} raw ...", end=" ", flush=True)
        try:
            model.set_rl_agent(FixedActionController(depth, query).to(device))
            model.eval()
            raw_result = benchmark_forward_ms(model, samples, min_run_time=min_run_time)
            raw_latency[key] = raw_result["median_ms"]
            benchmark_meta[f"{key}_raw"] = raw_result
            print(f"{raw_result['median_ms']:.2f} ms", end="")
        except Exception as exc:
            errors.append(f"{key}_raw: {exc}")
            raw_latency[key] = float("nan")
            print("ERROR", end="")

        if measure_real:
            print(" | real ...", end=" ", flush=True)
            try:
                model.set_rl_agent(ShadowController(real_controller, depth, query).to(device))
                model.eval()
                real_result = benchmark_forward_ms(model, samples, min_run_time=min_run_time)
                real_latency[key] = real_result["median_ms"]
                benchmark_meta[f"{key}_real"] = real_result
                print(f"{real_result['median_ms']:.2f} ms")
            except Exception as exc:
                errors.append(f"{key}_real: {exc}")
                real_latency[key] = float("nan")
                print("ERROR")
        else:
            real_latency[key] = raw_latency[key]
            print("")

    model.set_rl_agent(None)

    overhead_ms: dict[str, float] = OrderedDict()
    for key in raw_latency:
        raw = raw_latency[key]
        real = real_latency[key]
        if not measure_real:
            overhead_ms[key] = 0.0
        elif raw != raw or real != real:
            overhead_ms[key] = float("nan")
        else:
            overhead_ms[key] = round(float(real - raw), 4)

    report = {
        "model_size": model_size,
        "base_detector_pth": base_detector_pth,
        "device": str(device),
        "depth_candidates": depth_candidates,
        "query_candidates": query_candidates,
        "selected_action_pairs": [
            {"depth": int(depth), "query": int(query)} for depth, query in action_pairs
        ],
        "query_grid": {
            "style": "explicit_pairs" if using_action_pairs else (
                "explicit" if explicit_query_candidates else "pomt_range"
            ),
            "start": query_candidates[0],
            "end": query_candidates[-1],
            "stride": int(query_grid_stride),
        },
        "benchmark_tool": "torch.utils.benchmark.Timer.blocked_autorange",
        "benchmark_min_run_time": float(min_run_time),
        "benchmark_batch_size": 1,
        "latency_profile": real_latency if measure_real else raw_latency,
        "raw_latency": raw_latency,
        "real_latency": real_latency if measure_real else {},
        "controller_overhead_ms": overhead_ms,
        "benchmark_meta": benchmark_meta,
        "with_controller": bool(measure_real),
        "errors": errors,
    }

    output_path = _resolve_path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to: {output_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark-style calibrate (depth, query) latency profile.")
    parser.add_argument("--model-size", type=str, default="base")
    parser.add_argument("--base-detector-pth", type=str, default="/home/ardeon/datasets/weights/rf-detr-base.pth")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-grid-start", type=int, default=None)
    parser.add_argument("--query-grid-end", type=int, default=None)
    parser.add_argument("--query-grid-stride", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--min-run-time", type=float, default=2.0)
    parser.add_argument("--output-json", type=str, default="latency_profile_benchmark.json")
    parser.add_argument("--skip-real", action="store_true", help="POMT-style raw-only calibration without controller overhead")
    parser.add_argument("--action-space-json", type=str, default=None)
    parser.add_argument("--profile", type=str, default="balanced")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    action_pairs = None
    if args.action_space_json:
        if args.depth_candidates is not None or args.query_candidates is not None or args.query_grid_start is not None:
            raise ValueError(
                "--action-space-json cannot be combined with explicit depth/query candidates"
            )
        pruned = load_pruned_action_space(
            args.action_space_json,
            profile=args.profile,
            expected_model_size=args.model_size,
        )
        action_pairs = list(pruned.selected_pairs)
    run_benchmark_calibration(
        model_size=args.model_size,
        base_detector_pth=args.base_detector_pth,
        dataset_dir=args.dataset_dir,
        depth_candidates=args.depth_candidates,
        query_candidates=args.query_candidates,
        device_str=args.device,
        num_workers=args.num_workers,
        min_run_time=args.min_run_time,
        output_json=args.output_json,
        query_grid_start=args.query_grid_start,
        query_grid_end=args.query_grid_end,
        query_grid_stride=args.query_grid_stride,
        measure_real=not args.skip_real,
        action_pairs=action_pairs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
