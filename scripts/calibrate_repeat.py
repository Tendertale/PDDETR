#!/usr/bin/env python3
"""Repeat RLUpdate latency calibration N times and aggregate mean results.

Example:
  python scripts/calibrate_repeat.py \
    --model-size medium \
    --base-detector-pth /home/ardeon/datasets/weights/rf-detr-medium.pth \
    --dataset-dir /home/ardeon/datasets/coco2017 \
    --runs 10 \
    --measure 120 \
    --output-json outputs/标定/latency_medium_avg10.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from RLUpdate.src.calibrate import run_calibration


def _parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("Expected at least one integer")
    try:
        return [int(item) for item in items]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected comma-separated integers, got {value!r}") from exc


def _mean_nested_metric(reports: list[dict[str, Any]], key: str) -> dict[str, float]:
    metric_keys: set[str] = set()
    for report in reports:
        metric_keys.update(report.get(key, {}).keys())
    output: dict[str, float] = {}
    for metric_key in sorted(metric_keys):
        values = [
            float(report[key][metric_key])
            for report in reports
            if metric_key in report.get(key, {})
        ]
        if values:
            output[metric_key] = round(mean(values), 4)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Repeat latency calibration and aggregate mean results.")
    parser.add_argument("--model-size", required=True, choices=["base", "nano", "small", "medium", "large"])
    parser.add_argument("--base-detector-pth", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--runs", type=int, required=True, help="Number of repeated calibration runs.")
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--measure", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-json", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")

    output_path = Path(args.output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir = output_path.parent / f"{output_path.stem}_runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    reports: list[dict[str, Any]] = []
    run_outputs: list[str] = []

    for idx in range(1, args.runs + 1):
        per_run_output = run_dir / f"run_{idx}.json"
        print(f"[run {idx}/{args.runs}] output={per_run_output}", flush=True)
        report = run_calibration(
            model_size=args.model_size,
            base_detector_pth=args.base_detector_pth,
            dataset_dir=args.dataset_dir,
            depth_candidates=args.depth_candidates,
            query_candidates=args.query_candidates,
            warmup=args.warmup,
            measure=args.measure,
            device_str=args.device,
            num_workers=args.num_workers,
            output_json=str(per_run_output),
        )
        reports.append(report)
        run_outputs.append(str(per_run_output))

    aggregated = {
        "model_size": args.model_size,
        "base_detector_pth": args.base_detector_pth,
        "dataset_dir": args.dataset_dir,
        "runs": args.runs,
        "depth_candidates": reports[0].get("depth_candidates", []),
        "query_candidates": reports[0].get("query_candidates", []),
        "warmup_iters": args.warmup,
        "measure_iters": args.measure,
        "device": reports[0].get("device", args.device),
        "run_outputs": run_outputs,
        "raw_latency_mean": _mean_nested_metric(reports, "raw_latency"),
        "real_latency_mean": _mean_nested_metric(reports, "real_latency"),
        "controller_overhead_mean": _mean_nested_metric(reports, "controller_overhead_ms"),
    }

    output_path.write_text(json.dumps(aggregated, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved aggregate report to: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
