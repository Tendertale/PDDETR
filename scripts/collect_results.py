#!/usr/bin/env python3
"""
Extract key experiment metrics to CSV from training logs, eval results, and speed benchmarks.

Latency measured via: python -m RLUpdate.src.eval --speed-warmup-iters 200 --batch-size {1,2}
The warmup=200 ensures stable GPU timing before measurement begins.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = REPO_ROOT / "outputs" / "rlupdate" / "mix_train" / "base"

HEADER = [
    "exp_id", "stage", "status",
    "avg_depth", "avg_query",
    "map50", "map5095",
    "latency_base", "latency_bs1",
    "latency_base_bs2", "latency_bs2",
]

STAGE_DIR = {
    "A": "stage_a_depth_ppo",
    "B": "stage_b_detector_adapt",
    "C": "stage_c_joint",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sf(value: Any) -> float | None:
    """Safe float – returns None on None / NaN / Inf / unparseable."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(v) or math.isinf(v)) else v


def nested(d: dict[str, Any] | None, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# ---------------------------------------------------------------------------
# metric extraction per stage
# ---------------------------------------------------------------------------

def extract_stage_a(run_dir: Path) -> dict[str, Any]:
    stage_dir = run_dir / STAGE_DIR["A"]
    logs = read_jsonl(stage_dir / "train_log.jsonl")
    final = read_json(stage_dir / "final_report.json") or {}

    metric_rows = [r for r in logs if "loss_mean" in r]
    eval_rows = [r for r in logs if r.get("event") == "coco_eval"]

    best_eval = max(eval_rows, key=lambda r: sf(r.get("map_50")) or float("-inf"), default=None)
    last = metric_rows[-1] if metric_rows else {}

    checkpoint = (nested(final, "best_checkpoint")
                  or nested(final, "checkpoint")
                  or str(stage_dir / "depth_best.pth"))

    return {
        "avg_depth": sf(last.get("mean_executed_layers")),
        "avg_query": sf(last.get("mean_executed_queries")),
        "map50": sf((best_eval or {}).get("map_50")),
        "map5095": sf((best_eval or {}).get("map_50_95")),
        "checkpoint": checkpoint,
    }


def extract_stage_b(run_dir: Path) -> dict[str, Any]:
    stage_dir = run_dir / STAGE_DIR["B"]
    results = read_json(stage_dir / "results.json") or {}
    final = read_json(stage_dir / "final_report.json") or {}

    class_map = results.get("class_map", [])
    if isinstance(class_map, dict):
        class_map = class_map.get("valid") or class_map.get("all") or class_map.get("data") or []
    all_entry = next((e for e in class_map if isinstance(e, dict) and e.get("class") == "all"), None)

    checkpoint = str(stage_dir / "final_best.pth")
    depth_ckpt = (nested(final, "depth_checkpoint")
                  or str(run_dir / STAGE_DIR["A"] / "depth_best.pth"))

    return {
        "avg_depth": None,
        "avg_query": None,
        "map50": sf((all_entry or {}).get("map@50")) or sf(results.get("map")),
        "map5095": sf((all_entry or {}).get("map@50:95")),
        "checkpoint": checkpoint,
        "depth_checkpoint": depth_ckpt,
    }


def extract_stage_c(run_dir: Path) -> dict[str, Any]:
    stage_dir = run_dir / STAGE_DIR["C"]
    logs = read_jsonl(stage_dir / "train_log.jsonl")
    cycle = read_json(run_dir / "cycle_report.json") or {}

    metric_rows = [r for r in logs if "epoch_reward_mean" in r]
    best = max(metric_rows, key=lambda r: sf(r.get("map_50")) or float("-inf"), default=None)
    row = best or (metric_rows[-1] if metric_rows else {})

    checkpoint = (nested(cycle, "best_checkpoint")
                  or str(stage_dir / "mix_best.pth"))

    return {
        "avg_depth": sf(row.get("mean_executed_layers")),
        "avg_query": sf(row.get("mean_executed_queries")),
        "map50": sf(row.get("map_50")),
        "map5095": sf(row.get("map_50_95")),
        "checkpoint": checkpoint,
    }


EXTRACTORS = {"A": extract_stage_a, "B": extract_stage_b, "C": extract_stage_c}


# ---------------------------------------------------------------------------
# latency via eval.py  (warmup=200)
# ---------------------------------------------------------------------------

def run_latency_eval(
    run_dir: Path,
    stage: str,
    metrics: dict[str, Any],
    config: dict[str, Any],
    batch_size: int,
    device: str | None,
) -> dict[str, Any] | None:
    checkpoint = metrics.get("checkpoint")
    if not checkpoint or not Path(checkpoint).exists():
        return None

    dataset_dir = nested(config, "dataset", "dir")
    model_size = nested(config, "model", "size", default="base")
    dataset_file = nested(config, "dataset", "file", default="auto")
    dec_layers = nested(config, "model", "dec_layers")

    if not dataset_dir:
        return None

    output_json = run_dir / f"latency_stage{stage.lower()}_bs{batch_size}.json"
    if output_json.exists():
        cached = read_json(output_json)
        if cached and cached.get("batch_size") == batch_size:
            return cached

    cmd = [
        sys.executable, "-m", "RLUpdate.src.eval",
        "--dataset-dir", str(dataset_dir),
        "--dataset-file", str(dataset_file),
        "--model-size", str(model_size),
        "--batch-size", str(batch_size),
        "--num-workers", "2",
        "--speed-warmup-iters", "200",
        "--speed-measure-iters", "500",
        "--output-json", str(output_json),
    ]
    if dec_layers is not None:
        cmd.extend(["--dec-layers", str(dec_layers)])
    if device:
        cmd.extend(["--device", device])

    # per-stage checkpoint wiring
    if stage == "A":
        base_det = nested(config, "model", "base_detector_pth")
        if not base_det:
            return None
        cmd.extend(["--base-detector-pth", str(base_det),
                    "--rl-depth-checkpoint", str(checkpoint)])
    elif stage == "B":
        depth_ckpt = metrics.get("depth_checkpoint")
        if not depth_ckpt:
            return None
        cmd.extend(["--base-detector-pth", str(checkpoint),
                    "--rl-depth-checkpoint", str(depth_ckpt)])
    else:  # Stage C
        stageb_ckpt = run_dir / STAGE_DIR["B"] / "final_best.pth"
        base = str(stageb_ckpt) if stageb_ckpt.exists() else nested(config, "model", "base_detector_pth")
        if not base:
            return None
        cmd.extend(["--base-detector-pth", str(base),
                    "--joint-checkpoint", str(checkpoint),
                    "--allow-partial-model-load"])

    try:
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    except subprocess.CalledProcessError:
        return None
    return read_json(output_json)


def extract_latency(report: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Return (baseline_latency_ms, rl_latency_ms) from eval report."""
    if not report or report.get("error"):
        return None, None
    base_speed = report.get("base_speed", {})
    rl_speed = report.get("rl_speed", {})
    return sf(base_speed.get("latency_ms_mean")), sf(rl_speed.get("latency_ms_mean"))


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------

def process_run(run_dir: Path, run_latency: bool, device: str | None) -> list[dict[str, Any]]:
    config = read_json(run_dir / "resolved_config.json") or {}
    digits = "".join(ch for ch in run_dir.name if ch.isdigit())
    exp_id = digits[-6:] if len(digits) >= 6 else digits

    has_a = (run_dir / STAGE_DIR["A"]).is_dir()
    has_b = (run_dir / STAGE_DIR["B"]).is_dir()
    has_c = (run_dir / STAGE_DIR["C"]).is_dir()
    status = "未完成" if (not has_b or not has_c) else ""

    rows: list[dict[str, Any]] = []

    for stage in ["A", "B", "C"]:
        stage_dir = run_dir / STAGE_DIR[stage]
        if not stage_dir.is_dir():
            continue

        metrics = EXTRACTORS[stage](run_dir)

        lat_base = lat_bs1 = lat_base_bs2 = lat_bs2 = None

        if run_latency and metrics.get("checkpoint"):
            r1 = run_latency_eval(run_dir, stage, metrics, config, 1, device)
            lat_base, lat_bs1 = extract_latency(r1)

            r2 = run_latency_eval(run_dir, stage, metrics, config, 2, device)
            lat_base_bs2, lat_bs2 = extract_latency(r2)

        rows.append({
            "exp_id": exp_id,
            "stage": f"Stage{stage}",
            "status": status,
            "avg_depth": metrics["avg_depth"],
            "avg_query": metrics["avg_query"],
            "map50": metrics["map50"],
            "map5095": metrics["map5095"],
            "latency_base": lat_base,
            "latency_bs1": lat_bs1,
            "latency_base_bs2": lat_base_bs2,
            "latency_bs2": lat_bs2,
        })

    return rows


def fmt(v: Any) -> str:
    if v is None:
        return "NA"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract key experiment metrics (depth, query, mAP, latency) to CSV."
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--start", type=str, default="2026-05-21_00")
    parser.add_argument("--end", type=str, default="2026-05-24_15")
    parser.add_argument("--run-latency", action="store_true",
                        help="Run eval.py to measure latency (warmup=200, bs=1 and bs=2).")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    run_dirs = sorted(
        p for p in args.base_dir.iterdir()
        if p.is_dir() and args.start <= p.name <= args.end
    )

    writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, extrasaction="ignore")
    writer.writeheader()

    for run_dir in run_dirs:
        for row in process_run(run_dir, args.run_latency, args.device):
            writer.writerow({k: fmt(v) if k not in ("exp_id", "stage", "status") else v
                             for k, v in row.items()})


if __name__ == "__main__":
    main()
