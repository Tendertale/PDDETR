"""Repeated query-grid benchmark and waveform plotting for RF-DETR.

用于 POMT-style workload 曲线实验：
- medium / large 分别标定；
- query budget 按连续网格逐点扫描；
- 每个 (model, depth, query) 重复多次；
- 输出逐次明细、聚合表和 query-latency 波形图。
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

import torch

from RLUpdate.src.calibrate import FixedActionController, _build_data_loader, _build_model, _parse_int_list
from RLUpdate.src.calibrate_benchmark import _first_batch, _resolve_query_candidates, benchmark_forward_ms
from RLUpdate.src.modeling import get_model_spec


DETAIL_FIELDS = [
    "model_size",
    "repeat_index",
    "depth",
    "query",
    "action_key",
    "latency_ms",
    "iqr_ms",
    "number_per_run",
    "device",
    "batch_size",
    "resolution",
    "patch_size",
    "num_windows",
    "min_run_time",
    "benchmark_tool",
]

AGG_FIELDS = [
    "model_size",
    "depth",
    "query",
    "action_key",
    "repeat_count",
    "latency_mean_ms",
    "latency_median_ms",
    "latency_std_ms",
    "latency_min_ms",
    "latency_max_ms",
    "iqr_mean_ms",
]


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _parse_model_list(value: str) -> list[str]:
    models = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not models:
        raise ValueError("Expected at least one model size")
    return models


def _parse_detector_overrides(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--detector-pth must use '<model_size>=<path>'")
        model_size, path = value.split("=", 1)
        result[model_size.strip().lower()] = path.strip()
    return result


def _detector_path(model_size: str, weights_dir: Path, overrides: dict[str, str]) -> Path:
    if model_size in overrides:
        return _resolve_path(overrides[model_size])
    return _resolve_path(weights_dir / get_model_spec(model_size).default_detector_pth)


def _load_completed(path: Path) -> set[tuple[str, int, int, int]]:
    if not path.exists():
        return set()
    completed: set[tuple[str, int, int, int]] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            completed.add(
                (
                    row["model_size"],
                    int(row["repeat_index"]),
                    int(row["depth"]),
                    int(row["query"]),
                )
            )
    return completed


def _append_row(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def _read_detail_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_aggregate(detail_csv: Path, aggregate_csv: Path) -> list[dict[str, Any]]:
    rows = _read_detail_rows(detail_csv)
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model_size"], int(row["depth"]), int(row["query"]))].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (model_size, depth, query), group_rows in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
        latencies = [float(row["latency_ms"]) for row in group_rows if math.isfinite(float(row["latency_ms"]))]
        iqrs = [float(row["iqr_ms"]) for row in group_rows if math.isfinite(float(row["iqr_ms"]))]
        if not latencies:
            continue
        aggregate_rows.append(
            {
                "model_size": model_size,
                "depth": depth,
                "query": query,
                "action_key": f"{depth}_{query}",
                "repeat_count": len(latencies),
                "latency_mean_ms": round(mean(latencies), 6),
                "latency_median_ms": round(median(latencies), 6),
                "latency_std_ms": round(pstdev(latencies), 6) if len(latencies) > 1 else 0.0,
                "latency_min_ms": round(min(latencies), 6),
                "latency_max_ms": round(max(latencies), 6),
                "iqr_mean_ms": round(mean(iqrs), 6) if iqrs else float("nan"),
            }
        )

    aggregate_csv.parent.mkdir(parents=True, exist_ok=True)
    with aggregate_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AGG_FIELDS)
        writer.writeheader()
        writer.writerows(aggregate_rows)
    return aggregate_rows


def _plot_waveforms(detail_csv: Path, aggregate_rows: list[dict[str, Any]], plot_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    detail_rows = _read_detail_rows(detail_csv)
    plot_dir.mkdir(parents=True, exist_ok=True)

    by_model_repeat: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in detail_rows:
        by_model_repeat[(row["model_size"], int(row["repeat_index"]))].append(row)

    for (model_size, repeat_index), rows in sorted(by_model_repeat.items()):
        fig, ax = plt.subplots(figsize=(12, 6))
        by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_depth[int(row["depth"])].append(row)
        for depth, depth_rows in sorted(by_depth.items()):
            ordered = sorted(depth_rows, key=lambda row: int(row["query"]))
            ax.plot(
                [int(row["query"]) for row in ordered],
                [float(row["latency_ms"]) for row in ordered],
                linewidth=1.3,
                label=f"depth={depth}",
            )
        ax.set_title(f"{model_size} query-latency waveform, repeat {repeat_index}")
        ax.set_xlabel("Query budget")
        ax.set_ylabel("Latency (ms)")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / f"{model_size}_repeat{repeat_index}_query_latency.png", dpi=180)
        plt.close(fig)

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate_rows:
        by_model[str(row["model_size"])].append(row)

    for model_size, rows in sorted(by_model.items()):
        fig, ax = plt.subplots(figsize=(12, 6))
        by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_depth[int(row["depth"])].append(row)
        for depth, depth_rows in sorted(by_depth.items()):
            ordered = sorted(depth_rows, key=lambda row: int(row["query"]))
            x = [int(row["query"]) for row in ordered]
            y = [float(row["latency_mean_ms"]) for row in ordered]
            std = [float(row["latency_std_ms"]) for row in ordered]
            lower = [value - spread for value, spread in zip(y, std)]
            upper = [value + spread for value, spread in zip(y, std)]
            line = ax.plot(x, y, linewidth=1.6, label=f"depth={depth} mean")[0]
            ax.fill_between(x, lower, upper, alpha=0.15, color=line.get_color())
        ax.set_title(f"{model_size} query-latency waveform, mean ± std")
        ax.set_xlabel("Query budget")
        ax.set_ylabel("Latency (ms)")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / f"{model_size}_aggregate_query_latency.png", dpi=180)
        plt.close(fig)


def run(args: argparse.Namespace) -> None:
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_csv = output_dir / "query_latency_repeats_detail.csv"
    aggregate_csv = output_dir / "query_latency_repeats_aggregate.csv"
    plot_dir = output_dir / "plots"
    weights_dir = _resolve_path(args.weights_dir)
    detector_overrides = _parse_detector_overrides(args.detector_pth)
    completed = _load_completed(detail_csv) if args.resume else set()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for model_size in _parse_model_list(args.model_sizes):
        spec = get_model_spec(model_size)
        model_cfg = spec.config_cls()()
        detector_pth = _detector_path(model_size, weights_dir, detector_overrides)
        if not detector_pth.exists():
            raise FileNotFoundError(f"{model_size} detector weights not found: {detector_pth}")
        depth_candidates = args.depth_candidates or list(range(1, int(model_cfg.dec_layers) + 1))
        query_candidates = _resolve_query_candidates(
            args.query_candidates,
            max_queries=int(model_cfg.num_queries),
            grid_start=args.query_grid_start,
            grid_end=args.query_grid_end,
            grid_stride=args.query_grid_stride,
        )

        print(f"\n=== {model_size} ===")
        print(f"weights={detector_pth}")
        print(f"resolution={int(model_cfg.resolution)} patch_size={int(model_cfg.patch_size)} num_windows={int(model_cfg.num_windows)}")
        print(f"depth_candidates={depth_candidates}")
        print(f"query_candidates={query_candidates[0]}..{query_candidates[-1]} count={len(query_candidates)}")
        print(f"repeats={args.repeats} min_run_time={args.min_run_time} device={device}")

        model = _build_model(model_size, str(detector_pth), str(device)).to(device)
        model.eval()
        loader = _build_data_loader(
            args.dataset_dir,
            args.num_workers,
            int(model_cfg.resolution),
            max_samples=1,
            model_size=model_size,
        )
        samples = _first_batch(loader, device)

        for repeat_index in range(1, args.repeats + 1):
            for depth in depth_candidates:
                for query in query_candidates:
                    key = (model_size, repeat_index, int(depth), int(query))
                    if key in completed:
                        continue
                    action_key = f"{depth}_{query}"
                    print(f"{model_size} repeat={repeat_index}/{args.repeats} depth={depth} query={query} ...", end=" ", flush=True)
                    model.set_rl_agent(FixedActionController(int(depth), int(query)).to(device))
                    try:
                        result = benchmark_forward_ms(model, samples, min_run_time=args.min_run_time)
                        latency_ms = result["median_ms"]
                        print(f"{latency_ms:.4f} ms")
                    except Exception as exc:
                        result = {"median_ms": float("nan"), "iqr_ms": float("nan"), "number_per_run": 0}
                        print(f"ERROR {exc}")
                    _append_row(
                        detail_csv,
                        {
                            "model_size": model_size,
                            "repeat_index": repeat_index,
                            "depth": int(depth),
                            "query": int(query),
                            "action_key": action_key,
                            "latency_ms": result["median_ms"],
                            "iqr_ms": result["iqr_ms"],
                            "number_per_run": result["number_per_run"],
                            "device": str(device),
                            "batch_size": 1,
                            "resolution": int(model_cfg.resolution),
                            "patch_size": int(model_cfg.patch_size),
                            "num_windows": int(model_cfg.num_windows),
                            "min_run_time": float(args.min_run_time),
                            "benchmark_tool": "torch.utils.benchmark.Timer.blocked_autorange",
                        },
                    )
                    completed.add(key)
        model.set_rl_agent(None)

    aggregate_rows = _write_aggregate(detail_csv, aggregate_csv)
    _plot_waveforms(detail_csv, aggregate_rows, plot_dir)
    print(f"\nSaved detail CSV: {detail_csv}")
    print(f"Saved aggregate CSV: {aggregate_csv}")
    print(f"Saved plots: {plot_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Repeat query-grid latency benchmark and plot waveforms.")
    parser.add_argument("--model-sizes", type=str, default="medium,large")
    parser.add_argument("--weights-dir", type=str, default="/home/ardeon/datasets/weights")
    parser.add_argument("--detector-pth", action="append", default=[], help="Override detector path, format '<model>=<path>'")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-grid-start", type=int, default=None)
    parser.add_argument("--query-grid-end", type=int, default=1)
    parser.add_argument("--query-grid-stride", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--min-run-time", type=float, default=2.0)
    parser.add_argument("--output-dir", type=str, default="outputs/rlupdate/query_latency_waveforms")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
