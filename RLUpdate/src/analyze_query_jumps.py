"""Analyze query-latency jumps from repeated benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _find_group_jumps(
    rows: list[dict[str, str]],
    group_keys: list[str],
    latency_key: str,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        latency = _finite_float(row.get(latency_key))
        if latency is None:
            continue
        normalized = dict(row)
        normalized["_latency"] = latency
        normalized["_query"] = int(row["query"])
        groups[tuple(row[key] for key in group_keys)].append(normalized)

    jumps: list[dict[str, Any]] = []
    for key, group_rows in groups.items():
        by_query = {int(row["_query"]): row for row in group_rows}
        for query in range(min(by_query), max(by_query)):
            if query not in by_query or query + 1 not in by_query:
                continue
            left = by_query[query]
            right = by_query[query + 1]
            delta = float(right["_latency"]) - float(left["_latency"])
            item = {field: value for field, value in zip(group_keys, key)}
            item.update(
                {
                    "query_from": query,
                    "query_to": query + 1,
                    "latency_from_ms": float(left["_latency"]),
                    "latency_to_ms": float(right["_latency"]),
                    "delta_ms": delta,
                    "abs_delta_ms": abs(delta),
                }
            )
            jumps.append(item)
    return sorted(jumps, key=lambda row: float(row["abs_delta_ms"]), reverse=True)


def _plot_jump(
    rows: list[dict[str, str]],
    group_filter: dict[str, Any],
    latency_key: str,
    jump: dict[str, Any],
    title: str,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    points: list[tuple[int, float]] = []
    for row in rows:
        if all(str(row.get(key)) == str(value) for key, value in group_filter.items()):
            latency = _finite_float(row.get(latency_key))
            if latency is not None:
                points.append((int(row["query"]), latency))
    if not points:
        raise ValueError(f"No rows matched plot filter: {group_filter}")

    points.sort()
    x_values = [query for query, _ in points]
    y_values = [latency for _, latency in points]
    query_from = int(jump["query_from"])
    query_to = int(jump["query_to"])
    latency_from = float(jump["latency_from_ms"])
    latency_to = float(jump["latency_to_ms"])
    delta = float(jump["delta_ms"])
    y_span = max(y_values) - min(y_values)
    annotate_y = latency_to + (0.15 * y_span if y_span > 0 else 0.05)

    fig, axis = plt.subplots(figsize=(13, 6.5))
    axis.plot(x_values, y_values, linewidth=1.5, color="#1f77b4")
    axis.scatter([query_from, query_to], [latency_from, latency_to], color="#d62728", zorder=3)
    axis.axvspan(query_from, query_to, color="#d62728", alpha=0.12)
    axis.annotate(
        f"{query_from}->{query_to}\\nDelta={delta:+.4f} ms",
        xy=(query_to, latency_to),
        xytext=(min(query_to + 12, max(x_values)), annotate_y),
        arrowprops={"arrowstyle": "->", "color": "#d62728"},
        fontsize=10,
        color="#d62728",
    )
    axis.set_title(title)
    axis.set_xlabel("Query budget")
    axis.set_ylabel("Latency (ms)")
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    axis.set_xlim(min(x_values), max(x_values))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _write_jump_summary(path: Path, detail_jumps: list[dict[str, Any]], mean_jumps: list[dict[str, Any]]) -> None:
    fields = [
        "scope",
        "rank",
        "model_size",
        "repeat_index",
        "depth",
        "query_from",
        "query_to",
        "latency_from_ms",
        "latency_to_ms",
        "delta_ms",
        "abs_delta_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope, jumps in (("single_run", detail_jumps[:50]), ("mean_5run", mean_jumps[:50])):
            for rank, jump in enumerate(jumps, start=1):
                writer.writerow(
                    {
                        "scope": scope,
                        "rank": rank,
                        "model_size": jump.get("model_size", ""),
                        "repeat_index": jump.get("repeat_index", ""),
                        "depth": jump.get("depth", ""),
                        "query_from": jump["query_from"],
                        "query_to": jump["query_to"],
                        "latency_from_ms": f"{float(jump['latency_from_ms']):.6f}",
                        "latency_to_ms": f"{float(jump['latency_to_ms']):.6f}",
                        "delta_ms": f"{float(jump['delta_ms']):.6f}",
                        "abs_delta_ms": f"{float(jump['abs_delta_ms']):.6f}",
                    }
                )


def analyze(detail_csv: Path, aggregate_csv: Path, output_dir: Path) -> dict[str, Any]:
    detail_rows = _read_csv(detail_csv)
    aggregate_rows = _read_csv(aggregate_csv)
    detail_jumps = _find_group_jumps(detail_rows, ["model_size", "repeat_index", "depth"], "latency_ms")
    mean_jumps = _find_group_jumps(aggregate_rows, ["model_size", "depth"], "latency_mean_ms")
    if not detail_jumps:
        raise ValueError("No single-run adjacent jumps found")
    if not mean_jumps:
        raise ValueError("No aggregate adjacent jumps found")

    output_dir.mkdir(parents=True, exist_ok=True)
    extreme_detail = detail_jumps[0]
    extreme_mean = mean_jumps[0]
    _plot_jump(
        detail_rows,
        {
            "model_size": extreme_detail["model_size"],
            "repeat_index": extreme_detail["repeat_index"],
            "depth": extreme_detail["depth"],
        },
        "latency_ms",
        extreme_detail,
        (
            "Most extreme single-run query latency jump: "
            f"{extreme_detail['model_size']} repeat {extreme_detail['repeat_index']} depth {extreme_detail['depth']}"
        ),
        output_dir / "extreme_single_run_jump.png",
    )
    _plot_jump(
        aggregate_rows,
        {"model_size": extreme_mean["model_size"], "depth": extreme_mean["depth"]},
        "latency_mean_ms",
        extreme_mean,
        f"Most extreme 5-run mean query latency jump: {extreme_mean['model_size']} depth {extreme_mean['depth']}",
        output_dir / "extreme_average_jump.png",
    )
    _write_jump_summary(output_dir / "jump_summary.csv", detail_jumps, mean_jumps)

    return {
        "detail_rows": len(detail_rows),
        "aggregate_rows": len(aggregate_rows),
        "single_run_extreme": extreme_detail,
        "mean_extreme": extreme_mean,
        "output_dir": str(output_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze adjacent query-latency jumps.")
    parser.add_argument("--detail-csv", required=True)
    parser.add_argument("--aggregate-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = analyze(_resolve_path(args.detail_csv), _resolve_path(args.aggregate_csv), _resolve_path(args.output_dir))
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
