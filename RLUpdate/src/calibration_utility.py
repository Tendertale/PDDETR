"""RF-DETR (depth, query) 标定网格 utility 后处理。

该模块不重新测量延迟，也不改变标定协议；它只读取 calibrate.py 输出的
latency_profile.json 和 calibrate_quality.py 输出的 full COCO val bbox stats，
把 POMT 的 grid-search/utility 思路改写到 RF-DETR 的
(decoder depth, query_budget) 动作空间上，并导出汇报用 CSV。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QualityRecord:
    ap: float
    num_images: int
    eval_scope: str


@dataclass(frozen=True)
class GridPoint:
    depth: int
    query: int
    key: str
    latency_ms: float
    raw_latency_ms: float
    controller_overhead_ms: float
    ap: float
    num_images: int
    eval_scope: str


def _parse_pair_key(key: str) -> tuple[int, int]:
    try:
        depth_text, query_text = key.split("_", 1)
        return int(depth_text), int(query_text)
    except ValueError as exc:
        raise ValueError(f"invalid calibration key {key!r}; expected '<depth>_<query>'") from exc


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def _load_quality_map(path: str | None) -> dict[str, QualityRecord]:
    """读取 full COCO val bbox AP。

    CSV 至少包含 depth、query、ap、num_images、eval_scope。
    没有完整 COCO val 精度的点只能作为 latency-side candidate，不能参与最终最优。
    """
    if path is None:
        return {}

    quality_path = Path(path)
    with quality_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"depth", "query", "ap", "num_images", "eval_scope"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"quality CSV missing columns: {sorted(missing)}")

        result: dict[str, QualityRecord] = {}
        for row in reader:
            depth = int(row["depth"])
            query = int(row["query"])
            result[f"{depth}_{query}"] = QualityRecord(
                ap=float(row["ap"]),
                num_images=int(row["num_images"]),
                eval_scope=str(row["eval_scope"]),
            )
        return result


def _normalize_low_is_better(values: list[float]) -> dict[float, float]:
    finite_values = [value for value in values if _finite(value)]
    if not finite_values:
        return {}
    min_value = min(finite_values)
    max_value = max(finite_values)
    if math.isclose(min_value, max_value):
        return {value: 1.0 for value in finite_values}
    return {value: 1.0 - ((value - min_value) / (max_value - min_value)) for value in finite_values}


def _normalize_high_is_better(values: list[float]) -> dict[float, float]:
    finite_values = [value for value in values if _finite(value)]
    if not finite_values:
        return {}
    min_value = min(finite_values)
    max_value = max(finite_values)
    if math.isclose(min_value, max_value):
        return {value: 1.0 for value in finite_values}
    return {value: (value - min_value) / (max_value - min_value) for value in finite_values}


def load_grid_points(
    calibration_json: str,
    quality_csv: str | None,
    latency_source: str,
    *,
    allow_latency_only: bool = False,
) -> tuple[dict[str, Any], list[GridPoint]]:
    report_path = Path(calibration_json)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    quality_map = _load_quality_map(quality_csv)

    latency_map = report.get(latency_source)
    if not isinstance(latency_map, dict):
        raise ValueError(f"calibration JSON missing latency source: {latency_source}")

    raw_latency = report.get("raw_latency", {})
    overhead = report.get("controller_overhead_ms", {})

    points: list[GridPoint] = []
    missing_quality: list[str] = []
    non_full_quality: list[str] = []
    for key, latency_value in latency_map.items():
        depth, query = _parse_pair_key(str(key))
        quality_record = quality_map.get(str(key))
        if quality_record is None:
            missing_quality.append(str(key))
            if allow_latency_only:
                quality_record = QualityRecord(float("nan"), 0, "latency_only")
            else:
                continue
        if quality_record.eval_scope != "full_val" or quality_record.num_images != 5000:
            non_full_quality.append(str(key))
        points.append(
            GridPoint(
                depth=depth,
                query=query,
                key=str(key),
                latency_ms=_to_float(latency_value),
                raw_latency_ms=_to_float(raw_latency.get(key, float("nan"))),
                controller_overhead_ms=_to_float(overhead.get(key, float("nan"))),
                ap=float(quality_record.ap),
                num_images=int(quality_record.num_images),
                eval_scope=str(quality_record.eval_scope),
            )
        )
    if missing_quality and not allow_latency_only:
        raise ValueError(
            "latency-quality grid is not aligned; missing quality for action keys: "
            + ", ".join(missing_quality[:20])
        )
    if non_full_quality and not allow_latency_only:
        raise ValueError(
            "final utility requires full COCO val2017 quality for every point; bad action keys: "
            + ", ".join(non_full_quality[:20])
        )
    return report, sorted(points, key=lambda item: (item.depth, -item.query))


def _is_pareto(point: GridPoint, points: list[GridPoint]) -> bool:
    for other in points:
        if other.key == point.key:
            continue
        if not (_finite(other.latency_ms) and _finite(other.ap)):
            continue
        no_worse = other.latency_ms <= point.latency_ms and other.ap >= point.ap
        strictly_better = other.latency_ms < point.latency_ms or other.ap > point.ap
        if no_worse and strictly_better:
            return False
    return True


def analyze_grid(
    calibration_json: str,
    output_csv: str,
    *,
    quality_csv: str | None = None,
    latency_source: str = "latency_profile",
    alpha_latency: float = 0.5,
    max_ap_drop: float = 0.01,
    min_ap: float | None = None,
    latency_jump_pct: float = 0.10,
    allow_latency_only: bool = False,
) -> dict[str, Any]:
    if not 0.0 <= alpha_latency <= 1.0:
        raise ValueError("alpha_latency must be in [0, 1]")

    report, points = load_grid_points(
        calibration_json,
        quality_csv,
        latency_source,
        allow_latency_only=allow_latency_only,
    )
    if not points:
        raise ValueError("calibration grid is empty")

    latency_scores = _normalize_low_is_better([point.latency_ms for point in points])
    if not allow_latency_only and not quality_csv:
        raise ValueError("--quality-csv is required for final latency-quality utility")
    finite_ap_points = [point.ap for point in points if _finite(point.ap)]
    ap_scores = _normalize_high_is_better(finite_ap_points)
    best_ap = max([point.ap for point in points if _finite(point.ap)], default=float("nan"))
    effective_min_ap = min_ap
    if effective_min_ap is None and _finite(best_ap):
        effective_min_ap = best_ap - max_ap_drop

    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    previous_by_depth: dict[int, GridPoint] = {}
    for point in points:
        latency_score = latency_scores.get(point.latency_ms, float("nan"))
        if allow_latency_only and not _finite(point.ap):
            ap_score = 1.0
        else:
            ap_score = ap_scores.get(float(point.ap), float("nan"))
        utility = alpha_latency * latency_score + (1.0 - alpha_latency) * ap_score
        previous_point = previous_by_depth.get(point.depth)
        if previous_point is None or not _finite(previous_point.latency_ms) or not _finite(point.latency_ms):
            latency_delta_ms = float("nan")
            latency_delta_pct = float("nan")
        else:
            latency_delta_ms = point.latency_ms - previous_point.latency_ms
            denominator = max(abs(previous_point.latency_ms), 1e-12)
            latency_delta_pct = latency_delta_ms / denominator
        previous_by_depth[point.depth] = point
        ap_acceptable = (
            bool(_finite(point.ap) and effective_min_ap is not None and point.ap >= effective_min_ap)
            if not allow_latency_only
            else False
        )
        is_pareto = _is_pareto(point, points) if not allow_latency_only else False
        is_latency_jump = bool(_finite(latency_delta_pct) and abs(latency_delta_pct) >= latency_jump_pct)
        row = {
            "model_size": report.get("model_size", ""),
            "device": report.get("device", ""),
            "depth": point.depth,
            "query": point.query,
            "action_key": point.key,
            "latency_source": latency_source,
            "latency_ms": point.latency_ms,
            "raw_latency_ms": point.raw_latency_ms,
            "controller_overhead_ms": point.controller_overhead_ms,
            "ap": point.ap,
            "eval_scope": point.eval_scope,
            "num_images": point.num_images,
            "latency_score": latency_score,
            "ap_score": ap_score,
            "alpha_latency": alpha_latency,
            "utility": utility,
            "ap_acceptable": int(ap_acceptable),
            "is_pareto": int(is_pareto),
            "is_tradeoff_candidate": int(ap_acceptable and is_pareto),
            "latency_delta_ms_from_prev_query": latency_delta_ms,
            "latency_delta_pct_from_prev_query": latency_delta_pct,
            "is_latency_jump": int(is_latency_jump),
        }
        rows.append(row)
        eligible = bool(row["is_tradeoff_candidate"]) if not allow_latency_only else _finite(point.latency_ms)
        if eligible and _finite(utility) and (best_row is None or float(row["utility"]) > float(best_row["utility"])):
            best_row = row

    if best_row is None:
        raise ValueError("no eligible full-val latency-quality utility value found")

    for row in rows:
        row["is_best"] = int(row["action_key"] == best_row["action_key"])

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_size",
        "device",
        "depth",
        "query",
        "action_key",
        "latency_source",
        "latency_ms",
        "raw_latency_ms",
        "controller_overhead_ms",
        "ap",
        "eval_scope",
        "num_images",
        "latency_score",
        "ap_score",
        "alpha_latency",
        "utility",
        "ap_acceptable",
        "is_pareto",
        "is_tradeoff_candidate",
        "latency_delta_ms_from_prev_query",
        "latency_delta_pct_from_prev_query",
        "is_latency_jump",
        "is_best",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "output_csv": str(output_path),
        "best_action_key": best_row["action_key"],
        "best_depth": best_row["depth"],
        "best_query": best_row["query"],
        "best_utility": best_row["utility"],
        "best_ap": best_ap,
        "effective_min_ap": effective_min_ap,
        "quality_csv": quality_csv,
        "selection_scope": "latency_side_candidate" if allow_latency_only else "full_val_latency_quality",
        "num_points": len(rows),
        "latency_jump_count": sum(int(row["is_latency_jump"]) for row in rows),
        "tradeoff_candidate_count": sum(int(row["is_tradeoff_candidate"]) for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze RF-DETR calibration grid utility.")
    parser.add_argument("--calibration-json", required=True, help="calibrate.py 输出的 JSON")
    parser.add_argument("--output-csv", required=True, help="汇报用 CSV 输出路径")
    parser.add_argument("--quality-csv", default=None, help="calibrate_quality.py 输出的 full COCO val CSV")
    parser.add_argument(
        "--latency-source",
        default="latency_profile",
        choices=["latency_profile", "raw_latency"],
        help="utility 使用 real latency 还是 raw detector latency",
    )
    parser.add_argument("--alpha-latency", type=float, default=0.5, help="latency score 权重，范围 [0, 1]")
    parser.add_argument("--max-ap-drop", type=float, default=0.01, help="相对网格内最佳 bbox AP 的最大可接受下降")
    parser.add_argument("--min-ap", type=float, default=None, help="显式 bbox AP 下限；设置后覆盖 --max-ap-drop")
    parser.add_argument("--latency-jump-pct", type=float, default=0.10, help="相邻 query latency 变化超过该比例标记为跳变")
    parser.add_argument("--allow-latency-only", action="store_true", help="只输出 latency-side candidate，不产生最终精度最优结论")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = analyze_grid(
        args.calibration_json,
        args.output_csv,
        quality_csv=args.quality_csv,
        latency_source=args.latency_source,
        alpha_latency=args.alpha_latency,
        max_ap_drop=args.max_ap_drop,
        min_ap=args.min_ap,
        latency_jump_pct=args.latency_jump_pct,
        allow_latency_only=args.allow_latency_only,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
