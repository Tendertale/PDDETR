"""基于精度与延迟标定自动筛选 `(depth, query)` 动作空间。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence


ActionKey = tuple[int, int]


@dataclass(frozen=True)
class QualityPoint:
    model_size: str
    depth: int
    query: int
    ap: float
    ap50: float
    ap75: float
    num_images: int
    eval_scope: str


@dataclass(frozen=True)
class GridPoint:
    model_size: str
    depth: int
    query: int
    ap: float
    ap50: float
    ap75: float
    ap_drop: float
    eval_latency_ms: float
    eval_latency_mean_ms: float
    eval_latency_p90_ms: float
    eval_latency_p95_ms: float
    accuracy_score: float = 0.0
    latency_score: float = 0.0
    utility: float = 0.0
    speedup_ratio: float = 1.0

    @property
    def action_key(self) -> str:
        return f"{self.depth}_{self.query}"


@dataclass(frozen=True)
class JumpRegion:
    model_size: str
    depth: int
    query_from: int
    query_to: int
    delta_ms: float
    threshold_ms: float
    plateau_shift_ms: float
    status: str = "order_unconfirmed"


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def _float(value: Any, name: str) -> float:
    parsed = float(value)
    if not _finite(parsed):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return parsed


def _parse_action_key(value: str) -> ActionKey:
    try:
        depth_text, query_text = str(value).split("_", 1)
        depth, query = int(depth_text), int(query_text)
    except ValueError as exc:
        raise ValueError(f"invalid action key {value!r}; expected '<depth>_<query>'") from exc
    if depth < 1 or query < 1:
        raise ValueError(f"invalid action key {value!r}; values must be positive")
    return depth, query


def _read_quality_csv(path: Path) -> tuple[str, dict[ActionKey, QualityPoint]]:
    """读取质量网格；不在日志中输出样本行。"""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "model_size",
            "depth",
            "query",
            "ap",
            "ap50",
            "ap75",
            "num_images",
            "eval_scope",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"quality CSV missing columns: {sorted(missing)}")
        points: dict[ActionKey, QualityPoint] = {}
        models: set[str] = set()
        for row in reader:
            model_size = str(row["model_size"]).strip().lower()
            depth, query = int(row["depth"]), int(row["query"])
            key = (depth, query)
            if key in points:
                raise ValueError(f"quality CSV contains duplicate action key: {depth}_{query}")
            num_images = int(row["num_images"])
            eval_scope = str(row["eval_scope"]).strip()
            if eval_scope != "full_val" or num_images != 5000:
                raise ValueError(
                    f"quality action {depth}_{query} is not full COCO val: "
                    f"scope={eval_scope!r}, num_images={num_images}"
                )
            points[key] = QualityPoint(
                model_size=model_size,
                depth=depth,
                query=query,
                ap=_float(row["ap"], f"ap[{depth}_{query}]"),
                ap50=_float(row["ap50"], f"ap50[{depth}_{query}]"),
                ap75=_float(row["ap75"], f"ap75[{depth}_{query}]"),
                num_images=num_images,
                eval_scope=eval_scope,
            )
            models.add(model_size)
    if not points:
        raise ValueError("quality CSV is empty")
    if len(models) != 1:
        raise ValueError(f"quality CSV must contain one model_size, got {sorted(models)}")
    return next(iter(models)), points


def _read_latency_json(
    path: Path,
) -> tuple[dict[str, Any], dict[ActionKey, dict[str, float]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "model_size",
        "depth_candidates",
        "query_candidates",
        "latency_metric",
        "eval_latency",
        "eval_diagnostics",
    }
    missing = required.difference(report)
    if missing:
        raise ValueError(f"latency JSON missing fields: {sorted(missing)}")
    metric = report.get("latency_metric")
    if not isinstance(metric, dict) or metric.get("name") != "eval_latency_ms":
        raise ValueError("latency JSON must declare latency_metric.name='eval_latency_ms'")
    if metric.get("source") != "RLUpdate.src.eval._benchmark_speed.latency_ms_p50":
        raise ValueError("latency JSON must use the canonical eval P50 source")
    latency_map = report.get("eval_latency")
    if not isinstance(latency_map, dict) or not latency_map:
        raise ValueError("latency JSON field 'eval_latency' must be a non-empty object")
    diagnostics_map = report.get("eval_diagnostics")
    if not isinstance(diagnostics_map, dict):
        raise ValueError("latency JSON field 'eval_diagnostics' must be an object")
    points: dict[ActionKey, dict[str, float]] = {}
    for action_text, value in latency_map.items():
        key = _parse_action_key(str(action_text))
        if key in points:
            raise ValueError(f"latency JSON contains duplicate action key: {action_text}")
        diagnostics = diagnostics_map.get(str(action_text))
        if not isinstance(diagnostics, dict):
            raise ValueError(f"eval_diagnostics missing action {action_text!r}")
        eval_latency_ms = _float(value, f"eval_latency[{action_text}]")
        p50_ms = _float(
            diagnostics.get("latency_ms_p50"),
            f"eval_diagnostics[{action_text}].latency_ms_p50",
        )
        if not math.isclose(eval_latency_ms, p50_ms, rel_tol=1e-6, abs_tol=1e-4):
            raise ValueError(f"eval_latency[{action_text}] must equal its eval P50 diagnostic")
        points[key] = {
            "eval_latency_ms": eval_latency_ms,
            "eval_latency_mean_ms": _float(
                diagnostics.get("latency_ms_mean"),
                f"eval_diagnostics[{action_text}].latency_ms_mean",
            ),
            "eval_latency_p90_ms": _float(
                diagnostics.get("latency_ms_p90"),
                f"eval_diagnostics[{action_text}].latency_ms_p90",
            ),
            "eval_latency_p95_ms": _float(
                diagnostics.get("latency_ms_p95"),
                f"eval_diagnostics[{action_text}].latency_ms_p95",
            ),
        }
    return report, points


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"quantile probability must be in [0,1], got {probability}")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _jump_threshold(deltas: Sequence[float], mad_scale: float, quantile: float) -> float:
    center = statistics.median(deltas)
    mad = statistics.median(abs(value - center) for value in deltas)
    robust = abs(center) + float(mad_scale) * 1.4826 * mad
    if mad == 0.0 and abs(center) > 0.0:
        # 等间距的平滑曲线会得到 MAD=0；阈值至少应高于正常固定斜率。
        robust = abs(center) * 2.0
    quantile_threshold = _quantile([abs(value) for value in deltas], quantile)
    positive = [value for value in (robust, quantile_threshold) if value > 0.0]
    if positive:
        return max(min(positive), 1e-12)
    nonzero = [abs(value) for value in deltas if abs(value) > 0.0]
    return min(nonzero) if nonzero else 1e-12


def detect_jump_regions(
    model_size: str,
    depth: int,
    latency_by_query: dict[int, float],
    *,
    mad_scale: float,
    jump_quantile: float,
    plateau_window: int,
    plateau_shift_scale: float,
) -> list[JumpRegion]:
    """从延迟曲线自动识别持续平台迁移，不依赖固定 Query 编号。"""

    if plateau_window < 1:
        raise ValueError("plateau_window must be >= 1")
    ordered = sorted((int(query), float(latency)) for query, latency in latency_by_query.items())
    if len(ordered) < plateau_window * 2 + 1:
        return []
    deltas = [ordered[index][1] - ordered[index - 1][1] for index in range(1, len(ordered))]
    threshold = _jump_threshold(deltas, mad_scale, jump_quantile)
    candidates: list[JumpRegion] = []
    for index in range(1, len(ordered)):
        query_from, latency_from = ordered[index - 1]
        query_to, latency_to = ordered[index]
        delta = latency_to - latency_from
        before_start = max(0, index - plateau_window)
        after_end = min(len(ordered), index + plateau_window)
        before = [latency for _, latency in ordered[before_start:index]]
        after = [latency for _, latency in ordered[index:after_end]]
        if not before or not after:
            continue
        plateau_shift = statistics.median(after) - statistics.median(before)
        if abs(delta) >= threshold and abs(plateau_shift) >= plateau_shift_scale * threshold:
            candidates.append(
                JumpRegion(
                    model_size=model_size,
                    depth=depth,
                    query_from=query_from,
                    query_to=query_to,
                    delta_ms=delta,
                    threshold_ms=threshold,
                    plateau_shift_ms=plateau_shift,
                )
            )
    return candidates


def _is_pareto(point: GridPoint, points: Sequence[GridPoint]) -> bool:
    for other in points:
        if other.depth == point.depth and other.query == point.query:
            continue
        no_worse = other.eval_latency_ms <= point.eval_latency_ms and other.ap >= point.ap
        strictly_better = other.eval_latency_ms < point.eval_latency_ms or other.ap > point.ap
        if no_worse and strictly_better:
            return False
    return True


def _pareto(points: Sequence[GridPoint]) -> list[GridPoint]:
    return [point for point in points if _is_pareto(point, points)]


def _score_points(
    points: Sequence[GridPoint],
    *,
    baseline_latency_ms: float,
    accuracy_weight: float,
    latency_weight: float,
) -> list[GridPoint]:
    min_ap, max_ap = min(point.ap for point in points), max(point.ap for point in points)
    min_latency = min(point.eval_latency_ms for point in points)
    max_latency = max(point.eval_latency_ms for point in points)
    ap_span = max(max_ap - min_ap, 1e-12)
    latency_span = max(max_latency - min_latency, 1e-12)
    return [
        replace(
            point,
            accuracy_score=(point.ap - min_ap) / ap_span,
            latency_score=1.0 - ((point.eval_latency_ms - min_latency) / latency_span),
            utility=(
                accuracy_weight * ((point.ap - min_ap) / ap_span)
                + latency_weight
                * (1.0 - ((point.eval_latency_ms - min_latency) / latency_span))
            ),
            speedup_ratio=baseline_latency_ms / point.eval_latency_ms,
        )
        for point in points
    ]


def _latency_improvement_rows(points: Sequence[GridPoint]) -> list[dict[str, Any]]:
    """记录 Query 递减扫描中的局部改善点与累计最佳点。"""

    rows: list[dict[str, Any]] = []
    for depth in sorted({point.depth for point in points}):
        ordered = sorted(
            (point for point in points if point.depth == depth),
            key=lambda item: item.query,
            reverse=True,
        )
        previous: GridPoint | None = None
        best_latency = float("inf")
        for point in ordered:
            local_delta = (
                float("nan")
                if previous is None
                else point.eval_latency_ms - previous.eval_latency_ms
            )
            is_local_improvement = previous is not None and local_delta < 0.0
            is_record_improvement = point.eval_latency_ms < best_latency
            if is_local_improvement:
                rows.append(
                    {
                        "model_size": point.model_size,
                        "depth": point.depth,
                        "query": point.query,
                        "action_key": point.action_key,
                        "previous_query": previous.query,
                        "eval_latency_ms": point.eval_latency_ms,
                        "previous_eval_latency_ms": previous.eval_latency_ms,
                        "eval_latency_delta_ms": local_delta,
                        "is_record_improvement": int(is_record_improvement),
                        "ap": point.ap,
                        "ap_drop": point.ap_drop,
                        "speedup_ratio": point.speedup_ratio,
                    }
                )
            best_latency = min(best_latency, point.eval_latency_ms)
            previous = point
    return rows


def _parse_profiles(value: str) -> dict[str, float]:
    profiles: dict[str, float] = {}
    for item in value.split(","):
        if not item.strip():
            continue
        try:
            name, threshold_text = item.split(":", 1)
            threshold = float(threshold_text)
        except ValueError as exc:
            raise ValueError(f"invalid profile {item!r}; expected '<name>:<max_ap_drop>'") from exc
        name = name.strip()
        if not name or threshold < 0.0:
            raise ValueError(f"invalid profile {item!r}")
        profiles[name] = threshold
    if not profiles:
        raise ValueError("at least one profile is required")
    return profiles


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _selected_for_profile(
    points: Sequence[GridPoint],
    *,
    max_ap_drop: float,
    runtime_min_query: int,
    baseline: GridPoint,
) -> tuple[list[GridPoint], dict[ActionKey, set[str]], GridPoint, GridPoint]:
    feasible = [
        point
        for point in points
        if point.ap_drop <= max_ap_drop and point.query >= runtime_min_query
    ]
    if not feasible:
        raise ValueError(
            f"no actions satisfy max_ap_drop={max_ap_drop} and runtime_min_query={runtime_min_query}"
        )
    by_key = {(point.depth, point.query): point for point in feasible}
    reasons: dict[ActionKey, set[str]] = {}

    def keep(point: GridPoint | None, reason: str) -> None:
        if point is None:
            return
        key = (point.depth, point.query)
        if key in by_key:
            reasons.setdefault(key, set()).add(reason)

    keep(baseline, "baseline")
    global_front = _pareto(feasible)
    for point in global_front:
        keep(point, "global_pareto")
    fastest = min(feasible, key=lambda item: (item.eval_latency_ms, -item.ap))
    best_utility = max(global_front, key=lambda item: (item.utility, -item.eval_latency_ms))
    keep(fastest, "fastest_feasible")
    keep(best_utility, "best_utility")

    selected = [by_key[key] for key in sorted(reasons)]
    return selected, reasons, fastest, best_utility


def _action_payload(point: GridPoint) -> dict[str, Any]:
    return {
        "depth": point.depth,
        "query": point.query,
        "action_key": point.action_key,
        "ap": point.ap,
        "ap50": point.ap50,
        "ap75": point.ap75,
        "ap_drop": point.ap_drop,
        "eval_latency_ms": point.eval_latency_ms,
        "eval_latency_mean_ms": point.eval_latency_mean_ms,
        "eval_latency_p90_ms": point.eval_latency_p90_ms,
        "eval_latency_p95_ms": point.eval_latency_p95_ms,
        "speedup_ratio": point.speedup_ratio,
        "accuracy_score": point.accuracy_score,
        "latency_score": point.latency_score,
        "utility": point.utility,
    }


def run_selection(args: argparse.Namespace) -> dict[str, Any]:
    if args.accuracy_weight < 0.0 or args.latency_weight < 0.0:
        raise ValueError("utility weights must be >= 0")
    if not math.isclose(args.accuracy_weight + args.latency_weight, 1.0, abs_tol=1e-9):
        raise ValueError("accuracy_weight and latency_weight must sum to 1")

    quality_path = Path(args.quality_csv).expanduser().resolve()
    latency_path = Path(args.latency_json).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not quality_path.is_file():
        raise FileNotFoundError(f"quality CSV not found: {quality_path}")
    if not latency_path.is_file():
        raise FileNotFoundError(f"latency JSON not found: {latency_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    quality_model, quality = _read_quality_csv(quality_path)
    latency_report, latency = _read_latency_json(latency_path)
    latency_model = str(latency_report.get("model_size", "")).strip().lower()
    if quality_model != latency_model:
        raise ValueError(
            f"model mismatch: quality={quality_model!r}, latency={latency_model!r}"
        )
    quality_keys, latency_keys = set(quality), set(latency)
    if quality_keys != latency_keys:
        missing_latency = sorted(quality_keys - latency_keys)[:20]
        missing_quality = sorted(latency_keys - quality_keys)[:20]
        raise ValueError(
            "quality/latency action grids are not aligned: "
            f"missing_latency={missing_latency}, missing_quality={missing_quality}"
        )

    max_depth = max(depth for depth, _ in quality_keys)
    max_query = max(query for _, query in quality_keys)
    baseline_key = (
        _parse_action_key(args.baseline_action)
        if args.baseline_action
        else (max_depth, max_query)
    )
    if baseline_key not in quality:
        raise ValueError(f"baseline action is missing: {baseline_key[0]}_{baseline_key[1]}")
    baseline_ap = quality[baseline_key].ap
    points = [
        GridPoint(
            model_size=quality_model,
            depth=depth,
            query=query,
            ap=quality[(depth, query)].ap,
            ap50=quality[(depth, query)].ap50,
            ap75=quality[(depth, query)].ap75,
            ap_drop=baseline_ap - quality[(depth, query)].ap,
            eval_latency_ms=latency[(depth, query)]["eval_latency_ms"],
            eval_latency_mean_ms=latency[(depth, query)]["eval_latency_mean_ms"],
            eval_latency_p90_ms=latency[(depth, query)]["eval_latency_p90_ms"],
            eval_latency_p95_ms=latency[(depth, query)]["eval_latency_p95_ms"],
        )
        for depth, query in sorted(quality_keys)
    ]
    points = _score_points(
        points,
        baseline_latency_ms=latency[baseline_key]["eval_latency_ms"],
        accuracy_weight=args.accuracy_weight,
        latency_weight=args.latency_weight,
    )
    point_by_key = {(point.depth, point.query): point for point in points}
    baseline = point_by_key[baseline_key]

    jumps: list[JumpRegion] = []
    for depth in sorted({point.depth for point in points}):
        curve = {point.query: point.eval_latency_ms for point in points if point.depth == depth}
        jumps.extend(
            detect_jump_regions(
                quality_model,
                depth,
                curve,
                mad_scale=args.jump_mad_scale,
                jump_quantile=args.jump_quantile,
                plateau_window=args.plateau_window,
                plateau_shift_scale=args.plateau_shift_scale,
            )
        )

    unconstrained_front_keys = {
        (point.depth, point.query) for point in _pareto(points) if point.query >= args.runtime_min_query
    }
    depth_front_keys = {
        (point.depth, point.query)
        for depth in sorted({point.depth for point in points})
        for point in _pareto([candidate for candidate in points if candidate.depth == depth])
        if point.query >= args.runtime_min_query
    }
    profiles = _parse_profiles(args.profiles)
    profile_payloads: dict[str, Any] = {}
    selected_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    for profile_name, max_ap_drop in profiles.items():
        selected, reasons, fastest, best_utility = _selected_for_profile(
            points,
            max_ap_drop=max_ap_drop,
            runtime_min_query=args.runtime_min_query,
            baseline=baseline,
        )
        feasible = [
            point
            for point in points
            if point.ap_drop <= max_ap_drop and point.query >= args.runtime_min_query
        ]
        profile_front = _pareto(feasible)
        profile_front_keys = {(point.depth, point.query) for point in profile_front}
        selected_pairs = [
            {
                **_action_payload(point),
                "selection_reasons": sorted(reasons[(point.depth, point.query)]),
            }
            for point in selected
        ]
        depth_candidates = sorted({point.depth for point in selected})
        query_union = sorted({point.query for point in selected})
        profile_payloads[profile_name] = {
            "max_ap_drop": max_ap_drop,
            "accuracy_weight": args.accuracy_weight,
            "latency_weight": args.latency_weight,
            "feasible_action_count": len(feasible),
            "pareto_action_count": len(profile_front),
            "best_utility_action": _action_payload(best_utility),
            "fastest_feasible_action": _action_payload(fastest),
            "pareto_front": [
                _action_payload(point)
                for point in sorted(profile_front, key=lambda item: (item.eval_latency_ms, -item.ap))
            ],
            "selected_pairs": selected_pairs,
            "depth_candidates": depth_candidates,
            "query_candidates_union": query_union,
            "sparse_pair_count": len(selected),
            "cartesian_compat_count": len(depth_candidates) * len(query_union),
            "compression_ratio_sparse": 1.0 - (len(selected) / len(points)),
        }
        for point in selected:
            selected_rows.append(
                {
                    "profile": profile_name,
                    **asdict(point),
                    "action_key": point.action_key,
                    "is_profile_pareto": int((point.depth, point.query) in profile_front_keys),
                    "is_unconstrained_pareto": int(
                        (point.depth, point.query) in unconstrained_front_keys
                    ),
                    "is_depth_pareto": int((point.depth, point.query) in depth_front_keys),
                    "selection_reasons": ";".join(sorted(reasons[(point.depth, point.query)])),
                }
            )
        for point in profile_front:
            pareto_rows.append(
                {
                    "profile": profile_name,
                    "max_ap_drop": max_ap_drop,
                    **asdict(point),
                    "action_key": point.action_key,
                    "is_best_utility": int(point.action_key == best_utility.action_key),
                    "is_fastest_feasible": int(point.action_key == fastest.action_key),
                }
            )

    latency_improvements = _latency_improvement_rows(points)

    joined_fields = [
        "model_size",
        "depth",
        "query",
        "action_key",
        "ap",
        "ap50",
        "ap75",
        "ap_drop",
        "eval_latency_ms",
        "eval_latency_mean_ms",
        "eval_latency_p90_ms",
        "eval_latency_p95_ms",
        "accuracy_score",
        "latency_score",
        "utility",
        "speedup_ratio",
        "is_unconstrained_pareto",
        "is_depth_pareto",
    ]
    _write_csv(
        output_dir / "joined_grid.csv",
        (
            {
                **asdict(point),
                "action_key": point.action_key,
                "is_unconstrained_pareto": int(
                    (point.depth, point.query) in unconstrained_front_keys
                ),
                "is_depth_pareto": int((point.depth, point.query) in depth_front_keys),
            }
            for point in points
        ),
        joined_fields,
    )
    jump_fields = list(asdict(jumps[0]).keys()) if jumps else [
        "model_size",
        "depth",
        "query_from",
        "query_to",
        "delta_ms",
        "threshold_ms",
        "plateau_shift_ms",
        "status",
    ]
    _write_csv(output_dir / "jump_regions.csv", (asdict(jump) for jump in jumps), jump_fields)
    _write_csv(
        output_dir / "pareto_front.csv",
        pareto_rows,
        ["profile", "max_ap_drop"]
        + list(asdict(points[0]).keys())
        + ["action_key", "is_best_utility", "is_fastest_feasible"],
    )
    improvement_fields = [
        "model_size",
        "depth",
        "query",
        "action_key",
        "previous_query",
        "eval_latency_ms",
        "previous_eval_latency_ms",
        "eval_latency_delta_ms",
        "is_record_improvement",
        "ap",
        "ap_drop",
        "speedup_ratio",
    ]
    _write_csv(
        output_dir / "latency_improvements.csv",
        latency_improvements,
        improvement_fields,
    )
    (output_dir / "latency_improvements.json").write_text(
        json.dumps(latency_improvements, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    selected_fields = ["profile"] + list(asdict(points[0]).keys()) + [
        "action_key",
        "is_profile_pareto",
        "is_unconstrained_pareto",
        "is_depth_pareto",
        "selection_reasons",
    ]
    _write_csv(output_dir / "selected_pairs.csv", selected_rows, selected_fields)

    manifest = {
        "schema_version": 2,
        "model_size": quality_model,
        "baseline_action": _action_payload(baseline),
        "latency_metric": latency_report["latency_metric"],
        "runtime_min_query": args.runtime_min_query,
        "utility_weights": {
            "accuracy": args.accuracy_weight,
            "latency": args.latency_weight,
        },
        "thresholds": {
            "jump_mad_scale": args.jump_mad_scale,
            "jump_quantile": args.jump_quantile,
            "plateau_window": args.plateau_window,
            "plateau_shift_scale": args.plateau_shift_scale,
        },
        "artifacts": {
            "pareto_front_csv": "pareto_front.csv",
            "selected_pairs_csv": "selected_pairs.csv",
            "latency_improvements_csv": "latency_improvements.csv",
            "latency_improvements_json": "latency_improvements.json",
        },
        "profiles": profile_payloads,
        "sources": {
            "quality_csv": str(quality_path),
            "quality_sha256": _hash_file(quality_path),
            "latency_json": str(latency_path),
            "latency_sha256": _hash_file(latency_path),
        },
    }
    (output_dir / "action_space.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "model_size": quality_model,
        "input_action_count": len(points),
        "jump_region_count": len(jumps),
        "latency_improvement_count": len(latency_improvements),
        "latency_record_improvement_count": sum(
            int(row["is_record_improvement"]) for row in latency_improvements
        ),
        "baseline_action": _action_payload(baseline),
        "profiles": {
            name: {
                "max_ap_drop": payload["max_ap_drop"],
                "feasible_action_count": payload["feasible_action_count"],
                "pareto_action_count": payload["pareto_action_count"],
                "sparse_pair_count": payload["sparse_pair_count"],
                "cartesian_compat_count": payload["cartesian_compat_count"],
                "compression_ratio_sparse": payload["compression_ratio_sparse"],
                "best_utility_action": payload["best_utility_action"],
                "fastest_feasible_action": payload["fastest_feasible_action"],
            }
            for name, payload in profile_payloads.items()
        },
        "output_dir": str(output_dir),
    }
    (output_dir / "selection_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "model_size": quality_model,
                "quality_rows": len(quality),
                "latency_rows": len(latency),
                "aligned_rows": len(points),
                "latency_metadata": {
                    "device": latency_report.get("device"),
                    "metric": latency_report.get("latency_metric"),
                    "warmup_iters": latency_report.get("warmup_iters"),
                    "measure_iters": latency_report.get("measure_iters"),
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="自动筛选 RF-DETR depth/query 动作空间。")
    parser.add_argument("--quality-csv", required=True)
    parser.add_argument("--latency-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--profiles",
        default="balanced:0.030",
    )
    parser.add_argument(
        "--baseline-action",
        default=None,
        help="质量下降基线，格式为 '<depth>_<query>'；默认使用最大 depth/query。",
    )
    parser.add_argument("--accuracy-weight", type=float, default=0.5)
    parser.add_argument("--latency-weight", type=float, default=0.5)
    parser.add_argument("--jump-mad-scale", type=float, default=6.0)
    parser.add_argument("--jump-quantile", type=float, default=0.99)
    parser.add_argument("--plateau-window", type=int, default=5)
    parser.add_argument("--plateau-shift-scale", type=float, default=1.0)
    parser.add_argument("--runtime-min-query", type=int, default=52)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.jump_mad_scale < 0.0:
        raise ValueError("--jump-mad-scale must be >= 0")
    if not 0.0 <= args.jump_quantile <= 1.0:
        raise ValueError("--jump-quantile must be in [0,1]")
    if args.plateau_shift_scale < 0.0:
        raise ValueError("--plateau-shift-scale must be >= 0")
    if args.runtime_min_query < 1:
        raise ValueError("--runtime-min-query must be >= 1")
    if args.accuracy_weight < 0.0 or args.latency_weight < 0.0:
        raise ValueError("utility weights must be >= 0")
    if not math.isclose(args.accuracy_weight + args.latency_weight, 1.0, abs_tol=1e-9):
        raise ValueError("--accuracy-weight and --latency-weight must sum to 1")
    summary = run_selection(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
