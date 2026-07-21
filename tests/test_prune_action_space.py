from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path

import pytest

from RLUpdate.src.action_space_manifest import load_pruned_action_space
from RLUpdate.src.prune_action_space import build_parser, detect_jump_regions, run_selection


def _write_quality(path: Path, model_size: str, actions: list[tuple[int, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_size",
                "depth",
                "query",
                "ap",
                "ap50",
                "ap75",
                "num_images",
                "eval_scope",
            ],
        )
        writer.writeheader()
        for depth, query in actions:
            writer.writerow(
                {
                    "model_size": model_size,
                    "depth": depth,
                    "query": query,
                    "ap": 0.50 + depth * 0.01 + query * 0.0001,
                    "ap50": 0.70 + depth * 0.01,
                    "ap75": 0.55 + depth * 0.01,
                    "num_images": 5000,
                    "eval_scope": "full_val",
                }
            )


def _write_latency(path: Path, model_size: str, actions: list[tuple[int, int]]) -> None:
    latency = {
        f"{depth}_{query}": 1.0 + depth * 0.2 + (query - 52) * 0.01 + (0.5 if query >= 55 else 0.0)
        for depth, query in actions
    }
    diagnostics = {
        key: {
            "latency_ms_mean": value + 0.01,
            "latency_ms_p50": value,
            "latency_ms_p90": value + 0.03,
            "latency_ms_p95": value + 0.05,
            "fps": 1000.0 / value,
        }
        for key, value in latency.items()
    }
    report = {
        "model_size": model_size,
        "depth_candidates": sorted({depth for depth, _ in actions}),
        "query_candidates": sorted({query for _, query in actions}, reverse=True),
        "latency_metric": {
            "name": "eval_latency_ms",
            "source": "RLUpdate.src.eval._benchmark_speed.latency_ms_p50",
            "aggregation": "p50",
            "scope": "model_forward",
        },
        "eval_latency": latency,
        "eval_diagnostics": diagnostics,
        "warmup_iters": 10,
        "measure_iters": 20,
        "device": "cpu",
    }
    path.write_text(json.dumps(report), encoding="utf-8")


def _args(quality: Path, latency: Path, output: Path) -> Namespace:
    return Namespace(
        quality_csv=str(quality),
        latency_json=str(latency),
        output_dir=str(output),
        profiles="balanced:0.05",
        baseline_action=None,
        accuracy_weight=0.5,
        latency_weight=0.5,
        jump_mad_scale=6.0,
        jump_quantile=0.99,
        plateau_window=2,
        plateau_shift_scale=1.0,
        runtime_min_query=52,
    )


def test_detect_jump_regions_keeps_platform_shift_without_fixed_query() -> None:
    curve = {91: 1.00, 92: 1.01, 93: 1.02, 94: 1.60, 95: 1.61, 96: 1.62}

    jumps = detect_jump_regions(
        "medium",
        2,
        curve,
        mad_scale=6.0,
        jump_quantile=0.99,
        plateau_window=2,
        plateau_shift_scale=1.0,
    )

    assert any((jump.query_from, jump.query_to) == (93, 94) for jump in jumps)


def test_selector_has_single_eval_latency_source() -> None:
    args = build_parser().parse_args(
        ["--quality-csv", "quality.csv", "--latency-json", "latency.json", "--output-dir", "out"]
    )

    assert not hasattr(args, "latency_source")


def test_run_selection_writes_loadable_manifest(tmp_path: Path) -> None:
    actions = [(depth, query) for depth in (1, 2) for query in range(52, 58)]
    quality = tmp_path / "quality.csv"
    latency = tmp_path / "latency.json"
    output = tmp_path / "out"
    _write_quality(quality, "medium", actions)
    _write_latency(latency, "medium", actions)

    summary = run_selection(_args(quality, latency, output))
    action_space = load_pruned_action_space(
        output / "action_space.json",
        profile="balanced",
        expected_model_size="medium",
    )
    manifest = json.loads((output / "action_space.json").read_text(encoding="utf-8"))
    profile = manifest["profiles"]["balanced"]

    assert summary["input_action_count"] == len(actions)
    assert action_space.sparse_pair_count > 0
    assert action_space.cartesian_compat_count >= action_space.sparse_pair_count
    assert (2, 57) in action_space.selected_pairs
    assert manifest["schema_version"] == 2
    assert profile["pareto_front"]
    assert all("ap" in point and "eval_latency_ms" in point for point in profile["pareto_front"])
    assert all("ap" in point for point in profile["selected_pairs"])
    assert manifest["baseline_action"]["eval_latency_ms"] == pytest.approx(
        manifest["baseline_action"]["eval_latency_p90_ms"] - 0.03
    )
    assert (output / "latency_improvements.json").is_file()


def test_run_selection_rejects_model_mismatch(tmp_path: Path) -> None:
    actions = [(1, query) for query in range(52, 58)]
    quality = tmp_path / "quality.csv"
    latency = tmp_path / "latency.json"
    _write_quality(quality, "medium", actions)
    _write_latency(latency, "large", actions)

    with pytest.raises(ValueError, match="model mismatch"):
        run_selection(_args(quality, latency, tmp_path / "out"))


def test_run_selection_rejects_legacy_latency_schema(tmp_path: Path) -> None:
    actions = [(1, query) for query in range(52, 58)]
    quality = tmp_path / "quality.csv"
    latency = tmp_path / "legacy_latency.json"
    _write_quality(quality, "medium", actions)
    latency.write_text(
        json.dumps(
            {
                "model_size": "medium",
                "depth_candidates": [1],
                "query_candidates": list(range(52, 58)),
                "raw_latency": {f"1_{query}": float(query) for query in range(52, 58)},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="latency JSON missing fields"):
        run_selection(_args(quality, latency, tmp_path / "out"))


def test_run_selection_rejects_unaligned_action_grid(tmp_path: Path) -> None:
    quality_actions = [(1, query) for query in range(52, 58)]
    latency_actions = quality_actions[:-1]
    quality = tmp_path / "quality.csv"
    latency = tmp_path / "latency.json"
    _write_quality(quality, "medium", quality_actions)
    _write_latency(latency, "medium", latency_actions)

    with pytest.raises(ValueError, match="not aligned"):
        run_selection(_args(quality, latency, tmp_path / "out"))
