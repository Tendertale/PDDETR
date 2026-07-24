from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from RLUpdate.external_action_space import (
    build_one_off_pair_test_settings,
    build_sparse_pair_test_plan,
    load_external_action_space_v1,
)
from RLUpdate.sparse_pair_reporting import format_pair_completion_line


def _payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "model_size": "medium",
        "baseline_action": {"depth": 4, "query": 300, "ap": 0.54},
        "latency_source": "latency_profile",
        "runtime_min_query": 52,
        "thresholds": {"jump_mad_scale": 6.0},
        "profiles": {
            "strict": {
                "selected_pairs": [
                    {
                        "depth": 3,
                        "query": 161,
                        "action_key": "3_161",
                        "selection_reasons": ["plateau_representative"],
                    },
                    {
                        "depth": 4,
                        "query": 300,
                        "action_key": "4_300",
                        "selection_reasons": ["baseline"],
                    },
                ]
            },
            "balanced": {
                "selected_pairs": [
                    {
                        "depth": 3,
                        "query": 161,
                        "action_key": "3_161",
                        "selection_reasons": ["global_pareto"],
                    },
                    {
                        "depth": 3,
                        "query": 75,
                        "action_key": "3_75",
                        "selection_reasons": ["depth_fastest"],
                    },
                ]
            },
            "aggressive": {
                "selected_pairs": [
                    {
                        "depth": 2,
                        "query": 88,
                        "action_key": "2_88",
                        "selection_reasons": ["jump_boundary"],
                    }
                ]
            },
        },
        "sources": {"quality_sha256": "quality", "latency_sha256": "latency"},
    }


def test_external_action_space_v1_preserves_sparse_pairs_and_profile_order(tmp_path) -> None:
    source = tmp_path / "action_space.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")

    action_space = load_external_action_space_v1(source)
    plan = build_sparse_pair_test_plan(action_space, profiles=("strict", "balanced"))

    assert action_space.model_size == "medium"
    assert plan.profile_names == ("strict", "balanced")
    assert [pair.pair_id for pair in plan.pairs] == ["d3_q161", "d4_q300", "d3_q75"]
    assert plan.pair_profiles["d3_q161"] == ("strict", "balanced")


def test_external_action_space_v1_rejects_action_key_that_does_not_match_pair(tmp_path) -> None:
    payload = _payload()
    payload["profiles"]["strict"]["selected_pairs"][0]["action_key"] = "4_300"  # type: ignore[index]
    source = tmp_path / "action_space.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="action_key"):
        load_external_action_space_v1(source)


def test_one_off_pair_test_settings_binds_weight_and_keeps_only_selected_sparse_pairs(tmp_path) -> None:
    source = tmp_path / "action_space.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")
    detector = tmp_path / "rf-detr-medium.pth"
    detector.write_bytes(b"external-detector")
    dataset_dir = tmp_path / "COCO2017"
    dataset_dir.mkdir()

    action_space = load_external_action_space_v1(source)
    plan = build_sparse_pair_test_plan(action_space, profiles=("balanced",))
    settings = build_one_off_pair_test_settings(
        plan,
        detector_path=detector,
        dataset_dir=dataset_dir,
        max_depth=4,
        max_query=300,
    )

    assert settings["execution"] == {"precision": "fp32", "batch_size": 1}
    assert settings["profiles"] == ["balanced"]
    assert [pair["pair_id"] for pair in settings["pairs"]] == ["d3_q161", "d3_q75"]
    assert settings["detector"]["path"] == str(detector.resolve())
    assert settings["action_space"]["sha256"] == action_space.source_hash


def test_prepare_script_writes_file_specific_settings_for_selected_profile(tmp_path) -> None:
    source = tmp_path / "action_space.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")
    detector = tmp_path / "rf-detr-medium.pth"
    detector.write_bytes(b"external-detector")
    dataset_dir = tmp_path / "COCO2017"
    dataset_dir.mkdir()
    output = tmp_path / "settings.json"
    repository = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_external_action_space_test.py",
            "--action-space",
            str(source),
            "--detector",
            str(detector),
            "--dataset-dir",
            str(dataset_dir),
            "--profile",
            "balanced",
            "--output",
            str(output),
        ],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["profiles"] == ["balanced"]
    assert [pair["pair_id"] for pair in payload["pairs"]] == ["d3_q161", "d3_q75"]


def test_sparse_pair_runner_dry_run_validates_a_file_specific_setting(tmp_path) -> None:
    source = tmp_path / "action_space.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")
    detector = tmp_path / "rf-detr-medium.pth"
    detector.write_bytes(b"external-detector")
    dataset_dir = tmp_path / "COCO2017"
    dataset_dir.mkdir()
    action_space = load_external_action_space_v1(source)
    plan = build_sparse_pair_test_plan(action_space, profiles=("strict",))
    settings = build_one_off_pair_test_settings(
        plan,
        detector_path=detector,
        dataset_dir=dataset_dir,
        max_depth=4,
        max_query=300,
    )
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    output_dir = tmp_path / "results"
    repository = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_sparse_pair_quality_test.py",
            "--settings",
            str(settings_path),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "planned"
    assert report["pair_count"] == 2
    assert report["pairs"] == ["d3_q161", "d4_q300"]


def test_sparse_latency_runner_dry_run_preserves_the_selected_pairs(tmp_path) -> None:
    source = tmp_path / "action_space.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")
    detector = tmp_path / "rf-detr-medium.pth"
    detector.write_bytes(b"external-detector")
    dataset_dir = tmp_path / "COCO2017"
    dataset_dir.mkdir()
    action_space = load_external_action_space_v1(source)
    plan = build_sparse_pair_test_plan(action_space, profiles=("strict",))
    settings = build_one_off_pair_test_settings(
        plan,
        detector_path=detector,
        dataset_dir=dataset_dir,
        max_depth=4,
        max_query=300,
    )
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    repository = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_sparse_pair_latency_test.py",
            "--settings",
            str(settings_path),
            "--output-dir",
            str(tmp_path / "latency"),
            "--dry-run",
        ],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "planned"
    assert report["pair_count"] == 2
    assert report["pairs"] == ["d3_q161", "d4_q300"]


def test_pair_completion_line_exposes_metrics_and_progress_for_live_observation() -> None:
    line = format_pair_completion_line(
        pair_id="d3_q256",
        completed_pairs=4,
        total_pairs=36,
        ap=0.54321,
        ap50=0.73192,
        ap75=0.58849,
        pair_elapsed_sec=157.04,
        source_profiles="strict;balanced",
    )

    assert line == (
        "[result] external-action-space pair=d3_q256 completed=4/36 "
        "ap=0.543 ap50=0.732 ap75=0.588 pair_elapsed=157.0s "
        "profiles=strict;balanced"
    )
