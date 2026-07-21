#!/usr/bin/env python3
"""Stage A (depth_ppo) experiment runner.

参数配置:
  --config my_sweep.json    # JSON 数组, 每项一组 Stage A 超参数
  --output-base ...          # 实验输出根目录
  --dry-run                  # 只打印命令不执行

JSON 示例:
  [
    {"lr": 3e-4, "complexity_coef": 0.75, "entropy_coef": 0.02, "output_suffix": "baseline"},
    {"lr": 1e-3, "speed_coef": 0.5, "complexity_loss_coef": 1.0, "output_suffix": "high_ccm"}
  ]

所有 depth_ppo 支持的 CLI override 均可作为 JSON key.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = "/home/ardeon/datasets/coco2017"
DEFAULT_DETECTOR_PTH = "/home/ardeon/datasets/weights/rf-detr-base.pth"
DEFAULT_OUTPUT_BASE = PROJECT_ROOT / "outputs" / "rlupdate" / "depth_ppo"

# JSON key → CLI flag (Stage A only, no detector_adapt params)
_OPTIONAL_ARGS = {
    "learning_rate":          "--learning-rate",
    "lr":                     "--learning-rate",
    "rollout_steps_per_update": "--rollout-steps-per-update",
    "ppo_minibatch_size":    "--ppo-minibatch-size",
    "speed_coef":            "--speed-coef",
    "complexity_coef":       "--complexity-coef",
    "complexity_loss_coef":  "--complexity-loss-coef",
    "collapse_penalty_coef": "--collapse-penalty-coef",
    "entropy_coef":          "--entropy-coef",
    "decoder_depth_candidates": "--decoder-depth-candidates",
    "enable_latency_reward": "--enable-latency-reward",
    "latency_profile_json":  "--latency-profile-json",
    "num_workers":           "--num-workers",
}


def _build_train_command(config: dict, output_dir: Path) -> list[str]:
    cmd = [
        sys.executable, "-u", "-m", "RLUpdate.train",
        "--mode", "depth_ppo",
        "--model-size", str(config.get("model_size", "base")),
        "--dataset-dir", str(config.get("dataset_dir", DEFAULT_DATASET_DIR)),
        "--base-detector-pth", str(config.get("base_detector_pth", DEFAULT_DETECTOR_PTH)),
        "--device", str(config.get("device", "cuda")),
        "--output-dir", str(output_dir),
        "--epochs", str(config.get("epochs", 20)),
    ]
    for config_key, cli_flag in _OPTIONAL_ARGS.items():
        value = config.get(config_key)
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                cmd.append(cli_flag)
        elif isinstance(value, (list, tuple)):
            cmd.append(cli_flag)
            cmd.append(",".join(str(v) for v in value))
        else:
            cmd.append(cli_flag)
            cmd.append(str(value))
    return cmd


def _run(cmd: list[str], timeout: int | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, timeout=timeout)
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage A (depth_ppo) experiment sweep from JSON config")
    parser.add_argument("--config", type=Path, required=True,
        help="Path to JSON experiment config file (list of parameter dicts)")
    parser.add_argument("--output-base", type=Path, default=DEFAULT_OUTPUT_BASE,
        help="Base directory for experiment outputs")
    parser.add_argument("--dry-run", action="store_true",
        help="Print commands without executing")
    parser.add_argument("--timeout", type=int, default=None,
        help="Timeout per experiment in seconds")
    args = parser.parse_args()

    config_path: Path = args.config
    output_base: Path = args.output_base
    output_base.mkdir(parents=True, exist_ok=True)

    if not config_path.is_file():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        experiments = json.load(f)

    if not isinstance(experiments, list):
        print("ERROR: config must be a JSON array of experiment dicts", file=sys.stderr)
        sys.exit(1)

    stamp = datetime.now().strftime("%Y-%m-%d_%H")
    run_dir = output_base / stamp

    print(f"Loaded {len(experiments)} experiment(s) from {config_path}")
    print(f"Output: {run_dir}")
    results: list[dict] = []

    for idx, exp_config in enumerate(experiments):
        suffix = exp_config.pop("output_suffix", f"exp{idx:03d}")
        exp_dir = run_dir / suffix

        print(f"\n{'='*60}")
        print(f"Experiment {idx+1}/{len(experiments)}: {suffix}")
        print(f"Output dir: {exp_dir}")
        print(f"{'='*60}")

        final_report = exp_dir / "final_report.json"
        if final_report.is_file():
            print(f"  [SKIP] Already completed (final_report.json exists)")
            results.append({"exp": suffix, "status": "already_completed", "output_dir": str(exp_dir)})
            continue

        train_cmd = _build_train_command(dict(exp_config), exp_dir)
        print(f"  [TRAIN] {shlex.join(train_cmd)}")

        if args.dry_run:
            results.append({"exp": suffix, "status": "dry_run", "output_dir": str(exp_dir)})
            continue

        t_start = time.monotonic()
        rc = _run(train_cmd, timeout=args.timeout)
        elapsed = time.monotonic() - t_start

        if rc != 0:
            print(f"  [FAIL] rc={rc}, elapsed={elapsed:.0f}s")
            results.append({"exp": suffix, "status": "train_failed", "output_dir": str(exp_dir), "returncode": rc})
            continue
        print(f"  [OK] Training completed ({elapsed:.0f}s)")
        results.append({"exp": suffix, "status": "completed", "output_dir": str(exp_dir)})

    print(f"\n{'='*60}")
    print("All experiments complete. Run collect_results to aggregate:")
    print(f"  python scripts/collect_results.py --base-dir {output_base} --start 2020-01-01_00 --end 2030-12-31_23")
    print(f"{'='*60}")

    print(f"\nResults:")
    for r in results:
        print(f"  [{r['status']:16s}] {r.get('exp', '?')}")


if __name__ == "__main__":
    main()
