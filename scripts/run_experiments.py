#!/usr/bin/env python3
"""ABPPO experiment sweep runner.

Reads a JSON file containing a list of experiment parameter configurations,
runs each as `python -m RLUpdate.train --mode ab_ppo`, evaluates via eval.py,
and aggregates results into CSV via collect_results.py.

Usage:
  python scripts/run_experiments.py --config experiments/my_sweep.json

Config JSON format:
  [
    {
      "lr": 3e-4,
      "complexity_coef": 0.75,
      "fixed_query_budget": 192,
      "epochs": 20,
      "output_suffix": "baseline"
    }
  ]

All CLI overrides supported by ab_ppo are accepted as keys.
`output_suffix` is optional; if present, appended to the output directory name.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = "/home/ardeon/datasets/coco2017"
DEFAULT_DETECTOR_PTH = "/home/ardeon/datasets/weights/rf-detr-base.pth"
DEFAULT_OUTPUT_BASE = PROJECT_ROOT / "outputs" / "rlupdate" / "ab_ppo"


def _resolve_experiment_seed(config: dict) -> int:
    """Return a stable per-experiment seed for this run.

    If the config already specifies ``seed``, respect it. Otherwise generate
    one and persist it into the experiment config copy before training starts.
    """
    existing = config.get("seed")
    if existing is not None:
        return int(existing)
    # 32-bit positive range keeps compatibility with common RNG APIs.
    return random.randint(1, 2_147_483_647)


def _write_experiment_config_snapshot(exp_dir: Path, config: dict) -> Path:
    """Persist the exact per-experiment config used to launch training."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = exp_dir / "experiment_config.json"
    snapshot_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot_path


def build_train_command(config: dict, output_dir: Path) -> list[str]:
    """Build the ABPPO training command from a config dict."""
    cmd = [
        sys.executable, "-u", "-m", "RLUpdate.train",
        "--mode", "ab_ppo",
        "--model-size", str(config.get("model_size", "base")),
        "--dataset-dir", str(config.get("dataset_dir", DEFAULT_DATASET_DIR)),
        "--base-detector-pth", str(config.get("base_detector_pth", DEFAULT_DETECTOR_PTH)),
        "--device", str(config.get("device", "cuda")),
        "--output-dir", str(output_dir),
        "--epochs", str(config.get("epochs", 20)),
        "--detector-adapt-epochs", str(config.get("detector_adapt_epochs", 10)),
    ]

    # Hardcoded defaults that apply to all experiments
    cmd.extend(["--detector-adapt-batch-size", "32"])
    cmd.extend(["--detector-adapt-num-workers", "8"])

    # Optional overrides
    optional_args = {
        "detector_adapt_batch_size": "--detector-adapt-batch-size",
        "detector_adapt_grad_accum_steps": "--detector-adapt-grad-accum-steps",
        "detector_adapt_learning_rate": "--detector-adapt-learning-rate",
        "detector_adapt_num_workers": "--detector-adapt-num-workers",
        "learning_rate": "--learning-rate",
        "lr": "--learning-rate",
        "rollout_steps_per_update": "--rollout-steps-per-update",
        "ppo_minibatch_size": "--ppo-minibatch-size",
        "speed_coef": "--speed-coef",
        "complexity_coef": "--complexity-coef",
        "complexity_loss_coef": "--complexity-loss-coef",
        "collapse_penalty_coef": "--collapse-penalty-coef",
        "entropy_coef": "--entropy-coef",
        "fixed_query_budget": "--fixed-query-budget",
        "decoder_depth_candidates": "--decoder-depth-candidates",
        "stage_a_checkpoint": "--stage-a-checkpoint",
        "stage_b_checkpoint": "--stage-b-checkpoint",
        "run_stage_a": "--run-stage-a",
        "run_stage_b": "--run-stage-b",
        "num_workers": "--num-workers",
        "seed": "--seed",
    }

    for config_key, cli_flag in optional_args.items():
        value = config.get(config_key)
        if value is not None:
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


def build_eval_command(config: dict, checkpoint_path: str, output_json: str) -> list[str]:
    """Build the eval.py command for accuracy + latency measurement."""
    cmd = [
        sys.executable, "-u", "-m", "RLUpdate.src.eval",
        "--dataset-dir", str(config.get("dataset_dir", DEFAULT_DATASET_DIR)),
        "--dataset-file", "auto",
        "--model-size", str(config.get("model_size", "base")),
        "--base-detector-pth", str(config.get("base_detector_pth", DEFAULT_DETECTOR_PTH)),
        "--device", str(config.get("device", "cuda")),
        "--batch-size", "1",
        "--speed-warmup-iters", "200",
        "--speed-measure-iters", "120",
        "--output-json", output_json,
    ]
    # Prefer joint checkpoint; fall back to depth checkpoint
    joint_checkpoint = config.get("joint_checkpoint")
    depth_checkpoint = config.get("depth_checkpoint", checkpoint_path)
    if joint_checkpoint:
        cmd.extend(["--joint-checkpoint", joint_checkpoint])
    elif depth_checkpoint:
        cmd.extend(["--rl-depth-checkpoint", depth_checkpoint])

    return cmd


def _find_file(root: Path, filename: str) -> Path | None:
    """Recursively find a file within root, return first match."""
    matches = list(root.rglob(filename))
    return matches[0] if matches else None


_KEEP_CHECKPOINTS = {"final_best.pth", "results.json", "final_report.json", "log.txt"}
_KEEP_DIRS = {"eval"}


def _cleanup_checkpoints(exp_dir: Path) -> None:
    """Remove redundant checkpoints from Stage B output, keeping only essential files."""
    stage_b_dirs = list(exp_dir.rglob("stage_b_detector_adapt"))
    if not stage_b_dirs:
        return
    for stage_b_dir in stage_b_dirs:
        removed = 0
        for item in stage_b_dir.iterdir():
            if item.is_dir() and item.name not in _KEEP_DIRS:
                continue
            if item.is_file() and item.name in _KEEP_CHECKPOINTS:
                continue
            if item.is_file():
                item.unlink()
                removed += 1
        if removed:
            print(f"  [CLEANUP] Removed {removed} redundant files from {stage_b_dir}")


def run_command(cmd: list[str], timeout: int | None = None) -> int:
    """Run a subprocess, piping output to terminal. Returns returncode."""
    proc = subprocess.run(cmd, timeout=timeout)
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ABPPO experiment sweep from JSON config"
    )
    parser.add_argument(
        "--config", type=Path, required=True,
        help="Path to JSON experiment config file (list of parameter dicts)",
    )
    parser.add_argument(
        "--output-base", type=Path, default=DEFAULT_OUTPUT_BASE,
        help="Base directory for experiment outputs",
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip training, only run eval and summarize",
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Skip eval.py after training",
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Timeout per experiment in seconds",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing",
    )
    parser.add_argument(
        "--run-dir", type=Path, default=None,
        help="Explicit run directory (overrides timestamp and --skip-train auto-detect)",
    )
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
    if args.run_dir is not None:
        run_dir = args.run_dir
    else:
        run_dir = output_base / stamp

    # --skip-train: auto-detect existing run directory instead of creating new timestamp
    if args.skip_train and args.run_dir is None:
        existing = sorted(
            [d for d in output_base.iterdir()
             if d.is_dir() and d.name != "base"
             and any(d.rglob("final_best.pth"))],
            reverse=True,
        )
        if existing:
            run_dir = existing[0]
            print(f"[skip-train] Using existing run dir: {run_dir}")
        else:
            print(f"ERROR: --skip-train but no existing run directories with checkpoints found under {output_base}", file=sys.stderr)
            sys.exit(1)

    print(f"Loaded {len(experiments)} experiment(s) from {config_path}")
    print(f"Output: {run_dir}")
    results: list[dict] = []

    for idx, exp_config in enumerate(experiments):
        exp_config = dict(exp_config)
        suffix = exp_config.pop("output_suffix", f"exp{idx:03d}")
        exp_dir = run_dir / suffix
        exp_seed = _resolve_experiment_seed(exp_config)
        exp_config["seed"] = exp_seed
        snapshot_path = _write_experiment_config_snapshot(exp_dir, exp_config)

        print(f"\n{'='*60}")
        print(f"Experiment {idx+1}/{len(experiments)}: {suffix}")
        print(f"Output dir: {exp_dir}")
        print(f"Seed: {exp_seed}")
        print(f"Config snapshot: {snapshot_path}")
        print(f"{'='*60}")

        # Check if already completed
        cycle_report = exp_dir / "cycle_report.json"
        if cycle_report.is_file() and not args.skip_train:
            print(f"  [SKIP] Already completed (cycle_report.json exists)")
            results.append({"exp": suffix, "status": "already_completed", "output_dir": str(exp_dir)})
            continue

        # ── Training ──
        if not args.skip_train:
            train_cmd = build_train_command(dict(exp_config), exp_dir)
            print(f"  [TRAIN] {shlex.join(train_cmd)}")
            if args.dry_run:
                print("  [DRY-RUN] skipping execution")
                results.append({
                    "exp": suffix,
                    "status": "dry_run",
                    "output_dir": str(exp_dir),
                    "seed": exp_seed,
                    "config_snapshot": str(snapshot_path),
                })
                continue

            t_start = time.monotonic()
            rc = run_command(train_cmd, timeout=args.timeout)
            elapsed = time.monotonic() - t_start

            if rc != 0:
                print(f"  [FAIL] Training failed (rc={rc}, elapsed={elapsed:.0f}s)")
                results.append({
                    "exp": suffix, "status": "train_failed",
                    "output_dir": str(exp_dir), "returncode": rc,
                    "seed": exp_seed,
                    "config_snapshot": str(snapshot_path),
                })
                continue
            print(f"  [OK] Training completed ({elapsed:.0f}s)")

        # ── Eval ──
        if not args.skip_eval:
            # Skip if eval result already exists
            eval_json = exp_dir / "eval_result.json"
            if eval_json.is_file():
                print(f"  [SKIP] Eval already completed ({eval_json})")
                results.append({"exp": suffix, "status": "eval_already_completed", "output_dir": str(exp_dir)})
                continue

            # AB PPO: Stage A skipped → use Stage B final_best.pth as detector
            # + original Stage A depth_best.pth as RL policy
            stage_b_final = _find_file(exp_dir, "final_best.pth")
            depth_checkpoint = _find_file(exp_dir, "depth_best.pth")
            stage_a_ckpt = exp_config.get("stage_a_checkpoint")

            if stage_b_final is not None and stage_a_ckpt:
                # AB PPO mode: use Stage B detector + original Stage A RL agent
                detector_ckpt = str(stage_b_final)
                depth_ckpt = str(stage_a_ckpt)
                exp_config["base_detector_pth"] = detector_ckpt
                exp_config["depth_checkpoint"] = depth_ckpt
                print(f"  [EVAL] detector={detector_ckpt}")
                print(f"  [EVAL] depth_rl={depth_ckpt}")
            elif depth_checkpoint is not None:
                detector_ckpt = str(depth_checkpoint)
                depth_ckpt = str(depth_checkpoint)
            else:
                print(f"  [WARN] No checkpoint found (tried final_best.pth and depth_best.pth), skipping eval")
                results.append({
                    "exp": suffix,
                    "status": "no_checkpoint",
                    "output_dir": str(exp_dir),
                    "seed": exp_seed,
                    "config_snapshot": str(snapshot_path),
                })
                continue

            eval_cmd = build_eval_command(
                dict(exp_config),
                detector_ckpt,
                str(eval_json),
            )
            print(f"  [EVAL] {shlex.join(eval_cmd)}")
            if args.dry_run:
                continue

            rc = run_command(eval_cmd, timeout=args.timeout)
            if rc != 0:
                print(f"  [WARN] Eval failed (rc={rc})")
                results.append({
                    "exp": suffix, "status": "eval_failed",
                    "output_dir": str(exp_dir),
                    "seed": exp_seed,
                    "config_snapshot": str(snapshot_path),
                })
            else:
                print(f"  [OK] Eval completed")
                results.append({
                    "exp": suffix, "status": "completed",
                    "output_dir": str(exp_dir),
                    "eval_json": str(eval_json),
                    "seed": exp_seed,
                    "config_snapshot": str(snapshot_path),
                })

        print(f"  Output: {exp_dir}")

    # ── Summarize ──
    print(f"\n{'='*60}")
    print("Sweep complete. Run collect_results to aggregate:")
    print(f"  python scripts/collect_results.py --base-dir {output_base} --start 2020-01-01_00 --end 2030-12-31_23")
    print(f"{'='*60}")

    # Print summary table
    print(f"\nResults:")
    for r in results:
        status = r["status"]
        exp_name = r.get("exp", "?")
        seed = r.get("seed", "?")
        print(f"  [{status:16s}] {exp_name}  seed={seed}")


if __name__ == "__main__":
    main()
