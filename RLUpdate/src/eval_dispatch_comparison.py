#!/usr/bin/env python3
"""Evaluate one baseline and one or more RL checkpoint modes across batch sizes.

Each RL checkpoint corresponds to exactly one mode label.  The detector keeps its
normal dynamic-depth routing path; dispatch diagnostics only report whether a
batch actually contained multiple executed depths.
"""


from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SequentialSampler, Subset


def _resolve_repo_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in current.parents:
        if (candidate / "RLUpdate").is_dir() and (candidate / "src" / "rfdetr").is_dir():
            return candidate
    raise RuntimeError(f"Could not resolve VibeRDP repo root from {current}")


REPO_ROOT = _resolve_repo_root()
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(REPO_ROOT))

from RLUpdate.src.checkpoint_adapter import build_independent_controller_from_checkpoints
from RLUpdate.src.modeling import build_model_wrapper, get_default_dec_layers, get_model_spec
from rfdetr.datasets import build_dataset
from rfdetr.main import populate_args
from rfdetr.util import misc as utils


def _log(message: str) -> None:
    print(message, flush=True)


def _configure_terminal_logging() -> None:
    """让长时间评估在终端按行刷新，避免误判为卡死。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(line_buffering=True)


def _parse_checkpoint_specs(raw_specs: list[str]) -> list[tuple[str, Path]]:
    """解析 label=path 格式，避免把实验权重来源和执行路由模式混在一起。"""
    specs: list[tuple[str, Path]] = []
    for raw_spec in raw_specs:
        if "=" in raw_spec:
            label, checkpoint_text = raw_spec.split("=", 1)
            label = label.strip()
            if not label:
                raise ValueError(f"invalid checkpoint label in --rl-checkpoint {raw_spec!r}")
        else:
            checkpoint_text = raw_spec
            checkpoint_path_for_label = Path(checkpoint_text).expanduser()
            label = checkpoint_path_for_label.parent.name or checkpoint_path_for_label.stem
        checkpoint_path = Path(checkpoint_text).expanduser().resolve()
        specs.append((label, checkpoint_path))
    return specs


def _build_model_args(
    model_size: str,
    dataset_dir: str,
    batch_size: int,
    num_workers: int,
    dec_layers: int,
):
    model_cfg = get_model_spec(model_size).config_cls()()
    model_args = populate_args(
        device="cpu",
        patch_size=int(model_cfg.patch_size),
        num_windows=int(model_cfg.num_windows),
        resolution=int(model_cfg.resolution),
        dec_layers=int(dec_layers),
        hidden_dim=int(model_cfg.hidden_dim),
        out_feature_indexes=list(model_cfg.out_feature_indexes),
        projector_scale=list(model_cfg.projector_scale),
        encoder=str(model_cfg.encoder),
        num_queries=int(model_cfg.num_queries),
        num_select=int(getattr(model_cfg, "num_select", model_cfg.num_queries)),
        sa_nheads=int(model_cfg.sa_nheads),
        ca_nheads=int(model_cfg.ca_nheads),
        dec_n_points=int(model_cfg.dec_n_points),
        layer_norm=bool(getattr(model_cfg, "layer_norm", False)),
        rms_norm=bool(getattr(model_cfg, "rms_norm", False)),
        bbox_reparam=bool(getattr(model_cfg, "bbox_reparam", False)),
        lite_refpoint_refine=bool(getattr(model_cfg, "lite_refpoint_refine", False)),
        ia_bce_loss=bool(getattr(model_cfg, "ia_bce_loss", False)),
    )
    model_args.dataset_file = "coco"
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.batch_size = batch_size
    model_args.num_workers = num_workers
    model_args.square_resize_div_64 = True
    model_args.eval_max_dets = 100
    model_args.fp16_eval = False
    model_args.segmentation_head = False
    return model_args


def _build_eval_loader(
    model_size: str,
    dataset_dir: str,
    batch_size: int,
    num_workers: int,
    max_samples: int,
    dec_layers: int,
    *,
    drop_last: bool,
):
    model_cfg = get_model_spec(model_size).config_cls()()
    model_args = _build_model_args(
        model_size=model_size,
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dec_layers=dec_layers,
    )
    dataset = build_dataset(image_set="val", args=model_args, resolution=int(model_cfg.resolution))
    num_samples = min(len(dataset), int(max_samples))
    subset = Subset(dataset, range(num_samples))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        sampler=SequentialSampler(subset),
        drop_last=drop_last,
        collate_fn=utils.collate_fn,
        num_workers=num_workers,
    )
    return loader


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    warmup: int,
    log_prefix: str,
    log_interval: int,
) -> dict[str, float]:
    model.eval()

    # --- warmup: independent iterator, discarded after warmup ---
    with torch.no_grad():
        warmup_iter = iter(loader)
        warmup_count = 0
        while warmup_count < warmup:
            try:
                samples, targets = next(warmup_iter)
            except StopIteration:
                warmup_iter = iter(loader)
                samples, targets = next(warmup_iter)
            samples = samples.to(device)
            moved_targets = [
                {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                for t in targets
            ]
            _sync(device)
            model(samples, targets=moved_targets)
            _sync(device)
            warmup_count += 1
            if log_interval > 0 and (
                warmup_count == 1
                or warmup_count % log_interval == 0
                or warmup_count == warmup
            ):
                _log(f"    {log_prefix} warmup iter {warmup_count}/{warmup}")

    # --- measurement: fresh iterator covers the full dataset from the beginning ---
    latencies: list[float] = []
    images_measured = 0
    executed_layers_list: list[int] = []
    dispatch_batch_count = 0
    measure_iter = iter(loader)
    total_measure_iters = len(loader)

    with torch.no_grad():
        for idx in range(total_measure_iters):
            try:
                samples, targets = next(measure_iter)
            except StopIteration:
                break
            samples = samples.to(device)
            moved_targets = [
                {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                for t in targets
            ]
            _sync(device)
            t0 = time.perf_counter()
            outputs = model(samples, targets=moved_targets)
            _sync(device)
            elapsed = (time.perf_counter() - t0) * 1000.0

            latencies.append(elapsed)
            images_measured += int(samples.tensors.shape[0])
            if "executed_layers" in outputs:
                batch_layers = outputs["executed_layers"].detach().cpu().reshape(-1)
                executed_layers_list.extend(
                    int(v) for v in batch_layers.tolist()
                )
                if torch.unique(batch_layers).numel() > 1:
                    dispatch_batch_count += 1
            if log_interval > 0 and (
                idx == 0
                or (idx + 1) % log_interval == 0
                or idx + 1 == total_measure_iters
            ):
                _log(f"    {log_prefix} measure iter {idx + 1}/{total_measure_iters} elapsed={elapsed:.4f}ms")

    if not latencies:
        raise ValueError("validation loader produced no measured batches")
    tensor = torch.tensor(latencies, dtype=torch.float64)
    result: dict[str, float] = {
        "latency_ms_mean": round(float(tensor.mean().item()), 4),
        "latency_ms_p50": round(float(torch.quantile(tensor, 0.50).item()), 4),
        "latency_ms_p95": round(float(torch.quantile(tensor, 0.95).item()), 4),
        "latency_ms_std": round(float(tensor.std(unbiased=False).item()), 4),
        "latency_ms_per_image": round(float(tensor.sum().item() / max(images_measured, 1)), 4),
        "measure_iters": float(len(latencies)),
        "measure_images": float(images_measured),
        "dispatch_batches": float(dispatch_batch_count),
        "dispatch_batch_ratio": round(float(dispatch_batch_count / max(len(latencies), 1)), 4),
    }

    if executed_layers_list:
        total = len(executed_layers_list)
        unique = set(executed_layers_list)
        result["num_unique_depths"] = round(float(len(unique)), 4)
        from collections import Counter
        counts = Counter(executed_layers_list)
        result["depth_distribution"] = ",".join(
            f"{d}:{counts.get(d, 0) / total:.4f}" for d in sorted(unique)
        )

    return result


def run_comparison(args: argparse.Namespace) -> None:
    _configure_terminal_logging()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    dec_layers = args.dec_layers or get_default_dec_layers(args.model_size)

    _log(f"Loading model {args.model_size} with detector {args.base_detector_pth}")
    wrapper = build_model_wrapper(
        args.model_size,
        num_classes=90,
        pretrain_weights=args.base_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )
    model = wrapper.model.model.to(device)

    checkpoint_specs = _parse_checkpoint_specs(args.rl_checkpoint)

    csv_path = Path(args.output_csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "mode", "rl_checkpoint", "model_size", "batch_size",
        "warmup_iters", "measure_iters", "measure_images",
        "latency_ms_mean", "latency_ms_per_image", "latency_ms_p50", "latency_ms_p95", "latency_ms_std",
        "num_unique_depths", "dispatch_batches", "dispatch_batch_ratio", "depth_distribution",
    ]

    rows: list[dict[str, Any]] = []
    for batch_size in args.batch_sizes:
        _log(f"\nBuilding loaders for batch_size={batch_size}")
        loader = _build_eval_loader(
            model_size=args.model_size,
            dataset_dir=str(dataset_dir),
            batch_size=batch_size,
            num_workers=args.num_workers,
            max_samples=args.eval_max_samples,
            dec_layers=dec_layers,
            drop_last=False,
        )

        for warmup, _measure in args.measure_settings:
            eval_modes: list[tuple[str, nn.Module | None, str]] = [("baseline", None, "")]
            for policy_label, checkpoint_path in checkpoint_specs:
                _log(f"Loading RL checkpoint {policy_label}: {checkpoint_path}")
                controller, dims = build_independent_controller_from_checkpoints(
                    depth_checkpoint_path=str(checkpoint_path),
                    detector_feature_dim=int(wrapper.model.args.hidden_dim),
                    device=device,
                )
                _log(f"  Agent dims: {dims}")
                eval_modes.append((policy_label, controller, str(checkpoint_path)))

            for mode_label, ctrl, checkpoint_text in eval_modes:
                model.set_rl_agent(None)
                model._force_uniform_depth_in_eval = False
                if ctrl is not None:
                    model.set_rl_agent(ctrl)
                _log(f"  [{mode_label}] bs={batch_size} eval_mode=model.eval() no_grad")

                # --- latency measurement ---
                _log(
                    f"  [{mode_label}] bs={batch_size} warmup={warmup} "
                    f"measure=val_set({len(loader.dataset)} images) latency ..."
                )
                result = measure_latency(
                    model,
                    loader,
                    device,
                    warmup=warmup,
                    log_prefix=f"[{mode_label}] bs={batch_size}",
                    log_interval=args.latency_log_interval,
                )

                row = {
                    "mode": mode_label,
                    "rl_checkpoint": checkpoint_text,
                    "model_size": args.model_size,
                    "batch_size": batch_size,
                    "warmup_iters": warmup,
                    "measure_iters": result["measure_iters"],
                    "measure_images": result["measure_images"],
                    "latency_ms_mean": result["latency_ms_mean"],
                    "latency_ms_per_image": result["latency_ms_per_image"],
                    "latency_ms_p50": result["latency_ms_p50"],
                    "latency_ms_p95": result["latency_ms_p95"],
                    "latency_ms_std": result["latency_ms_std"],
                    "num_unique_depths": result.get("num_unique_depths", 1.0),
                    "dispatch_batches": result.get("dispatch_batches", 0.0),
                    "dispatch_batch_ratio": result.get("dispatch_batch_ratio", 0.0),
                    "depth_distribution": result.get("depth_distribution", ""),
                }
                rows.append(row)
                _log(
                    f"    mean={result['latency_ms_mean']:.4f}ms "
                    f"per_image={result['latency_ms_per_image']:.4f}ms "
                    f"p50={result['latency_ms_p50']:.4f}ms "
                    f"p95={result['latency_ms_p95']:.4f}ms "
                    f"unique_depths={result.get('num_unique_depths', 'N/A')} "
                    f"dispatch_batches={result.get('dispatch_batches', 0):.0f}/{result['measure_iters']:.0f} "
                    f"depth_dist={result.get('depth_distribution', '')}"
                )

    model.set_rl_agent(None)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _log(f"\nResults written to {csv_path}")

    # Print summary table — latency only.
    _log("\n=== Summary ===")
    header = (f"{'mode':<18} {'bs':>4} {'warmup':>7} {'imgs':>7} "
              f"{'mean_ms':>10} {'img_ms':>10} {'p50_ms':>10} {'p95_ms':>10} "
              f"{'uniq_d':>7} {'disp%':>7}")
    _log(header)
    _log("-" * len(header))
    for row in rows:
        _log(
            f"{row['mode']:<18} {row['batch_size']:>4} {row['warmup_iters']:>7} "
            f"{row['measure_images']:>7.0f} {row['latency_ms_mean']:>10.4f} "
            f"{row['latency_ms_per_image']:>10.4f} {row['latency_ms_p50']:>10.4f} "
            f"{row['latency_ms_p95']:>10.4f} "
            f"{row['num_unique_depths']:>7.0f} {float(row['dispatch_batch_ratio']) * 100:>6.1f}%"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate baseline and one or more RL checkpoint modes"
    )
    p.add_argument("--model-size", type=str, default="medium")
    p.add_argument("--base-detector-pth", type=str, required=True)
    p.add_argument(
        "--rl-checkpoint",
        type=str,
        nargs="+",
        required=True,
        help="RL checkpoint specs, each as label=path or plain path",
    )
    p.add_argument("--dataset-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--measure-settings", type=int, nargs="+", action="append",
                   default=None, help="Deprecated warmup,measure pairs; only warmup is used")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-batches", type=int, default=128,
                   help="Deprecated; latency now measures --eval-max-samples validation images")
    p.add_argument("--eval-max-samples", type=int, default=5000,
                   help="Max validation images for latency evaluation (default: 5000 = full COCO val)")
    p.add_argument("--latency-log-interval", type=int, default=50,
                   help="Print latency progress every N iterations; set 0 to disable")
    p.add_argument("--dec-layers", type=int, default=None)
    p.add_argument("--output-csv", type=str, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.measure_settings is None:
        args.measure_settings = [[500, 0]]

    run_comparison(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
