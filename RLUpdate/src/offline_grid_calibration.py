"""RF-DETR 单模型离线 (depth, query) 网格标定总入口。

该入口迁移 POMT 的离线全扫思想，但扫描对象从 ViT token 数改为
RF-DETR decoder action: (depth, query)。它顺序生成三类结果：

1. latency(D,Q): RLUpdate.src.calibrate
2. COCOeval quality(D,Q): RLUpdate.src.calibrate_quality
3. utility(D,Q): RLUpdate.src.calibration_utility
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import torch

from RLUpdate.src.modeling import get_default_detector_pth


def _parse_int_list(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("expected at least one integer")
    return values


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _query_grid(start: int, end: int, stride: int) -> list[int]:
    if stride <= 0:
        raise ValueError("--query-grid-stride must be positive")
    if start >= end:
        return list(range(start, end - 1, -stride))
    return list(range(start, end + 1, stride))


def _format_int_list(values: Sequence[int]) -> str:
    return ",".join(str(value) for value in values)


def _detector_path(model_size: str, weights_dir: Path) -> str:
    default = Path(get_default_detector_pth(model_size))
    if default.is_absolute():
        return str(default)
    candidate = weights_dir / default
    return str(candidate if candidate.exists() else default)


def _device_summary(device: str) -> dict[str, object]:
    selected = torch.device(device if torch.cuda.is_available() and device.startswith("cuda") else "cpu")
    summary: dict[str, object] = {
        "requested_device": device,
        "selected_device": str(selected),
        "cuda_available": torch.cuda.is_available(),
    }
    if selected.type == "cuda":
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        summary.update(
            {
                "cuda_device_index": int(index),
                "cuda_device_name": props.name,
                "cuda_total_memory_gb": round(props.total_memory / (1024**3), 3),
            }
        )
    return summary


def _run_command(command: list[str], *, dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True)


def run(args: argparse.Namespace) -> dict[str, object]:
    dataset_dir = _resolve_path(args.dataset_dir)
    output_dir = _resolve_path(args.output_dir)
    weights_dir = _resolve_path(args.weights_dir)
    model_size = args.model_size.strip()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not (args.resume or args.overwrite or args.dry_run):
        raise FileExistsError(f"Output dir is not empty: {output_dir}. Use --resume or --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)

    depth_candidates = _parse_int_list(args.depth_candidates)
    query_candidates = _query_grid(args.query_grid_start, args.query_grid_end, args.query_grid_stride)
    query_text = _format_int_list(query_candidates)
    depth_text = _format_int_list(depth_candidates)
    device_info = _device_summary(args.device)
    base_detector_pth = _detector_path(model_size, weights_dir)
    latency_json = output_dir / "latency_profile.json"
    quality_csv = output_dir / "quality_coco_bbox.csv"
    quality_json = output_dir / "quality_coco_bbox.json"
    utility_csv = output_dir / "utility_grid.csv"

    manifest: dict[str, object] = {
        "model_size": model_size,
        "base_detector_pth": base_detector_pth,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "weights_dir": str(weights_dir),
        "dec_layers": int(args.dec_layers),
        "depth_candidates": depth_candidates,
        "query_candidates": query_candidates,
        "num_grid_points": len(depth_candidates) * len(query_candidates),
        "device": device_info,
        "quality_protocol": "COCO val2017 full 5000 images, pycocotools COCOeval bbox stats",
    }
    manifest_path = output_dir / "offline_grid_manifest.json"
    if not manifest_path.exists() or args.overwrite:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if not (args.resume and latency_json.exists()):
        _run_command(
            [
                sys.executable,
                "-m",
                "RLUpdate.src.calibrate",
                "--model-size",
                model_size,
                "--base-detector-pth",
                base_detector_pth,
                "--dataset-dir",
                str(dataset_dir),
                "--depth-candidates",
                depth_text,
                "--query-candidates",
                query_text,
                "--dec-layers",
                str(args.dec_layers),
                "--warmup",
                str(args.latency_warmup),
                "--measure",
                str(args.latency_measure),
                "--device",
                args.device,
                "--num-workers",
                str(args.num_workers),
                "--output-json",
                str(latency_json),
            ],
            dry_run=args.dry_run,
        )

    if not (args.resume and quality_csv.exists() and quality_json.exists()):
        quality_command = [
            sys.executable,
            "-m",
            "RLUpdate.src.calibrate_quality",
            "--model-size",
            model_size,
            "--base-detector-pth",
            base_detector_pth,
            "--dataset-dir",
            str(dataset_dir),
            "--dataset-file",
            "coco",
            "--depth-candidates",
            depth_text,
            "--query-candidates",
            query_text,
            "--dec-layers",
            str(args.dec_layers),
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--print-freq",
            str(args.print_freq),
            "--status-interval-sec",
            str(args.status_interval_sec),
            "--output-csv",
            str(quality_csv),
            "--output-json",
            str(quality_json),
        ]
        if args.fp16_eval:
            quality_command.append("--fp16-eval")
        if args.overwrite:
            quality_command.append("--overwrite")
        _run_command(quality_command, dry_run=args.dry_run)

    if not (args.resume and utility_csv.exists()):
        _run_command(
            [
                sys.executable,
                "-m",
                "RLUpdate.src.calibration_utility",
                "--calibration-json",
                str(latency_json),
                "--quality-csv",
                str(quality_csv),
                "--output-csv",
                str(utility_csv),
                "--latency-source",
                args.latency_source,
                "--alpha-latency",
                str(args.alpha_latency),
                "--max-ap-drop",
                str(args.max_ap_drop),
                "--latency-jump-pct",
                str(args.latency_jump_pct),
            ],
            dry_run=args.dry_run,
        )

    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run full RF-DETR offline (depth, query) grid calibration.")
    parser.add_argument("--model-size", default="medium")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights-dir", default="/home/ardeon/datasets/weights")
    parser.add_argument("--dec-layers", type=int, default=4)
    parser.add_argument("--depth-candidates", default="1,2,3,4")
    parser.add_argument("--query-grid-start", type=int, default=300)
    parser.add_argument("--query-grid-end", type=int, default=1)
    parser.add_argument("--query-grid-stride", type=int, default=1)
    parser.add_argument("--latency-warmup", type=int, default=200)
    parser.add_argument("--latency-measure", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--status-interval-sec", type=float, default=10.0)
    parser.add_argument("--fp16-eval", action="store_true")
    parser.add_argument("--latency-source", default="latency_profile", choices=["latency_profile", "raw_latency"])
    parser.add_argument("--alpha-latency", type=float, default=0.5)
    parser.add_argument("--max-ap-drop", type=float, default=0.01)
    parser.add_argument("--latency-jump-pct", type=float, default=0.10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = run(args)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
