"""POMT-style one-time quality calibration for RF-DETR actions.

对每个固定 (depth, query) 动作跑一次 COCO evaluation，输出 action_id 对应的
COCOeval bbox 原生 stats。该 CSV 可作为 calibration_utility.py 的
--quality-csv 输入。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, SequentialSampler


def _resolve_repo_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in current.parents:
        if (candidate / "RLUpdate").is_dir() and (candidate / "src" / "rfdetr").is_dir():
            return candidate
    raise RuntimeError(f"Could not resolve VibeRDP repo root from {current}")


REPO_ROOT = _resolve_repo_root()
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from RLUpdate.src.calibrate import FixedActionController, _parse_int_list
from RLUpdate.src.eval import _detect_dataset_file, _resolve_num_classes
from RLUpdate.src.modeling import build_model_wrapper, get_default_detector_pth
from rfdetr.datasets import build_dataset, get_coco_api_from_dataset
from rfdetr.datasets.coco_eval import CocoEvaluator
from rfdetr.engine import autocast, get_autocast_args
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.util import misc as utils


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _resolve_query_candidates(
    explicit_candidates: list[int] | None,
    *,
    max_queries: int,
    grid_start: int | None,
    grid_end: int | None,
    grid_stride: int,
) -> list[int]:
    """按 POMT token grid 风格解析 query budget 网格。"""
    if explicit_candidates is not None:
        candidates = [int(value) for value in explicit_candidates]
    else:
        start = int(max_queries if grid_start is None else grid_start)
        end = int(1 if grid_end is None else grid_end)
        stride = int(grid_stride)
        if stride <= 0:
            raise ValueError("--query-grid-stride must be positive")
        if start >= end:
            candidates = list(range(start, end - 1, -stride))
        else:
            candidates = list(range(start, end + 1, stride))
    if not candidates:
        raise ValueError("query candidate grid is empty")
    invalid = [value for value in candidates if value <= 0 or value > int(max_queries)]
    if invalid:
        raise ValueError(f"query candidates must be in [1, {max_queries}], got {invalid[:10]}")
    return candidates


COCO_BBOX_STAT_NAMES = [
    "ap",
    "ap50",
    "ap75",
    "aps",
    "apm",
    "apl",
    "ar1",
    "ar10",
    "ar100",
    "ars",
    "arm",
    "arl",
]


def _extract_coco_bbox_stats(stats: dict[str, Any]) -> dict[str, float]:
    """只导出 pycocotools COCOeval bbox 原生 12 项，不混入自定义检测指标。"""
    bbox_stats = stats.get("coco_eval_bbox", [])
    if len(bbox_stats) < len(COCO_BBOX_STAT_NAMES):
        raise ValueError(
            f"COCOeval bbox stats incomplete: expected {len(COCO_BBOX_STAT_NAMES)}, got {len(bbox_stats)}"
        )
    return {name: float(bbox_stats[idx]) for idx, name in enumerate(COCO_BBOX_STAT_NAMES)}


def _configure_eval_args(wrapper, dataset_file: str, dataset_dir: Path, device: torch.device, args: argparse.Namespace):
    model_args = wrapper.model.args
    model_args.dataset_file = dataset_file
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.device = str(device)
    model_args.batch_size = args.batch_size
    model_args.num_workers = args.num_workers
    model_args.square_resize_div_64 = args.square_resize_div_64
    model_args.eval_max_dets = args.eval_max_dets
    model_args.fp16_eval = args.fp16_eval
    model_args.print_freq = args.print_freq
    model_args.progress_bar = args.progress_bar
    return model_args


def _build_quality_loader(model_args, resolution: int) -> tuple[DataLoader, Any, int]:
    dataset_val = build_dataset(image_set="val", args=model_args, resolution=resolution)
    base_ds = get_coco_api_from_dataset(dataset_val)
    loader = DataLoader(
        dataset_val,
        batch_size=model_args.batch_size,
        sampler=SequentialSampler(dataset_val),
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=model_args.num_workers,
        persistent_workers=model_args.num_workers > 0,
    )
    return loader, base_ds, len(dataset_val)


def _ensure_can_write(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")


def _float_model_outputs(value: Any) -> Any:
    """FP16 eval 后仅将浮点输出恢复为 FP32，保留 mask/index dtype。"""
    if torch.is_tensor(value):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: _float_model_outputs(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_float_model_outputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_float_model_outputs(item) for item in value)
    return value


@torch.inference_mode()
def _evaluate_quality(
    *,
    model: torch.nn.Module,
    postprocess: torch.nn.Module,
    data_loader: DataLoader,
    base_ds: Any,
    device: torch.device,
    model_args: argparse.Namespace,
    label: str,
    num_images: int,
) -> tuple[dict[str, Any], CocoEvaluator]:
    """执行单个独立动作，跳过 loss 并保留官方 COCOeval bbox 口径。"""
    model.eval()
    if model_args.fp16_eval:
        model.half()
    coco_evaluator = CocoEvaluator(base_ds, ("bbox",), model_args.eval_max_dets)
    all_predictions: dict[int, dict[str, torch.Tensor]] = {}
    processed_images = 0
    started_at = time.monotonic()
    total_batches = len(data_loader)

    for batch_index, (samples, targets) in enumerate(data_loader, start=1):
        samples = samples.to(device)
        if model_args.fp16_eval:
            samples.tensors = samples.tensors.half()

        with autocast(**get_autocast_args(model_args)):
            outputs = model(samples)
        if model_args.fp16_eval:
            outputs = _float_model_outputs(outputs)

        orig_target_sizes = torch.stack([target["orig_size"] for target in targets], dim=0).to(device)
        results_all = postprocess(outputs, orig_target_sizes)
        all_predictions.update({
            target["image_id"].item(): {
                key: value.detach().cpu() if torch.is_tensor(value) else value
                for key, value in output.items()
            }
            for target, output in zip(targets, results_all)
        })
        processed_images += len(targets)

        if (
            batch_index == 1
            or batch_index % max(1, int(model_args.print_freq)) == 0
            or batch_index == total_batches
        ):
            elapsed = time.monotonic() - started_at
            print(
                f"[eval] {label} batch={batch_index}/{total_batches} "
                f"images={processed_images}/{num_images} elapsed={elapsed:.1f}s",
                flush=True,
            )

    if processed_images != num_images:
        raise ValueError(
            f"Evaluation image count mismatch: expected {num_images}, got {processed_images}"
        )
    print(f"[eval] {label} phase=cocoeval predictions={len(all_predictions)}", flush=True)
    coco_evaluator.update(all_predictions)
    coco_evaluator.synchronize_between_processes()
    coco_evaluator.accumulate()
    coco_evaluator.summarize()
    stats = {"coco_eval_bbox": coco_evaluator.coco_eval["bbox"].stats.tolist()}
    return stats, coco_evaluator


class _StatusHeartbeat:
    """长时间 COCOeval 期间定时打印状态，避免终端长时间无输出。"""

    def __init__(self, label: str, interval_sec: float):
        self.label = label
        self.interval_sec = float(interval_sec)
        self.started_at = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        self.started_at = time.monotonic()
        if self.interval_sec <= 0:
            return self

        def _run() -> None:
            while not self._stop.wait(self.interval_sec):
                elapsed = time.monotonic() - self.started_at
                print(f"[status] {self.label} running elapsed={elapsed:.1f}s", flush=True)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        elapsed = time.monotonic() - self.started_at
        state = "failed" if exc_type is not None else "done"
        print(f"[status] {self.label} {state} elapsed={elapsed:.1f}s", flush=True)


def run_quality_calibration(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = _resolve_path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")

    output_csv = _resolve_path(args.output_csv)
    _ensure_can_write(output_csv, args.overwrite)
    output_json = _resolve_path(args.output_json) if args.output_json is not None else None
    if output_json is not None:
        _ensure_can_write(output_json, args.overwrite)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    dataset_file = _detect_dataset_file(dataset_dir, args.dataset_file)
    if dataset_file != "coco":
        raise ValueError(
            f"quality calibration for final action selection requires COCO val2017, got dataset_file={dataset_file!r}"
        )
    num_classes = _resolve_num_classes(dataset_file, dataset_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    base_detector_pth = args.base_detector_pth or get_default_detector_pth(args.model_size)
    explicit_query_candidates = args.query_candidates is not None

    wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=base_detector_pth,
        device=str(device),
        dec_layers=args.dec_layers,
    )
    max_queries = int(getattr(wrapper.model.args, "num_queries", 300))
    query_candidates = _resolve_query_candidates(
        args.query_candidates,
        max_queries=max_queries,
        grid_start=args.query_grid_start,
        grid_end=args.query_grid_end,
        grid_stride=args.query_grid_stride,
    )
    model_args = _configure_eval_args(wrapper, dataset_file, dataset_dir, device, args)
    data_loader_val, base_ds, num_images = _build_quality_loader(
        model_args,
        wrapper.model.resolution,
    )
    if num_images != 5000:
        raise ValueError(f"Expected full COCO val2017 with 5000 images, got {num_images}")
    _, postprocess = build_criterion_and_postprocessors(model_args)

    model = wrapper.model.model.to(device)
    model.eval()

    fieldnames = [
        "model_size",
        "device",
        "depth",
        "query",
        "action_key",
        *COCO_BBOX_STAT_NAMES,
        "num_images",
        "eval_scope",
    ]

    rows: list[dict[str, Any]] = []
    total_points = len(args.depth_candidates) * len(query_candidates)
    point_index = 0
    run_started_at = time.monotonic()
    try:
        with output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            handle.flush()
            for depth in args.depth_candidates:
                for query in query_candidates:
                    point_index += 1
                    action_key = f"{depth}_{query}"
                    label = (
                        f"model={args.model_size} action=({depth},{query}) "
                        f"point={point_index}/{total_points} images={num_images}"
                    )
                    elapsed_total = time.monotonic() - run_started_at
                    print(f"[start] {label} total_elapsed={elapsed_total:.1f}s", flush=True)
                    model.set_rl_agent(FixedActionController(depth, query).to(device))
                    with _StatusHeartbeat(label, args.status_interval_sec):
                        stats, _ = _evaluate_quality(
                            model=model,
                            postprocess=postprocess,
                            data_loader=data_loader_val,
                            base_ds=base_ds,
                            device=device,
                            model_args=model_args,
                            label=label,
                            num_images=num_images,
                        )
                    bbox_metrics = _extract_coco_bbox_stats(stats)
                    row = {
                        "model_size": args.model_size,
                        "device": str(device),
                        "depth": int(depth),
                        "query": int(query),
                        "action_key": action_key,
                        **bbox_metrics,
                        "num_images": int(num_images),
                        "eval_scope": "full_val",
                    }
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()
                    elapsed_total = time.monotonic() - run_started_at
                    print(
                        f"[done] {label} ap={row['ap']:.6f} ap50={row['ap50']:.6f} ap75={row['ap75']:.6f} "
                        f"total_elapsed={elapsed_total:.1f}s",
                        flush=True,
                    )
    finally:
        model.set_rl_agent(None)

    report = {
        "model_size": args.model_size,
        "base_detector_pth": str(base_detector_pth),
        "dataset_file": dataset_file,
        "dataset_dir": str(dataset_dir),
        "device": str(device),
        "dec_layers": int(args.dec_layers),
        "depth_candidates": list(args.depth_candidates),
        "query_candidates": list(query_candidates),
        "query_grid": {
            "style": "explicit" if explicit_query_candidates else "pomt_range",
            "start": query_candidates[0],
            "end": query_candidates[-1],
            "stride": int(args.query_grid_stride),
        },
        "num_images": int(num_images),
        "eval_scope": "full_val",
        "benchmark_protocol": {
            "independent_action_forward": True,
            "dataset_passes": int(total_points),
            "persistent_data_loader_workers": bool(args.num_workers > 0),
            "criterion_enabled": False,
            "inference_mode": True,
            "coco_evaluator": "pycocotools_bbox_native",
            "coco_update_calls_per_action": 1,
        },
        "output_csv": str(output_csv),
        "rows": rows,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["output_json"] = str(output_json)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate RF-DETR fixed-action quality once.")
    parser.add_argument("--model-size", type=str, default="medium")
    parser.add_argument("--base-detector-pth", type=str, default=None)
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--dataset-file", type=str, default="coco")
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=[1, 2, 3, 4])
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-grid-start", type=int, default=None)
    parser.add_argument("--query-grid-end", type=int, default=None)
    parser.add_argument("--query-grid-stride", type=int, default=1)
    parser.add_argument("--dec-layers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--eval-max-dets", type=int, default=100)
    parser.add_argument("--fp16-eval", action="store_true")
    parser.add_argument("--square-resize-div-64", dest="square_resize_div_64", action="store_true")
    parser.add_argument("--no-square-resize-div-64", dest="square_resize_div_64", action="store_false")
    parser.set_defaults(square_resize_div_64=True)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--status-interval-sec", type=float, default=10.0)
    parser.add_argument("--output-csv", type=str, required=True)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_quality_calibration(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
