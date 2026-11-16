"""Server-side full-validation quality calibration for fixed decoder pairs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch.utils.data import DataLoader, SequentialSampler


def _resolve_repo_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in current.parents:
        if (candidate / "RLUpdate").is_dir() and (candidate / "src" / "rfdetr").is_dir():
            return candidate
    raise RuntimeError(f"Could not resolve PMDETR repo root from {current}")


REPO_ROOT = _resolve_repo_root()
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from RLUpdate.catalog.models import (
    CALIBRATION_TABLE_SCHEMA_VERSION,
    CalibrationIdentity,
    PairKey,
    QualityMetrics,
    QualityTable,
)
from RLUpdate.catalog.provenance import sha256_canonical_payload, sha256_file
from RLUpdate.catalog.serialization import load_quality_table, save_quality_table
from RLUpdate.progress_reporting import BatchProgressReporter
from RLUpdate.src.calibrate import _parse_int_list
from RLUpdate.src.modeling import build_model_wrapper
from RLUpdate.src.trained_modules import (
    detector_identity_path,
    load_dynamic_backbone_modules,
)
from rfdetr.datasets import build_dataset, get_coco_api_from_dataset
from rfdetr.engine import autocast, get_autocast_args
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.decoder_execution import DecoderExecution
from rfdetr.util import misc as utils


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


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _detect_dataset_file(dataset_dir: Path, dataset_file: str) -> str:
    if dataset_file != "auto":
        return dataset_file
    if (dataset_dir / "annotations").is_dir():
        return "coco"
    raise ValueError(f"could not detect a COCO dataset under {dataset_dir}")


def _resolve_num_classes(dataset_file: str) -> int:
    if dataset_file != "coco":
        raise ValueError(f"formal quality calibration does not support {dataset_file!r}")
    return 90


def _resolve_query_candidates(
    explicit_candidates: list[int] | None,
    *,
    max_queries: int,
    grid_start: int | None,
    grid_end: int | None,
    grid_stride: int,
) -> list[int]:
    if explicit_candidates is not None:
        candidates = [int(value) for value in explicit_candidates]
    else:
        start = int(max_queries if grid_start is None else grid_start)
        end = int(1 if grid_end is None else grid_end)
        if grid_stride <= 0:
            raise ValueError("--query-grid-stride must be positive")
        candidates = (
            list(range(start, end - 1, -grid_stride))
            if start >= end
            else list(range(start, end + 1, grid_stride))
        )
    if not candidates:
        raise ValueError("query candidate grid is empty")
    invalid = [value for value in candidates if value <= 0 or value > max_queries]
    if invalid:
        raise ValueError(
            f"query candidates must be in [1, {max_queries}], got {invalid[:10]}"
        )
    if len(set(candidates)) != len(candidates):
        raise ValueError("query candidate grid contains duplicate values")
    return candidates


def _extract_coco_bbox_stats(stats: dict[str, Any]) -> dict[str, float]:
    bbox_stats = stats.get("coco_eval_bbox", [])
    if len(bbox_stats) < len(COCO_BBOX_STAT_NAMES):
        raise ValueError(
            "COCOeval bbox stats incomplete: "
            f"expected {len(COCO_BBOX_STAT_NAMES)}, got {len(bbox_stats)}"
        )
    return {name: float(bbox_stats[index]) for index, name in enumerate(COCO_BBOX_STAT_NAMES)}


def _require_exact_pair_grid(
    pairs: Mapping[PairKey, object], expected_pairs: Iterable[PairKey]
) -> None:
    expected = tuple(expected_pairs)
    if not expected:
        raise ValueError("expected Pair grid must not be empty")
    if len(set(expected)) != len(expected):
        raise ValueError("expected Pair grid contains duplicate PairKey values")
    actual_keys = set(pairs)
    expected_keys = set(expected)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise ValueError(
            "Pair grid is incomplete: "
            f"missing={[pair.pair_id for pair in missing]}, "
            f"unexpected={[pair.pair_id for pair in unexpected]}"
        )


def build_quality_table(
    *,
    model_size: str,
    base_detector_pth: str | Path,
    precision: str,
    input_resolution: int,
    dataset_name: str,
    dataset_split: str,
    dataset_protocol: Mapping[str, object],
    postprocess: Mapping[str, object],
    num_images: int,
    rows: Iterable[Mapping[str, object]],
    expected_pairs: Iterable[PairKey],
) -> QualityTable:
    """将服务器端完整 Pair 精度扫描转换为可复用的严格精度标定表。

    精度只需针对同一模型、权重、数据集和评估协议测量一次；随后各目标设备只补
    充自己的延迟表，避免硬件差异污染精度基线。
    """

    protocol_batch = dataset_protocol.get("batch_size")
    if isinstance(protocol_batch, bool) or not isinstance(protocol_batch, int) or protocol_batch < 1:
        raise ValueError("formal quality calibration requires a positive integer batch_size")
    pairs: dict[PairKey, QualityMetrics] = {}
    for index, row in enumerate(rows):
        try:
            key = PairKey(depth=row["depth"], query=row["query"])
            metrics = QualityMetrics(
                ap=row["ap"],
                ap50=row["ap50"],
                ap75=row["ap75"],
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid quality row at index {index}") from error
        if key in pairs:
            raise ValueError(f"QualityTable contains duplicate PairKey: {key.pair_id}")
        pairs[key] = metrics
    _require_exact_pair_grid(pairs, expected_pairs)
    identity = CalibrationIdentity(
        model_size=model_size,
        detector_artifact_hash=sha256_file(base_detector_pth),
        precision=precision,
        quantization_profile_hash=None,
        input_resolution=input_resolution,
    )
    return QualityTable(
        schema_version=CALIBRATION_TABLE_SCHEMA_VERSION,
        identity=identity,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        dataset_protocol_hash=sha256_canonical_payload(dataset_protocol),
        postprocess_hash=sha256_canonical_payload(postprocess),
        num_images=num_images,
        pairs=pairs,
        # save_quality_table replaces this construction marker with the canonical hash.
        table_hash="unsealed",
    )


def _configure_eval_args(
    wrapper,
    dataset_file: str,
    dataset_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
):
    model_args = wrapper.model.args
    model_args.dataset_file = dataset_file
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.device = str(device)
    model_args.batch_size = int(args.batch_size)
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
        batch_size=int(model_args.batch_size),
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
    execution: DecoderExecution,
    label: str,
    num_images: int,
) -> tuple[dict[str, Any], Any]:
    """Run one full validation pass for one explicit detector pair."""

    from rfdetr.datasets.coco_eval import CocoEvaluator

    model.eval()
    if model_args.fp16_eval:
        model.half()
    coco_evaluator = CocoEvaluator(base_ds, ("bbox",), model_args.eval_max_dets)
    all_predictions: dict[int, dict[str, torch.Tensor]] = {}
    processed_images = 0
    started_at = time.monotonic()
    total_batches = len(data_loader)
    reporter = BatchProgressReporter(label, print_freq=int(model_args.print_freq), device=device)
    reporter.start_epoch(1, 1, total_batches)

    for batch_index, (samples, targets) in enumerate(data_loader, start=1):
        batch_started_at, data_time = reporter.begin_batch()
        samples = samples.to(device)
        batch_size = int(samples.tensors.shape[0])
        if batch_size < 1 or len(targets) != batch_size:
            raise ValueError(
                f"formal quality calibration batch mismatch: tensors={batch_size}, targets={len(targets)}"
            )
        if model_args.fp16_eval:
            samples.tensors = samples.tensors.half()
        with autocast(**get_autocast_args(model_args)):
            outputs = model(samples, decoder_execution=execution)
        if model_args.fp16_eval:
            outputs = _float_model_outputs(outputs)
        orig_target_sizes = torch.stack([target["orig_size"] for target in targets], dim=0).to(device)
        results = postprocess(outputs, orig_target_sizes)
        all_predictions.update(
            {
                target["image_id"].item(): {
                    key: value.detach().cpu() if torch.is_tensor(value) else value
                    for key, value in output.items()
                }
                for target, output in zip(targets, results)
            }
        )
        processed_images += len(targets)
        reporter.finish_batch(
            step=batch_index,
            started_at=batch_started_at,
            data_time=data_time,
            dynamic={"depth": execution.depth, "queries": execution.query},
            extra={"phase": "quality-calibration", "images": f"{processed_images}/{num_images}"},
        )

    if processed_images != num_images:
        raise ValueError(
            f"evaluation image count mismatch: expected {num_images}, got {processed_images}"
        )
    coco_evaluator.update(all_predictions)
    coco_evaluator.synchronize_between_processes()
    coco_evaluator.accumulate()
    coco_evaluator.summarize()
    stats = {"coco_eval_bbox": coco_evaluator.coco_eval["bbox"].stats.tolist()}
    metrics = _extract_coco_bbox_stats(stats)
    reporter.log_summary(
        f"Quality calibration {label} summary",
        {
            "images": processed_images,
            "AP": f"{metrics['ap']:.4f}",
            "AP50": f"{metrics['ap50']:.4f}",
            "AP75": f"{metrics['ap75']:.4f}",
            "elapsed": f"{time.monotonic() - started_at:.1f}s",
        },
    )
    return stats, coco_evaluator


class _StatusHeartbeat:
    def __init__(self, label: str, interval_sec: float) -> None:
        self.label = label
        self.interval_sec = float(interval_sec)
        self.started_at = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        self.started_at = time.monotonic()
        if self.interval_sec <= 0:
            return self

        def emit() -> None:
            while not self._stop.wait(self.interval_sec):
                print(
                    f"[status] {self.label} running elapsed={time.monotonic() - self.started_at:.1f}s",
                    flush=True,
                )

        self._thread = threading.Thread(target=emit, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        state = "failed" if exc_type is not None else "done"
        print(
            f"[status] {self.label} {state} elapsed={time.monotonic() - self.started_at:.1f}s",
            flush=True,
        )


def run_quality_calibration(args: argparse.Namespace) -> dict[str, Any]:
    """遍历全部候选 ``(D,Q)``，在服务器评估协议下生成精度工件。

    此处故意不测设备延迟，以保持质量标定与设备部署标定的职责边界清晰。
    """
    if isinstance(args.batch_size, bool) or int(args.batch_size) < 1:
        raise ValueError(
            f"formal quality calibration requires a positive integer batch_size, got {args.batch_size}"
        )
    if not args.square_resize_div_64 and int(args.batch_size) > 1:
        raise ValueError(
            "batched quality calibration requires square_resize_div_64=True to avoid variable-size padding"
        )
    dataset_dir = _resolve_path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset not found: {dataset_dir}")
    base_detector = _resolve_path(args.base_detector_pth)
    sha256_file(base_detector)
    backbone_modules = (
        _resolve_path(args.backbone_modules_pth)
        if args.backbone_modules_pth is not None
        else None
    )
    detector_artifact = detector_identity_path(base_detector, backbone_modules)
    sha256_file(detector_artifact)
    output_csv = _resolve_path(args.output_csv)
    output_table = _resolve_path(args.output_table)
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if not args.resume:
        _ensure_can_write(output_csv, args.overwrite)
    _ensure_can_write(output_table, args.overwrite)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    dataset_file = _detect_dataset_file(dataset_dir, args.dataset_file)
    if dataset_file != "coco":
        raise ValueError(
            "formal quality calibration requires COCO val2017, "
            f"got dataset_file={dataset_file!r}"
        )
    num_classes = _resolve_num_classes(dataset_file)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=str(base_detector),
        device=str(device),
        dec_layers=args.dec_layers,
    )
    backbone_report = None
    if backbone_modules is not None:
        backbone_report = load_dynamic_backbone_modules(
            wrapper,
            backbone_modules,
            base_detector_pth=base_detector,
            expected_model_size=args.model_size,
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
    data_loader, base_ds, num_images = _build_quality_loader(model_args, wrapper.model.resolution)
    if num_images != 5000:
        raise ValueError(f"expected full COCO val2017 with 5000 images, got {num_images}")
    _, postprocess = build_criterion_and_postprocessors(model_args)
    model = wrapper.model.model.to(device).eval()

    expected_pairs = tuple(
        PairKey(depth, query)
        for depth in args.depth_candidates
        for query in query_candidates
    )
    fieldnames = [
        "model_size",
        "precision",
        "depth",
        "query",
        "pair_id",
        *COCO_BBOX_STAT_NAMES,
        "num_images",
        "eval_scope",
    ]
    rows_by_pair: dict[PairKey, dict[str, Any]] = {}
    if args.resume and output_csv.exists():
        with output_csv.open("r", encoding="utf-8", newline="") as existing:
            reader = csv.DictReader(existing)
            if reader.fieldnames != fieldnames:
                raise ValueError("resume quality CSV fields do not match the current protocol")
            for raw in reader:
                row = {
                    **raw,
                    "depth": int(raw["depth"]),
                    "query": int(raw["query"]),
                    "num_images": int(raw["num_images"]),
                    **{
                        name: float(raw[name])
                        for name in COCO_BBOX_STAT_NAMES
                    },
                }
                pair = PairKey(row["depth"], row["query"])
                if pair in rows_by_pair:
                    raise ValueError(f"resume quality CSV contains duplicate {pair.pair_id}")
                if row["model_size"] != args.model_size:
                    raise ValueError("resume quality CSV model_size does not match")
                if row["precision"] != ("fp16" if args.fp16_eval else "fp32"):
                    raise ValueError("resume quality CSV precision does not match")
                if row["num_images"] != num_images or row["eval_scope"] != "full_val":
                    raise ValueError("resume quality CSV evaluation protocol does not match")
                rows_by_pair[pair] = row
        unexpected = set(rows_by_pair) - set(expected_pairs)
        if unexpected:
            raise ValueError(
                "resume quality CSV contains pairs outside the requested grid: "
                f"{[pair.pair_id for pair in sorted(unexpected)[:10]]}"
            )
        print(
            f"[resume] completed_pairs={len(rows_by_pair)}/{len(expected_pairs)}",
            flush=True,
        )

    output_mode = "a" if args.resume and output_csv.exists() else "w"
    with output_csv.open(output_mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if output_mode == "w":
            writer.writeheader()
        for index, pair in enumerate(expected_pairs, start=1):
            if pair in rows_by_pair:
                continue
            label = f"model={args.model_size} pair={pair.pair_id} point={index}/{len(expected_pairs)}"
            print(f"[start] {label}", flush=True)
            execution = DecoderExecution(depth=pair.depth, query=pair.query)
            with _StatusHeartbeat(label, args.status_interval_sec):
                stats, _ = _evaluate_quality(
                    model=model,
                    postprocess=postprocess,
                    data_loader=data_loader,
                    base_ds=base_ds,
                    device=device,
                    model_args=model_args,
                    execution=execution,
                    label=label,
                    num_images=num_images,
                )
            metrics = _extract_coco_bbox_stats(stats)
            row = {
                "model_size": args.model_size,
                "precision": "fp16" if args.fp16_eval else "fp32",
                "depth": pair.depth,
                "query": pair.query,
                "pair_id": pair.pair_id,
                **metrics,
                "num_images": num_images,
                "eval_scope": "full_val",
            }
            rows_by_pair[pair] = row
            writer.writerow(row)
            handle.flush()

    dataset_protocol = {
        "dataset_file": dataset_file,
        "dataset_split": "val2017",
        "batch_size": int(args.batch_size),
        "num_images": num_images,
        "sampler": "sequential",
        "criterion_enabled": False,
        "inference_mode": True,
    }
    postprocess_config = {
        "implementation": "rfdetr.models.PostProcess",
        "eval_max_dets": int(args.eval_max_dets),
        "num_select": int(getattr(model_args, "num_select", max_queries)),
    }
    table = build_quality_table(
        model_size=args.model_size,
        base_detector_pth=detector_artifact,
        precision="fp16" if args.fp16_eval else "fp32",
        input_resolution=int(wrapper.model.resolution),
        dataset_name="coco",
        dataset_split="val2017",
        dataset_protocol=dataset_protocol,
        postprocess=postprocess_config,
        num_images=num_images,
        rows=[rows_by_pair[pair] for pair in expected_pairs],
        expected_pairs=expected_pairs,
    )
    saved = save_quality_table(table, output_table)
    sealed = load_quality_table(saved)
    report = {
        "output_csv": str(output_csv),
        "output_table": str(saved),
        "table_hash": sealed.table_hash,
        "detector_artifact_hash": sealed.identity.detector_artifact_hash,
        "base_detector_pth": str(base_detector),
        "backbone_modules_pth": (
            str(backbone_report.artifact_path) if backbone_report is not None else None
        ),
        "precision": sealed.identity.precision,
        "pair_count": len(sealed.pairs),
        "num_images": sealed.num_images,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def _parse_positive_batch_size(value: str) -> int:
    try:
        batch_size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("batch size must be an integer") from error
    if batch_size < 1:
        raise argparse.ArgumentTypeError("batch size must be a positive integer")
    return batch_size


def build_parser() -> argparse.ArgumentParser:
    """构建服务器精度扫描入口的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Calibrate RF-DETR fixed-pair quality on full COCO val2017."
    )
    parser.add_argument("--model-size", type=str, default="medium")
    parser.add_argument("--base-detector-pth", type=str, required=True)
    parser.add_argument("--backbone-modules-pth", type=str, default=None)
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--dataset-file", type=str, default="coco")
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=[1, 2, 3, 4])
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-grid-start", type=int, default=None)
    parser.add_argument("--query-grid-end", type=int, default=None)
    parser.add_argument("--query-grid-stride", type=int, default=1)
    parser.add_argument("--dec-layers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=_parse_positive_batch_size, default=1)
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
    parser.add_argument("--output-table", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行精度标定命令并输出可供多设备复用的质量表。"""
    args = build_parser().parse_args(argv)
    run_quality_calibration(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
