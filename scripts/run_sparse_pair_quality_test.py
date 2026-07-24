"""按一次性外部动作空间设置，对稀疏 ``(D,Q)`` Pair 做 COCO 质量测试。

该入口只消费 ``external_action_space_sparse_pair_test`` 设置中的显式 Pair。它不构建
ActionCatalog、不训练 Router，也不测量部署延迟；因此外部动作空间的筛选结果不会被
当前四 tier 机制或笛卡尔积网格悄悄改写。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.catalog.serialization import load_quality_table, save_quality_table
from RLUpdate.sparse_pair_test_settings import (
    load_sparse_pair_test_settings,
    require_mapping as _require_mapping,
)
from RLUpdate.sparse_pair_reporting import format_pair_completion_line
from RLUpdate.src import calibrate_quality as quality


def _require_cuda_or_explicit_cpu(device_name: str, *, allow_cpu: bool) -> torch.device:
    """阻止在无意的 CPU 环境执行数十次完整 COCO 验证。"""

    requested = torch.device(device_name)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; run --dry-run or use a CUDA environment")
    if requested.type == "cpu" and not allow_cpu:
        raise RuntimeError("full COCO Pair testing on CPU requires explicit --allow-cpu")
    return requested


def _prepare_output_directory(path: str | Path, *, overwrite: bool) -> Path:
    """创建结果目录，默认拒绝覆盖已有实验结果。"""

    output = Path(path).expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {output}; pass --overwrite to reuse it")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _run_full_coco_quality_test(
    settings_path: Path,
    settings: Mapping[str, object],
    pairs: tuple[PairKey, ...],
    *,
    output_dir: Path,
    device: torch.device,
    num_workers: int,
    print_freq: int,
    status_interval_sec: float,
) -> dict[str, object]:
    """用一个加载后的检测器依次评估设置里的每个稀疏 Pair。"""

    detector_info = _require_mapping(settings["detector"], "settings.detector")
    dataset_info = _require_mapping(settings["dataset"], "settings.dataset")
    model_size = str(detector_info["model_size"])
    detector_path = Path(str(detector_info["path"])).expanduser().resolve()
    dataset_dir = Path(str(dataset_info["path"])).expanduser().resolve()
    dataset_file = quality._detect_dataset_file(dataset_dir, "coco")
    if dataset_file != "coco":
        raise ValueError(f"expected COCO dataset, got {dataset_file!r}")
    wrapper = quality.build_model_wrapper(
        model_size,
        num_classes=quality._resolve_num_classes(dataset_file),
        pretrain_weights=str(detector_path),
        device=str(device),
    )
    quality_args = argparse.Namespace(
        num_workers=int(num_workers),
        square_resize_div_64=True,
        eval_max_dets=100,
        fp16_eval=False,
        print_freq=int(print_freq),
        progress_bar=False,
    )
    model_args = quality._configure_eval_args(wrapper, dataset_file, dataset_dir, device, quality_args)
    data_loader, base_ds, num_images = quality._build_quality_loader(model_args, wrapper.model.resolution)
    if num_images != int(dataset_info["expected_images"]):
        raise ValueError(
            f"expected {dataset_info['expected_images']} COCO validation images, got {num_images}"
        )
    _, postprocess = quality.build_criterion_and_postprocessors(model_args)
    model = wrapper.model.model.to(device).float().eval()
    configured_query_count = int(wrapper.model.args.num_queries)
    csv_path = output_dir / "sparse_pair_quality.csv"
    quality_table_path = output_dir / "sparse_pair_quality_table.json"
    fieldnames = [
        "model_size",
        "precision",
        "depth",
        "query",
        "pair_id",
        *quality.COCO_BBOX_STAT_NAMES,
        "num_images",
        "eval_scope",
        "source_profiles",
    ]
    pair_profiles = {
        str(item["pair_id"]): ";".join(str(value) for value in item["profiles"])
        for item in settings["pairs"]  # type: ignore[index]
    }
    rows: list[dict[str, object]] = []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, pair in enumerate(pairs, start=1):
            label = f"external-action-space pair={pair.pair_id} point={index}/{len(pairs)}"
            print(f"[start] {label}", flush=True)
            pair_started_at = time.monotonic()
            with quality._StatusHeartbeat(label, status_interval_sec):
                stats, _ = quality._evaluate_quality(
                    model=model,
                    postprocess=postprocess,
                    data_loader=data_loader,
                    base_ds=base_ds,
                    device=device,
                    model_args=model_args,
                    execution=quality.DecoderExecution(depth=pair.depth, query=pair.query),
                    label=label,
                    num_images=num_images,
                )
            row: dict[str, object] = {
                "model_size": model_size,
                "precision": "fp32",
                "depth": pair.depth,
                "query": pair.query,
                "pair_id": pair.pair_id,
                **quality._extract_coco_bbox_stats(stats),
                "num_images": num_images,
                "eval_scope": "full_val_sparse_external_action_space",
                "source_profiles": pair_profiles[pair.pair_id],
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            print(
                format_pair_completion_line(
                    pair_id=pair.pair_id,
                    completed_pairs=index,
                    total_pairs=len(pairs),
                    ap=float(row["ap"]),
                    ap50=float(row["ap50"]),
                    ap75=float(row["ap75"]),
                    pair_elapsed_sec=time.monotonic() - pair_started_at,
                    source_profiles=str(row["source_profiles"]),
                ),
                flush=True,
            )
    table = quality.build_quality_table(
        model_size=model_size,
        base_detector_pth=detector_path,
        precision="fp32",
        input_resolution=int(wrapper.model.resolution),
        dataset_name="coco",
        dataset_split="val2017",
        dataset_protocol={
            "dataset_file": "coco",
            "dataset_split": "val2017",
            "batch_size": 1,
            "num_images": num_images,
            "sampler": "sequential",
            "criterion_enabled": False,
            "inference_mode": True,
            "pair_selection": "external_action_space_sparse",
        },
        postprocess={
            "implementation": "rfdetr.models.PostProcess",
            "eval_max_dets": int(model_args.eval_max_dets),
            "num_select": int(getattr(model_args, "num_select", configured_query_count)),
        },
        num_images=num_images,
        rows=rows,
        expected_pairs=pairs,
    )
    saved_table = save_quality_table(table, quality_table_path)
    sealed_table = load_quality_table(saved_table)
    report = {
        "status": "completed",
        "settings": str(settings_path),
        "settings_sha256": sha256_file(settings_path),
        "pair_count": len(pairs),
        "pairs": [pair.pair_id for pair in pairs],
        "output_csv": str(csv_path),
        "output_quality_table": str(saved_table),
        "quality_table_sha256": sealed_table.table_hash,
    }
    report_path = output_dir / "run_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    """声明一次性设置、正式结果目录与明确的执行环境。"""

    parser = argparse.ArgumentParser(description="Run sparse external action-space Pair quality testing.")
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--status-interval-sec", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行或预检外部稀疏 Pair 质量测试。"""

    args = build_parser().parse_args(argv)
    settings_path, settings, pairs = load_sparse_pair_test_settings(args.settings)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "planned",
                    "settings": str(settings_path),
                    "pair_count": len(pairs),
                    "pairs": [pair.pair_id for pair in pairs],
                },
                ensure_ascii=False,
            )
        )
        return 0
    device = _require_cuda_or_explicit_cpu(args.device, allow_cpu=args.allow_cpu)
    output_dir = _prepare_output_directory(args.output_dir, overwrite=args.overwrite)
    report = _run_full_coco_quality_test(
        settings_path,
        settings,
        pairs,
        output_dir=output_dir,
        device=device,
        num_workers=args.num_workers,
        print_freq=args.print_freq,
        status_interval_sec=args.status_interval_sec,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
