"""按一次性设置中的稀疏 Pair 测量本机或目标设备的 FP32 前向延迟。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import torch

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.catalog.serialization import load_latency_table, save_latency_table
from RLUpdate.sparse_pair_test_settings import load_sparse_pair_test_settings, require_mapping
from RLUpdate.src.calibrate import (
    FORMAL_TIMING_SCOPE,
    _build_data_loader,
    _build_model,
    build_device_fingerprint,
    build_latency_table,
    measure_pair_latency,
)
from RLUpdate.src.modeling import get_model_spec
from rfdetr.models.decoder_execution import DecoderExecution


DEFAULT_PRINT_FREQUENCY = 100
LATENCY_TABLE_FILENAME = "sparse_pair_latency_table.json"
RUN_REPORT_FILENAME = "run_report.json"


def _require_cuda(device_name: str) -> torch.device:
    requested = torch.device(device_name)
    if requested.type != "cuda":
        raise ValueError("sparse Pair latency testing requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return requested


def _prepare_output_directory(path: str | Path, *, overwrite: bool) -> Path:
    output = Path(path).expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {output}; pass --overwrite to reuse it")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _run_sparse_latency_test(
    settings_path: Path,
    settings: Mapping[str, object],
    pairs: tuple[PairKey, ...],
    *,
    output_dir: Path,
    device: torch.device,
    warmup: int,
    measure: int,
    num_workers: int,
    print_freq: int,
) -> dict[str, object]:
    """顺序测量设置中的 Pair，避免网格扩展破坏动作空间的候选边界。"""

    detector_info = require_mapping(settings["detector"], "settings.detector")
    dataset_info = require_mapping(settings["dataset"], "settings.dataset")
    detector_path = Path(str(detector_info["path"])).expanduser().resolve()
    dataset_dir = Path(str(dataset_info["path"])).expanduser().resolve()
    model_size = str(detector_info["model_size"])
    model_config = get_model_spec(model_size).config_cls()()
    model = _build_model(model_size, str(detector_path), str(device)).to(device).float().eval()
    loader = _build_data_loader(
        str(dataset_dir),
        int(num_workers),
        int(model_config.resolution),
        model_size=model_size,
    )
    pair_metrics = {}
    for index, pair in enumerate(pairs, start=1):
        print(
            f"[latency][start] pair={pair.pair_id} point={index}/{len(pairs)} "
            f"warmup={warmup} measure={measure}",
            flush=True,
        )
        metrics = measure_pair_latency(
            model,
            loader,
            device,
            DecoderExecution(depth=pair.depth, query=pair.query),
            warmup=int(warmup),
            measure=int(measure),
            fp16_eval=False,
            print_freq=int(print_freq),
        )
        pair_metrics[pair] = metrics
        print(
            f"[latency][done] pair={pair.pair_id} point={index}/{len(pairs)} "
            f"p50={metrics.latency_p50_ms:.3f}ms p95={metrics.latency_p95_ms:.3f}ms "
            f"fps={metrics.fps:.2f}",
            flush=True,
        )
    table = build_latency_table(
        model_size=model_size,
        base_detector_pth=detector_path,
        precision="fp32",
        input_resolution=int(model_config.resolution),
        device_fingerprint=build_device_fingerprint(device),
        runtime_name="pytorch",
        runtime_version=str(torch.__version__),
        batch_size=1,
        warmup_iters=int(warmup),
        measure_iters=int(measure),
        timing_scope=FORMAL_TIMING_SCOPE,
        pair_metrics=pair_metrics,
        expected_pairs=pairs,
    )
    saved_table = save_latency_table(table, output_dir / LATENCY_TABLE_FILENAME)
    sealed_table = load_latency_table(saved_table)
    report = {
        "status": "completed",
        "settings": str(settings_path),
        "settings_sha256": sha256_file(settings_path),
        "pair_count": len(pairs),
        "pairs": [pair.pair_id for pair in pairs],
        "output_latency_table": str(saved_table),
        "latency_table_sha256": sealed_table.table_hash,
        "device_fingerprint": sealed_table.device_fingerprint,
        "precision": sealed_table.identity.precision,
        "batch_size": sealed_table.batch_size,
        "warmup_iters": sealed_table.warmup_iters,
        "measure_iters": sealed_table.measure_iters,
    }
    (output_dir / RUN_REPORT_FILENAME).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run sparse external action-space Pair latency testing.")
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--measure", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--print-freq", type=int, default=DEFAULT_PRINT_FREQUENCY)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup < 0 or args.measure < 1 or args.num_workers < 0 or args.print_freq < 1:
        raise ValueError("warmup, measure and print-freq must be positive; num-workers must be nonnegative")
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
    output_dir = _prepare_output_directory(args.output_dir, overwrite=args.overwrite)
    report = _run_sparse_latency_test(
        settings_path,
        settings,
        pairs,
        output_dir=output_dir,
        device=_require_cuda(args.device),
        warmup=args.warmup,
        measure=args.measure,
        num_workers=args.num_workers,
        print_freq=args.print_freq,
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
