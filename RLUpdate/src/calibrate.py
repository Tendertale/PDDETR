"""Target-device latency calibration for fixed RF-DETR decoder pairs.

This command measures detector forward time only.  It intentionally does not
construct a policy, PPO agent, or shadow controller because an ActionCatalog
must describe the cost of one concrete `(D,Q)` detector execution.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from RLUpdate.catalog.models import (
    CALIBRATION_TABLE_SCHEMA_VERSION,
    CalibrationIdentity,
    LatencyMetrics,
    LatencyTable,
    PairKey,
)
from RLUpdate.catalog.provenance import (
    device_fingerprint_from_components,
    sha256_file,
)
from RLUpdate.catalog.serialization import load_latency_table, save_latency_table
from RLUpdate.progress_reporting import BatchProgressReporter
from RLUpdate.src.trained_modules import (
    detector_identity_path,
    load_dynamic_backbone_modules,
)
from rfdetr.models.decoder_execution import DecoderExecution


FORMAL_TIMING_SCOPE = "model_forward"


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("Expected at least one integer")
    try:
        return [int(item) for item in items]
    except ValueError as error:
        raise argparse.ArgumentTypeError("candidate lists must contain integers") from error


def _parse_batch_size_one(value: str) -> int:
    try:
        batch_size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("batch size must be an integer") from error
    if batch_size != 1:
        raise argparse.ArgumentTypeError("formal latency calibration requires batch_size=1")
    return batch_size


def _require_exact_pair_grid(
    pair_values: Mapping[PairKey, object], expected_pairs: Iterable[PairKey]
) -> None:
    expected = tuple(expected_pairs)
    if not expected:
        raise ValueError("expected Pair grid must not be empty")
    if len(set(expected)) != len(expected):
        raise ValueError("expected Pair grid contains duplicate PairKey values")
    if any(not isinstance(pair, PairKey) for pair in expected):
        raise ValueError("expected Pair grid must contain PairKey values")
    actual_keys = set(pair_values)
    expected_keys = set(expected)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise ValueError(
            "Pair grid is incomplete: "
            f"missing={[pair.pair_id for pair in missing]}, "
            f"unexpected={[pair.pair_id for pair in unexpected]}"
        )


def summarize_latency_samples(samples_ms: Sequence[float]) -> LatencyMetrics:
    """汇总单个 Pair 的延迟样本，生成可比较的 P50、P95 与 FPS 指标。

    统计在保留全部预热与同步规则之后才执行，避免将主机端排队时间或偶发尖峰
    错当作模型的设备端推理成本。
    """

    if not samples_ms:
        raise ValueError("latency samples must not be empty")
    values = [float(value) for value in samples_ms]
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("latency samples must be finite positive values")
    tensor = torch.tensor(values, dtype=torch.float64)
    mean = float(tensor.mean().item())
    p50 = float(torch.quantile(tensor, 0.50).item())
    p95 = float(torch.quantile(tensor, 0.95).item())
    return LatencyMetrics(
        eval_latency_ms=p50,
        latency_mean_ms=mean,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        fps=1000.0 / p50,
    )


def build_latency_table(
    *,
    model_size: str,
    base_detector_pth: str | Path,
    precision: str,
    input_resolution: int,
    device_fingerprint: str,
    runtime_name: str,
    runtime_version: str,
    batch_size: int,
    warmup_iters: int,
    measure_iters: int,
    timing_scope: str,
    pair_metrics: Mapping[PairKey, LatencyMetrics],
    expected_pairs: Iterable[PairKey],
) -> LatencyTable:
    """在所有请求 Pair 均完成后，构造封闭的设备延迟标定表。

    表格不允许缺失 Pair：Catalog 只能在精度与延迟都来自同一候选全集时生成，
    否则 Pareto 筛选会把“未测量”错误解释为“更快”。
    """

    if batch_size != 1:
        raise ValueError(f"formal latency calibration requires batch_size=1, got {batch_size}")
    _require_exact_pair_grid(pair_metrics, expected_pairs)
    identity = CalibrationIdentity(
        model_size=model_size,
        detector_artifact_hash=sha256_file(base_detector_pth),
        precision=precision,
        quantization_profile_hash=None,
        input_resolution=input_resolution,
    )
    return LatencyTable(
        schema_version=CALIBRATION_TABLE_SCHEMA_VERSION,
        identity=identity,
        device_fingerprint=device_fingerprint,
        runtime_name=runtime_name,
        runtime_version=runtime_version,
        batch_size=batch_size,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        timing_scope=timing_scope,
        pairs=dict(pair_metrics),
        # save_latency_table replaces this construction marker with the canonical hash.
        table_hash="unsealed",
    )


def build_device_fingerprint(
    device: torch.device,
    *,
    runtime_name: str = "pytorch",
    runtime_version: str | None = None,
) -> str:
    """生成可复现实验环境的设备指纹，同时避免写入主机名和用户名。

    指纹用于阻止不同硬件的延迟数据被静默混用；它只记录影响推理表现的软硬件
    属性，而不是可识别个人或机器的信息。
    """

    runtime_version = runtime_version or str(torch.__version__)
    if device.type == "cuda" and torch.cuda.is_available():
        index = torch.cuda.current_device() if device.index is None else device.index
        device_name = torch.cuda.get_device_name(index)
        capability = tuple(int(item) for item in torch.cuda.get_device_capability(index))
        cuda_runtime = torch.version.cuda
    else:
        device_name = "cpu"
        capability = None
        cuda_runtime = None
    return device_fingerprint_from_components(
        device_name=device_name,
        cuda_capability=capability,
        cuda_runtime=cuda_runtime,
        operating_system=f"{platform.system()} {platform.release()}",
        processor_architecture=platform.machine() or "unknown",
        runtime_name=runtime_name,
        runtime_version=runtime_version,
    )


def _build_model(
    model_size: str,
    base_detector_pth: str,
    device: str,
    *,
    num_classes: int = 90,
    dec_layers: int | None = None,
    backbone_modules_pth: str | None = None,
) -> nn.Module:
    from RLUpdate.src.modeling import build_model_wrapper

    wrapper_kwargs: dict[str, Any] = {
        "num_classes": num_classes,
        "pretrain_weights": base_detector_pth,
        "device": device,
    }
    if dec_layers is not None:
        wrapper_kwargs["dec_layers"] = dec_layers
    wrapper = build_model_wrapper(model_size, **wrapper_kwargs)
    if backbone_modules_pth is not None:
        load_dynamic_backbone_modules(
            wrapper,
            backbone_modules_pth,
            base_detector_pth=base_detector_pth,
            expected_model_size=model_size,
        )
    return wrapper.model.model


def _build_data_loader(
    dataset_dir: str,
    num_workers: int,
    resolution: int,
    *,
    model_size: str,
) -> DataLoader:
    from rfdetr.datasets import build_dataset
    from rfdetr.main import populate_args
    from rfdetr.util import misc as utils
    from RLUpdate.src.modeling import get_model_spec

    model_cfg = get_model_spec(model_size).config_cls()()
    model_args = populate_args(
        device="cpu",
        patch_size=int(model_cfg.patch_size),
        num_windows=int(model_cfg.num_windows),
        resolution=int(model_cfg.resolution),
        dec_layers=int(model_cfg.dec_layers),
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
    model_args.batch_size = 1
    model_args.num_workers = num_workers
    model_args.square_resize_div_64 = True
    dataset = build_dataset(image_set="val", args=model_args, resolution=resolution)
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=SequentialSampler(dataset),
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=num_workers,
    )


@torch.inference_mode()
def measure_pair_latency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    execution: DecoderExecution,
    *,
    warmup: int = 200,
    measure: int = 500,
    fp16_eval: bool = False,
    print_freq: int = 10,
) -> LatencyMetrics:
    """测量一个固定 ``(D,Q)`` Pair 的纯检测器前向延迟。

    计时边界严格限定在模型前向调用前后，路由、数据加载和后处理不参与测量，
    因为它们不应改变不同 Pair 在目标设备上的相对排序。
    """

    if warmup < 0 or measure < 1:
        raise ValueError("warmup must be nonnegative and measure must be positive")
    max_depth = int(getattr(getattr(model, "transformer", None), "dec_layers", 0))
    max_query = int(getattr(model, "num_queries", 0))
    execution.validate(max_depth=max_depth, max_query=max_query, batch_size=1)
    model.eval()
    latencies: list[float] = []
    iterator = iter(loader)
    reporter = BatchProgressReporter(
        f"Latency {execution.depth}x{execution.query}", print_freq=print_freq, device=device
    )
    reporter.start_epoch(1, 1, warmup + measure)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for index in range(warmup + measure):
        batch_started_at, data_time = reporter.begin_batch()
        try:
            samples, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            samples, _ = next(iterator)
        samples = samples.to(device)
        if int(samples.tensors.shape[0]) != 1:
            raise ValueError(
                f"formal latency calibration requires batch_size=1, got {samples.tensors.shape[0]}"
            )
        if fp16_eval:
            samples.tensors = samples.tensors.half()
        synchronize()
        started_at = time.perf_counter()
        _ = model(samples, decoder_execution=execution)
        synchronize()
        forward_ms = (time.perf_counter() - started_at) * 1000.0
        if index >= warmup:
            latencies.append(forward_ms)
        reporter.finish_batch(
            step=index + 1,
            started_at=batch_started_at,
            data_time=data_time,
            dynamic={"depth": execution.depth, "queries": execution.query},
            extra={"phase": "measure" if index >= warmup else "warmup", "forward_ms": f"{forward_ms:.3f}"},
        )
    metrics = summarize_latency_samples(latencies)
    reporter.log_summary(
        f"Latency {execution.depth}x{execution.query} summary",
        {
            "warmup iterations": warmup,
            "measure iterations": measure,
            "P50": f"{metrics.latency_p50_ms:.3f} ms",
            "P95": f"{metrics.latency_p95_ms:.3f} ms",
            "FPS": f"{metrics.fps:.2f}",
        },
    )
    return metrics


def measure_router_overhead_ms(
    controller: nn.Module,
    features: torch.Tensor,
    *,
    complexity_input: torch.Tensor | None = None,
    complexity_spatial_shapes: torch.Tensor | None = None,
    device: torch.device,
    warmup: int = 50,
    measure: int = 200,
) -> LatencyMetrics:
    """测量 ``TierPairController.get_action`` 一次确定性路由的墙钟开销。

    与 ``measure_pair_latency`` 保持同一同步与计时口径，使得到的开销可作为
    ``routing_overhead_ms`` 直接并入 Pair 奖励的有效延迟。
    """
    if warmup < 0 or measure < 1:
        raise ValueError("warmup must be nonnegative and measure must be positive")
    controller.eval()

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    latencies: list[float] = []
    with torch.no_grad():
        for index in range(warmup + measure):
            synchronize()
            started_at = time.perf_counter()
            controller.get_action(
                features,
                deterministic=True,
                complexity_input=complexity_input,
                complexity_spatial_shapes=complexity_spatial_shapes,
            )
            synchronize()
            if index >= warmup:
                latencies.append((time.perf_counter() - started_at) * 1000.0)
    return summarize_latency_samples(latencies)


def _ensure_output_path(output: Path, overwrite: bool) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")


def run_calibration(
    *,
    model_size: str = "base",
    base_detector_pth: str,
    backbone_modules_pth: str | None = None,
    dataset_dir: str,
    output_table: str,
    depth_candidates: list[int] | None = None,
    query_candidates: list[int] | None = None,
    warmup: int = 200,
    measure: int = 500,
    device_str: str = "cuda",
    num_workers: int = 4,
    dec_layers: int | None = None,
    fp16_eval: bool = False,
    batch_size: int = 1,
    overwrite: bool = False,
    print_freq: int = 10,
) -> dict[str, Any]:
    """执行目标设备的完整 Pair 延迟标定并持久化严格工件。

    该函数只负责部署侧设备测量；服务器精度标定由 ``calibrate_quality.py`` 独立
    完成，二者通过候选集合哈希在 Catalog 构建阶段安全连接。
    """
    if batch_size != 1:
        raise ValueError(f"formal latency calibration requires batch_size=1, got {batch_size}")
    base_detector = _resolve_path(base_detector_pth)
    # Hashing also verifies that the formal detector artifact is present before
    # a long target-device sweep starts.
    sha256_file(base_detector)
    backbone_modules = (
        _resolve_path(backbone_modules_pth)
        if backbone_modules_pth is not None
        else None
    )
    detector_artifact = detector_identity_path(base_detector, backbone_modules)
    sha256_file(detector_artifact)
    output = _resolve_path(output_table)
    _ensure_output_path(output, overwrite)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    from RLUpdate.src.modeling import get_model_spec

    model_cfg = get_model_spec(model_size).config_cls()()
    model = _build_model(
        model_size,
        str(base_detector),
        str(device),
        dec_layers=dec_layers,
        backbone_modules_pth=(
            str(backbone_modules) if backbone_modules is not None else None
        ),
    ).to(device)
    model.eval()
    if fp16_eval:
        model.half()
    model_dec_layers = int(getattr(model.transformer, "dec_layers", model_cfg.dec_layers))
    model_queries = int(getattr(model, "num_queries", model_cfg.num_queries))
    depths = depth_candidates or list(range(1, model_dec_layers + 1))
    queries = query_candidates or [128, 192, 256, model_queries]
    expected_pairs = tuple(PairKey(depth, query) for depth in depths for query in queries)
    loader = _build_data_loader(
        dataset_dir,
        num_workers,
        int(model_cfg.resolution),
        model_size=model_size,
    )

    pair_metrics: dict[PairKey, LatencyMetrics] = {}
    for pair in expected_pairs:
        print(f"[latency] pair={pair.pair_id} warmup={warmup} measure={measure}", flush=True)
        pair_metrics[pair] = measure_pair_latency(
            model,
            loader,
            device,
            DecoderExecution(depth=pair.depth, query=pair.query),
            warmup=warmup,
            measure=measure,
            fp16_eval=fp16_eval,
            print_freq=print_freq,
        )

    table = build_latency_table(
        model_size=model_size,
        base_detector_pth=detector_artifact,
        precision="fp16" if fp16_eval else "fp32",
        input_resolution=int(model_cfg.resolution),
        device_fingerprint=build_device_fingerprint(device),
        runtime_name="pytorch",
        runtime_version=str(torch.__version__),
        batch_size=batch_size,
        warmup_iters=warmup,
        measure_iters=measure,
        timing_scope=FORMAL_TIMING_SCOPE,
        pair_metrics=pair_metrics,
        expected_pairs=expected_pairs,
    )
    saved = save_latency_table(table, output)
    sealed = load_latency_table(saved)
    report = {
        "output_table": str(saved),
        "table_hash": sealed.table_hash,
        "model_size": sealed.identity.model_size,
        "base_detector_pth": str(base_detector),
        "backbone_modules_pth": (
            str(backbone_modules) if backbone_modules is not None else None
        ),
        "precision": sealed.identity.precision,
        "device_fingerprint": sealed.device_fingerprint,
        "batch_size": sealed.batch_size,
        "timing_scope": sealed.timing_scope,
        "pair_count": len(sealed.pairs),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    """构建设备延迟标定 CLI，并显式暴露影响可比性的测量条件。"""
    parser = argparse.ArgumentParser(
        description="Calibrate target-device fixed-pair RF-DETR forward latency."
    )
    parser.add_argument("--model-size", type=str, default="base")
    parser.add_argument("--base-detector-pth", type=str, required=True)
    parser.add_argument("--backbone-modules-pth", type=str, default=None)
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--measure", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--print-freq", type=int, default=10)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--fp16-eval", action="store_true")
    parser.add_argument("--batch-size", type=_parse_batch_size_one, default=1)
    parser.add_argument("--output-table", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """运行命令行标定入口；失败 Pair 会使实验无效而不会被静默跳过。"""
    args = build_parser().parse_args(argv)
    run_calibration(
        model_size=args.model_size,
        base_detector_pth=args.base_detector_pth,
        backbone_modules_pth=args.backbone_modules_pth,
        dataset_dir=args.dataset_dir,
        output_table=args.output_table,
        depth_candidates=args.depth_candidates,
        query_candidates=args.query_candidates,
        warmup=args.warmup,
        measure=args.measure,
        device_str=args.device,
        num_workers=args.num_workers,
        dec_layers=args.dec_layers,
        fp16_eval=args.fp16_eval,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        print_freq=args.print_freq,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
