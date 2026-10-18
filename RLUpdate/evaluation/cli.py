"""RouterArtifact 与一份 ActionCatalog 的确定性 COCO 评估入口。"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

from RLUpdate.catalog.models import ActionCatalog, ObjectiveRoute, PairKey
from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.catalog.serialization import load_action_catalog
from RLUpdate.evaluation.report import TierEvaluationReport
from RLUpdate.progress_reporting import BatchProgressReporter
from RLUpdate.runtime.controller import TierPairController
from RLUpdate.runtime.inference_policy import build_inference_policy
from RLUpdate.src.trained_modules import (
    detector_identity_path,
    load_dynamic_backbone_modules,
)
from RLUpdate.train.artifacts import load_router_artifact


@dataclass(frozen=True)
class _CocoEvaluationBundle:
    loader: DataLoader
    criterion: Any
    postprocess: Any
    base_dataset: Any
    model_args: Any


class _RoutingObserver:
    """在不干预检测器输出的条件下记录 tier、Pair 与 fallback 分布。"""
    def __init__(self, catalog: ActionCatalog, route: ObjectiveRoute) -> None:
        self.catalog = catalog
        self.route = route
        self.tier_counts: Counter[str] = Counter()
        self.pair_counts: Counter[str] = Counter()
        self.fallback_count = 0
        self.num_images = 0

    def observe(self, outputs: Mapping[str, Any]) -> PairKey:
        metadata = outputs.get("routing_meta")
        if not isinstance(metadata, Mapping):
            raise ValueError("evaluation detector output must include routing_meta")
        action = metadata.get("action_dict")
        if not isinstance(action, Mapping):
            raise ValueError("routing_meta must include action_dict")
        tier = int(torch.as_tensor(action["executed_tier"]).reshape(-1).item())
        pair = self.catalog.resolve(self.route, tier)
        self.tier_counts[str(tier)] += 1
        self.pair_counts[pair.key.pair_id] += 1
        self.fallback_count += int(bool(torch.as_tensor(action["fallback_used"]).reshape(-1).item()))
        self.num_images += 1
        return pair.key

    @property
    def weighted_catalog_latency_p50_ms(self) -> float:
        if self.num_images < 1:
            raise ValueError("cannot summarize routing before observing images")
        total = 0.0
        for pair_id, count in self.pair_counts.items():
            pair = next(pair for pair in self.catalog.pairs if pair.key.pair_id == pair_id)
            total += pair.latency_p50_ms * count
        return total / self.num_images


class _ObservedDetector(nn.Module):
    """Capture routing statistics while preserving the detector's target-free forward API."""

    def __init__(
        self, detector: nn.Module, observer: _RoutingObserver, reporter: BatchProgressReporter | None = None
    ) -> None:
        super().__init__()
        self.detector = detector
        self.observer = observer
        self.reporter = reporter

    def forward(self, samples: Any) -> Mapping[str, Any]:
        started_at, data_time = self.reporter.begin_batch() if self.reporter else (0.0, 0.0)
        outputs = self.detector(samples, targets=None)
        pair = self.observer.observe(outputs)
        if self.reporter:
            self.reporter.finish_batch(
                step=self.observer.num_images,
                started_at=started_at,
                data_time=data_time,
                dynamic={"depth": pair.depth, "queries": pair.query},
                extra={"phase": "coco-evaluation", "route": self.observer.route.value},
            )
        return outputs


def _unwrap_detector(loaded: Any) -> nn.Module:
    outer = getattr(loaded, "model", loaded)
    inner = getattr(outer, "model", None)
    detector = inner if isinstance(inner, nn.Module) else outer
    if not isinstance(detector, nn.Module):
        raise ValueError("detector_loader must return an object containing an nn.Module")
    return detector


def _default_detector_loader(detector_path: Path, model_size: str, device: torch.device) -> Any:
    from RLUpdate.src.modeling import build_model_wrapper

    return build_model_wrapper(
        model_size,
        num_classes=90,
        pretrain_weights=str(detector_path),
        device=str(device),
    )


def _default_data_loader_builder(
    catalog: ActionCatalog,
    loaded_detector: Any,
    device: torch.device,
    dataset_dir: Path,
) -> _CocoEvaluationBundle:
    from rfdetr.datasets import build_dataset, get_coco_api_from_dataset
    from rfdetr.models import build_criterion_and_postprocessors
    from rfdetr.util import misc as detector_misc

    outer = getattr(loaded_detector, "model", loaded_detector)
    model_args = getattr(outer, "args", None)
    resolution = getattr(outer, "resolution", None)
    if model_args is None or resolution is None:
        raise ValueError("default evaluation loader requires the RF-DETR wrapper model.args and resolution")
    model_args.dataset_file = "coco"
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.device = str(device)
    model_args.batch_size = 1
    model_args.num_workers = 0
    model_args.square_resize_div_64 = True
    model_args.eval_max_dets = 100
    model_args.fp16_eval = False
    model_args.progress_bar = False
    dataset = build_dataset(image_set="val", args=model_args, resolution=int(resolution))
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=SequentialSampler(dataset),
        drop_last=False,
        collate_fn=detector_misc.collate_fn,
        num_workers=0,
    )
    criterion, postprocess = build_criterion_and_postprocessors(model_args)
    return _CocoEvaluationBundle(
        loader=loader,
        criterion=criterion,
        postprocess=postprocess,
        base_dataset=get_coco_api_from_dataset(dataset),
        model_args=model_args,
    )


def _default_metric_runner(
    model: nn.Module,
    data: _CocoEvaluationBundle,
    device: torch.device,
    observer: _RoutingObserver,
) -> Mapping[str, Any]:
    del observer
    from rfdetr.engine import evaluate

    criterion = data.criterion.to(device).eval()
    statistics, _ = evaluate(
        model,
        criterion,
        data.postprocess,
        data.loader,
        data.base_dataset,
        device,
        data.model_args,
        header="TierEval",
    )
    coco = statistics.get("coco_eval_bbox", ())
    return {
        "num_images": len(data.loader),
        "coco_ap": float(coco[0]) if len(coco) > 0 else 0.0,
        "coco_ap50": float(coco[1]) if len(coco) > 1 else 0.0,
        "coco_ap75": float(coco[2]) if len(coco) > 2 else 0.0,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("latency measurement produced no samples")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class TierEvaluator:
    """评估一条确定性 route，且不把 target 暴露给路由器。

    质量评估与延迟测量分两次执行：前者统计 COCO 指标，后者直接测端到端前向，
    以防将 Catalog 估计值误写成实际部署延迟。
    """

    def __init__(
        self,
        *,
        detector_path: str | Path,
        backbone_modules_path: str | Path | None = None,
        router_path: str | Path,
        catalog_path: str | Path,
        route: str,
        dataset_dir: str | Path | None = None,
        output_path: str | Path | None = None,
        device: str = "cuda",
        detector_loader: Callable[..., Any] = _default_detector_loader,
        data_loader_builder: Callable[..., Any] = _default_data_loader_builder,
        metric_runner: Callable[..., Mapping[str, Any]] = _default_metric_runner,
        warmup_images: int = 10,
        measurement_images: int = 100,
        print_freq: int = 10,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if warmup_images < 0 or measurement_images < 1 or print_freq < 1:
            raise ValueError("warmup_images must be nonnegative and measurement_images must be positive")
        self.detector_path = Path(detector_path).expanduser().resolve()
        self.backbone_modules_path = (
            Path(backbone_modules_path).expanduser().resolve()
            if backbone_modules_path is not None
            else None
        )
        self.router_path = Path(router_path).expanduser().resolve()
        self.catalog_path = Path(catalog_path).expanduser().resolve()
        self.route = ObjectiveRoute(route)
        self.dataset_dir = Path(dataset_dir).expanduser().resolve() if dataset_dir is not None else None
        self.output_path = Path(output_path).expanduser().resolve() if output_path is not None else None
        self.device = torch.device(device)
        self.detector_loader = detector_loader
        self.data_loader_builder = data_loader_builder
        self.metric_runner = metric_runner
        self.warmup_images = int(warmup_images)
        self.measurement_images = int(measurement_images)
        self.print_freq = int(print_freq)
        self.clock = clock

    def _load_and_validate(self) -> tuple[ActionCatalog, dict[str, Any], str]:
        """先验证检测器、Router 与 Catalog 身份，再允许读取数据集。"""
        catalog = load_action_catalog(self.catalog_path)
        if self.route not in catalog.routes:
            raise ValueError("requested route is not available in ActionCatalog")
        router_artifact = load_router_artifact(self.router_path)
        detector_hash = sha256_file(
            detector_identity_path(self.detector_path, self.backbone_modules_path)
        )
        if detector_hash != catalog.metadata.detector_artifact_hash:
            raise ValueError("detector artifact hash does not match ActionCatalog")
        if router_artifact["detector_artifact_hash"] != catalog.metadata.detector_artifact_hash:
            raise ValueError("RouterArtifact detector artifact hash does not match ActionCatalog")
        if router_artifact["model_size"] != catalog.metadata.model_size:
            raise ValueError("RouterArtifact model_size does not match ActionCatalog")
        if router_artifact["training_precision"] != catalog.metadata.precision:
            raise ValueError("RouterArtifact precision does not match ActionCatalog")
        if catalog.catalog_hash not in router_artifact["seen_catalog_hashes"]:
            raise ValueError("RouterArtifact was not trained with this ActionCatalog")
        return catalog, router_artifact, detector_hash

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _iter_batches(self, data: Any, limit: int) -> Iterable[tuple[Any, Any]]:
        loader = data.loader if isinstance(data, _CocoEvaluationBundle) else data
        for index, batch in enumerate(loader):
            if index >= limit:
                break
            if not isinstance(batch, tuple) or len(batch) != 2:
                raise ValueError("evaluation data loader must yield (samples, targets)")
            yield batch

    def _measure_latency(self, detector: nn.Module, data: Any) -> list[float]:
        with torch.no_grad():
            for samples, _ in self._iter_batches(data, self.warmup_images):
                detector(samples.to(self.device), targets=None)
            latencies: list[float] = []
            for samples, _ in self._iter_batches(data, self.measurement_images):
                moved_samples = samples.to(self.device)
                self._synchronize()
                started = self.clock()
                detector(moved_samples, targets=None)
                self._synchronize()
                latencies.append((self.clock() - started) * 1000.0)
        return latencies

    def evaluate(self) -> TierEvaluationReport:
        """执行确定性 COCO 评估和独立延迟测量，并可选写出 JSON 报告。"""
        catalog, router_artifact, detector_hash = self._load_and_validate()
        loaded_detector = self.detector_loader(self.detector_path, catalog.metadata.model_size, self.device)
        if self.backbone_modules_path is not None:
            load_dynamic_backbone_modules(
                loaded_detector,
                self.backbone_modules_path,
                base_detector_pth=self.detector_path,
                expected_model_size=catalog.metadata.model_size,
            )
        detector = _unwrap_detector(loaded_detector).to(self.device).float().eval()
        detector.requires_grad_(False)
        inference_policy = build_inference_policy(router_artifact).to(self.device).float().eval()
        inference_policy.requires_grad_(False)
        controller = TierPairController(
            agent=inference_policy,
            catalog=catalog,
            route=self.route,
            margin_threshold=float(router_artifact["ccm_config"].get("margin_threshold", 0.15)),
        ).to(self.device).eval()
        controller.requires_grad_(False)
        if not hasattr(detector, "set_pair_controller"):
            raise ValueError("detector must implement set_pair_controller for tier evaluation")
        detector.set_pair_controller(controller)
        data = self.data_loader_builder(catalog, loaded_detector, self.device, self.dataset_dir)
        loader = data.loader if isinstance(data, _CocoEvaluationBundle) else data
        reporter = BatchProgressReporter("TierEval-route", print_freq=self.print_freq, device=self.device)
        reporter.start_epoch(1, 1, len(loader))
        if isinstance(data, _CocoEvaluationBundle):
            data.model_args.print_freq = self.print_freq
        observer = _RoutingObserver(catalog, self.route)
        observed_detector = _ObservedDetector(detector, observer, reporter).eval()
        metrics = self.metric_runner(observed_detector, data, self.device, observer)
        if observer.num_images < 1:
            raise ValueError("evaluation metric runner did not execute any images")
        latencies = self._measure_latency(detector, data)
        report = TierEvaluationReport(
            detector_artifact_hash=detector_hash,
            router_artifact_hash=sha256_file(self.router_path),
            catalog_hash=catalog.catalog_hash,
            route=self.route.value,
            precision=catalog.metadata.precision,
            num_images=int(metrics.get("num_images", observer.num_images)),
            coco_ap=float(metrics.get("coco_ap", 0.0)),
            coco_ap50=float(metrics.get("coco_ap50", 0.0)),
            coco_ap75=float(metrics.get("coco_ap75", 0.0)),
            measured_end_to_end_latency_p50_ms=_percentile(latencies, 0.50),
            measured_end_to_end_latency_p95_ms=_percentile(latencies, 0.95),
            measured_end_to_end_fps=1000.0 / _percentile(latencies, 0.50),
            catalog_pair_latency_weighted_p50_ms=observer.weighted_catalog_latency_p50_ms,
            tier_distribution=dict(observer.tier_counts),
            pair_distribution=dict(observer.pair_counts),
            fallback_rate=observer.fallback_count / observer.num_images,
        )
        if self.output_path is not None:
            report.save(self.output_path)
        reporter.log_summary(
            "Tier evaluation summary",
            {
                "route": report.route,
                "COCO AP / AP50 / AP75": f"{report.coco_ap:.4f} / {report.coco_ap50:.4f} / {report.coco_ap75:.4f}",
                "end-to-end P50 / P95": f"{report.measured_end_to_end_latency_p50_ms:.2f} / {report.measured_end_to_end_latency_p95_ms:.2f} ms",
                "end-to-end FPS": f"{report.measured_end_to_end_fps:.2f}",
                "catalog P50": f"{report.catalog_pair_latency_weighted_p50_ms:.2f} ms",
                "tier distribution": report.tier_distribution,
                "pair distribution": report.pair_distribution,
                "fallback rate": f"{report.fallback_rate:.4f}",
            },
        )
        return report


def build_parser() -> argparse.ArgumentParser:
    """声明评估所需的检测器、Router、Catalog、数据集与输出位置。"""
    parser = argparse.ArgumentParser(description="Evaluate deterministic PMDETR tier routing.")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--backbone-modules", default=None)
    parser.add_argument("--router", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--route", choices=[route.value for route in ObjectiveRoute], required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--print-freq", type=int, default=10)
    parser.add_argument("--warmup-images", type=int, default=10)
    parser.add_argument("--measurement-images", type=int, default=100)
    return parser


def main(argv: list[str] | None = None) -> int:
    """运行一次完整确定性评估；不触发训练或标定。"""
    args = build_parser().parse_args(argv)
    report = TierEvaluator(
        detector_path=args.detector,
        backbone_modules_path=args.backbone_modules,
        router_path=args.router,
        catalog_path=args.catalog,
        route=args.route,
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        device=args.device,
        print_freq=args.print_freq,
        warmup_images=args.warmup_images,
        measurement_images=args.measurement_images,
    ).evaluate()
    print(report.as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["TierEvaluator", "build_parser", "main"]
