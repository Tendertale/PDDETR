from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler, Subset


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

from RLUpdate.src.modeling import build_model_wrapper, get_default_dec_layers
from rfdetr.datasets import build_dataset
from rfdetr.main import populate_args
from rfdetr.util import misc as utils


class FixedPerSampleDepthController(nn.Module):
    """Return a fixed per-sample depth pattern without CCM / actor / critic."""

    def __init__(self, depth_pattern: list[int], num_queries: int = 300):
        super().__init__()
        self.depth_pattern = [int(v) for v in depth_pattern]
        self.num_queries = int(num_queries)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        max_layers: int | None = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ):
        del deterministic, temperature, kwargs
        batch_size = int(x.shape[0])
        if batch_size != len(self.depth_pattern):
            raise ValueError(
                f"FixedPerSampleDepthController expects batch_size={len(self.depth_pattern)}, got {batch_size}"
            )
        device = x.device
        selected = torch.tensor(self.depth_pattern, dtype=torch.long, device=device)
        if max_layers is not None:
            selected = selected.clamp(min=1, max=int(max_layers))
        raw_action = selected - 1
        zeros = torch.zeros(batch_size, dtype=torch.float32, device=device)
        action = {
            "num_layers": selected,
            "requested_num_layers": selected,
            "raw_depth_action": raw_action,
            "num_queries": torch.full((batch_size,), self.num_queries, dtype=torch.long, device=device),
            "requested_num_queries": torch.full((batch_size,), self.num_queries, dtype=torch.long, device=device),
            "raw_query_action": torch.zeros(batch_size, dtype=torch.long, device=device),
        }
        log_prob = {"depth": zeros, "query": zeros}
        value = {"depth": zeros.unsqueeze(-1), "query": zeros.unsqueeze(-1)}
        entropy = {"depth": zeros, "query": zeros}
        return action, log_prob, value, entropy


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one integer")
    return [int(item) for item in items]


def _build_eval_loader(
    *,
    model_size: str,
    dataset_dir: str,
    batch_size: int,
    num_workers: int,
    max_batches: int,
):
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
    model_args.batch_size = batch_size
    model_args.num_workers = num_workers
    model_args.square_resize_div_64 = True
    dataset = build_dataset(image_set="val", args=model_args, resolution=int(model_cfg.resolution))
    num_samples = min(len(dataset), batch_size * max_batches)
    subset = Subset(dataset, range(num_samples))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        sampler=SequentialSampler(subset),
        drop_last=True,
        collate_fn=utils.collate_fn,
        num_workers=num_workers,
    )
    return loader


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_group_dispatch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    controller: nn.Module,
    *,
    warmup: int,
    measure: int,
) -> dict[str, float]:
    model.set_rl_agent(controller)
    model.eval()
    iterator = iter(loader)
    latencies: list[float] = []
    with torch.no_grad():
        for idx in range(warmup + measure):
            try:
                samples, targets = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                samples, targets = next(iterator)
            samples = samples.to(device)
            moved_targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            _sync(device)
            t0 = time.perf_counter()
            _ = model(samples, targets=moved_targets)
            _sync(device)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if idx >= warmup:
                latencies.append(elapsed)
    model.set_rl_agent(None)
    tensor = torch.tensor(latencies, dtype=torch.float64)
    return {
        "latency_ms_mean": float(tensor.mean().item()),
        "latency_ms_p50": float(torch.quantile(tensor, 0.50).item()),
        "latency_ms_p90": float(torch.quantile(tensor, 0.90).item()),
        "latency_ms_p95": float(torch.quantile(tensor, 0.95).item()),
        "fps": 1000.0 / float(tensor.mean().item()),
        "num_samples": float(len(latencies)),
    }


def _measure_serial_reference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    depth_pattern: list[int],
    *,
    warmup: int,
    measure: int,
    num_queries: int = 300,
) -> dict[str, float]:
    model.eval()
    batch_size = len(depth_pattern)
    iterator = iter(loader)
    batch_latencies: list[float] = []
    with torch.no_grad():
        for idx in range(warmup + measure):
            try:
                samples, targets = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                samples, targets = next(iterator)
            samples = samples.to(device)
            sample_tensors = samples.tensors
            sample_masks = samples.mask
            moved_targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            total_ms = 0.0
            for sample_idx, depth in enumerate(depth_pattern):
                single_sample = utils.NestedTensor(
                    sample_tensors[sample_idx : sample_idx + 1],
                    sample_masks[sample_idx : sample_idx + 1] if sample_masks is not None else None,
                )
                controller = FixedPerSampleDepthController([depth], num_queries=num_queries).to(device)
                model.set_rl_agent(controller)
                _sync(device)
                t0 = time.perf_counter()
                _ = model(single_sample, targets=[moved_targets[sample_idx]])
                _sync(device)
                total_ms += (time.perf_counter() - t0) * 1000.0
            model.set_rl_agent(None)
            if idx >= warmup:
                batch_latencies.append(total_ms / batch_size)
    tensor = torch.tensor(batch_latencies, dtype=torch.float64)
    return {
        "latency_ms_mean": float(tensor.mean().item()),
        "latency_ms_p50": float(torch.quantile(tensor, 0.50).item()),
        "latency_ms_p90": float(torch.quantile(tensor, 0.90).item()),
        "latency_ms_p95": float(torch.quantile(tensor, 0.95).item()),
        "fps": 1000.0 / float(tensor.mean().item()),
        "num_samples": float(len(batch_latencies)),
    }


def run_dispatch_overhead_eval(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    depth_pattern = _parse_int_list(args.depth_pattern)
    batch_size = len(depth_pattern)
    model = build_model_wrapper(
        args.model_size,
        num_classes=90,
        pretrain_weights=args.base_detector_pth,
        device=str(device),
        dec_layers=args.dec_layers if args.dec_layers is not None else get_default_dec_layers(args.model_size),
    ).model.model.to(device)
    loader = _build_eval_loader(
        model_size=args.model_size,
        dataset_dir=args.dataset_dir,
        batch_size=batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
    )
    grouped = _measure_group_dispatch(
        model,
        loader,
        device,
        FixedPerSampleDepthController(depth_pattern, num_queries=args.num_queries).to(device),
        warmup=args.warmup,
        measure=args.measure,
    )
    serial = _measure_serial_reference(
        model,
        loader,
        device,
        depth_pattern,
        warmup=args.warmup,
        measure=args.measure,
        num_queries=args.num_queries,
    )
    report = {
        "mode": "dispatch_overhead_eval",
        "model_size": args.model_size,
        "base_detector_pth": args.base_detector_pth,
        "dataset_dir": args.dataset_dir,
        "device": str(device),
        "depth_pattern": depth_pattern,
        "batch_size": batch_size,
        "num_queries": int(args.num_queries),
        "warmup": int(args.warmup),
        "measure": int(args.measure),
        "group_dispatch": grouped,
        "serial_reference": serial,
        "dispatch_overhead_ms": {
            key: float(grouped[key] - serial[key])
            for key in ("latency_ms_mean", "latency_ms_p50", "latency_ms_p90", "latency_ms_p95")
        },
        "fps_delta": float(grouped["fps"] - serial["fps"]),
    }
    output_path = _resolve_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure grouped dispatch overhead for fixed per-sample depth patterns.")
    parser.add_argument("--model-size", type=str, required=True)
    parser.add_argument("--base-detector-pth", type=str, required=True)
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--depth-pattern", type=str, required=True, help="Comma-separated per-sample depths, e.g. 1,2,1,3")
    parser.add_argument("--num-queries", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--measure", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=64)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--output-json", type=str, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dispatch_overhead_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
