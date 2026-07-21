# ------------------------------------------------------------------------

# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]

"""RLUpdate command-line entrypoint for VibeRDP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.data import SequentialSampler

def _resolve_repo_root() -> Path:
    """Resolve the VibeRDP repo root so module eval can import local rfdetr sources."""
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

from RLUpdate.src.checkpoint_adapter import build_independent_controller_from_checkpoints
from RLUpdate.src.checkpoint_adapter import build_inference_agent_from_checkpoint
from RLUpdate.src.checkpoint_adapter import build_stagec_controller_from_checkpoint
from RLUpdate.src.deploy_checkpoint import load_deploy_depth_controller_from_checkpoint
from RLUpdate.src.config import DEFAULTS
from RLUpdate.src.modeling import build_model_wrapper
from RLUpdate.src.modeling import get_default_dec_layers
from RLUpdate.src.modeling import get_default_detector_pth
from RLUpdate.src.smoke import run_smoke_round
from rfdetr.datasets import build_dataset, get_coco_api_from_dataset
from rfdetr.detr import RFDETR
from rfdetr.engine import evaluate
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.util import misc as utils


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _strip_rl_agent_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in state_dict.items()
        if not str(key).startswith("rl_agent.")
    }


def _detect_dataset_file(dataset_dir: Path, dataset_file: str) -> str:
    if dataset_file != "auto":
        return dataset_file
    if (dataset_dir / "annotations").exists():
        return "coco"
    if (dataset_dir / "train" / "_annotations.coco.json").exists():
        return "roboflow"
    yaml_candidates = list(dataset_dir.glob("*.yaml")) + list(dataset_dir.glob("*.yml"))
    if yaml_candidates:
        return "yolo"
    raise ValueError(f"Could not detect dataset format under {dataset_dir}")


def _resolve_num_classes(dataset_file: str, dataset_dir: Path) -> int:
    if dataset_file == "coco":
        return 90
    class_names = RFDETR._load_classes(str(dataset_dir))
    if dataset_file == "roboflow":
        return len(class_names) + 1
    if dataset_file == "yolo":
        return len(class_names)
    raise ValueError(f"Unsupported dataset file: {dataset_file}")


def _extract_main_metrics(stats: dict[str, Any]) -> dict[str, float]:
    coco_eval_bbox = stats.get("coco_eval_bbox", [])
    results_json = stats.get("results_json", {})
    return {
        "map_50_95": float(coco_eval_bbox[0]) if len(coco_eval_bbox) > 0 else float("nan"),
        "map_50": float(coco_eval_bbox[1]) if len(coco_eval_bbox) > 1 else float("nan"),
        "map_75": float(coco_eval_bbox[2]) if len(coco_eval_bbox) > 2 else float("nan"),
        "precision": float(results_json.get("precision", float("nan"))),
        "recall": float(results_json.get("recall", float("nan"))),
        "f1_score": float(results_json.get("f1_score", float("nan"))),
    }


def _attach_rl_agent(model: torch.nn.Module, agent: torch.nn.Module | None) -> None:
    if hasattr(model, "set_rl_agent") and callable(getattr(model, "set_rl_agent")):
        model.set_rl_agent(agent)
    else:
        setattr(model, "rl_agent", agent)


def _build_eval_loader(model_args, resolution: int) -> tuple[DataLoader, Any]:
    dataset_val = build_dataset(image_set="val", args=model_args, resolution=resolution)
    sampler_val = SequentialSampler(dataset_val)
    loader = DataLoader(
        dataset_val,
        batch_size=model_args.batch_size,
        sampler=sampler_val,
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=model_args.num_workers,
    )
    return loader, get_coco_api_from_dataset(dataset_val)


def _nested_batch_size(samples: Any) -> int:
    """Return batch size from RF-DETR eval samples.

    RLUpdate eval dataloaders use ``utils.collate_fn`` and therefore pass
    ``NestedTensor`` into detector forward. Treat non-NestedTensor inputs as a
    contract violation so hidden shape assumptions fail fast.
    """
    if not hasattr(samples, "tensors"):
        raise TypeError(
            "RLUpdate eval expects samples to be NestedTensor produced by rfdetr.util.misc.collate_fn, "
            f"got {type(samples)!r}"
        )
    return int(samples.tensors.shape[0])


def _collect_full_eval_action_stats(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    *,
    dec_layers: int,
    fallback_layer: int | None = None,
) -> dict[str, Any]:
    """Collect full-eval action distribution and latency statistics.

    This is separate from the 120-sample speed benchmark.  It measures latency
    across the entire eval loader and groups those latencies by executed depth.
    """
    import time

    model.eval()
    executed_layers: list[int] = []
    latencies_ms: list[float] = []
    per_action_latency: dict[int, list[float]] = {}

    def sync_cuda() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for samples, _targets in data_loader:
            samples = samples.to(device)
            sync_cuda()
            start = time.perf_counter()
            outputs = model(samples)
            sync_cuda()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)
            if "executed_layers" in outputs:
                batch_layers = [int(v) for v in outputs["executed_layers"].detach().cpu().tolist()]
            elif fallback_layer is not None:
                batch_size = _nested_batch_size(samples)
                batch_layers = [int(fallback_layer)] * batch_size
            else:
                batch_layers = []
            executed_layers.extend(batch_layers)
            for layer in batch_layers:
                per_action_latency.setdefault(int(layer), []).append(float(elapsed_ms))

    total = max(1, len(executed_layers))
    action_distribution = {
        str(layer): {
            "count": executed_layers.count(layer),
            "ratio": round(executed_layers.count(layer) / total, 4),
        }
        for layer in range(1, int(dec_layers) + 1)
    }
    latency_tensor = torch.tensor(latencies_ms, dtype=torch.float64) if latencies_ms else None
    per_action_latency_ms = {
        str(layer): round(sum(values) / len(values), 4)
        for layer, values in sorted(per_action_latency.items())
    }
    return {
        "action_distribution": action_distribution,
        "per_action_latency_ms": per_action_latency_ms,
        "num_samples": float(len(executed_layers)),
        "latency_ms_mean": float(latency_tensor.mean().item()) if latency_tensor is not None else float("nan"),
        "latency_ms_p50": float(torch.quantile(latency_tensor, 0.50).item()) if latency_tensor is not None else float("nan"),
        "latency_ms_p90": float(torch.quantile(latency_tensor, 0.90).item()) if latency_tensor is not None else float("nan"),
        "latency_ms_p95": float(torch.quantile(latency_tensor, 0.95).item()) if latency_tensor is not None else float("nan"),
        "fps": 1000.0 / float(latency_tensor.mean().item()) if latency_tensor is not None and float(latency_tensor.mean().item()) > 0 else float("nan"),
    }


def _benchmark_speed(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    warmup_iters: int,
    measure_iters: int,
    *,
    record_per_image: bool = False,
) -> dict[str, Any]:
    import time

    model.eval()
    latencies_ms: list[float] = []
    executed_queries: list[int] = []
    executed_layers: list[int] = []
    per_image: list[dict[str, Any]] = []
    iterator = iter(data_loader)

    def sync_cuda() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for idx in range(warmup_iters + measure_iters):
            try:
                samples, targets = next(iterator)
            except StopIteration:
                iterator = iter(data_loader)
                samples, targets = next(iterator)
            samples = samples.to(device)
            sync_cuda()
            start = time.perf_counter()
            outputs = model(samples)
            sync_cuda()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if idx >= warmup_iters:
                latencies_ms.append(elapsed_ms)
                if "executed_queries" in outputs:
                    executed_queries.extend(int(v) for v in outputs["executed_queries"].detach().cpu().tolist())
                if "executed_layers" in outputs:
                    executed_layers.extend(int(v) for v in outputs["executed_layers"].detach().cpu().tolist())
                if record_per_image:
                    batch_size = _nested_batch_size(samples)
                    image_ids: list[int | None] = []
                    for target in targets:
                        image_id = target.get("image_id")
                        if torch.is_tensor(image_id):
                            image_ids.append(int(image_id.reshape(-1)[0].item()))
                        elif image_id is None:
                            image_ids.append(None)
                        else:
                            image_ids.append(int(image_id))
                    depth_tensor = outputs.get("executed_layers")
                    query_tensor = outputs.get("executed_queries")
                    if query_tensor is None and "rl_meta" in outputs:
                        query_tensor = outputs["rl_meta"].get("action_dict", {}).get("num_queries")
                    complexity_tensor = None
                    if "rl_meta" in outputs:
                        complexity_tensor = outputs["rl_meta"].get("action_dict", {}).get("complexity_score")
                    depth_values = (
                        depth_tensor.detach().cpu().reshape(-1).tolist()
                        if torch.is_tensor(depth_tensor)
                        else []
                    )
                    query_values = (
                        query_tensor.detach().cpu().reshape(-1).tolist()
                        if torch.is_tensor(query_tensor)
                        else []
                    )
                    complexity_values = (
                        complexity_tensor.detach().cpu().reshape(-1).tolist()
                        if torch.is_tensor(complexity_tensor)
                        else []
                    )
                    for sample_idx, image_id in enumerate(image_ids):
                        record: dict[str, Any] = {
                            "image_id": image_id,
                            "latency_ms": float(elapsed_ms),
                            "batch_latency_ms": float(elapsed_ms),
                            "batch_size": batch_size,
                        }
                        if sample_idx < len(depth_values):
                            record["depth"] = int(depth_values[sample_idx])
                        if sample_idx < len(query_values):
                            record["query"] = int(query_values[sample_idx])
                        if sample_idx < len(complexity_values):
                            record["complexity_score"] = float(complexity_values[sample_idx])
                        per_image.append(record)

    if not latencies_ms:
        return {
            "latency_ms_mean": float("nan"),
            "latency_ms_p50": float("nan"),
            "latency_ms_p90": float("nan"),
            "latency_ms_p95": float("nan"),
            "fps": float("nan"),
            "num_samples": 0.0,
            "sampled_executed_queries": executed_queries,
            "sampled_executed_layers": executed_layers,
            "action_distribution": {},
            "sampled_action_distribution": {},
            "per_bucket_latency": {},
            "per_image": per_image,
        }
    tensor = torch.tensor(latencies_ms, dtype=torch.float64)
    mean_ms = float(tensor.mean().item())

    # 构建 action distribution 直方图
    action_dist: dict[int, int] = {}
    if executed_layers:
        for val in executed_layers:
            action_dist[int(val)] = action_dist.get(int(val), 0) + 1
    total_actions = sum(action_dist.values()) if action_dist else 1
    action_distribution = {
        str(k): {"count": v, "ratio": round(v / total_actions, 4)}
        for k, v in sorted(action_dist.items())
    }

    # 按 action 分组计算平均延迟
    per_action_latency: dict[int, list[float]] = {}
    for idx, val in enumerate(executed_layers):
        if idx < len(latencies_ms):
            per_action_latency.setdefault(int(val), []).append(float(latencies_ms[idx]))
    sampled_per_action_latency_ms = {
        str(k): round(sum(v) / len(v), 4)
        for k, v in sorted(per_action_latency.items())
    }

    return {
        "latency_ms_mean": mean_ms,
        "latency_ms_p50": float(torch.quantile(tensor, 0.50).item()),
        "latency_ms_p90": float(torch.quantile(tensor, 0.90).item()),
        "latency_ms_p95": float(torch.quantile(tensor, 0.95).item()),
        "fps": 1000.0 / mean_ms if mean_ms > 0 else float("nan"),
        "num_samples": float(len(latencies_ms)),
        "sampled_executed_queries": executed_queries,
        "sampled_executed_layers": executed_layers,
        "action_distribution": action_distribution,
        "sampled_action_distribution": action_distribution,
        "sampled_per_action_latency_ms": sampled_per_action_latency_ms,
        "per_image": per_image,
    }


def run_latency_eval(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    *,
    dec_layers: int,
    fallback_layer: int | None = None,
    warmup_iters: int = 200,
    measure_iters: int = 500,
) -> dict[str, Any]:
    """复用 eval.py 的延迟口径，对单个模型分支执行速度评测。

    返回值同时包含:
    - eval benchmark latency/fps，其中 ``eval_latency_ms`` 固定为 P50
    - full-eval action distribution / per-action latency
    """
    speed = _benchmark_speed(
        model,
        data_loader,
        device,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
    )
    # 唯一正式延迟指标；mean/P90/P95 仅作为同次评估的诊断统计。
    speed["eval_latency_ms"] = speed["latency_ms_p50"]
    full_eval_stats = _collect_full_eval_action_stats(
        model,
        data_loader,
        device,
        dec_layers=int(dec_layers),
        fallback_layer=fallback_layer,
    )
    speed["per_action_latency_ms"] = full_eval_stats["per_action_latency_ms"]
    speed["full_eval_num_samples"] = full_eval_stats["num_samples"]
    speed["full_eval_latency_ms_mean"] = full_eval_stats["latency_ms_mean"]
    speed["full_eval_latency_ms_p50"] = full_eval_stats["latency_ms_p50"]
    speed["full_eval_latency_ms_p90"] = full_eval_stats["latency_ms_p90"]
    speed["full_eval_latency_ms_p95"] = full_eval_stats["latency_ms_p95"]
    speed["full_eval_fps"] = full_eval_stats["fps"]
    if full_eval_stats.get("action_distribution"):
        speed["action_distribution"] = full_eval_stats["action_distribution"]
    return speed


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
    return model_args


def run_real_eval(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = _resolve_path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")
    joint_checkpoint = _resolve_path(args.joint_checkpoint) if args.joint_checkpoint is not None else None
    rl_depth_checkpoint = _resolve_path(args.rl_depth_checkpoint) if args.rl_depth_checkpoint is not None else None
    rl_query_checkpoint = _resolve_path(args.rl_query_checkpoint) if args.rl_query_checkpoint is not None else None
    rl_combined_checkpoint = _resolve_path(args.rl_combined_checkpoint) if args.rl_combined_checkpoint is not None else None
    if joint_checkpoint is None and rl_depth_checkpoint is None and rl_query_checkpoint is None and rl_combined_checkpoint is None:
        raise ValueError(
            "One RL checkpoint is required: --joint-checkpoint, --rl-combined-checkpoint, "
            "--rl-depth-checkpoint, or --rl-query-checkpoint."
        )
    for name, path in (
        ("Joint checkpoint", joint_checkpoint),
        ("RL depth checkpoint", rl_depth_checkpoint),
        ("RL query checkpoint", rl_query_checkpoint),
        ("RL combined checkpoint", rl_combined_checkpoint),
    ):
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")

    dataset_file = _detect_dataset_file(dataset_dir, args.dataset_file)
    num_classes = _resolve_num_classes(dataset_file, dataset_dir)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dec_layers = args.dec_layers if args.dec_layers is not None else get_default_dec_layers(args.model_size)
    base_detector_pth = args.base_detector_pth or get_default_detector_pth(args.model_size)
    # 默认使用与当前 model_size 匹配的静态 detector 作为 baseline；
    # 原始 rf-detr-base 仅适用于显式 base 对比，不适合 medium/large。
    original_detector_pth = base_detector_pth

    base_wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=original_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )
    # joint_model uses args.base_detector_pth (Stage B adapted) → Stage B result
    joint_wrapper = build_model_wrapper(
        args.model_size,
        num_classes=num_classes,
        pretrain_weights=base_detector_pth,
        device=str(device),
        dec_layers=dec_layers,
    )
    base_args = _configure_eval_args(base_wrapper, dataset_file, dataset_dir, device, args)
    joint_args = _configure_eval_args(joint_wrapper, dataset_file, dataset_dir, device, args)
    data_loader_val, base_ds = _build_eval_loader(base_args, base_wrapper.model.resolution)
    criterion, postprocess = build_criterion_and_postprocessors(base_args)
    criterion = criterion.to(device)

    base_model = base_wrapper.model.model.to(device)
    joint_model = joint_wrapper.model.model.to(device)
    if getattr(args, "deploy_depth_checkpoint", None) is not None:
        rl_agent, deploy_meta = load_deploy_depth_controller_from_checkpoint(
            args.deploy_depth_checkpoint,
            device=device,
        )
        rl_agent_shape = {
            "embedding_dim": deploy_meta["embedding_dim"],
            "hidden_dim": deploy_meta["controller_hidden_dim"],
            "depth_action_dim": len(deploy_meta["depth_candidates"]),
            "agent_type": "deploy_depth_controller",
            "ccm_variant": deploy_meta["ccm_variant"],
            "margin_threshold": deploy_meta["margin_threshold"],
            "safe_fallback": deploy_meta["safe_fallback"],
        }
    elif joint_checkpoint is not None:
        checkpoint = torch.load(str(joint_checkpoint), map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("Joint checkpoint must be a dictionary.")
        if "query_scorer" in checkpoint and "depth_agent" in checkpoint:
            if "model" not in checkpoint and not args.allow_partial_model_load:
                raise ValueError("Stage C checkpoint is missing detector model weights under 'model'.")
            if "model" in checkpoint:
                joint_model.load_state_dict(
                    _strip_rl_agent_keys(checkpoint["model"]),
                    strict=not args.allow_partial_model_load,
                )
            rl_agent, rl_dims = build_stagec_controller_from_checkpoint(
                checkpoint,
                detector_feature_dim=int(joint_args.hidden_dim),
                device=device,
            )
            rl_agent_shape = {
                "feature_dim": rl_dims["feature_dim"],
                "hidden_dim": rl_dims["hidden_dim"],
                "depth_action_dim": rl_dims["depth_action_dim"],
                "query_action_dim": rl_dims["query_action_dim"],
                "agent_type": "stagec_mix_controller",
            }
        elif "rl_agent" in checkpoint or "rl_agent_state_dict" in checkpoint or "state_dict" in checkpoint:
            if "model" in checkpoint:
                joint_model.load_state_dict(
                    _strip_rl_agent_keys(checkpoint["model"]),
                    strict=not args.allow_partial_model_load,
                )
            rl_agent, rl_dims = build_inference_agent_from_checkpoint(
                checkpoint,
                detector_feature_dim=int(joint_args.hidden_dim),
                device=device,
            )
            rl_agent_shape = {
                "feature_dim": rl_dims.feature_dim,
                "hidden_dim": rl_dims.hidden_dim,
                "action_dim": rl_dims.action_dim,
                "agent_type": "legacy_inference_depth",
            }
        else:
            raise ValueError(
                "Joint checkpoint does not contain a supported RL payload. "
                "Expected Stage C 'depth_agent' + 'query_scorer' or legacy 'rl_agent'."
            )
    else:
        rl_agent, rl_dims = build_independent_controller_from_checkpoints(
            depth_checkpoint_path=rl_depth_checkpoint,
            query_checkpoint_path=rl_query_checkpoint,
            combined_checkpoint_path=rl_combined_checkpoint,
            detector_feature_dim=int(joint_args.hidden_dim),
            device=device,
        )
        rl_agent_shape = {
            "feature_dim": rl_dims["feature_dim"],
            "hidden_dim": rl_dims["hidden_dim"],
            "depth_action_dim": rl_dims.get("depth_action_dim"),
            "query_action_dim": rl_dims.get("query_action_dim"),
            "agent_type": "independent_ppo_controller",
        }

    _attach_rl_agent(base_model, None)
    base_stats, _ = evaluate(base_model, criterion, postprocess, data_loader_val, base_ds, device, base_args)
    base_speed = _benchmark_speed(
        base_model,
        data_loader_val,
        device,
        warmup_iters=args.speed_warmup_iters,
        measure_iters=args.speed_measure_iters,
    )
    base_speed["eval_latency_ms"] = base_speed["latency_ms_p50"]
    base_eval_stats = _collect_full_eval_action_stats(
        base_model,
        data_loader_val,
        device,
        dec_layers=int(dec_layers),
        fallback_layer=int(dec_layers),
    )
    base_speed["action_distribution"] = base_eval_stats["action_distribution"]
    base_speed["per_action_latency_ms"] = base_eval_stats["per_action_latency_ms"]
    base_speed["full_eval_num_samples"] = base_eval_stats["num_samples"]
    base_speed["full_eval_latency_ms_mean"] = base_eval_stats["latency_ms_mean"]
    base_speed["full_eval_latency_ms_p50"] = base_eval_stats["latency_ms_p50"]
    base_speed["full_eval_latency_ms_p90"] = base_eval_stats["latency_ms_p90"]
    base_speed["full_eval_latency_ms_p95"] = base_eval_stats["latency_ms_p95"]
    base_speed["full_eval_fps"] = base_eval_stats["fps"]

    _attach_rl_agent(joint_model, rl_agent)
    try:
        rl_stats, _ = evaluate(joint_model, criterion, postprocess, data_loader_val, base_ds, device, joint_args)
        rl_speed = _benchmark_speed(
            joint_model,
            data_loader_val,
            device,
            warmup_iters=args.speed_warmup_iters,
            measure_iters=args.speed_measure_iters,
        )
        rl_speed["eval_latency_ms"] = rl_speed["latency_ms_p50"]
        rl_eval_stats = _collect_full_eval_action_stats(
            joint_model,
            data_loader_val,
            device,
            dec_layers=int(dec_layers),
        )
        rl_speed["action_distribution"] = rl_eval_stats["action_distribution"]
        rl_speed["per_action_latency_ms"] = rl_eval_stats["per_action_latency_ms"]
        rl_speed["full_eval_num_samples"] = rl_eval_stats["num_samples"]
        rl_speed["full_eval_latency_ms_mean"] = rl_eval_stats["latency_ms_mean"]
        rl_speed["full_eval_latency_ms_p50"] = rl_eval_stats["latency_ms_p50"]
        rl_speed["full_eval_latency_ms_p90"] = rl_eval_stats["latency_ms_p90"]
        rl_speed["full_eval_latency_ms_p95"] = rl_eval_stats["latency_ms_p95"]
        rl_speed["full_eval_fps"] = rl_eval_stats["fps"]
    finally:
        _attach_rl_agent(joint_model, None)

    base_metrics = _extract_main_metrics(base_stats)
    rl_metrics = _extract_main_metrics(rl_stats)
    base_latency = base_speed["eval_latency_ms"]
    rl_latency = rl_speed["eval_latency_ms"]
    base_fps = base_speed["fps"]
    rl_fps = rl_speed["fps"]
    report = {
        "mode": "base_vs_rl_real_eval",
        "base_mode": "fixed_full_depth_no_rl",
        "rl_eval_mode": "sampled_policy",
        "model_size": args.model_size,
        "dataset_file": dataset_file,
        "dataset_dir": str(dataset_dir),
        "base_branch_detector_pth": str(original_detector_pth),
        "joint_branch_detector_pth": str(base_detector_pth),
        "joint_checkpoint": str(joint_checkpoint) if joint_checkpoint is not None else None,
        "deploy_depth_checkpoint": str(args.deploy_depth_checkpoint) if getattr(args, "deploy_depth_checkpoint", None) is not None else None,
        "rl_depth_checkpoint": str(rl_depth_checkpoint) if rl_depth_checkpoint is not None else None,
        "rl_query_checkpoint": str(rl_query_checkpoint) if rl_query_checkpoint is not None else None,
        "rl_combined_checkpoint": str(rl_combined_checkpoint) if rl_combined_checkpoint is not None else None,
        "batch_size": int(args.batch_size),
        "device": str(device),
        "dec_layers": int(dec_layers),
        "rl_agent_shape": rl_agent_shape,
        "base_metrics": base_metrics,
        "rl_metrics": rl_metrics,
        "delta_rl_minus_base": {key: rl_metrics[key] - base_metrics[key] for key in rl_metrics},
        "base_speed": base_speed,
        "rl_speed": rl_speed,
        "delta_speed_rl_minus_base": {
            "eval_latency_ms": rl_latency - base_latency,
            "fps": rl_fps - base_fps,
        },
        "latency_drop_ratio": ((base_latency - rl_latency) / base_latency) if base_latency > 0 else float("nan"),
        "fps_gain_ratio": (rl_fps / base_fps - 1.0) if base_fps > 0 else float("nan"),
    }
    output_path = _resolve_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _parse_int_list(value: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected comma-separated integers, got {value!r}") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("Expected at least one integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run VibeRDP RLUpdate verification.")
    parser.add_argument("--smoke-test", action="store_true", help="Run the implemented local RLUpdate smoke round.")
    parser.add_argument("--dataset-dir", type=str, default=DEFAULTS.dataset_dir)
    parser.add_argument("--dataset-file", type=str, default=DEFAULTS.dataset_file)
    parser.add_argument("--output-json", type=str, default=DEFAULTS.smoke_output_json)
    parser.add_argument(
        "--model-size",
        type=str,
        default=DEFAULTS.model_size,
        choices=["base", "nano", "small", "medium", "large"],
    )
    parser.add_argument("--base-detector-pth", type=str, default=None)
    parser.add_argument("--joint-checkpoint", type=str, default=None)
    parser.add_argument("--rl-depth-checkpoint", type=str, default=None)
    parser.add_argument("--rl-query-checkpoint", type=str, default=None)
    parser.add_argument("--rl-combined-checkpoint", type=str, default=None)
    parser.add_argument("--deploy-depth-checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--eval-max-dets", type=int, default=100)
    parser.add_argument("--fp16-eval", action="store_true")
    parser.add_argument("--speed-warmup-iters", type=int, default=200)
    parser.add_argument("--speed-measure-iters", type=int, default=500)
    parser.add_argument("--square-resize-div-64", dest="square_resize_div_64", action="store_true")
    parser.add_argument("--no-square-resize-div-64", dest="square_resize_div_64", action="store_false")
    parser.set_defaults(square_resize_div_64=True)
    parser.add_argument("--allow-partial-model-load", action="store_true")
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--query-budget-candidates", type=_parse_int_list, default=[52, 64, 128, 160, 192, 224, 256, 300])
    parser.add_argument("--decoder-depth-candidates", type=_parse_int_list, default=[1, 2, 3, 4])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.smoke_test:
        if (
            args.deploy_depth_checkpoint is None
            and args.joint_checkpoint is None
            and args.rl_depth_checkpoint is None
            and args.rl_query_checkpoint is None
            and args.rl_combined_checkpoint is None
        ):
            raise ValueError(
                "--deploy-depth-checkpoint, --joint-checkpoint, --rl-combined-checkpoint, "
                "--rl-depth-checkpoint, or --rl-query-checkpoint is required for real base-vs-RL evaluation."
            )
        report = run_real_eval(args)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    report = run_smoke_round(
        dataset_dir=args.dataset_dir,
        output_json=args.output_json,
        dataset_file=args.dataset_file,
        batch_size=args.batch_size,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        action_dim=args.action_dim,
        query_budget_candidates=args.query_budget_candidates,
        decoder_depth_candidates=args.decoder_depth_candidates,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
