# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Offline latency calibration for model-configured (depth, query_budget) pairs.

Usage:
    python -m RLUpdate.src.calibrate \
      --model-size base \
      --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
      --dataset-dir /path/to/coco2017 \
      --warmup 50 \
      --epochs 10 \
      --output-json latency_profile.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class FixedActionController(nn.Module):
    """绕过 RL agent 推理，强制返回指定 (depth, query_budget) 的伪控制器。

    该控制器不做 CCM / state encoder / actor 计算，直接返回预设的动作值。
    用于测量 **纯 detector 推理开销**（不含 RL controller overhead）。
    """

    def __init__(self, num_layers: int, num_queries: int):
        super().__init__()
        self._num_layers = int(num_layers)
        self._num_queries = int(num_queries)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        max_layers: int | None = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        batch_size = x.shape[0]
        device = x.device
        raw_action = torch.zeros(batch_size, dtype=torch.long, device=device)
        zero_float = torch.zeros(batch_size, dtype=torch.float32, device=device)
        action_dict = {
            "num_layers": torch.full((batch_size,), self._num_layers, dtype=torch.long, device=device),
            "requested_num_layers": torch.full((batch_size,), self._num_layers, dtype=torch.long, device=device),
            "raw_depth_action": raw_action,
            "num_queries": torch.full((batch_size,), self._num_queries, dtype=torch.long, device=device),
            "requested_num_queries": torch.full((batch_size,), self._num_queries, dtype=torch.long, device=device),
            "raw_query_action": raw_action,
        }
        log_prob = {"depth": zero_float}
        value = {"depth": zero_float}
        entropy = {"depth": zero_float}
        return action_dict, log_prob, value, entropy


class ShadowController(nn.Module):
    """执行完整 RL controller 推理（含 CCM + state encoder + actor），
    但用固定 (depth, query) 覆写输出动作。

    用于测量 **含 RL controller overhead 的 real-world latency**。
    GPU 上 CCM / encoder / actor 的全部计算都会发生，
    只是 detector forward 实际执行的动作被替换为指定值。
    2026-05-20: get_action 透传 targets，确保 calibrate.py 的 real latency
    标定可以走完整 controller 路径而不中断。
    """

    def __init__(self, real_controller: nn.Module, num_layers: int, num_queries: int):
        super().__init__()
        self._real = real_controller
        self._num_layers = int(num_layers)
        self._num_queries = int(num_queries)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        max_layers: int | None = None,
        temperature: float = 1.0,
        complexity_features: torch.Tensor | None = None,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """先跑完整 controller 推理（触发 CCM/encoder/actor 的 GPU 计算），
        再用固定值覆写输出以控制 detector 执行路径。
        """
        # 完整 controller 推理 — 所有 GPU 计算发生
        action, log_prob, value, entropy = self._real.get_action(
            x,
            deterministic=True,
            max_layers=max_layers,
            temperature=1.0,
            complexity_features=complexity_features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        # 覆写为固定值
        batch_size = x.shape[0]
        device = x.device
        action["num_layers"] = torch.full((batch_size,), self._num_layers, dtype=torch.long, device=device)
        action["requested_num_layers"] = torch.full((batch_size,), self._num_layers, dtype=torch.long, device=device)
        action["num_queries"] = torch.full((batch_size,), self._num_queries, dtype=torch.long, device=device)
        action["requested_num_queries"] = torch.full((batch_size,), self._num_queries, dtype=torch.long, device=device)
        return action, log_prob, value, entropy


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _build_model(
    model_size: str,
    base_detector_pth: str,
    device: str,
    num_classes: int = 90,
    dec_layers: int | None = None,
):
    """加载 detector 并返回其底层 LWDETR 模型。"""
    from RLUpdate.src.modeling import build_model_wrapper

    wrapper_kwargs: dict[str, Any] = {
        "num_classes": num_classes,
        "pretrain_weights": base_detector_pth,
        "device": device,
    }
    if dec_layers is not None:
        wrapper_kwargs["dec_layers"] = dec_layers
    wrapper = build_model_wrapper(model_size, **wrapper_kwargs)
    return wrapper.model.model


def _build_data_loader(
    dataset_dir: str,
    num_workers: int,
    resolution: int,
    max_samples: int,
    *,
    model_size: str,
):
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
    sampler = SequentialSampler(dataset)
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=num_workers,
    )
    return loader


def _parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one integer")
    return [int(item) for item in items]


def measure_pair_latency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_layers: int,
    num_queries: int,
    warmup: int = 200,
    measure: int = 500,
) -> dict[str, float]:
    """测量固定 (depth, query) 组合的 wall-clock latency。"""
    controller = FixedActionController(num_layers=num_layers, num_queries=num_queries).to(device)
    model.set_rl_agent(controller)
    model.eval()

    latencies: list[float] = []
    iterator = iter(loader)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for idx in range(warmup + measure):
            try:
                samples, _ = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                samples, _ = next(iterator)
            samples = samples.to(device)
            _sync()
            t0 = time.perf_counter()
            _ = model(samples)
            _sync()
            elapsed = (time.perf_counter() - t0) * 1000.0
            if idx >= warmup:
                latencies.append(elapsed)

    model.set_rl_agent(None)

    if not latencies:
        return {"mean_ms": float("nan"), "median_ms": float("nan")}
    t = torch.tensor(latencies, dtype=torch.float64)
    return {
        "mean_ms": round(float(t.mean().item()), 4),
        "median_ms": round(float(torch.median(t).item()), 4),
    }


def _build_real_controller(
    model_size: str,
    detector_hidden_dim: int,
    device: torch.device,
    *,
    dec_layers: int,
):
    """构建含完整 depth RL controller 的真实推理开销近似。

    2026-06-05:
    - 当前校准面向 StageA depth-only 路径，因此这里仅保留 depth_agent。
    - query budget 由 ShadowController 直接覆写，不额外引入 query scorer 的
      前向开销，避免高估当前版本的 controller overhead。
    - 权重随机初始化即可，因为 latency 主要由计算图结构决定，而不是参数值。
    """
    from RLUpdate.src.action_spaces import DecoderDepthActionSpace
    from RLUpdate.src.agents import IndependentDepthPPOAgent, IndependentRLController
    from RLUpdate.src.complexity import ComplexityBuckets, CountingComplexityModule

    agent_hidden_dim = max(128, detector_hidden_dim // 2)
    ccm_buckets = ComplexityBuckets()

    depth_agent = IndependentDepthPPOAgent(
        feature_dim=detector_hidden_dim,
        hidden_dim=agent_hidden_dim,
        action_space=DecoderDepthActionSpace(dec_layers=dec_layers, candidates=tuple(range(1, dec_layers + 1))),
        complexity_module=CountingComplexityModule(
            in_channels=detector_hidden_dim,
            hidden_channels=max(64, agent_hidden_dim),
            num_buckets=ccm_buckets.num_buckets,
        ),
        use_state_spatial_encoder=False,
    )
    return IndependentRLController(
        depth_agent=depth_agent,
        query_agent=None,
    )


def _measure_shadow(
    model: nn.Module,
    shadow_controller: ShadowController,
    loader: DataLoader,
    device: torch.device,
    warmup: int,
    measure: int,
) -> float:
    latencies: list[float] = []
    iterator = iter(loader)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    model.set_rl_agent(shadow_controller)
    model.eval()
    with torch.no_grad():
        for idx in range(warmup + measure):
            try:
                samples, _ = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                samples, _ = next(iterator)
            samples = samples.to(device)
            _sync()
            t0 = time.perf_counter()
            _ = model(samples)
            _sync()
            elapsed = (time.perf_counter() - t0) * 1000.0
            if idx >= warmup:
                latencies.append(elapsed)
    model.set_rl_agent(None)

    if not latencies:
        return float("nan")
    return round(float(torch.tensor(latencies, dtype=torch.float64).median().item()), 4)


def run_calibration(
    model_size: str = "base",
    base_detector_pth: str = "/home/ardeon/datasets/weights/rf-detr-base.pth",
    dataset_dir: str = "",
    depth_candidates: list[int] = None,
    query_candidates: list[int] = None,
    warmup: int = 200,
    measure: int = 500,
    device_str: str = "cuda",
    num_workers: int = 4,
    output_json: str = "latency_profile.json",
    dec_layers: int | None = 4,
) -> dict[str, Any]:
    if query_candidates is None:
        query_candidates = [128, 192, 256, 300]

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    from RLUpdate.src.modeling import get_model_spec

    model_cfg = get_model_spec(model_size).config_cls()()
    model = _build_model(model_size, base_detector_pth, str(device), dec_layers=dec_layers).to(device)
    model_dec_layers = int(getattr(getattr(model, "transformer", None), "dec_layers", model_cfg.dec_layers))
    if depth_candidates is None:
        depth_candidates = list(range(1, model_dec_layers + 1))

    print(f"Device: {device}")
    print(f"Depth candidates: {depth_candidates}")
    print(f"Query candidates: {query_candidates}")
    print(f"Loading detector: {base_detector_pth}")

    resolution = int(model_cfg.resolution)
    loader = _build_data_loader(
        dataset_dir,
        num_workers,
        resolution,
        max_samples=warmup + measure,
        model_size=model_size,
    )

    detector_hidden_dim = int(
        __import__("RLUpdate.src.modeling", fromlist=["get_model_spec"])
        .get_model_spec(model_size)
        .config_cls()()
        .hidden_dim
    )
    real_controller = _build_real_controller(
        model_size,
        detector_hidden_dim,
        device,
        dec_layers=model_dec_layers,
    ).to(device)

    raw_latency: dict[str, float] = OrderedDict()
    real_latency: dict[str, float] = OrderedDict()
    errors: list[str] = []

    for depth in depth_candidates:
        for query in query_candidates:
            key = f"{depth}_{query}"

            # 1. 纯 detector 延迟（无 controller 开销）
            print(f"  {key} raw ...", end=" ", flush=True)
            try:
                raw_result = measure_pair_latency(model, loader, device, depth, query, warmup, measure)
                raw_latency[key] = raw_result["median_ms"]
                print(f"{raw_result['median_ms']:.2f} ms", end="")
            except Exception as exc:
                errors.append(f"{key}_raw: {exc}")
                raw_latency[key] = float("nan")
                print("ERROR", end="")

            # 2. 含 controller 开销的延迟
            print(" | real ...", end=" ", flush=True)
            try:
                shadow = ShadowController(real_controller, num_layers=depth, num_queries=query).to(device)
                real_latency[key] = _measure_shadow(model, shadow, loader, device, warmup, measure)
                print(f"{real_latency[key]:.2f} ms")
            except Exception as exc:
                errors.append(f"{key}_real: {exc}")
                real_latency[key] = float("nan")
                print("ERROR")

    # 计算 controller overhead
    overhead_ms: dict[str, float] = {}
    for key in raw_latency:
        r = raw_latency.get(key, float("nan"))
        s = real_latency.get(key, float("nan"))
        if not (isinstance(r, float) and isinstance(s, float)):
            overhead_ms[key] = float("nan")
        elif r != r or s != s:  # nan check
            overhead_ms[key] = float("nan")
        else:
            overhead_ms[key] = round(s - r, 4)

    report = {
        "model_size": model_size,
        "base_detector_pth": base_detector_pth,
        "device": str(device),
        "dec_layers": model_dec_layers,
        "depth_candidates": depth_candidates,
        "query_candidates": query_candidates,
        "warmup_iters": warmup,
        "measure_iters": measure,
        "latency_profile": real_latency,
        "raw_latency": raw_latency,
        "controller_overhead_ms": overhead_ms,
        "with_controller": True,
        "errors": errors,
    }

    output_path = _resolve_path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to: {output_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate (depth, query) latency profile.")
    parser.add_argument("--model-size", type=str, default="base")
    parser.add_argument("--base-detector-pth", type=str, default="/home/ardeon/datasets/weights/rf-detr-base.pth")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--depth-candidates", type=_parse_int_list, default=None)
    parser.add_argument("--query-candidates", type=_parse_int_list, default=[128, 192, 256, 300])
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--measure", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--output-json", type=str, default="latency_profile.json")
    parser.add_argument("--dec-layers", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_calibration(
        model_size=args.model_size,
        base_detector_pth=args.base_detector_pth,
        dataset_dir=args.dataset_dir,
        depth_candidates=args.depth_candidates,
        query_candidates=args.query_candidates,
        warmup=args.warmup,
        measure=args.measure,
        device_str=args.device,
        num_workers=args.num_workers,
        output_json=args.output_json,
        dec_layers=args.dec_layers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
