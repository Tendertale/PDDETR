"""Encoder Stage 1 diagnostics entry point (D1-D6).

Usage mirrors run_encoder_stage1.py:
    python scripts/run_encoder_diagnostics.py <action> --config <json>
or only --config, taking the action from the config's "action" field.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.profiler

from rfdetr.datasets.coco_eval import CocoEvaluator
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.backbone.encoder_diagnostics import (
    TAP_SEGMENTS,
    accumulate_mlp_stats,
    capture_block_outputs,
    capture_mlp_inputs,
    control_keep_indices,
    decompose_error,
    fg_bg_rel_mse,
    solve_bias_only,
    solve_ridge,
    swap_blocks,
)
from rfdetr.models.backbone.encoder_motivation import percentile, summarize_outputs
from rfdetr.models.backbone.encoder_pruning import (
    _backbone,
    build_stage1_dense_model,
    count_encoder_parameters,
    encoder_macs,
    feature_difference,
    load_stage1_checkpoint,
    save_stage1_checkpoint,
    validate_stage1_dense_structure,
)
from rfdetr.util.experiment_tracking import log_event, log_metrics, tracked_entrypoint
from run_encoder_stage1 import (
    _configure_runtime,
    _features,
    _load_dense_model,
    _load_source,
    _require,
    _source_config,
    read_json,
    write_record,
)
from run_encoder_motivation import read_id_list
from run_encoder_pruning_probe import dataset, images_by_ids, report, write_json


ACTIONS = {"prepare-ids", "profile-ops", "measure-outputs", "layer-swap",
           "densify-control", "compensate", "make-identity-dense"}

ACTION_DIRS = {
    "prepare-ids": "ids",
    "profile-ops": "D1_profile_ops",
    "measure-outputs": "D2_outputs",
    "layer-swap": "D3_layer_swap",
    "densify-control": "D4_controls",
    "compensate": "D5_compensation",
    "make-identity-dense": "D6_A1_identity",
}

_COMMON_KEYS = {"model_checkpoint", "coco_root", "seed", "model", "runtime"}
ACTION_KEYS = {
    "prepare-ids": _COMMON_KEYS | {"ids"},
    "profile-ops": _COMMON_KEYS | {"models", "profile"},
    "measure-outputs": _COMMON_KEYS | {"models", "ids", "outputs"},
    "layer-swap": _COMMON_KEYS | {"models", "ids", "outputs", "swap"},
    "densify-control": _COMMON_KEYS | {"models", "ids", "outputs", "controls"},
    "compensate": _COMMON_KEYS | {"models", "ids", "outputs", "compensation"},
    "make-identity-dense": {"model_checkpoint", "seed", "model", "runtime"},
}


class DiagProgress:
    """Flushed, line-oriented progress for diagnostic loops."""

    def __init__(self, label: str, seconds: float = 10.0):
        self.label = label
        self.seconds = seconds
        self.started = time.perf_counter()
        self.last = 0.0

    def phase(self, text: str) -> None:
        print(f"[{self.label}] {text}", flush=True)
        log_event("diagnostics.progress", {"phase": f"{self.label}: {text}"})
        self.last = time.perf_counter()

    def image(self, variant: int, variants: int, index: int, total: int,
              extra: str = "", force: bool = False) -> None:
        now = time.perf_counter()
        if not force and index not in (1, total) and now - self.last < self.seconds:
            return
        self.last = now
        done = (variant - 1) * total + index
        overall = variants * total
        eta = ("--:--:--" if done == 0 else
               str(timedelta(seconds=int((now - self.started) / done * max(overall - done, 0)))))
        print(f"[{self.label}] variant {variant}/{variants} image {index}/{total} ETA {eta}"
              + (f" {extra}" if extra else ""), flush=True)
        prefix = f"progress.{self.label}"
        log_metrics({
            f"{prefix}.variant": variant,
            f"{prefix}.variants": variants,
            f"{prefix}.image": index,
            f"{prefix}.images_total": total,
            f"{prefix}.overall_fraction": done / overall if overall else 0.0,
            f"{prefix}.eta_seconds": max(overall - done, 0) * (now - self.started) / done if done else 0.0,
        }, step=done)


def _action_dir(config: Mapping[str, Any], action: str) -> Path:
    return Path(config["output_dir"]) / ACTION_DIRS[action]


def _snapshot(config: Mapping[str, Any], action: str) -> dict[str, Any]:
    return {key: config[key] for key in sorted(ACTION_KEYS[action]) if key in config}


def _write_snapshot(out: Path, config: Mapping[str, Any], action: str) -> None:
    write_json(out / "config_snapshot.json",
               {"action": action, "relevant": _snapshot(config, action), "config": config})


def _check_snapshot(out: Path, config: Mapping[str, Any], action: str) -> bool:
    """True when stored snapshot equals the current action-relevant config."""
    path = out / "config_snapshot.json"
    if not path.is_file():
        return False
    stored = read_json(path)
    if stored.get("action") != action or stored.get("relevant") != _snapshot(config, action):
        raise ValueError(
            f"{out} already holds {stored.get('action')!r} artifacts from a different config; "
            "delete them or use a new output_dir")
    return True


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _validate_diag_config(config: Mapping[str, Any], action: str) -> None:
    common = ["model_checkpoint", "output_dir", "seed", "model.resolution",
              "runtime.device", "runtime.precision", "runtime.allow_tf32",
              "runtime.cudnn_benchmark"]
    if action == "make-identity-dense":
        _require(config, common)
    else:
        _require(config, common + ["coco_root"])
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if int(config["model"]["resolution"]) != 576:
        raise ValueError("Diagnostics use the RF-DETR Medium resolution=576 contract")
    runtime = config["runtime"]
    if runtime["precision"] != "FP32":
        raise ValueError("Diagnostics require precision=FP32")
    if runtime["allow_tf32"] is not False or runtime["cudnn_benchmark"] is not False:
        raise ValueError("Diagnostics require TF32 and cuDNN benchmark disabled")

    def _ids(name: str, need_path: bool = True) -> None:
        section = config["ids"][name]
        _require(config, [f"ids.{name}.count", f"ids.{name}.seed"] +
                 ([f"ids.{name}.path"] if need_path else []))
        if type(section["count"]) is not int or section["count"] < 1:
            raise ValueError(f"ids.{name}.count must be a positive integer")
        if type(section["seed"]) is not int:
            raise ValueError(f"ids.{name}.seed must be an integer")

    if action == "prepare-ids":
        _require(config, ["ids.val", "ids.train_calib", "ids.train_holdout"])
        _ids("val")
        _ids("train_calib")
        _ids("train_holdout")
        return
    if action == "make-identity-dense":
        return
    _require(config, ["models"])
    models = config["models"]
    if (not isinstance(models, list) or not models
            or any(not isinstance(m, Mapping) or not m.get("id") or m.get("kind") not in {"source", "stage1"}
                   for m in models)):
        raise ValueError("models[] must be a nonempty list of {id, kind: source|stage1, path?} entries")
    if any(m["kind"] == "stage1" and not m.get("path") for m in models):
        raise ValueError("models[] stage1 entries need a checkpoint path")
    if not any(m["kind"] == "source" for m in models):
        raise ValueError("models[] must include one kind=source reference")
    if action == "profile-ops":
        _require(config, ["profile.warmup", "profile.profiled_iters", "profile.graph_iters", "profile.cpu"])
        profile = config["profile"]
        if (type(profile["warmup"]) is not int or profile["warmup"] < 0
                or type(profile["profiled_iters"]) is not int or profile["profiled_iters"] < 1
                or type(profile["graph_iters"]) is not int or profile["graph_iters"] < 0):
            raise ValueError("profile warmup/iters must be nonnegative integers and profiled_iters positive")
        return
    _require(config, ["ids.val.path", "outputs.batch_size"])
    if type(config["outputs"]["batch_size"]) is not int or config["outputs"]["batch_size"] < 1:
        raise ValueError("outputs.batch_size must be a positive integer")
    if action == "measure-outputs":
        return
    if action == "layer-swap":
        _require(config, ["swap.primary", "swap.directions"])
        swap = config["swap"]
        ids = {m["id"] for m in models}
        if swap["primary"] not in ids or (swap.get("secondary") is not None and swap["secondary"] not in ids):
            raise ValueError("swap.primary/secondary must be model ids from models[]")
        if (not isinstance(swap["directions"], list)
                or set(swap["directions"]) - {"forward", "reverse"} or not swap["directions"]):
            raise ValueError("swap.directions must list 'forward' and/or 'reverse'")
        return
    if action == "densify-control":
        _require(config, ["controls.widths_from", "controls.methods"])
        allowed = {"given", "random", "magnitude", "wanda"}
        if (not isinstance(config["controls"]["methods"], list)
                or set(config["controls"]["methods"]) - allowed or not config["controls"]["methods"]):
            raise ValueError(f"controls.methods must be a nonempty subset of {sorted(allowed)}")
        if "wanda" in config["controls"]["methods"]:
            _require(config, ["ids.train_calib.path"])
        return
    if action == "compensate":
        _require(config, ["compensation.targets", "compensation.modes",
                          "compensation.lam_rel_grid", "compensation.batch_size",
                          "ids.train_calib.path", "ids.train_holdout.path"])
        comp = config["compensation"]
        if (not isinstance(comp["modes"], list)
                or set(comp["modes"]) - {"bias", "ridge_local", "ridge_teacher"} or not comp["modes"]):
            raise ValueError("compensation.modes must be a nonempty subset of bias/ridge_local/ridge_teacher")
        if (not isinstance(comp["lam_rel_grid"], list) or not comp["lam_rel_grid"]
                or any(float(v) <= 0 for v in comp["lam_rel_grid"])):
            raise ValueError("compensation.lam_rel_grid must hold positive values")
        if type(comp["batch_size"]) is not int or comp["batch_size"] < 1:
            raise ValueError("compensation.batch_size must be a positive integer")
        return


def _load_diag_model(config: Mapping[str, Any], spec: Mapping[str, Any], device: torch.device):
    if spec.get("kind") == "source":
        model, backbone, args, _info = _load_source(config, device)
        return model, backbone, args, {"kind": "source"}
    model, backbone, args, payload = _load_dense_model(
        config, Path(str(spec["path"])), device,
        require_recovery_epochs=(int(spec["require_recovery_epochs"])
                                 if spec.get("require_recovery_epochs") is not None else None),
        loader=load_stage1_checkpoint)
    return model, backbone, args, payload


def _model_spec(config: Mapping[str, Any], model_id: str) -> Mapping[str, Any]:
    for spec in config["models"]:
        if spec["id"] == model_id:
            return spec
    raise ValueError(f"Model id not in models[]: {model_id}")


def _iter_id_batches(data, image_ids: Sequence[int], batch_size: int):
    """Yield (id_list, image_tensor, targets) for chunks of an ID list."""
    pending_ids, pending_images, pending_targets = [], [], []
    for image_id, image, target in images_by_ids(data, list(image_ids)):
        pending_ids.append(image_id)
        pending_images.append(image)
        pending_targets.append(target)
        if len(pending_ids) == batch_size:
            yield pending_ids, torch.stack(pending_images), pending_targets
            pending_ids, pending_images, pending_targets = [], [], []
    if pending_ids:
        yield pending_ids, torch.stack(pending_images), pending_targets


# ---------------------------------------------------------------- prepare-ids


def action_prepare_ids(config: Mapping[str, Any], out: Path) -> None:
    progress = DiagProgress("D-ids")
    resolution = int(config["model"]["resolution"])
    root = Path(config["coco_root"])
    specs = [
        ("val", config["ids"]["val"], "val"),
        ("train_calib", config["ids"]["train_calib"], "train"),
        ("train_holdout", config["ids"]["train_holdout"], "train"),
    ]
    paths = [Path(spec["path"]) for _name, spec, _split in specs]
    if all(path.is_file() for path in paths) and _check_snapshot(out, config, "prepare-ids"):
        progress.phase("existing ID lists match this config; nothing to do")
        return
    for name, spec, split in specs:
        if Path(spec["path"]).is_file():
            stored = read_json(Path(spec["path"]))
            if (stored.get("seed") != int(spec["seed"]) or stored.get("count") != int(spec["count"])
                    or len(stored.get("image_ids", [])) != int(spec["count"])):
                raise ValueError(
                    f"{spec['path']} was sampled with different seed/count; "
                    "delete it or use a new ids path")
            progress.phase(f"{name}: existing ID list matches seed/count; keeping it")
            continue
        progress.phase(f"sampling {name}: {spec['count']} ids from {split}2017 seed={spec['seed']}")
        data = dataset(root, split, resolution)
        pool = sorted(int(v) for v in data.ids)
        if name == "train_holdout":
            calib_path = Path(config["ids"]["train_calib"]["path"])
            if calib_path.is_file():
                pool = [v for v in pool if v not in set(read_id_list(calib_path))]
        count = int(spec["count"])
        if count > len(pool):
            raise ValueError(f"ids.{name}.count={count} exceeds the available {split} pool {len(pool)}")
        ids = sorted(random.Random(int(spec["seed"])).sample(pool, count))
        path = Path(spec["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"image_ids": ids, "split": f"{split}2017", "seed": int(spec["seed"]),
                          "count": count, "evidence": "measured"})
        report(out, "prepared_ids", name=name, count=count, path=str(path))
    _write_snapshot(out, config, "prepare-ids")


# ------------------------------------------------------------------ D1


_KERNEL_ORDER = ("gemm", "softmax", "layer_norm", "gelu", "elementwise",
                 "copy/permute/cat", "other")


def _classify_kernel(name: str) -> str:
    lowered = name.lower()
    if any(key in lowered for key in ("gemm", "sgemm", "cutlass", "ampere", "sm80", "sm89")):
        return "gemm"
    if "softmax" in lowered:
        return "softmax"
    if "layer_norm" in lowered or "layernorm" in lowered:
        return "layer_norm"
    if "gelu" in lowered:
        return "gelu"
    if "elementwise" in lowered:
        return "elementwise"
    if any(key in lowered for key in ("copy", "permute", "cat", "clone", "memcpy", "contiguous")):
        return "copy/permute/cat"
    return "other"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def action_profile_ops(config: Mapping[str, Any], out: Path, device: torch.device) -> None:
    progress = DiagProgress("D1/profile-ops")
    profile = config["profile"]
    warmup, iters, graph_iters = (int(profile["warmup"]), int(profile["profiled_iters"]),
                                  int(profile["graph_iters"]))
    resolution = int(config["model"]["resolution"])
    seed = int(config["seed"])
    cuda = device.type == "cuda"
    activities = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    variants = len(config["models"])
    for variant, spec in enumerate(config["models"], 1):
        progress.phase(f"loading model {variant}/{variants}: {spec['id']} ({spec['kind']})")
        model, _backbone_mod, _args, _payload = _load_diag_model(config, spec, device)
        backbone = _backbone(model)
        tensor = torch.randn((1, 3, resolution, resolution), dtype=torch.float32,
                             generator=torch.Generator().manual_seed(seed)).to(device)
        progress.image(variant, variants, 1, warmup + iters, extra=f"{spec['id']} warmup", force=True)
        for _ in range(warmup):
            backbone(tensor)
        _sync_device(device)
        if cuda:
            start_evt, end_evt = torch.cuda.Event(True), torch.cuda.Event(True)
            start_evt.record()
            for _ in range(iters):
                backbone(tensor)
            end_evt.record()
            _sync_device(device)
            wall_ms = start_evt.elapsed_time(end_evt)
        else:
            started = time.perf_counter()
            for _ in range(iters):
                backbone(tensor)
            wall_ms = (time.perf_counter() - started) * 1000.0
        with torch.profiler.profile(activities=activities) as prof:
            for _ in range(iters):
                backbone(tensor)
            _sync_device(device)
        categories = {name: 0.0 for name in _KERNEL_ORDER}
        kernel_total = 0.0
        for event in prof.key_averages():
            micros = float(getattr(event, "self_device_time_total", 0.0) if cuda
                           else getattr(event, "self_cpu_time_total", 0.0))
            if micros <= 0:
                continue
            category = _classify_kernel(event.key)
            ms = micros / 1000.0
            categories[category] += ms
            kernel_total += ms
            rows.append({"model_id": spec["id"], "kernel": event.key, "category": category,
                         "self_ms_total": ms, "calls": int(event.count), "evidence": "measured"})
        progress.image(variant, variants, warmup + iters, warmup + iters,
                       extra=f"{spec['id']} eager done", force=True)
        graph_ms = None
        if cuda and graph_iters > 0:
            progress.phase(f"{spec['id']} CUDA graph capture + {graph_iters} replays")
            static = tensor.clone()
            side = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    backbone(static)
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                backbone(static)
            for _ in range(3):
                graph.replay()
            _sync_device(device)
            start_evt, end_evt = torch.cuda.Event(True), torch.cuda.Event(True)
            start_evt.record()
            for _ in range(graph_iters):
                graph.replay()
            end_evt.record()
            _sync_device(device)
            graph_ms = start_evt.elapsed_time(end_evt) / graph_iters
        summaries[spec["id"]] = {
            "eager_ms_per_iter": wall_ms / iters,
            "kernel_ms_total": kernel_total / iters,
            "idle_gap_ms_per_iter": (wall_ms - kernel_total) / iters,
            "graph_ms_per_iter": graph_ms,
            "categories_ms_per_iter": {key: value / iters for key, value in categories.items()},
            "encoder_covered_macs": encoder_macs(backbone, (resolution, resolution))["covered_macs"],
        }
        del model, backbone, tensor
        if cuda:
            torch.cuda.empty_cache()
    with (out / "kernels.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            write_record(stream, row)
    reference = next((spec["id"] for spec in config["models"] if spec["kind"] == "source"), None)
    ratios = {}
    if reference is not None and reference in summaries:
        base = summaries[reference]
        for model_id, summary in summaries.items():
            if model_id == reference:
                continue
            ratios[model_id] = {
                "eager_ratio": summary["eager_ms_per_iter"] / base["eager_ms_per_iter"],
                "graph_ratio": (None if summary["graph_ms_per_iter"] is None
                                else summary["graph_ms_per_iter"] / base["graph_ms_per_iter"]),
                "category_ratios": {
                    key: (summary["categories_ms_per_iter"][key] / base["categories_ms_per_iter"][key]
                          if base["categories_ms_per_iter"][key] > 0 else None)
                    for key in _KERNEL_ORDER},
            }
    write_json(out / "profile_ops_summary.json",
               {"reference": reference, "models": summaries, "ratios_vs_reference": ratios,
                "profile": profile, "iters": iters, "evidence": "measured"})
    lines = ["# D1 kernel breakdown", "",
             "| model | eager ms | kernel ms | idle gap | graph ms |", "|---|---:|---:|---:|---:|"]
    for model_id, summary in summaries.items():
        lines.append(f"| {model_id} | {summary['eager_ms_per_iter']:.3f} | "
                     f"{summary['kernel_ms_total']:.3f} | {summary['idle_gap_ms_per_iter']:.3f} | "
                     f"{summary['graph_ms_per_iter']} |")
    for model_id, ratio in ratios.items():
        lines += ["", f"## {model_id} vs {reference}",
                  f"- eager ratio {ratio['eager_ratio']:.4f}, graph ratio {ratio['graph_ratio']}",
                  "- category ratios: " + ", ".join(
                      f"{k}={v:.4f}" if v is not None else f"{k}=n/a"
                      for k, v in ratio["category_ratios"].items())]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ D2


@torch.no_grad()
def _tap_block_rows(student, student_bb, teacher, teacher_bb, data, image_ids, device,
                    batch_size: int, model_id: str, progress: DiagProgress,
                    variant: int, variants: int, want_blocks: bool = True,
                    want_fg: bool = True) -> list[dict[str, Any]]:
    """Per-image tap and block error rows for one student/teacher pair."""
    s_store, s_handles = capture_block_outputs(student_bb)
    t_store, t_handles = capture_block_outputs(teacher_bb)
    rows: list[dict[str, Any]] = []
    try:
        index = 0
        for id_batch, images, targets in _iter_id_batches(data, image_ids, batch_size):
            s_store.clear()
            t_store.clear()
            batch = images.to(device)
            student_feats = _features(student_bb(batch))
            teacher_feats = _features(teacher_bb(batch))
            seqs_per_image = s_store[0].shape[0] // images.shape[0]
            for b, (image_id, target) in enumerate(zip(id_batch, targets)):
                index += 1
                for tap, (s_map, t_map) in enumerate(zip(student_feats, teacher_feats)):
                    diff = feature_difference(
                        [t_map[b:b + 1]], [s_map[b:b + 1]])[0]
                    dec = decompose_error(s_map[b], t_map[b], token_dim_last=False)
                    row = {"model_id": model_id, "image_id": image_id, "kind": "tap",
                           "index": tap, "output": tap, "nrmse": diff["nrmse"],
                           "cosine": diff["cosine"], "rel_mse": dec["rel_mse"],
                           "mean_fraction": dec["mean_fraction"], "evidence": "measured"}
                    if want_fg:
                        row.update(fg_bg_rel_mse(s_map[b], t_map[b], target.get("boxes")))
                    rows.append(row)
                if want_blocks:
                    for block in s_store:
                        s_block = s_store[block][b * seqs_per_image:(b + 1) * seqs_per_image]
                        t_block = t_store[block][b * seqs_per_image:(b + 1) * seqs_per_image]
                        dec = decompose_error(s_block.reshape(-1, s_block.shape[-1]),
                                              t_block.reshape(-1, t_block.shape[-1]),
                                              token_dim_last=True)
                        rows.append({"model_id": model_id, "image_id": image_id, "kind": "block",
                                     "index": block, "nrmse": dec["nrmse"], "cosine": dec["cosine"],
                                     "rel_mse": dec["rel_mse"], "mean_fraction": dec["mean_fraction"],
                                     "evidence": "measured"})
                progress.image(variant, variants, index, len(image_ids),
                               extra=f"model={model_id} last_image={image_id}")
    finally:
        for handle in s_handles + t_handles:
            handle.remove()
    return rows


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tap_rows = [{"output": row["index"], "image_id": row["image_id"],
                 "nrmse": row["nrmse"], "cosine": row["cosine"]}
                for row in rows if row["kind"] == "tap"]
    summary: dict[str, Any] = {}
    if tap_rows:
        summary["tap"] = summarize_outputs(tap_rows)
        for key in ("rel_mse_fg", "rel_mse_bg", "mean_fraction", "rel_mse"):
            values = [row[key] for row in rows if row["kind"] == "tap" and row.get(key) is not None]
            if values:
                summary[f"tap_{key}_median"] = statistics.median(values)
    block_rows = [row for row in rows if row["kind"] == "block"]
    if block_rows:
        blocks = []
        previous = None
        for block in sorted({int(row["index"]) for row in block_rows}):
            values = [float(row["nrmse"]) for row in block_rows if int(row["index"]) == block]
            median = statistics.median(values)
            blocks.append({"block": block, "nrmse_median": median,
                           "nrmse_p95": percentile(values, .95),
                           "growth": None if previous is None else median - previous})
            previous = median
        summary["blocks"] = blocks
    return summary


def action_measure_outputs(config: Mapping[str, Any], out: Path, device: torch.device) -> None:
    progress = DiagProgress("D2/measure-outputs")
    if (out / "outputs.jsonl").is_file() and (out / "outputs_summary.json").is_file() \
            and _check_snapshot(out, config, "measure-outputs"):
        progress.phase("outputs.jsonl already matches this config; skipping")
        return
    image_ids = read_id_list(Path(config["ids"]["val"]["path"]))
    data = dataset(Path(config["coco_root"]), "val", int(config["model"]["resolution"]))
    batch_size = int(config["outputs"]["batch_size"])
    want_blocks = bool(config["outputs"].get("blocks", True))
    want_fg = bool(config["outputs"].get("fg_bg", True))
    source_spec = next(spec for spec in config["models"] if spec["kind"] == "source")
    progress.phase(f"loading teacher {source_spec['id']}")
    teacher, teacher_bb, _t_args, _t_payload = _load_diag_model(config, source_spec, device)
    students = [spec for spec in config["models"] if spec["kind"] == "stage1"]
    variants = len(students)
    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"image_ids": image_ids, "batch_size": batch_size,
                               "models": {}}
    with (out / "outputs.jsonl").open("w", encoding="utf-8") as stream:
        for variant, spec in enumerate(students, 1):
            progress.phase(f"loading student {variant}/{variants}: {spec['id']}")
            student, student_bb, _s_args, _s_payload = _load_diag_model(config, spec, device)
            rows = _tap_block_rows(student, student_bb, teacher, teacher_bb, data, image_ids,
                                   device, batch_size, spec["id"], progress, variant, variants,
                                   want_blocks=want_blocks, want_fg=want_fg)
            for row in rows:
                write_record(stream, row)
            all_rows.extend(rows)
            summary["models"][spec["id"]] = _summarize_rows(rows)
            del student, student_bb
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_json(out / "outputs_summary.json", summary | {"evidence": "measured"})
    _write_snapshot(out, config, "measure-outputs")
    progress.phase("measure-outputs complete")


# ------------------------------------------------------------------ D3/D4/D5 shared


@torch.no_grad()
def _measure_ap(model, args, data, count: int, device, output: Path, label: str,
                image_ids: Sequence[int] | None, progress: DiagProgress,
                variant: int, variants: int, total: int) -> dict[str, Any]:
    """measure_ap equivalent with per-image terminal progress lines."""
    model.eval()
    _, postprocessors = build_criterion_and_postprocessors(args)
    evaluator = CocoEvaluator(data.coco, ("bbox",), max_dets=100)
    ids = []
    file_label = label.replace(":", "_")
    with (output / f"{file_label}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        index = 0
        selected = images_by_ids(data, list(image_ids)) if image_ids is not None else (
            (int(target["image_id"]), image, target)
            for image, target in (data[i] for i in range(min(count, len(data)))))
        for image_id, image, target in selected:
            index += 1
            predictions = model(image.unsqueeze(0).to(device))
            results = postprocessors(predictions, target["orig_size"].unsqueeze(0).to(device))
            result = {key: value.detach().cpu() for key, value in results[0].items()}
            for row in evaluator.prepare_for_coco_detection({image_id: result}):
                stream.write(json.dumps(row) + "\n")
            evaluator.update({image_id: result})
            ids.append(image_id)
            progress.image(variant, variants, index, total, extra=f"ap:{label}")
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.coco_eval["bbox"].stats
    indices = {"AP": 0, "AP50": 1, "AP75": 2, "APS": 3, "APM": 4, "APL": 5, "AR100": 8}
    return {"metrics": {name: float(stats[i]) * 100 if stats[i] >= 0 else None
                        for name, i in indices.items()},
            "image_ids": ids, "sample_count": len(ids), "scale": "0-100", "max_dets": 100,
            "split": "val2017", "full_coco_val2017": len(ids) == len(data) == 5000}


def _tap_eval(student, student_bb, teacher, teacher_bb, val_data, val_ids, device,
              batch_size: int, model_id: str, progress: DiagProgress,
              variant: int, variants: int) -> dict[str, Any]:
    rows = _tap_block_rows(student, student_bb, teacher, teacher_bb, val_data, val_ids,
                           device, batch_size, model_id, progress, variant, variants,
                           want_blocks=False, want_fg=False)
    return _summarize_rows(rows)


def _dense_payload_for(config: Mapping[str, Any], source, dense, plan,
                       device: torch.device, extra: Mapping[str, Any]) -> dict[str, Any]:
    dense_bb = _backbone(dense)
    source_bb = _backbone(source)
    attentions = [layer.attention.attention for layer in dense_bb.encoder.layer]
    payload = {
        "format_version": 1,
        "stage": "stage1_dense_unrecovered",
        "source_model_name": "RF-DETR Medium / DINOv2 Small",
        "source_model_config": _source_config(config, device),
        "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
        "dense_plan": plan,
        "per_layer_original_width": [int(layer.mlp.fc1.out_features)
                                     for layer in source_bb.encoder.layer],
        "per_layer_dense_width": [int(layer.mlp.fc1.out_features)
                                  for layer in dense_bb.encoder.layer],
        "per_layer_original_keep_indices": {str(block): list(spec["mlp"])
                                            for block, spec in plan.items()},
        "fixed_head_count": [a.num_attention_heads for a in attentions],
        "fixed_head_indices": [list(range(a.num_attention_heads)) for a in attentions],
        "qk_widths": [a.qk_head_size for a in attentions],
        "v_widths": [a.value_head_size for a in attentions],
        "P0": count_encoder_parameters(source_bb),
        "P1": count_encoder_parameters(dense_bb),
        "recovery_state": "unrecovered",
    }
    payload.update(extra)
    return payload


def _variant_eval_and_row(out: Path, config: Mapping[str, Any], model, args, teacher,
                          teacher_bb, val_data, val_ids, device, label: str,
                          progress: DiagProgress, variant: int, variants: int,
                          base: Mapping[str, Any]) -> dict[str, Any]:
    progress.phase(f"{label}: full val2017 AP")
    ap = _measure_ap(model, args, val_data, len(val_data), device, out, label,
                     None, progress, variant, variants, len(val_data))
    progress.phase(f"{label}: tap metrics on {len(val_ids)} val images")
    taps = _tap_eval(model, _backbone(model), teacher, teacher_bb, val_data, val_ids,
                     device, int(config["outputs"]["batch_size"]), label, progress,
                     variant, variants)
    model_id = str(base.get("model_id", label))
    return {**dict(base), "ap": ap["metrics"]["AP"], "ap_metrics": ap["metrics"],
            "full_coco_val2017": ap["full_coco_val2017"], "tap": taps.get("tap"),
            "tap_summary": taps, "model_id": model_id, "evidence": "measured"}


# ------------------------------------------------------------------ D3


def action_layer_swap(config: Mapping[str, Any], out: Path, device: torch.device) -> None:
    progress = DiagProgress("D3/layer-swap")
    results_path = out / "results.jsonl"
    done = {row["variant"] for row in _read_jsonl(results_path)}
    _check_snapshot(out, config, "layer-swap")
    swap = config["swap"]
    image_ids = read_id_list(Path(config["ids"]["val"]["path"]))
    data = dataset(Path(config["coco_root"]), "val", int(config["model"]["resolution"]))
    source_spec = next(spec for spec in config["models"] if spec["kind"] == "source")
    progress.phase("loading teacher/source detector")
    teacher, teacher_bb, args, _payload = _load_diag_model(config, source_spec, device)
    targets = [swap["primary"]] + ([swap["secondary"]] if swap.get("secondary") else [])
    variants: list[dict[str, Any]] = []
    for model_id in targets:
        role = "primary" if model_id == swap["primary"] else "secondary"
        for direction in swap["directions"]:
            for name, blocks in TAP_SEGMENTS.items():
                variants.append({"variant": f"{model_id}:{direction}:{name}",
                                 "model_id": model_id, "role": role,
                                 "direction": direction, "segment": name, "blocks": blocks})
        if swap.get("single_block_reverse") and role == "primary":
            for block in range(12):
                variants.append({"variant": f"{model_id}:reverse:block{block}",
                                 "model_id": model_id, "role": role, "direction": "reverse",
                                 "segment": f"block{block}", "blocks": [block]})
    students: dict[str, Any] = {}
    for model_id in targets:
        progress.phase(f"loading student {model_id}")
        students[model_id] = _load_diag_model(config, _model_spec(config, model_id), device)
    remaining = [v for v in variants if v["variant"] not in done]
    progress.phase(f"{len(variants)} swap variants, {len(done)} already done, "
                   f"{len(remaining)} to run")
    with results_path.open("a", encoding="utf-8") as stream:
        for index, variant in enumerate(variants, 1):
            if variant["variant"] in done:
                continue
            student, _s_bb, _s_args, _s_payload = students[variant["model_id"]]
            if variant["direction"] == "forward":
                target_model, donor = copy.deepcopy(student), teacher
            else:
                target_model, donor = copy.deepcopy(teacher), student
            swap_blocks(target_model, donor, variant["blocks"])
            row = _variant_eval_and_row(
                out, config, target_model, args, teacher, teacher_bb, data, image_ids,
                device, variant["variant"], progress, index, len(variants),
                {key: variant[key] for key in ("variant", "model_id", "role",
                                               "direction", "segment", "blocks")})
            row["note"] = "per-segment delta AP values are not additive"
            write_record(stream, row)
            del target_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _write_snapshot(out, config, "layer-swap")
    lines = ["# D3 layer-swap", "",
             "各段 ΔAP 不可加，不应期望它们加起来等于总掉点。", "",
             "| variant | direction | segment | AP |", "|---|---|---|---:|"]
    for row in _read_jsonl(results_path):
        lines.append(f"| {row['variant']} | {row['direction']} | {row['segment']} | {row['ap']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ D4


_CONTROL_IDS = {"given": "C0", "random": "C1", "magnitude": "C2", "wanda": "C3"}


@torch.no_grad()
def _wanda_act_norms(backbone, data, image_ids, device, batch_size: int,
                     progress: DiagProgress) -> dict[int, torch.Tensor]:
    """Per-channel L2 norms of post-activation MLP features on calibration ids."""
    sums: dict[int, torch.Tensor] = {}
    handles = []
    for index, layer in enumerate(backbone.encoder.layer):
        def capture(_m, _i, out, i=index):
            value = out.detach().to(torch.float64).reshape(-1, out.shape[-1])
            sums[i] = value.square().sum(dim=0).cpu() if i not in sums else sums[i] + value.square().sum(dim=0).cpu()
        handles.append(layer.mlp.activation.register_forward_hook(capture))
    try:
        count = 0
        for _ids, images, _targets in _iter_id_batches(data, image_ids, batch_size):
            count += len(_ids)
            backbone(images.to(device))
            progress.image(1, 1, count, len(image_ids), extra="wanda activation stats")
    finally:
        for handle in handles:
            handle.remove()
    return {i: value.sqrt() for i, value in sums.items()}


def action_densify_control(config: Mapping[str, Any], out: Path, device: torch.device) -> None:
    progress = DiagProgress("D4/densify-control")
    results_path = out / "results.jsonl"
    done = {row["control"] for row in _read_jsonl(results_path)}
    _check_snapshot(out, config, "densify-control")
    controls = config["controls"]
    widths_summary = read_json(Path(controls["widths_from"]))
    widths = [int(v) for v in widths_summary["per_layer_dense_width"]]
    given_raw = widths_summary.get("dense_plan")
    given_plan = ({int(block): {"mlp": [int(v) for v in spec["mlp"]]}
                   for block, spec in given_raw.items()} if given_raw else None)
    image_ids = read_id_list(Path(config["ids"]["val"]["path"]))
    data = dataset(Path(config["coco_root"]), "val", int(config["model"]["resolution"]))
    source_spec = next(spec for spec in config["models"] if spec["kind"] == "source")
    progress.phase("loading source detector")
    source, source_bb, args, _payload = _load_diag_model(config, source_spec, device)
    variants: list[dict[str, Any]] = []
    for method in controls["methods"]:
        seeds = ([int(s) for s in controls.get("random_seeds", [20261019])]
                 if method == "random" else [None])
        for position, seed in enumerate(seeds):
            control = _CONTROL_IDS[method] + (f"_s{seed}" if method == "random" and position else "")
            variants.append({"control": control, "method": method, "seed": seed})
    act_norms = None
    if any(v["method"] == "wanda" for v in variants):
        calib_ids = read_id_list(Path(config["ids"]["train_calib"]["path"]))
        train_data = dataset(Path(config["coco_root"]), "train",
                             int(config["model"]["resolution"]))
        progress.phase(f"wanda activation stats on {len(calib_ids)} train images")
        act_norms = _wanda_act_norms(source_bb, train_data, calib_ids, device,
                                     int(config["outputs"]["batch_size"]), progress)
    teacher, teacher_bb = source, source_bb
    with results_path.open("a", encoding="utf-8") as stream:
        for index, variant in enumerate(variants, 1):
            if variant["control"] in done:
                continue
            progress.phase(f"control {index}/{len(variants)}: {variant['control']} "
                           f"({variant['method']}, seed={variant['seed']})")
            plan = control_keep_indices(source_bb, widths, variant["method"],
                                        seed=variant["seed"], act_norms=act_norms,
                                        given_plan=given_plan)
            dense = copy.deepcopy(source)
            build_stage1_dense_model(dense, plan)
            validate_stage1_dense_structure(source, dense, plan)
            control_dir = out / f"control_{variant['control']}"
            control_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = control_dir / "stage1_dense_unrecovered.pth"
            payload = _dense_payload_for(config, source, dense, plan, device,
                                         {"control_method": variant["method"],
                                          "control_seed": variant["seed"],
                                          "control_id": variant["control"]})
            save_stage1_checkpoint(str(checkpoint), dense, payload)
            row = _variant_eval_and_row(
                out, config, dense, args, teacher, teacher_bb, data, image_ids, device,
                variant["control"], progress, index, len(variants),
                {"control": variant["control"], "method": variant["method"],
                 "seed": variant["seed"], "checkpoint": str(checkpoint.resolve()),
                 "widths": widths})
            write_record(stream, row)
            del dense
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _write_snapshot(out, config, "densify-control")


# ------------------------------------------------------------------ D5


def _removed_indices(full: int, keep: Sequence[int]) -> list[int]:
    return sorted(set(range(full)) - set(int(v) for v in keep))


@torch.no_grad()
def _holdout_layer_nrmse(student_bb, teacher_bb, layer_index: int, mode: str,
                         src_layer, student_layer,
                         candidates: list[tuple[str, torch.Tensor, torch.Tensor]],
                         data, image_ids, device, batch_size: int,
                         progress: DiagProgress, variant: int, variants: int) -> dict[str, float]:
    """Holdout NRMSE of each candidate fc2 (and the current one) for one layer."""
    s_cap, s_handles = capture_mlp_inputs(student_bb, [layer_index])
    t_cap, t_handles = capture_mlp_inputs(teacher_bb, [layer_index]) if mode == "ridge_teacher" else ({}, [])
    sse = {name: 0.0 for name, _w, _b in candidates}
    sst = 0.0
    before_sse = 0.0
    count = 0
    try:
        for _ids, images, _targets in _iter_id_batches(data, image_ids, batch_size):
            count += len(_ids)
            batch = images.to(device)
            s_cap.clear()
            t_cap.clear()
            student_bb(batch)
            xs = s_cap[layer_index].to(torch.float64).reshape(-1, s_cap[layer_index].shape[-1])
            h_keep = student_layer.mlp.activation(torch.nn.functional.linear(
                xs, student_layer.mlp.fc1.weight.detach().to(torch.float64),
                student_layer.mlp.fc1.bias.detach().to(torch.float64)))
            if mode == "ridge_teacher":
                teacher_bb(batch)
                xt = t_cap[layer_index]
                y = teacher_bb.encoder.layer[layer_index].mlp(xt).detach().to(torch.float64).reshape(-1, xt.shape[-1])
            else:
                src = src_layer.mlp
                h_src = src.activation(torch.nn.functional.linear(
                    xs, src.fc1.weight.detach().to(torch.float64),
                    src.fc1.bias.detach().to(torch.float64)))
                y = torch.nn.functional.linear(
                    h_src, src.fc2.weight.detach().to(torch.float64),
                    src.fc2.bias.detach().to(torch.float64))
            for name, weight, bias in candidates:
                pred = torch.nn.functional.linear(h_keep, weight.to(torch.float64),
                                                  bias.to(torch.float64))
                sse[name] += float((pred - y).square().sum())
            before_pred = torch.nn.functional.linear(
                h_keep, student_layer.mlp.fc2.weight.detach().to(torch.float64),
                student_layer.mlp.fc2.bias.detach().to(torch.float64))
            before_sse += float((before_pred - y).square().sum())
            sst += float(y.square().sum())
            progress.image(variant, variants, count, len(image_ids),
                           extra=f"holdout layer {layer_index}")
    finally:
        for handle in s_handles + t_handles:
            handle.remove()
    eps = 1e-12
    result = {"before": math.sqrt(before_sse / max(sst, eps))}
    result.update({name: math.sqrt(value / max(sst, eps)) for name, value in sse.items()})
    return result


def action_compensate(config: Mapping[str, Any], out: Path, device: torch.device) -> None:
    progress = DiagProgress("D5/compensate")
    results_path = out / "results.jsonl"
    done = {row["variant"] for row in _read_jsonl(results_path)}
    _check_snapshot(out, config, "compensate")
    comp = config["compensation"]
    root = Path(config["output_dir"])
    image_ids = read_id_list(Path(config["ids"]["val"]["path"]))
    calib_ids = read_id_list(Path(config["ids"]["train_calib"]["path"]))
    holdout_ids = read_id_list(Path(config["ids"]["train_holdout"]["path"]))
    resolution = int(config["model"]["resolution"])
    data = dataset(Path(config["coco_root"]), "val", resolution)
    train_data = dataset(Path(config["coco_root"]), "train", resolution)
    batch_size = int(comp["batch_size"])
    source_spec = next(spec for spec in config["models"] if spec["kind"] == "source")
    progress.phase("loading teacher/source detector")
    teacher, teacher_bb, args, _payload = _load_diag_model(config, source_spec, device)

    def _target_checkpoint(name: str) -> Path:
        if name.startswith("C") and name[1:].isdigit():
            return root / "D4_controls" / f"control_{name}" / "stage1_dense_unrecovered.pth"
        spec = _model_spec(config, name)
        if spec["kind"] != "stage1":
            raise ValueError(f"compensation target {name} must be a control or a stage1 model")
        return Path(str(spec["path"]))

    variants = [(target, mode) for target in comp["targets"] for mode in comp["modes"]]
    with results_path.open("a", encoding="utf-8") as stream:
        for index, (target, mode) in enumerate(variants, 1):
            variant_id = f"{target}:{mode}"
            if variant_id in done:
                continue
            checkpoint = _target_checkpoint(target)
            progress.phase(f"variant {index}/{len(variants)}: {variant_id} from {checkpoint}")
            student, student_bb, _s_args, payload = _load_dense_model(
                config, checkpoint, device, loader=load_stage1_checkpoint)
            plan = {int(block): {"mlp": [int(v) for v in spec["mlp"]]}
                    for block, spec in payload["dense_plan"].items()}
            layer_rows = []
            for layer_index in range(len(student_bb.encoder.layer)):
                src_layer = teacher_bb.encoder.layer[layer_index]
                student_layer = student_bb.encoder.layer[layer_index]
                full = int(src_layer.mlp.fc1.out_features)
                keep_list = plan[layer_index]["mlp"]
                keep_t = torch.tensor(keep_list, dtype=torch.long)
                removed_t = torch.tensor(_removed_indices(full, keep_list), dtype=torch.long)
                progress.phase(f"{variant_id} layer {layer_index + 1}/12 calibrating on "
                               f"{len(calib_ids)} train images")
                s_cap, s_handles = capture_mlp_inputs(student_bb, [layer_index])
                t_cap, t_handles = (capture_mlp_inputs(teacher_bb, [layer_index])
                                    if mode == "ridge_teacher" else ({}, []))
                stats = None
                count = 0
                try:
                    for _ids, images, _targets in _iter_id_batches(
                            train_data, calib_ids, batch_size):
                        count += len(_ids)
                        batch = images.to(device)
                        s_cap.clear()
                        t_cap.clear()
                        student_bb(batch)
                        if mode == "ridge_teacher":
                            teacher_bb(batch)
                            target_y = teacher_bb.encoder.layer[layer_index].mlp(t_cap[layer_index])
                        else:
                            target_y = None
                        stats = accumulate_mlp_stats(
                            stats, s_cap[layer_index], src_layer.mlp.fc1, src_layer.mlp.fc2,
                            src_layer.mlp.activation, keep_t, removed_t, target_y)
                        progress.image(index, len(variants), count, len(calib_ids),
                                       extra=f"calib layer {layer_index}")
                finally:
                    for handle in s_handles + t_handles:
                        handle.remove()
                if stats is None or stats.count == 0:
                    raise RuntimeError("No calibration statistics were accumulated")
                if mode == "bias":
                    weight, bias = solve_bias_only(src_layer.mlp.fc2, keep_t, removed_t,
                                                   stats.removed_mean)
                    candidates = [("bias", weight, bias)]
                    lam = None
                else:
                    candidates = [(f"{lam_rel:g}", *solve_ridge(stats, float(lam_rel)))
                                  for lam_rel in comp["lam_rel_grid"]]
                progress.phase(f"{variant_id} layer {layer_index + 1}/12 lambda selection on "
                               f"{len(holdout_ids)} holdout images")
                scores = _holdout_layer_nrmse(
                    student_bb, teacher_bb, layer_index, mode, src_layer, student_layer,
                    candidates, train_data, holdout_ids, device, batch_size,
                    progress, index, len(variants))
                if mode == "bias":
                    weight, bias = candidates[0][1], candidates[0][2]
                    chosen = "bias"
                else:
                    chosen = min((name for name, _w, _b in candidates),
                                 key=lambda name: scores[name])
                    weight, bias = next((w, b) for name, w, b in candidates if name == chosen)
                    lam = float(chosen)
                fc2 = student_layer.mlp.fc2
                if fc2.weight.shape != weight.shape or fc2.bias.shape != bias.shape:
                    raise RuntimeError(f"Compensation shape mismatch at layer {layer_index}")
                with torch.no_grad():
                    fc2.weight.copy_(weight.to(fc2.weight.device, fc2.weight.dtype))
                    fc2.bias.copy_(bias.to(fc2.bias.device, fc2.bias.dtype))
                layer_rows.append({"layer": layer_index, "lam_rel": lam, "chosen": chosen,
                                   "holdout_nrmse_before": scores["before"],
                                   "holdout_nrmse_after": scores[chosen]})
                progress.phase(f"{variant_id} layer {layer_index + 1}/12 solved "
                               f"(nrmse {scores['before']:.4f} -> {scores[chosen]:.4f})")
            comp_dir = out / f"comp_{target}_{mode}"
            comp_dir.mkdir(parents=True, exist_ok=True)
            comp_path = comp_dir / "stage1_dense_unrecovered.pth"
            comp_payload = dict(payload)
            comp_payload.update({
                "stage": "stage1_dense_unrecovered",
                "recovery_state": "unrecovered",
                "control_method": f"compensate_{mode}",
                "base_checkpoint": str(checkpoint.resolve()),
                "compensation": {"mode": mode, "target": target,
                                 "layers": layer_rows,
                                 "lam_rel_grid": [float(v) for v in comp["lam_rel_grid"]],
                                 "calib_image_count": len(calib_ids),
                                 "holdout_image_count": len(holdout_ids)},
            })
            for key in ("optimizer_state", "scheduler_state", "rng_state"):
                comp_payload.pop(key, None)
            save_stage1_checkpoint(str(comp_path), student, comp_payload)
            row = _variant_eval_and_row(
                out, config, student, args, teacher, teacher_bb, data, image_ids, device,
                variant_id, progress, index, len(variants),
                {"variant": variant_id, "target": target, "mode": mode,
                 "checkpoint": str(comp_path.resolve()), "layers": layer_rows})
            write_record(stream, row)
            del student, student_bb
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _write_snapshot(out, config, "compensate")


# ------------------------------------------------------------------ D6


def action_make_identity_dense(config: Mapping[str, Any], out: Path, device: torch.device) -> None:
    progress = DiagProgress("D6/make-identity-dense")
    checkpoint = out / "stage1_dense_unrecovered.pth"
    if checkpoint.is_file() and _check_snapshot(out, config, "make-identity-dense"):
        progress.phase("identity dense checkpoint already matches this config; skipping")
        return
    progress.phase("loading source detector")
    model, backbone, _args, _info = _load_source(config, device)
    widths = [int(layer.mlp.fc1.out_features) for layer in backbone.encoder.layer]
    if len(widths) != 12 or any(width != 1536 for width in widths):
        raise ValueError("Identity dense expects twelve original 1536-wide MLP layers")
    p0 = count_encoder_parameters(backbone)
    attentions = [layer.attention.attention for layer in backbone.encoder.layer]
    payload = {
        "format_version": 1,
        "stage": "stage1_dense_unrecovered",
        "source_model_name": "RF-DETR Medium / DINOv2 Small",
        "source_model_config": _source_config(config, device),
        "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
        "dense_plan": {},
        "per_layer_original_width": widths,
        "per_layer_dense_width": widths,
        "fixed_head_count": [a.num_attention_heads for a in attentions],
        "fixed_head_indices": [list(range(a.num_attention_heads)) for a in attentions],
        "qk_widths": [a.qk_head_size for a in attentions],
        "v_widths": [a.value_head_size for a in attentions],
        "P0": p0,
        "P1": p0,
        "recovery_state": "unrecovered",
        "control_method": "identity_A1",
    }
    save_stage1_checkpoint(str(checkpoint), model, payload)
    reloaded, _rb, _rargs, reload_payload = _load_dense_model(config, checkpoint, device)
    write_json(out / "identity_dense_reload.json", {
        "checkpoint": str(checkpoint.resolve()), "strict_load": True,
        "stage": reload_payload["stage"], "P0": p0, "P1": p0, "evidence": "measured"})
    _write_snapshot(out, config, "make-identity-dense")
    progress.phase(f"wrote {checkpoint} (P0=P1={p0})")


# ------------------------------------------------------------------ main


@tracked_entrypoint("run_encoder_diagnostics")
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", help="Action or, for JSON action mode, a config file path")
    parser.add_argument("config_positional", nargs="?", help="Config path after an explicit action")
    parser.add_argument("--config", type=Path, help="Unified diagnostics JSON config")
    cli = parser.parse_args()
    config_path = cli.config
    action = None
    if cli.command in ACTIONS:
        action = cli.command
        config_path = config_path or (Path(cli.config_positional) if cli.config_positional else None)
    elif cli.command is not None:
        config_path = config_path or Path(cli.command)
        if cli.config_positional is not None:
            parser.error("Use an action followed by a config path, or pass only the config path")
    if config_path is None:
        parser.error("Provide an action and --config, or provide a config file path")
    config = read_json(config_path)
    action = action or str(config.get("action", ""))
    if action not in ACTIONS:
        parser.error(f"Unknown diagnostics action: {action!r}")
    _validate_diag_config(config, action)
    out = _action_dir(config, action)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "command.json", {"action": action, "config_path": str(config_path.resolve()),
                                      "command_line": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "evidence_note": "Code execution does not imply experiment acceptance"})
    report(out, "running", action=action)
    try:
        device, _seed = _configure_runtime(config)
        if action == "prepare-ids":
            action_prepare_ids(config, out)
        elif action == "profile-ops":
            action_profile_ops(config, out, device)
        elif action == "measure-outputs":
            action_measure_outputs(config, out, device)
        elif action == "layer-swap":
            action_layer_swap(config, out, device)
        elif action == "densify-control":
            action_densify_control(config, out, device)
        elif action == "compensate":
            action_compensate(config, out, device)
        else:
            action_make_identity_dense(config, out, device)
        report(out, "completed", action=action)
    except Exception as error:
        report(out, "failed", action=action, error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
