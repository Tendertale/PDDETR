"""Run Stage 2 attention one-shot pruning: LUT, calibration, allocation, densify, recover."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from rfdetr.models.backbone.encoder_attention_budget import (
    AttentionWidthLatencyLUT,
    NormalizedMultiBatchAttentionLUT,
    allocate_attention_budget,
    allocate_latency_constrained,
    uniform_allocation,
    attention_mac_reduction_estimate,
    attention_unit_costs,
    option_sensitivity,
)
from rfdetr.models.backbone.encoder_budget_allocator import rebudget_stage2
from rfdetr.models.backbone.encoder_compensation import refit_attention_output_sequential
from rfdetr.models.backbone.encoder_pruning import (
    build_stage2_dense_model,
    count_encoder_parameters,
    load_stage1_checkpoint,
    load_stage2_checkpoint,
    prune_encoder,
    save_stage1_checkpoint,
    validate_stage2_dense_structure,
)
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.backbone.encoder_scores import (
    snp_qk_scores_layers,
    snp_value_residual_scores,
    snp_value_scores,
    taylor_attention_unit_scores,
)
from rfdetr.util.experiment_tracking import tracked_entrypoint
from rfdetr.util.wandb_logger import (
    EncoderWandbLogger,
    get_active_wandb_logger,
    validate_wandb_config,
)
from run_encoder_stage1 import (
    SUPPORTED_MODEL_FAMILIES,
    StageFiles,
    _coco_dataset,
    _collate_batch,
    _compare_outputs,
    _configure_runtime,
    _dense_plan,
    _detector_loss,
    _device_name,
    _feature_capture,
    _feature_loss,
    _features,
    _load_dense_model,
    _load_source,
    _max_output_diffs,
    _model_family,
    _move_target,
    _require,
    _source_config,
    _sync,
    _validate_optional_decoder_layers,
    _validate_recovery_extras,
    _validate_teacher_config,
    distill_stage1,
    _eval_batch_size,
    evaluate_after,
    evaluate_before,
    evaluate_epochs,
    read_json,
    validate_supported_resolution,
)
from run_encoder_pruning_probe import dataset as evaluation_dataset
from run_encoder_pruning_probe import report, write_json


STAGE2_FILES = StageFiles(
    dense_unrecovered="stage2_dense_unrecovered.pth",
    recovered="stage2_dense_recovered.pth",
    epoch_pattern="stage2_recovered_epoch_{k}.pth",
    recovery_losses="stage2_recovery_losses.jsonl",
    ap_before="ap_before.json",
    ap_after="ap_after.json",
    ap_epochs_summary="ap_epochs_summary.json",
    epoch_ap_pattern="ap_epoch_{k}.json",
    final_report="stage2_final_report.md",
    recovered_stage="stage2_dense_recovered",
    loader=load_stage2_checkpoint,
    dense_summary="stage2_dense_summary.json",
    label="Stage 2 Attention QK/V 稠密剪枝与恢复",
)

STAGE2_ACTIONS = {"profile-attn-lut", "calibrate", "allocate", "densify",
                  "evaluate-before", "distill", "evaluate-after", "evaluate-epochs",
                  "run-all"}


def _stage2_epoch_checkpoints(config: Mapping[str, Any]) -> list[int]:
    return [int(k) for k in config["evaluation"]["epoch_checkpoints"]]


def _validate_stage2_config(config: Mapping[str, Any], action: str) -> None:
    validate_wandb_config(config)
    common = ["model_checkpoint", "stage1_checkpoint", "output_dir", "seed",
              "model.resolution", "runtime.device", "runtime.precision",
              "runtime.allow_tf32", "runtime.cudnn_benchmark"]
    _require(config, common + ["model.family", "model.encoder", "model.fixed_heads",
                             "model.prune_qk", "model.prune_v", "model.preserve_four_outputs",
                             "model.preserve_projector", "model.preserve_decoder"])
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    model = config["model"]
    if (model.get("family") not in SUPPORTED_MODEL_FAMILIES or model.get("encoder") != "dinov2_small"
            or model.get("fixed_heads") is not True or model.get("prune_qk") is not True
            or model.get("prune_v") is not True or model.get("preserve_four_outputs") is not True
            or model.get("preserve_projector") is not True or model.get("preserve_decoder") is not True):
        raise ValueError("Stage 2 supports fixed-head RF-DETR Medium / Nano / DINOv2 Small QK/V pruning")
    validate_supported_resolution(model["resolution"])
    _validate_optional_decoder_layers(model)
    runtime = config["runtime"]
    if runtime["precision"] != "FP32":
        raise ValueError("Stage 2 currently requires precision=FP32")
    if runtime["allow_tf32"] is not False or runtime["cudnn_benchmark"] is not False:
        raise ValueError("Stage 2 runtime requires TF32 and cuDNN benchmark disabled")
    teacher = config.get("teacher")
    if isinstance(teacher, Mapping) and teacher.get("fg_weight") is not None:
        if not math.isfinite(float(teacher["fg_weight"])) or float(teacher["fg_weight"]) < 0:
            raise ValueError("teacher.fg_weight must be finite and nonnegative")

    v2 = config.get("pipeline_version") == 2
    if v2 and action in {"profile-attn-lut", "__attn-lut-worker"}:
        _require(config, ["attention_lut_path", "latency_context.batch_sizes",
                          "lut_profile_attention.width_start", "lut_profile_attention.width_end",
                          "lut_profile_attention.width_step", "lut_profile_attention.rounds",
                          "lut_profile_attention.warmup_per_point",
                          "lut_profile_attention.measurements_per_point",
                          "lut_profile_attention.seed"])
        profile = config["lut_profile_attention"]
        if "{batch}" not in str(config["attention_lut_path"]):
            raise ValueError("Pipeline v2 attention_lut_path must contain a {batch} placeholder")
        if (int(profile["width_start"]) != 64 or int(profile["width_step"]) < 1
                or (64 - int(profile["width_end"])) % int(profile["width_step"])
                or int(profile["rounds"]) < 2):
            raise ValueError("Pipeline v2 attention LUT widths must descend from 64 in exact steps")
        return
    if v2 and action in {"allocate", "run-all"}:
        _require(config, ["attention_lut_path", "latency_context.batch_sizes",
                          "allocation.group_channels_per_head", "allocation.min_qk_width",
                          "allocation.min_v_width", "allocation.budget_source",
                          "allocation.plan_choice", "budget.target_latency_ratio"])
        allocation = config["allocation"]
        if allocation["budget_source"] == "pipeline_rebudget":
            _require(config, ["allocation.x2_latency_report", "allocation.source_label",
                              "allocation.stage1_label"])
        elif allocation["budget_source"] == "direct_target":
            if config["stage1_checkpoint"] != "source":
                raise ValueError('allocation.budget_source="direct_target" requires stage1_checkpoint="source"')
            _require(config, ["budget.param_reduction_cap"])
            if not 0 < float(config["budget"]["param_reduction_cap"]) < 1:
                raise ValueError("budget.param_reduction_cap must be in (0, 1)")
            if not 0 < float(config["budget"]["target_latency_ratio"]) <= 1:
                raise ValueError("budget.target_latency_ratio must be in (0, 1]")
        if (allocation["budget_source"] not in {"pipeline_rebudget", "direct_target"}
                or allocation["plan_choice"] != "latency_constrained"
                or int(allocation["min_qk_width"]) != int(allocation["min_v_width"])
                or (64 - int(allocation["min_qk_width"])) % int(allocation["group_channels_per_head"])):
            raise ValueError("Pipeline v2 allocation uses pipeline_rebudget/direct_target, latency_constrained and one exact min width")
        _validate_allocation_extras(allocation)
        if action == "allocate":
            return
    if action in {"profile-attn-lut", "__attn-lut-worker"}:
        _require(config, ["attention_lut_path", "lut_profile_attention.batch_size",
                          "lut_profile_attention.width_start", "lut_profile_attention.width_end",
                          "lut_profile_attention.width_step", "lut_profile_attention.rounds",
                          "lut_profile_attention.warmup_per_point",
                          "lut_profile_attention.measurements_per_point",
                          "lut_profile_attention.crossed_order",
                          "lut_profile_attention.save_raw_samples",
                          "lut_profile_attention.seed"])
        profile = config["lut_profile_attention"]
        if (type(profile["batch_size"]) is not int or profile["batch_size"] < 1
                or int(profile["width_start"]) != 64
                or int(profile["width_end"]) != 16 or int(profile["width_step"]) != 4):
            raise ValueError("Stage 2 attention LUT requires a positive batch size, widths 64..16 step 4")
        if (type(profile["rounds"]) is not int or profile["rounds"] < 2
                or type(profile["warmup_per_point"]) is not int or profile["warmup_per_point"] < 0
                or type(profile["measurements_per_point"]) is not int
                or profile["measurements_per_point"] < 1):
            raise ValueError("Attention LUT rounds, warmup, and measurement counts are invalid")
        if not profile.get("crossed_order", True) or not profile.get("save_raw_samples", True):
            raise ValueError("Stage 2 attention LUT requires crossed point order and saved samples")
        return

    if action == "calibrate":
        _require(config, ["coco_root", "training_data.split", "training_data.shuffle",
                          "training_data.transform", "training_data.num_workers",
                          "teacher.checkpoint", "teacher.mode", "teacher.no_grad",
                          "teacher.feature_taps", "teacher.feature_loss", "teacher.feature_eps",
                          "calibration.images", "calibration.seed",
                          "calibration.batch_size_activations", "calibration.student_mode",
                          "calibration.stability_check",
                          "scoring.qk_score", "scoring.qk_rank_policy", "scoring.v_score"])
        if config["training_data"]["split"] != "train2017":
            raise ValueError("Stage 2 calibration uses train2017")
        if (config["teacher"].get("checkpoint") != "same_as_model_checkpoint"
                or config["teacher"].get("mode") != "eval"
                or config["teacher"].get("no_grad") is not True
                or config["teacher"].get("feature_taps") != "actual_four_encoder_outputs"
                or config["teacher"].get("feature_loss") != "relative_mse"
                or not math.isfinite(float(config["teacher"]["feature_eps"]))
                or float(config["teacher"]["feature_eps"]) <= 0):
            raise ValueError("Stage 2 uses the frozen source detector as an eval/no_grad teacher")
        if config["teacher"].get("resolution") is not None:
            t_res = validate_supported_resolution(config["teacher"]["resolution"])
            if t_res < int(config["model"]["resolution"]):
                raise ValueError("teacher.resolution must be >= model.resolution")
        calibration = config["calibration"]
        if (type(calibration["images"]) is not int or calibration["images"] < 2
                or int(calibration["batch_size_activations"]) < 1
                or calibration["student_mode"] != "eval"
                or type(calibration["stability_check"]) is not bool):
            raise ValueError("calibration requires images>=2, positive activation batch, "
                             "student_mode=eval, and a boolean stability_check")
        scoring = config["scoring"]
        if (scoring["qk_score"] != "snp_fast"
                or scoring["qk_rank_policy"] not in {"vbmf", "full"}
                or scoring["v_score"] not in {"snp_residual", "snp"}):
            raise ValueError("scoring must be qk_score=snp_fast, qk_rank_policy in "
                             "{vbmf,full}, v_score in {snp_residual,snp}")
        return

    if action == "allocate":
        _require(config, ["attention_lut_path", "lut_profile_attention.batch_size",
                          "allocation.gamma",
                          "allocation.group_channels_per_head", "allocation.min_qk_width",
                          "allocation.min_v_width", "allocation.budget_source",
                          "allocation.plan_choice"])
        allocation = config["allocation"]
        if not math.isfinite(float(allocation["gamma"])) or float(allocation["gamma"]) < 0:
            raise ValueError("allocation.gamma must be finite and nonnegative")
        if (int(allocation["group_channels_per_head"]) != 4
                or int(allocation["min_qk_width"]) != int(allocation["min_v_width"])):
            raise ValueError("Stage 2 uses step 4 per head and a single min width for QK and V")
        min_width = int(allocation["min_qk_width"])
        if min_width < 1 or (64 - min_width) % int(allocation["group_channels_per_head"]):
            raise ValueError("min width must be reachable from 64 in group steps")
        if allocation["budget_source"] != "stage1_checkpoint_B_remaining":
            raise ValueError("Stage 2 budget must come from the Stage 1 checkpoint B_remaining")
        if allocation["plan_choice"] not in {"objective", "latency_only",
                                             "sensitivity_only", "uniform"}:
            raise ValueError("allocation.plan_choice is not a known allocation mode")
        _validate_allocation_extras(allocation)
        return

    if action == "densify":
        _require(config, ["densify.qk_scale_policy"])
        densify_cfg = config["densify"]
        if densify_cfg["qk_scale_policy"] not in {"preserve_original_temperature",
                                                  "rescale_by_new_width"}:
            raise ValueError("densify.qk_scale_policy is not a known policy")
        if (densify_cfg.get("strict_reload", True) is not True
                or densify_cfg.get("compare_masked_and_dense", True) is not True):
            raise ValueError("Stage 2 densify requires strict_reload and compare_masked_and_dense")
        o_proj = densify_cfg.get("o_proj_ls")
        if o_proj is not None and o_proj.get("enabled"):
            _require(config, ["coco_root", "densify.o_proj_ls.calib_images",
                              "densify.o_proj_ls.holdout_images", "densify.o_proj_ls.seed",
                              "densify.o_proj_ls.lam_rel_grid", "densify.o_proj_ls.batch_size"])
        return

    if action in {"distill", "run-all"}:
        _require(config, ["coco_root", "training_data.split", "training_data.shuffle",
                          "training_data.transform", "training_data.num_workers",
                          "recovery.enabled", "recovery.epochs", "recovery.batch_size",
                          "recovery.grad_accum_steps", "recovery.lr_encoder",
                          "recovery.weight_decay", "recovery.layer_decay",
                          "recovery.component_decay", "recovery.betas", "recovery.eps",
                          "recovery.amsgrad", "recovery.clip_max_norm", "recovery.warmup_epochs",
                          "recovery.lambda_feature_recovery"])
        if config["training_data"]["split"] != "train2017":
            raise ValueError("Stage 2 recovery uses the full train2017 data stream")
        if (config["training_data"].get("shuffle") is not True
                or config["training_data"].get("transform") != "repository_square_resize_div_64_train"):
            raise ValueError("Stage 2 recovery uses shuffled train2017 data with square resize_div_64 transforms")
        if config["recovery"].get("enabled") is not True:
            raise ValueError("Stage 2 recovery must be enabled")
        if (int(config["recovery"].get("warmup_epochs", 0)) < 0
                or int(config["recovery"].get("warmup_steps", 0)) < 0):
            raise ValueError("recovery.warmup_epochs and recovery.warmup_steps must be nonnegative")
        if str(config["recovery"].get("student_mode", "eval")) not in {"eval", "train"}:
            raise ValueError("recovery.student_mode must be 'eval' or 'train'")
        if (config["recovery"].get("resume_from_epoch") is not None
                and int(config["recovery"]["resume_from_epoch"]) < 1):
            raise ValueError("recovery.resume_from_epoch must be a positive epoch number")
        if (config["recovery"].get("init_checkpoint") is not None
                and not str(config["recovery"]["init_checkpoint"]).strip()):
            raise ValueError("recovery.init_checkpoint must be a non-empty checkpoint path when set")
        _validate_recovery_extras(config["recovery"])
        _validate_teacher_config(config)
        if (config["recovery"].get("optimizer") != "AdamW"
                or config["recovery"].get("schedule") != "cosine"
                or config["recovery"].get("freeze_structure") is not True):
            raise ValueError("Stage 2 recovery uses fixed-structure AdamW with cosine decay")
    if action in {"evaluate-before", "evaluate-after", "evaluate-epochs", "run-all"}:
        _require(config, ["coco_root", "evaluation.dataset", "evaluation.image_limit"])
        if "max_absolute_ap_drop" not in config["evaluation"]:
            raise ValueError("evaluation.max_absolute_ap_drop must be present (null = AP report-only)")
        if config["evaluation"]["dataset"] != "val2017" or config["evaluation"]["image_limit"] != 0:
            raise ValueError("Stage 2 formal AP requires the complete val2017 set (image_limit=0)")
        ap_limit = config["evaluation"]["max_absolute_ap_drop"]
        if ap_limit is not None:
            ap_limit = float(ap_limit)
            if not math.isfinite(ap_limit) or ap_limit < 0:
                raise ValueError("evaluation.max_absolute_ap_drop must be null (report-only) or finite and nonnegative")
        _eval_batch_size(config)
    if action == "evaluate-after":
        _require(config, ["recovery.epochs"])
    if action == "evaluate-epochs":
        _require(config, ["evaluation.epoch_checkpoints"])
        epochs = config["evaluation"]["epoch_checkpoints"]
        if (not isinstance(epochs, list) or not epochs
                or any(type(k) is not int or k < 1 for k in epochs)):
            raise ValueError("evaluation.epoch_checkpoints must be a nonempty list of positive epoch numbers")


def _validate_allocation_extras(allocation: Mapping[str, Any]) -> None:
    """Optional allocate-time flags shared by v1 and v2 validation."""
    if "couple_qk_v" in allocation and type(allocation["couple_qk_v"]) is not bool:
        raise ValueError("allocation.couple_qk_v must be a boolean")
    if "external_lut" in allocation and type(allocation["external_lut"]) is not bool:
        raise ValueError("allocation.external_lut must be a boolean")
    gate = allocation.get("latency_gate")
    if gate is not None:
        if not isinstance(gate, Mapping) or type(gate.get("enabled")) is not bool:
            raise ValueError("allocation.latency_gate must be an object with a boolean 'enabled'")
        if "batch_sizes" in gate:
            sizes = gate["batch_sizes"]
            if (not isinstance(sizes, list) or not sizes
                    or any(type(b) is not int or b < 1 for b in sizes)):
                raise ValueError("latency_gate.batch_sizes must be a nonempty list of positive integers")
        if ("warmup" in gate and (type(gate["warmup"]) is not int or gate["warmup"] < 0)
                or "measurements" in gate
                and (type(gate["measurements"]) is not int or gate["measurements"] < 1)):
            raise ValueError("latency_gate warmup/measurements must be nonnegative/positive integers")


def _stage1_ref(config: Mapping[str, Any]) -> str:
    raw = str(config["stage1_checkpoint"])
    return "source" if raw == "source" else str(Path(raw).resolve())


def _load_stage1_start(config: Mapping[str, Any], device: torch.device):
    """Load the Stage 1 recovered dense checkpoint and read its remaining budget."""
    if config.get("pipeline_version") == 2 and config["stage1_checkpoint"] == "source":
        model, backbone, args, _info = _load_source(config, device)
        mlp_widths = [int(layer.mlp.fc1.out_features) for layer in backbone.encoder.layer]
        p0 = count_encoder_parameters(backbone)
        cap_ratio = (config.get("budget") or {}).get("param_reduction_cap")
        budget_params = int(round(p0 * float(cap_ratio))) if cap_ratio is not None else 0
        payload = {
            "stage": "source",
            "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
            "source_model_family": _model_family(config),
            "source_model_config": _source_config(config, device),
            "dense_plan": {str(i): {"mlp": list(range(w))} for i, w in enumerate(mlp_widths)},
            "per_layer_original_width": mlp_widths,
            "per_layer_dense_width": mlp_widths,
            "P0": p0,
        }
        return model, backbone, args, payload, budget_params, mlp_widths
    path = Path(config["stage1_checkpoint"])
    if not path.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint does not exist: {path}")
    model, backbone, args, payload = _load_dense_model(
        config, path, device, loader=load_stage1_checkpoint)
    if payload.get("B_remaining") is None:
        raise ValueError("Stage 1 checkpoint does not record B_remaining")
    mlp_widths = [int(layer.mlp.fc1.out_features) for layer in backbone.encoder.layer]
    return model, backbone, args, payload, int(payload["B_remaining"]), mlp_widths


def _attn_lut_context(config: Mapping[str, Any], device: torch.device,
                      mlp_widths: Sequence[int], batch: int | None = None) -> dict[str, Any]:
    runtime = config["runtime"]
    profile = config.get("lut_profile_attention") or {}
    batch = int(profile["batch_size"]) if batch is None else int(batch)
    resolution = int(config["model"]["resolution"])
    return {
        "device": runtime["device"],
        "input_shape": [batch, 3, resolution, resolution],
        "batch_size": batch,
        "precision": runtime["precision"],
        "allow_tf32": bool(runtime["allow_tf32"]),
        "cudnn_benchmark": bool(runtime["cudnn_benchmark"]),
        "scope": "encoder_forward",
        "statistic": "mean",
        "structure_fingerprint": [int(width) for width in mlp_widths],
        "device_name": _device_name(device),
        "device_index": device.index if device.type == "cuda" else None,
    }


def _validate_external_lut(
    lut: AttentionWidthLatencyLUT,
    config: Mapping[str, Any],
    mlp_widths: Sequence[int],
    widths: Sequence[int],
) -> None:
    """Validate an external-hardware LUT (e.g. Raspberry Pi 5 INT8 ORT-CPU)."""
    ctx = lut.context
    resolution = int(config["model"]["resolution"])
    if ctx.get("resolution") is not None and int(ctx["resolution"]) != resolution:
        raise ValueError(
            f"External LUT resolution={ctx.get('resolution')} differs from model.resolution={resolution}"
        )
    shape = ctx.get("input_shape")
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)) and len(shape) == 4:
        if int(shape[1]) == 3:
            hw = (int(shape[2]), int(shape[3]))
        elif int(shape[3]) == 3:
            hw = (int(shape[1]), int(shape[2]))
        else:
            hw = None
        if hw is not None and hw != (resolution, resolution):
            raise ValueError(
                f"External LUT input_shape={list(shape)} differs from model.resolution={resolution}"
            )
    fingerprint = ctx.get("structure_fingerprint")
    if fingerprint is not None and [int(w) for w in fingerprint] != [int(w) for w in mlp_widths]:
        raise ValueError(
            f"External LUT structure_fingerprint={fingerprint} differs from Stage 1 MLP widths {list(mlp_widths)}"
        )
    for block in range(12):
        for kind in ("qk", "v"):
            for width in widths:
                lut.value(block, kind, int(width), "mean_ms")


def _attn_widths(profile: Mapping[str, Any]) -> list[int]:
    start, end, step = (int(profile["width_start"]), int(profile["width_end"]),
                        int(profile["width_step"]))
    if start < end or (start - end) % step:
        raise ValueError("Attention LUT width range must descend exactly from start to end")
    return list(range(start, end - 1, -step))


@torch.no_grad()
def _profile_attn_lut_worker(config: Mapping[str, Any], round_index: int,
                             output_path: Path, batch: int | None = None) -> None:
    device, seed = _configure_runtime(config)
    model, backbone, _args, _payload, _budget, mlp_widths = _load_stage1_start(config, device)
    context = _attn_lut_context(config, device, mlp_widths, batch)
    profile = config["lut_profile_attention"]
    widths = _attn_widths(profile)
    heads = int(backbone.encoder.layer[0].attention.attention.num_attention_heads)
    base_backbone = backbone.cpu()
    del model, backbone
    points = [(block, kind, width) for block in range(12) for kind in ("qk", "v")
              for width in widths]
    random.Random(int(profile["seed"]) + round_index).shuffle(points)
    baselines_at = {0, len(points) // 2, len(points)}
    tensor = torch.randn(
        context["input_shape"], generator=torch.Generator().manual_seed(seed + round_index),
        dtype=torch.float32).to(device)
    rows = []
    handled = 0
    for point_index in range(len(points) + 1):
        if point_index in baselines_at:
            candidate = copy.deepcopy(base_backbone).to(device).eval()
            for _ in range(int(profile["warmup_per_point"])):
                candidate(tensor)
            _sync(device)
            samples = []
            for _ in range(int(profile["measurements_per_point"])):
                _sync(device)
                started = time.perf_counter()
                candidate(tensor)
                _sync(device)
                samples.append((time.perf_counter() - started) * 1000.0)
            rows.append({"baseline": True, "samples_ms": samples,
                         "mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples)})
            del candidate
        if point_index == len(points):
            break
        block, kind, width = points[point_index]
        candidate = copy.deepcopy(base_backbone)
        prune_encoder(candidate, {block: {kind: [list(range(width))] * heads}})
        candidate.to(device).eval()
        for _ in range(int(profile["warmup_per_point"])):
            candidate(tensor)
        _sync(device)
        samples = []
        for _ in range(int(profile["measurements_per_point"])):
            _sync(device)
            started = time.perf_counter()
            candidate(tensor)
            _sync(device)
            samples.append((time.perf_counter() - started) * 1000.0)
        rows.append({"block": block, "kind": kind, "width": width, "samples_ms": samples,
                     "mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples)})
        del candidate
        handled += 1
        if handled % 10 == 0 or handled == len(points):
            print(json.dumps({"phase": "attn_lut_profile", "batch": context["batch_size"],
                              "round": round_index + 1,
                              "completed": handled, "total": len(points)}), flush=True)
    write_json(output_path, {"round": round_index + 1,
                             "seed": int(profile["seed"]) + round_index,
                             "context": context, "entries": rows})


def profile_attn_lut(config: Mapping[str, Any], config_path: Path) -> Path:
    _validate_stage2_config(config, "profile-attn-lut")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.get("pipeline_version") != 2:
        return _profile_attn_lut_batch(config, config_path, None, output_dir)
    target = None
    for batch in [int(b) for b in config["latency_context"]["batch_sizes"]]:
        target = Path(str(config["attention_lut_path"]).format(batch=batch))
        if target.is_file():
            print(f"Attention width LUT for batch {batch} already exists: {target}", flush=True)
            continue
        _profile_attn_lut_batch(config, config_path, batch, output_dir)
    return target


def _profile_attn_lut_batch(config: Mapping[str, Any], config_path: Path, batch: int | None,
                            output_dir: Path) -> Path:
    rounds = int(config["lut_profile_attention"]["rounds"])
    script = Path(__file__).resolve()
    round_paths = []
    suffix = "" if batch is None else f"_b{batch}"
    for round_index in range(rounds):
        round_path = output_dir / f"attn_lut_round{suffix}_{round_index + 1}.json"
        command = [sys.executable, str(script), "__attn-lut-worker", "--config",
                   str(config_path.resolve()), "--round-index", str(round_index),
                   "--round-output", str(round_path)]
        if batch is not None:
            command += ["--batch-size", str(batch)]
        print(f"[attn-lut] batch={batch if batch is not None else 'config'} round "
              f"{round_index + 1}/{rounds}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        round_paths.append(round_path)
    payloads = [read_json(path) for path in round_paths]
    first_context = payloads[0]["context"]
    if any(payload["context"] != first_context for payload in payloads[1:]):
        raise ValueError("Independent attention LUT process contexts differ")
    expected = {(block, kind, width) for block in range(12) for kind in ("qk", "v")
                for width in _attn_widths(config["lut_profile_attention"])}
    measurements = int(config["lut_profile_attention"]["measurements_per_point"])
    by_point: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    baseline_rows = []
    for payload in payloads:
        points = [(int(row["block"]), str(row["kind"]), int(row["width"]))
                  for row in payload["entries"] if not row.get("baseline")]
        if len(points) != len(expected) or set(points) != expected:
            raise ValueError(f"Attention LUT round {payload.get('round')} is missing or duplicates points")
        if sum(1 for row in payload["entries"] if row.get("baseline")) != 3:
            raise ValueError("Each attention LUT round must record three baseline measurements")
        for row in payload["entries"]:
            if len(row.get("samples_ms", [])) != measurements:
                raise ValueError("An attention LUT entry has the wrong sample count")
            if row.get("baseline"):
                baseline_rows.append(row)
            else:
                by_point.setdefault((int(row["block"]), str(row["kind"]), int(row["width"])),
                                    []).append(row)
    entries = []
    for (block, kind, width), rows in sorted(by_point.items()):
        samples = [float(sample) for row in rows for sample in row["samples_ms"]]
        entries.append({"block": block, "kind": kind, "width": width,
                        "mean_ms": statistics.mean(samples),
                        "p50_ms": statistics.median(samples),
                        "process_mean_ms": [float(row["mean_ms"]) for row in rows],
                        "process_p50_ms": [float(row["p50_ms"]) for row in rows],
                        "samples_ms": samples, "measurement_count": len(samples)})
    baseline_samples = [float(s) for row in baseline_rows for s in row["samples_ms"]]
    noise = {}
    original = int(config["lut_profile_attention"]["width_start"])
    for block in range(12):
        for kind in ("qk", "v"):
            means = [float(row["mean_ms"]) for row in by_point[(block, kind, original)]]
            noise[f"{block}:{kind}"] = {
                "process_mean_std_ms": statistics.stdev(means) if len(means) > 1 else 0.0,
                "process_mean_range_ms": max(means) - min(means)}
    target = (Path(config["attention_lut_path"]) if batch is None
              else Path(str(config["attention_lut_path"]).format(batch=batch)))
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, {
        "format_version": 1, "context": first_context,
        "baseline": {"mean_ms": statistics.mean(baseline_samples),
                     "p50_ms": statistics.median(baseline_samples),
                     "process_mean_ms": [float(row["mean_ms"]) for row in baseline_rows],
                     "samples_ms": baseline_samples},
        "entries": entries,
        "noise_floor_at_original_width": noise,
        "round_files": [str(path.resolve()) for path in round_paths],
        "aggregation": "mean and P50 over saved samples from independent processes",
        "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT"})
    print(f"Wrote attention width LUT: {target}", flush=True)
    return target


def _activation_hooks(backbone: torch.nn.Module):
    """Register forward hooks capturing Q/K/V projection outputs per layer."""
    captured: dict[int, dict[str, torch.Tensor]] = {}
    handles = []
    for block, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        for name in ("query", "key", "value"):
            def capture(_module, _inputs, output, block=block, name=name):
                captured.setdefault(block, {})[name] = output.detach()
            handles.append(getattr(attn, name).register_forward_hook(capture))
    return captured, handles


def _to_heads(tensor: torch.Tensor, heads: int, width: int) -> torch.Tensor:
    sequences, tokens, _dim = tensor.shape
    return tensor.reshape(sequences, tokens, heads, width).permute(0, 2, 1, 3)


def _calibration_sums(student: torch.nn.Module, student_backbone: torch.nn.Module,
                      teacher_backbone: torch.nn.Module, criterion: torch.nn.Module,
                      data: Any, indices: Sequence[int], config: Mapping[str, Any],
                      device: torch.device) -> dict[str, Any]:
    """SNP/V-RMS (no grad) and Taylor first-order (grad) accumulators over ``indices``."""
    calibration = config["calibration"]
    scoring = config["scoring"]
    layers = student_backbone.encoder.layer
    heads = int(layers[0].attention.attention.num_attention_heads)
    qk_width = int(layers[0].attention.attention.qk_head_size)
    v_width = int(layers[0].attention.attention.value_head_size)
    layer_count = len(layers)
    qk_score_sums = [torch.zeros(heads, qk_width) for _ in range(layer_count)]
    qk_score_counts = [0] * layer_count
    v_sq_sums = [torch.zeros(heads * v_width) for _ in range(layer_count)]
    v_counts = [0] * layer_count
    taylor_qk = [torch.zeros(heads, qk_width) for _ in range(layer_count)]
    taylor_v = [torch.zeros(heads, v_width) for _ in range(layer_count)]
    rank_values = [[] for _ in range(layer_count)]
    rank_raw_values = [[] for _ in range(layer_count)]
    capture, feature_hook = _feature_capture(student_backbone)
    hooks = []
    try:
        # Pass A: batched no-grad forward, activation statistics only.
        captured, hooks = _activation_hooks(student_backbone)
        student.eval()
        batch_size = int(calibration["batch_size_activations"])
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                batch_indices = list(indices[start:start + batch_size])
                images = torch.stack([data[i][0] for i in batch_indices]).to(device)
                student_backbone(images)
                if len(captured) != layer_count:
                    raise RuntimeError("Activation hooks did not capture every block")
                q_layers, k_layers = [], []
                for block, layer in enumerate(layers):
                    activations = captured[block]
                    attn = layer.attention.attention
                    q_layers.append(_to_heads(activations["query"], heads, attn.qk_head_size))
                    k_layers.append(_to_heads(activations["key"], heads, attn.qk_head_size))
                    v = activations["value"].reshape(-1, heads * attn.value_head_size)
                    v_sq_sums[block] += v.square().sum(dim=0).cpu()
                    v_counts[block] += v.shape[0]
                scores, ranks, raw = snp_qk_scores_layers(
                    q_layers, k_layers, mode="fast",
                    rank_policy=scoring["qk_rank_policy"], return_raw_ranks=True)
                for block in range(layer_count):
                    count = q_layers[block].shape[0]
                    qk_score_sums[block] += scores[block].cpu() * count
                    qk_score_counts[block] += count
                    rank_values[block].append(ranks[block].reshape(-1).cpu())
                    rank_raw_values[block].append(raw[block].reshape(-1).cpu())
                captured.clear()
                print(json.dumps({"phase": "calibrate_activations",
                                  "done": min(start + batch_size, len(indices)),
                                  "total": len(indices)}), flush=True)
        for handle in hooks:
            handle.remove()
        hooks = []
        # Pass B: per-image detection+feature loss backward for Taylor terms.
        for parameter in student_backbone.parameters():
            parameter.requires_grad_(True)
        feature_epsilon = float(config["teacher"].get("feature_eps", 1e-6))
        fg_weight = float(config["teacher"].get("fg_weight", 0.0))
        lambda_feature = float(config.get("recovery", {}).get("lambda_feature_recovery", 1.0))
        for position, index in enumerate(indices, 1):
            image, target = data[index]
            image = image.unsqueeze(0).to(device)
            targets = [_move_target(target, device)]
            with torch.no_grad():
                teacher_features = _features(teacher_backbone(image))
            capture.pop("features", None)
            student.zero_grad(set_to_none=True)
            outputs = student(image, targets)
            detection = _detector_loss(criterion, outputs, targets)
            student_features = capture.get("features")
            if student_features is None:
                raise RuntimeError("Student Encoder forward hook did not capture four outputs")
            feature, _plain = _feature_loss(student_features, teacher_features,
                                            feature_epsilon, target=targets,
                                            fg_weight=fg_weight)
            loss = detection + lambda_feature * feature
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Stage 2 calibration loss")
            loss.backward()
            for block, layer in enumerate(layers):
                terms = taylor_attention_unit_scores(layer)
                taylor_qk[block] += ((terms["qk_q"] + terms["qk_k"]) / 2).square().cpu()
                taylor_v[block] += ((terms["v_v"] + terms["v_o"]) / 2).square().cpu()
            del outputs, detection, feature, loss
            if position % 50 == 0 or position == len(indices):
                print(json.dumps({"phase": "calibrate_taylor", "done": position,
                                  "total": len(indices)}), flush=True)
    finally:
        feature_hook.remove()
        for handle in hooks:
            handle.remove()
    count = len(indices)
    return {
        "qk_scores": [qk_score_sums[i] / max(qk_score_counts[i], 1) for i in range(layer_count)],
        "v_sq_sums": v_sq_sums,
        "v_counts": v_counts,
        "taylor_qk": [t / count for t in taylor_qk],
        "taylor_v": [t / count for t in taylor_v],
        "rank_values": [torch.cat(r) if r else torch.zeros(0) for r in rank_values],
        "rank_raw_values": [torch.cat(r) if r else torch.zeros(0) for r in rank_raw_values],
    }


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.reshape(-1).double()
    y = b.reshape(-1).double()
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = rx.norm() * ry.norm()
    return float((rx * ry).sum() / denom.clamp_min(1e-30))


def _order(score: torch.Tensor) -> list[list[int]]:
    heads, _width = score.shape
    return [sorted(range(score.shape[1]),
                   key=lambda c: (float(score[h, c]), c)) for h in range(heads)]


def calibrate(config: Mapping[str, Any]) -> Path:
    _validate_stage2_config(config, "calibrate")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
    student, student_backbone, args, start_payload, _budget, mlp_widths = _load_stage1_start(
        config, device)
    if str(config["calibration"]["student_mode"]) == "train":
        raise ValueError("calibration.student_mode=train is not supported (dropout corrupts scores)")
    student.eval()
    teacher, teacher_backbone, _targs, _tinfo = _load_source(config, device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    criterion, _post = build_criterion_and_postprocessors(args)
    criterion.eval()
    data = _coco_dataset(Path(config["coco_root"]), "train", int(config["model"]["resolution"]))
    images = int(config["calibration"]["images"])
    if images > len(data):
        raise ValueError("calibration.images exceeds the dataset size")
    indices = random.Random(int(config["calibration"]["seed"])).sample(range(len(data)), images)

    def _image_id(index: int) -> int:
        try:
            return int(data[index][1]["image_id"])
        except (KeyError, TypeError, ValueError):
            return int(index)

    image_ids = [_image_id(i) for i in indices]
    stability = bool(config["calibration"]["stability_check"])
    if stability:
        half = images // 2
        stats_a = _calibration_sums(student, student_backbone, teacher_backbone, criterion,
                                    data, indices[:half], config, device)
        stats_b = _calibration_sums(student, student_backbone, teacher_backbone, criterion,
                                    data, indices[half:], config, device)
        merged = {
            "qk_scores": [(stats_a["qk_scores"][i] + stats_b["qk_scores"][i]) / 2
                          for i in range(len(stats_a["qk_scores"]))],
            "v_sq_sums": [a + b for a, b in zip(stats_a["v_sq_sums"], stats_b["v_sq_sums"])],
            "v_counts": [a + b for a, b in zip(stats_a["v_counts"], stats_b["v_counts"])],
            "taylor_qk": [(stats_a["taylor_qk"][i] * half + stats_b["taylor_qk"][i] * (images - half)) / images
                          for i in range(len(stats_a["taylor_qk"]))],
            "taylor_v": [(stats_a["taylor_v"][i] * half + stats_b["taylor_v"][i] * (images - half)) / images
                         for i in range(len(stats_a["taylor_v"]))],
            "rank_values": [torch.cat([stats_a["rank_values"][i], stats_b["rank_values"][i]])
                            for i in range(len(stats_a["rank_values"]))],
            "rank_raw_values": [torch.cat([stats_a["rank_raw_values"][i],
                                           stats_b["rank_raw_values"][i]])
                                for i in range(len(stats_a["rank_raw_values"]))],
        }
        stats = merged
    else:
        stats_a = stats_b = None
        stats = _calibration_sums(student, student_backbone, teacher_backbone, criterion,
                                  data, indices, config, device)
    layers = student_backbone.encoder.layer
    layer_rows = []
    min_width = int(config.get("allocation", {}).get("min_qk_width", 16))
    for block, layer in enumerate(layers):
        attn = layer.attention.attention
        v_rms = (stats["v_sq_sums"][block] / stats["v_counts"][block]).sqrt().to(
            attn.value.weight.device)
        if config["scoring"]["v_score"] == "snp_residual":
            v_scores = snp_value_residual_scores(layer, v_rms)
        else:
            v_scores = snp_value_scores(attn.value.weight, attn.num_attention_heads)
        qk_scores = stats["qk_scores"][block]
        qk_order = _order(qk_scores)
        v_order = _order(v_scores.cpu())
        ranks = stats["rank_values"][block].float()
        raw = stats["rank_raw_values"][block].float()
        row = {
            "block": block,
            "qk_scores": [[float(v) for v in row] for row in qk_scores.tolist()],
            "v_scores": [[float(v) for v in row] for row in v_scores.cpu().tolist()],
            "qk_order": qk_order,
            "v_order": v_order,
            "taylor_qk": [[float(v) for v in row] for row in stats["taylor_qk"][block].tolist()],
            "taylor_v": [[float(v) for v in row] for row in stats["taylor_v"][block].tolist()],
            "vbmf_rank_stats": {
                "policy": config["scoring"]["qk_rank_policy"],
                "min": float(ranks.min()) if ranks.numel() else None,
                "median": float(ranks.median()) if ranks.numel() else None,
                "max": float(ranks.max()) if ranks.numel() else None,
                "zero_rank_fallback_fraction": float((raw < 1).float().mean()) if raw.numel() else None,
            },
        }
        if stability:
            removed_overlap_qk, removed_overlap_v = {}, {}
            order_a_qk, order_b_qk = _order(stats_a["qk_scores"][block]), _order(stats_b["qk_scores"][block])
            v_scores_a = (snp_value_residual_scores(layer, (
                stats_a["v_sq_sums"][block] / stats_a["v_counts"][block]).sqrt().to(v_rms.device))
                          if config["scoring"]["v_score"] == "snp_residual"
                          else snp_value_scores(attn.value.weight, attn.num_attention_heads))
            v_scores_b = (snp_value_residual_scores(layer, (
                stats_b["v_sq_sums"][block] / stats_b["v_counts"][block]).sqrt().to(v_rms.device))
                          if config["scoring"]["v_score"] == "snp_residual"
                          else snp_value_scores(attn.value.weight, attn.num_attention_heads))
            order_a_v, order_b_v = _order(v_scores_a.cpu()), _order(v_scores_b.cpu())
            heads_n = len(qk_order)
            for w in range(64, min_width - 1, -int(config.get("allocation", {}).get(
                    "group_channels_per_head", 4))):
                removed = 64 - w
                removed_overlap_qk[w] = sum(
                    len(set(order_a_qk[h][:removed]) & set(order_b_qk[h][:removed]))
                    for h in range(heads_n)) / (heads_n * removed) if removed else 1.0
                removed_overlap_v[w] = sum(
                    len(set(order_a_v[h][:removed]) & set(order_b_v[h][:removed]))
                    for h in range(heads_n)) / (heads_n * removed) if removed else 1.0
            row["stability"] = {
                "spearman_qk": _spearman(stats_a["qk_scores"][block], stats_b["qk_scores"][block]),
                "spearman_v": _spearman(v_scores_a, v_scores_b),
                "spearman_taylor_qk": _spearman(stats_a["taylor_qk"][block], stats_b["taylor_qk"][block]),
                "spearman_taylor_v": _spearman(stats_a["taylor_v"][block], stats_b["taylor_v"][block]),
                "removed_overlap_qk": {str(k): v for k, v in removed_overlap_qk.items()},
                "removed_overlap_v": {str(k): v for k, v in removed_overlap_v.items()},
            }
        layer_rows.append(row)
    record = {
        "stage1_checkpoint": _stage1_ref(config),
        "stage1_recovery_epochs_completed": start_payload.get("recovery_epochs_completed"),
        "resolution": int(config["model"]["resolution"]),
        "mlp_widths": mlp_widths,
        "calibration": dict(config["calibration"]),
        "scoring": dict(config["scoring"]),
        "image_count": images,
        "image_ids": image_ids,
        "layers": layer_rows,
        "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
    }
    path = output / "stage2_scores.json"
    write_json(path, record)
    wb = get_active_wandb_logger()
    if wb is not None:
        cal_summary = []
        for row in layer_rows:
            item: dict[str, Any] = {
                "block": row["block"],
                "vbmf_rank_stats": row["vbmf_rank_stats"],
            }
            if "stability" in row:
                item["spearman_qk"] = row["stability"].get("spearman_qk")
                item["spearman_v"] = row["stability"].get("spearman_v")
            cal_summary.append(item)
        wb.update_summary({"stage2_calibrate": {
            "image_count": images,
            "mlp_widths": mlp_widths,
            "scoring": dict(config["scoring"]),
            "layers": cal_summary,
        }})
    print(f"Wrote Stage 2 calibration scores: {path}", flush=True)
    return path


def _plan_from_allocation(qk_widths: Sequence[int], v_widths: Sequence[int],
                          qk_orders: Sequence[Sequence[int]],
                          v_orders: Sequence[Sequence[int]],
                          original_width: int = 64) -> dict[int, dict[str, list[list[int]]]]:
    """Keep indices per head = the top-``width`` channels under the score order."""
    if not (len(qk_widths) == len(v_widths) == len(qk_orders) == len(v_orders)):
        raise ValueError("Widths and orders must be aligned per layer")
    plan: dict[int, dict[str, list[list[int]]]] = {}
    for block, (wq, wv) in enumerate(zip(qk_widths, v_widths)):
        if not (1 <= int(wq) <= original_width and 1 <= int(wv) <= original_width):
            raise ValueError(f"Block {block} width outside [1, {original_width}]")
        spec: dict[str, list[list[int]]] = {}
        if int(wq) != original_width:
            spec["qk"] = [sorted(int(c) for c in order[original_width - int(wq):])
                          for order in qk_orders[block]]
        if int(wv) != original_width:
            spec["v"] = [sorted(int(c) for c in order[original_width - int(wv):])
                         for order in v_orders[block]]
        if spec:
            plan[block] = spec
    return plan


def _allocation_macs(backbone: torch.nn.Module, config: Mapping[str, Any],
                     plan_result: Mapping[str, Any]) -> dict[str, object]:
    resolution = int(config["model"]["resolution"])
    return attention_mac_reduction_estimate(
        backbone, (resolution, resolution), plan_result["qk_widths"], plan_result["v_widths"])


@torch.no_grad()
def verify_stage2_candidate_latency(
    stage1_backbone: torch.nn.Module,
    qk_widths: Sequence[int],
    v_widths: Sequence[int],
    batch_sizes: Sequence[int],
    device: torch.device,
    resolution: int,
    warmup: int,
    measurements: int,
    seed: int,
) -> dict[str, Any]:
    """Measured gate: time the structural Stage 2 candidate vs the Stage 1 backbone.

    Latency does not depend on which channels are kept, so the candidate keeps the
    first ``w`` channels per head. Returns per-batch measured means and whether the
    candidate is faster at every batch size. An all-original-widths plan is
    trivially not faster and is not timed.
    """
    layers = stage1_backbone.encoder.layer
    heads = int(layers[0].attention.attention.num_attention_heads)
    original_qk = int(layers[0].attention.attention.qk_head_size)
    original_v = int(layers[0].attention.attention.value_head_size)
    qk_widths, v_widths = [int(w) for w in qk_widths], [int(w) for w in v_widths]
    if len(qk_widths) != len(layers) or len(v_widths) != len(layers):
        raise ValueError("Candidate widths must cover every encoder block")
    plan = {
        block: {kind: [list(range(width))] * heads
                for kind, width, original in (("qk", wq, original_qk), ("v", wv, original_v))
                if width < original}
        for block, (wq, wv) in enumerate(zip(qk_widths, v_widths))
    }
    plan = {block: spec for block, spec in plan.items() if spec}
    if not plan:
        return {"batches": {}, "faster_all": False, "evidence": "MEASURED",
                "note": "all widths original; candidate equals the Stage 1 structure"}
    candidate = copy.deepcopy(stage1_backbone)
    prune_encoder(candidate, plan)
    candidate.to(device).eval()

    def _mean_ms(module: torch.nn.Module, tensor: torch.Tensor) -> float:
        for _ in range(int(warmup)):
            module(tensor)
        _sync(device)
        samples = []
        for _ in range(int(measurements)):
            _sync(device)
            started = time.perf_counter()
            module(tensor)
            _sync(device)
            samples.append((time.perf_counter() - started) * 1000.0)
        return statistics.mean(samples)

    batches: dict[str, dict[str, float]] = {}
    for index, batch in enumerate(int(b) for b in batch_sizes):
        tensor = torch.randn(
            (batch, 3, int(resolution), int(resolution)),
            generator=torch.Generator().manual_seed(int(seed) + index),
            dtype=torch.float32).to(device)
        stage1_ms = _mean_ms(stage1_backbone, tensor)
        candidate_ms = _mean_ms(candidate, tensor)
        batches[str(batch)] = {"stage1_ms": stage1_ms, "candidate_ms": candidate_ms,
                               "ratio": candidate_ms / stage1_ms}
    del candidate
    return {"batches": batches, "evidence": "MEASURED",
            "faster_all": all(row["candidate_ms"] < row["stage1_ms"] for row in batches.values())}


def _apply_latency_gate(
    *,
    choice: str,
    report_all: dict[str, dict[str, object]],
    coupled: bool,
    measure: Any,
    recouple: Any,
    stage1_fallback: Any,
) -> tuple[str, dict[str, dict[str, object]], list[dict[str, object]]]:
    """Measured-latency gate decision: PASS, re-run coupled, or Stage 1 fallback."""
    attempts: list[dict[str, object]] = []
    first = measure(report_all[choice])
    attempts.append({"label": choice, **first})
    if first["faster_all"]:
        return "PASS", report_all, attempts
    if not coupled:
        coupled_result = recouple()
        if coupled_result is not None:
            second = measure(coupled_result)
            attempts.append({"label": f"{choice}_coupled", **second})
            if second["faster_all"]:
                report_all[f"{choice}_pre_gate"] = report_all[choice]
                report_all[choice] = coupled_result
                return "FALLBACK_COUPLED", report_all, attempts
    report_all[f"{choice}_pre_gate"] = report_all[choice]
    report_all[choice] = stage1_fallback()
    return "FALLBACK_STAGE1", report_all, attempts


def allocate(config: Mapping[str, Any]) -> Path:
    _validate_stage2_config(config, "allocate")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
    model, backbone, _args, start_payload, budget_params, mlp_widths = _load_stage1_start(
        config, device)
    v2 = config.get("pipeline_version") == 2
    rebudget = None
    allocation_cfg = config["allocation"]
    external_lut = bool(allocation_cfg.get("external_lut", False))
    original_attn_width = int(backbone.encoder.layer[0].attention.attention.qk_head_size)
    lut_widths = list(range(
        original_attn_width,
        int(allocation_cfg["min_qk_width"]) - 1,
        -int(allocation_cfg["group_channels_per_head"]),
    ))
    if v2:
        lut_path = Path(str(config["attention_lut_path"]))
        luts = {}
        for batch in [int(b) for b in config["latency_context"]["batch_sizes"]]:
            path = Path(str(config["attention_lut_path"]).format(batch=batch))
            if not path.is_file():
                raise FileNotFoundError(f"Attention width LUT does not exist: {path}")
            luts[batch] = AttentionWidthLatencyLUT.load(path)
            if external_lut:
                _validate_external_lut(luts[batch], config, mlp_widths, lut_widths)
            else:
                luts[batch].validate_context(_attn_lut_context(config, device, mlp_widths, batch),
                                             _device_name(device))
        lut = luts[max(luts)]
        if allocation_cfg["budget_source"] == "direct_target":
            target_r = float(config["budget"]["target_latency_ratio"])
            rebudget = {
                "mode": "direct_target",
                "latency_baseline": "source",
                "target_latency_ratio": target_r,
                "target_vs_stage1_b": {str(b): target_r for b in luts},
            }
        else:
            latency = read_json(config["allocation"]["x2_latency_report"])["summary"]

            def measured(label: str) -> dict[int, float]:
                return {b: float(latency[label][f"encoder_forward:b{b}"]["across_rounds"]["mean_ms"])
                        for b in luts}

            stage1_predicted = None
            plan_path = config.get("pipeline_budget_path")
            if plan_path and Path(plan_path).is_file():
                stage1_payload_ratios = start_payload.get("pipeline_v2", {}).get("predicted_latency_ratio_b")
                if stage1_payload_ratios:
                    stage1_predicted = {int(b): float(r) for b, r in stage1_payload_ratios.items()}
            rebudget = rebudget_stage2(float(config["budget"]["target_latency_ratio"]),
                                       measured(allocation_cfg["source_label"]),
                                       measured(allocation_cfg["stage1_label"]), stage1_predicted)
    else:
        lut_path = Path(config["attention_lut_path"])
        if not lut_path.is_file():
            raise FileNotFoundError(f"Attention width LUT does not exist: {lut_path}")
        lut = AttentionWidthLatencyLUT.load(lut_path)
        if external_lut:
            _validate_external_lut(lut, config, mlp_widths, lut_widths)
        else:
            lut.validate_context(_attn_lut_context(config, device, mlp_widths), _device_name(device))
    scores_path = output / "stage2_scores.json"
    if not scores_path.is_file():
        raise FileNotFoundError(f"Stage 2 scores do not exist: {scores_path}")
    scores = read_json(scores_path)
    if scores.get("stage1_checkpoint") != _stage1_ref(config):
        raise ValueError("stage2_scores.json belongs to a different Stage 1 checkpoint")
    if scores.get("stage1_recovery_epochs_completed") != start_payload.get("recovery_epochs_completed"):
        raise ValueError("stage2_scores.json was calibrated from a different Stage 1 recovery epoch")
    if scores.get("mlp_widths") != mlp_widths:
        raise ValueError("stage2_scores.json MLP widths differ from the Stage 1 checkpoint")
    if ("resolution" in scores
            and int(scores["resolution"]) != int(config["model"]["resolution"])):
        raise ValueError("stage2_scores.json was calibrated at a different resolution")
    layers = scores["layers"]
    heads = len(layers[0]["qk_order"])
    original = len(layers[0]["qk_order"][0])
    allocation_cfg = config["allocation"]
    step = int(allocation_cfg["group_channels_per_head"])
    min_width = int(allocation_cfg["min_qk_width"])
    grid = list(range(original, min_width - 1, -step))
    sens_qk = [option_sensitivity(row["qk_order"], torch.tensor(row["taylor_qk"]), grid)
               for row in layers]
    sens_v = [option_sensitivity(row["v_order"], torch.tensor(row["taylor_v"]), grid)
              for row in layers]
    unit_costs = attention_unit_costs(backbone)
    couple = bool(allocation_cfg.get("couple_qk_v", False))
    layer_count = len(sens_qk)
    if v2:
        targets = {int(b): float(r) for b, r in rebudget["target_vs_stage1_b"].items()}
        print(f"[stage2/allocate] latency_constrained targets vs Stage 1: {targets}; "
              f"parameter budget {budget_params}", flush=True)

        def run_choice(name: str, coupled: bool) -> dict[str, object]:
            if name == "uniform":
                return uniform_allocation(NormalizedMultiBatchAttentionLUT(luts), layer_count,
                                          budget_params, unit_costs, heads, step, min_width,
                                          original, 1.0, couple_qk_v=coupled)
            return allocate_latency_constrained(
                luts, targets, sens_qk, sens_v, budget_params, unit_costs, heads, step,
                min_width, original, couple_qk_v=coupled)

        report_all = {
            "latency_constrained": run_choice("latency_constrained", couple),
            "uniform": run_choice("uniform", couple),
        }
    else:
        def run_choice(name: str, coupled: bool) -> dict[str, object]:
            if name == "uniform":
                return uniform_allocation(lut, layer_count, budget_params, unit_costs, heads,
                                          step, min_width, original, lut.baseline["mean_ms"],
                                          couple_qk_v=coupled)
            return allocate_attention_budget(
                lut, sens_qk, sens_v, budget_params, unit_costs, heads, step, min_width,
                original, float(allocation_cfg["gamma"]), lut.baseline["mean_ms"],
                mode=name, couple_qk_v=coupled)

        report_all = {name: run_choice(name, couple) for name in
                      ("objective", "latency_only", "sensitivity_only", "uniform")}
    choice = str(allocation_cfg["plan_choice"])
    chosen = report_all[choice]
    gate_cfg = allocation_cfg.get("latency_gate")
    gate_record = None
    if gate_cfg is not None and gate_cfg.get("enabled"):
        gate_batches = (
            [int(b) for b in gate_cfg["batch_sizes"]] if gate_cfg.get("batch_sizes")
            else ([int(b) for b in config["latency_context"]["batch_sizes"]] if v2
                  else [int(config["lut_profile_attention"]["batch_size"])]))
        gate_warmup = int(gate_cfg.get("warmup", 10))
        gate_measurements = int(gate_cfg.get("measurements", 30))

        def _measure(result: Mapping[str, Any]) -> dict[str, Any]:
            return verify_stage2_candidate_latency(
                backbone, result["qk_widths"], result["v_widths"], gate_batches,
                device, int(config["model"]["resolution"]), gate_warmup,
                gate_measurements, int(config["seed"]))

        def _stage1_fallback() -> dict[str, object]:
            adapter = NormalizedMultiBatchAttentionLUT(luts) if v2 else lut
            result: dict[str, object] = {
                "mode": f"{choice}_stage1_fallback",
                "qk_widths": [original] * layer_count,
                "v_widths": [original] * layer_count,
                "groups": {"qk": 0, "v": 0},
                "parameters_used": 0,
                "budget_params": int(budget_params),
                "predicted_mean_ms": adapter.predict(
                    [original] * layer_count, [original] * layer_count, original, original),
                "predicted_ratio": 1.0,
                "couple_qk_v": couple,
                "evidence": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
            }
            if v2:
                result["predicted_ratio_b"] = {str(b): 1.0 for b in luts}
                result["meets_targets"] = True
            return result

        gate_status, report_all, gate_attempts = _apply_latency_gate(
            choice=choice, report_all=report_all, coupled=couple,
            measure=_measure, recouple=lambda: run_choice(choice, True),
            stage1_fallback=_stage1_fallback)
        chosen = report_all[choice]
        gate_record = {"status": gate_status, "attempts": gate_attempts,
                       "config": dict(gate_cfg)}
        print(f"[stage2/allocate] latency_gate status={gate_status}", flush=True)
    qk_orders = [row["qk_order"] for row in layers]
    v_orders = [row["v_order"] for row in layers]
    plans = {}
    for name, result in report_all.items():
        plans[name] = _plan_from_allocation(result["qk_widths"], result["v_widths"],
                                          qk_orders, v_orders, original)
    macs = {name: _allocation_macs(backbone, config, result)
            for name, result in report_all.items()}
    record = {
        "stage1_checkpoint": _stage1_ref(config),
        "stage1_recovery_epochs_completed": start_payload.get("recovery_epochs_completed"),
        "resolution": int(config["model"]["resolution"]),
        "lut_path": str(lut_path.resolve()),
        "lut_context": lut.context,
        "plan_choice": choice,
        "allocation_config": dict(allocation_cfg),
        "budget_params": budget_params,
        "B_remaining_after": budget_params - int(chosen["parameters_used"]),
        "unit_costs": dict(unit_costs),
        "grid": {"original_width": original, "min_width": min_width, "step": step,
                 "heads": heads},
        "report": report_all,
        "stage2_plan": {str(block): spec for block, spec in plans[choice].items()},
        "control_plans": {name: {str(block): spec for block, spec in plan.items()}
                          for name, plan in plans.items()},
        "mac_estimates": macs,
        "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
    }
    if gate_record is not None:
        record["latency_gate"] = gate_record
    if rebudget is not None:
        record["rebudget"] = rebudget
        predicted_ratios = chosen.get("predicted_ratio_b") or {}
        record["predicted_ratio_vs_stage1_b"] = chosen.get("predicted_ratio_b")
        if rebudget.get("latency_baseline") == "source":
            record["predicted_ratio_vs_source_b"] = dict(predicted_ratios)
        else:
            record["predicted_ratio_vs_source_b"] = {
                b: float(r) * float(rebudget["stage1_measured_ratio_b"][b])
                for b, r in predicted_ratios.items()}
        record["allocation_status"] = chosen.get("status")
        print(f"[stage2/allocate] status={chosen.get('status')} predicted vs source: "
              f"{record['predicted_ratio_vs_source_b']}", flush=True)
    path = output / "stage2_allocation.json"
    write_json(path, record)
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.log_widths("stage2_allocate/qk_width", chosen["qk_widths"])
        wb.log_widths("stage2_allocate/v_width", chosen["v_widths"])
        wb.update_summary({"stage2_allocate": {
            "plan_choice": choice,
            "budget_params": budget_params,
            "parameters_used": chosen["parameters_used"],
            "B_remaining_after": record["B_remaining_after"],
            "predicted_mean_ms": chosen["predicted_mean_ms"],
            "predicted_ratio": chosen["predicted_ratio"],
            "qk_widths": chosen["qk_widths"],
            "v_widths": chosen["v_widths"],
            "mac_estimate": macs.get(choice),
        }})
    print(f"Wrote Stage 2 allocation: {path}", flush=True)
    print(f"{'block':>5} {'w_qk':>5} {'w_v':>5}", flush=True)
    for block, (wq, wv) in enumerate(zip(chosen["qk_widths"], chosen["v_widths"])):
        print(f"{block:>5} {wq:>5} {wv:>5}", flush=True)
    print(f"parameters_used={chosen['parameters_used']} budget={budget_params} "
          f"predicted_mean_ms={chosen['predicted_mean_ms']:.3f} "
          f"ratio={chosen['predicted_ratio']:.4f}", flush=True)
    return path


def _zero_attention_channels(backbone: torch.nn.Module,
                             plan: Mapping[int, Mapping[str, list[list[int]]]]) -> None:
    """Mask a model in place to match a Stage 2 plan (no fold, scale unchanged)."""
    layers = backbone.encoder.layer
    with torch.no_grad():
        for block, spec in plan.items():
            layer = layers[int(block)]
            attn = layer.attention.attention
            heads = attn.num_attention_heads
            qk, v = attn.qk_head_size, attn.value_head_size
            if "qk" in spec:
                for head, keep in enumerate(spec["qk"]):
                    removed = sorted(set(range(qk)) - set(int(c) for c in keep))
                    for name in ("query", "key"):
                        linear = getattr(attn, name)
                        linear.weight[[head * qk + c for c in removed]] = 0
                        if linear.bias is not None:
                            linear.bias[[head * qk + c for c in removed]] = 0
            if "v" in spec:
                for head, keep in enumerate(spec["v"]):
                    removed = sorted(set(range(v)) - set(int(c) for c in keep))
                    attn.value.weight[[head * v + c for c in removed]] = 0
                    if attn.value.bias is not None:
                        attn.value.bias[[head * v + c for c in removed]] = 0
                    layer.attention.output.dense.weight[:,
                        [head * v + c for c in removed]] = 0


def _compare_masked_and_dense_stage2(masked_bb: torch.nn.Module,
                                     dense_bb: torch.nn.Module,
                                     plan: Mapping[int, Mapping[str, list[list[int]]]],
                                     folds: Mapping[int, float]) -> None:
    """Weight-level gate: K/V/O kept slices equal, Q kept slice equals masked*fold."""
    for block, spec in plan.items():
        masked_attn = masked_bb.encoder.layer[int(block)].attention.attention
        dense_attn = dense_bb.encoder.layer[int(block)].attention.attention
        heads = masked_attn.num_attention_heads
        qk, v = masked_attn.qk_head_size, masked_attn.value_head_size
        if "qk" in spec:
            keep_flat = [head * qk + c for head, row in enumerate(spec["qk"])
                         for c in row]
            index = torch.as_tensor(keep_flat, dtype=torch.long)
            if not torch.equal(masked_attn.key.weight[index], dense_attn.key.weight):
                raise ValueError(f"Stage 2 dense K differs from masked kept rows at block {block}")
            if masked_attn.key.bias is not None and not torch.equal(
                    masked_attn.key.bias[index], dense_attn.key.bias):
                raise ValueError(f"Stage 2 dense K bias differs at block {block}")
            factor = float(folds.get(int(block), 1.0))
            if not torch.allclose(masked_attn.query.weight[index] * factor,
                                  dense_attn.query.weight, atol=1e-6):
                raise ValueError(f"Stage 2 dense Q differs from folded masked rows at block {block}")
            if masked_attn.query.bias is not None and not torch.allclose(
                    masked_attn.query.bias[index] * factor, dense_attn.query.bias, atol=1e-6):
                raise ValueError(f"Stage 2 dense Q bias differs at block {block}")
            heads = heads  # keep index arithmetic explicit
        if "v" in spec:
            keep_flat = [head * v + c for head, row in enumerate(spec["v"]) for c in row]
            index = torch.as_tensor(keep_flat, dtype=torch.long)
            if not torch.equal(masked_attn.value.weight[index], dense_attn.value.weight):
                raise ValueError(f"Stage 2 dense V differs from masked kept rows at block {block}")
            if masked_attn.value.bias is not None and not torch.equal(
                    masked_attn.value.bias[index], dense_attn.value.bias):
                raise ValueError(f"Stage 2 dense V bias differs at block {block}")
            masked_dense = masked_bb.encoder.layer[int(block)].attention.output.dense.weight
            dense_dense = dense_bb.encoder.layer[int(block)].attention.output.dense.weight
            if not torch.equal(masked_dense[:, index], dense_dense):
                raise ValueError(f"Stage 2 dense O columns differ at block {block}")


def densify(config: Mapping[str, Any], device: torch.device | None = None) -> Path:
    _validate_stage2_config(config, "densify")
    if device is None:
        device, _seed = _configure_runtime(config)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    allocation_path = output / "stage2_allocation.json"
    if not allocation_path.is_file():
        raise FileNotFoundError(f"Stage 2 allocation does not exist: {allocation_path}")
    allocation = read_json(allocation_path)
    if allocation.get("stage1_checkpoint") != _stage1_ref(config):
        raise ValueError("stage2_allocation.json belongs to a different Stage 1 checkpoint")
    stage2_plan = {int(block): spec for block, spec in allocation["stage2_plan"].items()}
    policy = str(config["densify"]["qk_scale_policy"])
    reference, reference_bb, _args, start_payload, budget_before, mlp_widths = \
        _load_stage1_start(config, device)
    if allocation.get("stage1_recovery_epochs_completed") != start_payload.get("recovery_epochs_completed"):
        raise ValueError("Stage 2 allocation was computed from a different Stage 1 recovery epoch")
    if ("resolution" in allocation
            and int(allocation["resolution"]) != int(config["model"]["resolution"])):
        raise ValueError("Stage 2 allocation was computed at a different resolution")
    masked = copy.deepcopy(reference)
    masked_bb = masked.backbone[0].encoder.encoder
    _zero_attention_channels(masked_bb, stage2_plan)
    dense = copy.deepcopy(reference)
    dense_bb = dense.backbone[0].encoder.encoder
    ledger, folds = build_stage2_dense_model(dense, stage2_plan, policy)
    stage1_plan = _dense_plan(start_payload)
    structure = validate_stage2_dense_structure(reference, dense, stage1_plan, stage2_plan)
    _compare_masked_and_dense_stage2(masked_bb, dense_bb, stage2_plan, folds)
    resolution = int(config["model"]["resolution"])
    sample = torch.randn((1, 3, resolution, resolution),
                         generator=torch.Generator().manual_seed(int(config.get("seed", 0))),
                         dtype=torch.float32).to(device)
    with torch.no_grad():
        if policy == "preserve_original_temperature":
            _compare_outputs(_features(masked_bb(sample)), _features(dense_bb(sample)),
                             "encoder_outputs")
            equivalence = "PASS"
        else:
            equivalence = "NOT_EQUIVALENT_BY_DESIGN"
        diffs: dict[str, float] = {}
        _max_output_diffs(masked(sample), dense(sample), "detector_outputs", diffs)
    compensation_rows = None
    o_proj = config["densify"].get("o_proj_ls") or {}
    if o_proj.get("enabled"):
        del masked, masked_bb
        train = evaluation_dataset(Path(config["coco_root"]), "train", resolution)
        count = int(o_proj["calib_images"]) + int(o_proj["holdout_images"])
        indices = random.Random(int(o_proj["seed"])).sample(range(len(train)), count)
        batch_size = int(o_proj["batch_size"])

        def batches(selected):
            def generate():
                for start in range(0, len(selected), batch_size):
                    yield torch.stack([train[i][0] for i in selected[start:start + batch_size]])
            return generate

        print(f"[stage2/compensate] O-projection ridge refit on {len(stage2_plan)} changed blocks",
              flush=True)
        compensation_rows = refit_attention_output_sequential(
            dense_bb, reference_bb, list(stage2_plan), batches(indices[:int(o_proj["calib_images"])]),
            batches(indices[int(o_proj["calib_images"]):]),
            [float(v) for v in o_proj["lam_rel_grid"]], device,
            log=lambda line: print(line, flush=True))
    p1 = count_encoder_parameters(reference_bb)
    p2 = count_encoder_parameters(dense_bb)
    budget_after = budget_before - (p1 - p2)
    metadata = {key: value for key, value in start_payload.items()
                if key != "full_detector_state_dict"}
    scores_summary = None
    scores_path = output / "stage2_scores.json"
    if scores_path.is_file():
        scores = read_json(scores_path)
        scores_summary = {"path": str(scores_path.resolve()),
                          "image_count": scores.get("image_count"),
                          "vbmf_rank_stats": [row["vbmf_rank_stats"] for row in scores["layers"]]}
    plan_choice = str(allocation.get("plan_choice", "objective"))
    metadata.pop("optimizer_state", None)
    metadata.pop("recovery_optimizer_steps", None)
    metadata.update({
        "stage": "stage2_dense_unrecovered",
        "source_model_family": _model_family(config),
        "stage1_dense_plan": {str(k): v for k, v in stage1_plan.items()},
        "stage1_checkpoint_path": _stage1_ref(config),
        "stage1_recovery_epochs_completed": start_payload.get("recovery_epochs_completed"),
        "stage2_plan": {str(block): spec for block, spec in stage2_plan.items()},
        "qk_scale_policy": policy,
        "qk_scale_fold": {str(block): float(factor) for block, factor in folds.items()},
        "stage2_dense_ledger": ledger,
        "P1": p1,
        "P2": p2,
        "D_A_actual": p1 - p2,
        "B_remaining_before": budget_before,
        "B_remaining_after": budget_after,
        "B_remaining": budget_after,
        "allocation": {"plan_choice": plan_choice,
                       "parameters_used": int(allocation["report"][plan_choice]
                                              ["parameters_used"]),
                       "predicted_mean_ms": allocation["report"][plan_choice]
                       ["predicted_mean_ms"]},
        "per_layer_qk_width": structure["qk_widths"],
        "per_layer_v_width": structure["v_widths"],
        "target_resolution": resolution,
        "lut_context": allocation.get("lut_context"),
        "scores_summary": scores_summary,
        "recovery_state": "unrecovered",
        "dense_structure": structure,
        "compensation": ({"mode": "attention_output_ridge_sequential", "layers": compensation_rows}
                         if compensation_rows is not None else None),
    })
    checkpoint_path = output / STAGE2_FILES.dense_unrecovered
    save_stage1_checkpoint(str(checkpoint_path), dense, metadata)
    summary = {}
    for key, value in metadata.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            summary[key] = "<non-serializable>"
        else:
            summary[key] = value
    write_json(output / "stage2_dense_summary.json", summary)
    reloaded_source, _rbb, _rargs, _rinfo = _load_source(config, device)
    reloaded, _reloaded_payload = load_stage2_checkpoint(
        str(checkpoint_path), reloaded_source, device)
    reloaded_bb = reloaded.backbone[0].encoder.encoder
    validate_stage2_dense_structure(reference, reloaded, stage1_plan, stage2_plan)
    write_json(output / "stage2_dense_reload.json", {
        "checkpoint": str(checkpoint_path.resolve()),
        "strict_load": True,
        "structure": structure,
        "masked_dense_equivalence": equivalence,
        "equivalence_gate": "exact_weight_equality(K/V/O) + Q fold 1e-6 + "
                            "encoder_outputs(atol=rtol=1e-4)",
        "detector_output_max_abs_diffs": diffs,
        "detector_outputs_note": "raw outputs compared on a synthetic input are diagnostics only; "
                                 "the iterative decoder chaotically amplifies FP reduction-order noise",
        "compensation": compensation_rows,
        "compensation_note": "equivalence gate is checked before the O-projection refit",
    })
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.update_summary({"stage2_dense": {
            "P1": p1,
            "P2": p2,
            "D_A_actual": p1 - p2,
            "B_remaining_before": budget_before,
            "B_remaining_after": budget_after,
            "per_layer_qk_width": structure["qk_widths"],
            "per_layer_v_width": structure["v_widths"],
            "masked_dense_equivalence": equivalence,
            "detector_output_max_abs_diffs": diffs,
        }})
    print(f"Wrote strict-reloadable Stage 2 dense checkpoint: {checkpoint_path}", flush=True)
    return checkpoint_path


def _reuse_check(config: Mapping[str, Any], record: Mapping[str, Any], label: str) -> None:
    if record.get("stage1_checkpoint") != _stage1_ref(config):
        raise ValueError(f"{label} belongs to a different Stage 1 checkpoint; "
                         "delete the artifact or use a new output_dir")


def _reuse_dense_checkpoint(config: Mapping[str, Any], path: Path,
                            allocation: Mapping[str, Any], stage1_epoch: Any,
                            recovered: bool = False) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("stage1_checkpoint_path") != _stage1_ref(config)
            or payload.get("stage2_plan") != allocation.get("stage2_plan")
            or payload.get("stage1_recovery_epochs_completed") != stage1_epoch
            or ("target_resolution" in payload
                and int(payload["target_resolution"]) != int(config["model"]["resolution"]))
            or payload.get("qk_scale_policy") != config["densify"]["qk_scale_policy"]
            or payload.get("source_checkpoint_path") != str(Path(config["model_checkpoint"]).resolve())):
        raise ValueError(f"{path.name} differs from the configured Stage 1 source or Stage 2 plan")
    if recovered and (payload.get("recovery_config") != config["recovery"]
                      or int(payload.get("recovery_epochs_completed") or 0) != int(config["recovery"]["epochs"])):
        raise ValueError(f"{path.name} was recovered with a different configuration or epoch count")


def run_all(config: Mapping[str, Any], config_path: Path) -> None:
    _validate_stage2_config(config, "run-all")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
    _model, _backbone, _args, start_payload, budget_params, widths = _load_stage1_start(config, device)
    stage1_epoch = start_payload.get("recovery_epochs_completed")
    del _model
    v2 = config.get("pipeline_version") == 2
    external_lut = bool(config["allocation"].get("external_lut", False))
    allocation_cfg = config["allocation"]
    lut_widths = list(range(
        64,
        int(allocation_cfg["min_qk_width"]) - 1,
        -int(allocation_cfg["group_channels_per_head"]),
    ))
    if v2:
        batches = [int(b) for b in config["latency_context"]["batch_sizes"]]
        lut_path = Path(str(config["attention_lut_path"]))
        lut_paths = [Path(str(lut_path).format(batch=b)) for b in batches]
        if any(not p.is_file() for p in lut_paths):
            if external_lut:
                missing = [str(p) for p in lut_paths if not p.is_file()]
                raise FileNotFoundError(f"External attention LUTs missing: {missing}")
            profile_attn_lut(config, config_path)
        else:
            for batch, path in zip(batches, lut_paths):
                lut = AttentionWidthLatencyLUT.load(path)
                if external_lut:
                    _validate_external_lut(lut, config, widths, lut_widths)
                else:
                    lut.validate_context(_attn_lut_context(config, device, widths, batch), _device_name(device))
    else:
        lut_path = Path(config["attention_lut_path"]) if config.get("attention_lut_path") \
            else output / "attn_width_lut.json"
        if not lut_path.is_file():
            if external_lut:
                raise FileNotFoundError(f"External attention LUT missing: {lut_path}")
            profile_attn_lut(config, config_path)
        else:
            lut = AttentionWidthLatencyLUT.load(lut_path)
            if external_lut:
                _validate_external_lut(lut, config, widths, lut_widths)
            else:
                lut.validate_context(_attn_lut_context(config, device, widths), _device_name(device))
    scores_path = output / "stage2_scores.json"
    if scores_path.is_file():
        scores = read_json(scores_path)
        _reuse_check(config, scores, "stage2_scores.json")
        if (scores.get("calibration") != config["calibration"]
                or scores.get("scoring") != config["scoring"]
                or scores.get("stage1_recovery_epochs_completed") != stage1_epoch):
            raise ValueError("Saved Stage 2 scores use a different calibration or scoring policy")
    else:
        calibrate(config)
    allocation_path = output / "stage2_allocation.json"
    if allocation_path.is_file():
        allocation = read_json(allocation_path)
        _reuse_check(config, allocation, "stage2_allocation.json")
        if (allocation.get("allocation_config") != config["allocation"]
                or allocation.get("lut_path") != str(lut_path.resolve())
                or allocation.get("stage1_recovery_epochs_completed") != stage1_epoch):
            raise ValueError("Saved Stage 2 allocation uses a different budget policy or LUT")
        if v2 and allocation_cfg["budget_source"] == "direct_target":
            rebudget = allocation.get("rebudget") or {}
            if (rebudget.get("latency_baseline") != "source"
                    or rebudget.get("target_latency_ratio") != float(config["budget"]["target_latency_ratio"])
                    or allocation.get("budget_params") != budget_params):
                raise ValueError("Saved Stage 2 direct-target allocation differs from the requested "
                                 "source baseline or budget; use a new output_dir")
    else:
        allocate(config)
        allocation = read_json(allocation_path)
    dense_path = output / STAGE2_FILES.dense_unrecovered
    if not dense_path.is_file():
        densify(config, device=device)
    else:
        _reuse_dense_checkpoint(config, dense_path, allocation, stage1_epoch)
    before_path = output / STAGE2_FILES.ap_before
    if before_path.is_file():
        before = read_json(before_path)
        if before.get("stage1_checkpoint") != str(dense_path.resolve()):
            raise ValueError("Saved pre-recovery AP belongs to a different Stage 2 checkpoint")
    else:
        evaluate_before(config, files=STAGE2_FILES, validate=False)
    recovered_path = output / STAGE2_FILES.recovered
    if not recovered_path.is_file():
        distill_stage1(config, files=STAGE2_FILES, validate=False)
    else:
        _reuse_dense_checkpoint(config, recovered_path, allocation, stage1_epoch, recovered=True)
    after_path = output / STAGE2_FILES.ap_after
    if after_path.is_file():
        after = read_json(after_path)
        if after.get("stage1_checkpoint") != str(recovered_path.resolve()):
            raise ValueError("Saved post-recovery AP belongs to a different Stage 2 checkpoint")
    else:
        evaluate_after(config, files=STAGE2_FILES, validate=False)


@tracked_entrypoint("run_encoder_stage2", worker_commands=("__attn-lut-worker",))
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", help="Action or, for JSON action mode, a config file path")
    parser.add_argument("config_positional", nargs="?", help="Config path after an explicit action")
    parser.add_argument("--config", type=Path, help="Unified Stage 2 JSON config")
    parser.add_argument("--round-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--round-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.command == "__attn-lut-worker":
        if cli.config is None or cli.round_index is None or cli.round_output is None:
            parser.error("attention LUT worker requires --config, --round-index, --round-output")
        config = read_json(cli.config)
        _validate_stage2_config(config, "__attn-lut-worker")
        _profile_attn_lut_worker(config, cli.round_index, cli.round_output, cli.batch_size)
        return
    config_path = cli.config
    action = None
    if cli.command in STAGE2_ACTIONS:
        action = cli.command
        config_path = config_path or (Path(cli.config_positional) if cli.config_positional else None)
    elif cli.command is not None:
        config_path = config_path or Path(cli.command)
        if cli.config_positional is not None:
            parser.error("Use an action followed by a config path, or pass only the config path")
    if config_path is None:
        parser.error("Provide an action and --config, or provide a config file path")
    config = read_json(config_path)
    action = str(action or config.get("action", ""))
    if action not in STAGE2_ACTIONS:
        parser.error(f"Unknown Stage 2 action: {action!r}")
    _validate_stage2_config(config, action)
    output = Path(config["output_dir"]) if config.get("output_dir") else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "command.json", {"action": action, "config_path": str(config_path.resolve()),
                                             "command_line": sys.argv,
                                             "evidence_note": "Code execution does not imply experiment acceptance"})
        report(output, "running", action=action)
    try:
        with EncoderWandbLogger(config, stage="stage2", action=action):
            if action == "profile-attn-lut":
                profile_attn_lut(config, config_path)
            elif action == "calibrate":
                calibrate(config)
            elif action == "allocate":
                allocate(config)
            elif action == "densify":
                densify(config)
            elif action == "evaluate-before":
                evaluate_before(config, files=STAGE2_FILES, validate=False)
            elif action == "distill":
                distill_stage1(config, files=STAGE2_FILES, validate=False)
            elif action == "evaluate-after":
                evaluate_after(config, files=STAGE2_FILES, validate=False)
            elif action == "evaluate-epochs":
                evaluate_epochs(config, files=STAGE2_FILES, validate=False)
            else:
                run_all(config, config_path)
        if output is not None:
            status_path = output / "status.json"
            status_state = read_json(status_path).get("state") if status_path.is_file() else None
            if status_state != "completed_no_ap_evaluated":
                report(output, "completed", action=action)
    except Exception as error:
        if output is not None:
            report(output, "failed", action=action, error=repr(error),
                   traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
