"""Run Stage 1 MLP-only pruning, densification, distillation, and fullval AP."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import inspect
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from rfdetr.config import RFDETRMediumConfig, RFDETRNanoConfig
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms_square_div_64
from rfdetr.main import populate_args
from rfdetr.models import build_criterion_and_postprocessors, build_model
from rfdetr.models.backbone.encoder_distill import gt_anchored_positive_soft_kd
from rfdetr.models.backbone.encoder_iterative import (
    MLPWidthLatencyLUT,
    Stage1Budget,
    Stage1PruningController,
    WindowScoreEMA,
)
from rfdetr.models.backbone.encoder_attention_budget import (
    AttentionWidthLatencyLUT,
    attention_mac_reduction_estimate,
    attention_unit_costs,
)
from rfdetr.models.backbone.encoder_budget_allocator import MultiBatchLUT, plan_pipeline_budget
from rfdetr.models.backbone.encoder_compensation import refit_mlp_fc2_sequential
from rfdetr.models.backbone.encoder_feasibility import (
    lut_floor_by_budget,
    lut_floor_by_width,
    mac_reduction_estimate,
    stage2_upper_bound_estimate,
)
from rfdetr.models.backbone.encoder_motivation import assert_small_reference
from rfdetr.models.backbone.encoder_pruning import (
    build_stage1_dense_model,
    compressed_encoder_stage,
    count_encoder_parameters,
    encoder_macs,
    load_compressed_encoder_checkpoint,
    load_stage1_checkpoint,
    prune_encoder,
    save_stage1_checkpoint,
    truncate_decoder_layers,
    validate_stage1_dense_structure,
)
from rfdetr.models.backbone.encoder_scores import nvit_mlp_channel_scores
from rfdetr.util.get_param_dicts import get_param_dict
from rfdetr.util.experiment_tracking import tracked_entrypoint
from rfdetr.util.training_progress import TrainingProgress
from rfdetr.util.utils import ModelEma
from rfdetr.util.wandb_logger import (
    EncoderWandbLogger,
    get_active_wandb_logger,
    validate_wandb_config,
)
from run_encoder_pruning_probe import dataset as evaluation_dataset
from run_encoder_pruning_probe import load_detector, report, write_json
from run_encoder_motivation import measure_ap


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _value(config: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = config
    for name in dotted_path.split("."):
        if not isinstance(current, Mapping) or name not in current:
            return None
        current = current[name]
    return current


def _require(config: Mapping[str, Any], names: Sequence[str]) -> None:
    missing = [name for name in names if _value(config, name) is None]
    if missing:
        raise ValueError("Fill required config fields before this action: " + ", ".join(missing))


SUPPORTED_RESOLUTIONS = frozenset({384, 416, 448, 576})
SUPPORTED_MODEL_FAMILIES = frozenset({"rfdetr_medium", "rfdetr_nano"})


def _model_family(config: Mapping[str, Any]) -> str:
    """Return validated model family (defaulting to rfdetr_medium for legacy callers)."""
    family = str((config.get("model") or {}).get("family") or "rfdetr_medium")
    if family not in SUPPORTED_MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model.family={family!r}; expected one of {sorted(SUPPORTED_MODEL_FAMILIES)}"
        )
    return family


def _expected_source_resolution(family: str) -> int:
    return 384 if family == "rfdetr_nano" else 576


def validate_supported_resolution(resolution: Any, *, divisor: int = 32) -> int:
    """Validate an encoder input resolution in {384, 416, 448, 576} divisible by patch_size*num_windows."""
    if isinstance(resolution, bool):
        raise ValueError("model.resolution must be an integer in {384, 416, 448, 576}")
    value = int(resolution)
    if value not in SUPPORTED_RESOLUTIONS or value % divisor != 0:
        raise ValueError(
            f"Unsupported model.resolution={value}; expected one of {sorted(SUPPORTED_RESOLUTIONS)} "
            f"divisible by {divisor}"
        )
    return value


def _validate_optional_decoder_layers(model_cfg: Mapping[str, Any]) -> int | None:
    """Validate optional ``model.decoder_layers`` in [1, 4]."""
    raw = model_cfg.get("decoder_layers")
    if raw is None:
        return None
    if type(raw) is not int or raw < 1 or raw > 4:
        raise ValueError("model.decoder_layers must be an integer in [1, 4]")
    return int(raw)


def _validate_output_kd(output_kd: Any) -> None:
    if output_kd is None:
        return
    if not isinstance(output_kd, Mapping):
        raise ValueError("recovery.output_kd must be an object")
    mode = output_kd.get("mode", "legacy_pseudo")
    if mode not in ("legacy_pseudo", "gt_anchored_pos_soft"):
        raise ValueError("recovery.output_kd.mode must be legacy_pseudo or gt_anchored_pos_soft")
    common_keys = {"enabled", "mode", "weight", "score_threshold"}
    mode_keys = (
        {"cls_weight", "hs_weight", "temperature", "iou_threshold", "only_when_teacher_better"}
        if mode == "gt_anchored_pos_soft" else {"max_pseudo", "min_box_area"}
    )
    if unknown := set(output_kd) - common_keys - mode_keys:
        raise ValueError(f"Unsupported recovery.output_kd fields for {mode}: {sorted(unknown)}")
    if "enabled" in output_kd and type(output_kd["enabled"]) is not bool:
        raise ValueError("recovery.output_kd.enabled must be true or false")

    for name in ("weight", "min_box_area", "cls_weight", "hs_weight",
                 "temperature", "iou_threshold", "score_threshold"):
        if name in output_kd:
            value = output_kd[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"recovery.output_kd.{name} must be finite and nonnegative")
    threshold = output_kd.get("score_threshold", 0.3)
    if mode == "gt_anchored_pos_soft":
        if threshold >= 1:
            raise ValueError("recovery.output_kd.score_threshold must be in [0, 1)")
        if output_kd.get("iou_threshold", 0.5) > 1:
            raise ValueError("recovery.output_kd.iou_threshold must be in [0, 1]")
        if output_kd.get("temperature", 2.0) <= 0:
            raise ValueError("recovery.output_kd.temperature must be positive")
        if output_kd.get("cls_weight", 1.0) + output_kd.get("hs_weight", 0.5) <= 0:
            raise ValueError("recovery.output_kd requires at least one positive cls_weight or hs_weight")
        if type(output_kd.get("only_when_teacher_better", False)) is not bool:
            raise ValueError("recovery.output_kd.only_when_teacher_better must be true or false")
        return

    if not 0 < threshold < 1:
        raise ValueError("recovery.output_kd.score_threshold must be in (0, 1)")
    if ("max_pseudo" in output_kd
            and (type(output_kd["max_pseudo"]) is not int or output_kd["max_pseudo"] < 1)):
        raise ValueError("recovery.output_kd.max_pseudo must be a positive integer")
    if output_kd.get("enabled") is True:
        for required_key in ("weight", "score_threshold", "max_pseudo"):
            if output_kd.get(required_key) is None:
                raise ValueError(f"recovery.output_kd.{required_key} is required when output_kd.enabled=true")


def _needs_recovery_teacher(recovery: Mapping[str, Any]) -> bool:
    return (float(recovery["lambda_feature_recovery"]) > 0
            or (recovery.get("output_kd") or {}).get("enabled") is True)


def _validate_teacher_config(config: Mapping[str, Any]) -> None:
    recovery = config["recovery"]
    feature_weight = recovery["lambda_feature_recovery"]
    if (type(feature_weight) not in (int, float)
            or not math.isfinite(feature_weight) or feature_weight < 0):
        raise ValueError("recovery.lambda_feature_recovery must be finite and nonnegative")
    teacher = config.get("teacher", {})
    if not isinstance(teacher, Mapping):
        raise ValueError("teacher must be an object")
    family = teacher.get("family")
    if family is not None and family not in ("rfdetr_medium", "rfdetr_nano"):
        raise ValueError("teacher.family must be rfdetr_medium or rfdetr_nano")
    needed = _needs_recovery_teacher(recovery)
    checkpoint = teacher.get("checkpoint", "same_as_model_checkpoint")
    if checkpoint in (None, "none"):
        if needed:
            raise ValueError("teacher.checkpoint must select weights when feature recovery or output KD is enabled")
    elif checkpoint != "same_as_model_checkpoint":
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("teacher.checkpoint must select a model checkpoint, a file path, or none")
        if not Path(checkpoint).is_file():
            raise ValueError(f"teacher.checkpoint does not exist: {checkpoint}")
    if not needed:
        return
    if teacher.get("mode", "eval") != "eval" or teacher.get("no_grad", True) is not True:
        raise ValueError("Recovery requires an eval/no_grad teacher")
    if float(feature_weight) > 0:
        epsilon = teacher.get("feature_eps", 1e-6)
        if (teacher.get("feature_taps", "actual_four_encoder_outputs") != "actual_four_encoder_outputs"
                or teacher.get("feature_loss", "relative_mse") != "relative_mse"
                or type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError("Feature recovery requires four Encoder outputs, relative_mse and positive feature_eps")
    if teacher.get("resolution") is not None:
        if validate_supported_resolution(teacher["resolution"]) < int(config["model"]["resolution"]):
            raise ValueError("teacher.resolution must be >= model.resolution")


def _validate_recovery_extras(recovery: Mapping[str, Any]) -> None:
    """Validate trainable scope, optional LRs, EMA settings, and output KD config."""
    scope = recovery.get("trainable_scope", "encoder_only")
    if (int(recovery["epochs"]) < 1 or int(recovery["batch_size"]) < 1
            or int(recovery["grad_accum_steps"]) < 1
            or scope not in {"encoder_only", "encoder_decoder", "full"}):
        raise ValueError("Recovery requires positive epochs/batch/accumulation and a known trainable_scope")
    if scope in {"encoder_decoder", "full"}:
        raw_dec_lr = recovery.get("lr_decoder")
        if (raw_dec_lr is None or isinstance(raw_dec_lr, bool)
                or not math.isfinite(float(raw_dec_lr)) or float(raw_dec_lr) <= 0):
            raise ValueError("recovery.lr_decoder must be positive when trainable_scope is encoder_decoder or full")
    for lr_key in ("lr_projector", "lr_heads"):
        raw_lr = recovery.get(lr_key)
        if raw_lr is not None and (
            isinstance(raw_lr, bool) or not math.isfinite(float(raw_lr)) or float(raw_lr) <= 0
        ):
            raise ValueError(f"recovery.{lr_key} must be finite and positive when set")
    ema_cfg = recovery.get("ema")
    if ema_cfg is not None:
        if not isinstance(ema_cfg, Mapping) or set(ema_cfg) - {"enabled", "decay", "tau"}:
            raise ValueError("recovery.ema may contain enabled, decay, tau only")
        if "enabled" in ema_cfg and type(ema_cfg["enabled"]) is not bool:
            raise ValueError("recovery.ema.enabled must be true or false")
        if "decay" in ema_cfg and (
            not isinstance(ema_cfg["decay"], (int, float)) or isinstance(ema_cfg["decay"], bool)
            or not math.isfinite(float(ema_cfg["decay"])) or not 0 < float(ema_cfg["decay"]) < 1
        ):
            raise ValueError("recovery.ema.decay must be in (0, 1)")
        if "tau" in ema_cfg and (
            not isinstance(ema_cfg["tau"], (int, float)) or isinstance(ema_cfg["tau"], bool)
            or not math.isfinite(float(ema_cfg["tau"])) or float(ema_cfg["tau"]) < 0
        ):
            raise ValueError("recovery.ema.tau must be finite and nonnegative")
    _validate_output_kd(recovery.get("output_kd"))


def _normalize_action(value: str) -> str:
    aliases = {
        "profile_lut": "profile-lut",
        "run_stage1": "prune",
        "run_all": "run-all",
    }
    return aliases.get(value, value)


@dataclass(frozen=True)
class StageFiles:
    """Artifact names and the dense-checkpoint loader for a stage pipeline."""
    dense_unrecovered: str
    recovered: str
    epoch_pattern: str
    recovery_losses: str
    ap_before: str
    ap_after: str
    ap_epochs_summary: str
    epoch_ap_pattern: str
    final_report: str
    recovered_stage: str
    loader: Callable = load_stage1_checkpoint
    dense_summary: str = "stage1_dense_summary.json"
    label: str = "Stage 1 MLP 迭代剪枝、稠密化与蒸馏恢复"


STAGE1_FILES = StageFiles(
    dense_unrecovered="stage1_dense_unrecovered.pth",
    recovered="stage1_dense_recovered.pth",
    epoch_pattern="stage1_recovered_epoch_{k}.pth",
    recovery_losses="stage1_recovery_losses.jsonl",
    ap_before="ap_before.json",
    ap_after="ap_after.json",
    ap_epochs_summary="ap_epochs_summary.json",
    epoch_ap_pattern="ap_epoch_{k}.json",
    final_report="stage1_final_report.md",
    recovered_stage="stage1_dense_recovered",
)


def _is_v2(config: Mapping[str, Any]) -> bool:
    return config.get("pipeline_version") == 2


def _v2_batches(config: Mapping[str, Any]) -> list[int]:
    return [int(b) for b in config["latency_context"]["batch_sizes"]]


def _validate_config_v2(config: Mapping[str, Any], action: str) -> bool:
    """Pipeline v2 checks. Returns True when the action is fully validated here."""
    common = ["model_checkpoint", "output_dir", "seed", "model.resolution", "runtime.device",
              "runtime.precision", "runtime.allow_tf32", "runtime.cudnn_benchmark",
              "latency_context.batch_sizes", "latency_context.execution", "latency_context.scope"]
    _require(config, common)
    runtime = config["runtime"]
    if (runtime["precision"] != "FP32" or runtime["allow_tf32"] is not False
            or runtime["cudnn_benchmark"] is not False):
        raise ValueError("Pipeline v2 requires FP32 with TF32 and cuDNN benchmark disabled")
    batches = config["latency_context"]["batch_sizes"]
    if (not isinstance(batches, list) or not batches
            or any(type(b) is not int or b < 1 for b in batches) or len(set(batches)) != len(batches)):
        raise ValueError("latency_context.batch_sizes must be distinct positive integers")
    if config["latency_context"]["execution"] != "eager" or config["latency_context"]["scope"] != "encoder_forward":
        raise ValueError("Pipeline v2 latency context is eager encoder_forward")
    if action == "run-all":
        raise ValueError("Pipeline v2 runs through scripts/run_encoder_pipeline.py, not run-all")
    if action in {"profile-lut", "__lut-worker"}:
        _require(config, ["latency_lut_path", "lut_profile.warmup_per_point",
                          "lut_profile.measurements_per_point", "lut_profile.rounds",
                          "lut_profile.seed", "lut_profile.width_start", "lut_profile.width_end",
                          "lut_profile.width_step"])
        profile = config["lut_profile"]
        if "{batch}" not in str(config["latency_lut_path"]):
            raise ValueError("Pipeline v2 latency_lut_path must contain a {batch} placeholder")
        start, end, step = int(profile["width_start"]), int(profile["width_end"]), int(profile["width_step"])
        if start != 1536 or step < 1 or end < 1 or (start - end) % step:
            raise ValueError("lut_profile widths must descend from 1536 in exact steps")
        if (type(profile["rounds"]) is not int or profile["rounds"] < 2
                or int(profile["measurements_per_point"]) < 1 or int(profile["warmup_per_point"]) < 0):
            raise ValueError("LUT rounds, counts are invalid")
        return True
    if action == "plan-budget":
        _require(config, ["latency_lut_path", "attention_plan_lut_path", "pipeline_budget_path",
                          "budget.target_latency_ratio", "budget.param_reduction_cap",
                          "budget.attn_min_width", "budget.attn_step",
                          "pruning.min_mlp_width", "pruning.granularity_mlp"])
        if "{batch}" not in str(config["attention_plan_lut_path"]):
            raise ValueError("attention_plan_lut_path must contain a {batch} placeholder")
        if not 0 < float(config["budget"]["target_latency_ratio"]) <= 1:
            raise ValueError("budget.target_latency_ratio must be in (0, 1]")
        if not 0 < float(config["budget"]["param_reduction_cap"]) < 1:
            raise ValueError("budget.param_reduction_cap must be in (0, 1)")
        return True
    _validate_config({k: v for k, v in config.items() if k != "pipeline_version"}, "densify")
    if action == "prune":
        _require(config, ["coco_root", "latency_lut_path", "pipeline_budget_path",
                          "budget.param_reduction_cap", "training_data.split",
                          "stage1_training.batch_size", "stage1_training.max_data_epochs",
                          "stage1_training.max_optimizer_steps", "stage1_training.lr_encoder",
                          "stage1_training.weight_decay", "stage1_training.layer_decay",
                          "stage1_training.component_decay", "stage1_training.clip_max_norm",
                          "stage1_training.lambda_feature_prune", "pruning.score_window_steps",
                          "pruning.score_ema_decay", "pruning.granularity_mlp",
                          "pruning.min_mlp_width", "pruning.max_prune_rounds", "pruning.selection",
                          "teacher.feature_eps"])
        pruning = config["pruning"]
        if pruning.get("object") != "mlp_only" or pruning.get("score") != "nvit_mlp_squared_weight_gradient":
            raise ValueError("Stage 1 prunes MLP channels with squared weight-gradient scores")
        if pruning["selection"] not in {"latency_normalized", "lowest_score"}:
            raise ValueError("pruning.selection must be latency_normalized or lowest_score")
        granularity, minimum = int(pruning["granularity_mlp"]), int(pruning["min_mlp_width"])
        if granularity < 1 or minimum < granularity or (1536 - minimum) % granularity:
            raise ValueError("min_mlp_width must be reachable from 1536 in granularity steps")
        if int(config["stage1_training"]["max_optimizer_steps"]) > 28_800:
            raise ValueError("Stage 1 pruning is limited to 28,800 optimizer steps")
        if int(config["stage1_training"].get("grad_accum_steps", 1)) != 1:
            raise ValueError("Stage 1 pruning requires grad_accum_steps=1")
        return True
    if action == "compensate-ls":
        _require(config, ["coco_root", "compensation.calib_images", "compensation.holdout_images",
                          "compensation.seed", "compensation.lam_rel_grid", "compensation.batch_size",
                          "evaluation.dataset"])
        grid = config["compensation"]["lam_rel_grid"]
        if not isinstance(grid, list) or not grid or any(float(v) <= 0 for v in grid):
            raise ValueError("compensation.lam_rel_grid must hold positive values")
        return True
    return False


def _eval_batch_size(config: Mapping[str, Any]) -> int:
    raw = (config.get("evaluation") or {}).get("batch_size", 16)
    if type(raw) is not int or raw < 1:
        raise ValueError("evaluation.batch_size must be a positive integer")
    return int(raw)


def _measure_ap(model, args, data, count: int, device: torch.device, output: Path, label: str,
                batch_size: int = 16) -> dict[str, Any]:
    if "batch_size" in inspect.signature(measure_ap).parameters:
        return measure_ap(model, args, data, count, device, output, label, batch_size=batch_size)
    return measure_ap(model, args, data, count, device, output, label)


def _validate_config(config: Mapping[str, Any], action: str) -> None:
    validate_wandb_config(config)
    if _is_v2(config) and _validate_config_v2(config, action):
        return
    common = ["model_checkpoint", "output_dir", "seed", "model.resolution", "runtime.device",
              "runtime.precision", "runtime.allow_tf32", "runtime.cudnn_benchmark"]
    if action in {"profile-lut", "__lut-worker"}:
        _require(config, common + ["budget.baseline_context", "lut_profile.warmup_per_point",
                                   "lut_profile.measurements_per_point", "lut_profile.rounds",
                                   "lut_profile.seed", "lut_profile.width_start",
                                   "lut_profile.width_end", "lut_profile.width_step",
                                   "lut_profile.crossed_order", "lut_profile.save_raw_samples"])
        if config["runtime"]["precision"] != "FP32":
            raise ValueError("Stage 1 LUT profiling currently requires precision=FP32")
        if not isinstance(config["budget"]["baseline_context"], Mapping):
            raise ValueError("budget.baseline_context must be an object")
        profile = config["lut_profile"]
        if (type(profile["rounds"]) is not int or profile["rounds"] < 2
                or type(profile["warmup_per_point"]) is not int or profile["warmup_per_point"] < 0
                or type(profile["measurements_per_point"]) is not int or profile["measurements_per_point"] < 1
                or type(profile["width_step"]) is not int or profile["width_step"] < 1):
            raise ValueError("LUT rounds, counts, and width step are invalid")
        if (int(profile["width_start"]) != 1536 or int(profile["width_end"]) != 1152
                or int(profile["width_step"]) != 16):
            raise ValueError("Stage 1 LUT points are fixed to widths 1536 through 1152 in steps of 16")
        if not profile.get("crossed_order", True) or not profile.get("save_raw_samples", True):
            raise ValueError("Stage 1 LUT requires crossed point order and saved raw samples")
        context = config["budget"]["baseline_context"]
        runtime = config["runtime"]
        resolution = validate_supported_resolution(config["model"]["resolution"])
        if (context.get("device") != runtime["device"] or context.get("input_shape") != [1, 3, resolution, resolution]
                or context.get("batch_size") != 1 or context.get("precision") != runtime["precision"]
                or context.get("allow_tf32") != runtime["allow_tf32"]
                or context.get("cudnn_benchmark") != runtime["cudnn_benchmark"]
                or context.get("scope") != "encoder_forward" or context.get("statistic") != "mean"):
            raise ValueError("LUT profile context must match the runtime and Medium Encoder input shape")
        if runtime["allow_tf32"] is not False or runtime["cudnn_benchmark"] is not False:
            raise ValueError("Stage 1 LUT profiling requires TF32 and cuDNN benchmark disabled")
        return

    _require(config, common + ["model.family", "model.encoder", "model.fixed_heads",
                               "model.prune_qk", "model.prune_v", "model.preserve_four_outputs",
                               "model.preserve_projector", "model.preserve_decoder"])
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    model = config["model"]
    if (model.get("family") not in SUPPORTED_MODEL_FAMILIES or model.get("encoder") != "dinov2_small"
            or model.get("fixed_heads") is not True or model.get("prune_qk") is not False
            or model.get("prune_v") is not False or model.get("preserve_four_outputs") is not True
            or model.get("preserve_projector") is not True or model.get("preserve_decoder") is not True):
        raise ValueError("Stage 1 supports only fixed-head RF-DETR Medium / Nano / DINOv2 Small MLP pruning")
    validate_supported_resolution(model["resolution"])
    _validate_optional_decoder_layers(model)
    runtime = config["runtime"]
    if runtime["precision"] != "FP32":
        raise ValueError("Stage 1 training/evaluation currently requires precision=FP32")
    if runtime["allow_tf32"] is not False or runtime["cudnn_benchmark"] is not False:
        raise ValueError("Stage 1 runtime requires TF32 and cuDNN benchmark disabled")
    teacher = config.get("teacher")
    if isinstance(teacher, Mapping) and teacher.get("fg_weight") is not None:
        if not math.isfinite(float(teacher["fg_weight"])) or float(teacher["fg_weight"]) < 0:
            raise ValueError("teacher.fg_weight must be finite and nonnegative")

    if action == "densify":
        return

    if action == "feasibility":
        _require(config, ["latency_lut_path", "budget.baseline_latency_mean_ms",
                          "budget.target_latency_ratio", "budget.target_param_reduction_ratio",
                          "budget.attention_reserve_fraction_of_deletion_budget",
                          "budget.attention_reserve_min_parameters", "budget.baseline_context",
                          "pruning.min_mlp_width", "pruning.granularity_mlp"])
        if ("allow_infeasible_target" in config["budget"]
                and type(config["budget"]["allow_infeasible_target"]) is not bool):
            raise ValueError("budget.allow_infeasible_target must be true or false")
        return

    if action in {"prune", "run-all"}:
        _require(config, ["coco_root", "budget.baseline_latency_mean_ms",
                          "budget.baseline_latency_p50_ms", "budget.target_latency_ratio",
                          "budget.target_param_reduction_ratio", "budget.alpha", "budget.beta",
                          "budget.attention_reserve_fraction_of_deletion_budget",
                          "budget.attention_reserve_min_parameters", "budget.baseline_context",
                          "training_data.split", "training_data.shuffle", "training_data.transform",
                          "training_data.num_workers", "stage1_training.batch_size",
                          "stage1_training.grad_accum_steps", "stage1_training.max_data_epochs",
                          "stage1_training.max_optimizer_steps", "stage1_training.lr_encoder",
                          "stage1_training.weight_decay", "stage1_training.layer_decay",
                          "stage1_training.component_decay", "stage1_training.betas",
                          "stage1_training.eps", "stage1_training.amsgrad", "stage1_training.clip_max_norm",
                          "stage1_training.lambda_feature_prune", "pruning.score_window_steps",
                          "pruning.score_ema_decay", "pruning.granularity_mlp",
                          "pruning.max_groups_per_round", "pruning.min_mlp_width",
                          "pruning.max_prune_rounds", "pruning.object", "pruning.score",
                          "pruning.original_mlp_width", "teacher.checkpoint", "teacher.mode",
                          "teacher.no_grad", "teacher.feature_taps", "teacher.feature_loss",
                          "teacher.feature_eps"])
        if (float(config["budget"]["baseline_latency_mean_ms"]) <= 0
                or float(config["budget"]["baseline_latency_p50_ms"]) <= 0):
            raise ValueError("Baseline mean and P50 latency must be positive")
        context = config["budget"]["baseline_context"]
        if not isinstance(context, Mapping):
            raise ValueError("budget.baseline_context must be an object")
        resolution = validate_supported_resolution(config["model"]["resolution"])
        if (context.get("device") != runtime["device"]
                or context.get("input_shape") != [1, 3, resolution, resolution]
                or context.get("batch_size") != 1
                or context.get("precision") != runtime["precision"]
                or context.get("allow_tf32") != runtime["allow_tf32"]
                or context.get("cudnn_benchmark") != runtime["cudnn_benchmark"]
                or context.get("scope") != "encoder_forward"
                or context.get("statistic") != "mean"):
            raise ValueError("LUT baseline context differs from runtime precision or Encoder scope")
        if (config["teacher"].get("checkpoint") != "same_as_model_checkpoint"
                or config["teacher"].get("mode") != "eval"
                or config["teacher"].get("no_grad") is not True
                or config["teacher"].get("feature_taps") != "actual_four_encoder_outputs"
                or config["teacher"].get("feature_loss") != "relative_mse"
                or not math.isfinite(float(config["teacher"]["feature_eps"]))
                or float(config["teacher"]["feature_eps"]) <= 0):
            raise ValueError("Stage 1 uses the frozen source detector as an eval/no_grad four-tap teacher")
        if config["teacher"].get("resolution") is not None:
            t_res = validate_supported_resolution(config["teacher"]["resolution"])
            if t_res < int(config["model"]["resolution"]):
                raise ValueError("teacher.resolution must be >= model.resolution")
        budget_config = config["budget"]
        if not 0 < float(budget_config["target_latency_ratio"]) <= 1:
            raise ValueError("budget.target_latency_ratio must be in (0, 1]")
        if not 0 < float(budget_config["target_param_reduction_ratio"]) < 1:
            raise ValueError("budget.target_param_reduction_ratio must be in (0, 1)")
        alpha, beta = float(budget_config["alpha"]), float(budget_config["beta"])
        if alpha < 0 or beta < 0 or not math.isclose(alpha + beta, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("budget.alpha and beta must be nonnegative and sum to one")
        if config["pruning"]["object"] != "mlp_only" or config["pruning"]["score"] != "nvit_mlp_squared_weight_gradient":
            raise ValueError("Stage 1 pruning uses squared weight-gradient scores for MLP channels only")
        if int(config["pruning"]["original_mlp_width"]) != 1536:
            raise ValueError("Stage 1 original MLP width is fixed at 1536")
        if int(config["stage1_training"]["batch_size"]) < 1 or int(config["stage1_training"]["grad_accum_steps"]) != 1:
            raise ValueError("Stage 1 pruning requires batch_size>=1 and grad_accum_steps=1")
        if int(config["pruning"]["max_groups_per_round"]) != 1:
            raise ValueError("Stage 1 removes one 16-channel group per pruning round")
        if int(config["pruning"]["granularity_mlp"]) != 16:
            raise ValueError("Stage 1 MLP pruning granularity is fixed at 16 channels")
        if int(config["pruning"]["min_mlp_width"]) != 1152:
            raise ValueError("Stage 1 minimum MLP width is fixed at 1152")
        if int(config["pruning"]["score_window_steps"]) < 1:
            raise ValueError("pruning.score_window_steps must be positive")
        if (int(config["stage1_training"]["max_data_epochs"]) != 1
                or int(config["stage1_training"]["max_optimizer_steps"]) < 1
                or int(config["stage1_training"]["max_optimizer_steps"]) > 28_800
                or int(config["pruning"]["max_prune_rounds"]) < 1
                or int(config["pruning"]["max_prune_rounds"]) > 288):
            raise ValueError("Stage 1 limits are at most one data epoch, 28,800 steps, and 288 pruning rounds")
        if config["training_data"]["split"] != "train2017":
            raise ValueError("Stage 1 pruning and recovery use the full train2017 data stream")
        if (config["training_data"].get("shuffle") is not True
                or config["training_data"].get("transform") != "repository_square_resize_div_64_train"):
            raise ValueError("Stage 1 uses shuffled train2017 data with square resize_div_64 transforms")
        if config["stage1_training"].get("optimizer") != "AdamW":
            raise ValueError("Stage 1 optimizer is fixed to AdamW")
        if config["stage1_training"].get("schedule") != "constant":
            raise ValueError("Stage 1 learning-rate schedule is fixed to constant")
        if config["stage1_training"].get("trainable_scope") != "encoder_only":
            raise ValueError("Stage 1 updates only Encoder parameters")
        if str(config["stage1_training"].get("student_mode", "eval")) not in {"eval", "train"}:
            raise ValueError("stage1_training.student_mode must be 'eval' or 'train'")
        if ("allow_infeasible_target" in budget_config
                and type(budget_config["allow_infeasible_target"]) is not bool):
            raise ValueError("budget.allow_infeasible_target must be true or false")
    if action in {"distill", "run-all"}:
        _require(config, ["coco_root", "training_data.split", "training_data.shuffle",
                          "training_data.transform", "training_data.num_workers",
                          "recovery.enabled", "recovery.epochs", "recovery.batch_size", "recovery.grad_accum_steps",
                          "recovery.lr_encoder", "recovery.weight_decay", "recovery.layer_decay",
                          "recovery.component_decay", "recovery.betas", "recovery.eps",
                          "recovery.amsgrad", "recovery.clip_max_norm", "recovery.warmup_epochs",
                          "recovery.lambda_feature_recovery"])
        if config["training_data"]["split"] != "train2017":
            raise ValueError("Stage 1 recovery uses the full train2017 data stream")
        if (config["training_data"].get("shuffle") is not True
                or config["training_data"].get("transform") != "repository_square_resize_div_64_train"):
            raise ValueError("Stage 1 recovery uses shuffled train2017 data with square resize_div_64 transforms")
        if config["recovery"].get("enabled") is not True:
            raise ValueError("Stage 1 recovery must be enabled")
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
            raise ValueError("Stage 1 recovery uses fixed-structure AdamW with cosine decay")
        resume_mode = config["recovery"].get("resume_mode")
        if (resume_mode is not None
                and str(resume_mode) not in {"exact", "extend_restart", "extend_constant"}):
            raise ValueError("recovery.resume_mode must be 'exact', 'extend_restart', or 'extend_constant'")
        resume_overrides = config["recovery"].get("resume_overrides")
        if resume_overrides is not None:
            if not isinstance(resume_overrides, Mapping) or set(resume_overrides) - {"resume_lr_scale"}:
                raise ValueError("recovery.resume_overrides may contain resume_lr_scale only")
            scale = resume_overrides.get("resume_lr_scale")
            if (scale is not None
                    and (not isinstance(scale, (int, float)) or isinstance(scale, bool)
                         or not math.isfinite(float(scale)) or float(scale) <= 0)):
                raise ValueError("recovery.resume_overrides.resume_lr_scale must be a finite positive number")
    if action in {"evaluate-before", "evaluate-after", "evaluate-epochs", "run-all"}:
        _require(config, ["coco_root", "evaluation.dataset", "evaluation.image_limit"])
        if "max_absolute_ap_drop" not in config["evaluation"]:
            raise ValueError("evaluation.max_absolute_ap_drop must be present (null = AP report-only)")
        if config["evaluation"]["dataset"] != "val2017" or config["evaluation"]["image_limit"] != 0:
            raise ValueError("Stage 1 formal AP requires the complete val2017 set (image_limit=0)")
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


def _configure_runtime(config: Mapping[str, Any]) -> tuple[torch.device, int]:
    seed = int(config.get("seed", 0))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(config["runtime"]["allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(config["runtime"]["allow_tf32"])
    torch.backends.cudnn.benchmark = bool(config["runtime"]["cudnn_benchmark"])
    device = torch.device(config["runtime"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    return device, seed


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine() or "CPU"


def _source_config(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    family = _model_family(config)
    config_cls = RFDETRNanoConfig if family == "rfdetr_nano" else RFDETRMediumConfig
    model_config = config_cls(
        pretrain_weights=str(Path(config["model_checkpoint"]).resolve()),
        device=device.type,
    ).model_dump()
    return json.loads(json.dumps(model_config, default=str))


def _load_source(config: Mapping[str, Any], device: torch.device,
                 resolution: int | None = None):
    family = _model_family(config)
    model, backbone, args, incompatible = load_detector(
        Path(config["model_checkpoint"]), device, family=family)
    if incompatible["missing"] or incompatible["unexpected"]:
        raise RuntimeError(
            "Source detector checkpoint is incomplete or incompatible: "
            f"missing={incompatible['missing'][:8]}, unexpected={incompatible['unexpected'][:8]}"
        )
    expected_res = _expected_source_resolution(family)
    if int(args.resolution) != expected_res:
        raise ValueError(f"Loaded {family} source detector resolution must be {expected_res}, got {args.resolution}")
    divisor = int(args.patch_size) * int(args.num_windows)
    raw_res = config["model"]["resolution"] if resolution is None else resolution
    target_resolution = validate_supported_resolution(raw_res, divisor=divisor)
    assert_small_reference(backbone)
    args.resolution = target_resolution
    model.backbone[0].encoder.shape = (target_resolution, target_resolution)
    return model.to(device).eval(), backbone, args, incompatible


def _load_teacher(config: Mapping[str, Any], device: torch.device, resolution: int):
    settings = config.get("teacher", {})
    checkpoint = settings.get("checkpoint", "same_as_model_checkpoint")
    if checkpoint == "same_as_model_checkpoint":
        teacher, backbone, args, _ = _load_source(config, device, resolution=resolution)
        path = Path(config["model_checkpoint"]).resolve()
        stage = "source"
    else:
        path = Path(checkpoint).resolve()
        raw = torch.load(path, map_location="cpu", weights_only=False)
        stage = compressed_encoder_stage(raw)
        source = raw if isinstance(raw, Mapping) else {}
        family = settings.get("family") or source.get("source_model_family")
        source_cfg = source.get("source_model_config")
        if family is None and isinstance(source_cfg, Mapping):
            if (source_cfg.get("resolution"), source_cfg.get("dec_layers")) == (384, 2):
                family = "rfdetr_nano"
            elif (source_cfg.get("resolution"), source_cfg.get("dec_layers")) == (576, 4):
                family = "rfdetr_medium"
        family = family or _model_family(config)
        del raw, source, source_cfg
        if family not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(f"Unsupported teacher model family: {family!r}")
        if stage is not None:
            config_cls = RFDETRNanoConfig if family == "rfdetr_nano" else RFDETRMediumConfig
            # A checkpoint path prevents build_model from downloading DINOv2 initialization weights.
            args = populate_args(**config_cls(pretrain_weights=str(path), device=device.type).model_dump())
            teacher = build_model(args)
            teacher, _ = load_compressed_encoder_checkpoint(str(path), teacher, device)
            backbone = teacher.backbone[0].encoder.encoder
        else:
            source_config = {"model_checkpoint": str(path),
                             "model": {"family": family, "resolution": resolution}}
            teacher, backbone, args, _ = _load_source(source_config, device, resolution=resolution)
            stage = "source"
    args.resolution = validate_supported_resolution(resolution, divisor=args.patch_size * args.num_windows)
    teacher.backbone[0].encoder.shape = (args.resolution, args.resolution)
    teacher.eval().requires_grad_(False)
    return teacher, backbone, int(args.num_queries), str(path), stage


def _decoder_hs_capture(detector: torch.nn.Module, *, detach: bool = False):
    captured: dict[str, torch.Tensor] = {}

    def capture(_module, inputs):
        hs_last = inputs[0][-1]
        captured["hs_last"] = hs_last.detach() if detach else hs_last

    return captured, detector.class_embed.register_forward_pre_hook(capture)


def _coco_dataset(root: Path, split: str, resolution: int) -> CocoDetection:
    if split not in {"train", "val"}:
        raise ValueError("COCO split must be train or val")
    transforms = make_coco_transforms_square_div_64(
        "train" if split == "train" else "val_speed",
        resolution,
        patch_size=16,
        num_windows=2,
    )
    return CocoDetection(
        root / f"{split}2017",
        root / "annotations" / f"instances_{split}2017.json",
        transforms=transforms,
    )


def _collate_batch(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
    # Albumentations 1.4.x has no Compose(seed=...); train-time augmentation
    # randomness follows the worker's numpy/random seeds only.


def _train_loader(config: Mapping[str, Any], epochs: int, grad_accum_steps: int = 1,
                  batch_size: int = 1, resolution: int | None = None):
    root = Path(config["coco_root"])
    train_res = int(config["model"]["resolution"] if resolution is None else resolution)
    data = _coco_dataset(root, "train", train_res)
    data_config = config["training_data"]
    seed = int(config.get("seed", 0))
    generator = torch.Generator().manual_seed(seed)
    workers = int(data_config.get("num_workers", 0))
    if workers < 0:
        raise ValueError("training_data.num_workers must be nonnegative")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be a positive integer")
    loader = DataLoader(
        data,
        batch_size=int(batch_size),
        shuffle=bool(data_config.get("shuffle", True)),
        num_workers=workers,
        collate_fn=_collate_batch,
        drop_last=False,
        worker_init_fn=_seed_worker,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    if len(loader) < 1 or epochs < 1 or grad_accum_steps < 1:
        raise ValueError("Training data, epochs, or gradient accumulation is empty")
    return loader, data, math.ceil(len(loader) / grad_accum_steps) * epochs


def _restore_loader_order(loader: DataLoader, completed_epochs: int,
                          saved_state: torch.Tensor | None) -> None:
    generator = loader.generator
    if saved_state is not None:
        generator.set_state(saved_state)
    else:
        # Legacy checkpoints have no loader RNG state. Replay sampler draws and
        # the base seed drawn each time DataLoader creates a new iterator.
        for epoch in range(completed_epochs):
            if epoch == 0 or not loader.persistent_workers:
                torch.empty((), dtype=torch.int64).random_(generator=generator)
            for _ in loader.batch_sampler:
                pass
    if loader.persistent_workers:
        # A resumed loader starts new workers. Seed them without advancing the
        # sampler's generator. Worker-side augmentation RNG is reinitialized.
        loader.generator = torch.Generator().set_state(generator.get_state())


def _scale_targets_for_resolution(targets: list[dict[str, Any]],
                                  teacher_resolution: int,
                                  student_resolution: int) -> list[dict[str, Any]]:
    if teacher_resolution == student_resolution:
        return targets
    area_scale = (float(student_resolution) / float(teacher_resolution)) ** 2
    scaled: list[dict[str, Any]] = []
    for target in targets:
        updated = dict(target)
        if "size" in updated and torch.is_tensor(updated["size"]):
            updated["size"] = torch.as_tensor(
                [int(student_resolution), int(student_resolution)],
                dtype=updated["size"].dtype,
                device=updated["size"].device,
            )
        if "area" in updated and torch.is_tensor(updated["area"]):
            updated["area"] = updated["area"] * area_scale
        scaled.append(updated)
    return scaled


def _move_target(target: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in target.items()}


def _features(output: Any) -> tuple[torch.Tensor, ...]:
    values = output.feature_maps if hasattr(output, "feature_maps") else (output[0] if isinstance(output, tuple) else None)
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise ValueError("DINOv2 Small Encoder must return exactly four feature maps")
    return tuple(values)


def _foreground_map(height: int, width: int, boxes: torch.Tensor | None,
                    fg_weight: float, device: torch.device) -> torch.Tensor:
    weights = torch.ones((height, width), device=device, dtype=torch.float32)
    if boxes is None or boxes.numel() == 0:
        return weights
    for box in boxes.detach().float().cpu().tolist():
        cx, cy, bw, bh = box
        x0 = min(width - 1, max(0, math.floor((cx - bw / 2) * width)))
        x1 = min(width, max(x0 + 1, math.ceil((cx + bw / 2) * width)))
        y0 = min(height - 1, max(0, math.floor((cy - bh / 2) * height)))
        y1 = min(height, max(y0 + 1, math.ceil((cy + bh / 2) * height)))
        cells = (y1 - y0) * (x1 - x0)
        if cells > 0:
            weights[y0:y1, x0:x1] += float(fg_weight) / cells
    return weights


def _foreground_weights(shape_hw: tuple[int, int],
                        target: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
                        fg_weight: float, device: torch.device) -> torch.Tensor:
    """Per-cell weight 1 + fg_weight/n_cells for tokens covered by each box.

    ``target`` is one annotation dict (single image) or a list of them (batch).
    ``boxes`` are normalized cxcywh (produced by the repository transform).
    Every box contributes the same total extra weight, so small boxes get a
    higher weight per token.
    """
    height, width = shape_hw
    if target is None:
        return torch.ones((height, width), device=device, dtype=torch.float32)
    if isinstance(target, Mapping):
        return _foreground_map(height, width, target.get("boxes"), fg_weight, device)
    return torch.stack([
        _foreground_map(height, width, item.get("boxes"), fg_weight, device)
        for item in target
    ])


def _feature_loss(student: Sequence[torch.Tensor], teacher: Sequence[torch.Tensor],
                  epsilon: float,
                  target: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
                  fg_weight: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (used_loss, plain_loss); used_loss adds foreground weighting when fg_weight>0."""
    if len(student) != 4 or len(teacher) != 4:
        raise ValueError("Teacher and student must each expose four Encoder outputs")
    losses, plain_losses = [], []
    for index, (student_value, teacher_value) in enumerate(zip(student, teacher)):
        teacher_value = teacher_value.detach().float()
        student_value = student_value.float()
        if teacher_value.shape[-2:] != student_value.shape[-2:]:
            teacher_value = torch.nn.functional.interpolate(
                teacher_value,
                size=student_value.shape[-2:],
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        if student_value.shape != teacher_value.shape:
            raise ValueError(f"Teacher/student output shape differs at tap {index}")
        plain = (student_value - teacher_value).square().mean() / (
            teacher_value.square().mean() + epsilon)
        plain_losses.append(plain)
        if fg_weight > 0 and target is not None:
            weights = _foreground_weights(
                (teacher_value.shape[-2], teacher_value.shape[-1]), target, fg_weight,
                teacher_value.device)
            if weights.ndim == teacher_value.ndim - 1:
                weights = weights.unsqueeze(1)
            elif weights.ndim < teacher_value.ndim - 1:
                weights = weights.reshape(*([1] * (teacher_value.ndim - 2)), *weights.shape)
            if weights.shape[0] not in (1, teacher_value.shape[0]):
                raise ValueError("Foreground target count does not match the feature batch")
            value = (weights * (student_value - teacher_value).square()).sum() / (
                (weights * teacher_value.square()).sum() + epsilon)
            losses.append(value)
        else:
            losses.append(plain)
    return torch.stack(losses).mean(), torch.stack(plain_losses).mean()


def _feature_capture(encoder: torch.nn.Module) -> tuple[dict[str, Any], Any]:
    captured: dict[str, Any] = {}

    def capture(_module, _inputs, output):
        captured["features"] = _features(output)

    return captured, encoder.register_forward_hook(capture)


def _encoder_optimizer(model: torch.nn.Module, args: Any, settings: Mapping[str, Any],
                       trainable_scope: str = "encoder_only",
                       lr_decoder: float | None = None) -> torch.optim.Optimizer:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    encoder = model.backbone[0].encoder.encoder
    for parameter in encoder.parameters():
        parameter.requires_grad_(True)
    args.lr_encoder = float(settings["lr_encoder"])
    args.lr_vit_layer_decay = float(settings["layer_decay"])
    args.lr_component_decay = float(settings["component_decay"])
    args.weight_decay = float(settings["weight_decay"])
    args.lr = float(settings["lr_encoder"])
    groups = [group for group in get_param_dict(args, model) if group["params"].requires_grad]

    seen: set[int] = set()
    for group in groups:
        params = group["params"]
        if isinstance(params, torch.Tensor):
            seen.add(id(params))
        else:
            for parameter in params:
                seen.add(id(parameter))

    def _append_group(params_iter, lr_value: float) -> None:
        selected = []
        for parameter in params_iter:
            parameter.requires_grad_(True)
            pid = id(parameter)
            if pid not in seen:
                seen.add(pid)
                selected.append(parameter)
        if selected:
            groups.append({"params": selected, "lr": float(lr_value)})

    if trainable_scope == "encoder_decoder":
        if lr_decoder is None:
            raise ValueError("recovery.lr_decoder is required when trainable_scope=encoder_decoder")
        _append_group(model.transformer.parameters(), float(lr_decoder))
    elif trainable_scope == "full":
        if lr_decoder is None:
            raise ValueError("recovery.lr_decoder is required when trainable_scope=full")
        projector_lr = float(settings.get("lr_projector") or lr_decoder)
        heads_lr = float(settings.get("lr_heads") or lr_decoder)
        _append_group(model.backbone[0].projector.parameters(), projector_lr)
        _append_group(model.transformer.parameters(), float(lr_decoder))
        _append_group(model.parameters(), heads_lr)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        if trainable != total:
            raise RuntimeError(f"trainable_scope='full' left frozen parameters: {trainable}/{total}")
    elif trainable_scope != "encoder_only":
        raise ValueError("trainable_scope must be 'encoder_only', 'encoder_decoder', or 'full'")

    if not groups:
        raise ValueError("No trainable Encoder parameters were selected")
    return torch.optim.AdamW(
        groups,
        lr=float(settings["lr_encoder"]),
        weight_decay=float(settings["weight_decay"]),
        betas=tuple(float(value) for value in settings.get("betas", [0.9, 0.999])),
        eps=float(settings.get("eps", 1e-8)),
        amsgrad=bool(settings.get("amsgrad", False)),
    )


def _write_param_lr(output: Path, optimizer: torch.optim.Optimizer, name: str) -> None:
    groups = []
    for index, group in enumerate(optimizer.param_groups):
        params = group["params"]
        numel = sum(int(p.numel()) for p in params) if isinstance(params, (list, tuple)) else int(params.numel())
        groups.append({"index": index, "lr": float(group["lr"]), "parameters": numel})
    write_json(output / name, {"param_groups": groups})


def _detector_loss(criterion: torch.nn.Module, outputs: Any, targets: list[dict[str, Any]]) -> torch.Tensor:
    loss_dict = criterion(outputs, targets)
    weighted = [value * criterion.weight_dict[key] for key, value in loss_dict.items()
                if key in criterion.weight_dict]
    if not weighted:
        raise ValueError("Detector criterion returned no configured losses")
    return sum(weighted)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile_context(config: Mapping[str, Any], device: torch.device,
                     batch: int | None = None) -> dict[str, Any]:
    if _is_v2(config):
        runtime = config["runtime"]
        resolution = int(config["model"]["resolution"])
        context = {"device": runtime["device"], "input_shape": [int(batch), 3, resolution, resolution],
                   "batch_size": int(batch), "precision": runtime["precision"],
                   "allow_tf32": bool(runtime["allow_tf32"]),
                   "cudnn_benchmark": bool(runtime["cudnn_benchmark"]),
                   "scope": "encoder_forward", "statistic": "mean",
                   "execution": config["latency_context"]["execution"]}
    else:
        context = dict(config["budget"]["baseline_context"])
    context["device_name"] = _device_name(device)
    context["device_index"] = device.index if device.type == "cuda" else None
    context["input_shape"] = [int(value) for value in context["input_shape"]]
    context["batch_size"] = int(context["batch_size"])
    return context


@torch.no_grad()
def _profile_lut_worker(config: Mapping[str, Any], round_index: int, output_path: Path,
                        batch: int | None = None) -> None:
    device, seed = _configure_runtime(config)
    context = _profile_context(config, device, batch)
    profile = config["lut_profile"]
    start, end, step = int(profile["width_start"]), int(profile["width_end"]), int(profile["width_step"])
    if start < end or (start - end) % step:
        raise ValueError("LUT width range must descend exactly from width_start to width_end")
    model, backbone, _args, _incompatible = _load_source(config, device)
    widths = [int(layer.mlp.fc1.out_features) for layer in backbone.encoder.layer]
    if not widths or any(width != start for width in widths):
        raise ValueError(f"Loaded MLP widths differ from LUT width_start={start}: {widths}")
    base_backbone = backbone.cpu()
    del model, backbone
    points = [(block, width) for block in range(len(widths))
              for width in range(start, end - 1, -step)]
    random.Random(int(profile["seed"]) + round_index).shuffle(points)
    tensor = torch.randn(
        context["input_shape"], generator=torch.Generator().manual_seed(seed + round_index), dtype=torch.float32
    ).to(device)
    rows = []
    for point_index, (block, width) in enumerate(points, 1):
        candidate = copy.deepcopy(base_backbone)
        keep = list(range(width))
        prune_encoder(candidate, {block: {"mlp": keep}})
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
        rows.append({"block": block, "width": width, "samples_ms": samples,
                     "mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples)})
        del candidate
        if point_index % 10 == 0 or point_index == len(points):
            print(json.dumps({"phase": "lut_profile", "batch": context["batch_size"],
                              "round": round_index + 1,
                              "completed": point_index, "total": len(points)}), flush=True)
    write_json(output_path, {"round": round_index + 1, "seed": int(profile["seed"]) + round_index,
                             "context": context, "order": [list(point) for point in points], "entries": rows})


def profile_lut(config: Mapping[str, Any], config_path: Path) -> Path:
    _validate_config(config, "profile-lut")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if not _is_v2(config):
        return _profile_lut_batch(config, config_path, None, output_dir)
    target = None
    for batch in _v2_batches(config):
        target = Path(str(config["latency_lut_path"]).format(batch=batch))
        if target.is_file():
            print(f"MLP width LUT for batch {batch} already exists: {target}", flush=True)
            continue
        _profile_lut_batch(config, config_path, batch, output_dir)
    return target


def _profile_lut_batch(config: Mapping[str, Any], config_path: Path, batch: int | None,
                       output_dir: Path) -> Path:
    rounds = int(config["lut_profile"]["rounds"])
    script = Path(__file__).resolve()
    round_paths = []
    suffix = "" if batch is None else f"_b{batch}"
    for round_index in range(rounds):
        round_path = output_dir / f"lut_round{suffix}_{round_index + 1}.json"
        command = [sys.executable, str(script), "__lut-worker", "--config", str(config_path.resolve()),
                   "--round-index", str(round_index), "--round-output", str(round_path)]
        if batch is not None:
            command += ["--batch-size", str(batch)]
        print(f"[lut] batch={batch if batch is not None else 'config'} round {round_index + 1}/{rounds}",
              flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        round_paths.append(round_path)
    payloads = [read_json(path) for path in round_paths]
    first_context = payloads[0]["context"]
    if any(payload["context"] != first_context for payload in payloads[1:]):
        raise ValueError("Independent LUT process contexts differ")
    width_points = list(range(int(config["lut_profile"]["width_start"]),
                              int(config["lut_profile"]["width_end"]) - 1,
                              -int(config["lut_profile"]["width_step"])))
    expected_points = {(block, width) for block in range(12) for width in width_points}
    by_point: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for payload in payloads:
        round_points = [(int(row["block"]), int(row["width"])) for row in payload["entries"]]
        if len(round_points) != len(expected_points) or set(round_points) != expected_points:
            raise ValueError(f"LUT round {payload.get('round')} is missing or duplicates width points")
        for row in payload["entries"]:
            if len(row.get("samples_ms", [])) != int(config["lut_profile"]["measurements_per_point"]):
                raise ValueError(f"LUT point {(row['block'], row['width'])} has the wrong sample count")
            by_point.setdefault((int(row["block"]), int(row["width"])), []).append(row)
    if set(by_point) != expected_points or any(len(rows) != rounds for rows in by_point.values()):
        raise ValueError("LUT aggregation did not receive every point from every independent process")
    entries = []
    for (block, width), rows in sorted(by_point.items()):
        samples = [float(sample) for row in rows for sample in row["samples_ms"]]
        entries.append({
            "block": block,
            "width": width,
            "mean_ms": statistics.mean(samples),
            "p50_ms": statistics.median(samples),
            "process_mean_ms": [float(row["mean_ms"]) for row in rows],
            "process_p50_ms": [float(row["p50_ms"]) for row in rows],
            "samples_ms": samples,
            "measurement_count": len(samples),
        })
    original_width = int(config["lut_profile"]["width_start"])
    layer_count = 12
    noise = {}
    for block in range(layer_count):
        row = by_point[(block, original_width)]
        means = [float(item["mean_ms"]) for item in row]
        noise[str(block)] = {"process_mean_std_ms": statistics.stdev(means) if len(means) > 1 else 0.0,
                             "process_mean_range_ms": max(means) - min(means)}
    if batch is not None:
        target = Path(str(config["latency_lut_path"]).format(batch=batch))
    else:
        target = Path(config["latency_lut_path"]) if config.get("latency_lut_path") else output_dir / "mlp_width_lut.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, {"format_version": 1, "context": first_context, "entries": entries,
                        "round_files": [str(path.resolve()) for path in round_paths],
                        "noise_floor_at_original_width": noise,
                        "aggregation": "mean and P50 over saved samples from independent processes",
                        "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT"})
    print(f"Wrote MLP width LUT: {target}", flush=True)
    return target


def _stage_path(config: Mapping[str, Any], name: str) -> Path:
    return Path(config["output_dir"]) / name


def _json_plan(plan: Mapping[int, Mapping[str, Any]]) -> dict[str, dict[str, list[int]]]:
    return {str(block): {"mlp": [int(index) for index in spec["mlp"]]}
            for block, spec in sorted(plan.items())}


def _widths(backbone: torch.nn.Module) -> list[int]:
    return [int(layer.mlp.fc1.out_features) for layer in backbone.encoder.layer]


def _load_lut(config: Mapping[str, Any], device: torch.device) -> tuple[MLPWidthLatencyLUT, Path]:
    path = Path(config["latency_lut_path"]) if config.get("latency_lut_path") else _stage_path(
        config, "mlp_width_lut.json")
    if not path.is_file():
        raise FileNotFoundError(f"MLP width LUT does not exist: {path}")
    lut = MLPWidthLatencyLUT.load(path)
    lut.validate_context(config["budget"]["baseline_context"], _device_name(device))
    pruning = config["pruning"]
    for block in range(12):
        for width in range(1536, int(pruning["min_mlp_width"]) - 1, -int(pruning["granularity_mlp"])):
            lut._value(block, width, "mean_ms")
            lut._value(block, width, "p50_ms")
    return lut, path


def _load_multi_lut(config: Mapping[str, Any], device: torch.device,
                    min_width: int, step: int,
                    external_lut: bool = False) -> MultiBatchLUT:
    luts = {}
    resolution = int(config["model"]["resolution"])
    for batch in _v2_batches(config):
        path = Path(str(config["latency_lut_path"]).format(batch=batch))
        if not path.is_file():
            raise FileNotFoundError(f"MLP width LUT does not exist: {path}")
        lut = MLPWidthLatencyLUT.load(path)
        if external_lut:
            ctx = lut.context
            if ctx.get("resolution") is not None and int(ctx["resolution"]) != resolution:
                raise ValueError(
                    f"External MLP LUT resolution={ctx.get('resolution')} differs from model.resolution={resolution}"
                )
            shape = ctx.get("input_shape")
            if shape is not None:
                spatial_shapes = ((3, resolution, resolution), (resolution, resolution, 3))
                if (not isinstance(shape, Sequence) or isinstance(shape, (str, bytes)) or len(shape) != 4
                        or tuple(shape[1:]) not in spatial_shapes):
                    raise ValueError(
                        f"External MLP LUT input_shape={shape!r} differs from model.resolution={resolution}"
                    )
            elif ctx.get("resolution") is None:
                raise ValueError("External MLP LUT requires context.resolution or context.input_shape")
        elif lut.device_name != _device_name(device):
            raise ValueError(f"LUT {path} was profiled on {lut.device_name}, not {_device_name(device)}")
        for block in range(12):
            for width in range(1536, int(min_width) - 1, -int(step)):
                lut._value(block, width, "mean_ms")
        luts[batch] = lut
    return MultiBatchLUT(luts)


def plan_budget(config: Mapping[str, Any]) -> dict[str, Any]:
    """Pipeline v2 allocator S0: feasibility and Stage 1 / Stage 2 split."""
    _validate_config(config, "plan-budget")
    device, _seed = _configure_runtime(config)
    budget = config["budget"]
    pruning = config["pruning"]
    external_lut = bool(budget.get("external_lut") or pruning.get("external_lut"))
    mlut = _load_multi_lut(
        config, device, int(pruning["min_mlp_width"]), int(pruning["granularity_mlp"]),
        external_lut=external_lut)
    attention = {}
    for batch in mlut.batches:
        path = Path(str(config["attention_plan_lut_path"]).format(batch=batch))
        if not path.is_file():
            raise FileNotFoundError(f"Attention planning LUT does not exist: {path}")
        attention[batch] = AttentionWidthLatencyLUT.load(path)
    lut = MultiBatchLUT(mlut.mlp, attention)
    _model, backbone, _args, _info = _load_source(config, device)
    heads = int(backbone.encoder.layer[0].attention.attention.num_attention_heads)
    plan = plan_pipeline_budget(
        lut, float(budget["target_latency_ratio"]), float(budget["param_reduction_cap"]),
        count_encoder_parameters(backbone), 2 * int(backbone.config.hidden_size) + 1,
        attention_unit_costs(backbone), heads,
        int(pruning["min_mlp_width"]), int(pruning["granularity_mlp"]),
        int(budget["attn_min_width"]), int(budget["attn_step"]))
    resolution = int(config["model"]["resolution"])
    widths = plan["reference_widths"]
    mlp_macs = mac_reduction_estimate(backbone, (resolution, resolution), widths["mlp"])
    attn_macs = attention_mac_reduction_estimate(backbone, (resolution, resolution), widths["qk"], widths["v"])
    plan["mac_reduction_est"] = {"mlp": mlp_macs["mac_reduction_ratio"],
                                 "attention": attn_macs["mac_reduction_ratio"],
                                 "total": mlp_macs["mac_reduction_ratio"] + attn_macs["mac_reduction_ratio"],
                                 "evidence": "ESTIMATE"}
    used = plan["stage1_quota"]["param_cap"] + plan["floor_plan"]["parameters"]["attn"]
    plan["param_reduction_est"] = used / plan["encoder_parameters"]
    plan["lut_files"] = {"mlp": str(config["latency_lut_path"]),
                         "attention_plan": str(config["attention_plan_lut_path"])}
    target = Path(config["pipeline_budget_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, plan)
    print(json.dumps({"phase": "plan_budget", "status": plan["status"],
                      "floor_max_ratio": plan["floor_plan"]["max_ratio"],
                      "stage1_quota": plan["stage1_quota"],
                      "reference_widths": widths}, ensure_ascii=False), flush=True)
    if not plan["feasible"] and budget.get("allow_infeasible_target") is not True:
        report(Path(config["output_dir"]), "TARGET_INFEASIBLE_BY_DESIGN",
               floor_max_ratio=plan["floor_plan"]["max_ratio"])
        raise ValueError(f"Target {budget['target_latency_ratio']} is below the design floor "
                         f"{plan['floor_plan']['max_ratio']:.4f}")
    return plan


def _image_batches(data: Any, indices: Sequence[int], batch_size: int):
    def generate():
        for start in range(0, len(indices), batch_size):
            yield torch.stack([data[i][0] for i in indices[start:start + batch_size]])
    return generate


def compensate_stage1(config: Mapping[str, Any]) -> dict[str, Any]:
    """Pipeline v2: sequential ridge refit of every dense fc2 after Stage 1 densify.

    The compensated model replaces the dense checkpoint only if its complete
    val2017 AP is higher than the uncompensated one (ap_before.json).
    """
    _validate_config(config, "compensate-ls")
    output = Path(config["output_dir"])
    record_path = output / "stage1_compensation.json"
    if record_path.is_file():
        print(f"Stage 1 compensation already decided: {record_path}", flush=True)
        return read_json(record_path)
    device, _seed = _configure_runtime(config)
    dense_path = output / STAGE1_FILES.dense_unrecovered
    before_path = output / STAGE1_FILES.ap_before
    if not dense_path.is_file() or not before_path.is_file():
        raise FileNotFoundError("compensate-ls needs the dense checkpoint and ap_before.json")
    comp = config["compensation"]
    student, student_bb, args, payload = _load_dense_model(config, dense_path, device)
    _source, source_bb, _sargs, _sinfo = _load_source(config, device)
    resolution = int(config["model"]["resolution"])
    train = evaluation_dataset(Path(config["coco_root"]), "train", resolution)
    count = int(comp["calib_images"]) + int(comp["holdout_images"])
    indices = random.Random(int(comp["seed"])).sample(range(len(train)), count)
    calib = _image_batches(train, indices[:int(comp["calib_images"])], int(comp["batch_size"]))
    holdout = _image_batches(train, indices[int(comp["calib_images"]):], int(comp["batch_size"]))
    print(f"[stage1/compensate] ridge refit of 12 fc2 layers on {comp['calib_images']} calib / "
          f"{comp['holdout_images']} holdout train images", flush=True)
    rows = refit_mlp_fc2_sequential(student_bb, source_bb, calib, holdout,
                                    [float(v) for v in comp["lam_rel_grid"]], device,
                                    log=lambda line: print(line, flush=True))
    ls_path = output / "stage1_dense_unrecovered_ls.pth"
    ls_payload = {key: value for key, value in payload.items()
                  if key not in {"full_detector_state_dict", "optimizer_state", "scheduler_state", "rng_state"}}
    ls_payload["compensation"] = {"mode": "ridge_local_sequential", "layers": rows,
                                  "calib_images": int(comp["calib_images"]),
                                  "holdout_images": int(comp["holdout_images"])}
    save_stage1_checkpoint(str(ls_path), student, ls_payload)
    val = evaluation_dataset(Path(config["coco_root"]), "val", resolution)
    print("[stage1/compensate] evaluating the compensated model on complete val2017", flush=True)
    result = _measure_ap(student, args, val, len(val), device, output, "stage1_unrecovered_ls",
                         batch_size=_eval_batch_size(config))
    before = read_json(before_path)
    ap_pre = before["candidate_result"]["metrics"]["AP"]
    ap_ls = result["metrics"]["AP"]
    use_ls = ap_ls is not None and ap_pre is not None and ap_ls > ap_pre
    if use_ls:
        dense_path.replace(output / "stage1_dense_unrecovered_prels.pth")
        ls_path.replace(dense_path)
        before_path.replace(output / "ap_before_prels.json")
        baseline_ap = before["baseline"]["metrics"]["AP"]
        updated = dict(before)
        updated.update({"candidate_result": result, "ap_drop_pp": baseline_ap - ap_ls,
                        "compensation": "ridge_local_sequential"})
        write_json(before_path, updated)
    record = {"ap_before_compensation": ap_pre, "ap_after_compensation": ap_ls,
              "selected": "compensated" if use_ls else "uncompensated",
              "layers": rows, "evidence": "MEASURED_AP_VAL2017"}
    write_json(record_path, record)
    print(f"[stage1/compensate] AP {ap_pre} -> {ap_ls}; selected {record['selected']}", flush=True)
    return record


def _training_metadata(config: Mapping[str, Any], backbone: torch.nn.Module, source_path: Path,
                       controller: Stage1PruningController,
                       stop_state: str, optimizer_steps: int, lut: MLPWidthLatencyLUT,
                       lut_path: Path, predicted_mean: float, predicted_p50: float,
                       v2_latency: Mapping[str, Any] | None = None) -> dict[str, Any]:
    plan = controller.dense_plan()
    widths = controller.widths
    attentions = [layer.attention.attention for layer in backbone.encoder.layer]
    p0 = controller.budget.original_parameters
    p1_est = p0 - controller.budget.used
    if v2_latency is not None:
        baseline_mean = baseline_p50 = float(v2_latency["baseline_ms"])
        target_ratio = float(v2_latency["target_latency_ratio"])
    else:
        baseline_mean = float(config["budget"]["baseline_latency_mean_ms"])
        baseline_p50 = float(config["budget"]["baseline_latency_p50_ms"])
        target_ratio = float(config["budget"]["target_latency_ratio"])
    family = _model_family(config)
    model_label = "RF-DETR Nano / DINOv2 Small" if family == "rfdetr_nano" else "RF-DETR Medium / DINOv2 Small"
    record = {
        "format_version": 1,
        "stage": "stage1_masked_training",
        "source_model_family": family,
        "source_model_name": model_label,
        "source_model_config": _source_config(config, torch.device(config["runtime"]["device"])),
        "source_checkpoint_path": str(source_path.resolve()),
        "dense_plan": plan,
        "per_layer_original_width": controller.original_widths,
        "per_layer_dense_width": widths,
        "per_layer_original_keep_indices": {str(block): list(spec["mlp"]) for block, spec in plan.items()},
        "fixed_head_count": [attention.num_attention_heads for attention in attentions],
        "fixed_head_indices": [list(range(attention.num_attention_heads)) for attention in attentions],
        "qk_widths": [attention.qk_head_size for attention in attentions],
        "v_widths": [attention.value_head_size for attention in attentions],
        "P0": p0,
        "P1_est": p1_est,
        "D_M_est": p0 - p1_est,
        "B_total": controller.budget.total,
        "B_reserved": controller.budget.reserved,
        "B_stage1_cap": controller.budget.stage1_cap,
        "B_stage1_remaining": controller.budget.remaining,
        "B_remaining": controller.budget.total - controller.budget.used,
        "baseline_latency_mean_ms": baseline_mean,
        "baseline_latency_p50_ms": baseline_p50,
        "target_latency_ratio": target_ratio,
        "predicted_latency_mean_ms": predicted_mean,
        "predicted_latency_p50_ms": predicted_p50,
        "predicted_latency_ratio": predicted_mean / baseline_mean,
        "predicted_speedup": baseline_mean / predicted_mean,
        "stop_state": stop_state,
        "optimizer_steps": optimizer_steps,
        "prune_rounds": controller.prune_rounds,
        "training_config": {"stage1_training": config["stage1_training"],
                            "training_data": config["training_data"], "pruning": config["pruning"]},
        "lut_path": str(lut_path.resolve()),
        "lut_context": lut.context,
        "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
        "recovery_state": "unrecovered",
    }
    if v2_latency is not None:
        record["pipeline_v2"] = dict(v2_latency)
    return record


def _stage1_feasibility(config: Mapping[str, Any], lut: MLPWidthLatencyLUT,
                        backbone: torch.nn.Module) -> dict[str, Any]:
    """LUT latency floors and MAC estimates for the current budget; predictions only."""
    pruning = config["pruning"]
    budget_config = config["budget"]
    baseline_mean = float(budget_config["baseline_latency_mean_ms"])
    resolution = int(config["model"]["resolution"])
    original_widths = _widths(backbone)
    budget = Stage1Budget(
        count_encoder_parameters(backbone),
        float(budget_config["target_param_reduction_ratio"]),
        float(budget_config["attention_reserve_fraction_of_deletion_budget"]),
        int(budget_config["attention_reserve_min_parameters"]),
    )
    group_cost = int(pruning["granularity_mlp"]) * (2 * int(backbone.config.hidden_size) + 1)
    floor_min = lut_floor_by_width(lut, original_widths, int(pruning["min_mlp_width"]),
                                   int(pruning["granularity_mlp"]), baseline_mean)
    floor_budget = lut_floor_by_budget(lut, original_widths, int(pruning["min_mlp_width"]),
                                       int(pruning["granularity_mlp"]), group_cost,
                                       budget.stage1_cap, baseline_mean)
    stats = encoder_macs(backbone, (resolution, resolution))
    macs = mac_reduction_estimate(backbone, (resolution, resolution), floor_budget["best_widths"])
    remaining = budget.total - floor_budget["parameters_used"]
    target = float(budget_config["target_latency_ratio"])
    return {
        "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
        "baseline_latency_mean_ms": baseline_mean,
        "target_latency_ratio": target,
        "floor_ratio_min_width": floor_min["floor_ratio"],
        "floor_ratio_budget": floor_budget["floor_ratio"],
        "best_widths_budget": floor_budget["best_widths"],
        "groups_used_budget": floor_budget["groups_used"],
        "stage1_cap": budget.stage1_cap,
        "mac_reduction_at_floor_est": macs,
        "stage2_upper_bound_note": stage2_upper_bound_estimate(stats, remaining),
        "feasible": target >= floor_budget["floor_ratio"],
    }


def feasibility(config: Mapping[str, Any]) -> dict[str, Any]:
    _validate_config(config, "feasibility")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
    lut, lut_path = _load_lut(config, device)
    _model, backbone, _args, _incompatible = _load_source(config, device)
    record = _stage1_feasibility(config, lut, backbone)
    record["lut_path"] = str(lut_path.resolve())
    write_json(output / "stage1_feasibility.json", record)
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.update_summary({"feasibility": record})
    return record


def prune_stage1(config: Mapping[str, Any]) -> None:
    _validate_config(config, "prune")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
    v2 = _is_v2(config)
    if v2:
        pipeline_plan = read_json(config["pipeline_budget_path"])
        quota = {int(b): float(r) for b, r in pipeline_plan["stage1_quota"]["latency_ratio_b"].items()}
        external_lut = bool(config.get("budget", {}).get("external_lut") or config.get("pruning", {}).get("external_lut"))
        lut = _load_multi_lut(config, device, int(config["pruning"]["min_mlp_width"]),
                              int(config["pruning"]["granularity_mlp"]),
                              external_lut=external_lut)
        lut_path = Path(str(config["latency_lut_path"]))
        primary_batch = max(lut.batches)
        baseline_mean = baseline_p50 = lut.t0[primary_batch]
        target_ratio = min(1.0, max(quota.values()))
    else:
        lut, lut_path = _load_lut(config, device)
        baseline_mean = float(config["budget"]["baseline_latency_mean_ms"])
        baseline_p50 = float(config["budget"]["baseline_latency_p50_ms"])
        target_ratio = float(config["budget"]["target_latency_ratio"])
    settings = config["stage1_training"]
    pruning = config["pruning"]
    source_path = Path(config["model_checkpoint"])
    teacher, teacher_backbone, args, _teacher_info = _load_source(config, device)
    student, student_backbone, _student_args, _student_info = _load_source(config, device)
    if len(student_backbone.encoder.layer) != 12 or any(width != 1536 for width in _widths(student_backbone)):
        raise ValueError("Stage 1 requires twelve original 1536-wide MLP layers")
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    optimizer = _encoder_optimizer(student, args, settings)
    _write_param_lr(output, optimizer, "stage1_param_lr.json")
    criterion, _postprocessors = build_criterion_and_postprocessors(args)
    criterion.eval()
    loader, _train_data, available_steps = _train_loader(
        config, int(settings["max_data_epochs"]), 1, batch_size=int(settings["batch_size"]))
    max_steps = int(settings["max_optimizer_steps"])
    if max_steps > available_steps:
        raise ValueError(f"max_optimizer_steps={max_steps} exceeds configured training data capacity {available_steps}")
    widths = _widths(student_backbone)
    p0 = count_encoder_parameters(student_backbone)
    if v2:
        budget = Stage1Budget(p0, float(config["budget"]["param_reduction_cap"]), 0.0, 0,
                              stage1_cap=int(pipeline_plan["stage1_quota"]["param_cap"]))
        floor = {"floor_ratio_budget": pipeline_plan["floor_plan"]["max_ratio"],
                 "feasible": bool(pipeline_plan["feasible"])}
    else:
        budget = Stage1Budget(
            p0,
            float(config["budget"]["target_param_reduction_ratio"]),
            float(config["budget"]["attention_reserve_fraction_of_deletion_budget"]),
            int(config["budget"]["attention_reserve_min_parameters"]),
        )
        floor = _stage1_feasibility(config, lut, student_backbone)
    allow_infeasible = config["budget"].get("allow_infeasible_target")
    if not v2 and not floor["feasible"]:
        if allow_infeasible is False:
            report(output, "TARGET_INFEASIBLE_BY_DESIGN",
                   floor_ratio_budget=floor["floor_ratio_budget"],
                   target_latency_ratio=target_ratio)
            write_json(output / "stage1_training_summary.json",
                       {"stop_state": "TARGET_INFEASIBLE_BY_DESIGN", "feasibility": floor})
            raise ValueError(
                "target_latency_ratio is below the Stage 1 design floor "
                f"{floor['floor_ratio_budget']:.4f}; set budget.allow_infeasible_target=true to proceed")
        if allow_infeasible is None:
            print(f"WARNING: target_latency_ratio {target_ratio} is below the design floor "
                  f"{floor['floor_ratio_budget']:.4f}; proceeding (legacy config without "
                  "budget.allow_infeasible_target)", flush=True)
    ema = WindowScoreEMA(widths, float(pruning["score_ema_decay"]), device)
    controller = Stage1PruningController(
        student_backbone, ema, budget,
        min_width=int(pruning["min_mlp_width"]),
        granularity=int(pruning["granularity_mlp"]),
        target_latency_ratio=target_ratio,
        max_rounds=int(pruning["max_prune_rounds"]),
    )
    capture, hook = _feature_capture(student_backbone)
    lambda_feature = float(settings["lambda_feature_prune"])
    fg_weight = float(config["teacher"].get("fg_weight", 0.0))
    feature_epsilon = float(config["teacher"].get("feature_eps", 1e-6))
    if feature_epsilon <= 0:
        raise ValueError("teacher.feature_eps must be positive")
    def predict(current: Sequence[int]) -> tuple[float, float, dict[int, float] | None]:
        if v2:
            ratios_b = lut.ratios(current)
            ratio = max(ratios_b.values())
            return ratio * baseline_mean, ratio * baseline_p50, ratios_b
        return (lut.predict_mean(current, widths, baseline_mean),
                lut.predict_p50(current, widths, baseline_p50), None)

    def current_stop(ratios_b: dict[int, float] | None, ratio: float, steps: int) -> str | None:
        if v2:
            return controller.stop_state_v2(ratios_b, quota, steps, max_steps)
        return controller.stop_state(ratio, steps, max_steps)

    predicted_mean, predicted_p50, predicted_ratios_b = predict(widths)
    stop_state = current_stop(predicted_ratios_b, predicted_mean / baseline_mean, 0)
    optimizer_steps = 0
    window_index = 0
    output_path = output
    losses_path = output_path / "stage1_training_losses.jsonl"
    candidates_path = output_path / "stage1_candidate_scores.jsonl"
    rounds_path = output_path / "stage1_prune_rounds.jsonl"

    def finish_window(candidate_stream, round_stream) -> bool:
        nonlocal window_index, stop_state, predicted_mean, predicted_p50, predicted_ratios_b
        window_index += 1
        ema.finish_window()
        legal = controller.legal_groups()
        for candidate in legal:
            write_record(candidate_stream, {"score_window": window_index, **candidate})
        if v2 and pruning["selection"] == "latency_normalized":
            selected = controller.select_latency_normalized_group(
                lut.mean_normalized_mlp_saving, epsilon=1e-6)
        else:
            selected = controller.select_lowest_group()
        action = None
        selected_scores = None
        if selected is not None and int(pruning["max_groups_per_round"]) > 0:
            block = int(selected["block"])
            channels = selected["channels"]
            selected_scores = [{"channel": index,
                                "ema_score": float(ema.ema[block][index].detach().cpu())}
                               for index in channels]
            action = controller.apply_group_mask(block, channels, optimizer)
            action["group_score"] = float(selected["score"])
            action["channel_ema_scores"] = selected_scores
            action["score_window"] = window_index
            if "latency_saving" in selected:
                action["latency_saving_ratio"] = selected["latency_saving"]
                action["selection_value"] = selected["selection_value"]
        current_widths = controller.widths
        predicted_mean, predicted_p50, predicted_ratios_b = predict(current_widths)
        ratio = predicted_mean / baseline_mean
        budget_state = controller.snapshot()
        alpha = float(config["budget"].get("alpha", 1.0))
        beta = float(config["budget"].get("beta", 0.0))
        cost = alpha * ratio + beta * (budget_state["P_active_est"] / p0)
        stop_state = current_stop(predicted_ratios_b, ratio, optimizer_steps)
        row = {
            "score_window": window_index,
            "optimizer_steps": optimizer_steps,
            "prune_round": controller.prune_rounds,
            "action": action,
            "active_mlp_widths": current_widths,
            "predicted_latency_mean_ms": predicted_mean,
            "predicted_latency_p50_ms": predicted_p50,
            "predicted_latency_ratio": ratio,
            "predicted_speedup": baseline_mean / predicted_mean,
            "target_latency_ratio": target_ratio,
            "C_design": cost,
            "design_gain": 1.0 - cost,
            "budget": budget_state,
            "stop_state": stop_state,
            "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
        }
        if predicted_ratios_b is not None:
            row["predicted_latency_ratio_b"] = {str(b): r for b, r in predicted_ratios_b.items()}
            row["stage1_quota_ratio_b"] = {str(b): r for b, r in quota.items()}
            if action is not None:
                print(f"[stage1/prune] round {controller.prune_rounds} block {action['block']} "
                      f"width {action['width_before']}->{action['width_after']} predicted "
                      + " ".join(f"b{b}={r:.4f}/{quota[b]:.4f}" for b, r in predicted_ratios_b.items()),
                      flush=True)
        write_record(round_stream, row)
        report(output_path, "stage1_pruning", **row)
        wb = get_active_wandb_logger()
        if wb is not None:
            round_metrics: dict[str, Any] = {
                "prune_round/round": controller.prune_rounds,
                "prune_round/score_window": window_index,
                "prune_round/optimizer_steps": optimizer_steps,
                "prune_round/predicted_latency_mean_ms": predicted_mean,
                "prune_round/predicted_latency_p50_ms": predicted_p50,
                "prune_round/predicted_latency_ratio": ratio,
                "prune_round/predicted_speedup": baseline_mean / predicted_mean,
                "prune_round/C_design": cost,
                "prune_round/design_gain": 1.0 - cost,
                "prune_round/B_stage1_used": budget_state["B_stage1_used"],
                "prune_round/B_stage1_remaining": budget_state["B_stage1_remaining"],
                "prune_round/P_active_est": budget_state["P_active_est"],
            }
            if action is not None:
                round_metrics["prune_round/pruned_block"] = int(action["block"])
                round_metrics["prune_round/group_score"] = float(action["group_score"])
            wb.log(round_metrics)
            wb.log_widths("prune_round/mlp_width", current_widths,
                          step_metric={"prune_round/round": controller.prune_rounds})
        return stop_state is not None

    progress = TrainingProgress("stage1/prune")
    try:
        if str(settings.get("student_mode", "eval")) == "train":
            # train() activates group_detr aux queries, dropout and DropPath on the
            # student (drop_path is 0.0 in this model); the teacher stays eval.
            student.train()
            criterion.train()
        else:
            student.eval()
        with (losses_path.open("w", encoding="utf-8") as loss_stream,
              candidates_path.open("w", encoding="utf-8") as candidate_stream,
              rounds_path.open("w", encoding="utf-8") as round_stream):
            if stop_state is None:
                for epoch in range(int(settings["max_data_epochs"])):
                    progress.start_epoch(epoch + 1, int(settings["max_data_epochs"]),
                                         min(len(loader), max_steps - optimizer_steps))
                    for batch_index, (image, targets) in enumerate(loader, 1):
                        if optimizer_steps >= max_steps:
                            break
                        image = image.to(device, non_blocking=True)
                        targets = [_move_target(target, device) for target in targets]
                        with torch.no_grad():
                            teacher_features = _features(teacher_backbone(image))
                        capture.pop("features", None)
                        optimizer.zero_grad(set_to_none=True)
                        outputs = student(image, targets)
                        detection = _detector_loss(criterion, outputs, targets)
                        student_features = capture.get("features")
                        if student_features is None:
                            raise RuntimeError("Student Encoder forward hook did not capture four outputs")
                        feature, feature_plain = _feature_loss(
                            student_features, teacher_features, feature_epsilon,
                            target=targets, fg_weight=fg_weight)
                        loss = detection + lambda_feature * feature
                        if not torch.isfinite(loss):
                            stop_state = "FAILED_NONFINITE_LOSS"
                            report(output_path, stop_state, optimizer_steps=optimizer_steps)
                            raise ValueError("Nonfinite Stage 1 detection/feature loss")
                        loss.backward()
                        scores = [nvit_mlp_channel_scores(layer) for layer in student_backbone.encoder.layer]
                        ema.accumulate(scores)
                        controller.mask_mlp_gradients()
                        trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
                        clip = float(settings["clip_max_norm"])
                        if clip > 0:
                            torch.nn.utils.clip_grad_norm_(trainable, clip)
                        optimizer.step()
                        controller.enforce_mlp_masks(optimizer)
                        optimizer_steps += 1
                        loss_row = {
                            "epoch": epoch + 1, "optimizer_step": optimizer_steps,
                            "detection_loss": float(detection.detach().cpu()),
                            "feature_loss": float(feature.detach().cpu()),
                            "feature_loss_plain": float(feature_plain.detach().cpu()),
                            "feature_loss_weighted": float(feature.detach().cpu()),
                            "total_loss": float(loss.detach().cpu()),
                        }
                        write_record(loss_stream, loss_row)
                        wb = get_active_wandb_logger()
                        if wb is not None and wb.should_log_step(optimizer_steps):
                            wb.log({
                                "prune/optimizer_step": optimizer_steps,
                                "prune/epoch": epoch + 1,
                                "prune/detection_loss": loss_row["detection_loss"],
                                "prune/feature_loss": loss_row["feature_loss"],
                                "prune/feature_loss_plain": loss_row["feature_loss_plain"],
                                "prune/total_loss": loss_row["total_loss"],
                                "prune/prune_rounds": controller.prune_rounds,
                            })
                        del outputs, detection, feature, loss, scores
                        window_stopped = False
                        if ema.steps >= int(pruning["score_window_steps"]):
                            window_stopped = finish_window(candidate_stream, round_stream)
                        progress.update(batch_index, {
                            "loss": loss_row["total_loss"],
                            "det_loss": loss_row["detection_loss"],
                            "feat_loss": loss_row["feature_loss"],
                        }, detail=f"optimizer_step={optimizer_steps}/{max_steps} "
                                  f"prune_round={controller.prune_rounds}")
                        if window_stopped:
                            break
                    progress.finish_epoch(
                        detail=f"prune_round={controller.prune_rounds} "
                               f"stop={stop_state or 'continue'}")
                    if stop_state is not None:
                        break
                    if ema.steps:
                        if finish_window(candidate_stream, round_stream):
                            break
            if stop_state is None:
                stop_state = current_stop(predicted_ratios_b, predicted_mean / baseline_mean, optimizer_steps)
            if stop_state is None:
                raise RuntimeError("Stage 1 exhausted its configured data without a stop state")
    finally:
        hook.remove()

    v2_latency = None
    if v2:
        v2_latency = {"baseline_ms": baseline_mean, "primary_batch": primary_batch,
                      "target_latency_ratio": target_ratio,
                      "t0_ms_b": {str(b): t for b, t in lut.t0.items()},
                      "predicted_latency_ratio_b": {str(b): r for b, r in predicted_ratios_b.items()},
                      "stage1_quota_ratio_b": {str(b): r for b, r in quota.items()},
                      "stage1_param_cap": int(pipeline_plan["stage1_quota"]["param_cap"]),
                      "pipeline_budget_path": str(Path(config["pipeline_budget_path"]).resolve()),
                      "selection": pruning["selection"]}
    metadata = _training_metadata(config, student_backbone, source_path,
                                  controller, stop_state, optimizer_steps, lut, lut_path,
                                  predicted_mean, predicted_p50, v2_latency)
    save_stage1_checkpoint(str(output_path / "stage1_masked.pth"), student, metadata)
    summary_payload = {
        key: value for key, value in metadata.items() if key != "dense_plan"
    } | {"dense_plan": _json_plan(controller.dense_plan()),
         "feasibility_floor_ratio_budget": floor["floor_ratio_budget"],
         "infeasible_by_design": not floor["feasible"],
         "allow_infeasible_target": allow_infeasible}
    write_json(output_path / "stage1_training_summary.json", summary_payload)
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.update_summary({"stage1_prune": {
            k: summary_payload.get(k) for k in (
                "stop_state", "optimizer_steps", "prune_rounds", "per_layer_dense_width",
                "P0", "P1_est", "D_M_est", "B_total", "B_reserved", "B_stage1_cap",
                "B_stage1_remaining", "B_remaining", "predicted_latency_mean_ms",
                "predicted_latency_p50_ms", "predicted_latency_ratio", "predicted_speedup",
                "feasibility_floor_ratio_budget", "infeasible_by_design",
            )
        }})
    print(f"Stage 1 stopped: {stop_state}; steps={optimizer_steps}; rounds={controller.prune_rounds}", flush=True)
    if stop_state.startswith("TARGET_UNREACHABLE") and not config.get("densify", {}).get("evaluate_unreachable_dense", True):
        report(output_path, "completed_without_dense_checkpoint", stop_state=stop_state)
        return
    densify_stage1(config, device=device)


def write_record(stream, payload: Mapping[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def _dense_plan(payload: Mapping[str, Any]) -> dict[int, dict[str, list[int]]]:
    raw = payload.get("dense_plan")
    if not isinstance(raw, Mapping):
        raise ValueError("Stage 1 checkpoint has no dense_plan")
    plan = {int(block): {"mlp": [int(index) for index in spec["mlp"]]}
            for block, spec in raw.items()}
    if len(plan) != 12 or any(not indices or indices != sorted(set(indices)) for spec in plan.values()
                              for indices in [spec["mlp"]]):
        raise ValueError("Stage 1 dense plan must contain twelve nonempty, sorted unique MLP index lists")
    return plan


def _compare_outputs(left: Any, right: Any, label: str, atol: float = 1e-4, rtol: float = 1e-4) -> None:
    if torch.is_tensor(left) and torch.is_tensor(right):
        if left.shape != right.shape:
            raise ValueError(f"{label} shape differs: {tuple(left.shape)} vs {tuple(right.shape)}")
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError(f"{label} contains nonfinite values")
        if left.is_floating_point() or left.is_complex():
            equal = torch.allclose(left, right, atol=atol, rtol=rtol)
        else:
            equal = torch.equal(left, right)
        if not equal:
            max_error = (left.float() - right.float()).abs().max().item()
            raise ValueError(f"{label} differs after dense reconstruction; max_abs={max_error}")
        return
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            raise ValueError(f"{label} keys differ")
        for key in left:
            _compare_outputs(left[key], right[key], f"{label}.{key}", atol, rtol)
        return
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        if len(left) != len(right):
            raise ValueError(f"{label} item count differs")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _compare_outputs(left_item, right_item, f"{label}[{index}]", atol, rtol)
        return
    if left != right:
        raise ValueError(f"{label} values differ: {left!r} vs {right!r}")


def _max_output_diffs(left: Any, right: Any, prefix: str, out: dict[str, float]) -> None:
    if torch.is_tensor(left) and torch.is_tensor(right):
        out[prefix] = float((left.detach().float() - right.detach().float()).abs().max())
        return
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in left:
            if key in right:
                _max_output_diffs(left[key], right[key], f"{prefix}.{key}", out)
        return
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _max_output_diffs(left_item, right_item, f"{prefix}[{index}]", out)


@torch.no_grad()
def _compare_masked_and_dense(masked: torch.nn.Module, dense: torch.nn.Module,
                              plan: Mapping[int, Mapping[str, list[int]]],
                              config: Mapping[str, Any], device: torch.device) -> dict[str, float]:
    """Verify the dense rebuild is functionally identical to the masked model.

    The gate is exact weight-level equality: dense MLP slices must be bit-identical
    to the masked model's kept channels, masked-out channels must carry exactly
    zero, and every non-encoder tensor must match. Forward-pass detector outputs
    are diagnostics only: FP reduction-order noise (~1e-6 relative) is chaotically
    amplified by the iterative decoder, so raw logits legitimately differ on the
    synthetic probe input even when the reconstruction is exact.
    """
    masked_backbone = masked.backbone[0].encoder.encoder
    dense_backbone = dense.backbone[0].encoder.encoder
    encoder_prefix = "backbone.0.encoder.encoder."
    masked_state, dense_state = masked.state_dict(), dense.state_dict()
    mismatch = [key for key in masked_state if not key.startswith(encoder_prefix)
                and (key not in dense_state or not torch.equal(masked_state[key], dense_state[key]))]
    if mismatch:
        raise ValueError(f"Dense rebuild changed non-encoder tensors: {mismatch[:8]}")
    for block in sorted(plan):
        keep_list = plan[block]["mlp"]
        masked_mlp = masked_backbone.encoder.layer[block].mlp
        dense_mlp = dense_backbone.encoder.layer[block].mlp
        keep = torch.tensor(keep_list, dtype=torch.long, device=device)
        removed = sorted(set(range(masked_mlp.fc1.weight.shape[0])) - set(keep_list))
        if not (torch.equal(masked_mlp.fc1.weight[keep], dense_mlp.fc1.weight)
                and torch.equal(masked_mlp.fc2.weight[:, keep], dense_mlp.fc2.weight)
                and (masked_mlp.fc1.bias is None
                     or torch.equal(masked_mlp.fc1.bias[keep], dense_mlp.fc1.bias))):
            raise ValueError(f"Dense MLP weights differ from masked kept channels at block {block}")
        index = torch.tensor(removed, dtype=torch.long, device=device)
        if index.numel() and (
                masked_mlp.fc1.weight[index].abs().max() > 0
                or masked_mlp.fc2.weight[:, index].abs().max() > 0
                or (masked_mlp.fc1.bias is not None and masked_mlp.fc1.bias[index].abs().max() > 0)):
            raise ValueError(f"Masked checkpoint holds nonzero pruned channels at block {block}")
    resolution = int(config["model"]["resolution"])
    seed = int(config.get("seed", 0))
    sample = torch.randn((1, 3, resolution, resolution),
                         generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to(device)
    _compare_outputs(_features(masked_backbone(sample)), _features(dense_backbone(sample)), "encoder_outputs")
    diffs: dict[str, float] = {}
    _max_output_diffs(masked(sample), dense(sample), "detector_outputs", diffs)
    return diffs


def _masked_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("stage") != "stage1_masked_training":
        raise ValueError(f"Not a Stage 1 masked checkpoint: {path}")
    return payload


def _dense_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("stage") not in {
            "stage1_dense_unrecovered", "stage1_dense_recovered"}:
        raise ValueError(f"Not a Stage 1 dense detector checkpoint: {path}")
    return payload


def _validate_reusable_artifact(config: Mapping[str, Any], payload: Mapping[str, Any],
                                label: str, device: torch.device) -> None:
    """Reject a saved Stage 1 artifact that the current config did not produce.

    ``run-all`` skips any stage whose output file already exists. Without this check a
    changed source checkpoint, pruning/training setting, budget, or LUT path is silently
    ignored while the previous dense checkpoint and its AP reports stay in place.
    """
    expected_source = str(Path(config["model_checkpoint"]).resolve())
    recorded_source = payload.get("source_checkpoint_path")
    if recorded_source is None or Path(str(recorded_source)).resolve() != Path(expected_source).resolve():
        raise ValueError(
            f"{label} was built from a different source checkpoint: {recorded_source!r} vs {expected_source!r}; "
            "delete the artifact or use a new output_dir")
    if payload.get("source_model_config") != _source_config(config, device):
        raise ValueError(f"{label} records a different source model config; delete the artifact or use a new output_dir")
    recorded_training = payload.get("training_config")
    if recorded_training is not None:
        expected_training = {key: config[key] for key in ("stage1_training", "training_data", "pruning")
                             if key in config}
        if {key: recorded_training.get(key) for key in expected_training} != expected_training:
            raise ValueError(
                f"{label} was produced with different training, data, or pruning settings; "
                "delete the artifact or use a new output_dir")
    if _is_v2(config):
        plan = read_json(config["pipeline_budget_path"])
        if not math.isclose(float(plan["target_latency_ratio"]),
                            float(config["budget"]["target_latency_ratio"]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Pipeline budget plan target differs from the run configuration")
        quota = {int(b): float(r) for b, r in plan["stage1_quota"]["latency_ratio_b"].items()}
        baseline = float(plan["t0_ms_b"][str(max(quota))])
        expected_budget = {"baseline_latency_mean_ms": baseline,
                           "baseline_latency_p50_ms": baseline,
                           "target_latency_ratio": min(1.0, max(quota.values()))}
    else:
        expected_budget = {key: _value(config, f"budget.{key}") for key in (
            "baseline_latency_mean_ms", "baseline_latency_p50_ms", "target_latency_ratio")}
    for key, expected in expected_budget.items():
        recorded = payload.get(key)
        if expected is None or recorded is None:
            continue
        if not math.isclose(float(recorded), float(expected), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label} records a different budget.{key}: {recorded!r} vs {expected!r}")
    expected_lut = _value(config, "latency_lut_path") or str(
        Path(config["output_dir"]) / "mlp_width_lut.json")
    recorded_lut = payload.get("lut_path")
    if recorded_lut is not None and Path(str(recorded_lut)).resolve() != Path(str(expected_lut)).resolve():
        raise ValueError(
            f"{label} was designed against a different MLP width LUT: {recorded_lut!r} vs {expected_lut!r}")


def densify_stage1(config: Mapping[str, Any], device: torch.device | None = None) -> Path:
    if device is None:
        device, _seed = _configure_runtime(config)
    output = Path(config["output_dir"])
    masked_path = output / "stage1_masked.pth"
    if not masked_path.is_file():
        raise FileNotFoundError(f"Stage 1 masked checkpoint does not exist: {masked_path}")
    payload = _masked_payload(masked_path)
    _validate_reusable_artifact(config, payload, "stage1_masked.pth", device)
    plan = _dense_plan(payload)
    masked, masked_backbone, args, _incompatible = _load_source(config, device)
    masked.load_state_dict(payload["full_detector_state_dict"], strict=True)
    masked.eval()
    dense = copy.deepcopy(masked)
    ledger = build_stage1_dense_model(dense, plan)
    dense_backbone = dense.backbone[0].encoder.encoder
    structure = validate_stage1_dense_structure(masked, dense, plan)
    p1 = count_encoder_parameters(dense_backbone)
    if p1 != int(payload["P1_est"]):
        raise ValueError(f"Dense parameter count differs from estimate: actual={p1}, estimated={payload['P1_est']}")
    metadata = dict(payload)
    metadata.update({
        "stage": "stage1_dense_unrecovered",
        "source_model_family": _model_family(config),
        "stage1_dense_ledger": ledger,
        "P1": p1,
        "D_M_actual": int(payload["P0"]) - p1,
        "used_param_fraction_of_encoder": (int(payload["P0"]) - p1) / int(payload["P0"]),
        "used_total_deletion_budget_ratio": ((int(payload["P0"]) - p1) / int(payload["B_total"])
                                              if int(payload["B_total"]) else 0.0),
        "B_remaining": int(payload["B_total"]) - (int(payload["P0"]) - p1),
        "per_layer_dense_width": _widths(dense_backbone),
        "recovery_state": "unrecovered",
        "dense_structure": structure,
    })
    checkpoint_path = output / "stage1_dense_unrecovered.pth"
    save_stage1_checkpoint(str(checkpoint_path), dense, metadata)
    write_json(output / "stage1_dense_summary.json", {
        key: value for key, value in metadata.items() if key != "full_detector_state_dict"
    } | {"dense_plan": _json_plan(plan)})
    del dense, dense_backbone
    reloaded, _reloaded_backbone, _reload_args, _reload_info = _load_source(config, device)
    reloaded, _reloaded_payload = load_stage1_checkpoint(str(checkpoint_path), reloaded, device)
    validate_stage1_dense_structure(masked, reloaded, plan)
    detector_diffs = _compare_masked_and_dense(masked, reloaded, plan, config, device)
    write_json(output / "stage1_dense_reload.json", {
        "checkpoint": str(checkpoint_path.resolve()),
        "strict_load": True,
        "structure": structure,
        "masked_dense_equivalence": "PASS",
        "equivalence_gate": "exact_weight_equality + encoder_outputs(atol=rtol=1e-4)",
        "detector_output_max_abs_diffs": detector_diffs,
        "detector_outputs_note": "raw outputs compared on a synthetic input are diagnostics only; "
                                 "the iterative decoder chaotically amplifies FP reduction-order noise",
        "scope": ["exact_weight_equality", "four_encoder_outputs", "full_detector_outputs_diagnostic"],
    })
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.update_summary({"stage1_dense": {
            "P0": int(payload["P0"]),
            "P1": p1,
            "D_M_actual": int(payload["P0"]) - p1,
            "used_param_fraction_of_encoder": metadata["used_param_fraction_of_encoder"],
            "B_remaining": metadata["B_remaining"],
            "per_layer_dense_width": metadata["per_layer_dense_width"],
            "masked_dense_equivalence": "PASS",
            "detector_output_max_abs_diffs": detector_diffs,
        }})
    print(f"Wrote strict-reloadable Stage 1 dense checkpoint: {checkpoint_path}", flush=True)
    return checkpoint_path


def _load_dense_model(config: Mapping[str, Any], checkpoint_path: Path, device: torch.device,
                      require_recovery_epochs: int | None = None,
                      loader: Callable = load_stage1_checkpoint):
    model, _backbone, args, _incompatible = _load_source(config, device)
    model, payload = loader(str(checkpoint_path), model, device,
                            require_recovery_epochs=require_recovery_epochs)
    if Path(payload["source_checkpoint_path"]).resolve() != Path(config["model_checkpoint"]).resolve():
        raise ValueError("Dense checkpoint was built from a different source model checkpoint")
    if payload.get("source_model_config") != _source_config(config, device):
        raise ValueError("Dense checkpoint source model config differs from the current RF-DETR Medium config")
    if payload.get("decoder_layers") is not None:
        args.dec_layers = int(payload["decoder_layers"])
    return model, model.backbone[0].encoder.encoder, args, payload


def _baseline_ap(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    output = Path(config["output_dir"])
    path = output / "baseline_ap.json"
    expected = {
        "model_checkpoint": str(Path(config["model_checkpoint"]).resolve()),
        "coco_root": str(Path(config["coco_root"]).resolve()),
        "resolution": int(config["model"]["resolution"]),
    }
    if path.is_file():
        record = read_json(path)
        _validate_baseline_record(config, record)
        return record["result"]
    model, _backbone, args, _incompatible = _load_source(config, device)
    data = evaluation_dataset(Path(config["coco_root"]), "val", int(args.resolution))
    if len(data) != 5000:
        raise ValueError(f"Expected complete COCO val2017 with 5,000 images, found {len(data)}")
    result = _measure_ap(model, args, data, len(data), device, output, "baseline",
                         batch_size=_eval_batch_size(config))
    record = {**expected, "result": result}
    write_json(path, record)
    del model
    return result


def evaluate_before(config: Mapping[str, Any], files: StageFiles = STAGE1_FILES,
                    validate: bool = True) -> dict[str, Any]:
    if validate:
        _validate_config(config, "evaluate-before")
    device, _seed = _configure_runtime(config)
    output = Path(config["output_dir"])
    checkpoint = output / files.dense_unrecovered
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage 1 dense checkpoint does not exist: {checkpoint}")
    baseline = _baseline_ap(config, device)
    model, _backbone, args, payload = _load_dense_model(
        config, checkpoint, device, loader=files.loader)
    data = evaluation_dataset(Path(config["coco_root"]), "val", int(args.resolution))
    result = _measure_ap(model, args, data, len(data), device, output, "stage1_unrecovered",
                         batch_size=_eval_batch_size(config))
    baseline_ap = baseline["metrics"]["AP"]
    candidate_ap = result["metrics"]["AP"]
    drop = None if baseline_ap is None or candidate_ap is None else baseline_ap - candidate_ap
    record = {
        "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
        "stage1_checkpoint": str(checkpoint.resolve()),
        "resolution": int(config["model"]["resolution"]),
        "baseline": baseline,
        "candidate_result": result,
        "ap_drop_pp": drop,
        "stage": payload["stage"],
        "recovery_state": "unrecovered",
        "fixed_decoder": True,
        "quality_state": "NOT_EVALUABLE" if not result["full_coco_val2017"] or drop is None else "DIAGNOSTIC_ONLY",
        "user_acceptance": "PENDING",
    }
    write_json(output / files.ap_before, record)
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.log_ap_record("before_recovery", record, epoch=0)
    return record


def _validate_baseline_record(config: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    expected = {
        "model_checkpoint": str(Path(config["model_checkpoint"]).resolve()),
        "coco_root": str(Path(config["coco_root"]).resolve()),
        "resolution": int(config["model"]["resolution"]),
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved baseline AP belongs to a different checkpoint, COCO root, or resolution")
    result = record.get("result")
    if not isinstance(result, Mapping) or result.get("full_coco_val2017") is not True:
        raise ValueError("A complete val2017 baseline AP is required for recovered-model evaluation")


def distill_stage1(config: Mapping[str, Any], files: StageFiles = STAGE1_FILES,
                   validate: bool = True) -> Path:
    if validate:
        _validate_config(config, "distill")
    output = Path(config["output_dir"])
    device, _seed = _configure_runtime(config)
    dense_path = output / files.dense_unrecovered
    recovery = config["recovery"]
    init_checkpoint = recovery.get("init_checkpoint")
    if not dense_path.is_file() and init_checkpoint is None:
        raise FileNotFoundError(f"Stage 1 dense checkpoint does not exist: {dense_path}")
    if recovery.get("freeze_structure") is not True:
        raise ValueError("Stage 1 recovery requires recovery.freeze_structure=true")
    if int(recovery["batch_size"]) < 1:
        raise ValueError("Stage 1 recovery requires batch_size>=1")
    resume_epoch = int(recovery.get("resume_from_epoch") or 0)
    if resume_epoch >= int(recovery["epochs"]):
        raise ValueError("recovery.epochs must exceed recovery.resume_from_epoch")
    if resume_epoch > 0:
        resume_path = output / files.epoch_pattern.format(k=resume_epoch)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        student, student_backbone, args, payload = _load_dense_model(
            config, resume_path, device, require_recovery_epochs=resume_epoch,
            loader=files.loader)
        saved_cfg = {key: value for key, value in dict(payload.get("recovery_config") or {}).items()
                     if key not in {"epochs", "resume_from_epoch", "resume_mode", "resume_overrides"}}
        current_cfg = {key: value for key, value in recovery.items()
                       if key not in {"epochs", "resume_from_epoch", "resume_mode", "resume_overrides"}}
        if saved_cfg != current_cfg:
            raise ValueError("Recovery config differs from the resumed checkpoint "
                             "(epochs, resume_from_epoch, resume_mode, resume_overrides excluded)")
        if payload.get("optimizer_state") is None:
            raise ValueError("Checkpoint holds no optimizer state; continuing it is a "
                             "warm restart, not a resume — start a new recovery output_dir")
    elif init_checkpoint is not None:
        init_path = Path(init_checkpoint)
        if not init_path.is_file():
            raise FileNotFoundError(f"Recovery init_checkpoint does not exist: {init_path}")
        student, student_backbone, args, payload = _load_dense_model(
            config, init_path, device, loader=files.loader)
        payload["target_resolution"] = int(config["model"]["resolution"])
    else:
        student, student_backbone, args, payload = _load_dense_model(
            config, dense_path, device, loader=files.loader)
    if ((resume_epoch > 0 or init_checkpoint is None)
            and payload.get("target_resolution") is not None
            and int(payload["target_resolution"]) != int(config["model"]["resolution"])):
        raise ValueError(
            f"Checkpoint target_resolution={payload['target_resolution']} differs from "
            f"config model.resolution={config['model']['resolution']}"
        )
    decoder_layers_cfg = config["model"].get("decoder_layers")
    if decoder_layers_cfg is not None:
        dec_layers = truncate_decoder_layers(student, int(decoder_layers_cfg))
        args.dec_layers = dec_layers
        payload["decoder_layers"] = dec_layers
    student_resolution = int(config["model"]["resolution"])
    output_kd = recovery.get("output_kd") or {}
    kd_enabled = output_kd.get("enabled") is True
    kd_mode = output_kd.get("mode", "legacy_pseudo")
    positive_kd = kd_enabled and kd_mode == "gt_anchored_pos_soft"
    kd_weight = float(output_kd.get("weight", 1.0 if positive_kd else 0.0))
    kd_threshold = float(output_kd.get("score_threshold", 0.3))
    kd_max_pseudo = int(output_kd.get("max_pseudo", 100))
    kd_min_box_area = float(output_kd.get("min_box_area", 0.0))
    teacher_config = config.get("teacher", {})
    lambda_feature = float(recovery["lambda_feature_recovery"])
    teacher = teacher_backbone = None
    teacher_resolution = student_resolution
    teacher_path, teacher_stage = None, "none"
    if _needs_recovery_teacher(recovery):
        teacher_resolution = validate_supported_resolution(
            teacher_config.get("resolution") or student_resolution)
        if teacher_resolution < student_resolution:
            raise ValueError("teacher.resolution must be >= model.resolution")
        teacher, teacher_backbone, num_queries, teacher_path, teacher_stage = _load_teacher(
            config, device, teacher_resolution)
        if teacher.class_embed.out_features != student.class_embed.out_features:
            raise ValueError("Teacher and student class heads have different output dimensions")
        if teacher.transformer.d_model != student.transformer.d_model:
            raise ValueError("Teacher and student Decoder hidden dimensions differ")
    else:
        print("[recovery] pure-GT mode: teacher skipped", flush=True)
    if resume_epoch > 0 and "teacher_stage" in payload:
        if (payload["teacher_stage"] != teacher_stage
                or payload.get("teacher_checkpoint_resolved") != teacher_path
                or payload.get("teacher_resolution", teacher_resolution) != teacher_resolution):
            raise ValueError("Recovery teacher differs from the resumed checkpoint")
    ema_cfg = recovery.get("ema") or {}
    ema = (
        ModelEma(
            student,
            decay=float(ema_cfg.get("decay", 0.999)),
            tau=float(ema_cfg.get("tau", 1000.0)),
            device=device,
        )
        if ema_cfg.get("enabled") is True
        else None
    )
    if resume_epoch > 0 and ema is not None:
        # The primary state is EMA for evaluation/export. The optimizer tracks raw weights.
        raw_state = payload.pop("recovery_raw_state_dict", None)
        if raw_state is None:
            raise ValueError("This EMA checkpoint lacks raw training weights. Start a new recovery "
                             "with recovery.init_checkpoint to use its EMA weights as initialization.")
        student.load_state_dict(raw_state, strict=True)
        ema.updates = int(payload["ema_updates"])
        del raw_state
    else:
        for key in ("recovery_raw_state_dict", "ema_enabled", "ema_decay", "ema_tau", "ema_updates"):
            payload.pop(key, None)
    optimizer = _encoder_optimizer(
        student, args, recovery,
        trainable_scope=str(recovery.get("trainable_scope", "encoder_only")),
        lr_decoder=recovery.get("lr_decoder"))
    _write_param_lr(output, optimizer, "recovery_param_lr.json")
    criterion, _postprocessors = build_criterion_and_postprocessors(args)
    epochs = int(recovery["epochs"])
    accumulation = int(recovery["grad_accum_steps"])
    loader, _train_data, updates_per_epoch = _train_loader(
        config, epochs, accumulation, batch_size=int(recovery["batch_size"]),
        resolution=teacher_resolution)
    loader_order_generator = loader.generator
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, updates_per_epoch), eta_min=0.0)
    warmup_steps = (int(recovery.get("warmup_steps", 0))
                    + int(recovery.get("warmup_epochs", 0)) * updates_per_epoch)
    if warmup_steps > 0:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0 / warmup_steps, total_iters=warmup_steps),
             cosine],
            milestones=[warmup_steps])
    else:
        scheduler = cosine
    optimizer_steps = 0
    if resume_epoch > 0:
        optimizer.load_state_dict(payload["optimizer_state"])
        optimizer_steps = int(payload.get("recovery_optimizer_steps", 0))
        saved_epochs = int((payload.get("recovery_config") or {}).get("epochs") or resume_epoch)
        resume_mode = recovery.get("resume_mode")
        if epochs > saved_epochs:
            if resume_mode not in {"extend_restart", "extend_constant"}:
                raise ValueError(
                    f"recovery.epochs={epochs} exceeds the resumed horizon saved_epochs={saved_epochs}; "
                    "set recovery.resume_mode to 'extend_restart' or 'extend_constant' explicitly")
            if resume_mode == "extend_restart":
                # Extending past the saved horizon: the old cosine already reached its
                # T_max (LR exhausted/degenerate beyond it), so rebuild warmup+cosine
                # over the remaining steps instead of restoring the spent scheduler.
                remaining = int(updates_per_epoch) - optimizer_steps
                cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, remaining), eta_min=0.0)
                scheduler = (torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    [torch.optim.lr_scheduler.LinearLR(
                        optimizer, start_factor=1.0 / warmup_steps, total_iters=warmup_steps),
                     cosine],
                    milestones=[warmup_steps]) if warmup_steps > 0 else cosine)
            else:
                # extend_constant: no warmup, no cosine; hold each group at
                # resume_lr_scale * its initial_lr (initial_lr exists once any
                # scheduler has run; fall back to the resumed group lr).
                lr_scale = float((recovery.get("resume_overrides") or {}).get("resume_lr_scale", 1.0))
                for group in optimizer.param_groups:
                    base_lr = float(group.get("initial_lr", group["lr"]))
                    group["lr"] = lr_scale * base_lr
                    group["initial_lr"] = lr_scale * base_lr
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _step: 1.0)
        else:
            if resume_mode not in {None, "exact"}:
                raise ValueError(
                    f"recovery.resume_mode={resume_mode!r} requires epochs > saved_epochs "
                    f"({epochs} <= {saved_epochs})")
            scheduler.load_state_dict(payload["scheduler_state"])
        rng = payload.get("rng_state") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        if rng.get("random") is not None:
            random.setstate(rng["random"])
        if rng.get("numpy") is not None:
            np.random.set_state(tuple(rng["numpy"]))
        _restore_loader_order(loader, resume_epoch, rng.get("loader_order"))
    if str(recovery.get("student_mode", "eval")) == "train":
        # train() activates group_detr aux queries (detector group count, higher
        # memory), dropout and DropPath (drop_path defaults to 0.0 here) on the
        # student; the teacher always stays eval. Record first-run memory in logs.
        student.train()
        criterion.train()
    else:
        criterion.eval()
        student.eval()
    # Preserve feature diagnostics in legacy output-only runs.
    use_features = teacher is not None and (lambda_feature > 0.0 or not positive_kd)
    if use_features:
        feature_epsilon = float(teacher_config.get("feature_eps", 1e-6))
        fg_weight = float(teacher_config.get("fg_weight") or 0.0)
    progress = TrainingProgress(files.recovered_stage.replace("_dense_recovered", "") + "/recovery")
    with ExitStack() as hooks:
        if use_features:
            capture, hook = _feature_capture(student_backbone)
            hooks.callback(hook.remove)
            if kd_enabled:
                teacher_capture, teacher_hook = _feature_capture(teacher_backbone)
                hooks.callback(teacher_hook.remove)
        if positive_kd:
            student_hs_capture, student_hs_hook = _decoder_hs_capture(student)
            hooks.callback(student_hs_hook.remove)
            teacher_hs_capture, teacher_hs_hook = _decoder_hs_capture(teacher, detach=True)
            hooks.callback(teacher_hs_hook.remove)
        with (output / files.recovery_losses).open(
                "a" if resume_epoch > 0 else "w", encoding="utf-8") as loss_stream:
            if resume_epoch > 0:
                write_record(loss_stream, {"event": "resume", "from_epoch": resume_epoch,
                                           "mode": recovery.get("resume_mode") or "exact"})
            for epoch in range(resume_epoch, epochs):
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                epoch_loss_sums = {"total_loss": 0.0, "detection_loss": 0.0, "feature_loss": 0.0}
                epoch_batches = 0
                progress.start_epoch(epoch + 1, epochs, len(loader))
                for batch_index, (image, targets) in enumerate(loader, 1):
                    teacher_image = image.to(device, non_blocking=True)
                    targets = [_move_target(target, device) for target in targets]
                    if student_resolution != teacher_resolution:
                        student_image = torch.nn.functional.interpolate(
                            teacher_image,
                            size=(student_resolution, student_resolution),
                            mode="bilinear",
                            align_corners=False,
                            antialias=True,
                        )
                        student_targets = _scale_targets_for_resolution(
                            targets, teacher_resolution, student_resolution
                        )
                    else:
                        student_image = teacher_image
                        student_targets = targets
                    teacher_outputs = None
                    with torch.no_grad():
                        if kd_enabled:
                            teacher_outputs = teacher(teacher_image)
                            if use_features:
                                teacher_features = teacher_capture.pop("features")
                        elif use_features:
                            teacher_features = _features(teacher_backbone(teacher_image))
                    outputs = student(student_image, student_targets)
                    detection = _detector_loss(criterion, outputs, student_targets)
                    feature = feature_plain = detection.new_zeros(())
                    loss = detection
                    if use_features:
                        feature, feature_plain = _feature_loss(
                            capture.pop("features"), teacher_features, feature_epsilon,
                            target=student_targets, fg_weight=fg_weight)
                        loss = detection + lambda_feature * feature
                        del teacher_features
                    pseudo = None
                    kd_metrics = {}
                    if positive_kd:
                        teacher_main = {
                            key: teacher_outputs[key][:, :num_queries]
                            for key in ("pred_logits", "pred_boxes")
                        }
                        kd_cls, kd_hs, gt_total, gt_hit, pos_pairs = gt_anchored_positive_soft_kd(
                            criterion, outputs, teacher_main, student_targets,
                            student_hs_capture.pop("hs_last"),
                            teacher_hs_capture.pop("hs_last")[:, :num_queries],
                            temperature=float(output_kd.get("temperature", 2.0)),
                            iou_threshold=float(output_kd.get("iou_threshold", 0.5)),
                            score_threshold=kd_threshold,
                            only_when_teacher_better=output_kd.get("only_when_teacher_better", False),
                        )
                        kd_total = (float(output_kd.get("cls_weight", 1.0)) * kd_cls
                                    + float(output_kd.get("hs_weight", 0.5)) * kd_hs)
                        loss = loss + kd_weight * kd_total
                        kd_metrics = {
                            "kd_mode": kd_mode,
                            "kd_cls_loss": kd_cls.detach().item(),
                            "kd_hs_loss": kd_hs.detach().item(),
                            "kd_total_loss": kd_total.detach().item(),
                            "kd_gt_total": gt_total,
                            "kd_gt_hit": gt_hit,
                            "kd_gt_hit_rate": gt_hit / gt_total if gt_total else 0.0,
                            "kd_pos_pairs": pos_pairs,
                        }
                        del kd_cls, kd_hs, kd_total, teacher_main
                    elif kd_enabled:
                        # Pseudo labels: the first num_queries inference queries;
                        # keep the top-scoring (<=max_pseudo) queries above the
                        # threshold and supervise the student with the same
                        # criterion against these pseudo targets.
                        logits = teacher_outputs["pred_logits"][:, :num_queries]
                        boxes_all = teacher_outputs["pred_boxes"][:, :num_queries]
                        scores, labels = logits.sigmoid().max(dim=-1)
                        pseudo_targets = []
                        for batch_row in range(teacher_image.shape[0]):
                            top_scores, top_idx = scores[batch_row].topk(
                                min(kd_max_pseudo, scores.shape[1]))
                            keep_mask = top_scores > kd_threshold
                            if kd_min_box_area > 0.0:
                                top_boxes = boxes_all[batch_row][top_idx]
                                keep_mask = keep_mask & (
                                    (top_boxes[..., 2] * top_boxes[..., 3]) >= kd_min_box_area
                                )
                            pseudo_targets.append({
                                "labels": labels[batch_row][top_idx][keep_mask].to(dtype=torch.long),
                                "boxes": boxes_all[batch_row][top_idx][keep_mask],
                            })
                        pseudo = _detector_loss(criterion, outputs, pseudo_targets)
                        loss = loss + kd_weight * pseudo
                    if not torch.isfinite(loss):
                        report(output, "FAILED_NONFINITE_LOSS", phase="recovery", epoch=epoch + 1,
                               optimizer_steps=optimizer_steps)
                        raise ValueError("Nonfinite Stage 1 recovery detection/feature loss")
                    (loss / accumulation).backward()
                    pending += 1
                    loss_row = {
                        "epoch": epoch + 1, "batch": batch_index,
                        "detection_loss": float(detection.detach().cpu()),
                        "feature_loss": float(feature.detach().cpu()),
                        "feature_loss_plain": float(feature_plain.detach().cpu()),
                        "feature_loss_weighted": float(feature.detach().cpu()),
                        "total_loss": float(loss.detach().cpu()),
                    }
                    if pseudo is not None:
                        loss_row["pseudo_loss"] = float(pseudo.detach().cpu())
                    if kd_metrics:
                        total = loss_row["total_loss"]
                        kd_metrics["kd_weighted_share"] = kd_weight * kd_metrics["kd_total_loss"] / total if total else 0.0
                        kd_metrics["feat_weighted_share"] = lambda_feature * loss_row["feature_loss"] / total if total else 0.0
                        loss_row.update(kd_metrics)
                    write_record(loss_stream, loss_row)
                    epoch_batches += 1
                    for k_loss in ("total_loss", "detection_loss", "feature_loss"):
                        epoch_loss_sums[k_loss] += loss_row[k_loss]
                    del outputs, detection, feature, loss, pseudo, teacher_outputs
                    if pending == accumulation:
                        clip = float(recovery["clip_max_norm"])
                        if clip > 0:
                            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        if ema is not None:
                            ema.update(student)
                        optimizer_steps += 1
                        pending = 0
                        wb = get_active_wandb_logger()
                        if wb is not None and wb.should_log_step(optimizer_steps):
                            step_metrics: dict[str, Any] = {
                                "recovery/optimizer_step": optimizer_steps,
                                "recovery/epoch": epoch + 1,
                                "recovery/total_loss": loss_row["total_loss"],
                                "recovery/detection_loss": loss_row["detection_loss"],
                                "recovery/feature_loss": loss_row["feature_loss"],
                                "recovery/feature_loss_plain": loss_row["feature_loss_plain"],
                                "recovery/lr": float(optimizer.param_groups[0]["lr"]),
                            }
                            if "pseudo_loss" in loss_row:
                                step_metrics["recovery/pseudo_loss"] = loss_row["pseudo_loss"]
                            step_metrics.update({f"recovery/{key}": value for key, value in kd_metrics.items()})
                            wb.log(step_metrics)
                    progress_losses = {
                        "loss": loss_row["total_loss"],
                        "det_loss": loss_row["detection_loss"],
                        "feat_loss": loss_row["feature_loss"],
                    }
                    if "pseudo_loss" in loss_row:
                        progress_losses["pseudo_loss"] = loss_row["pseudo_loss"]
                    progress.update(batch_index, progress_losses,
                                    detail=f"optimizer_step={optimizer_steps} "
                                           f"grad_accum={pending}/{accumulation}")
                if pending:
                    scale = accumulation / pending
                    for parameter in student.parameters():
                        if parameter.requires_grad and parameter.grad is not None:
                            parameter.grad.mul_(scale)
                    clip = float(recovery["clip_max_norm"])
                    if clip > 0:
                        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    if ema is not None:
                        ema.update(student)
                    optimizer_steps += 1
                progress.finish_epoch(detail=f"optimizer_step={optimizer_steps}")
                epoch_payload = dict(payload)
                epoch_payload.update({"stage": files.recovered_stage, "recovery_state": "recovered",
                                      "teacher_checkpoint_resolved": teacher_path,
                                      "teacher_stage": teacher_stage,
                                      "teacher_resolution": teacher_resolution,
                                      "recovery_epochs_completed": epoch + 1,
                                      "recovery_config": recovery,
                                      "recovery_optimizer_steps": optimizer_steps,
                                      "resumed_from_epoch": resume_epoch or None,
                                      "optimizer_state": optimizer.state_dict(),
                                      "scheduler_state": scheduler.state_dict(),
                                      "rng_state": {
                                          "torch": torch.get_rng_state(),
                                          "cuda": (torch.cuda.get_rng_state_all()
                                                   if device.type == "cuda" and torch.cuda.is_available()
                                                   else None),
                                          "random": random.getstate(),
                                          "numpy": np.random.get_state(),
                                          "loader_order": loader_order_generator.get_state(),
                                      }})
                if ema is not None:
                    epoch_payload.update({
                        "ema_enabled": True,
                        "ema_decay": float(ema.decay),
                        "ema_tau": float(ema.tau),
                        "ema_updates": int(ema.updates),
                        "recovery_raw_state_dict": {
                            name: value.detach().cpu() for name, value in student.state_dict().items()
                        },
                    })
                epoch_path = output / files.epoch_pattern.format(k=epoch + 1)
                save_stage1_checkpoint(
                    str(epoch_path),
                    ema.module if ema is not None else student,
                    epoch_payload,
                )
                report(output, "stage1_recovery", epoch=epoch + 1, epochs=epochs,
                       optimizer_steps=optimizer_steps, checkpoint=str(epoch_path))
                wb = get_active_wandb_logger()
                if wb is not None and epoch_batches > 0:
                    wb.log({
                        "recovery_epoch/epoch": epoch + 1,
                        "recovery_epoch/optimizer_steps": optimizer_steps,
                        "recovery_epoch/mean_total_loss": epoch_loss_sums["total_loss"] / epoch_batches,
                        "recovery_epoch/mean_detection_loss": epoch_loss_sums["detection_loss"] / epoch_batches,
                        "recovery_epoch/mean_feature_loss": epoch_loss_sums["feature_loss"] / epoch_batches,
                        "recovery_epoch/lr": float(optimizer.param_groups[0]["lr"]),
                    })
    final_path = output / files.recovered
    save_stage1_checkpoint(
        str(final_path),
        ema.module if ema is not None else student,
        epoch_payload,
    )
    if ema is not None:
        raw_path = output / f"{Path(files.recovered).stem}_raw.pth"
        raw_payload = {key: value for key, value in epoch_payload.items()
                       if key not in {"recovery_raw_state_dict", "ema_decay", "ema_tau", "ema_updates"}}
        raw_payload["ema_enabled"] = False
        save_stage1_checkpoint(str(raw_path), student, raw_payload)
    report(output, "completed_no_ap_evaluated", checkpoint=str(final_path),
           note="run evaluate-after or evaluate-epochs for val2017 AP")
    return final_path


def evaluate_after(config: Mapping[str, Any], files: StageFiles = STAGE1_FILES,
                   validate: bool = True) -> dict[str, Any]:
    if validate:
        _validate_config(config, "evaluate-after")
    device, _seed = _configure_runtime(config)
    output = Path(config["output_dir"])
    checkpoint = output / files.recovered
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Recovered Stage 1 checkpoint does not exist: {checkpoint}")
    baseline_path = output / "baseline_ap.json"
    if baseline_path.is_file():
        baseline_record = read_json(baseline_path)
        _validate_baseline_record(config, baseline_record)
        baseline = baseline_record["result"]
    else:
        baseline = _baseline_ap(config, device)
    model, _backbone, args, payload = _load_dense_model(
        config, checkpoint, device, require_recovery_epochs=int(config["recovery"]["epochs"]),
        loader=files.loader)
    data = evaluation_dataset(Path(config["coco_root"]), "val", int(args.resolution))
    result = _measure_ap(model, args, data, len(data), device, output, "stage1_recovered",
                         batch_size=_eval_batch_size(config))
    baseline_ap = baseline["metrics"]["AP"]
    recovered_ap = result["metrics"]["AP"]
    drop = None if baseline_ap is None or recovered_ap is None else baseline_ap - recovered_ap
    if not result["full_coco_val2017"] or drop is None:
        quality = "NOT_EVALUABLE"
    elif config["evaluation"]["max_absolute_ap_drop"] is None:
        quality = "AP_REPORT_ONLY"
    else:
        quality = ("WITHIN_AP_LIMIT" if drop <= float(config["evaluation"]["max_absolute_ap_drop"])
                   else "RECOVERY_AP_NOT_ACCEPTABLE")
    record = {
        "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
        "stage1_checkpoint": str(checkpoint.resolve()),
        "resolution": int(config["model"]["resolution"]),
        "baseline": baseline,
        "candidate_result": result,
        "ap_drop_pp": drop,
        "recovery_state": payload.get("recovery_state"),
        "recovery_epochs_completed": payload.get("recovery_epochs_completed"),
        "fixed_decoder": True,
        "quality_state": quality,
        "user_acceptance": "PENDING",
    }
    write_json(output / files.ap_after, record)
    write_final_report(config, record, files=files)
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.log_ap_record("after_recovery", record,
                         epoch=int(payload.get("recovery_epochs_completed") or config["recovery"]["epochs"]))
    return record


def evaluate_epochs(config: Mapping[str, Any], files: StageFiles = STAGE1_FILES,
                    validate: bool = True) -> dict[str, Any]:
    if validate:
        _validate_config(config, "evaluate-epochs")
    device, _seed = _configure_runtime(config)
    output = Path(config["output_dir"])
    baseline_path = output / "baseline_ap.json"
    if baseline_path.is_file():
        baseline_record = read_json(baseline_path)
        _validate_baseline_record(config, baseline_record)
        baseline = baseline_record["result"]
    else:
        baseline = _baseline_ap(config, device)
    data = None
    rows = []
    for epoch in [int(k) for k in config["evaluation"]["epoch_checkpoints"]]:
        checkpoint = output / files.epoch_pattern.format(k=epoch)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Recovery epoch checkpoint does not exist: {checkpoint}")
        model, _backbone, args, payload = _load_dense_model(
            config, checkpoint, device, require_recovery_epochs=epoch, loader=files.loader)
        if data is None:
            data = evaluation_dataset(Path(config["coco_root"]), "val", int(args.resolution))
        result = _measure_ap(model, args, data, len(data), device, output,
                             f"stage1_recovered_epoch_{epoch}",
                             batch_size=_eval_batch_size(config))
        baseline_ap = baseline["metrics"]["AP"]
        epoch_ap = result["metrics"]["AP"]
        drop = None if baseline_ap is None or epoch_ap is None else baseline_ap - epoch_ap
        record = {
            "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
            "stage1_checkpoint": str(checkpoint.resolve()),
            "resolution": int(config["model"]["resolution"]),
            "baseline": baseline,
            "candidate_result": result,
            "ap_drop_pp": drop,
            "recovery_state": payload.get("recovery_state"),
            "recovery_epochs_completed": payload.get("recovery_epochs_completed"),
            "fixed_decoder": True,
            "user_acceptance": "PENDING",
        }
        write_json(output / files.epoch_ap_pattern.format(k=epoch), record)
        rows.append({"epoch": epoch, "ap": epoch_ap, "ap_drop_pp": drop})
        wb = get_active_wandb_logger()
        if wb is not None:
            wb.log_ap_record(f"epoch_{epoch}", record, epoch=epoch)
        del model
    summary = {"baseline_ap": baseline["metrics"]["AP"], "epochs": rows}
    write_json(output / files.ap_epochs_summary, summary)
    wb = get_active_wandb_logger()
    if wb is not None:
        wb.update_summary({"eval/epochs_summary": summary})
    return summary


def write_final_report(config: Mapping[str, Any], after: Mapping[str, Any],
                       files: StageFiles = STAGE1_FILES) -> None:
    output = Path(config["output_dir"])
    before_path = output / files.ap_before
    before = read_json(before_path) if before_path.is_file() else None
    dense_path = output / files.dense_summary
    dense = read_json(dense_path) if dense_path.is_file() else {}
    metrics = after.get("candidate_result", {}).get("metrics", {})
    baseline_metrics = after.get("baseline", {}).get("metrics", {})
    lines = [f"# {files.label}结果", ""]
    if files is STAGE1_FILES:
        lines.extend([
            f"- 停止状态：`{dense.get('stop_state', 'NOT_AVAILABLE')}`",
            f"- 剪枝轮数 / Encoder 优化器步数：{dense.get('prune_rounds', 'NOT_AVAILABLE')} / {dense.get('optimizer_steps', 'NOT_AVAILABLE')}",
            f"- 稠密 MLP 宽度：`{dense.get('per_layer_dense_width', 'NOT_AVAILABLE')}`",
            f"- LUT 预测 mean / baseline：{dense.get('predicted_latency_mean_ms', 'NOT_AVAILABLE')} ms / {dense.get('baseline_latency_mean_ms', 'NOT_AVAILABLE')} ms",
            f"- LUT 预测比例 / 目标：{dense.get('predicted_latency_ratio', 'NOT_AVAILABLE')} / {dense.get('target_latency_ratio', 'NOT_AVAILABLE')}",
        ])
    else:
        allocation = dense.get("allocation") or {}
        lines.extend([
            f"- Stage 1 起点：`{dense.get('stage1_checkpoint_path', 'NOT_AVAILABLE')}`",
            f"- QK / V 宽度：`{dense.get('per_layer_qk_width', 'NOT_AVAILABLE')}` / `{dense.get('per_layer_v_width', 'NOT_AVAILABLE')}`",
            f"- 方案 / 参数删除量：`{allocation.get('plan_choice', 'NOT_AVAILABLE')}` / {dense.get('D_A_actual', 'NOT_AVAILABLE')}",
            f"- LUT 预测 Encoder mean：{allocation.get('predicted_mean_ms', 'NOT_AVAILABLE')} ms",
        ])
    lines.extend([
        "- 延迟证据：LUT 结构预测；不是完整检测器硬件延迟实测。",
        "",
        "| AP 状态 | AP | AP50 | AP75 | APS | APM | APL |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| 基线 | " + " | ".join(str(baseline_metrics.get(key)) for key in ("AP", "AP50", "AP75", "APS", "APM", "APL")) + " |",
    ])
    if before:
        before_metrics = before.get("candidate_result", {}).get("metrics", {})
        lines.append("| 稠密、蒸馏前 | " + " | ".join(
            str(before_metrics.get(key)) for key in ("AP", "AP50", "AP75", "APS", "APM", "APL")) + " |")
    lines.extend([
        "| 稠密、蒸馏后 | " + " | ".join(
            str(metrics.get(key)) for key in ("AP", "AP50", "AP75", "APS", "APM", "APL")) + " |",
        "",
        f"- 恢复后 AP 下降：{after.get('ap_drop_pp')} 个百分点；状态：`{after.get('quality_state')}`。",
        f"- Checkpoint：`{after.get('stage1_checkpoint')}`",
        "- 原始预测、逐步损失和 LUT 原始样本保存在本次输出目录。",
    ])
    (output / files.final_report).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(config: Mapping[str, Any], config_path: Path) -> None:
    _validate_config(config, "run-all")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
    lut_path = Path(config["latency_lut_path"]) if config.get("latency_lut_path") else output / "mlp_width_lut.json"
    if not lut_path.is_file():
        profile_lut(config, config_path)
    dense_path = output / "stage1_dense_unrecovered.pth"
    masked_path = output / "stage1_masked.pth"
    if not dense_path.is_file():
        if masked_path.is_file():
            _validate_reusable_artifact(config, _masked_payload(masked_path), "stage1_masked.pth", device)
            densify_stage1(config, device=device)
        else:
            prune_stage1(config)
    else:
        _validate_reusable_artifact(config, _dense_payload(dense_path), "stage1_dense_unrecovered.pth", device)
    if not (output / "stage1_dense_unrecovered.pth").is_file():
        report(output, "completed_without_dense_checkpoint",
               stop_state=read_json(output / "stage1_training_summary.json").get("stop_state"))
        return
    before_path = output / "ap_before.json"
    if before_path.is_file():
        before = read_json(before_path)
        if (before.get("source_checkpoint_path") != str(Path(config["model_checkpoint"]).resolve())
                or before.get("stage1_checkpoint") != str(dense_path.resolve())):
            raise ValueError("Saved pre-recovery AP belongs to a different Stage 1 checkpoint")
    else:
        evaluate_before(config)
    recovered_path = output / "stage1_dense_recovered.pth"
    if not recovered_path.is_file():
        distill_stage1(config)
    else:
        recovered = _dense_payload(recovered_path)
        _validate_reusable_artifact(config, recovered, "stage1_dense_recovered.pth", device)
        if recovered.get("recovery_config") != config["recovery"]:
            raise ValueError("Saved recovery checkpoint was trained with a different recovery config")
    after_path = output / "ap_after.json"
    if after_path.is_file():
        after = read_json(after_path)
        if (after.get("source_checkpoint_path") != str(Path(config["model_checkpoint"]).resolve())
                or after.get("stage1_checkpoint") != str(recovered_path.resolve())):
            raise ValueError("Saved post-recovery AP belongs to a different Stage 1 checkpoint")
    else:
        evaluate_after(config)


@tracked_entrypoint("run_encoder_stage1", worker_commands=("__lut-worker",))
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", help="Action or, for JSON action mode, a config file path")
    parser.add_argument("config_positional", nargs="?", help="Config path after an explicit action")
    parser.add_argument("--config", type=Path, help="Unified Stage 1 JSON config")
    parser.add_argument("--round-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--round-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    actions = {"profile-lut", "feasibility", "prune", "densify", "evaluate-before",
               "distill", "evaluate-after", "evaluate-epochs", "run-all",
               "plan-budget", "compensate-ls"}
    is_worker = cli.command == "__lut-worker"
    if is_worker:
        config_path = cli.config
        if config_path is None:
            parser.error("LUT worker requires --config")
        if cli.round_index is None or cli.round_output is None:
            parser.error("LUT worker requires round index and output path")
        config = read_json(config_path)
        _validate_config(config, "__lut-worker")
        _profile_lut_worker(config, cli.round_index, cli.round_output, cli.batch_size)
        return

    config_path = cli.config
    action = None
    if cli.command in actions:
        action = cli.command
        config_path = config_path or (Path(cli.config_positional) if cli.config_positional else None)
    elif cli.command is not None:
        config_path = config_path or Path(cli.command)
        if cli.config_positional is not None:
            parser.error("Use an action followed by a config path, or pass only the config path")
    if config_path is None:
        parser.error("Provide an action and --config, or provide a config file path")
    config = read_json(config_path)
    action = _normalize_action(action or str(config.get("action", "")))
    if action not in actions:
        parser.error(f"Unknown Stage 1 action: {action!r}")
    output = Path(config["output_dir"]) if config.get("output_dir") else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "command.json", {"action": action, "config_path": str(config_path.resolve()),
                                             "command_line": sys.argv,
                                             "evidence_note": "Code execution does not imply experiment acceptance"})
        report(output, "running", action=action)
    try:
        with EncoderWandbLogger(config, stage="stage1", action=action):
            if action == "profile-lut":
                profile_lut(config, config_path)
            elif action == "prune":
                prune_stage1(config)
            elif action == "densify":
                _validate_config(config, "densify")
                densify_stage1(config)
            elif action == "evaluate-before":
                evaluate_before(config)
            elif action == "distill":
                distill_stage1(config)
            elif action == "evaluate-after":
                evaluate_after(config)
            elif action == "evaluate-epochs":
                evaluate_epochs(config)
            elif action == "feasibility":
                feasibility(config)
            elif action == "plan-budget":
                plan_budget(config)
            elif action == "compensate-ls":
                compensate_stage1(config)
            else:
                run_all(config, config_path)
        if output is not None:
            status_path = output / "status.json"
            status_state = read_json(status_path).get("state") if status_path.is_file() else None
            if status_state == "completed_without_dense_checkpoint":
                sys.exit(2)
            if status_state != "completed_no_ap_evaluated":
                report(output, "completed", action=action)
    except Exception as error:
        if output is not None:
            report(output, "failed", action=action, error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
