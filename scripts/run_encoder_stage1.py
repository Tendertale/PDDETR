"""Run Stage 1 MLP-only pruning, densification, distillation, and fullval AP."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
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
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from rfdetr.config import RFDETRMediumConfig
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms_square_div_64
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.backbone.encoder_iterative import (
    MLPWidthLatencyLUT,
    Stage1Budget,
    Stage1PruningController,
    WindowScoreEMA,
)
from rfdetr.models.backbone.encoder_feasibility import (
    lut_floor_by_budget,
    lut_floor_by_width,
    mac_reduction_estimate,
    stage2_upper_bound_estimate,
)
from rfdetr.models.backbone.encoder_motivation import assert_small_reference
from rfdetr.models.backbone.encoder_pruning import (
    build_stage1_dense_model,
    count_encoder_parameters,
    encoder_macs,
    load_stage1_checkpoint,
    prune_encoder,
    save_stage1_checkpoint,
    validate_stage1_dense_structure,
)
from rfdetr.models.backbone.encoder_scores import nvit_mlp_channel_scores
from rfdetr.util.get_param_dicts import get_param_dict
from rfdetr.util.training_progress import TrainingProgress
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


def _validate_config(config: Mapping[str, Any], action: str) -> None:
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
        if (context.get("device") != runtime["device"] or context.get("input_shape") != [1, 3, 576, 576]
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
    if (model.get("family") != "rfdetr_medium" or model.get("encoder") != "dinov2_small"
            or model.get("fixed_heads") is not True or model.get("prune_qk") is not False
            or model.get("prune_v") is not False or model.get("preserve_four_outputs") is not True
            or model.get("preserve_projector") is not True or model.get("preserve_decoder") is not True):
        raise ValueError("Stage 1 supports only fixed-head RF-DETR Medium / DINOv2 Small MLP pruning")
    if int(model["resolution"]) != 576:
        raise ValueError("The RF-DETR Medium Stage 1 contract uses resolution=576")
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
        if (context.get("device") != runtime["device"]
                or context.get("input_shape") != [1, 3, 576, 576]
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
                          "teacher.checkpoint", "teacher.mode", "teacher.no_grad",
                          "teacher.feature_taps", "teacher.feature_loss", "teacher.feature_eps",
                          "recovery.enabled", "recovery.epochs", "recovery.batch_size", "recovery.grad_accum_steps",
                          "recovery.lr_encoder", "recovery.weight_decay", "recovery.layer_decay",
                          "recovery.component_decay", "recovery.betas", "recovery.eps",
                          "recovery.amsgrad", "recovery.clip_max_norm", "recovery.warmup_epochs",
                          "recovery.lambda_feature_recovery"])
        if (config["teacher"].get("checkpoint") != "same_as_model_checkpoint"
                or config["teacher"].get("mode") != "eval"
                or config["teacher"].get("no_grad") is not True
                or config["teacher"].get("feature_taps") != "actual_four_encoder_outputs"
                or config["teacher"].get("feature_loss") != "relative_mse"
                or not math.isfinite(float(config["teacher"]["feature_eps"]))
                or float(config["teacher"]["feature_eps"]) <= 0):
            raise ValueError("Stage 1 uses the frozen source detector as an eval/no_grad four-tap teacher")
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
        scope = config["recovery"].get("trainable_scope", "encoder_only")
        if (int(config["recovery"]["epochs"]) < 1 or int(config["recovery"]["batch_size"]) < 1
                or int(config["recovery"]["grad_accum_steps"]) < 1
                or scope not in {"encoder_only", "encoder_decoder"}):
            raise ValueError("Stage 1 recovery requires positive epochs, batch size 1, and a known trainable_scope")
        if scope == "encoder_decoder":
            _require(config, ["recovery.lr_decoder"])
            if not math.isfinite(float(config["recovery"]["lr_decoder"])) or float(config["recovery"]["lr_decoder"]) <= 0:
                raise ValueError("recovery.lr_decoder must be positive when trainable_scope=encoder_decoder")
        if (config["recovery"].get("optimizer") != "AdamW"
                or config["recovery"].get("schedule") != "cosine"
                or config["recovery"].get("freeze_structure") is not True):
            raise ValueError("Stage 1 recovery uses fixed-structure AdamW with cosine decay")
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
    model_config = RFDETRMediumConfig(
        pretrain_weights=str(Path(config["model_checkpoint"]).resolve()),
        device=device.type,
    ).model_dump()
    return json.loads(json.dumps(model_config, default=str))


def _load_source(config: Mapping[str, Any], device: torch.device):
    model, backbone, args, incompatible = load_detector(Path(config["model_checkpoint"]), device)
    if incompatible["missing"] or incompatible["unexpected"]:
        raise RuntimeError(
            "Source detector checkpoint is incomplete or incompatible: "
            f"missing={incompatible['missing'][:8]}, unexpected={incompatible['unexpected'][:8]}"
        )
    if int(args.resolution) != int(config["model"]["resolution"]):
        raise ValueError("Loaded detector resolution differs from the Stage 1 config")
    assert_small_reference(backbone)
    return model.to(device).eval(), backbone, args, incompatible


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
                  batch_size: int = 1):
    root = Path(config["coco_root"])
    data = _coco_dataset(root, "train", int(config["model"]["resolution"]))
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
        if student_value.shape != teacher_value.shape:
            raise ValueError(f"Teacher/student output shape differs at tap {index}")
        teacher_value = teacher_value.detach().float()
        student_value = student_value.float()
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
    if trainable_scope == "encoder_decoder":
        if lr_decoder is None:
            raise ValueError("recovery.lr_decoder is required when trainable_scope=encoder_decoder")
        transformer_params = list(model.transformer.parameters())
        for parameter in transformer_params:
            parameter.requires_grad_(True)
        groups.append({"params": transformer_params, "lr": float(lr_decoder)})
    elif trainable_scope != "encoder_only":
        raise ValueError("trainable_scope must be 'encoder_only' or 'encoder_decoder'")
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


def _profile_context(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    context = dict(config["budget"]["baseline_context"])
    context["device_name"] = _device_name(device)
    context["device_index"] = device.index if device.type == "cuda" else None
    context["input_shape"] = [int(value) for value in context["input_shape"]]
    context["batch_size"] = int(context["batch_size"])
    return context


@torch.no_grad()
def _profile_lut_worker(config: Mapping[str, Any], round_index: int, output_path: Path) -> None:
    device, seed = _configure_runtime(config)
    context = _profile_context(config, device)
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
            print(json.dumps({"phase": "lut_profile", "round": round_index + 1,
                              "completed": point_index, "total": len(points)}), flush=True)
    write_json(output_path, {"round": round_index + 1, "seed": int(profile["seed"]) + round_index,
                             "context": context, "order": [list(point) for point in points], "entries": rows})


def profile_lut(config: Mapping[str, Any], config_path: Path) -> Path:
    _validate_config(config, "profile-lut")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    rounds = int(config["lut_profile"]["rounds"])
    script = Path(__file__).resolve()
    round_paths = []
    for round_index in range(rounds):
        round_path = output_dir / f"lut_round_{round_index + 1}.json"
        command = [sys.executable, str(script), "__lut-worker", "--config", str(config_path.resolve()),
                   "--round-index", str(round_index), "--round-output", str(round_path)]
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


def _training_metadata(config: Mapping[str, Any], backbone: torch.nn.Module, source_path: Path,
                       controller: Stage1PruningController,
                       stop_state: str, optimizer_steps: int, lut: MLPWidthLatencyLUT,
                       lut_path: Path, predicted_mean: float, predicted_p50: float) -> dict[str, Any]:
    plan = controller.dense_plan()
    widths = controller.widths
    attentions = [layer.attention.attention for layer in backbone.encoder.layer]
    p0 = controller.budget.original_parameters
    p1_est = p0 - controller.budget.used
    return {
        "format_version": 1,
        "stage": "stage1_masked_training",
        "source_model_name": "RF-DETR Medium / DINOv2 Small",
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
        "baseline_latency_mean_ms": float(config["budget"]["baseline_latency_mean_ms"]),
        "baseline_latency_p50_ms": float(config["budget"]["baseline_latency_p50_ms"]),
        "target_latency_ratio": float(config["budget"]["target_latency_ratio"]),
        "predicted_latency_mean_ms": predicted_mean,
        "predicted_latency_p50_ms": predicted_p50,
        "predicted_latency_ratio": predicted_mean / float(config["budget"]["baseline_latency_mean_ms"]),
        "predicted_speedup": float(config["budget"]["baseline_latency_mean_ms"]) / predicted_mean,
        "stop_state": stop_state,
        "optimizer_steps": optimizer_steps,
        "prune_rounds": controller.prune_rounds,
        "training_config": {"stage1_training": config["stage1_training"],
                            "training_data": config["training_data"], "pruning": config["pruning"]},
        "lut_path": str(lut_path.resolve()),
        "lut_context": lut.context,
        "recovery_state": "unrecovered",
    }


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
    return record


def prune_stage1(config: Mapping[str, Any]) -> None:
    _validate_config(config, "prune")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = _configure_runtime(config)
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
    budget = Stage1Budget(
        p0,
        float(config["budget"]["target_param_reduction_ratio"]),
        float(config["budget"]["attention_reserve_fraction_of_deletion_budget"]),
        int(config["budget"]["attention_reserve_min_parameters"]),
    )
    floor = _stage1_feasibility(config, lut, student_backbone)
    allow_infeasible = config["budget"].get("allow_infeasible_target")
    if not floor["feasible"]:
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
    predicted_mean = lut.predict_mean(widths, widths, baseline_mean)
    predicted_p50 = lut.predict_p50(widths, widths, baseline_p50)
    stop_state = controller.stop_state(predicted_mean / baseline_mean, 0, max_steps)
    optimizer_steps = 0
    window_index = 0
    output_path = output
    losses_path = output_path / "stage1_training_losses.jsonl"
    candidates_path = output_path / "stage1_candidate_scores.jsonl"
    rounds_path = output_path / "stage1_prune_rounds.jsonl"

    def finish_window(candidate_stream, round_stream) -> bool:
        nonlocal window_index, stop_state, predicted_mean, predicted_p50
        window_index += 1
        ema.finish_window()
        legal = controller.legal_groups()
        for candidate in legal:
            write_record(candidate_stream, {"score_window": window_index, **candidate})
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
        current_widths = controller.widths
        predicted_mean = lut.predict_mean(current_widths, widths, baseline_mean)
        predicted_p50 = lut.predict_p50(current_widths, widths, baseline_p50)
        ratio = predicted_mean / baseline_mean
        budget_state = controller.snapshot()
        alpha = float(config["budget"]["alpha"])
        beta = float(config["budget"]["beta"])
        cost = alpha * ratio + beta * (budget_state["P_active_est"] / p0)
        stop_state = controller.stop_state(ratio, optimizer_steps, max_steps)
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
        write_record(round_stream, row)
        report(output_path, "stage1_pruning", **row)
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
                stop_state = controller.stop_state(predicted_mean / baseline_mean, optimizer_steps, max_steps)
            if stop_state is None:
                raise RuntimeError("Stage 1 exhausted its configured data without a stop state")
    finally:
        hook.remove()

    metadata = _training_metadata(config, student_backbone, source_path,
                                  controller, stop_state, optimizer_steps, lut, lut_path,
                                  predicted_mean, predicted_p50)
    save_stage1_checkpoint(str(output_path / "stage1_masked.pth"), student, metadata)
    write_json(output_path / "stage1_training_summary.json", {
        key: value for key, value in metadata.items() if key != "dense_plan"
    } | {"dense_plan": _json_plan(controller.dense_plan()),
         "feasibility_floor_ratio_budget": floor["floor_ratio_budget"],
         "infeasible_by_design": not floor["feasible"],
         "allow_infeasible_target": allow_infeasible})
    print(f"Stage 1 stopped: {stop_state}; steps={optimizer_steps}; rounds={controller.prune_rounds}", flush=True)
    if stop_state.startswith("TARGET_UNREACHABLE") and not config.get("densify", {}).get("evaluate_unreachable_dense", True):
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
    for key in ("baseline_latency_mean_ms", "baseline_latency_p50_ms", "target_latency_ratio"):
        expected = _value(config, f"budget.{key}")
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
    result = measure_ap(model, args, data, len(data), device, output, "baseline")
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
    result = measure_ap(model, args, data, len(data), device, output, "stage1_unrecovered")
    baseline_ap = baseline["metrics"]["AP"]
    candidate_ap = result["metrics"]["AP"]
    drop = None if baseline_ap is None or candidate_ap is None else baseline_ap - candidate_ap
    record = {
        "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
        "stage1_checkpoint": str(checkpoint.resolve()),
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
    if not dense_path.is_file():
        raise FileNotFoundError(f"Stage 1 dense checkpoint does not exist: {dense_path}")
    recovery = config["recovery"]
    if recovery.get("freeze_structure") is not True:
        raise ValueError("Stage 1 recovery requires recovery.freeze_structure=true")
    if int(recovery["batch_size"]) < 1:
        raise ValueError("Stage 1 recovery requires batch_size>=1")
    resume_epoch = int(recovery.get("resume_from_epoch") or 0)
    if resume_epoch > 0:
        resume_path = output / files.epoch_pattern.format(k=resume_epoch)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        student, student_backbone, args, payload = _load_dense_model(
            config, resume_path, device, require_recovery_epochs=resume_epoch,
            loader=files.loader)
        saved_cfg = {key: value for key, value in dict(payload.get("recovery_config") or {}).items()
                     if key not in {"epochs", "resume_from_epoch"}}
        current_cfg = {key: value for key, value in recovery.items()
                       if key not in {"epochs", "resume_from_epoch"}}
        if saved_cfg != current_cfg:
            raise ValueError("Recovery config differs from the resumed checkpoint "
                             "(epochs and resume_from_epoch excluded)")
        if payload.get("optimizer_state") is None:
            raise ValueError("Checkpoint holds no optimizer state; continuing it is a "
                             "warm restart, not a resume — start a new recovery output_dir")
    else:
        student, student_backbone, args, payload = _load_dense_model(
            config, dense_path, device, loader=files.loader)
    teacher, teacher_backbone, _teacher_args, _teacher_info = _load_source(config, device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    optimizer = _encoder_optimizer(
        student, args, recovery,
        trainable_scope=str(recovery.get("trainable_scope", "encoder_only")),
        lr_decoder=recovery.get("lr_decoder"))
    _write_param_lr(output, optimizer, "recovery_param_lr.json")
    criterion, _postprocessors = build_criterion_and_postprocessors(args)
    epochs = int(recovery["epochs"])
    accumulation = int(recovery["grad_accum_steps"])
    loader, _train_data, updates_per_epoch = _train_loader(
        config, epochs, accumulation, batch_size=int(recovery["batch_size"]))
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
    capture, hook = _feature_capture(student_backbone)
    feature_epsilon = float(config["teacher"].get("feature_eps", 1e-6))
    fg_weight = float(config["teacher"].get("fg_weight", 0.0))
    lambda_feature = float(recovery["lambda_feature_recovery"])
    optimizer_steps = 0
    if resume_epoch > 0:
        optimizer.load_state_dict(payload["optimizer_state"])
        optimizer_steps = int(payload.get("recovery_optimizer_steps", 0))
        saved_epochs = int((payload.get("recovery_config") or {}).get("epochs") or resume_epoch)
        if epochs > saved_epochs:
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
    if str(recovery.get("student_mode", "eval")) == "train":
        # train() activates group_detr aux queries (detector group count, higher
        # memory), dropout and DropPath (drop_path defaults to 0.0 here) on the
        # student; the teacher always stays eval. Record first-run memory in logs.
        student.train()
        criterion.train()
    else:
        criterion.eval()
        student.eval()
    progress = TrainingProgress(files.recovered_stage.replace("_dense_recovered", "") + "/recovery")
    try:
        with (output / files.recovery_losses).open("w", encoding="utf-8") as loss_stream:
            for epoch in range(resume_epoch, epochs):
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                progress.start_epoch(epoch + 1, epochs, len(loader))
                for batch_index, (image, targets) in enumerate(loader, 1):
                    image = image.to(device, non_blocking=True)
                    targets = [_move_target(target, device) for target in targets]
                    with torch.no_grad():
                        teacher_features = _features(teacher_backbone(image))
                    capture.pop("features", None)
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
                    write_record(loss_stream, loss_row)
                    del outputs, detection, feature, loss
                    if pending == accumulation:
                        clip = float(recovery["clip_max_norm"])
                        if clip > 0:
                            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        optimizer_steps += 1
                        pending = 0
                    progress.update(batch_index, {
                        "loss": loss_row["total_loss"],
                        "det_loss": loss_row["detection_loss"],
                        "feat_loss": loss_row["feature_loss"],
                    }, detail=f"optimizer_step={optimizer_steps} "
                              f"grad_accum={pending}/{accumulation}")
                if pending:
                    scale = accumulation / pending
                    for parameter in student_backbone.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(scale)
                    clip = float(recovery["clip_max_norm"])
                    if clip > 0:
                        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    optimizer_steps += 1
                progress.finish_epoch(detail=f"optimizer_step={optimizer_steps}")
                epoch_payload = dict(payload)
                epoch_payload.update({"stage": files.recovered_stage, "recovery_state": "recovered",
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
                                      }})
                epoch_path = output / files.epoch_pattern.format(k=epoch + 1)
                save_stage1_checkpoint(str(epoch_path), student, epoch_payload)
                report(output, "stage1_recovery", epoch=epoch + 1, epochs=epochs,
                       optimizer_steps=optimizer_steps, checkpoint=str(epoch_path))
    finally:
        hook.remove()
    final_path = output / files.recovered
    save_stage1_checkpoint(str(final_path), student, epoch_payload)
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
    result = measure_ap(model, args, data, len(data), device, output, "stage1_recovered")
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
        result = measure_ap(model, args, data, len(data), device, output,
                            f"stage1_recovered_epoch_{epoch}")
        baseline_ap = baseline["metrics"]["AP"]
        epoch_ap = result["metrics"]["AP"]
        drop = None if baseline_ap is None or epoch_ap is None else baseline_ap - epoch_ap
        record = {
            "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
            "stage1_checkpoint": str(checkpoint.resolve()),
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
        del model
    summary = {"baseline_ap": baseline["metrics"]["AP"], "epochs": rows}
    write_json(output / files.ap_epochs_summary, summary)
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
        report(output, "stage1_complete_without_dense_checkpoint",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", help="Action or, for JSON action mode, a config file path")
    parser.add_argument("config_positional", nargs="?", help="Config path after an explicit action")
    parser.add_argument("--config", type=Path, help="Unified Stage 1 JSON config")
    parser.add_argument("--round-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--round-output", type=Path, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    actions = {"profile-lut", "feasibility", "prune", "densify", "evaluate-before",
               "distill", "evaluate-after", "evaluate-epochs", "run-all"}
    is_worker = cli.command == "__lut-worker"
    if is_worker:
        config_path = cli.config
        if config_path is None:
            parser.error("LUT worker requires --config")
        if cli.round_index is None or cli.round_output is None:
            parser.error("LUT worker requires round index and output path")
        config = read_json(config_path)
        _validate_config(config, "__lut-worker")
        _profile_lut_worker(config, cli.round_index, cli.round_output)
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
        else:
            run_all(config, config_path)
        if output is not None:
            report(output, "completed", action=action)
    except Exception as error:
        if output is not None:
            report(output, "failed", action=action, error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
