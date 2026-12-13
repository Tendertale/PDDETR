"""Shared runtime, data, distillation recovery, and COCO val2017 evaluation for Encoder pruning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from rfdetr.datasets.coco import CocoDetection, make_coco_transforms_square_div_64
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.backbone.encoder_distill import gt_anchored_positive_soft_kd
from rfdetr.models.backbone.encoder_pruning import (
    compressed_encoder_stage,
    load_stage1_checkpoint,
    load_stage2_checkpoint,
    restore_compressed_encoder_checkpoint,
    save_stage1_checkpoint,
    truncate_decoder_layers,
)
from rfdetr.models.detector_loading import (
    SUPPORTED_MODEL_FAMILIES,
    build_detector,
    load_dense_detector,
    load_source_detector,
    pruning_model_family,
    validate_supported_resolution,
)
from rfdetr.util.encoder_experiments import dataset as evaluation_dataset
from rfdetr.util.encoder_experiments import measure_ap, report, write_json
from rfdetr.util.get_param_dicts import get_param_dict
from rfdetr.util.utils import ModelEma

RIDGE_CHECKPOINT = "stage1_dense_unrecovered_ls.pth"


@dataclass(frozen=True)
class StageFiles:
    dense_unrecovered: str
    recovered: str
    recovered_stage: str
    epoch_pattern: str
    epoch_ap_pattern: str
    ap_before: str
    ap_after: str
    ap_epochs_summary: str
    recovery_losses: str
    loader: Any


STAGE1_FILES = StageFiles(
    dense_unrecovered="stage1_dense_unrecovered.pth",
    recovered="stage1_dense_recovered.pth",
    recovered_stage="stage1_dense_recovered",
    epoch_pattern="stage1_recovered_epoch_{k}.pth",
    epoch_ap_pattern="ap_after_epoch_{k}.json",
    ap_before="ap_before.json",
    ap_after="ap_after.json",
    ap_epochs_summary="ap_epochs_summary.json",
    recovery_losses="stage1_recovery_losses.jsonl",
    loader=load_stage1_checkpoint,
)

STAGE2_FILES = StageFiles(
    dense_unrecovered="stage2_dense_unrecovered.pth",
    recovered="stage2_dense_recovered.pth",
    recovered_stage="stage2_dense_recovered",
    epoch_pattern="stage2_recovered_epoch_{k}.pth",
    epoch_ap_pattern="stage2_ap_after_epoch_{k}.json",
    ap_before="stage2_ap_before.json",
    ap_after="stage2_ap_after.json",
    ap_epochs_summary="stage2_ap_epochs_summary.json",
    recovery_losses="stage2_recovery_losses.jsonl",
    loader=load_stage2_checkpoint,
)


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_record(stream, payload: Mapping[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def require(mapping: Mapping[str, Any], keys: Sequence[str]) -> None:
    missing = []
    for path in keys:
        cur: Any = mapping
        for part in path.split("."):
            if not isinstance(cur, Mapping) or part not in cur or cur[part] in (None, ""):
                missing.append(path)
                break
            cur = cur[part]
    if missing:
        raise ValueError("Missing required config fields: " + ", ".join(missing))


def v2_batches(config: Mapping[str, Any]) -> list[int]:
    return [int(b) for b in config["latency_context"]["batch_sizes"]]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine() or "CPU"


def configure_runtime(config: Mapping[str, Any]) -> tuple[torch.device, int]:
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
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    return device, seed


def load_source(config: Mapping[str, Any], device: torch.device, resolution: int | None = None):
    return load_source_detector(config, device, resolution=resolution)


def load_dense_model(config: Mapping[str, Any], checkpoint_path: Path, device: torch.device,
                     require_recovery_epochs: int | None = None, loader=load_stage1_checkpoint):
    return load_dense_detector(
        config, checkpoint_path, device,
        require_recovery_epochs=require_recovery_epochs, loader=loader,
    )


def load_teacher(config: Mapping[str, Any], device: torch.device, resolution: int):
    settings = config.get("teacher", {})
    checkpoint = settings.get("checkpoint", "same_as_model_checkpoint")
    if checkpoint == "same_as_model_checkpoint":
        teacher, backbone, args, _ = load_source(config, device, resolution=resolution)
        path, stage = Path(config["model_checkpoint"]).resolve(), "source"
    else:
        path = Path(checkpoint).resolve()
        raw = torch.load(path, map_location="cpu", weights_only=False)
        stage = compressed_encoder_stage(raw)
        source = raw if isinstance(raw, Mapping) else {}
        family = settings.get("family") or source.get("source_model_family")
        source_cfg = source.get("source_model_config")
        if family is None and isinstance(source_cfg, Mapping):
            key = (source_cfg.get("resolution"), source_cfg.get("dec_layers"))
            family = {(384, 2): "rfdetr_nano", (576, 4): "rfdetr_medium"}.get(key)
        family = family or pruning_model_family(config)
        if family not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(f"Unsupported teacher model family: {family!r}")
        if stage is not None:
            teacher, args = build_detector(family, path, device)
            teacher, _ = restore_compressed_encoder_checkpoint(raw, teacher, device)
            backbone = teacher.backbone[0].encoder.encoder
        else:
            del raw, source
            teacher, backbone, args, _ = load_source(
                {"model_checkpoint": str(path), "model": {"family": family, "resolution": resolution}},
                device, resolution=resolution,
            )
            stage = "source"
    args.resolution = validate_supported_resolution(resolution, divisor=args.patch_size * args.num_windows)
    teacher.backbone[0].encoder.shape = (args.resolution, args.resolution)
    teacher.eval().requires_grad_(False)
    return teacher, backbone, int(args.num_queries), str(path), stage


def coco_dataset(root: Path, split: str, resolution: int) -> CocoDetection:
    transforms = make_coco_transforms_square_div_64(
        "train" if split == "train" else "val_speed", resolution, patch_size=16, num_windows=2,
    )
    return CocoDetection(
        root / f"{split}2017",
        root / "annotations" / f"instances_{split}2017.json",
        transforms=transforms,
    )


def _collate_batch(batch):
    return torch.stack([item[0] for item in batch]), [item[1] for item in batch]


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def train_loader(config: Mapping[str, Any], epochs: int, grad_accum_steps: int = 1,
                 batch_size: int = 1, resolution: int | None = None):
    root = Path(config["coco_root"])
    train_res = int(config["model"]["resolution"] if resolution is None else resolution)
    data = coco_dataset(root, "train", train_res)
    data_cfg = config["training_data"]
    workers = int(data_cfg.get("num_workers", 0))
    generator = torch.Generator().manual_seed(int(config.get("seed", 0)))
    loader = DataLoader(
        data,
        batch_size=int(batch_size),
        shuffle=bool(data_cfg.get("shuffle", True)),
        num_workers=workers,
        collate_fn=_collate_batch,
        drop_last=False,
        worker_init_fn=_seed_worker,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    return loader, data, math.ceil(len(loader) / grad_accum_steps) * epochs


def image_batches(data: Any, indices: Sequence[int], batch_size: int):
    def generate():
        for start in range(0, len(indices), batch_size):
            yield torch.stack([data[i][0] for i in indices[start:start + batch_size]])
    return generate


def compensation_batches(config: Mapping[str, Any], comp: Mapping[str, Any]):
    train = evaluation_dataset(Path(config["coco_root"]), "train", int(config["model"]["resolution"]))
    size, batch = int(comp["calib_images"]), int(comp["batch_size"])
    indices = random.Random(int(comp["seed"])).sample(range(len(train)), size + int(comp["holdout_images"]))
    return image_batches(train, indices[:size], batch), image_batches(train, indices[size:], batch)


def move_target(target: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in target.items()}


def features(output: Any) -> tuple[torch.Tensor, ...]:
    values = output.feature_maps if hasattr(output, "feature_maps") else (output[0] if isinstance(output, tuple) else None)
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise ValueError("Encoder must return exactly four feature maps")
    return tuple(values)


def feature_capture(encoder: torch.nn.Module) -> tuple[dict[str, Any], Any]:
    captured: dict[str, Any] = {}
    return captured, encoder.register_forward_hook(lambda _m, _i, out: captured.__setitem__("features", features(out)))


def _decoder_hs_capture(detector: torch.nn.Module, *, detach: bool = False):
    captured: dict[str, torch.Tensor] = {}

    def capture(_module, inputs):
        hs_last = inputs[0][-1]
        captured["hs_last"] = hs_last.detach() if detach else hs_last

    return captured, detector.class_embed.register_forward_pre_hook(capture)


def _foreground_map(height: int, width: int, boxes: torch.Tensor | None,
                    fg_weight: float, device: torch.device) -> torch.Tensor:
    weights = torch.ones((height, width), device=device, dtype=torch.float32)
    if boxes is None or boxes.numel() == 0:
        return weights
    for cx, cy, bw, bh in boxes.detach().float().cpu().tolist():
        x0 = min(width - 1, max(0, math.floor((cx - bw / 2) * width)))
        x1 = min(width, max(x0 + 1, math.ceil((cx + bw / 2) * width)))
        y0 = min(height - 1, max(0, math.floor((cy - bh / 2) * height)))
        y1 = min(height, max(y0 + 1, math.ceil((cy + bh / 2) * height)))
        cells = (y1 - y0) * (x1 - x0)
        if cells > 0:
            weights[y0:y1, x0:x1] += float(fg_weight) / cells
    return weights


def foreground_weights(shape_hw: tuple[int, int],
                       target: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
                       fg_weight: float, device: torch.device) -> torch.Tensor:
    height, width = shape_hw
    if target is None:
        return torch.ones((height, width), device=device, dtype=torch.float32)
    if isinstance(target, Mapping):
        return _foreground_map(height, width, target.get("boxes"), fg_weight, device)
    return torch.stack([_foreground_map(height, width, item.get("boxes"), fg_weight, device) for item in target])


def feature_loss(student: Sequence[torch.Tensor], teacher: Sequence[torch.Tensor],
                 epsilon: float,
                 target: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
                 fg_weight: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    losses, plain_losses = [], []
    for s_val, t_val in zip(student, teacher):
        t_val, s_val = t_val.detach().float(), s_val.float()
        if t_val.shape[-2:] != s_val.shape[-2:]:
            t_val = torch.nn.functional.interpolate(
                t_val, size=s_val.shape[-2:], mode="bilinear", align_corners=False, antialias=True,
            )
        plain = (s_val - t_val).square().mean() / (t_val.square().mean() + epsilon)
        plain_losses.append(plain)
        if fg_weight > 0 and target is not None:
            w = foreground_weights((t_val.shape[-2], t_val.shape[-1]), target, fg_weight, t_val.device)
            if w.ndim == t_val.ndim - 1:
                w = w.unsqueeze(1)
            elif w.ndim < t_val.ndim - 1:
                w = w.reshape(*([1] * (t_val.ndim - 2)), *w.shape)
            losses.append((w * (s_val - t_val).square()).sum() / ((w * t_val.square()).sum() + epsilon))
        else:
            losses.append(plain)
    return torch.stack(losses).mean(), torch.stack(plain_losses).mean()


def detector_loss(criterion: torch.nn.Module, outputs: Any, targets: list[dict[str, Any]]) -> torch.Tensor:
    loss_dict = criterion(outputs, targets)
    return sum(v * criterion.weight_dict[k] for k, v in loss_dict.items() if k in criterion.weight_dict)


def encoder_optimizer(model: torch.nn.Module, args: Any, settings: Mapping[str, Any],
                      trainable_scope: str = "encoder_only",
                      lr_decoder: float | None = None) -> torch.optim.Optimizer:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.backbone[0].encoder.encoder.parameters():
        p.requires_grad_(True)
    args.lr_encoder = args.lr = float(settings["lr_encoder"])
    args.lr_vit_layer_decay = float(settings["layer_decay"])
    args.lr_component_decay = float(settings["component_decay"])
    args.weight_decay = float(settings["weight_decay"])
    groups = [g for g in get_param_dict(args, model) if g["params"].requires_grad]
    seen = {id(p) for g in groups for p in ([g["params"]] if isinstance(g["params"], torch.Tensor) else g["params"])}

    def add_group(params_iter, lr_val: float) -> None:
        selected = []
        for p in params_iter:
            p.requires_grad_(True)
            if id(p) not in seen:
                seen.add(id(p))
                selected.append(p)
        if selected:
            groups.append({"params": selected, "lr": float(lr_val)})

    if trainable_scope == "encoder_decoder":
        add_group(model.transformer.parameters(), float(lr_decoder))
    elif trainable_scope == "full":
        add_group(model.backbone[0].projector.parameters(), float(settings.get("lr_projector") or lr_decoder))
        add_group(model.transformer.parameters(), float(lr_decoder))
        add_group(model.parameters(), float(settings.get("lr_heads") or lr_decoder))
    return torch.optim.AdamW(
        groups, lr=float(settings["lr_encoder"]), weight_decay=float(settings["weight_decay"]),
        betas=tuple(float(v) for v in settings.get("betas", [0.9, 0.999])),
        eps=float(settings.get("eps", 1e-8)), amsgrad=bool(settings.get("amsgrad", False)),
    )


def _scale_targets(targets: list[dict[str, Any]], teacher_res: int, student_res: int) -> list[dict[str, Any]]:
    if teacher_res == student_res:
        return targets
    area_scale = (float(student_res) / float(teacher_res)) ** 2
    out = []
    for t in targets:
        u = dict(t)
        if "size" in u and torch.is_tensor(u["size"]):
            u["size"] = torch.as_tensor([int(student_res), int(student_res)], dtype=u["size"].dtype, device=u["size"].device)
        if "area" in u and torch.is_tensor(u["area"]):
            u["area"] = u["area"] * area_scale
        out.append(u)
    return out


def _restore_loader_order(loader: DataLoader, completed_epochs: int, saved_state: torch.Tensor | None) -> None:
    gen = loader.generator
    if saved_state is not None:
        gen.set_state(saved_state)
    else:
        for epoch in range(completed_epochs):
            if epoch == 0 or not loader.persistent_workers:
                torch.empty((), dtype=torch.int64).random_(generator=gen)
            for _ in loader.batch_sampler:
                pass
    if loader.persistent_workers:
        loader.generator = torch.Generator().set_state(gen.get_state())


def distill_recovery(config: Mapping[str, Any], files: StageFiles = STAGE1_FILES) -> Path:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _seed = configure_runtime(config)
    recovery = config["recovery"]
    resume_epoch = int(recovery.get("resume_from_epoch") or 0)
    init_ckpt = recovery.get("init_checkpoint")
    if resume_epoch:
        start_path = output / files.epoch_pattern.format(k=resume_epoch)
    elif init_ckpt:
        start_path = Path(init_ckpt)
    elif files is STAGE1_FILES and config.get("compensation"):
        start_path = output / RIDGE_CHECKPOINT
    else:
        start_path = output / files.dense_unrecovered

    student, student_bb, args, payload = load_dense_model(
        config, start_path, device, require_recovery_epochs=resume_epoch or None, loader=files.loader,
    )
    if init_ckpt and not resume_epoch:
        payload["target_resolution"] = int(config["model"]["resolution"])
    if config["model"].get("decoder_layers") is not None:
        dec_layers = truncate_decoder_layers(student, int(config["model"]["decoder_layers"]))
        args.dec_layers = dec_layers
        payload["decoder_layers"] = dec_layers

    student_res = int(config["model"]["resolution"])
    output_kd = recovery.get("output_kd") or {}
    kd_enabled = output_kd.get("enabled") is True
    kd_mode = output_kd.get("mode", "legacy_pseudo")
    positive_kd = kd_enabled and kd_mode == "gt_anchored_pos_soft"
    kd_weight = float(output_kd.get("weight", 1.0 if positive_kd else 0.0))
    kd_threshold = float(output_kd.get("score_threshold", 0.3))
    kd_max_pseudo = int(output_kd.get("max_pseudo", 100))
    kd_min_box_area = float(output_kd.get("min_box_area", 0.0))
    lambda_feature = float(recovery["lambda_feature_recovery"])
    teacher_cfg = config.get("teacher", {})

    teacher = teacher_bb = None
    teacher_res, teacher_path, teacher_stage = student_res, None, "none"
    if lambda_feature > 0.0 or kd_enabled:
        teacher_res = validate_supported_resolution(teacher_cfg.get("resolution") or student_res)
        teacher, teacher_bb, num_queries, teacher_path, teacher_stage = load_teacher(config, device, teacher_res)

    ema_cfg = recovery.get("ema") or {}
    ema = (ModelEma(student, decay=float(ema_cfg.get("decay", 0.999)),
                    tau=float(ema_cfg.get("tau", 1000.0)), device=device)
           if ema_cfg.get("enabled") is True else None)
    if resume_epoch > 0 and ema is not None:
        student.load_state_dict(payload.pop("recovery_raw_state_dict"), strict=True)
        ema.updates = int(payload["ema_updates"])
    else:
        for k in ("recovery_raw_state_dict", "ema_enabled", "ema_decay", "ema_tau", "ema_updates"):
            payload.pop(k, None)

    optimizer = encoder_optimizer(
        student, args, recovery,
        trainable_scope=str(recovery.get("trainable_scope", "encoder_only")),
        lr_decoder=recovery.get("lr_decoder"),
    )
    criterion, _ = build_criterion_and_postprocessors(args)
    epochs = int(recovery["epochs"])
    accumulation = int(recovery["grad_accum_steps"])
    loader, _, total_updates = train_loader(
        config, epochs, accumulation, batch_size=int(recovery["batch_size"]), resolution=teacher_res,
    )
    loader_gen = loader.generator
    warmup_steps = int(recovery.get("warmup_steps", 0)) + int(recovery.get("warmup_epochs", 0)) * total_updates
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_updates), eta_min=0.0)
    scheduler = (torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0 / warmup_steps, total_iters=warmup_steps), cosine],
        milestones=[warmup_steps],
    ) if warmup_steps else cosine)

    optimizer_steps = 0
    if resume_epoch > 0:
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        optimizer_steps = int(payload.get("recovery_optimizer_steps", 0))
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

    training = recovery.get("student_mode", "eval") == "train"
    student.train(training)
    criterion.train(training)
    trainable = [p for p in student.parameters() if p.requires_grad]
    clip = float(recovery["clip_max_norm"])

    def update(pending: int) -> None:
        nonlocal optimizer_steps
        if pending < accumulation:
            for p in trainable:
                if p.grad is not None:
                    p.grad.mul_(accumulation / pending)
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        if ema is not None:
            ema.update(student)
        optimizer_steps += 1

    use_features = teacher is not None and (lambda_feature > 0.0 or not positive_kd)
    feat_eps = float(teacher_cfg.get("feature_eps", 1e-6))
    fg_weight = float(teacher_cfg.get("fg_weight") or 0.0)

    with ExitStack() as hooks:
        if use_features:
            capture, hook = feature_capture(student_bb)
            hooks.callback(hook.remove)
            if kd_enabled:
                t_capture, t_hook = feature_capture(teacher_bb)
                hooks.callback(t_hook.remove)
        if positive_kd:
            s_hs, s_hs_hook = _decoder_hs_capture(student)
            hooks.callback(s_hs_hook.remove)
            t_hs, t_hs_hook = _decoder_hs_capture(teacher, detach=True)
            hooks.callback(t_hs_hook.remove)

        with (output / files.recovery_losses).open("a" if resume_epoch else "w", encoding="utf-8") as log_f:
            for epoch in range(resume_epoch, epochs):
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                for batch_idx, (image, targets) in enumerate(loader, 1):
                    t_img = image.to(device, non_blocking=True)
                    targets = [move_target(t, device) for t in targets]
                    if student_res != teacher_res:
                        s_img = torch.nn.functional.interpolate(
                            t_img, size=(student_res, student_res), mode="bilinear", align_corners=False, antialias=True,
                        )
                        s_targets = _scale_targets(targets, teacher_res, student_res)
                    else:
                        s_img, s_targets = t_img, targets

                    t_out = None
                    with torch.no_grad():
                        if kd_enabled:
                            t_out = teacher(t_img)
                            if use_features:
                                t_feats = t_capture.pop("features")
                        elif use_features:
                            t_feats = features(teacher_bb(t_img))

                    outputs = student(s_img, s_targets)
                    det = detector_loss(criterion, outputs, s_targets)
                    feat = feat_plain = det.new_zeros(())
                    loss = det
                    if use_features:
                        feat, feat_plain = feature_loss(
                            capture.pop("features"), t_feats, feat_eps, target=s_targets, fg_weight=fg_weight,
                        )
                        loss = det + lambda_feature * feat
                        del t_feats

                    pseudo = None
                    if positive_kd:
                        t_main = {k: t_out[k][:, :num_queries] for k in ("pred_logits", "pred_boxes")}
                        kd_cls, kd_hs, *_ = gt_anchored_positive_soft_kd(
                            criterion, outputs, t_main, s_targets,
                            s_hs.pop("hs_last"), t_hs.pop("hs_last")[:, :num_queries],
                            temperature=float(output_kd.get("temperature", 2.0)),
                            iou_threshold=float(output_kd.get("iou_threshold", 0.5)),
                            score_threshold=kd_threshold,
                            only_when_teacher_better=output_kd.get("only_when_teacher_better", False),
                        )
                        loss = loss + kd_weight * (
                            float(output_kd.get("cls_weight", 1.0)) * kd_cls
                            + float(output_kd.get("hs_weight", 0.5)) * kd_hs
                        )
                    elif kd_enabled:
                        logits = t_out["pred_logits"][:, :num_queries]
                        boxes_all = t_out["pred_boxes"][:, :num_queries]
                        scores, labels = logits.sigmoid().max(dim=-1)
                        pseudo_targets = []
                        for row in range(t_img.shape[0]):
                            top_s, top_i = scores[row].topk(min(kd_max_pseudo, scores.shape[1]))
                            keep = top_s > kd_threshold
                            if kd_min_box_area > 0.0:
                                tb = boxes_all[row][top_i]
                                keep = keep & ((tb[..., 2] * tb[..., 3]) >= kd_min_box_area)
                            pseudo_targets.append({
                                "labels": labels[row][top_i][keep].to(dtype=torch.long),
                                "boxes": boxes_all[row][top_i][keep],
                            })
                        pseudo = detector_loss(criterion, outputs, pseudo_targets)
                        loss = loss + kd_weight * pseudo

                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite recovery loss at epoch {epoch + 1} step {optimizer_steps}")
                    (loss / accumulation).backward()
                    pending += 1
                    row_log = {
                        "epoch": epoch + 1, "batch": batch_idx,
                        "detection_loss": float(det.detach().cpu()),
                        "feature_loss": float(feat.detach().cpu()),
                        "feature_loss_plain": float(feat_plain.detach().cpu()),
                        "total_loss": float(loss.detach().cpu()),
                    }
                    if pseudo is not None:
                        row_log["pseudo_loss"] = float(pseudo.detach().cpu())
                    write_record(log_f, row_log)
                    del outputs, det, feat, loss, pseudo, t_out
                    if pending == accumulation:
                        update(pending)
                        pending = 0
                if pending:
                    update(pending)

                epoch_payload = dict(payload)
                epoch_payload.update({
                    "stage": files.recovered_stage,
                    "recovery_state": "recovered",
                    "teacher_checkpoint_resolved": teacher_path,
                    "teacher_stage": teacher_stage,
                    "teacher_resolution": teacher_res,
                    "recovery_epochs_completed": epoch + 1,
                    "recovery_config": recovery,
                    "recovery_optimizer_steps": optimizer_steps,
                    "resumed_from_epoch": resume_epoch or None,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "rng_state": {
                        "torch": torch.get_rng_state(),
                        "cuda": (torch.cuda.get_rng_state_all() if device.type == "cuda" and torch.cuda.is_available() else None),
                        "random": random.getstate(),
                        "numpy": np.random.get_state(),
                        "loader_order": loader_gen.get_state(),
                    },
                })
                if ema is not None:
                    epoch_payload.update({
                        "ema_enabled": True, "ema_decay": float(ema.decay),
                        "ema_tau": float(ema.tau), "ema_updates": int(ema.updates),
                        "recovery_raw_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                    })
                epoch_path = output / files.epoch_pattern.format(k=epoch + 1)
                save_stage1_checkpoint(str(epoch_path), ema.module if ema is not None else student, epoch_payload)
                print(f"[{files.recovered_stage}] epoch {epoch + 1}/{epochs} steps={optimizer_steps} -> {epoch_path}", flush=True)

    final_path = output / files.recovered
    save_stage1_checkpoint(str(final_path), ema.module if ema is not None else student, epoch_payload)
    if ema is not None:
        raw_payload = {k: v for k, v in epoch_payload.items()
                       if k not in {"recovery_raw_state_dict", "ema_decay", "ema_tau", "ema_updates"}}
        raw_payload["ema_enabled"] = False
        save_stage1_checkpoint(str(output / f"{Path(files.recovered).stem}_raw.pth"), student, raw_payload)
    return final_path


def _measure_full_val(model, args, data, device: torch.device, output: Path, label: str, batch_size: int) -> dict[str, Any]:
    if len(data) != 5000:
        raise ValueError("Formal AP requires all 5,000 COCO val2017 images")
    return measure_ap(model, args, data, len(data), device, output, label, batch_size=batch_size)


def _baseline_ap(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    output = Path(config["output_dir"])
    path = output / "baseline_ap.json"
    if path.is_file():
        return read_json(path)["result"]
    model, _bb, args, _ = load_source(config, device)
    data = evaluation_dataset(Path(config["coco_root"]), "val", int(args.resolution))
    result = _measure_full_val(model, args, data, device, output, "baseline", int(config["evaluation"].get("batch_size", 16)))
    write_json(path, {"source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()), "result": result})
    return result


def evaluate_stage(config: Mapping[str, Any], files: StageFiles, which: str) -> dict[str, Any]:
    """Evaluate `before`, `ridge`, `after`, or `epochs` on complete COCO val2017."""
    device, _ = configure_runtime(config)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    baseline = _baseline_ap(config, device)
    data = evaluation_dataset(Path(config["coco_root"]), "val", int(config["model"]["resolution"]))
    bs = int(config["evaluation"].get("batch_size", 16))
    source_ap = baseline["metrics"]["AP"]

    def run_one(ckpt: Path, label: str, epoch: int | None = None) -> dict[str, Any]:
        model, _, args, payload = load_dense_model(config, ckpt, device, require_recovery_epochs=epoch, loader=files.loader)
        result = _measure_full_val(model, args, data, device, output, label, bs)
        ap = result["metrics"]["AP"]
        return {
            "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
            "checkpoint": str(ckpt.resolve()),
            "resolution": int(config["model"]["resolution"]),
            "baseline": baseline,
            "candidate_result": result,
            "ap_drop_pp": None if source_ap is None or ap is None else source_ap - ap,
            "recovery_state": "unrecovered" if epoch is None else payload.get("recovery_state"),
            "recovery_epochs_completed": None if epoch is None else payload.get("recovery_epochs_completed"),
        }

    if which in {"before", "ridge"}:
        ckpt = output / (RIDGE_CHECKPOINT if which == "ridge" else files.dense_unrecovered)
        rec = run_one(ckpt, "stage1_unrecovered_ls" if which == "ridge" else f"{files.recovered_stage}_before")
        write_json(output / ("ap_ridge.json" if which == "ridge" else files.ap_before), rec)
        return rec
    if which == "after":
        epoch = int(config["recovery"]["epochs"])
        rec = run_one(output / files.recovered, files.recovered_stage, epoch=epoch)
        write_json(output / files.ap_after, rec)
        return rec
    if which == "epochs":
        rows = []
        for ep in [int(k) for k in config["evaluation"]["epoch_checkpoints"]]:
            rec = run_one(output / files.epoch_pattern.format(k=ep), f"{files.recovered_stage}_epoch_{ep}", epoch=ep)
            write_json(output / files.epoch_ap_pattern.format(k=ep), rec)
            rows.append({"epoch": ep, "ap": rec["candidate_result"]["metrics"]["AP"], "ap_drop_pp": rec["ap_drop_pp"]})
        summary = {"baseline_ap": source_ap, "epochs": rows}
        write_json(output / files.ap_epochs_summary, summary)
        return summary
    raise ValueError(f"Unknown eval target: {which!r}")
