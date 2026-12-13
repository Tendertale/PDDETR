"""Core v2 Encoder pruning stages: LUT profiling, budget planning, Stage 1 MLP & Stage 2 QK/V."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.backbone.encoder_attention_budget import (
    AttentionWidthLatencyLUT,
    NormalizedMultiBatchAttentionLUT,
    allocate_latency_constrained,
    attention_mac_reduction_estimate,
    attention_unit_costs,
    option_sensitivity,
    uniform_allocation,
)
from rfdetr.models.backbone.encoder_budget_allocator import (
    MultiBatchLUT,
    plan_pipeline_budget,
    rebudget_stage2,
)
from rfdetr.models.backbone.encoder_compensation import (
    refit_attention_output_sequential,
    refit_mlp_fc2_sequential,
)
from rfdetr.models.backbone.encoder_feasibility import mac_reduction_estimate
from rfdetr.models.backbone.encoder_iterative import (
    MLPWidthLatencyLUT,
    Stage1Budget,
    Stage1PruningController,
    WindowScoreEMA,
)
from rfdetr.models.backbone.encoder_pruning import (
    build_stage1_dense_model,
    build_stage2_dense_model,
    count_encoder_parameters,
    load_stage1_checkpoint,
    load_stage2_checkpoint,
    prune_encoder,
    save_stage1_checkpoint,
    validate_stage1_dense_structure,
    validate_stage2_dense_structure,
)
from rfdetr.models.backbone.encoder_recovery import (
    RIDGE_CHECKPOINT,
    STAGE1_FILES,
    STAGE2_FILES,
    coco_dataset,
    compensation_batches,
    configure_runtime,
    detector_loss,
    device_name,
    encoder_optimizer,
    feature_capture,
    feature_loss,
    features,
    load_dense_model,
    load_source,
    move_target,
    read_json,
    sync,
    train_loader,
    v2_batches,
    write_record,
)
from rfdetr.models.backbone.encoder_scores import (
    nvit_mlp_channel_scores,
    snp_qk_scores_layers,
    snp_value_residual_scores,
    snp_value_scores,
    taylor_attention_unit_scores,
)
from rfdetr.models.detector_loading import pruning_model_family, source_detector_config
from rfdetr.util.encoder_experiments import write_json


def _mlp_widths(backbone: torch.nn.Module) -> list[int]:
    return [int(layer.mlp.fc1.out_features) for layer in backbone.encoder.layer]


def _dense_plan(payload: Mapping[str, Any]) -> dict[int, dict[str, list[int]]]:
    return {int(block): {"mlp": [int(i) for i in spec["mlp"]]} for block, spec in payload["dense_plan"].items()}


def _stage1_ref(config: Mapping[str, Any]) -> str:
    return str(Path(config["stage1_checkpoint"]).resolve())


def load_stage1_start(config: Mapping[str, Any], device: torch.device):
    path = Path(config["stage1_checkpoint"])
    if path.resolve() == Path(config["model_checkpoint"]).resolve():
        model, backbone, args, _ = load_source(config, device)
        p0 = count_encoder_parameters(backbone)
        cap = float(config["budget"]["param_reduction_cap"])
        payload = {
            "stage": "source_direct",
            "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
            "source_model_config": source_detector_config(config, device),
            "dense_plan": {str(i): {"mlp": list(range(int(l.mlp.fc1.out_features)))}
                           for i, l in enumerate(backbone.encoder.layer)},
            "B_remaining": int(p0 * cap),
            "recovery_epochs_completed": 0,
        }
    else:
        model, backbone, args, payload = load_dense_model(config, path, device, loader=load_stage1_checkpoint)
    return model, backbone, args, payload, int(payload["B_remaining"]), _mlp_widths(backbone)


# --------------------------------------------------------------------------- LUT profiling
def _lut_context(config: Mapping[str, Any], device: torch.device, batch: int,
                 mlp_widths: Sequence[int] | None = None) -> dict[str, Any]:
    rt = config["runtime"]
    res = int(config["model"]["resolution"])
    ctx = {
        "device": rt["device"], "device_name": device_name(device),
        "input_shape": [int(batch), 3, res, res], "batch_size": int(batch),
        "precision": rt["precision"], "allow_tf32": rt["allow_tf32"],
        "cudnn_benchmark": rt["cudnn_benchmark"],
        "execution": str(config.get("latency_context", {}).get("execution", "eager")),
        "scope": "encoder_forward", "statistic": "mean",
    }
    if mlp_widths is not None:
        ctx["structure_fingerprint"] = ",".join(str(int(w)) for w in mlp_widths)
    return ctx


@torch.no_grad()
def time_lut_point(candidate: torch.nn.Module, tensor: torch.Tensor, profile: Mapping[str, Any]) -> dict[str, Any]:
    device = tensor.device
    candidate.to(device).eval()
    for _ in range(int(profile["warmup_per_point"])):
        candidate(tensor)
    samples = []
    for _ in range(int(profile["measurements_per_point"])):
        sync(device)
        t0 = time.perf_counter()
        candidate(tensor)
        sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {"samples_ms": samples, "mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples)}


def aggregate_lut(payloads: Sequence[Mapping[str, Any]], profile: Mapping[str, Any], attention: bool) -> dict[str, Any]:
    context = payloads[0]["context"]
    fields = ("block", "kind", "width") if attention else ("block", "width")
    original = int(profile["width_start"])
    widths = range(original, int(profile["width_end"]) - 1, -int(profile["width_step"]))
    prefixes = ([(i, k) for i in range(12) for k in ("qk", "v")] if attention else [(i,) for i in range(12)])
    points = {(*prefix, w): [] for prefix in prefixes for w in widths}
    baselines = []
    for payload in payloads:
        for row in payload["entries"]:
            if row.get("baseline"):
                baselines.append(row)
                continue
            points[tuple(row[f] for f in fields)].append(row)

    def stats(rows):
        samples = [float(t) for r in rows for t in r["samples_ms"]]
        return {"mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples),
                "samples_ms": samples, "process_mean_ms": [float(r["mean_ms"]) for r in rows]}

    entries, noise = [], {}
    for key, rows in sorted(points.items()):
        row = {**dict(zip(fields, key)), **stats(rows),
               "process_p50_ms": [float(r["p50_ms"]) for r in rows],
               "measurement_count": sum(len(r["samples_ms"]) for r in rows)}
        entries.append(row)
        if key[-1] == original:
            means = row["process_mean_ms"]
            noise[":".join(map(str, key[:-1]))] = {
                "process_mean_std_ms": statistics.stdev(means) if len(means) > 1 else 0.0,
                "process_mean_range_ms": max(means) - min(means),
            }
    result = {"format_version": 1, "context": context, "entries": entries,
              "noise_floor_at_original_width": noise,
              "aggregation": "mean and P50 over saved samples from independent processes",
              "evidence_type": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT"}
    if attention:
        result["baseline"] = stats(baselines)
    return result


@torch.no_grad()
def profile_lut_worker(config: Mapping[str, Any], round_index: int, output_path: Path,
                       batch_size: int, *, attention: bool = False) -> None:
    device, _ = configure_runtime(config)
    if attention:
        profile = config["lut_profile_attention"]
        _, base_bb, _, _, _, mlp_widths = load_stage1_start(config, device)
        heads = int(base_bb.encoder.layer[0].attention.attention.num_attention_heads)
        context = _lut_context(config, device, batch_size, mlp_widths)
        widths = list(range(int(profile["width_start"]), int(profile["width_end"]) - 1, -int(profile["width_step"])))
        points = [(b, k, w) for b in range(len(base_bb.encoder.layer)) for k in ("qk", "v") for w in widths]
    else:
        profile = config["lut_profile"]
        _, base_bb, _, _ = load_source(config, device)
        context = _lut_context(config, device, batch_size)
        widths = list(range(int(profile["width_start"]), int(profile["width_end"]) - 1, -int(profile["width_step"])))
        points = [(b, w) for b in range(len(base_bb.encoder.layer)) for w in widths]
    base_bb.cpu().eval()
    seed = int(profile["seed"]) + round_index
    random.Random(seed).shuffle(points)
    tensor = torch.randn(context["input_shape"], generator=torch.Generator().manual_seed(seed),
                         dtype=torch.float32).to(device)
    baselines_at = {0, len(points) // 2, len(points)} if attention else set()
    rows = []
    for idx in range(len(points) + 1):
        if idx in baselines_at:
            rows.append({"baseline": True, **time_lut_point(copy.deepcopy(base_bb), tensor, profile)})
        if idx == len(points):
            break
        candidate = copy.deepcopy(base_bb)
        if attention:
            b, k, w = points[idx]
            prune_encoder(candidate, {b: {k: [list(range(w))] * heads}})
            rows.append({"block": b, "kind": k, "width": w, **time_lut_point(candidate, tensor, profile)})
        else:
            b, w = points[idx]
            prune_encoder(candidate, {b: {"mlp": list(range(w))}})
            rows.append({"block": b, "width": w, **time_lut_point(candidate, tensor, profile)})
        del candidate
    write_json(output_path, {"round": round_index + 1, "seed": seed, "context": context, "entries": rows})


def profile_batches(config: Mapping[str, Any], config_path: Path, entry_script: str | Path, *, attention: bool) -> Path:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    profile = config["lut_profile_attention"] if attention else config["lut_profile"]
    template = config["attention_lut_path"] if attention else config["latency_lut_path"]
    prefix, worker = ("attn_lut", "__attn-lut-worker") if attention else ("lut", "__lut-worker")
    target = output
    for batch in v2_batches(config):
        target = Path(str(template).format(batch=batch))
        if target.is_file():
            continue
        paths = []
        for idx in range(int(profile["rounds"])):
            rpath = output / f"{prefix}_round_b{batch}_{idx + 1}.json"
            cmd = [sys.executable, str(Path(entry_script).resolve()), worker,
                   "--config", str(config_path.resolve()), "--round-index", str(idx),
                   "--round-output", str(rpath), "--batch-size", str(batch)]
            subprocess.run(cmd, check=True)
            paths.append(rpath)
        result = aggregate_lut([read_json(p) for p in paths], profile, attention)
        result["round_files"] = [str(p.resolve()) for p in paths]
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, result)
    return target


def load_multi_lut(config: Mapping[str, Any], device: torch.device, external_lut: bool = False) -> MultiBatchLUT:
    luts = {}
    for batch in v2_batches(config):
        lut = MLPWidthLatencyLUT.load(Path(str(config["latency_lut_path"]).format(batch=batch)))
        if not external_lut:
            lut.validate_context(_lut_context(config, device, batch), device_name(device))
        luts[batch] = lut
    return MultiBatchLUT(luts)


def attention_luts(config: Mapping[str, Any], device: torch.device, mlp_widths: Sequence[int]) -> dict[int, AttentionWidthLatencyLUT]:
    ext = bool(config["allocation"].get("external_lut", False))
    luts = {}
    for batch in v2_batches(config):
        lut = AttentionWidthLatencyLUT.load(Path(str(config["attention_lut_path"]).format(batch=batch)))
        if not ext:
            lut.validate_context(_lut_context(config, device, batch, mlp_widths), device_name(device))
        luts[batch] = lut
    return luts


# --------------------------------------------------------------------------- Budget & Stage 1
def plan_budget(config: Mapping[str, Any]) -> dict[str, Any]:
    device, _ = configure_runtime(config)
    budget, pruning = config["budget"], config["pruning"]
    ext = bool(budget.get("external_lut") or pruning.get("external_lut"))
    mlut = load_multi_lut(config, device, external_lut=ext)
    attn = {b: AttentionWidthLatencyLUT.load(Path(str(config["attention_plan_lut_path"]).format(batch=b))) for b in mlut.batches}
    lut = MultiBatchLUT(mlut.mlp, attn)
    _, bb, _, _ = load_source(config, device)
    heads = int(bb.encoder.layer[0].attention.attention.num_attention_heads)
    plan = plan_pipeline_budget(
        lut, float(budget["target_latency_ratio"]), float(budget["param_reduction_cap"]),
        count_encoder_parameters(bb), 2 * int(bb.config.hidden_size) + 1,
        attention_unit_costs(bb), heads,
        int(pruning["min_mlp_width"]), int(pruning["granularity_mlp"]),
        int(budget["attn_min_width"]), int(budget["attn_step"]),
    )
    res = int(config["model"]["resolution"])
    w = plan["reference_widths"]
    mlp_m = mac_reduction_estimate(bb, (res, res), w["mlp"])
    attn_m = attention_mac_reduction_estimate(bb, (res, res), w["qk"], w["v"])
    plan["mac_reduction_est"] = {"mlp": mlp_m["mac_reduction_ratio"], "attention": attn_m["mac_reduction_ratio"],
                                 "total": mlp_m["mac_reduction_ratio"] + attn_m["mac_reduction_ratio"]}
    plan["param_reduction_est"] = (plan["stage1_quota"]["param_cap"] + plan["floor_plan"]["parameters"]["attn"]) / plan["encoder_parameters"]
    target = Path(config["pipeline_budget_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, plan)
    if not plan["feasible"] and budget.get("allow_infeasible_target") is not True:
        raise ValueError(f"Target {budget['target_latency_ratio']} below floor {plan['floor_plan']['max_ratio']:.4f}")
    return plan


def prune_stage1(config: Mapping[str, Any]) -> Path:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _ = configure_runtime(config)
    pipeline_plan = read_json(config["pipeline_budget_path"])
    quota = {int(b): float(r) for b, r in pipeline_plan["stage1_quota"]["latency_ratio_b"].items()}
    ext = bool(config.get("budget", {}).get("external_lut") or config.get("pruning", {}).get("external_lut"))
    lut = load_multi_lut(config, device, external_lut=ext)
    primary_batch = max(lut.batches)
    baseline_ms = lut.t0[primary_batch]
    target_ratio = min(1.0, max(quota.values()))

    settings, pruning = config["stage1_training"], config["pruning"]
    teacher, teacher_bb, args, _ = load_source(config, device)
    student, student_bb, _, _ = load_source(config, device)
    teacher.eval().requires_grad_(False)
    optimizer = encoder_optimizer(student, args, settings)
    criterion, _ = build_criterion_and_postprocessors(args)
    loader, _, _ = train_loader(config, int(settings["max_data_epochs"]), 1, batch_size=int(settings["batch_size"]))
    max_steps = int(settings["max_optimizer_steps"])
    widths = _mlp_widths(student_bb)
    p0 = count_encoder_parameters(student_bb)
    budget = Stage1Budget(p0, float(config["budget"]["param_reduction_cap"]), 0.0, 0,
                          stage1_cap=int(pipeline_plan["stage1_quota"]["param_cap"]))
    ema = WindowScoreEMA(widths, float(pruning["score_ema_decay"]), device)
    controller = Stage1PruningController(
        student_bb, ema, budget,
        min_width=int(pruning["min_mlp_width"]), granularity=int(pruning["granularity_mlp"]),
        target_latency_ratio=target_ratio, max_rounds=int(pruning["max_prune_rounds"]),
    )
    capture, hook = feature_capture(student_bb)
    lam_feat = float(settings["lambda_feature_prune"])
    fg_weight = float(config["teacher"].get("fg_weight", 0.0))
    feat_eps = float(config["teacher"].get("feature_eps", 1e-6))

    ratios_b = lut.ratios(widths)
    stop_state = controller.stop_state_v2(ratios_b, quota, 0, max_steps)
    steps = window = 0
    trainable = [p for p in student.parameters() if p.requires_grad]
    clip = float(settings["clip_max_norm"])

    def finish_window(cand_f, round_f) -> bool:
        nonlocal window, stop_state, ratios_b
        window += 1
        ema.finish_window()
        legal = controller.legal_groups()
        for c in legal:
            write_record(cand_f, {"score_window": window, **c})
        selected = (controller.select_latency_normalized_group(lut.mean_normalized_mlp_saving, 1e-6, groups=legal)
                    if pruning["selection"] == "latency_normalized" else (legal[0] if legal else None))
        action = None
        if selected is not None and int(pruning["max_groups_per_round"]) > 0:
            blk, ch = int(selected["block"]), selected["channels"]
            action = controller.apply_group_mask(blk, ch, optimizer)
            action["group_score"] = float(selected["score"])
            action["channel_ema_scores"] = [{"channel": i, "ema_score": v}
                                            for i, v in zip(ch, ema.ema[blk][ch].detach().tolist())]
            action["score_window"] = window
        ratios_b = lut.ratios(controller.widths)
        ratio = max(ratios_b.values())
        stop_state = controller.stop_state_v2(ratios_b, quota, steps, max_steps)
        write_record(round_f, {
            "score_window": window, "optimizer_steps": steps, "prune_round": controller.prune_rounds,
            "action": action, "active_mlp_widths": controller.widths,
            "predicted_latency_ratio": ratio, "predicted_latency_ratio_b": {str(b): r for b, r in ratios_b.items()},
            "budget": controller.snapshot(), "stop_state": stop_state,
        })
        return stop_state is not None

    training = settings.get("student_mode", "eval") == "train"
    student.train(training)
    criterion.train(training)
    try:
        with ((output / "stage1_training_losses.jsonl").open("w", encoding="utf-8") as loss_f,
              (output / "stage1_candidate_scores.jsonl").open("w", encoding="utf-8") as cand_f,
              (output / "stage1_prune_rounds.jsonl").open("w", encoding="utf-8") as round_f):
            if stop_state is None:
                for epoch in range(int(settings["max_data_epochs"])):
                    for image, targets in loader:
                        if steps >= max_steps:
                            break
                        image = image.to(device, non_blocking=True)
                        targets = [move_target(t, device) for t in targets]
                        with torch.no_grad():
                            t_feats = features(teacher_bb(image))
                        optimizer.zero_grad(set_to_none=True)
                        outputs = student(image, targets)
                        det = detector_loss(criterion, outputs, targets)
                        feat, feat_plain = feature_loss(capture.pop("features"), t_feats, feat_eps, target=targets, fg_weight=fg_weight)
                        loss = det + lam_feat * feat
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite Stage 1 pruning loss")
                        loss.backward()
                        ema.accumulate([nvit_mlp_channel_scores(l) for l in student_bb.encoder.layer])
                        controller.mask_mlp_gradients()
                        if clip > 0:
                            torch.nn.utils.clip_grad_norm_(trainable, clip)
                        optimizer.step()
                        controller.enforce_mlp_masks(optimizer)
                        steps += 1
                        write_record(loss_f, {
                            "epoch": epoch + 1, "optimizer_step": steps,
                            "detection_loss": float(det.detach().cpu()),
                            "feature_loss": float(feat.detach().cpu()),
                            "feature_loss_plain": float(feat_plain.detach().cpu()),
                            "total_loss": float(loss.detach().cpu()),
                        })
                        if ema.steps >= int(pruning["score_window_steps"]) and finish_window(cand_f, round_f):
                            break
                    if stop_state is not None:
                        break
                    if ema.steps and finish_window(cand_f, round_f):
                        break
            if stop_state is None:
                stop_state = controller.stop_state_v2(ratios_b, quota, steps, max_steps)
    finally:
        hook.remove()

    snap = controller.snapshot()
    ratio = max(ratios_b.values())
    metadata = {
        "stage": "stage1_masked",
        "source_model_family": pruning_model_family(config),
        "source_checkpoint_path": str(Path(config["model_checkpoint"]).resolve()),
        "source_model_config": source_detector_config(config, device),
        "target_resolution": int(config["model"]["resolution"]),
        "stop_state": stop_state,
        "optimizer_steps": steps,
        "prune_rounds": controller.prune_rounds,
        "per_layer_dense_width": controller.widths,
        "dense_plan": {str(k): v for k, v in controller.dense_plan().items()},
        "P0": p0, "P1_est": snap["P_active_est"], "D_M_est": snap["B_stage1_used"],
        "B_total": snap["B_total"], "B_stage1_cap": snap["B_stage1_cap"],
        "B_remaining": snap["B_total"] - snap["B_stage1_used"],
        "predicted_latency_mean_ms": ratio * baseline_ms, "predicted_latency_ratio": ratio,
        "pipeline_v2": {"predicted_latency_ratio_b": {str(b): r for b, r in ratios_b.items()},
                        "stage1_quota_ratio_b": {str(b): r for b, r in quota.items()},
                        "pipeline_budget_path": str(Path(config["pipeline_budget_path"]).resolve())},
    }
    save_stage1_checkpoint(str(output / "stage1_masked.pth"), student, metadata)
    write_json(output / "stage1_training_summary.json", metadata)
    print(f"[stage1/prune] stop={stop_state} steps={steps} rounds={controller.prune_rounds}", flush=True)
    return densify_stage1(config, device=device)


def densify_stage1(config: Mapping[str, Any], device: torch.device | None = None) -> Path:
    if device is None:
        device, _ = configure_runtime(config)
    output = Path(config["output_dir"])
    payload = torch.load(output / "stage1_masked.pth", map_location="cpu", weights_only=False)
    plan = _dense_plan(payload)
    dense, _, _, _ = load_source(config, device)
    dense.load_state_dict(payload["full_detector_state_dict"], strict=True)
    ledger = build_stage1_dense_model(dense, plan)
    dense_bb = dense.backbone[0].encoder.encoder
    p0, p1 = int(payload["P0"]), count_encoder_parameters(dense_bb)
    meta = {k: v for k, v in payload.items() if k != "full_detector_state_dict"}
    meta.update({
        "stage": "stage1_dense_unrecovered", "P1": p1, "D_M_actual": p0 - p1,
        "B_remaining": int(payload["B_total"]) - (p0 - p1),
        "per_layer_dense_width": _mlp_widths(dense_bb), "dense_ledger": ledger, "recovery_state": "unrecovered",
    })
    ckpt = output / STAGE1_FILES.dense_unrecovered
    save_stage1_checkpoint(str(ckpt), dense, meta)
    reloaded, _ = load_stage1_checkpoint(str(ckpt), load_source(config, device)[0], device)
    structure = validate_stage1_dense_structure(load_source(config, device)[0], reloaded, plan)
    write_json(output / "stage1_dense_reload.json", {"checkpoint": str(ckpt.resolve()), "strict_load": True, "structure": structure})
    return ckpt


def compensate_stage1(config: Mapping[str, Any]) -> dict[str, Any]:
    output = Path(config["output_dir"])
    rec_path, ls_path = output / "stage1_compensation.json", output / RIDGE_CHECKPOINT
    if ls_path.is_file() and rec_path.is_file() and read_json(rec_path).get("recovery_start") == ls_path.name:
        return read_json(rec_path)
    device, _ = configure_runtime(config)
    student, student_bb, _, payload = load_dense_model(config, output / STAGE1_FILES.dense_unrecovered, device)
    _, source_bb, _, _ = load_source(config, device)
    comp = config["compensation"]
    calib, holdout = compensation_batches(config, comp)
    rows = refit_mlp_fc2_sequential(
        student_bb, source_bb, calib, holdout, [float(v) for v in comp["lam_rel_grid"]], device,
        log=lambda line: print(line, flush=True),
    )
    ls_payload = {k: v for k, v in payload.items() if k not in {"full_detector_state_dict", "optimizer_state", "scheduler_state", "rng_state"}}
    ls_payload["compensation"] = {"mode": "ridge_local_sequential", "layers": rows,
                                  "calib_images": int(comp["calib_images"]), "holdout_images": int(comp["holdout_images"])}
    save_stage1_checkpoint(str(ls_path), student, ls_payload)
    record = {"recovery_start": ls_path.name, "layers": rows, "selection": "train2017_holdout_nrmse"}
    write_json(rec_path, record)
    return record


# --------------------------------------------------------------------------- Stage 2
def _to_heads(t: torch.Tensor, heads: int, width: int) -> torch.Tensor:
    s, n, _ = t.shape
    return t.reshape(s, n, heads, width).permute(0, 2, 1, 3)


def _order(score: torch.Tensor) -> list[list[int]]:
    return [sorted(range(score.shape[1]), key=lambda c: (float(score[h, c]), c)) for h in range(score.shape[0])]


def _calibration_sums(student, student_bb, teacher_bb, criterion, data, indices, config, device):
    cal, scoring = config["calibration"], config["scoring"]
    layers = student_bb.encoder.layer
    heads = int(layers[0].attention.attention.num_attention_heads)
    qk_w, v_w = int(layers[0].attention.attention.qk_head_size), int(layers[0].attention.attention.value_head_size)
    n_layers = len(layers)
    qk_sums = [torch.zeros(heads, qk_w) for _ in range(n_layers)]
    qk_cnt = [0] * n_layers
    v_sq = [torch.zeros(heads * v_w) for _ in range(n_layers)]
    v_cnt = [0] * n_layers
    t_qk = [torch.zeros(heads, qk_w) for _ in range(n_layers)]
    t_v = [torch.zeros(heads, v_w) for _ in range(n_layers)]
    ranks_all, raw_all = [[] for _ in range(n_layers)], [[] for _ in range(n_layers)]
    capture, f_hook = feature_capture(student_bb)
    captured: dict[int, dict[str, torch.Tensor]] = {}
    hooks = []
    try:
        for blk, layer in enumerate(layers):
            attn = layer.attention.attention
            for name in ("query", "key", "value"):
                hooks.append(getattr(attn, name).register_forward_hook(
                    lambda _m, _i, out, b=blk, n=name: captured.setdefault(b, {}).__setitem__(n, out.detach())))
        student.eval()
        bs = int(cal["batch_size_activations"])
        with torch.no_grad():
            for s in range(0, len(indices), bs):
                imgs = torch.stack([data[i][0] for i in indices[s:s + bs]]).to(device)
                student_bb(imgs)
                ql, kl = [], []
                for blk, layer in enumerate(layers):
                    act = captured[blk]
                    attn = layer.attention.attention
                    ql.append(_to_heads(act["query"], heads, attn.qk_head_size))
                    kl.append(_to_heads(act["key"], heads, attn.qk_head_size))
                    v = act["value"].reshape(-1, heads * attn.value_head_size)
                    v_sq[blk] += v.square().sum(dim=0).cpu()
                    v_cnt[blk] += v.shape[0]
                scores, ranks, raw = snp_qk_scores_layers(ql, kl, mode="fast", rank_policy=scoring["qk_rank_policy"], return_raw_ranks=True)
                for blk in range(n_layers):
                    c = ql[blk].shape[0]
                    qk_sums[blk] += scores[blk].cpu() * c
                    qk_cnt[blk] += c
                    ranks_all[blk].append(ranks[blk].reshape(-1).cpu())
                    raw_all[blk].append(raw[blk].reshape(-1).cpu())
                captured.clear()
        for h in hooks:
            h.remove()
        hooks = []
        for p in student_bb.parameters():
            p.requires_grad_(True)
        feat_eps = float(config["teacher"].get("feature_eps", 1e-6))
        fg_w = float(config["teacher"].get("fg_weight", 0.0))
        lam = float(config.get("recovery", {}).get("lambda_feature_recovery", 1.0))
        for idx in indices:
            img, tgt = data[idx]
            img = img.unsqueeze(0).to(device)
            tgts = [move_target(tgt, device)]
            with torch.no_grad():
                t_feats = features(teacher_bb(img))
            student.zero_grad(set_to_none=True)
            out = student(img, tgts)
            det = detector_loss(criterion, out, tgts)
            feat, _ = feature_loss(capture.pop("features"), t_feats, feat_eps, target=tgts, fg_weight=fg_w)
            (det + lam * feat).backward()
            for blk, layer in enumerate(layers):
                terms = taylor_attention_unit_scores(layer)
                t_qk[blk] += ((terms["qk_q"] + terms["qk_k"]) / 2).square().cpu()
                t_v[blk] += ((terms["v_v"] + terms["v_o"]) / 2).square().cpu()
    finally:
        f_hook.remove()
        for h in hooks:
            h.remove()
    n = len(indices)
    return {
        "qk_scores": [qk_sums[i] / max(qk_cnt[i], 1) for i in range(n_layers)],
        "v_sq_sums": v_sq, "v_counts": v_cnt,
        "taylor_qk": [t / n for t in t_qk], "taylor_v": [t / n for t in t_v],
        "rank_values": [torch.cat(r) if r else torch.zeros(0) for r in ranks_all],
        "rank_raw_values": [torch.cat(r) if r else torch.zeros(0) for r in raw_all],
    }


def calibrate_stage2(config: Mapping[str, Any]) -> Path:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _ = configure_runtime(config)
    student, student_bb, args, start_payload, _, mlp_widths = load_stage1_start(config, device)
    teacher, teacher_bb, _, _ = load_source(config, device)
    teacher.eval().requires_grad_(False)
    student.eval().requires_grad_(False)
    criterion, _ = build_criterion_and_postprocessors(args)
    criterion.eval()
    data = coco_dataset(Path(config["coco_root"]), "train", int(config["model"]["resolution"]))
    images = int(config["calibration"]["images"])
    indices = random.Random(int(config["calibration"]["seed"])).sample(range(len(data)), images)
    image_ids = [int(data[i][1]["image_id"]) for i in indices]
    if config["calibration"].get("stability_check"):
        half = images // 2
        sa = _calibration_sums(student, student_bb, teacher_bb, criterion, data, indices[:half], config, device)
        sb = _calibration_sums(student, student_bb, teacher_bb, criterion, data, indices[half:], config, device)
        stats = {
            "qk_scores": [(a + b) / 2 for a, b in zip(sa["qk_scores"], sb["qk_scores"])],
            "v_sq_sums": [a + b for a, b in zip(sa["v_sq_sums"], sb["v_sq_sums"])],
            "v_counts": [a + b for a, b in zip(sa["v_counts"], sb["v_counts"])],
            "taylor_qk": [(a * half + b * (images - half)) / images for a, b in zip(sa["taylor_qk"], sb["taylor_qk"])],
            "taylor_v": [(a * half + b * (images - half)) / images for a, b in zip(sa["taylor_v"], sb["taylor_v"])],
            "rank_values": [torch.cat([a, b]) for a, b in zip(sa["rank_values"], sb["rank_values"])],
            "rank_raw_values": [torch.cat([a, b]) for a, b in zip(sa["rank_raw_values"], sb["rank_raw_values"])],
        }
    else:
        stats = _calibration_sums(student, student_bb, teacher_bb, criterion, data, indices, config, device)

    layer_rows = []
    for blk, layer in enumerate(student_bb.encoder.layer):
        attn = layer.attention.attention
        if config["scoring"]["v_score"] == "snp_residual":
            rms = (stats["v_sq_sums"][blk] / stats["v_counts"][blk]).sqrt().to(attn.value.weight.device)
            v_sc = snp_value_residual_scores(layer, rms)
        else:
            v_sc = snp_value_scores(attn.value.weight, attn.num_attention_heads)
        qk_sc = stats["qk_scores"][blk]
        ranks, raw = stats["rank_values"][blk].float(), stats["rank_raw_values"][blk].float()
        layer_rows.append({
            "block": blk,
            "qk_scores": qk_sc.tolist(), "v_scores": v_sc.cpu().tolist(),
            "qk_order": _order(qk_sc), "v_order": _order(v_sc.cpu()),
            "taylor_qk": stats["taylor_qk"][blk].tolist(), "taylor_v": stats["taylor_v"][blk].tolist(),
            "vbmf_rank_stats": {
                "policy": config["scoring"]["qk_rank_policy"],
                "min": float(ranks.min()) if ranks.numel() else None,
                "median": float(ranks.median()) if ranks.numel() else None,
                "max": float(ranks.max()) if ranks.numel() else None,
                "zero_rank_fallback_fraction": float((raw < 1).float().mean()) if raw.numel() else None,
            },
        })
    path = output / "stage2_scores.json"
    write_json(path, {
        "stage1_checkpoint": _stage1_ref(config),
        "stage1_recovery_epochs_completed": start_payload.get("recovery_epochs_completed"),
        "resolution": int(config["model"]["resolution"]), "mlp_widths": mlp_widths,
        "image_count": images, "image_ids": image_ids, "layers": layer_rows,
    })
    return path


def plan_from_allocation(qk_widths: Sequence[int], v_widths: Sequence[int],
                         qk_orders: Sequence[Sequence[int]], v_orders: Sequence[Sequence[int]],
                         original_width: int = 64) -> dict[int, dict[str, list[list[int]]]]:
    if not (len(qk_widths) == len(v_widths) == len(qk_orders) == len(v_orders)):
        raise ValueError("Widths and orders must be aligned per layer")
    plan: dict[int, dict[str, list[list[int]]]] = {}
    for blk, (wq, wv) in enumerate(zip(qk_widths, v_widths)):
        if not (1 <= int(wq) <= original_width and 1 <= int(wv) <= original_width):
            raise ValueError(f"Block {blk} width outside [1, {original_width}]")
        spec: dict[str, list[list[int]]] = {}
        if int(wq) != original_width:
            spec["qk"] = [sorted(int(c) for c in order[original_width - int(wq):]) for order in qk_orders[blk]]
        if int(wv) != original_width:
            spec["v"] = [sorted(int(c) for c in order[original_width - int(wv):]) for order in v_orders[blk]]
        if spec:
            plan[blk] = spec
    return plan


def allocate_stage2(config: Mapping[str, Any], *, start=None, luts=None) -> Path:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    device, _ = configure_runtime(config)
    if start is None:
        start = load_stage1_start(config, device)
    _, bb, _, start_payload, budget_params, mlp_widths = start
    alloc_cfg = config["allocation"]
    if luts is None:
        luts = attention_luts(config, device, mlp_widths)
    if alloc_cfg["budget_source"] == "direct_target":
        target_r = float(config["budget"]["target_latency_ratio"])
        rebudget = {"mode": "direct_target", "latency_baseline": "source",
                    "target_latency_ratio": target_r, "target_vs_stage1_b": {str(b): target_r for b in luts}}
    else:
        lat = read_json(alloc_cfg["x2_latency_report"])["summary"]
        meas = lambda lbl: {b: float(lat[lbl][f"encoder_forward:b{b}"]["across_rounds"]["mean_ms"]) for b in luts}
        s1_pred = start_payload.get("pipeline_v2", {}).get("predicted_latency_ratio_b")
        rebudget = rebudget_stage2(
            float(config["budget"]["target_latency_ratio"]),
            meas(alloc_cfg["source_label"]), meas(alloc_cfg["stage1_label"]),
            {int(b): float(r) for b, r in s1_pred.items()} if s1_pred else None,
        )
    scores = read_json(output / "stage2_scores.json")
    layers = scores["layers"]
    heads, original = len(layers[0]["qk_order"]), len(layers[0]["qk_order"][0])
    step, min_w = int(alloc_cfg["group_channels_per_head"]), int(alloc_cfg["min_qk_width"])
    grid = list(range(original, min_w - 1, -step))
    sens_qk = [option_sensitivity(r["qk_order"], torch.tensor(r["taylor_qk"]), grid) for r in layers]
    sens_v = [option_sensitivity(r["v_order"], torch.tensor(r["taylor_v"]), grid) for r in layers]
    unit_costs = attention_unit_costs(bb)
    couple = bool(alloc_cfg.get("couple_qk_v", False))
    targets = {int(b): float(r) for b, r in rebudget["target_vs_stage1_b"].items()}
    report_all = {
        "latency_constrained": allocate_latency_constrained(
            luts, targets, sens_qk, sens_v, budget_params, unit_costs, heads, step, min_w, original, couple_qk_v=couple,
        ),
        "uniform": uniform_allocation(
            NormalizedMultiBatchAttentionLUT(luts), len(layers), budget_params, unit_costs,
            heads, step, min_w, original, 1.0, couple_qk_v=couple,
        ),
    }
    choice = str(alloc_cfg["plan_choice"])
    chosen = report_all[choice]
    qk_orders, v_orders = [r["qk_order"] for r in layers], [r["v_order"] for r in layers]
    plans = {k: plan_from_allocation(v["qk_widths"], v["v_widths"], qk_orders, v_orders, original)
             for k, v in report_all.items()}
    res = int(config["model"]["resolution"])
    macs = {k: attention_mac_reduction_estimate(bb, (res, res), v["qk_widths"], v["v_widths"])
            for k, v in report_all.items()}
    pred_b = chosen.get("predicted_ratio_b") or {}
    pred_src = (dict(pred_b) if rebudget.get("latency_baseline") == "source"
                else {b: float(r) * float(rebudget["stage1_measured_ratio_b"][b]) for b, r in pred_b.items()})
    path = output / "stage2_allocation.json"
    write_json(path, {
        "stage1_checkpoint": _stage1_ref(config),
        "stage1_recovery_epochs_completed": start_payload.get("recovery_epochs_completed"),
        "resolution": res, "plan_choice": choice, "budget_params": budget_params,
        "B_remaining_after": budget_params - int(chosen["parameters_used"]),
        "report": report_all, "rebudget": rebudget, "allocation_status": chosen.get("status"),
        "predicted_ratio_vs_stage1_b": pred_b, "predicted_ratio_vs_source_b": pred_src,
        "stage2_plan": {str(b): s for b, s in plans[choice].items()},
        "control_plans": {n: {str(b): s for b, s in p.items()} for n, p in plans.items()},
        "mac_estimates": macs,
    })
    print(f"[stage2/allocate] status={chosen.get('status')} params={chosen['parameters_used']}/{budget_params} ratio={pred_src}", flush=True)
    return path


def densify_stage2(config: Mapping[str, Any], device: torch.device | None = None, *, start=None) -> Path:
    if device is None:
        device, _ = configure_runtime(config)
    output = Path(config["output_dir"])
    allocation = read_json(output / "stage2_allocation.json")
    stage2_plan = {int(b): s for b, s in allocation["stage2_plan"].items()}
    policy = str(config["densify"]["qk_scale_policy"])
    if start is None:
        start = load_stage1_start(config, device)
    ref, ref_bb, _, start_payload, budget_before, _ = start
    dense = copy.deepcopy(ref)
    dense_bb = dense.backbone[0].encoder.encoder
    ledger, folds = build_stage2_dense_model(dense, stage2_plan, policy)
    stage1_plan = _dense_plan(start_payload)
    structure = validate_stage2_dense_structure(ref, dense, stage1_plan, stage2_plan)

    comp_rows = None
    o_proj = config["densify"].get("o_proj_ls") or {}
    if o_proj.get("enabled"):
        calib, holdout = compensation_batches(config, o_proj)
        comp_rows = refit_attention_output_sequential(
            dense_bb, ref_bb, list(stage2_plan), calib, holdout,
            [float(v) for v in o_proj["lam_rel_grid"]], device,
            log=lambda line: print(line, flush=True),
        )
    p1, p2 = count_encoder_parameters(ref_bb), count_encoder_parameters(dense_bb)
    meta = {k: v for k, v in start_payload.items() if k not in {"full_detector_state_dict", "optimizer_state", "recovery_optimizer_steps"}}
    meta.update({
        "stage": "stage2_dense_unrecovered",
        "source_model_family": pruning_model_family(config),
        "stage1_dense_plan": {str(k): v for k, v in stage1_plan.items()},
        "stage1_checkpoint_path": _stage1_ref(config),
        "stage2_plan": {str(b): s for b, s in stage2_plan.items()},
        "qk_scale_policy": policy, "qk_scale_fold": {str(b): float(f) for b, f in folds.items()},
        "stage2_dense_ledger": ledger, "P1": p1, "P2": p2, "D_A_actual": p1 - p2,
        "B_remaining": budget_before - (p1 - p2),
        "per_layer_qk_width": structure["qk_widths"], "per_layer_v_width": structure["v_widths"],
        "target_resolution": int(config["model"]["resolution"]), "recovery_state": "unrecovered",
        "dense_structure": structure,
        "compensation": ({"mode": "attention_output_ridge_sequential", "layers": comp_rows} if comp_rows is not None else None),
    })
    ckpt = output / STAGE2_FILES.dense_unrecovered
    save_stage1_checkpoint(str(ckpt), dense, meta)
    reloaded, _ = load_stage2_checkpoint(str(ckpt), load_source(config, device)[0], device)
    validate_stage2_dense_structure(ref, reloaded, stage1_plan, stage2_plan)
    write_json(output / "stage2_dense_reload.json", {
        "checkpoint": str(ckpt.resolve()), "strict_load": True, "structure": structure, "compensation": comp_rows,
    })
    return ckpt
