"""DINOv2 Small motivation, threshold calibration, recovery and COCO AP entry points.

Run with --help. No stage starts another stage or changes frozen limits.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow a direct terminal invocation without an editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rfdetr.datasets.coco_eval import CocoEvaluator
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.util.misc import nested_tensor_from_tensor_list
from rfdetr.models.backbone.encoder_motivation import (
    MAX_CANDIDATES, PARAMETER_TOLERANCE, SCORING_PROTOCOL,
    finite_budget_search, plan_from_width_counts,
    assert_small_reference, candidate_gate, parameter_accounting, percentile,
    select_candidate, validate_budget, validate_fixed_head_plan,
)
from rfdetr.models.backbone.encoder_pruning import (
    count_encoder_parameters, encoder_macs, plan_from_ledger, prune_encoder,
)
from rfdetr.util.experiment_tracking import tracked_entrypoint
from run_encoder_pruning_probe import (
    attention_scores, dataset, feature_metrics, gradient_scores, images, images_by_ids,
    load_detector, make_plan, paired_latency, report, write_json,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_id_list(path: Path) -> list[int]:
    payload = read_json(path)
    values = payload.get("image_ids") if isinstance(payload, dict) else payload
    if (not isinstance(values, list) or not values or any(type(value) is not int for value in values)
            or len(values) != len(set(values))):
        raise ValueError(f"Expected a nonempty JSON list of unique integer image IDs: {path}")
    return values


def read_feature_protocol(path: Path, evaluation_ids: list[int], resolution: int,
                          weights: Path, baseline_params: int) -> dict:
    payload = read_json(path)
    values = payload.get("limits") if isinstance(payload, dict) else None
    protocol_ids = payload.get("calibration_image_ids", payload.get("feature_image_ids")) if isinstance(payload, dict) else None
    if (not isinstance(payload, dict) or payload.get("frozen") is not True
            or not payload.get("protocol_id") or payload.get("scoring_protocol") != SCORING_PROTOCOL
            or payload.get("calibration_split") != "val2017" or protocol_ids != evaluation_ids
            or payload.get("input_resolution") != resolution or payload.get("precision") != "FP32_TF32_disabled"
            or not isinstance(values, list) or len(values) != 4
            or any(not math.isfinite(float(value)) or float(value) < 0 for value in values)):
        raise ValueError("A matching frozen fullval feature protocol is required; bare/proposed limits are not accepted")
    source_path = Path(payload.get("source_run", ""))
    source_info_path = source_path / "run_info.json"
    if not source_info_path.is_file():
        raise ValueError("Frozen feature protocol source run_info.json is unavailable on this server")
    calibration_info = read_json(source_info_path)
    if (Path(calibration_info.get("weights", "")).resolve() != weights.resolve()
            or calibration_info.get("baseline_encoder_params") != baseline_params
            or calibration_info.get("resolution") != resolution
            or calibration_info.get("precision") != "FP32_TF32_disabled"):
        raise ValueError("Frozen feature protocol model/weight/precision differs from this run")
    return {"protocol_id": payload["protocol_id"], "source_run": str(source_path.resolve()),
            "limits": [float(value) for value in values], "frozen": True}


def budget_token(ratio: float) -> str:
    return f"{ratio * 100:g}".replace(".", "p") + "pct"


def plan_width_counts(reference, plan):
    rows = []
    for layer_index, layer in enumerate(reference.encoder.layer):
        spec = plan.get(layer_index, {})
        attn = layer.attention.attention
        qk = spec.get("qk", [list(range(attn.qk_head_size)) for _ in range(attn.num_attention_heads)])
        value = spec.get("v", [list(range(attn.value_head_size)) for _ in range(attn.num_attention_heads)])
        mlp = spec.get("mlp", list(range(layer.mlp.fc1.out_features)))
        qk_counts = {attn.qk_head_size - len(row) for row in qk}
        value_counts = {attn.value_head_size - len(row) for row in value}
        if len(qk_counts) != 1 or len(value_counts) != 1:
            raise ValueError("QK and V widths must be equal across the six heads in a layer")
        rows.append({"mlp": layer.mlp.fc1.out_features - len(mlp),
                     "qk": qk_counts.pop(), "v": value_counts.pop()})
    return rows


def uniform_plan(reference, gradient, qk, value, source_plan):
    source_counts = plan_width_counts(reference, source_plan)
    balanced = [{kind: 0 for kind in ("mlp", "qk", "v")} for _ in source_counts]
    for kind in ("mlp", "qk", "v"):
        total = sum(row[kind] for row in source_counts)
        each, remainder = divmod(total, len(source_counts))
        for layer_index in range(len(source_counts)):
            balanced[layer_index][kind] = each + (layer_index < remainder)
    result = plan_from_width_counts(reference, gradient, qk, value, balanced)
    if {kind: sum(row[kind] for row in plan_width_counts(reference, result)) for kind in ("mlp", "qk", "v")} != {
            kind: sum(row[kind] for row in source_counts) for kind in ("mlp", "qk", "v")}:
        raise ValueError("Uniform control did not preserve the p050 component deletion counts")
    return result


def source_info(path):
    info = read_json(Path(path) / "run_info.json")
    if info.get("scoring_protocol") != SCORING_PROTOCOL:
        raise ValueError("Source run has a different scoring protocol")
    return info


def load_reference(info, device):
    model, backbone, args, load_info = load_detector(Path(info["weights"]), device)
    if load_info["missing"] or load_info["unexpected"]:
        raise ValueError(f"Full detector checkpoint mismatch: {load_info}")
    assert_small_reference(backbone)
    if info.get("resolution", args.resolution) != args.resolution:
        raise ValueError("Source input resolution differs from the current detector")
    if info.get("baseline_encoder_params", count_encoder_parameters(backbone)) != count_encoder_parameters(backbone):
        raise ValueError("Source reference parameter count differs")
    return model, backbone, args


def plan_pool(backbone, gradient, qk, value, target_removed):
    """Approved fixed list: one reference, six score probes, three shapes, five controls."""
    proposals = [("reference", {}, "reference")]
    layer = backbone.encoder.layer[0]
    for kind, scores, width in (("mlp", gradient[0]["mlp"], 1536),
                                ("qk", qk[0], 64), ("v", value[0], 64)):
        for high in (False, True):
            rankings = torch.argsort(scores, dim=-1, descending=high, stable=True)
            if kind == "mlp":
                dropped = int(rankings[0])
                keep = [i for i in range(width) if i != dropped]
            else:
                keep = [[i for i in range(width) if i != int(rankings[head, 0])]
                        for head in range(layer.attention.attention.num_attention_heads)]
            proposals.append((f"{kind}_{'high' if high else 'low'}", {0: {kind: keep}}, "score_probe"))
    for label, qk_width, v_width in (("qk_only_56", 56, 64), ("v_only_60", 64, 60), ("unequal_56_60", 56, 60)):
        proposals.append((label, {0: {"qk": [list(range(qk_width)) for _ in range(6)],
                                      "v": [list(range(v_width)) for _ in range(6)]}}, "shape_probe"))
    for p in (0, .25, .5, .75, 1):
        plan, _ = make_plan(backbone, gradient, qk, value, target_removed, p)
        proposals.append((f"p{round(p * 100):03d}", plan, "fixed_p_control"))
    unique, seen, aliases = [], {}, {}
    for label, plan, purpose in proposals:
        validate_fixed_head_plan(backbone, plan)
        # Use the complete plan as a key; no hash generation or verification.
        key = json.dumps(plan, sort_keys=True)
        if key in seen:
            aliases[label] = seen[key]
        else:
            seen[key] = label
            unique.append((label, plan, purpose))
    if len(unique) > MAX_CANDIDATES:
        raise ValueError("Approved maximum of 15 candidates exceeded")
    return unique, aliases


@torch.no_grad()
def reconstruction_check(reference, candidate, ledger, tensor):
    restored = copy.deepcopy(reference).eval()
    plan = plan_from_ledger(ledger)
    validate_fixed_head_plan(reference, plan)
    prune_encoder(restored, plan)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    actual, rebuilt, original = candidate(tensor)[0], restored(tensor)[0], reference(tensor)[0]
    if len(actual) != 4 or any(a.shape != r.shape or not torch.equal(a, b)
                               for a, b, r in zip(actual, rebuilt, original)):
        raise ValueError("Four-output shape or strict reconstruction differs")
    return {"status": "MATCH", "output_shapes": [list(value.shape) for value in actual]}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def full_latency(model, backbone, candidate, data, indices, postprocessor, device, warmup, pairs):
    """Decoded PIL image -> CPU predictions; labels and disk decoding are outside timing."""
    if not indices or pairs < 1 or warmup < 0:
        raise ValueError("Full latency requires images, positive pairs and nonnegative warmup")
    decoded = [data._load_image(data.ids[index]) for index in indices]

    def predict(image):
        synchronize(device)
        started = time.perf_counter()
        tensor, _ = data._transforms(image.copy(), None)
        outputs = model(tensor.unsqueeze(0).to(device))
        sizes = torch.tensor([[image.height, image.width]], device=device)
        result = postprocessor(outputs, sizes)[0]
        # The existing PostProcess top-k is kept, without a candidate-specific score filter.
        result = {key: value.detach().cpu() for key, value in result.items()}
        synchronize(device)
        return (time.perf_counter() - started) * 1000

    wrapper = model.backbone[0].encoder
    reference_times, candidate_times = [], []
    try:
        for index in range(warmup):
            image = decoded[index % len(decoded)]
            for variant in (backbone, candidate):
                wrapper.encoder = variant
                predict(image)
        for index in range(pairs):
            image = decoded[index % len(decoded)]
            order = ((candidate, candidate_times), (backbone, reference_times)) if index % 2 else (
                (backbone, reference_times), (candidate, candidate_times))
            for variant, values in order:
                wrapper.encoder = variant
                values.append(predict(image))
    finally:
        wrapper.encoder = backbone
    return {"reference_ms": reference_times, "candidate_ms": candidate_times,
            "reference_mean_ms": statistics.mean(reference_times), "candidate_mean_ms": statistics.mean(candidate_times),
            "reference_p50_ms": statistics.median(reference_times), "candidate_p50_ms": statistics.median(candidate_times),
            "reference_p95_ms": percentile(reference_times, .95), "candidate_p95_ms": percentile(candidate_times, .95),
            "boundary": "decoded_image_to_cpu_postprocess_predictions", "disk_decode_included": False,
            "label_input": False, "num_select": postprocessor.num_select,
            "unique_image_ids": [data.ids[index] for index in indices]}


@torch.no_grad()
def detection_losses(model, data, count, device, criterion):
    values = []
    for image_id, image, target in images(data, count):
        target = {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
        losses = criterion(model(image.unsqueeze(0).to(device), [target]), [target])
        loss = sum(value * criterion.weight_dict[key] for key, value in losses.items() if key in criterion.weight_dict)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite detection loss")
        values.append({"image_id": image_id, "loss": float(loss)})
    return {"rows": values, "mean": statistics.mean(row["loss"] for row in values)}


def software_cases(rows, target, tolerance):
    """Control-flow checks with explicitly separate test thresholds/budgets."""
    positive = [row for row in rows if row["encoder_param_reduction"] > 0]
    if not positive:
        raise ValueError("No pruned candidate available for software cases")
    row = positive[0]
    exact = list(row["output_nrmse_p95"])
    at_boundary = candidate_gate(row, row["encoder_param_reduction"], 0, exact)
    assert at_boundary["status"] == "ELIGIBLE"
    no_candidate = select_candidate(rows, max(r["encoder_param_reduction"] for r in rows) + tolerance + 1, tolerance, exact)
    assert no_candidate["status"] == "NO_ELIGIBLE_CANDIDATE"
    limits = [max(r["output_nrmse_p95"][index] for r in rows) for index in range(4)]
    selection = select_candidate(rows, target, tolerance, limits)
    qualified = [r for r in rows if candidate_gate(r, target, tolerance, limits)["status"] == "ELIGIBLE"]
    expected = min(qualified, key=lambda r: (r["forward_mean_ms"], r["forward_p50_ms"], r["candidate"])) if qualified else None
    assert selection["selected_candidate"] == (None if expected is None else expected["candidate"])
    return {"evidence_level": "SOFTWARE_CASES_ONLY", "official_thresholds_changed": False,
            "boundary_case": at_boundary, "empty_selection_case": no_candidate,
            "latency_selection_case": selection, "fixture_limits": limits}


def motivate(cli):
    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": SCORING_PROTOCOL}
    model, backbone, args = load_reference(info, device)
    train, val = dataset(cli.coco, "train", args.resolution), dataset(cli.coco, "val", args.resolution)
    for name, data, count in (("gradient", train, cli.gradient_images), ("selection", train, cli.selection_images),
                              ("evaluation", val, cli.evaluation_images)):
        if len(data) < count:
            raise ValueError(f"{name}: requested {count} images, available {len(data)}; no silent truncation")
    reference_params = count_encoder_parameters(backbone)
    target = round(reference_params * cli.target_param_ratio)
    criterion, postprocessors = build_criterion_and_postprocessors(args)
    criterion.eval()
    gradient, gradient_ids, losses = gradient_scores(model, backbone, args, train, cli.gradient_images, device, cli.output)
    snp_id, snp_image, _ = next(images(train, 1))
    qk, value, ranks = attention_scores(backbone, snp_image, device, cli.output)
    torch.save({"scoring_protocol": SCORING_PROTOCOL, "gradient": gradient,
                "snp_qk": qk, "snp_v": value}, cli.output / "scores.pth")
    pool, aliases = plan_pool(backbone, gradient, qk, value, target)
    info.update({"run_id": cli.run_id, "command": sys.argv, "python": sys.version, "torch": torch.__version__,
                 "platform": platform.platform(), "device": str(device),
                 "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                 "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                 "cuda_runtime": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(), "seed": 0,
                 "precision": "FP32_TF32_disabled", "resolution": args.resolution, "batch_size": 1,
                 "output_layers": list(args.out_feature_indexes), "fixed_heads_per_layer": 6,
                 "minimum_widths": {"mlp": 1152, "qk": 32, "v": 32},
                 "forward_boundary": "device_input_tensor_to_four_encoder_outputs",
                 "full_boundary": "decoded_image_to_cpu_postprocess_predictions",
                 "baseline_encoder_params": reference_params, "baseline_full_model_params": sum(p.numel() for p in model.parameters()),
                 "target_param_ratio": cli.target_param_ratio, "target_removed": target, "tolerance": cli.tolerance,
                 "candidate_count": len(pool), "aliases": aliases, "gradient_image_ids": gradient_ids,
                  "gradient_losses": losses, "snp_image_id": snp_id, "snp_effective_ranks": ranks,
                 "selection_image_ids": [row[0] for row in images(train, cli.selection_images)],
                 "evaluation_image_ids": [row[0] for row in images(val, cli.evaluation_images)],
                 "warmup": cli.warmup, "latency_pairs": cli.latency_pairs,
                 "percentile": "linear_(n-1)*q", "recovery_state": "unrecovered",
                 "evidence_level": "MOTIVATION_ONLY", "user_acceptance": "PENDING",
                 "scope": "fixed_head_dinov2_small_fixed_candidate_list_not_adaptive_allocator"})
    write_json(cli.output / "run_info.json", info)
    timing_indices = list(range(min(8, cli.evaluation_images)))
    timing_images = [val[index][0] for index in timing_indices]
    tensor = timing_images[0].unsqueeze(0).to(device)
    rows = []
    for label, plan, purpose in pool:
        report(cli.output, "candidate", candidate=label, completed=len(rows), total=len(pool))
        candidate = copy.deepcopy(backbone).eval()
        ledger = prune_encoder(candidate, plan)
        for parameter in candidate.parameters():
            parameter.requires_grad_(False)
        accounting = parameter_accounting(backbone, candidate, ledger)
        rebuilt = reconstruction_check(backbone, candidate, ledger, tensor)
        selection_metrics = feature_metrics(backbone, candidate, train, cli.selection_images, device)
        evaluation_metrics = feature_metrics(backbone, candidate, val, cli.evaluation_images, device)
        forward = paired_latency(backbone, candidate, timing_images, device, cli.warmup, cli.latency_pairs)
        full = full_latency(model, backbone, candidate, val, timing_indices, postprocessors, device, cli.warmup, cli.latency_pairs)
        try:
            model.backbone[0].encoder.encoder = candidate
            loss_metrics = detection_losses(model, train, cli.selection_images, device, criterion)
        finally:
            model.backbone[0].encoder.encoder = backbone
        row = {"candidate": label, "purpose": purpose, "encoder_param_reduction": accounting["parameters_removed"],
               "encoder_param_reduction_pct": 100 * accounting["parameters_removed"] / reference_params,
               "full_model_param_reduction_pct": 100 * accounting["parameters_removed"] / info["baseline_full_model_params"],
               "p_eff": accounting["p_eff"], "q_eff": accounting["q_eff"],
               "output_nrmse_p95": selection_metrics["output_nrmse_p95"],
               "evaluation_output_nrmse_p95": evaluation_metrics["output_nrmse_p95"],
               "forward_mean_ms": forward["candidate_mean_ms"], "forward_p50_ms": forward["candidate_p50_ms"],
               "full_mean_ms": full["candidate_mean_ms"], "full_p50_ms": full["candidate_p50_ms"],
               "detection_loss_mean": loss_metrics["mean"]}
        payload = {"row": row, "ledger": ledger, "accounting": accounting, "reconstruction": rebuilt,
                   "selection_metrics": selection_metrics, "evaluation_metrics": evaluation_metrics,
                   "forward_latency": forward, "full_latency": full, "detection_losses": loss_metrics,
                   "macs": encoder_macs(candidate, (args.resolution, args.resolution)),
                   "scoring_protocol": SCORING_PROTOCOL, "recovery_state": "unrecovered"}
        write_json(cli.output / f"{label}.json", payload)
        rows.append(row)
        write_json(cli.output / "summary.json", {"candidates": rows, "aliases": aliases})
        del candidate
    write_json(cli.output / "software_cases.json", software_cases(rows, target, cli.tolerance))
    pairs = {kind: {"low": next(row for row in rows if row["candidate"] == aliases.get(f"{kind}_low", f"{kind}_low")),
                    "high": next(row for row in rows if row["candidate"] == aliases.get(f"{kind}_high", f"{kind}_high"))}
             for kind in ("mlp", "qk", "v")}
    write_json(cli.output / "score_damage_pairs.json", {"pairs": pairs, "conclusion": "REPORT_OBSERVATIONS_NO_ASSUMED_GAIN"})
    write_json(cli.output / "selection.json", select_candidate(rows, target, cli.tolerance, None))
    report(cli.output, "completed", candidates=len(rows), official_selection="NOT_EVALUABLE", user_acceptance="PENDING")


def budget_plan(cli):
    """Generate and fullval-screen a single requested budget; does not run AP or latency."""
    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": SCORING_PROTOCOL}
    model, backbone, args = load_reference(info, device)
    train = dataset(cli.coco, "train", args.resolution)
    val = dataset(cli.coco, "val", args.resolution)
    if len(val) != 5000:
        raise ValueError(f"Formal budget study requires all 5,000 val2017 images; found {len(val)}")
    score_ids = read_id_list(cli.scoring_image_ids)
    if len(score_ids) not in {100, 200, 500}:
        raise ValueError("Stage 1 scoring snapshots must use exactly 100, 200 or 500 train2017 image IDs")
    # Reject wrong-split IDs before the expensive forward-scoring stage without decoding all images.
    train_id_set = {int(image_id) for image_id in train.ids}
    missing_score_ids = [image_id for image_id in score_ids if image_id not in train_id_set]
    if missing_score_ids:
        raise ValueError(f"Scoring IDs are absent from train2017: {missing_score_ids[:8]}")
    evaluation_ids = [int(image_id) for image_id in val.ids]
    validate_budget(cli.target_param_ratio, cli.tolerance)
    reference_params = count_encoder_parameters(backbone)
    target = round(reference_params * cli.target_param_ratio)
    feature_protocol = read_feature_protocol(cli.feature_protocol, evaluation_ids, args.resolution,
                                             Path(info["weights"]), reference_params)
    limits = feature_protocol["limits"]
    scoring_started = time.perf_counter()
    reused_scores = None
    effective_score_batch = cli.score_batch_size
    if cli.reuse_scores is not None:
        snapshot = torch.load(cli.reuse_scores, map_location="cpu", weights_only=False)
        if snapshot.get("scoring_protocol") != SCORING_PROTOCOL:
            raise ValueError("Reused scores come from a different scoring protocol")
        if list(snapshot.get("score_image_ids") or []) != list(score_ids):
            raise ValueError("Reused scores come from a different scoring image list")
        if (not isinstance(snapshot.get("gradient"), list)
                or len(snapshot["gradient"]) != len(backbone.encoder.layer)):
            raise ValueError("Reused scores do not cover every Encoder layer")
        qk_items, value_items = snapshot.get("snp_qk_mean_over_images"), snapshot.get("snp_v_weight_only")
        layers = backbone.encoder.layer
        if (not isinstance(qk_items, list) or not isinstance(value_items, list)
                or len(qk_items) != len(layers) or len(value_items) != len(layers)):
            raise ValueError("Reused scores are missing QK/V tensors for every Encoder layer")
        attn0 = layers[0].attention.attention
        if (any(tuple(torch.as_tensor(item).shape) != (attn0.num_attention_heads, attn0.qk_head_size)
                for item in qk_items)
                or any(tuple(torch.as_tensor(item).shape) != (attn0.num_attention_heads, attn0.value_head_size)
                       for item in value_items)):
            raise ValueError("Reused QK/V score tensors have the wrong shape")
        gradient, gradient_ids = snapshot["gradient"], list(score_ids)
        losses = snapshot.get("gradient_losses")
        qk, value, ranks = qk_items, value_items, snapshot.get("snp_effective_ranks")
        gradient_seconds = snp_seconds = 0.0
        reused_scores = str(cli.reuse_scores.resolve())
        effective_score_batch = snapshot.get("score_batch_size")
    else:
        gradient_started = time.perf_counter()
        gradient, gradient_ids, losses = gradient_scores(
            model, backbone, args, train, len(score_ids), device, cli.output, image_ids=score_ids)
        gradient_seconds = time.perf_counter() - gradient_started
        scored_images = (image for _, image, _ in images_by_ids(train, score_ids))
        snp_started = time.perf_counter()
        qk, value, ranks = attention_scores(backbone, scored_images, device, cli.output,
                                            batch_size=cli.score_batch_size)
        snp_seconds = time.perf_counter() - snp_started
    score_collection_seconds = time.perf_counter() - scoring_started
    torch.save({"scoring_protocol": SCORING_PROTOCOL, "gradient": gradient,
                "snp_qk_mean_over_images": qk, "snp_v_weight_only": value,
                "score_image_ids": score_ids, "snp_effective_ranks": ranks,
                "gradient_losses": losses, "scores_reused_from": reused_scores,
                "score_batch_size": effective_score_batch,
                "score_collection_seconds": {"nvit_gradient": gradient_seconds,
                                              "snp_qk_and_v": snp_seconds,
                                              "total": score_collection_seconds}}, cli.output / "scores.pth")

    proposals = [("reference", {}, "reference", {})]
    fixed = {}
    for p in (0.0, .25, .5, .75, 1.0):
        plan, allocation = make_plan(backbone, gradient, qk, value, target, p)
        label = f"p{round(p * 100):03d}"
        fixed[label] = plan
        proposals.append((label, plan, "fixed_p_control", allocation))
    uniform = uniform_plan(backbone, gradient, qk, value, fixed["p050"])
    proposals.append(("uniform_p050", uniform, "uniform_matched_to_p050", {
        "matched_to": "p050", "component_counts": plan_width_counts(backbone, uniform)}))
    search = finite_budget_search(backbone, gradient, qk, value, target, cli.tolerance, max_plans=3, beam_width=3)
    for item in search["plans"]:
        proposals.append((item["plan_id"], item["plan"], "adaptive_finite_search", {
            "width_counts": item["width_counts"], "construction_score": item["construction_score"],
            "score_per_parameter": item["score_per_parameter"], "search_status": search["status"]}))

    unique, aliases, seen = [], {}, {}
    for label, plan, purpose, allocation in proposals:
        validate_fixed_head_plan(backbone, plan)
        key = json.dumps(plan, sort_keys=True, separators=(",", ":"))
        if key in seen:
            aliases[label] = seen[key]
            continue
        seen[key] = label
        unique.append((label, plan, purpose, allocation))
    if len(unique) > 10:
        raise ValueError("Budget matrix exceeded reference + five fixed + uniform + three adaptive candidates")

    info.update({"run_id": cli.run_id, "command": sys.argv, "python": sys.version, "torch": torch.__version__,
                 "platform": platform.platform(), "device": str(device),
                 "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                 "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                 "cuda_runtime": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(), "seed": 0,
                 "model_scale": "dinov2_small", "evidence_level": "fullval", "sample_scope": "5000of5000_val2017",
                 "precision": "FP32_TF32_disabled", "resolution": args.resolution, "batch_size": 1,
                 "output_layers": list(args.out_feature_indexes), "fixed_heads_per_layer": 6,
                 "minimum_widths": {"mlp": 1152, "qk": 32, "v": 32},
                 "baseline_encoder_params": reference_params,
                 "baseline_full_model_params": sum(parameter.numel() for parameter in model.parameters()),
                 "target_param_ratio": cli.target_param_ratio, "target_removed": target, "tolerance": cli.tolerance,
                 "budget_id": budget_token(cli.target_param_ratio), "feature_limits": limits,
                 "feature_metric": "evaluation_output_nrmse_p95", "feature_image_ids": evaluation_ids,
                 "evaluation_image_ids": evaluation_ids, "gradient_image_ids": gradient_ids,
                 "gradient_losses": losses, "snp_qk_aggregation": "arithmetic_mean_over_scoring_images",
                 "snp_v_source": "weight_only", "snp_effective_ranks": ranks,
                 "selection_split": "train2017", "evaluation_split": "val2017",
                 "scoring_image_ids_path": str(cli.scoring_image_ids.resolve()),
                  "selection_image_ids": score_ids, "scoring_image_count": len(score_ids),
                  "score_collection_seconds": {"nvit_gradient": gradient_seconds,
                                               "snp_qk_and_v": snp_seconds,
                                               "total": score_collection_seconds},
                  "scores_reused_from": reused_scores,
                  "score_batch_size": cli.score_batch_size,
                  "percentile": "linear_(n-1)*q",
                 "feature_protocol_id": feature_protocol["protocol_id"],
                 "feature_protocol_source_run": feature_protocol["source_run"],
                 "feature_protocol_path": str(cli.feature_protocol.resolve()),
                 "candidate_count": len(unique), "aliases": aliases,
                 "candidate_ids": [label for label, _, _, _ in unique],
                 "finite_search": {key: value for key, value in search.items() if key != "plans"},
                 "recovery_state": "unrecovered", "fixed_decoder": True,
                 "user_acceptance": "PENDING",
                 "scope": "fixed-head Small budget matrix; static score snapshot; fullval features; AP and latency are separate stages"})
    write_json(cli.output / "run_info.json", info)
    write_json(cli.output / "feature_protocol.json", {
        "protocol_id": feature_protocol["protocol_id"], "source_run": str(cli.output.resolve()),
        "calibration_source_run": feature_protocol["source_run"], "scoring_protocol": SCORING_PROTOCOL,
        "limits": limits, "frozen": True, "target_removed": target, "tolerance": cli.tolerance,
        "evaluation_state": "unrecovered", "percentile": "linear_(n-1)*q",
        "calibration_split": "val2017", "calibration_image_ids": evaluation_ids,
        "selection_split": "train2017", "selection_image_ids": score_ids,
        "input_resolution": args.resolution, "precision": "FP32_TF32_disabled"})

    reference_tensor = val[0][0].unsqueeze(0).to(device)
    rows = []
    for label, plan, purpose, allocation in unique:
        report(cli.output, "budget_candidate", budget=info["budget_id"], candidate=label,
               completed=len(rows), total=len(unique))
        candidate = copy.deepcopy(backbone).eval()
        ledger = prune_encoder(candidate, plan)
        for parameter in candidate.parameters():
            parameter.requires_grad_(False)
        accounting = parameter_accounting(backbone, candidate, ledger)
        reconstruction = reconstruction_check(backbone, candidate, ledger, reference_tensor)
        train_features = feature_metrics(backbone, candidate, train, len(score_ids), device, image_ids=score_ids)
        evaluation_features = feature_metrics(backbone, candidate, val, len(evaluation_ids), device,
                                              image_ids=evaluation_ids)
        row = {"candidate": label, "purpose": purpose, "allocation": allocation,
               "encoder_param_reduction": accounting["parameters_removed"],
               "encoder_param_reduction_pct": 100 * accounting["parameters_removed"] / reference_params,
               "full_model_param_reduction_pct": 100 * accounting["parameters_removed"] / info["baseline_full_model_params"],
               "p_eff": accounting["p_eff"], "q_eff": accounting["q_eff"],
               "evaluation_output_nrmse_p95": evaluation_features["output_nrmse_p95"]}
        row["budget_feature_gate"] = candidate_gate(row, target, cli.tolerance, limits,
                                                    metric_key="evaluation_output_nrmse_p95")
        payload = {"row": row, "ledger": ledger, "plan": plan, "accounting": accounting,
                   "reconstruction": reconstruction, "scoring_protocol": SCORING_PROTOCOL,
                   "scoring_image_ids": score_ids, "selection_metrics": train_features,
                   "evaluation_metrics": evaluation_features,
                   "macs": encoder_macs(candidate, (args.resolution, args.resolution)),
                   "recovery_state": "unrecovered"}
        write_json(cli.output / f"{label}.json", payload)
        rows.append(row)
        write_json(cli.output / "summary.json", {"budget_id": info["budget_id"], "target_removed": target,
                   "tolerance": cli.tolerance, "feature_limits": limits,
                   "candidates": rows, "aliases": aliases, "finite_search": info["finite_search"]})
        del candidate
    report(cli.output, "completed", budget=info["budget_id"], candidates=len(rows),
           ap_status="PENDING", latency_status="PENDING", user_acceptance="PENDING")


def average_ranks(values: list[float]) -> list[float]:
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise ValueError("Ranking values must be a nonempty finite list")
    order = sorted(range(len(values)), key=lambda index: (float(values[index]), index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and float(values[order[end]]) == float(values[order[start]]):
            end += 1
        average_rank = ((start + 1) + end) / 2
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def spearman_rank(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_ranks, right_ranks = average_ranks(left), average_ranks(right)
    left_mean, right_mean = statistics.mean(left_ranks), statistics.mean(right_ranks)
    left_centered = [rank - left_mean for rank in left_ranks]
    right_centered = [rank - right_mean for rank in right_ranks]
    denominator = math.sqrt(sum(value * value for value in left_centered)
                            * sum(value * value for value in right_centered))
    if denominator == 0:
        return None
    return sum(a * b for a, b in zip(left_centered, right_centered)) / denominator


def deleted_index_structure(payload: dict) -> tuple[dict[str, set[tuple]], list[dict]]:
    plan = payload.get("plan", {})
    removed = {kind: set() for kind in ("mlp", "qk", "v")}
    layer_counts = []
    for block in range(12):
        spec = plan.get(str(block), plan.get(block, {}))
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid plan at Encoder block {block}")
        mlp_keep = spec.get("mlp", list(range(1536)))
        qk_keep = spec.get("qk", [list(range(64)) for _ in range(6)])
        v_keep = spec.get("v", [list(range(64)) for _ in range(6)])
        if len(qk_keep) != 6 or len(v_keep) != 6:
            raise ValueError(f"Expected six fixed heads at Encoder block {block}")
        removed_mlp = set(range(1536)) - set(mlp_keep)
        removed_qk = {(head, channel) for head in range(6) for channel in set(range(64)) - set(qk_keep[head])}
        removed_v = {(head, channel) for head in range(6) for channel in set(range(64)) - set(v_keep[head])}
        removed["mlp"].update((block, channel) for channel in removed_mlp)
        removed["qk"].update((block, head, channel) for head, channel in removed_qk)
        removed["v"].update((block, head, channel) for head, channel in removed_v)
        layer_counts.append({"block": block, "mlp": len(removed_mlp),
                             "qk_per_head": [64 - len(keep) for keep in qk_keep],
                             "v_per_head": [64 - len(keep) for keep in v_keep]})
    return removed, layer_counts


def score_stability(cli):
    runs = []
    for source_run in cli.source_runs:
        info = source_info(source_run)
        count = info.get("scoring_image_count")
        if count not in {100, 200, 500} or len(info.get("selection_image_ids", [])) != count:
            raise ValueError(f"Invalid scoring tier metadata in {source_run}")
        snapshot = torch.load(source_run / "scores.pth", map_location="cpu", weights_only=False)
        if (snapshot.get("scoring_protocol") != SCORING_PROTOCOL
                or snapshot.get("score_image_ids") != info["selection_image_ids"]
                or len(snapshot.get("gradient", [])) != 12
                or len(snapshot.get("snp_qk_mean_over_images", [])) != 12
                or len(snapshot.get("snp_v_weight_only", [])) != 12):
            raise ValueError(f"Scoring snapshot does not match run metadata in {source_run}")
        runs.append({"source_run": source_run, "info": info, "scores": snapshot})
    runs.sort(key=lambda item: item["info"]["scoring_image_count"])
    counts = [item["info"]["scoring_image_count"] for item in runs]
    if counts != [100, 200, 500]:
        raise ValueError("Score stability comparison requires exactly one each of the 100, 200 and 500 image tiers")
    anchor = runs[0]["info"]
    for item in runs[1:]:
        info = item["info"]
        if any(info.get(key) != anchor.get(key) for key in
               ("weights", "resolution", "precision", "baseline_encoder_params", "target_param_ratio",
                "budget_id", "tolerance", "feature_protocol_id", "feature_limits", "evaluation_image_ids")):
            raise ValueError("Scoring tiers must share weights, budget, feature protocol and fullval evaluation set")
    id_sets = {item["info"]["scoring_image_count"]: set(item["info"]["selection_image_ids"]) for item in runs}
    score_rankings = []
    for left_run, right_run in itertools.combinations(runs, 2):
        left_scores, right_scores = left_run["scores"], right_run["scores"]
        mlp = []
        qk = []
        for block in range(12):
            left_mlp = torch.as_tensor(left_scores["gradient"][block]["mlp"]).reshape(-1).tolist()
            right_mlp = torch.as_tensor(right_scores["gradient"][block]["mlp"]).reshape(-1).tolist()
            if len(left_mlp) != 1536 or len(right_mlp) != 1536:
                raise ValueError("MLP score width differs from the frozen Small model")
            mlp.append({"block": block, "spearman": spearman_rank(left_mlp, right_mlp)})
            left_qk = torch.as_tensor(left_scores["snp_qk_mean_over_images"][block])
            right_qk = torch.as_tensor(right_scores["snp_qk_mean_over_images"][block])
            if tuple(left_qk.shape) != (6, 64) or tuple(right_qk.shape) != (6, 64):
                raise ValueError("QK score shape differs from the frozen Small model")
            for head in range(6):
                qk.append({"block": block, "head": head,
                           "spearman": spearman_rank(left_qk[head].tolist(), right_qk[head].tolist())})
        left_count = left_run["info"]["scoring_image_count"]
        right_count = right_run["info"]["scoring_image_count"]
        v_identical = all(torch.equal(torch.as_tensor(left), torch.as_tensor(right)) for left, right in zip(
            left_scores["snp_v_weight_only"], right_scores["snp_v_weight_only"]))
        score_rankings.append({"tiers": [left_count, right_count],
            "train_image_overlap_count": len(id_sets[left_count] & id_sets[right_count]),
            "mlp_layer_spearman": mlp,
            "mlp_median_spearman": statistics.median(row["spearman"] for row in mlp if row["spearman"] is not None)
                if any(row["spearman"] is not None for row in mlp) else None,
            "qk_layer_head_spearman": qk,
            "qk_median_spearman": statistics.median(row["spearman"] for row in qk if row["spearman"] is not None)
                if any(row["spearman"] is not None for row in qk) else None,
            "snp_v_weight_scores_identical": v_identical})

    candidate_maps = []
    for item in runs:
        mapping = {candidate: candidate for candidate in item["info"]["candidate_ids"]}
        mapping.update(item["info"].get("aliases", {}))
        mapping.pop("reference", None)
        candidate_maps.append(mapping)
    candidate_sets = [set(mapping) for mapping in candidate_maps]
    common_candidates = sorted(set.intersection(*candidate_sets)) if candidate_sets else []
    structure_rows = []
    for candidate_id in common_candidates:
        structures = []
        canonical_ids = []
        for index, item in enumerate(runs):
            canonical_id = candidate_maps[index][candidate_id]
            canonical_ids.append(canonical_id)
            payload = read_json(item["source_run"] / f"{canonical_id}.json")
            removed, layer_counts = deleted_index_structure(payload)
            structures.append({"scoring_image_count": item["info"]["scoring_image_count"],
                               "purpose": payload.get("row", {}).get("purpose"),
                               "removed": removed, "layer_counts": layer_counts})
        pairwise = []
        for left, right in itertools.combinations(structures, 2):
            overlap = {}
            for kind in ("mlp", "qk", "v"):
                union = left["removed"][kind] | right["removed"][kind]
                overlap[kind] = {"left_count": len(left["removed"][kind]),
                                 "right_count": len(right["removed"][kind]),
                                 "intersection_count": len(left["removed"][kind] & right["removed"][kind]),
                                 "jaccard": (len(left["removed"][kind] & right["removed"][kind]) / len(union)
                                             if union else 1.0)}
            pairwise.append({"tiers": [left["scoring_image_count"], right["scoring_image_count"]],
                             "deleted_index_overlap": overlap})
        structure_rows.append({"candidate": candidate_id,
            "canonical_candidate_ids": {str(row["scoring_image_count"]): canonical_ids[index]
                                         for index, row in enumerate(structures)},
            "purposes": {str(row["scoring_image_count"]): row["purpose"] for row in structures},
            "layer_counts": {str(row["scoring_image_count"]): row["layer_counts"] for row in structures},
            "pairwise": pairwise})
    summary = {"run_ids": [item["info"]["run_id"] for item in runs],
        "source_runs": [str(item["source_run"].resolve()) for item in runs],
        "model_scale": "dinov2_small", "evidence_level": "score_stability_diagnostic",
        "budget_id": anchor["budget_id"], "target_param_ratio": anchor["target_param_ratio"],
        "score_collection_seconds": {str(item["info"]["scoring_image_count"]):
            item["scores"].get("score_collection_seconds", item["info"].get("score_collection_seconds")) for item in runs},
        "score_rankings": score_rankings,
        "common_candidates": common_candidates,
        "candidate_availability": {str(item["info"]["scoring_image_count"]): sorted(candidate_sets[index])
                                   for index, item in enumerate(runs)},
        "structure_comparison": structure_rows,
        "interpretation": "Descriptive stability only; no threshold or preferred scoring tier is inferred.",
        "user_acceptance": "PENDING"}
    write_json(cli.output / "score_stability.json", summary)
    lines = [f"# Encoder score stability — {cli.run_id}", "",
        f"Budget: `{anchor['budget_id']}`; scoring tiers: 100/200/500 train2017 images.",
        "This diagnostic reports rankings, deleted-index overlap, layer allocations and scoring time. It does not select a preferred tier.", "",
        "## Pairwise score ranking", "",
        "| Tiers | Image overlap | MLP median Spearman | QK median Spearman | V weight scores identical |",
        "|---|---:|---:|---:|---|"]
    for row in score_rankings:
        lines.append(f"| {row['tiers'][0]}/{row['tiers'][1]} | {row['train_image_overlap_count']} | "
                     f"{row['mlp_median_spearman']} | {row['qk_median_spearman']} | {row['snp_v_weight_scores_identical']} |")
    lines.extend(["", "## Score collection time", "", "| Images | NViT gradient (s) | SNP QK/V (s) | Total (s) |", "|---:|---:|---:|---:|"])
    for count in counts:
        timing = summary["score_collection_seconds"].get(str(count)) or {}
        lines.append(f"| {count} | {timing.get('nvit_gradient')} | {timing.get('snp_qk_and_v')} | {timing.get('total')} |")
    lines.extend(["", "## Candidate structure", "", "Per-candidate, per-layer deletion counts and pairwise deleted-index Jaccard values are in `score_stability.json`.",
                  "", "No stability threshold was predeclared. Interpret these results descriptively and freeze a tier only after review.", ""])
    (cli.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    report(cli.output, "completed", evidence_level="score_stability_diagnostic", candidates=len(common_candidates),
           user_acceptance="PENDING", report="report.md")


def load_variant(source_run, candidate_id, device, checkpoint_path=None):
    info = source_info(source_run)
    model, backbone, args = load_reference(info, device)
    candidate_id = info.get("aliases", {}).get(candidate_id, candidate_id)
    payload = read_json(Path(source_run) / f"{candidate_id}.json")
    plan = plan_from_ledger(payload["ledger"])
    validate_fixed_head_plan(backbone, plan)
    original = copy.deepcopy(backbone).eval()
    ledger = prune_encoder(backbone, plan)
    parameter_accounting(original, backbone, ledger)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (checkpoint.get("candidate") != candidate_id or checkpoint.get("source_run") != str(Path(source_run).resolve())
                or checkpoint.get("scoring_protocol") != SCORING_PROTOCOL or checkpoint.get("ledger") != payload["ledger"]):
            raise ValueError("Checkpoint candidate/source/scoring/structure identity differs")
        backbone.load_state_dict(checkpoint["state_dict"], strict=True)
    return model, backbone, args, info, payload


def _iter_eval_chunks(selected, batch_size: int):
    chunk = []
    for item in selected:
        chunk.append(item)
        if len(chunk) == batch_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


@torch.no_grad()
def measure_ap(model, args, data, count, device, output, label, image_ids=None,
               batch_size: int = 16, on_image=None):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"measure_ap requires a positive integer batch_size, got {batch_size}")
    model.eval()
    _, postprocessors = build_criterion_and_postprocessors(args)
    evaluator = CocoEvaluator(data.coco, ("bbox",), max_dets=100)
    ids = []
    with (output / f"{label}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        selected = images(data, count) if image_ids is None else images_by_ids(data, image_ids)
        for chunk in _iter_eval_chunks(selected, batch_size):
            tensors = [item[1] for item in chunk]
            if all(t.shape == tensors[0].shape for t in tensors[1:]):
                batch_inputs = torch.stack(tensors, dim=0).to(device)
            else:
                batch_inputs = nested_tensor_from_tensor_list(tensors).to(device)
            orig_sizes = torch.stack([item[2]["orig_size"] for item in chunk], dim=0).to(device)
            predictions = model(batch_inputs)
            results = postprocessors(predictions, orig_sizes)
            for (image_id, _, _), raw_result in zip(chunk, results):
                result = {key: value.detach().cpu() for key, value in raw_result.items()}
                for row in evaluator.prepare_for_coco_detection({image_id: result}):
                    stream.write(json.dumps(row) + "\n")
                evaluator.update({image_id: result})
                ids.append(image_id)
                if on_image is not None:
                    on_image(len(ids))
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.coco_eval["bbox"].stats
    indices = {"AP": 0, "AP50": 1, "AP75": 2, "APS": 3, "APM": 4, "APL": 5, "AR100": 8}
    return {"metrics": {name: float(stats[index]) * 100 if stats[index] >= 0 else None for name, index in indices.items()},
            "image_ids": ids, "sample_count": len(ids), "scale": "0-100", "max_dets": 100,
            "split": "val2017", "full_coco_val2017": len(ids) == len(data) == 5000}


def ap(cli):
    info = source_info(cli.source_run)
    device = torch.device(cli.device)
    reference, _, args = load_reference(info, device)
    data = dataset(Path(info["coco"]), "val", args.resolution)
    count = len(data) if cli.image_limit == 0 else cli.image_limit
    if count > len(data):
        raise ValueError("Requested AP image count exceeds the dataset")
    reference_ap = measure_ap(reference, args, data, count, device, cli.output, "reference")
    del reference
    model, backbone, args, info, payload = load_variant(cli.source_run, cli.candidate, device, cli.checkpoint)
    candidate_ap = measure_ap(model, args, data, count, device, cli.output, "candidate")
    checkpoint = None if cli.checkpoint is None else torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    state = "unrecovered" if checkpoint is None else checkpoint["recovery_state"]
    drop = None if reference_ap["metrics"]["AP"] is None or candidate_ap["metrics"]["AP"] is None else (
        reference_ap["metrics"]["AP"] - candidate_ap["metrics"]["AP"])
    result = {"source_run": str(cli.source_run.resolve()), "candidate": payload["row"]["candidate"],
              "scoring_protocol": SCORING_PROTOCOL, "reference": reference_ap, "candidate_result": candidate_ap,
              "ap_drop_pp": drop, "recovery_state": state, "fixed_decoder": True,
              "input_resolution": args.resolution, "device": str(device), "precision": "FP32_TF32_disabled",
              "stage2_quality": "NOT_EVALUABLE" if not reference_ap["full_coco_val2017"] or drop is None else (
                  "WITHIN_AP_LIMIT" if drop <= .5 else "EXCEEDS_AP_LIMIT"),
              "user_acceptance": "PENDING"}
    write_json(cli.output / "ap.json", result)


def ap_matrix(cli):
    """Compute one reference and the fullval AP for every candidate in a budget run."""
    info = source_info(cli.source_run)
    ids = info.get("evaluation_image_ids")
    if not isinstance(ids, list) or len(ids) != 5000 or len(ids) != len(set(ids)):
        raise ValueError("AP matrix requires the frozen complete 5,000-image val2017 ID set")
    device = torch.device(cli.device)
    model, _, args = load_reference(info, device)
    data = dataset(Path(info["coco"]), "val", args.resolution)
    if len(data) != 5000 or set(map(int, data.ids)) != set(ids):
        raise ValueError("Current COCO val2017 IDs do not match the frozen fullval set")
    reference_dir = cli.output / "reference"
    reference_dir.mkdir()
    if cli.reuse_reference_ap is not None:
        reused = read_json(cli.reuse_reference_ap)
        result = reused.get("reference") if isinstance(reused, dict) else None
        if (not isinstance(result, dict) or reused.get("candidate") != "reference"
                or result.get("full_coco_val2017") is not True or result.get("image_ids") != ids
                or result.get("sample_count") != len(ids) or result.get("scale") != "0-100"
                or result.get("max_dets") != 100 or result.get("split") != "val2017"):
            raise ValueError("Reused reference AP does not match the frozen fullval reference")
        reference_ap = result
        write_json(reference_dir / "ap.json", {**reused, "source_run": str(cli.source_run.resolve()),
                   "reference_reused_from": str(cli.reuse_reference_ap.resolve())})
    else:
        reference_ap = measure_ap(model, args, data, len(ids), device, reference_dir,
                                  "reference", image_ids=ids)
        write_json(reference_dir / "ap.json", {"candidate": "reference", "reference": reference_ap,
                   "candidate_result": reference_ap, "ap_drop_pp": 0.0, "fixed_decoder": True,
                   "recovery_state": "unrecovered", "full_coco_val2017": True,
                   "source_run": str(cli.source_run.resolve()), "scoring_protocol": SCORING_PROTOCOL,
                   "input_resolution": args.resolution, "precision": info["precision"]})
    rows = []
    for candidate_id in info["candidate_ids"]:
        if candidate_id == "reference":
            continue
        report(cli.output, "fullval_ap", candidate=candidate_id, completed=len(rows),
               total=len(info["candidate_ids"]) - 1)
        model_i, _, args_i, _, payload = load_variant(cli.source_run, candidate_id, device)
        candidate_dir = cli.output / candidate_id
        candidate_dir.mkdir()
        candidate_ap = measure_ap(model_i, args_i, data, len(ids), device, candidate_dir,
                                  "candidate", image_ids=ids)
        drop = reference_ap["metrics"]["AP"] - candidate_ap["metrics"]["AP"]
        result = {"source_run": str(cli.source_run.resolve()), "candidate": candidate_id,
                  "scoring_protocol": SCORING_PROTOCOL, "reference": reference_ap,
                  "candidate_result": candidate_ap, "ap_drop_pp": drop,
                  "recovery_state": "unrecovered", "fixed_decoder": True,
                  "input_resolution": args_i.resolution, "device": str(device),
                  "precision": "FP32_TF32_disabled", "stage2_quality":
                      "WITHIN_AP_LIMIT" if drop <= .5 else "EXCEEDS_AP_LIMIT",
                  "user_acceptance": "PENDING", "candidate_purpose": payload["row"]["purpose"]}
        write_json(candidate_dir / "ap.json", result)
        rows.append({"candidate": candidate_id, "ap": candidate_ap["metrics"]["AP"],
                     "ap_drop_pp": drop, "sample_count": candidate_ap["sample_count"],
                     "full_coco_val2017": candidate_ap["full_coco_val2017"]})
        write_json(cli.output / "summary.json", {"source_run": str(cli.source_run.resolve()),
                   "reference_ap": reference_ap["metrics"]["AP"], "candidates": rows,
                   "evidence_level": "fullval", "sample_scope": "5000of5000_val2017"})
        del model_i
    report(cli.output, "completed", evidence_level="fullval", sample_scope="5000of5000_val2017",
           candidates=len(rows), reference_ap=reference_ap["metrics"]["AP"])


def gpu_process_ids():
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    pids = set()
    for raw in result.stdout.splitlines():
        raw = raw.strip()
        if raw:
            try:
                pids.add(int(raw))
            except ValueError:
                return None
    return pids


class GPUProcessMonitor:
    def __init__(self, interval=10):
        self.interval = interval
        self.stop_event = threading.Event()
        self.other_pids = set()
        self.unavailable = False
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        while not self.stop_event.is_set():
            pids = gpu_process_ids()
            if pids is None:
                self.unavailable = True
            else:
                self.other_pids.update(pids - {os.getpid()})
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=self.interval + 1)
        pids = gpu_process_ids()
        if pids is None:
            self.unavailable = True
        else:
            self.other_pids.update(pids - {os.getpid()})
        if self.unavailable:
            return "UNKNOWN", sorted(self.other_pids)
        return ("OTHER_GPU_PROCESS_OBSERVED" if self.other_pids else "NO_OTHER_GPU_PROCESS_OBSERVED",
                sorted(self.other_pids))


def crossed_orders(variants: list[str], image_count: int, seed: int) -> list[list[str]]:
    if not variants or image_count < 1:
        raise ValueError("Crossed latency order needs variants and images")
    base = list(variants)
    random.Random(seed).shuffle(base)
    orders = []
    for index in range(image_count):
        shift = index % len(base)
        order = base[shift:] + base[:shift]
        if (index // len(base)) % 2:
            order = list(reversed(order))
        orders.append(order)
    return orders


def latency_round(cli):
    info = source_info(cli.source_run)
    if cli.round_index not in (1, 2, 3):
        raise ValueError("The frozen latency contract requires exactly rounds 1, 2 and 3")
    image_ids = read_id_list(cli.image_ids)
    if len(image_ids) != 500:
        raise ValueError("Latency round requires exactly the frozen 500-image ID set")
    if cli.warmup != 50:
        raise ValueError("The frozen latency contract requires 50 warmup images")
    if cli.warmup >= len(image_ids):
        raise ValueError("Warmup image count must be less than the measurement image count")
    if not set(image_ids).issubset(set(info["evaluation_image_ids"])):
        raise ValueError("Latency image IDs must be part of the fullval evaluation set")
    device = torch.device(cli.device)
    model, reference, args = load_reference(info, device)
    data = dataset(Path(info["coco"]), "val", args.resolution)
    if set(map(int, data.ids)) != set(info["evaluation_image_ids"]):
        raise ValueError("Current val2017 image IDs differ from the frozen study")
    _, postprocessors = build_criterion_and_postprocessors(args)
    postprocessor = postprocessors
    encoders = {"reference": reference}
    for candidate_id in info["candidate_ids"]:
        if candidate_id == "reference":
            continue
        _, candidate, _, _, _ = load_variant(cli.source_run, candidate_id, device)
        encoders[candidate_id] = candidate
    variants = list(encoders)
    index_by_id = {int(image_id): index for index, image_id in enumerate(data.ids)}
    decoded = {image_id: data._load_image(data.ids[index_by_id[image_id]]) for image_id in image_ids}
    transformed = {image_id: data._transforms(decoded[image_id].copy(), None)[0].unsqueeze(0).to(device)
                   for image_id in image_ids}
    warmup_ids = image_ids[:cli.warmup]
    wrapper = model.backbone[0].encoder

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def forward_once(variant, image_id):
        synchronize()
        started = time.perf_counter()
        encoders[variant](transformed[image_id])
        synchronize()
        return (time.perf_counter() - started) * 1000

    @torch.no_grad()
    def full_once(variant, image_id):
        wrapper.encoder = encoders[variant]
        image = decoded[image_id]
        synchronize()
        started = time.perf_counter()
        tensor, _ = data._transforms(image.copy(), None)
        outputs = model(tensor.unsqueeze(0).to(device))
        sizes = torch.tensor([[image.height, image.width]], device=device)
        result = postprocessor(outputs, sizes)[0]
        for value in result.values():
            value.detach().cpu()
        synchronize()
        return (time.perf_counter() - started) * 1000

    monitor = GPUProcessMonitor()
    monitor.start()
    started_utc = datetime.now(timezone.utc).isoformat()
    forward_rows, full_rows = [], []
    try:
        for image_id, order in zip(warmup_ids, crossed_orders(variants, len(warmup_ids), cli.round_index * 1000)):
            for variant in order:
                forward_once(variant, image_id)
        for image_id, order in zip(image_ids, crossed_orders(variants, len(image_ids), cli.round_index * 1000)):
            for order_index, variant in enumerate(order):
                forward_rows.append({"image_id": image_id, "variant": variant, "order": order_index,
                                     "elapsed_ms": forward_once(variant, image_id)})
        for image_id, order in zip(warmup_ids, crossed_orders(variants, len(warmup_ids), cli.round_index * 2000)):
            for variant in order:
                full_once(variant, image_id)
        for image_id, order in zip(image_ids, crossed_orders(variants, len(image_ids), cli.round_index * 2000)):
            for order_index, variant in enumerate(order):
                full_rows.append({"image_id": image_id, "variant": variant, "order": order_index,
                                  "elapsed_ms": full_once(variant, image_id)})
    finally:
        wrapper.encoder = reference
        concurrency_status, other_pids = monitor.stop()
    payload = {"run_id": info["run_id"], "budget_id": info["budget_id"],
               "round": cli.round_index, "model_scale": "dinov2_small", "evidence_level": "fullval",
               "evaluation_scope": "fullval_5000", "latency_sample_scope": "500of5000_val2017",
               "process_pid": os.getpid(), "started_utc": started_utc,
               "ended_utc": datetime.now(timezone.utc).isoformat(), "device": str(device),
               "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
               "precision": "FP32_TF32_disabled", "warmup_image_ids": warmup_ids,
               "image_ids": image_ids, "variant_ids": variants,
               "concurrency_status": concurrency_status, "other_gpu_process_ids": other_pids,
               "order_protocol": "balanced_cyclic_rotations_with_reversed_blocks_per_image",
               "forward_boundary": "device_input_tensor_to_four_encoder_outputs",
               "full_boundary": "decoded_image_to_cpu_postprocess_predictions",
               "forward": forward_rows, "full": full_rows}
    write_json(cli.output / "latency_round.json", payload)
    report(cli.output, "completed", budget=info["budget_id"], round=cli.round_index,
           concurrency_status=concurrency_status, variants=len(variants), images=len(image_ids))


def student_t_df2_interval(round_means: list[float], comparison_count: int) -> dict:
    """Exact two-sided Bonferroni t interval for the frozen three-process design (df=2)."""
    if len(round_means) != 3 or comparison_count < 1:
        return {"status": "NOT_EVALUABLE", "reason": "requires_three_independent_process_rounds"}
    if any(not math.isfinite(value) for value in round_means):
        return {"status": "NOT_EVALUABLE", "reason": "nonfinite_round_mean"}
    alpha = .05 / comparison_count
    quantile_probability = 1 - alpha / 2
    central_probability = 2 * quantile_probability - 1
    critical = math.sqrt(2) * central_probability / math.sqrt(1 - central_probability * central_probability)
    mean = statistics.mean(round_means)
    standard_error = statistics.stdev(round_means) / math.sqrt(len(round_means))
    margin = critical * standard_error
    return {"status": "EVALUABLE", "unit": "independent_process_round", "n": 3, "df": 2,
            "familywise_confidence": .95, "bonferroni_comparisons": comparison_count,
            "round_means_ms": round_means, "mean_ms": mean,
            "ci95_ms": [mean - margin, mean + margin], "critical_t": critical}


def round_samples(path: Path, expected_variants: list[str]):
    payload = read_json(path)
    if payload.get("concurrency_status") != "NO_OTHER_GPU_PROCESS_OBSERVED" or payload.get("other_gpu_process_ids"):
        raise ValueError(f"Concurrent GPU work was present or could not be excluded in {path}")
    if payload.get("variant_ids") != expected_variants or len(payload.get("image_ids", [])) != 500:
        raise ValueError(f"Variant or 500-image scope mismatch in {path}")
    if len(payload["image_ids"]) != len(set(payload["image_ids"])):
        raise ValueError(f"Duplicate image ID in {path}")
    parsed = {"forward": {}, "full": {}}
    for boundary in parsed:
        rows = payload.get(boundary)
        if not isinstance(rows, list) or len(rows) != len(expected_variants) * 500:
            raise ValueError(f"Incomplete {boundary} samples in {path}")
        by_image, by_variant = {}, {variant: {} for variant in expected_variants}
        for row in rows:
            image_id, variant, elapsed = row.get("image_id"), row.get("variant"), row.get("elapsed_ms")
            if variant not in by_variant or image_id not in payload["image_ids"]:
                raise ValueError(f"Unexpected {boundary} sample identity in {path}")
            if (not isinstance(elapsed, (int, float)) or not math.isfinite(float(elapsed)) or elapsed <= 0
                    or image_id in by_variant[variant]):
                raise ValueError(f"Invalid or duplicate {boundary} sample in {path}")
            by_variant[variant][image_id] = float(elapsed)
            by_image.setdefault(image_id, []).append(row)
        for image_id in payload["image_ids"]:
            ordered = by_image.get(image_id, [])
            orders = [row.get("order") for row in ordered]
            if (len(ordered) != len(expected_variants)
                    or any(type(order) is not int for order in orders)
                    or sorted(orders) != list(range(len(expected_variants)))
                    or sorted(row["variant"] for row in ordered) != sorted(expected_variants)):
                raise ValueError(f"Invalid or incomplete crossed order for image {image_id} in {path}")
        if any(len(by_variant[variant]) != 500 for variant in expected_variants):
            raise ValueError(f"Incomplete per-variant {boundary} coverage in {path}")
        parsed[boundary] = by_variant
    return payload, parsed


def compare_latency_rounds(round_payloads, parsed_rounds, variants, boundary):
    comparisons = list(itertools.combinations(variants, 2))
    comparison_count = len(comparisons)
    deltas = {}
    for left, right in comparisons:
        round_means = []
        for parsed in parsed_rounds:
            left_values, right_values = parsed[boundary][left], parsed[boundary][right]
            if set(left_values) != set(right_values):
                raise ValueError("Candidate pair image IDs differ within a timing round")
            round_means.append(statistics.mean(left_values[image_id] - right_values[image_id]
                                                for image_id in left_values))
        deltas[(left, right)] = student_t_df2_interval(round_means, comparison_count)
    winners = []
    for candidate in variants:
        beats_all = True
        for left, right in comparisons:
            interval = deltas[(left, right)]["ci95_ms"]
            if candidate == left and interval[1] >= 0:
                beats_all = False
            elif candidate == right and interval[0] <= 0:
                beats_all = False
        if beats_all:
            winners.append(candidate)
    descriptive = {}
    for variant in variants:
        values = [row["elapsed_ms"] for payload in round_payloads for row in payload[boundary]
                  if row["variant"] == variant]
        per_round = []
        for payload in round_payloads:
            samples = [row["elapsed_ms"] for row in payload[boundary] if row["variant"] == variant]
            per_round.append({"round": payload["round"], "mean_ms": statistics.mean(samples),
                              "p50_ms": statistics.median(samples), "p95_ms": percentile(samples, .95),
                              "sample_count": len(samples)})
        descriptive[variant] = {"all_rounds_mean_ms": statistics.mean(values),
                                "all_rounds_p50_ms": statistics.median(values),
                                "all_rounds_p95_ms": percentile(values, .95), "rounds": per_round}
    return {"status": "UNIQUE_FASTEST" if len(winners) == 1 else "NOT_EVALUABLE",
            "unique_fastest": winners[0] if len(winners) == 1 else None,
            "reason": None if len(winners) == 1 else "no_uniquely_identifiable_candidate_under_adjusted_intervals",
            "comparison_count": comparison_count,
            "descriptive": descriptive,
            "pairwise_candidate_minus_candidate_ci": [
                {"left": left, "right": right, **deltas[(left, right)]} for left, right in comparisons]}


def aggregate_budget_run(cli):
    """Server-side quality, paired-round latency comparison and final Markdown report."""
    budgets = []
    for ratio in cli.budget_ratios:
        root = cli.run_root / f"budget_{budget_token(ratio)}"
        source_run, ap_root = root / "study", root / "ap"
        try:
            info = source_info(source_run)
            if info.get("target_param_ratio") != ratio or info.get("budget_id") != budget_token(ratio):
                raise ValueError("Budget directory, requested ratio and study run metadata differ")
            expected_ids = info["evaluation_image_ids"]
            variants = info["candidate_ids"]
            ap_summary = read_json(ap_root / "summary.json")
            if ap_summary.get("evidence_level") != "fullval" or ap_summary.get("sample_scope") != "5000of5000_val2017":
                raise ValueError("AP matrix is not fullval")
            reference_record = read_json(ap_root / "reference" / "ap.json")
            reference_ap = reference_record["reference"]
            if (reference_ap.get("image_ids") != expected_ids or not reference_ap.get("full_coco_val2017")
                    or reference_record.get("source_run") != str(source_run.resolve())
                    or reference_record.get("fixed_decoder") is not True
                    or reference_record.get("recovery_state") != "unrecovered"
                    or reference_record.get("scoring_protocol") != SCORING_PROTOCOL
                    or reference_record.get("input_resolution") != info["resolution"]
                    or reference_record.get("precision") != info["precision"]):
                raise ValueError("Reference AP image set is not the frozen fullval set")
            if any(reference_ap.get(key) != value for key, value in
                   (("split", "val2017"), ("scale", "0-100"), ("max_dets", 100), ("sample_count", 5000))):
                raise ValueError("Reference AP metric contract mismatch")
            reference_value = reference_ap.get("metrics", {}).get("AP")
            if not isinstance(reference_value, (int, float)) or not math.isfinite(float(reference_value)):
                raise ValueError("Reference AP is missing or nonfinite")
            quality = []
            qualified_ids = ["reference"]
            for candidate_id in variants:
                if candidate_id == "reference":
                    continue
                payload = read_json(source_run / f"{candidate_id}.json")
                ap_result = read_json(ap_root / candidate_id / "ap.json")
                feature_ids = payload.get("evaluation_metrics", {}).get("image_ids")
                candidate_ap = ap_result.get("candidate_result", {})
                ref_ap = ap_result.get("reference", {})
                if feature_ids != expected_ids or candidate_ap.get("image_ids") != expected_ids:
                    raise ValueError(f"Feature/AP IDs differ for {candidate_id}")
                if (not candidate_ap.get("full_coco_val2017") or ap_result.get("recovery_state") != "unrecovered"
                        or not ap_result.get("fixed_decoder") or ap_result.get("scoring_protocol") != SCORING_PROTOCOL
                        or ap_result.get("source_run") != str(source_run.resolve())
                        or ap_result.get("input_resolution") != info["resolution"]
                        or ap_result.get("precision") != info["precision"]):
                    raise ValueError(f"AP protocol mismatch for {candidate_id}")
                if any(candidate_ap.get(key) != value for key, value in
                       (("split", "val2017"), ("scale", "0-100"), ("max_dets", 100), ("sample_count", 5000))):
                    raise ValueError(f"AP metric contract mismatch for {candidate_id}")
                if (ref_ap.get("image_ids") != expected_ids or not ref_ap.get("full_coco_val2017")
                        or ref_ap.get("metrics", {}).get("AP") != reference_value):
                    raise ValueError(f"Per-candidate reference AP record differs for {candidate_id}")
                if any(ref_ap.get(key) != value for key, value in
                       (("split", "val2017"), ("scale", "0-100"), ("max_dets", 100), ("sample_count", 5000))):
                    raise ValueError(f"Per-candidate reference AP metric contract mismatch for {candidate_id}")
                candidate_reference_value = ref_ap.get("metrics", {}).get("AP")
                candidate_value = candidate_ap.get("metrics", {}).get("AP")
                drop = ap_result.get("ap_drop_pp")
                if (not isinstance(candidate_reference_value, (int, float))
                        or not isinstance(candidate_value, (int, float))
                        or not math.isfinite(float(candidate_reference_value))
                        or not math.isfinite(float(candidate_value))
                        or candidate_reference_value != reference_value
                        or drop != reference_value - candidate_value):
                    raise ValueError(f"Invalid AP record for {candidate_id}")
                row = payload["row"]
                gate = candidate_gate(row, info["target_removed"], info["tolerance"],
                                      info["feature_limits"], metric_key="evaluation_output_nrmse_p95")
                budget_ok = gate["status"] == "ELIGIBLE"
                ap_ok = drop <= .5
                state = "QUALITY_ELIGIBLE" if budget_ok and ap_ok else "REJECTED"
                if state == "QUALITY_ELIGIBLE":
                    qualified_ids.append(candidate_id)
                quality.append({"candidate": candidate_id, "purpose": row["purpose"],
                                "encoder_param_reduction": row["encoder_param_reduction"],
                                "encoder_param_reduction_pct": row["encoder_param_reduction_pct"],
                                "full_model_param_reduction_pct": row["full_model_param_reduction_pct"],
                                "p_eff": row["p_eff"], "q_eff": row["q_eff"], "AP": candidate_value,
                                "AP_drop_pp": drop, "evaluation_output_nrmse_p95": row["evaluation_output_nrmse_p95"],
                                "budget_feature_gate": gate, "AP_gate": "PASS" if ap_ok else "FAIL",
                                "quality_state": state})

            latency_payloads, parsed_rounds, process_ids = [], [], set()
            latency_device_name = None
            for round_index in (1, 2, 3):
                payload, parsed = round_samples(root / f"latency_round_{round_index}" / "latency_round.json", variants)
                if (payload.get("round") != round_index or payload.get("run_id") != info["run_id"]
                        or payload.get("budget_id") != info["budget_id"]
                        or payload.get("model_scale") != "dinov2_small"
                        or payload.get("precision") != info["precision"]
                        or (latency_device_name is not None and payload.get("device_name") != latency_device_name)
                        or payload.get("image_ids") != read_json(
                            root / "latency_round_1" / "latency_round.json").get("image_ids")
                        or not set(payload["image_ids"]).issubset(set(expected_ids))):
                    raise ValueError("Latency rounds do not share a frozen image set or round identity")
                latency_device_name = payload.get("device_name")
                if not latency_device_name:
                    raise ValueError("Latency round device identity is missing")
                process_id = payload.get("process_pid")
                if type(process_id) is not int or process_id in process_ids:
                    raise ValueError("Latency rounds must come from three distinct process IDs")
                process_ids.add(process_id)
                latency_payloads.append(payload)
                parsed_rounds.append(parsed)
            contenders = ["reference"] + [candidate for candidate in qualified_ids if candidate != "reference"]
            timing = {}
            if len(contenders) < 2:
                timing = {boundary: {"status": "NOT_EVALUABLE", "reason": "no_quality_eligible_pruned_candidate"}
                          for boundary in ("forward", "full")}
            else:
                timing = {boundary: compare_latency_rounds(latency_payloads, parsed_rounds, contenders, boundary)
                          for boundary in ("forward", "full")}
                for boundary in ("forward", "full"):
                    winner = timing[boundary].get("unique_fastest")
                    if winner and winner != "reference":
                        pair = next((item for item in timing[boundary]["pairwise_candidate_minus_candidate_ci"]
                                     if item["left"] == winner and item["right"] == "reference"), None)
                        if pair is None:
                            pair = next((item for item in timing[boundary]["pairwise_candidate_minus_candidate_ci"]
                                         if item["left"] == "reference" and item["right"] == winner), None)
                            timing[boundary]["improved_vs_reference"] = pair["ci95_ms"][0] > 0 if pair else False
                        else:
                            timing[boundary]["improved_vs_reference"] = pair["ci95_ms"][1] < 0
                    else:
                        timing[boundary]["improved_vs_reference"] = False
            budgets.append({"budget_id": info["budget_id"], "source_run": str(source_run.resolve()),
                            "feature_protocol_id": info["feature_protocol_id"], "target_param_ratio": ratio,
                            "target_removed": info["target_removed"], "tolerance": info["tolerance"],
                            "feature_limits": info["feature_limits"], "reference_AP": reference_value,
                            "quality_candidates": quality, "latency_contenders": contenders,
                            "latency": timing, "search": info["finite_search"],
                            "latency_image_ids": latency_payloads[0]["image_ids"],
                            "evidence_paths": {"study": str(source_run.resolve()),
                                               "ap_matrix": str(ap_root.resolve()),
                                               "latency_rounds": [str((root / f"latency_round_{index}").resolve())
                                                                  for index in (1, 2, 3)]}})
        except (OSError, KeyError, TypeError, ValueError) as error:
            budgets.append({"budget_id": budget_token(ratio), "target_param_ratio": ratio,
                            "status": "NOT_EVALUABLE", "reason": str(error)})

    summary = {"run_id": cli.run_id, "model_scale": "dinov2_small", "evidence_level": "fullval",
               "sample_scope": {"feature_and_ap": "5000of5000_val2017",
                                "latency": "500of5000_val2017_x_3_independent_processes"},
               "device_scope": "requested server device; per-round device/environment in raw records",
               "latency_inference": "paired image differences averaged within each independent process round; two-sided Student-t df=2; Bonferroni familywise 95% across eligible-candidate pairs; interval interpretation assumes the three round means are suitable for this t model and is limited by n=3",
               "AP_gate_drop_pp": .5, "budgets": budgets, "user_acceptance": "PENDING",
               "commands_path": str((cli.run_root / "commands.txt").resolve()),
               "exit_codes_path": str((cli.run_root / "exit_codes.tsv").resolve()),
               "manifest_path": str((cli.run_root / "manifest.txt").resolve())}
    write_json(cli.output / "summary.json", summary)
    lines = [f"# Stage 1 budget mechanism report — {cli.run_id}", "",
             "Evidence: DINOv2 Small; full COCO val2017 feature/AP scope 5,000/5,000; latency scope 500/5,000 across three independent processes.",
             "All AP comparisons use the fixed, unrecovered Decoder. Feature limits and budgets are reported from the frozen run inputs.",
              "Latency intervals use paired image differences summarized per independent process round, a two-sided Student-t interval (df=2), and Bonferroni familywise 95% correction across eligible candidate pairs. This assumes the three round means suit the t model; inference is limited by three rounds.",
             f"Run manifest: `{summary['manifest_path']}`.", f"Commands: `{summary['commands_path']}`.",
             f"Exit-code summary: `{summary['exit_codes_path']}` (includes this final aggregation step after the report is written).", ""]
    for budget in budgets:
        lines.extend([f"## {budget['budget_id']} ({budget['target_param_ratio']:.4%} Encoder parameter target)", ""])
        if budget.get("status") == "NOT_EVALUABLE":
            lines.extend([f"Status: NOT_EVALUABLE — {budget['reason']}", ""])
            continue
        lines.extend([f"Target removed: {budget['target_removed']} parameters; tolerance: {budget['tolerance']}.",
                      f"Reference AP: {budget['reference_AP']:.4f} (0–100 scale).",
                      f"Evidence paths: study `{budget['evidence_paths']['study']}`, AP `{budget['evidence_paths']['ap_matrix']}`, "
                      f"latency rounds `{', '.join(budget['evidence_paths']['latency_rounds'])}`.",
                      "", "| Candidate | Type | Encoder removed | Encoder % | Full model % | AP | AP drop (pp) | Feature P95 [0..3] | Quality |",
                      "|---|---|---:|---:|---:|---:|---:|---|---|"])
        for row in budget["quality_candidates"]:
            lines.append(f"| {row['candidate']} | {row['purpose']} | {row['encoder_param_reduction']} | "
                         f"{row['encoder_param_reduction_pct']:.4f}% | {row['full_model_param_reduction_pct']:.4f}% | "
                         f"{row['AP']:.4f} | {row['AP_drop_pp']:.4f} | "
                         f"{row['evaluation_output_nrmse_p95']} | {row['quality_state']} |")
        lines.extend(["", f"Latency contenders: {', '.join(budget['latency_contenders'])}."])
        for boundary in ("forward", "full"):
            result = budget["latency"][boundary]
            if result.get("status") == "NOT_EVALUABLE":
                lines.append(f"- {boundary}: NOT_EVALUABLE — {result['reason']}")
            else:
                lines.append(f"- {boundary}: {result['status']}; unique fastest={result['unique_fastest']}; "
                             f"improved vs reference={result.get('improved_vs_reference', False)}.")
                for candidate, metrics in result["descriptive"].items():
                    lines.append(f"  - {candidate}: mean/P50/P95={metrics['all_rounds_mean_ms']:.4f}/"
                                 f"{metrics['all_rounds_p50_ms']:.4f}/{metrics['all_rounds_p95_ms']:.4f} ms.")
        lines.append("")
    lines.extend(["## Scope and disposition", "",
                  "This report is a server-side aggregation of the same run's fullval quality/AP records and three crossed process rounds. "
                  "A NOT_EVALUABLE latency ranking is not replaced by a point estimate or tie-break. Results remain pending user acceptance and do not establish Raspberry Pi 5 performance.", ""])
    (cli.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    report(cli.output, "completed", evidence_level="fullval", budgets=len(budgets),
           user_acceptance="PENDING", report="report.md")


def calibrate(cli):
    info = source_info(cli.source_run)
    summary = read_json(cli.source_run / "summary.json")
    rows = {row["candidate"]: row for row in summary["candidates"]}
    calibration_ids = [info.get("aliases", {}).get(label, label) for label in cli.calibration_candidates]
    joint_ids = [info.get("aliases", {}).get(label, label) for label in cli.joint_candidates]
    if (not calibration_ids or not joint_ids or len(set(calibration_ids)) != len(calibration_ids)
            or len(set(joint_ids)) != len(joint_ids) or set(calibration_ids) & set(joint_ids)):
        raise ValueError("Calibration and joint-review candidate lists must be nonempty, unique and separate")
    quality = {}
    for path in cli.quality_files:
        item = read_json(path)
        if (item.get("source_run") != str(cli.source_run.resolve()) or item.get("scoring_protocol") != SCORING_PROTOCOL
                or item.get("recovery_state") != "unrecovered" or item.get("input_resolution") != info["resolution"]
                or item.get("precision") != info["precision"] or not item.get("fixed_decoder")):
            raise ValueError("Calibration quality source/state/model/protocol differs")
        if (item["reference"]["image_ids"] != info["evaluation_image_ids"]
                or item["candidate_result"]["image_ids"] != info["evaluation_image_ids"]):
            raise ValueError("Calibration feature and quality image sets must match")
        for result in (item["reference"], item["candidate_result"]):
            if (result.get("scale") != "0-100" or result.get("max_dets") != 100
                    or result.get("split") != "val2017" or result.get("sample_count") != len(info["evaluation_image_ids"])):
                raise ValueError("Calibration requires the same COCO AP scale, maxDets, split and sample count")
        reference_ap, candidate_ap = item["reference"]["metrics"]["AP"], item["candidate_result"]["metrics"]["AP"]
        if reference_ap is None or candidate_ap is None:
            if item.get("ap_drop_pp") is not None:
                raise ValueError("Undefined AP cannot have a measured AP drop")
        elif (not all(math.isfinite(float(value)) and 0 <= value <= 100 for value in (reference_ap, candidate_ap))
              or item.get("ap_drop_pp") != reference_ap - candidate_ap):
            raise ValueError("Calibration AP drop must equal the finite reference/candidate AP difference")
        if item["candidate"] in quality:
            raise ValueError("Duplicate quality record")
        quality[item["candidate"]] = item
    for label in set(calibration_ids + joint_ids):
        if label not in rows or label not in quality or quality[label]["ap_drop_pp"] is None:
            raise ValueError(f"Calibration candidate/quality missing: {label}")
        values = rows[label].get("evaluation_output_nrmse_p95")
        if not isinstance(values, list) or len(values) != 4 or any(not math.isfinite(float(value)) or value < 0 for value in values):
            raise ValueError("Calibration needs four finite nonnegative P95 measurements")
    accepted = [label for label in calibration_ids if quality[label]["ap_drop_pp"] <= .5]
    if not accepted:
        write_json(cli.output / "calibration.json", {"status": "NOT_EVALUABLE", "reason": "no_quality_acceptable_calibration_candidate"})
        return
    epsilon = [max(rows[label]["evaluation_output_nrmse_p95"][index] for label in accepted) for index in range(4)]
    review = [{"candidate": label, "feature_eligible": all(value <= limit for value, limit in zip(
        rows[label]["evaluation_output_nrmse_p95"], epsilon)), "ap_drop_pp": quality[label]["ap_drop_pp"]} for label in joint_ids]
    supported = any(row["feature_eligible"] and row["ap_drop_pp"] <= .5 for row in review)
    contradicted = any(row["feature_eligible"] and row["ap_drop_pp"] > .5 for row in review)
    frozen = cli.freeze and supported and not contradicted
    protocol = {"protocol_id": cli.protocol_id, "scoring_protocol": SCORING_PROTOCOL, "limits": epsilon,
                "frozen": frozen, "source_run": str(cli.source_run.resolve()), "target_removed": info["target_removed"],
                "tolerance": info["tolerance"], "evaluation_state": "unrecovered", "percentile": info["percentile"],
                "calibration_split": info["evaluation_split"], "calibration_image_ids": info["evaluation_image_ids"],
                "selection_split": info["selection_split"], "selection_image_ids": info["selection_image_ids"],
                "input_resolution": info["resolution"], "precision": info["precision"],
                "calibration_candidate_ids": calibration_ids, "accepted_candidate_ids": accepted, "joint_review": review,
                "proposal_rule": "per_output_max_of_quality_acceptable_calibration_candidates_then_joint_review",
                "quality_criterion": "unrecovered_same_set_AP_drop_pp<=0.5",
                "evidence_level": "SUBSET_CALIBRATION" if not all(quality[label]["reference"]["full_coco_val2017"] for label in quality) else "FULL_SET_CALIBRATION",
                "final_val2017_contains_calibration_images": True, "user_acceptance": "PENDING"}
    write_json(cli.output / "protocol.json", protocol)
    write_json(cli.output / "calibration.json", {"status": "FROZEN" if frozen else "REVIEW_REQUIRED", "protocol": protocol})


def select(cli):
    info = source_info(cli.source_run)
    protocol = read_json(cli.protocol)
    aggregate = read_json(cli.latency_summary)
    budget = next((row for row in aggregate.get("budgets", []) if row.get("budget_id") == cli.budget_id), None)
    if (protocol.get("frozen") is not True or protocol.get("scoring_protocol") != SCORING_PROTOCOL
            or protocol.get("source_run") != str(cli.source_run.resolve())
            or protocol.get("protocol_id") != info.get("feature_protocol_id")
            or protocol.get("evaluation_state") != "unrecovered"
            or protocol.get("target_removed") != info["target_removed"] or protocol.get("tolerance") != info["tolerance"]
            or protocol.get("calibration_image_ids") != info["evaluation_image_ids"]
            or protocol.get("calibration_split") != "val2017"
            or protocol.get("selection_image_ids") != info["selection_image_ids"]
            or protocol.get("selection_split") != info["selection_split"]
            or protocol.get("input_resolution") != info["resolution"] or protocol.get("precision") != info["precision"]
            or protocol.get("percentile") != info["percentile"]
            or budget is None or budget.get("source_run") != str(cli.source_run.resolve())
            or aggregate.get("run_id") != info.get("run_id")):
        raise ValueError("A matching frozen unrecovered feature protocol is required")
    decision = latency_winner_decision(budget, cli.budget_id, protocol["protocol_id"])
    write_json(cli.output / "selection.json", decision)
    write_json(cli.output / "protocol.json", protocol)
    if decision["selected_candidate"] is None:
        return
    model, backbone, args, _, payload = load_variant(cli.source_run, decision["selected_candidate"], torch.device(cli.device))
    checkpoint = {"state_dict": {key: value.detach().cpu() for key, value in backbone.state_dict().items()},
                  "ledger": payload["ledger"], "candidate": decision["selected_candidate"],
                  "source_run": str(cli.source_run.resolve()), "scoring_protocol": SCORING_PROTOCOL,
                  "feature_protocol": protocol, "frozen_structure": True, "recovery_state": "unrecovered",
                  "latency_aggregate": str(cli.latency_summary.resolve()), "budget_id": cli.budget_id,
                  "resolution": args.resolution, "user_acceptance": "PENDING"}
    torch.save(checkpoint, cli.output / "selected_encoder.pth")
    # Exercise the actual exported file through the same restore path used by AP/recovery.
    restored_model, restored, _, _, _ = load_variant(cli.source_run, decision["selected_candidate"], torch.device(cli.device), cli.output / "selected_encoder.pth")
    image = next(images(dataset(Path(info["coco"]), "val", args.resolution), 1))[1].unsqueeze(0).to(cli.device)
    with torch.no_grad():
        if any(not torch.equal(a, b) for a, b in zip(backbone(image)[0], restored(image)[0])):
            raise ValueError("Exported checkpoint reconstruction differs")
    write_json(cli.output / "export_check.json", {"status": "MATCH", "user_acceptance": "PENDING"})


def latency_winner_decision(budget: dict, budget_id: str, protocol_id: str) -> dict:
    forward = budget.get("latency", {}).get("forward", {})
    full = budget.get("latency", {}).get("full", {})
    candidate_id = forward.get("unique_fastest")
    quality_row = next((row for row in budget.get("quality_candidates", [])
                        if row.get("candidate") == candidate_id and row.get("quality_state") == "QUALITY_ELIGIBLE"), None)
    selected = (candidate_id if candidate_id and candidate_id != "reference"
                and forward.get("status") == "UNIQUE_FASTEST" and full.get("status") == "UNIQUE_FASTEST"
                and full.get("unique_fastest") == candidate_id
                and forward.get("improved_vs_reference") is True and full.get("improved_vs_reference") is True
                and quality_row is not None else None)
    return {"status": "SELECTED" if selected else "NOT_EVALUABLE", "selected_candidate": selected,
            "reason": None if selected else "requires_same_quality_eligible_unique_winner_on_forward_and_full_with_reference_gain",
            "budget_id": budget_id, "forward_latency": forward, "full_latency": full,
            "quality_record": quality_row, "protocol_id": protocol_id}


def recover(cli):
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    if (checkpoint.get("frozen_structure") is not True or checkpoint.get("recovery_state") != "unrecovered"
            or checkpoint.get("feature_protocol", {}).get("frozen") is not True):
        raise ValueError("Recovery requires a frozen unrecovered selected checkpoint")
    config = read_json(cli.recovery_config)
    required = {"epochs", "lr_encoder", "weight_decay", "train_image_ids", "trainable_scope", "model_mode"}
    if not required <= set(config) or config["trainable_scope"] != "encoder_only" or config["model_mode"] != "eval":
        raise ValueError("Recovery contract needs epochs/lr/weight_decay/image IDs, encoder_only and eval mode")
    if (type(config["epochs"]) is not int or config["epochs"] < 1 or not config["train_image_ids"]
            or not math.isfinite(float(config["lr_encoder"])) or config["lr_encoder"] <= 0
            or not math.isfinite(float(config["weight_decay"])) or config["weight_decay"] < 0):
        raise ValueError("Recovery budget and optimizer values are invalid")
    if len(set(config["train_image_ids"])) != len(config["train_image_ids"]):
        raise ValueError("Recovery image IDs must be unique")
    device = torch.device(cli.device)
    model, backbone, args, info, payload = load_variant(cli.source_run, checkpoint["candidate"], device, cli.checkpoint)
    train = dataset(Path(info["coco"]), "train", args.resolution)
    positions = {image_id: index for index, image_id in enumerate(train.ids)}
    if any(image_id not in positions for image_id in config["train_image_ids"]):
        raise ValueError("Recovery image ID is absent from train2017")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    # Eval mode keeps the original Decoder/Pair behavior; gradients are still enabled.
    model.eval()
    criterion, _ = build_criterion_and_postprocessors(args)
    criterion.eval()
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=config["lr_encoder"], weight_decay=config["weight_decay"])
    val = dataset(Path(info["coco"]), "val", args.resolution)
    reference_model, reference, _ = load_reference(info, device)
    before = feature_metrics(reference, backbone, val, len(info["evaluation_image_ids"]), device)
    if before["image_ids"] != info["evaluation_image_ids"]:
        raise ValueError("Recovery evaluation image IDs differ from the frozen source run")
    del reference_model
    write_json(cli.output / "recovery_contract.json", {**config, "optimizer": "AdamW", "schedule": "constant_lr",
              "batch_size": 1, "source_run": str(cli.source_run.resolve()), "candidate": checkpoint["candidate"],
              "decoder_updates": False, "user_acceptance": "PENDING"})
    steps = 0
    with (cli.output / "recovery_losses.jsonl").open("w", encoding="utf-8") as stream:
        for epoch in range(config["epochs"]):
            for image_id in config["train_image_ids"]:
                image, target = train[positions[image_id]]
                target = {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
                optimizer.zero_grad(set_to_none=True)
                loss_dict = criterion(model(image.unsqueeze(0).to(device), [target]), [target])
                loss = sum(value * criterion.weight_dict[key] for key, value in loss_dict.items() if key in criterion.weight_dict)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite recovery loss")
                loss.backward()
                optimizer.step()
                steps += 1
                stream.write(json.dumps({"epoch": epoch, "step": steps, "image_id": image_id, "loss": float(loss.detach())}) + "\n")
                stream.flush()
            report(cli.output, "recovering", epoch=epoch + 1, epochs=config["epochs"], steps=steps)
    after = feature_metrics(reference, backbone, val, len(info["evaluation_image_ids"]), device)
    checkpoint.update({"state_dict": {key: value.detach().cpu() for key, value in backbone.state_dict().items()},
                       "recovery_state": "recovered", "recovery_config": config, "optimizer_steps": steps})
    torch.save(checkpoint, cli.output / "recovered_encoder.pth")
    write_json(cli.output / "feature_before_after.json", {"before": before, "after": after, "steps": steps,
              "scoring_protocol": SCORING_PROTOCOL, "user_acceptance": "PENDING"})


@tracked_entrypoint("run_encoder_motivation")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    motivation = sub.add_parser("motivate", help="Run the approved <=15 fixed Small candidates")
    motivation.add_argument("--weights", type=Path, required=True)
    motivation.add_argument("--coco", type=Path, required=True)
    motivation.add_argument("--target-param-ratio", type=float, default=.10)
    motivation.add_argument("--tolerance", type=int, default=PARAMETER_TOLERANCE)
    motivation.add_argument("--gradient-images", type=int, default=2)
    motivation.add_argument("--selection-images", type=int, default=4)
    motivation.add_argument("--evaluation-images", type=int, default=32)
    motivation.add_argument("--warmup", type=int, default=20)
    motivation.add_argument("--latency-pairs", type=int, default=60)
    calibration = sub.add_parser("calibrate", help="Propose four thresholds and jointly review AP records")
    calibration.add_argument("--quality-files", type=Path, nargs="+", required=True)
    calibration.add_argument("--calibration-candidates", nargs="+", required=True)
    calibration.add_argument("--joint-candidates", nargs="+", required=True)
    calibration.add_argument("--protocol-id", required=True)
    calibration.add_argument("--freeze", action="store_true")
    selection = sub.add_parser("select", help="Apply a frozen four-output protocol and export a winner")
    selection.add_argument("--protocol", type=Path, required=True)
    selection.add_argument("--latency-summary", type=Path, required=True,
                            help="Server aggregate with a unique quality-eligible winner on both boundaries")
    selection.add_argument("--budget-id", required=True)
    recovery = sub.add_parser("recover", help="Recover a selected Encoder using an explicit budget")
    recovery.add_argument("--checkpoint", type=Path, required=True)
    recovery.add_argument("--recovery-config", type=Path, required=True)
    quality = sub.add_parser("ap", help="Evaluate the original fixed Decoder before/after Encoder cuts")
    quality.add_argument("--candidate", required=True)
    quality.add_argument("--checkpoint", type=Path)
    quality.add_argument("--image-limit", type=int, default=0, help="0 means the full val2017 set")
    budget = sub.add_parser("budget-plan", help="Build one fullval-screened fixed/uniform/adaptive budget matrix")
    budget.add_argument("--weights", type=Path, required=True)
    budget.add_argument("--coco", type=Path, required=True)
    budget.add_argument("--target-param-ratio", type=float, required=True)
    budget.add_argument("--tolerance", type=int, default=PARAMETER_TOLERANCE)
    budget.add_argument("--scoring-image-ids", type=Path, required=True,
                        help="Frozen JSON array of unique train2017 image IDs")
    budget.add_argument("--feature-protocol", type=Path, required=True,
                        help="Matching frozen fullval calibrate/protocol.json; proposed or bare thresholds are rejected")
    budget.add_argument("--reuse-scores", type=Path,
                        help="scores.pth from a prior study with the same weights, scoring protocol and image list")
    budget.add_argument("--score-batch-size", type=int, default=1,
                        help="Images per SNP scoring forward; scores remain per-image means (1 is the frozen protocol)")
    ap_matrix_parser = sub.add_parser("ap-matrix", help="Run reference plus every budget candidate on full val2017")
    ap_matrix_parser.add_argument("--reuse-reference-ap", type=Path,
                                  help="ap.json of the unmodified-Decoder reference measured on the same frozen fullval set")
    latency = sub.add_parser("latency-round", help="Run one independent crossed 500-image server latency process")
    latency.add_argument("--image-ids", type=Path, required=True)
    latency.add_argument("--round-index", type=int, choices=(1, 2, 3), required=True)
    latency.add_argument("--warmup", type=int, required=True)
    aggregate = sub.add_parser("aggregate", help="Aggregate fullval quality and three latency processes on the server")
    aggregate.add_argument("--run-root", type=Path, required=True)
    aggregate.add_argument("--budget-ratios", type=float, nargs="+", required=True)
    stability = sub.add_parser("score-stability", help="Compare explicit 100/200/500 train-score runs at one budget")
    stability.add_argument("--source-runs", type=Path, nargs=3, required=True,
                            help="Study directories ordered as the 100, 200 and 500 scoring-image runs")
    for name, mode in (("motivate", motivation), ("calibrate", calibration), ("select", selection),
                       ("recover", recovery), ("ap", quality), ("budget-plan", budget),
                       ("ap-matrix", ap_matrix_parser), ("latency-round", latency), ("aggregate", aggregate),
                       ("score-stability", stability)):
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--device", default="cuda")
        mode.add_argument("--run-id", required=name in {"budget-plan", "ap-matrix", "latency-round", "aggregate", "score-stability"},
                          default=None)
        if name not in {"motivate", "budget-plan", "aggregate", "score-stability"}:
            mode.add_argument("--source-run", type=Path, required=True)
    cli = parser.parse_args()
    cli.run_id = cli.run_id or datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S") + "_small_" + cli.mode
    if cli.output.exists():
        parser.error("Output must be a new directory; existing artifacts are never overwritten")
    if cli.mode == "motivate":
        validate_budget(cli.target_param_ratio, cli.tolerance)
        if not cli.weights.is_file() or not cli.coco.is_dir():
            parser.error("Weights file and COCO root must exist")
        if min(cli.gradient_images, cli.selection_images, cli.evaluation_images, cli.latency_pairs) < 1 or cli.warmup < 0:
            parser.error("Image/timing counts must be positive; warmup must be nonnegative")
    if cli.mode == "budget-plan":
        validate_budget(cli.target_param_ratio, cli.tolerance)
        if (not cli.weights.is_file() or not cli.coco.is_dir() or not cli.scoring_image_ids.is_file()
                or not cli.feature_protocol.is_file()):
            parser.error("Weights, COCO root, scoring IDs and frozen feature protocol are required")
        if cli.score_batch_size < 1:
            parser.error("Score batch size must be a positive integer")
        if cli.reuse_scores is not None and not cli.reuse_scores.is_file():
            parser.error("Reused scores file does not exist")
        try:
            if len(read_id_list(cli.scoring_image_ids)) not in {100, 200, 500}:
                parser.error("Scoring image ID list must contain exactly 100, 200 or 500 unique train2017 IDs")
        except (OSError, ValueError, TypeError) as error:
            parser.error(f"Invalid scoring image ID list: {error}")
    if cli.mode == "latency-round":
        if not cli.image_ids.is_file() or cli.warmup != 50:
            parser.error("A frozen latency image ID list and exactly 50 warmup images are required")
    if cli.mode == "ap-matrix" and cli.reuse_reference_ap is not None and not cli.reuse_reference_ap.is_file():
        parser.error("Reused reference AP file does not exist")
    if cli.mode == "aggregate":
        if (not cli.run_root.is_dir() or not cli.budget_ratios or
                len(cli.budget_ratios) != len(set(cli.budget_ratios))):
            parser.error("Run root and unique budget ratios are required")
        for ratio in cli.budget_ratios:
            try:
                validate_budget(ratio, PARAMETER_TOLERANCE)
            except ValueError as error:
                parser.error(str(error))
    if cli.mode == "ap" and cli.image_limit < 0:
        parser.error("AP image limit must be nonnegative")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cli.output.mkdir(parents=True)
    write_json(cli.output / "command.json", {"run_id": cli.run_id, "command": sys.argv,
              "time_zone": "Asia/Shanghai", "user_acceptance": "PENDING"})
    try:
        report(cli.output, "running", mode=cli.mode, run_id=cli.run_id)
        {"motivate": motivate, "calibrate": calibrate, "select": select, "recover": recover, "ap": ap,
         "budget-plan": budget_plan, "ap-matrix": ap_matrix, "latency-round": latency_round,
          "aggregate": aggregate_budget_run, "score-stability": score_stability}[cli.mode](cli)
        report(cli.output, "completed", mode=cli.mode, user_acceptance="PENDING")
    except BaseException as error:
        report(cli.output, "failed", error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
