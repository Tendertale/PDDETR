"""Exploratory, reproducible RF-DETR Medium Encoder pruning probe.

Uses train2017 only for NViT-style detection-gradient and SNP rankings; reports
unretrained feature distortion on separate val2017 images. No acceptance gate,
full COCO AP, Raspberry Pi timing, or whole-model FLOP claim is made here.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import statistics
import sys
import time
import traceback
from collections.abc import Iterable
from pathlib import Path

import torch

from rfdetr.config import RFDETRMediumConfig, RFDETRNanoConfig
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms
from rfdetr.main import populate_args
from rfdetr.models import build_criterion_and_postprocessors, build_model
from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersBackbone
from rfdetr.models.backbone.encoder_pruning import (
    count_encoder_parameters,
    encoder_macs,
    feature_difference,
    plan_from_ledger,
    prune_encoder,
)
from rfdetr.models.backbone.encoder_scores import (
    nvit_style_group_scores,
    snp_qk_scores,
    snp_qk_scores_layers,
    snp_value_scores,
)
from rfdetr.models.backbone.encoder_motivation import percentile, summarize_outputs
from rfdetr.util.experiment_tracking import log_event, tracked_entrypoint


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def report(output: Path, phase: str, **data: object) -> None:
    payload = {"phase": phase, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **data}
    log_event(phase, payload)
    write_json(output / "status.json", payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_detector(weights: Path, device: torch.device, *, family: str = "rfdetr_medium"):
    if family not in {"rfdetr_medium", "rfdetr_nano"}:
        raise ValueError(f"Unsupported model family: {family!r}")
    config_cls = RFDETRNanoConfig if family == "rfdetr_nano" else RFDETRMediumConfig
    config = config_cls(pretrain_weights=str(weights), device=device.type)
    args = populate_args(**config.model_dump())
    model = build_model(args)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    incompatible = model.load_state_dict(state, strict=False)
    encoder_missing = [key for key in incompatible.missing_keys if key.startswith("backbone.0.encoder.encoder.")]
    encoder_unexpected = [key for key in incompatible.unexpected_keys if key.startswith("backbone.0.encoder.encoder.")]
    if encoder_missing or encoder_unexpected:
        raise RuntimeError(f"Encoder checkpoint mismatch: missing={encoder_missing[:8]}, unexpected={encoder_unexpected[:8]}")
    backbone = model.backbone[0].encoder.encoder
    if not isinstance(backbone, WindowedDinov2WithRegistersBackbone):
        raise TypeError(f"Unexpected Encoder type: {type(backbone).__name__}")
    model.to(device).eval()
    return model, backbone, args, {"missing": incompatible.missing_keys, "unexpected": incompatible.unexpected_keys}


def dataset(root: Path, split: str, resolution: int) -> CocoDetection:
    return CocoDetection(
        root / f"{split}2017",
        root / "annotations" / f"instances_{split}2017.json",
        transforms=make_coco_transforms("val_speed", resolution),
    )


def images(data: CocoDetection, count: int):
    for index in range(min(count, len(data))):
        image, target = data[index]
        yield int(target["image_id"]), image, target


def images_by_ids(data: CocoDetection, image_ids: list[int]):
    if len(image_ids) != len(set(image_ids)) or not image_ids:
        raise ValueError("Image ID list must be nonempty and unique")
    lookup = {int(image_id): index for index, image_id in enumerate(data.ids)}
    missing = [image_id for image_id in image_ids if image_id not in lookup]
    if missing:
        raise ValueError(f"Image IDs missing from dataset: {missing[:8]}")
    for image_id in image_ids:
        image, target = data[lookup[image_id]]
        actual_id = int(target["image_id"])
        if actual_id != image_id:
            raise ValueError(f"Dataset ID mapping changed for image {image_id}")
        yield image_id, image, target


@torch.no_grad()
def structured_runtime_check(backbone, image: torch.Tensor, device):
    """Exercise unequal QK/V widths and strict state reconstruction."""
    attention = backbone.encoder.layer[0].attention.attention
    qk_width = attention.qk_head_size - 8
    value_width = attention.value_head_size - 4
    plan = {0: {"qk": [list(range(qk_width)) for _ in range(attention.num_attention_heads)],
                "v": [list(range(value_width)) for _ in range(attention.num_attention_heads)]}}
    candidate = copy.deepcopy(backbone).eval()
    ledger = prune_encoder(candidate, plan)
    restored = copy.deepcopy(backbone).eval()
    prune_encoder(restored, plan_from_ledger(ledger))
    restored.load_state_dict(candidate.state_dict(), strict=True)
    tensor = image.unsqueeze(0).to(device)
    candidate_features = candidate(tensor)[0]
    restored_features = restored(tensor)[0]
    reference_features = backbone(tensor)[0]
    if len(candidate_features) != len(reference_features) or any(
        a.shape != b.shape or not torch.allclose(a, c, atol=0, rtol=0)
        for a, b, c in zip(candidate_features, reference_features, restored_features)
    ):
        raise RuntimeError("Unequal QK/V forward or strict reconstruction failed")
    return {"qk_width": qk_width, "value_width": value_width,
            "parameters_removed": ledger[0]["parameters_removed"]}


def gradient_scores(model, backbone, args, train_data, count: int, device, output: Path,
                    image_ids: list[int] | None = None):
    requested_image_ids = image_ids
    criterion, _ = build_criterion_and_postprocessors(args)
    criterion.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    totals = None
    image_ids = []
    losses = []
    selected = images(train_data, count) if requested_image_ids is None else images_by_ids(train_data, requested_image_ids)
    total = count if requested_image_ids is None else len(requested_image_ids)
    for image_id, image, target in selected:
        model.zero_grad(set_to_none=True)
        target = {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
        output_dict = model(image.unsqueeze(0).to(device), [target])
        loss_dict = criterion(output_dict, [target])
        loss = sum(value * criterion.weight_dict[key] for key, value in loss_dict.items() if key in criterion.weight_dict)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite detection loss for image {image_id}")
        loss.backward()
        current = [nvit_style_group_scores(layer) for layer in backbone.encoder.layer]
        if totals is None:
            totals = [{key: value.cpu().clone() for key, value in block.items()} for block in current]
        else:
            for stored, block in zip(totals, current):
                for key, value in block.items():
                    stored[key] += value.cpu()
        image_ids.append(image_id)
        losses.append(float(loss.detach().cpu()))
        report(output, "gradient_calibration", completed=len(image_ids), total=total)
        del output_dict, loss_dict, loss
    if not image_ids:
        raise ValueError("No train2017 calibration images")
    for block in totals:
        for key in block:
            block[key] /= len(image_ids)
    model.zero_grad(set_to_none=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return totals, image_ids, losses


@torch.no_grad()
def attention_scores(backbone, image: torch.Tensor | Iterable[torch.Tensor], device, output: Path,
                     batch_size: int = 1):
    if batch_size < 1:
        raise ValueError("Score batch size must be a positive integer")
    activations = {}
    hooks = []
    for layer_index, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        for name in ("query", "key"):
            def capture(_module, _input, result, index=layer_index, kind=name):
                activations[(index, kind)] = result.detach()
            hooks.append(getattr(attn, name).register_forward_hook(capture))
    score_images = [image] if torch.is_tensor(image) else list(image)
    qk_accumulators = [None] * len(backbone.encoder.layer)
    rank_rows = [[] for _ in backbone.encoder.layer]
    image_count = 0
    try:
        for start in range(0, len(score_images), batch_size):
            chunk = score_images[start:start + batch_size]
            activations.clear()
            backbone(torch.cat([item.unsqueeze(0) for item in chunk]).to(device))
            queries, keys = [], []
            for layer_index, layer in enumerate(backbone.encoder.layer):
                attn = layer.attention.attention
                def reshape(value):
                    sequences, tokens, _ = value.shape
                    return value.reshape(sequences, tokens, attn.num_attention_heads, attn.qk_head_size).permute(0, 2, 1, 3)
                queries.append(reshape(activations.pop((layer_index, "query"))))
                keys.append(reshape(activations.pop((layer_index, "key"))))
            # One batched SVD covers every layer's matrices instead of one call per layer;
            # the per-matrix arithmetic is unchanged, so the scores are layer-equivalent.
            chunk_scores, chunk_ranks = snp_qk_scores_layers(queries, keys)
            for layer_index, (score, rank) in enumerate(zip(chunk_scores, chunk_ranks)):
                score = score.cpu() * len(chunk)
                qk_accumulators[layer_index] = score if qk_accumulators[layer_index] is None else qk_accumulators[layer_index] + score
                rank_rows[layer_index].append(rank.cpu())
            image_count += len(chunk)
    finally:
        for hook in hooks:
            hook.remove()
    if image_count == 0:
        raise ValueError("SNP attention scoring requires at least one image")
    qk_scores, v_scores, ranks = [], [], []
    for layer_index, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        qk_scores.append(qk_accumulators[layer_index] / image_count)
        v_scores.append(snp_value_scores(attn.value.weight, attn.num_attention_heads).cpu())
        ranks.append({"block": layer_index, "min": min(int(row.min()) for row in rank_rows[layer_index]),
                      "max": max(int(row.max()) for row in rank_rows[layer_index]),
                      "image_count": image_count})
        report(output, "snp_calibration", completed=layer_index + 1, total=len(backbone.encoder.layer))
    return qk_scores, v_scores, ranks


def make_plan(backbone, mlp_scores, qk_scores, v_scores, target_removed: int, p: float):
    layers = backbone.encoder.layer
    per_mlp = layers[0].mlp.fc1.in_features + 1 + layers[0].mlp.fc2.out_features
    width = layers[0].attention.attention.qk_head_size
    heads = layers[0].attention.attention.num_attention_heads
    per_snp_layer_step = heads * (
        2 * (layers[0].attention.attention.query.in_features + 1)
        + layers[0].attention.attention.value.in_features + 1
        + layers[0].attention.output.dense.out_features
    )
    mlp_units = min(round(p * target_removed / per_mlp), sum(layer.mlp.fc1.out_features // 4 for layer in layers))
    snp_steps = min(round((1 - p) * target_removed / per_snp_layer_step), len(layers) * (width // 2))
    candidates = sorted(
        (float(scores["mlp"][unit]), layer_index, unit)
        for layer_index, scores in enumerate(mlp_scores)
        for unit in range(len(scores["mlp"]))
    )
    removed_mlp = [set() for _ in layers]
    for _, layer_index, unit in candidates:
        if sum(map(len, removed_mlp)) >= mlp_units:
            break
        if len(removed_mlp[layer_index]) < layers[layer_index].mlp.fc1.out_features // 4:
            removed_mlp[layer_index].add(unit)
    per_layer_steps = [snp_steps // len(layers) + (i < snp_steps % len(layers)) for i in range(len(layers))]
    plan = {}
    for i, layer in enumerate(layers):
        attn = layer.attention.attention
        cuts = per_layer_steps[i]
        keep_mlp = [j for j in range(layer.mlp.fc1.out_features) if j not in removed_mlp[i]]
        keep_qk = []
        keep_v = []
        for head in range(heads):
            qk_remove = set(torch.argsort(qk_scores[i][head])[:cuts].tolist())
            v_remove = set(torch.argsort(v_scores[i][head])[:cuts].tolist())
            keep_qk.append([j for j in range(attn.qk_head_size) if j not in qk_remove])
            keep_v.append([j for j in range(attn.value_head_size) if j not in v_remove])
        plan[i] = {"mlp": keep_mlp, "qk": keep_qk, "v": keep_v}
    return plan, {"target_p": p, "mlp_removed": sum(map(len, removed_mlp)), "snp_steps": snp_steps,
                  "nominal_removed": sum(map(len, removed_mlp)) * per_mlp + snp_steps * per_snp_layer_step}


@torch.no_grad()
def feature_metrics(reference, candidate, data, count: int, device,
                    image_ids: list[int] | None = None):
    rows = []
    ids = []
    selected = images(data, count) if image_ids is None else images_by_ids(data, image_ids)
    for image_id, image, _ in selected:
        tensor = image.unsqueeze(0).to(device)
        ref = reference(tensor)[0]
        new = candidate(tensor)[0]
        for row in feature_difference(ref, new):
            rows.append({"image_id": image_id, **row})
        ids.append(image_id)
    outputs = summarize_outputs(rows)
    last = outputs[-1]
    return {"image_ids": ids, "rows": rows, "outputs": outputs,
            "output_nrmse_p95": [row["nrmse_p95"] for row in outputs],
            "stage12_nrmse_median": last["nrmse_median"],
            "stage12_nrmse_p95": last["nrmse_p95"],
            "stage12_cosine_median": last["cosine_median"]}


@torch.no_grad()
def paired_latency(reference, candidate, images_for_timing: list[torch.Tensor], device, warmup: int, pairs: int):
    if not images_for_timing or pairs < 1 or warmup < 0:
        raise ValueError("Latency requires images, positive pairs and nonnegative warmup")
    tensors = [image.unsqueeze(0).to(device) for image in images_for_timing]
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def measure(module, tensor):
        synchronize()
        started = time.perf_counter()
        module(tensor)
        synchronize()
        return (time.perf_counter() - started) * 1000
    for i in range(warmup):
        tensor = tensors[i % len(tensors)]
        reference(tensor)
        candidate(tensor)
    synchronize()
    ref_times, new_times = [], []
    for i in range(pairs):
        tensor = tensors[i % len(tensors)]
        if i % 2:
            new_times.append(measure(candidate, tensor))
            ref_times.append(measure(reference, tensor))
        else:
            ref_times.append(measure(reference, tensor))
            new_times.append(measure(candidate, tensor))
    paired = [a - b for a, b in zip(ref_times, new_times)]
    generator = random.Random(0)
    bootstrap = []
    for _ in range(1000):
        sampled = [generator.randrange(pairs) for _ in range(pairs)]
        boot_ref = statistics.median(ref_times[index] for index in sampled)
        boot_delta = statistics.median(paired[index] for index in sampled)
        bootstrap.append(100 * boot_delta / boot_ref)
    return {"reference_ms": ref_times, "candidate_ms": new_times, "paired_delta_ms": paired,
            "reference_mean_ms": statistics.mean(ref_times), "candidate_mean_ms": statistics.mean(new_times),
            "reference_p50_ms": statistics.median(ref_times), "candidate_p50_ms": statistics.median(new_times),
            "reference_p95_ms": percentile(ref_times, .95), "candidate_p95_ms": percentile(new_times, .95),
            "paired_delta_median_ms": statistics.median(paired),
            "relative_paired_speedup_pct": 100 * statistics.median(paired) / statistics.median(ref_times),
            "relative_paired_speedup_ci95_pct": [percentile(bootstrap, .025), percentile(bootstrap, .975)]}


def run(cli, output: Path):
    device = torch.device(cli.device)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report(output, "loading")
    model, backbone, args, load_info = load_detector(cli.weights, device)
    train_data = dataset(cli.coco, "train", args.resolution)
    val_data = dataset(cli.coco, "val", args.resolution)
    runtime_check = structured_runtime_check(backbone, next(images(train_data, 1))[1], device)
    baseline_params = count_encoder_parameters(backbone)
    baseline_macs = encoder_macs(backbone, (args.resolution, args.resolution))["covered_macs"]
    total_params = sum(p.numel() for p in model.parameters())
    report(output, "loaded", encoder_params=baseline_params, covered_macs=baseline_macs)
    gradient, gradient_ids, losses = gradient_scores(model, backbone, args, train_data, cli.gradient_images, device, output)
    first_calibration = next(images(train_data, 1))[1]
    qk, v, ranks = attention_scores(backbone, first_calibration, device, output)
    candidate_rows = []
    plans = {}
    train_count = min(cli.selection_images, len(train_data))
    val_count = min(cli.evaluation_images, len(val_data))
    timing_images = [image for _, image, _ in images(val_data, min(8, val_count))]
    for p in cli.p_values:
        label = f"p{int(round(p * 100)):03d}"
        report(output, "candidate", candidate=label)
        plan, allocation = make_plan(backbone, gradient, qk, v, round(baseline_params * cli.target_param_ratio), p)
        candidate = copy.deepcopy(backbone).eval()
        ledger = prune_encoder(candidate, plan)
        params = count_encoder_parameters(candidate)
        candidate_state = candidate.state_dict()
        parameter_names = {name for name, _ in candidate.named_parameters()}
        if any(name not in candidate_state for name in parameter_names):
            raise RuntimeError(f"A parameter is missing from state_dict for {label}")
        state_params = sum(candidate_state[name].numel() for name in parameter_names)
        if params != state_params:
            raise RuntimeError(f"state_dict parameter count differs for {label}: {params} vs {state_params}")
        if baseline_params - params != sum(int(row["parameters_removed"]) for row in ledger):
            raise RuntimeError(f"Pruning ledger does not settle for {label}")
        macs = encoder_macs(candidate, (args.resolution, args.resolution))["covered_macs"]
        train_metrics = feature_metrics(backbone, candidate, train_data, train_count, device)
        val_metrics = feature_metrics(backbone, candidate, val_data, val_count, device)
        latency = paired_latency(backbone, candidate, timing_images, device, cli.warmup, cli.latency_pairs)
        write_json(output / f"{label}.json", {"allocation": allocation, "ledger": ledger,
                   "train_metrics": train_metrics, "val_metrics": val_metrics, "latency": latency})
        row = {"candidate": label, "p": p, "encoder_params": params,
               "encoder_param_reduction": baseline_params - params,
               "encoder_param_reduction_pct": 100 * (baseline_params - params) / baseline_params,
               "full_model_param_reduction_pct": 100 * (baseline_params - params) / total_params,
               "covered_macs": macs, "covered_mac_reduction_pct": 100 * (baseline_macs - macs) / baseline_macs,
               "train_stage12_nrmse_median": train_metrics["stage12_nrmse_median"],
               "val_stage12_nrmse_median": val_metrics["stage12_nrmse_median"],
               "val_stage12_nrmse_p95": val_metrics["stage12_nrmse_p95"],
               "val_stage12_cosine_median": val_metrics["stage12_cosine_median"],
               "reference_p50_ms": latency["reference_p50_ms"],
               "candidate_p50_ms": latency["candidate_p50_ms"],
               "paired_delta_median_ms": latency["paired_delta_median_ms"],
               "relative_paired_speedup_pct": latency["relative_paired_speedup_pct"],
               "relative_paired_speedup_ci95_low_pct": latency["relative_paired_speedup_ci95_pct"][0],
               "relative_paired_speedup_ci95_high_pct": latency["relative_paired_speedup_ci95_pct"][1]}
        candidate_rows.append(row)
        plans[label] = plan
        write_json(output / "summary.json", {"baseline_encoder_params": baseline_params,
                   "baseline_covered_macs": baseline_macs, "baseline_full_model_params": total_params,
                   "candidates": candidate_rows})
        report(output, "candidate_done", candidate=label, completed=len(candidate_rows), total=len(cli.p_values))
        del candidate
        if device.type == "cuda":
            torch.cuda.empty_cache()
    best = min(candidate_rows, key=lambda row: row["train_stage12_nrmse_median"])
    selected = copy.deepcopy(backbone).eval()
    selected_ledger = prune_encoder(selected, plans[best["candidate"]])
    torch.save({"state_dict": selected.cpu().state_dict(), "ledger": selected_ledger,
                "candidate": best["candidate"], "resolution": args.resolution,
                "evidence_level": "SMOKE_ONLY"}, output / "selected_encoder.pth")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(candidate_rows[0]))
        writer.writeheader()
        writer.writerows(candidate_rows)
    write_json(output / "run_info.json", {"python": sys.version, "platform": platform.platform(),
               "torch": torch.__version__, "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "weights": str(cli.weights), "coco": str(cli.coco), "resolution": args.resolution,
               "precision": "FP32 TF32-disabled", "gradient_image_ids": gradient_ids,
               "gradient_losses": losses, "snp_image_id": next(images(train_data, 1))[0], "snp_effective_ranks": ranks,
               "val_image_ids": [row[0] for row in images(val_data, val_count)],
               "checkpoint_load": load_info, "selected_candidate": best["candidate"],
               "unequal_qk_v_runtime_check": runtime_check,
               "scope": "unretrained Encoder-only exploratory probe; no AP or Pi timing",
               "evidence_level": "SMOKE_ONLY",
               "selection_note": "Provisional ranking only; calibration samples do not establish stable channel or p selection"})
    report(output, "completed", selected=best["candidate"], candidates=len(candidate_rows))


@tracked_entrypoint("run_encoder_pruning_probe")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gradient-images", type=int, default=2)
    parser.add_argument("--selection-images", type=int, default=4)
    parser.add_argument("--evaluation-images", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--latency-pairs", type=int, default=60)
    parser.add_argument("--target-param-ratio", type=float, default=.10)
    parser.add_argument("--p-values", type=float, nargs="+", default=[0, .25, .5, .75, 1])
    cli = parser.parse_args()
    if not cli.weights.is_file() or not (cli.coco / "annotations" / "instances_val2017.json").is_file():
        parser.error("weights or COCO2017 validation annotations missing")
    if cli.output.exists() or not 0 < cli.target_param_ratio < .20 or any(not 0 <= p <= 1 for p in cli.p_values):
        parser.error("output must be new, target ratio in (0,.20), and p values in [0,1]")
    if min(cli.gradient_images, cli.selection_images, cli.evaluation_images, cli.latency_pairs) < 1 or cli.warmup < 0:
        parser.error("image and latency counts must be positive; warmup must be nonnegative")
    cli.output.mkdir(parents=True)
    try:
        run(cli, cli.output)
    except BaseException as error:
        report(cli.output, "failed", error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
