#!/usr/bin/env python3
"""SNP diagnostics: batch, layers, driver, and historical-score equivalence.

The layer benchmark changes both grouping and scoring algorithm; its timing
cannot isolate cross-layer batching.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_ids(path):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return payload["image_ids"] if isinstance(payload, dict) else payload


def load_inputs(cli, count=None):
    scripts = cli.repo / "archive" / "encoder"
    if not (scripts / "run_encoder_motivation.py").is_file():
        scripts = cli.repo / "scripts"
    sys.path.insert(0, str(scripts.resolve()))
    rem = load_module("rem_snp_diagnostic", scripts / "run_encoder_motivation.py")
    probe = load_module("probe_snp_diagnostic", scripts / "run_encoder_pruning_probe.py")
    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": rem.SCORING_PROTOCOL}
    _, backbone, args = rem.load_reference(info, device)
    backbone.eval()
    data = probe.dataset(cli.coco, "train", args.resolution)
    ids = read_ids(cli.image_ids)[:count]
    images = [image for _, image, _ in probe.images_by_ids(data, ids)]
    return rem, probe, device, backbone, args, ids, images


def capture_qk(backbone):
    activations, hooks = {}, []
    for layer_index, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        for name in ("query", "key"):
            def capture(_module, _input, result, index=layer_index, kind=name):
                activations[(index, kind)] = result.detach()
            hooks.append(getattr(attn, name).register_forward_hook(capture))
    return activations, hooks


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--image-ids", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def batch(argv=None) -> None:
    parser = common_parser('batch SNP diagnostic')
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    cli = parser.parse_args(argv)
    if 1 not in cli.batches or any(batch <= 0 for batch in cli.batches):
        parser.error("--batches must contain 1 and only positive sizes")
    if cli.images <= 0:
        parser.error("--images must be positive")

    rem, probe, device, backbone, args, ids, decoded = load_inputs(cli, cli.images)
    from rfdetr.models.backbone.encoder_scores import snp_qk_scores
    print(f"scoring images: {len(decoded)} at resolution {args.resolution}", flush=True)

    cli.output.mkdir(parents=True, exist_ok=False)
    results = []
    snapshots = []
    for batch in cli.batches:
        activations, hooks = capture_qk(backbone)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        accumulators = [None] * len(backbone.encoder.layer)
        started = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(decoded), batch):
                chunk = decoded[start:start + batch]
                activations.clear()
                stacked = torch.cat([image.unsqueeze(0) for image in chunk]).to(device)
                backbone(stacked)
                for layer_index, layer in enumerate(backbone.encoder.layer):
                    attn = layer.attention.attention

                    def reshape(value):
                        size, tokens, _ = value.shape
                        return value.reshape(size, tokens, attn.num_attention_heads,
                                             attn.qk_head_size).permute(0, 2, 1, 3)

                    score, _ = snp_qk_scores(reshape(activations.pop((layer_index, "query"))),
                                             reshape(activations.pop((layer_index, "key"))))
                    # Weight the batch mean back up so the per-image mean matches batch=1.
                    score = score.cpu() * len(chunk)
                    accumulators[layer_index] = (score if accumulators[layer_index] is None
                                                 else accumulators[layer_index] + score)
        elapsed = time.perf_counter() - started
        for hook in hooks:
            hook.remove()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        scores = [value / len(decoded) for value in accumulators]
        row = {"batch_size": batch, "images": len(decoded), "seconds": elapsed,
               "seconds_per_image": elapsed / len(decoded), "peak_memory_mb": peak_mb}
        results.append(row)
        snapshots.append(scores)
        print(f"batch={batch:>2}  total={elapsed:8.3f}s  per_image={row['seconds_per_image']:7.3f}s"
              f"  peak={peak_mb:7.1f}MB", flush=True)

    baseline = next(row["seconds_per_image"] for row in results if row["batch_size"] == 1)
    reference_scores = snapshots[cli.batches.index(1)]
    for row, score_list in zip(results, snapshots):
        row["speedup_vs_batch1"] = baseline / row["seconds_per_image"]
        row["max_abs_score_diff_vs_batch1"] = max(
            float((value - reference).abs().max())
            for value, reference in zip(score_list, reference_scores))
    payload = {"weights": str(cli.weights.resolve()), "resolution": args.resolution,
               "scoring_protocol": rem.SCORING_PROTOCOL, "image_ids": ids,
               "image_count": len(decoded), "results": results}
    (cli.output / "snp_batch_benchmark.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def layers(argv=None) -> None:
    parser = common_parser('layers SNP diagnostic')
    parser.add_argument("--images", type=int, default=3)
    cli = parser.parse_args(argv)
    if cli.images <= 0:
        parser.error("--images must be positive")

    rem, probe, device, backbone, args, ids, decoded = load_inputs(cli, cli.images)
    from rfdetr.models.backbone.encoder_scores import snp_qk_scores, snp_qk_scores_layers

    activations, hooks = capture_qk(backbone)

    def reshape(value, attn):
        sequences, tokens, _ = value.shape
        return value.reshape(sequences, tokens, attn.num_attention_heads,
                             attn.qk_head_size).permute(0, 2, 1, 3)

    old_scores = [[] for _ in backbone.encoder.layer]
    new_scores = [[] for _ in backbone.encoder.layer]
    old_ranks = [[] for _ in backbone.encoder.layer]
    new_ranks = [[] for _ in backbone.encoder.layer]
    old_seconds = new_seconds = 0.0
    try:
        with torch.no_grad():
            for image in decoded:
                activations.clear()
                backbone(image.unsqueeze(0).to(device))
                queries, keys = [], []
                for layer_index, layer in enumerate(backbone.encoder.layer):
                    attn = layer.attention.attention
                    queries.append(reshape(activations.pop((layer_index, "query")), attn))
                    keys.append(reshape(activations.pop((layer_index, "key")), attn))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                for layer_index in range(len(queries)):
                    score, rank = snp_qk_scores(queries[layer_index], keys[layer_index])
                    old_scores[layer_index].append(score.float().cpu())
                    old_ranks[layer_index].append(rank.cpu())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                old_seconds += time.perf_counter() - started
                started = time.perf_counter()
                scores, ranks = snp_qk_scores_layers(queries, keys)
                for layer_index, (score, rank) in enumerate(zip(scores, ranks)):
                    new_scores[layer_index].append(score.float().cpu())
                    new_ranks[layer_index].append(rank.cpu())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                new_seconds += time.perf_counter() - started
    finally:
        for hook in hooks:
            hook.remove()

    max_score_diff = max(
        float((a - b).abs().max())
        for layer_old, layer_new in zip(old_scores, new_scores)
        for a, b in zip(layer_old, layer_new))
    ranks_equal = all(
        torch.equal(a, b)
        for layer_old, layer_new in zip(old_ranks, new_ranks)
        for a, b in zip(layer_old, layer_new))
    result = {
        "comparison_note": "Per-layer reference and cross-layer fast scoring differ in both algorithm and grouping.",
        "images": len(decoded), "device": str(device),
        "per_layer_seconds": old_seconds, "per_layer_seconds_per_image": old_seconds / len(decoded),
        "batched_seconds": new_seconds, "batched_seconds_per_image": new_seconds / len(decoded),
        "speedup": old_seconds / new_seconds if new_seconds else None,
        "max_abs_qk_score_diff": max_score_diff, "ranks_identical": ranks_equal,
    }
    cli.output.mkdir(parents=True, exist_ok=False)
    (cli.output / "snp_layer_batching.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def driver(argv=None) -> None:
    parser = common_parser('driver SNP diagnostic')
    parser.add_argument("--drivers", nargs="+", default=["default", "gesvdj"])
    cli = parser.parse_args(argv)
    if "default" not in cli.drivers:
        parser.error("--drivers must include default as the comparison reference")


    rem, probe, device, backbone, args, ids, images = load_inputs(cli, 1)
    image_id, image = ids[0], images[0]

    activations, hooks = capture_qk(backbone)
    with torch.no_grad():
        backbone(image.unsqueeze(0).to(device))
    for hook in hooks:
        hook.remove()

    matrices = []
    for layer_index, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention

        def reshape(value):
            sequences, tokens, _ = value.shape
            return value.reshape(sequences, tokens, attn.num_attention_heads,
                                 attn.qk_head_size).permute(0, 2, 1, 3)

        query = reshape(activations[(layer_index, "query")])
        key = reshape(activations[(layer_index, "key")])
        matrices.append((query.squeeze(0), key.squeeze(0)))

    results = {}
    reference_singular = None
    for driver in ["default", *[item for item in cli.drivers if item != "default"]]:
        singular_values, seconds, per_layer = [], 0.0, []
        for query, key in matrices:
            scores = query @ key.transpose(-1, -2)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            kwargs = {} if driver == "default" else {"driver": driver}
            _, singular, _ = torch.linalg.svd(scores, full_matrices=False, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            seconds += elapsed
            per_layer.append(round(elapsed, 5))
            singular_values.append(singular.float().cpu())
        if reference_singular is None:
            reference_singular = singular_values
            max_diff = 0.0
        else:
            max_diff = max(float((a - b).abs().max())
                           for a, b in zip(singular_values, reference_singular))
        results[driver] = {"seconds": seconds, "per_layer_seconds": per_layer,
                           "max_singular_diff_vs_default": max_diff}
        print(f"driver={driver:<8} total={seconds:8.3f}s  per_layer={per_layer}", flush=True)

    payload = {"image_id": image_id, "device": str(device),
               "matrix_shapes": [list(m[0].shape) for m in matrices],
               "label_note": "shapes are the raw Q/K tensors handed to the SVD (probe layout "
                             "[sequences, heads, tokens, width]); earlier versions of this script "
                             "mislabeled shape[0/1/2] as heads/tokens/width -- do not reuse those fields",
               "drivers": results}
    cli.output.mkdir(parents=True, exist_ok=False)
    (cli.output / "svd_driver_benchmark.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_layer_seconds"} for k, v in results.items()},
                     indent=2), flush=True)


def equivalence(argv=None) -> None:
    parser = common_parser('equivalence SNP diagnostic')
    parser.add_argument("--reference-scores", type=Path, required=True)
    cli = parser.parse_args(argv)


    rem, probe, device, backbone, args, ids, images = load_inputs(cli)

    cli.output.mkdir(parents=True, exist_ok=False)
    qk_fast, v_fast, ranks_fast = probe.attention_scores(backbone, images, device, cli.output, batch_size=1)

    reference = torch.load(cli.reference_scores, map_location="cpu", weights_only=False)
    qk_reference = reference["snp_qk_mean_over_images"]
    v_reference = reference["snp_v_weight_only"]
    rank_reference = reference.get("snp_effective_ranks")

    layers = []
    orderings_identical = True
    ranks_identical = True
    for index in range(len(qk_fast)):
        fast, ref = qk_fast[index].float().cpu(), qk_reference[index].float().cpu()
        if fast.shape != ref.shape:
            raise ValueError(f"layer {index}: score shapes differ {tuple(fast.shape)} vs {tuple(ref.shape)}")
        qk_order = all(torch.equal(torch.argsort(fast[head]), torch.argsort(ref[head]))
                       for head in range(fast.shape[0]))
        v_order = all(torch.equal(torch.argsort(v_fast[index][head].float().cpu()),
                                  torch.argsort(v_reference[index][head].float().cpu()))
                      for head in range(v_fast[index].shape[0]))
        record = {"layer": index, "matrix_shape": list(fast.shape),
                  "max_abs_score_diff": float((fast - ref).abs().max()),
                  "qk_order_identical": bool(qk_order), "v_order_identical": bool(v_order),
                  "fast_rank_min": int(ranks_fast[index]["min"]),
                  "fast_rank_max": int(ranks_fast[index]["max"])}
        if rank_reference is not None:
            reference_record = rank_reference[index]
            record["reference_rank_min"] = int(reference_record["min"])
            record["reference_rank_max"] = int(reference_record["max"])
            record["ranks_identical"] = bool(record["fast_rank_min"] == record["reference_rank_min"]
                                             and record["fast_rank_max"] == record["reference_rank_max"])
            record["reference_image_count"] = int(reference_record.get("image_count", -1))
            ranks_identical &= record["ranks_identical"]
        layers.append(record)
        orderings_identical &= qk_order and v_order

    payload = {"image_count": len(ids), "reference_scores": str(cli.reference_scores),
               "layers": layers,
               "all_orderings_identical": bool(orderings_identical),
               "all_ranks_identical": bool(ranks_identical) if rank_reference is not None else None,
               "max_abs_score_diff_overall": max(layer["max_abs_score_diff"] for layer in layers),
               "score_value_consumers_beyond_ordering": [
                   "encoder_motivation.py finite_budget_search uses torch.sort(...).values, "
                   "accumulated scores, score/cost pruning and frontier ordering"],
               "adaptive_plan_sets_compared_separately": True}
    (cli.output / "fast_equivalence.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "layers"}, indent=2), flush=True)
    for layer in layers:
        extra = ""
        if "ranks_identical" in layer:
            extra = f" ranks={layer['fast_rank_min']}-{layer['fast_rank_max']} identical={layer['ranks_identical']}"
        print(f"layer {layer['layer']:>2} shape={layer['matrix_shape']} "
              f"max_diff={layer['max_abs_score_diff']:.3e} qk_order={layer['qk_order_identical']} "
              f"v_order={layer['v_order_identical']}{extra}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("batch", "layers", "driver", "equivalence"))
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.parse_args()
        return
    args = parser.parse_args(sys.argv[1:2])
    {"batch": batch, "layers": layers, "driver": driver, "equivalence": equivalence}[args.mode](sys.argv[2:])


if __name__ == "__main__":
    main()
