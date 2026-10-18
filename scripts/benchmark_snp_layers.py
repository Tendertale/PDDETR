#!/usr/bin/env python3
"""Compare per-layer SNP SVD calls with one cross-layer batched SVD call.

Diagnostic only: it runs the real DINOv2 Small backbone on real train2017 images,
computes the SNP Q/K retention scores twice -- once with the original per-layer
``snp_qk_scores`` loop and once with the cross-layer ``snp_qk_scores_layers`` -- and
reports (a) exact score/rank agreement and (b) seconds per image for both paths.
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_ids(path: Path) -> list[int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return payload["image_ids"] if isinstance(payload, dict) else payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--image-ids", type=Path, required=True)
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()

    scripts = cli.repo / "scripts"
    rem = load_module("rem_layers_module", scripts / "run_encoder_motivation.py")
    probe = load_module("probe_layers_module", scripts / "run_encoder_pruning_probe.py")
    from rfdetr.models.backbone.encoder_scores import snp_qk_scores, snp_qk_scores_layers

    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": rem.SCORING_PROTOCOL}
    _, backbone, args = rem.load_reference(info, device)
    backbone.eval()
    data = probe.dataset(cli.coco, "train", args.resolution)
    ids = read_ids(cli.image_ids)[:cli.images]
    decoded = [image for _, image, _ in probe.images_by_ids(data, ids)]

    activations = {}
    hooks = []
    for layer_index, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        for name in ("query", "key"):
            def capture(_module, _input, result, index=layer_index, kind=name):
                activations[(index, kind)] = result.detach()
            hooks.append(getattr(attn, name).register_forward_hook(capture))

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
        "images": len(decoded), "device": str(device),
        "per_layer_seconds": old_seconds, "per_layer_seconds_per_image": old_seconds / len(decoded),
        "batched_seconds": new_seconds, "batched_seconds_per_image": new_seconds / len(decoded),
        "speedup": old_seconds / new_seconds if new_seconds else None,
        "max_abs_qk_score_diff": max_score_diff, "ranks_identical": ranks_equal,
    }
    cli.output.mkdir(parents=True, exist_ok=False)
    (cli.output / "snp_layer_batching.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
