#!/usr/bin/env python3
"""Time SNP QK/V scoring at several image batch sizes (diagnostic benchmark only).

This is a throughput investigation, not part of the frozen experiment protocol:
the SNP scoring stage is re-run on the same images at batch sizes 1, 2, 4 and 8
and the wall-clock per image is reported. Batch size 1 is the frozen protocol;
the AP and latency stages stay at batch 1 regardless of these results.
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
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()

    scripts = cli.repo / "scripts"
    rem = load_module("rem_bench_module", scripts / "run_encoder_motivation.py")
    probe = load_module("probe_bench_module", scripts / "run_encoder_pruning_probe.py")
    from rfdetr.models.backbone.encoder_scores import snp_qk_scores

    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": rem.SCORING_PROTOCOL}
    _, backbone, args = rem.load_reference(info, device)
    backbone.eval()
    data = probe.dataset(cli.coco, "train", args.resolution)
    ids = read_ids(cli.image_ids)[:cli.images]
    decoded = [image for _, image, _ in probe.images_by_ids(data, ids)]
    print(f"scoring images: {len(decoded)} at resolution {args.resolution}", flush=True)

    cli.output.mkdir(parents=True, exist_ok=False)
    results = []
    snapshots = []
    for batch in cli.batches:
        activations = {}
        hooks = []
        for layer_index, layer in enumerate(backbone.encoder.layer):
            attn = layer.attention.attention
            for name in ("query", "key"):
                def capture(_module, _input, result, index=layer_index, kind=name):
                    activations[(index, kind)] = result.detach()
                hooks.append(getattr(attn, name).register_forward_hook(capture))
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
    reference_scores = snapshots[0]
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


if __name__ == "__main__":
    main()
