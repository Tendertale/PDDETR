#!/usr/bin/env python3
"""Time the SNP attention-matrix SVD with different cuSOLVER drivers.

Diagnostic only. For every Encoder layer it captures the real Q/K activations of one
train2017 image, forms the attention-score matrix and times ``torch.linalg.svd`` with the
default driver and with alternative drivers, reporting per-layer and total seconds plus the
maximum score difference between drivers.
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--drivers", nargs="+", default=["default", "gesvdj"])
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()

    scripts = cli.repo / "scripts"
    rem = load_module("rem_driver_module", scripts / "run_encoder_motivation.py")
    probe = load_module("probe_driver_module", scripts / "run_encoder_pruning_probe.py")

    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": rem.SCORING_PROTOCOL}
    _, backbone, args = rem.load_reference(info, device)
    backbone.eval()
    data = probe.dataset(cli.coco, "train", args.resolution)
    image_id = read_ids(cli.image_ids)[0]
    image = next(image for _, image, _ in probe.images_by_ids(data, [image_id]))

    activations = {}
    hooks = []
    for layer_index, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        for name in ("query", "key"):
            def capture(_module, _input, result, index=layer_index, kind=name):
                activations[(index, kind)] = result.detach()
            hooks.append(getattr(attn, name).register_forward_hook(capture))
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
    for driver in cli.drivers:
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


if __name__ == "__main__":
    main()
