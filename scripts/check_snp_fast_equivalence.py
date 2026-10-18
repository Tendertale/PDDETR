#!/usr/bin/env python3
"""Check the fast rank-width SNP path against the reference scorer.

Loads the reference ``scores.pth`` written by an earlier budget study (tokens x tokens SVD,
batch size 1, same 100-image tier), recomputes the Q/K retention with the fast width x width
path on the same images, and reports per layer: the maximum score difference, whether the
effective-rank records (``snp_effective_ranks``) agree, and whether the per-(layer, head)
score orderings agree.

Scope of the ordering check: ``make_plan`` and the uniform controls select channels with
``torch.argsort`` only, so identical orderings make those plans identical. The adaptive
``finite_budget_search`` additionally consumes score *values* (accumulated scores, score/cost
pruning, frontier ordering), so a near-tie flip can change the returned ``adaptive_*`` plan set.
Adaptive impact is therefore measured separately by comparing a fast-scorer study with the
reference-scorer study of the same tier and ratio (the scorer-noise band).
"""

import argparse
import importlib.util
import json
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
    parser.add_argument("--reference-scores", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()

    scripts = cli.repo / "scripts"
    rem = load_module("rem_equiv_module", scripts / "run_encoder_motivation.py")
    probe = load_module("probe_equiv_module", scripts / "run_encoder_pruning_probe.py")

    device = torch.device(cli.device)
    info = {"weights": str(cli.weights.resolve()), "coco": str(cli.coco.resolve()),
            "scoring_protocol": rem.SCORING_PROTOCOL}
    _, backbone, args = rem.load_reference(info, device)
    backbone.eval()
    data = probe.dataset(cli.coco, "train", args.resolution)
    ids = read_ids(cli.image_ids)
    images = [image for _, image, _ in probe.images_by_ids(data, ids)]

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


if __name__ == "__main__":
    main()
