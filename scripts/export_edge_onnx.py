"""Export a deployment ONNX model for ORT-CPU edge inference (Raspberry Pi 5).

Pipeline per model: build detector -> eager reference outputs on fixed val2017
images -> bake position encoding + fold input normalization -> export static
uint8-NHWC ONNX (opset 17) -> onnx.checker/shape-inference -> ORT CPU
consistency check against the eager references (match-rate gate >= 0.99).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "deploy" / "rpi5"))

import numpy as np
import torch

import edge_runtime
from rfdetr.deploy.edge_export import (
    OPSET_VERSION,
    bake_position_encoding,
    build_edge_model,
    convert_dinov2_sdpa_to_eager,
    export_edge_onnx,
    fold_layerscale_into_linear,
    fold_normalization_into_patch_conv,
    model_parameter_breakdown,
    preprocess_reference,
    sha256_file,
    write_json,
)
from rfdetr.models.backbone.encoder_pruning import truncate_decoder_layers

FIXED_SEED = 20261028
MATCH_GATE = 0.99
SCORE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.99


def select_val_images(coco_root: Path, count: int, seed: int) -> list[dict]:
    ann = json.loads((coco_root / "annotations" / "instances_val2017.json").read_text())
    images = {int(entry["id"]): entry["file_name"] for entry in ann["images"]}
    ids = sorted(images)
    picked = random.Random(seed).sample(ids, min(count, len(ids)))
    return [{"image_id": i, "path": coco_root / "val2017" / images[i]} for i in picked]


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box a[4] against b[N,4] (xyxy)."""
    ix1 = np.maximum(a[0], b[:, 0])
    iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2])
    iy2 = np.minimum(a[3], b[:, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def top_dets(boxes: np.ndarray, logits: np.ndarray, k: int):
    """Top-k flattened query-class detections as (labels, xyxy boxes, scores)."""
    prob = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))
    flat = prob.reshape(-1).astype(np.float32)
    k = min(k, flat.shape[0])
    part = np.argpartition(-flat, k - 1)[:k]
    order = np.argsort(-flat[part])
    top = part[order]
    scores = flat[top]
    num_classes = logits.shape[-1]
    query_idx = top // num_classes
    labels = top % num_classes
    cx, cy, w, h = boxes[0, query_idx].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)
    return labels, xyxy, scores


def consistency_report(ref_boxes, ref_logits, ort_boxes, ort_logits) -> dict:
    diffs = {
        "boxes_max_abs_diff": float(np.abs(ref_boxes - ort_boxes).max()),
        "boxes_mean_abs_diff": float(np.abs(ref_boxes - ort_boxes).mean()),
        "logits_max_abs_diff": float(np.abs(ref_logits - ort_logits).max()),
        "logits_mean_abs_diff": float(np.abs(ref_logits - ort_logits).mean()),
    }
    per_image = []
    total_matched = total_checked = 0
    for i in range(ref_boxes.shape[0]):
        ref_labels, ref_xyxy, ref_scores = top_dets(ref_boxes[i:i + 1], ref_logits[i:i + 1], 100)
        ort_labels, ort_xyxy, _ = top_dets(ort_boxes[i:i + 1], ort_logits[i:i + 1], 100)
        keep = ref_scores > SCORE_THRESHOLD
        checked = int(keep.sum())
        matched = 0
        for label, box in zip(ref_labels[keep], ref_xyxy[keep]):
            same = ort_labels == label
            if same.any() and box_iou_xyxy(box, ort_xyxy[same]).max() > IOU_THRESHOLD:
                matched += 1
        per_image.append({
            "checked": checked,
            "matched": matched,
            "match_rate": (matched / checked) if checked else 1.0,
        })
        total_matched += matched
        total_checked += checked
    overall = (total_matched / total_checked) if total_checked else 1.0
    return {
        **diffs,
        "per_image": per_image,
        "match_rate_overall": overall,
        "match_rate_min_image": min(r["match_rate"] for r in per_image),
        "gate": MATCH_GATE,
        "passed": overall >= MATCH_GATE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=["source", "nano", "stage1", "stage2"])
    parser.add_argument("--family", default="medium", choices=["medium", "nano"],
                        help="model family for source/stage1/stage2 export (default: medium)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, default=None,
                        help="Base model weights; optional for stage1/stage2")
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, default=None,
                        help="required in single-graph mode; optional consistency check in --split")
    parser.add_argument("--refs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=FIXED_SEED)
    parser.add_argument("--ort-threads", type=int, default=8)
    parser.add_argument("--stage2-config", type=Path, default=None)
    parser.add_argument("--git-sha", type=str, default=None,
                        help="override get_sha() when the workspace is not a git repo")
    parser.add_argument("--split", action="store_true",
                        help="export shared encoder + router + fixed-pair decoder graphs")
    parser.add_argument("--router-artifact", type=Path, default=None)
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--routes", type=str, default=None,
                        help="comma-separated route names (default: all catalog routes)")
    parser.add_argument("--pairs", type=str, default=None,
                        help="override decoder pairs as D:Q,D:Q,...")
    parser.add_argument("--simplify", action="store_true",
                        help="run onnxsim static graph simplification after export")
    parser.add_argument("--fold-layerscale", action="store_true",
                        help="fold DINOv2 LayerScale into preceding Linear layers before export")
    parser.add_argument("--eager-attention", action="store_true",
                        help="replace DINOv2 SDPA with explicit eager attention for ORT ViT fusion")
    parser.add_argument("--decoder-layers", type=int, default=None,
                        help="truncate detector decoder to its first D layers before export")
    args = parser.parse_args()

    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    t0 = time.time()
    print(f"[export] building kind={args.kind} res={args.resolution}", flush=True)
    model, margs, payload = build_edge_model(
        args.kind, args.checkpoint, device, args.base_checkpoint, family=args.family)
    if args.decoder_layers is not None:
        margs.dec_layers = truncate_decoder_layers(model, args.decoder_layers)

    if args.split:
        _run_split(args, model, margs, device, t0)
        return
    if args.coco_root is None:
        parser.error("--coco-root is required in single-graph mode")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- eager references on the unmodified model (export semantics) ----
    model.export()  # rebind forward -> forward_export; no weight changes
    images_meta = select_val_images(args.coco_root, args.refs, args.seed)
    ref_inputs, ref_boxes, ref_logits, image_ids = [], [], [], []
    with torch.no_grad():
        for entry in images_meta:
            u8, _orig_hw = edge_runtime.preprocess(entry["path"], args.resolution)
            tensor = preprocess_reference(u8, device)
            boxes, logits = model(tensor)
            ref_inputs.append(u8[0])
            ref_boxes.append(boxes.cpu().numpy()[0])
            ref_logits.append(logits.cpu().numpy()[0])
            image_ids.append(entry["image_id"])
            print(f"[export] ref {len(image_ids)}/{len(images_meta)} "
                  f"image_id={entry['image_id']}", flush=True)
    ref_inputs = np.stack(ref_inputs)
    ref_boxes = np.stack(ref_boxes)
    ref_logits = np.stack(ref_logits)
    np.savez_compressed(
        out_dir / "refs.npz",
        image_ids=np.asarray(image_ids, dtype=np.int64),
        inputs=ref_inputs,
        ref_boxes=ref_boxes,
        ref_logits=ref_logits,
    )

    # ---- graph-level optimizations on the export copy ----
    bake_info = bake_position_encoding(model, args.resolution)
    fold_info = fold_normalization_into_patch_conv(model)
    ls_fold_info = fold_layerscale_into_linear(model) if args.fold_layerscale else None
    eager_info = convert_dinov2_sdpa_to_eager(model) if args.eager_attention else None

    onnx_path = export_edge_onnx(
        model, args.resolution, out_dir / "model.onnx", device,
        simplify=args.simplify)
    print(f"[export] wrote {onnx_path} ({time.time() - t0:.1f}s)", flush=True)

    # ---- ORT CPU consistency vs eager references ----
    session = edge_runtime.make_session(onnx_path, threads=args.ort_threads)
    ort_boxes, ort_logits = [], []
    for i in range(ref_inputs.shape[0]):
        boxes, logits = edge_runtime.run_ortvalue(session, ref_inputs[i:i + 1])
        ort_boxes.append(boxes[0])
        ort_logits.append(logits[0])
    ort_boxes = np.stack(ort_boxes)
    ort_logits = np.stack(ort_logits)
    report = consistency_report(ref_boxes, ref_logits, ort_boxes, ort_logits)
    report["image_ids"] = image_ids
    write_json(out_dir / "consistency.json", report)
    print(f"[export] consistency match_rate={report['match_rate_overall']:.4f} "
          f"min_image={report['match_rate_min_image']:.4f} "
          f"boxes_maxdiff={report['boxes_max_abs_diff']:.3e} "
          f"logits_maxdiff={report['logits_max_abs_diff']:.3e} "
          f"passed={report['passed']}", flush=True)

    num_queries = int(ref_logits.shape[1])
    num_classes = int(ref_logits.shape[2])
    onnx_size_bytes = onnx_path.stat().st_size
    model_family = "nano" if (args.kind == "nano" or args.family == "nano") else "medium"
    meta = {
        "kind": args.kind,
        "model_family": model_family,
        "resolution": int(args.resolution),
        "decoder_layers": int(getattr(model.transformer, "dec_layers", 0)),
        "size_MB": round(onnx_size_bytes / 1e6, 4),
        "num_queries": num_queries,
        "num_classes": num_classes,
        "num_select": int(getattr(margs, "num_select", num_queries)),
        "opset": OPSET_VERSION,
        "input": {"name": "images", "dtype": "uint8", "layout": "NHWC",
                  "shape": [1, int(args.resolution), int(args.resolution), 3],
                  "order": "RGB", "range": [0, 255]},
        "outputs": {
            "boxes": {"dtype": "float32", "shape": [1, num_queries, 4],
                      "format": "cxcywh normalized"},
            "logits": {"dtype": "float32", "shape": [1, num_queries, num_classes],
                       "format": "raw logits (pre-sigmoid)"},
        },
        "checkpoint": {"path": str(args.checkpoint), "sha256": sha256_file(args.checkpoint)},
        "base_checkpoint": (
            {"path": str(args.base_checkpoint), "sha256": sha256_file(args.base_checkpoint)}
            if args.base_checkpoint else None),
        "git_sha": args.git_sha or _git_sha(),
        "encoder_params": (breakdown := model_parameter_breakdown(model))["encoder_params"],
        "total_params": breakdown["total_params"],
        "param_breakdown": breakdown,
        "pos_encoding_bake": bake_info,
        "normalization_fold": fold_info,
        "fold_layerscale": bool(args.fold_layerscale),
        "eager_attention": bool(args.eager_attention),
        "simplify": bool(args.simplify),
        "onnx_file_size": onnx_size_bytes,
        "export_seconds": round(time.time() - t0, 2),
    }
    if ls_fold_info is not None:
        meta["layerscale_fold"] = ls_fold_info
    if eager_info is not None:
        meta["eager_conversion"] = eager_info
    if args.kind == "stage2" and args.stage2_config:
        meta["stage2_run_config"] = str(args.stage2_config)
    write_json(out_dir / "model_meta.json", meta)

    if not report["passed"]:
        print(f"[export] GATE FAILED for {out_dir}", flush=True)
        sys.exit(2)


def _git_sha() -> str:
    try:
        from rfdetr.util.misc import get_sha

        return get_sha()
    except Exception:
        return "unknown"


def _run_split(args, model, margs, device, t0) -> None:
    """Shared encoder + router + fixed-pair decoders, with optional COCO check."""
    from rfdetr.deploy.edge_export import export_split_edge_onnx
    from RLUpdate.catalog.serialization import load_action_catalog
    from RLUpdate.runtime.controller import TierPairController
    from RLUpdate.runtime.inference_policy import build_inference_policy
    from RLUpdate.train.artifacts import load_router_artifact

    if args.router_artifact is None or args.catalog is None:
        raise ValueError("--split requires --router-artifact and --catalog")
    router_artifact = load_router_artifact(args.router_artifact)
    policy = build_inference_policy(router_artifact).to(device).eval()
    catalog = load_action_catalog(args.catalog)
    ccm_config = router_artifact["ccm_config"]
    margin = float(ccm_config["margin_threshold"])
    bypass = ccm_config.get("complexity_bypass_threshold")

    route_names = ([name.strip() for name in args.routes.split(",") if name.strip()]
                   if args.routes else [route.value for route in catalog.routes])
    routes = {}
    pair_set: set[tuple[int, int]] = set()
    for name in route_names:
        from RLUpdate.catalog.models import ObjectiveRoute

        route = ObjectiveRoute(name)
        tier_pairs = [catalog.resolve(route, tier) for tier in range(4)]
        routes[name] = [(pair.key.depth, pair.key.query) for pair in tier_pairs]
        pair_set.update(routes[name])
    if args.pairs:
        pair_set = {tuple(int(v) for v in item.split(":")) for item in args.pairs.split(",")}
        routes = {name: [pair for pair in routes[name] if pair in pair_set]
                  for name in routes}
        for name, tier_pairs in routes.items():
            if len(tier_pairs) != 4:
                raise ValueError(f"--pairs must still cover every tier of route {name!r}")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Eager dynamic-route references BEFORE model.export() changes forward.
    refs = []
    if args.coco_root is not None:
        controller_route = route_names[0]
        controller = TierPairController(
            agent=policy, catalog=catalog, route=controller_route,
            margin_threshold=margin,
        ).to(device).eval()
        model.set_pair_controller(controller)
        images_meta = select_val_images(args.coco_root, args.refs, args.seed)
        with torch.no_grad():
            for entry in images_meta:
                u8, _hw = edge_runtime.preprocess(entry["path"], args.resolution)
                tensor = preprocess_reference(u8, device)
                out = model(tensor)
                refs.append({
                    "image_id": int(entry["image_id"]),
                    "u8": u8,
                    "depth": int(out["executed_depth"].item()),
                    "query": int(out["executed_query"].item()),
                    "boxes": out["pred_boxes"].cpu().numpy(),
                    "logits": out["pred_logits"].cpu().numpy(),
                })
                print(f"[split] ref {len(refs)}/{len(images_meta)} "
                      f"image_id={entry['image_id']} executed=d{out['executed_depth'].item()}_"
                      f"q{out['executed_query'].item()}", flush=True)
        model.set_pair_controller(None)

    model.export()
    bake_info = bake_position_encoding(model, args.resolution)
    fold_info = fold_normalization_into_patch_conv(model)
    ls_fold_info = fold_layerscale_into_linear(model) if args.fold_layerscale else None
    eager_info = convert_dinov2_sdpa_to_eager(model) if args.eager_attention else None
    breakdown = model_parameter_breakdown(model)
    metadata = {
        "catalog_path": str(args.catalog),
        "catalog_hash": catalog.catalog_hash,
        "router_artifact": {"path": str(args.router_artifact),
                            "sha256": sha256_file(args.router_artifact)},
        "checkpoint": {"path": str(args.checkpoint), "sha256": sha256_file(args.checkpoint)},
        "git_sha": args.git_sha or _git_sha(),
        "total_params": breakdown["total_params"],
        "param_breakdown": breakdown,
        "pos_encoding_bake": bake_info,
        "normalization_fold": fold_info,
        "fold_layerscale": bool(args.fold_layerscale),
        "eager_attention": bool(args.eager_attention),
        "simplify": bool(args.simplify),
    }
    if ls_fold_info is not None:
        metadata["layerscale_fold"] = ls_fold_info
    if eager_info is not None:
        metadata["eager_conversion"] = eager_info
    manifest_path = export_split_edge_onnx(
        model, policy, sorted(pair_set), args.resolution, out_dir, device,
        routes=routes, margin_threshold=margin,
        complexity_bypass_threshold=bypass, metadata=metadata,
        simplify=args.simplify)
    print(f"[split] wrote {manifest_path} ({time.time() - t0:.1f}s)", flush=True)

    if refs:
        runtime = edge_runtime.SplitEdgeRuntime(manifest_path, route_names[0],
                                                threads=args.ort_threads)
        per_image, tier_ok = [], True
        for ref in refs:
            result = runtime.run(ref["u8"])
            same_pair = (result["depth"] == ref["depth"] and result["query"] == ref["query"])
            tier_ok &= same_pair
            per_image.append({
                "image_id": ref["image_id"],
                "pair": result["pair"], "torch_pair": f"d{ref['depth']}_q{ref['query']}",
                "tier_match": bool(same_pair),
                "boxes_max_abs_diff": float(np.abs(result["boxes"] - ref["boxes"]).max()),
                "logits_max_abs_diff": float(np.abs(result["logits"] - ref["logits"]).max()),
            })
        report = {"route": route_names[0], "tier_agreement": bool(tier_ok),
                  "boxes_max_abs_diff": max(r["boxes_max_abs_diff"] for r in per_image),
                  "logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in per_image),
                  "per_image": per_image}
        write_json(out_dir / "split_consistency.json", report)
        print(f"[split] consistency tier_agreement={report['tier_agreement']} "
              f"boxes_maxdiff={report['boxes_max_abs_diff']:.3e} "
              f"logits_maxdiff={report['logits_max_abs_diff']:.3e}", flush=True)
        if not tier_ok:
            print("[split] GATE FAILED: tier disagreement", flush=True)
            sys.exit(2)


if __name__ == "__main__":
    main()
