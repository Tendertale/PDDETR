"""Full COCO val2017 AP evaluation of an edge ONNX model on ORT CPU.

Pre/post-processing is exactly the Pi pipeline (edge_runtime). Multiprocess
sharding: --workers W processes each running ORT with --threads T intra-op
threads. Writes predictions.json + ap.json into --out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "rpi5"))

import numpy as np

import edge_runtime


def _load_val_entries(coco_root: Path):
    ann = json.loads((coco_root / "annotations" / "instances_val2017.json").read_text())
    entries = sorted(ann["images"], key=lambda e: int(e["id"]))
    return [{"id": int(e["id"]), "file_name": e["file_name"]} for e in entries]


def worker(job: dict) -> None:
    coco_root = Path(job["coco_root"])
    entries = _load_val_entries(coco_root)
    by_id = {e["id"]: e for e in entries}
    ids = [int(i) for i in job["image_ids"]]
    session = edge_runtime.make_session(
        job["onnx"], threads=int(job["threads"]),
        spinning=bool(job.get("spinning", False)))
    res = int(job["res"])
    num_select = int(job["num_select"])
    decoder = job["decoder"]
    out_path = Path(job["out"])
    total = len(ids)
    started = time.perf_counter()
    count = 0
    with out_path.open("w") as handle:
        for image_id in ids:
            path = coco_root / "val2017" / by_id[image_id]["file_name"]
            image_u8, orig_hw = edge_runtime.preprocess(path, res, decoder=decoder)
            boxes, logits = edge_runtime.run_ortvalue(session, image_u8)
            det = edge_runtime.postprocess(boxes, logits, orig_hw, num_select)
            for score, label, box in zip(det["scores"], det["labels"], det["boxes"]):
                x1, y1, x2, y2 = (float(v) for v in box)
                handle.write(json.dumps({
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                }) + "\n")
            count += 1
            if count % 25 == 0 or count == total:
                elapsed = time.perf_counter() - started
                eta = elapsed / count * (total - count)
                print(f"[w{job['shard']}] {count}/{total} "
                      f"elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)


def coco_eval(coco_root: Path, predictions_path: Path,
              image_ids: list[int] | None = None) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(coco_root / "annotations" / "instances_val2017.json"))
    dt = gt.loadRes(str(predictions_path))
    ev = COCOeval(gt, dt, "bbox")
    ev.params.maxDets = [1, 10, 100]
    if image_ids is not None:
        ev.params.imgIds = [int(i) for i in image_ids]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl",
            "AR@1", "AR@10", "AR@100", "ARs", "ARm", "ARl"]
    return {k: float(v) for k, v in zip(keys, ev.stats)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run")
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--meta", type=Path, default=None,
                        help="model_meta.json for res/num_select (overrides --res)")
    parser.add_argument("--res", type=int, default=None)
    parser.add_argument("--num-select", type=int, default=None)
    parser.add_argument("--coco-root", type=Path, default=None)
    parser.add_argument("--decoder", choices=["cv2", "pil"], default="cv2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--spinning", action="store_true",
                        help="enable ORT intra-op spinning (off by default to prevent core contention)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--image-ids", type=Path, default=None,
                        help="JSON list of image ids to evaluate (subset)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--require-full-val2017", action="store_true",
                        help="fail before inference unless all 5,000 val2017 IDs are selected")
    args = parser.parse_args()

    if args.command == "__worker__":
        worker(json.loads(args.job.read_text()))
        return
    if args.coco_root is None or args.out is None or args.onnx is None:
        parser.error("need --onnx, --coco-root and --out")

    res = args.res
    num_select = args.num_select
    meta = None
    if args.meta:
        meta = json.loads(args.meta.read_text())
        res = res or int(meta["resolution"])
        num_select = num_select or int(meta["num_select"])
    if res is None or num_select is None:
        parser.error("need --res/--num-select or --meta")

    if args.workers < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers, threads and limit must be positive")
    entries = _load_val_entries(args.coco_root)
    all_ids = [e["id"] for e in entries]
    if len(all_ids) != len(set(all_ids)):
        parser.error("annotation file contains duplicate image IDs")
    ids = all_ids
    if args.image_ids:
        wanted = [int(i) for i in json.loads(args.image_ids.read_text())]
        if len(wanted) != len(set(wanted)):
            parser.error("requested image IDs contain duplicates")
        wanted_set = set(wanted)
        missing = wanted_set - set(all_ids)
        if missing:
            parser.error(f"{len(missing)} requested image ids not in val2017")
        ids = [i for i in all_ids if i in wanted_set]
    if args.limit is not None:
        ids = ids[:args.limit]
    if not ids:
        parser.error("no images selected")
    full_val2017 = len(all_ids) == len(ids) == 5000 and set(ids) == set(all_ids)
    if not full_val2017 and (args.require_full_val2017 or (args.limit is None and args.image_ids is None)):
        parser.error(f"full COCO val2017 requires all 5,000 unique annotation IDs (selected {len(ids)})")

    args.out.mkdir(parents=True, exist_ok=True)
    shards = [ids[i:: args.workers] for i in range(args.workers)]
    shards = [s for s in shards if s]
    tmp = Path(tempfile.mkdtemp(prefix="eval_edge_", dir=str(args.out)))
    procs = []
    shard_files = []
    for k, shard in enumerate(shards):
        pred_path = tmp / f"preds_{k}.jsonl"
        shard_files.append(pred_path)
        job = {"shard": k, "onnx": str(args.onnx), "coco_root": str(args.coco_root),
               "res": res, "num_select": num_select, "decoder": args.decoder,
               "threads": args.threads, "spinning": bool(args.spinning),
               "image_ids": shard, "out": str(pred_path)}
        job_path = tmp / f"job_{k}.json"
        job_path.write_text(json.dumps(job))
        cmd = [sys.executable, str(Path(__file__).resolve()), "__worker__",
               "--job", str(job_path)]
        procs.append(subprocess.Popen(cmd))
        print(f"[eval] shard {k}/{len(shards)} launched ({len(shard)} images)",
              flush=True)

    rc = 0
    for k, proc in enumerate(procs):
        rc |= proc.wait()
    if rc != 0:
        raise SystemExit(f"eval worker failed (rc={rc})")

    predictions = args.out / "predictions.json"
    with predictions.open("w") as out:
        out.write("[")
        first = True
        for path in shard_files:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                if not first:
                    out.write(",")
                out.write(line)
                first = False
        out.write("]")
    print(f"[eval] predictions -> {predictions}", flush=True)

    metrics = coco_eval(args.coco_root, predictions, image_ids=ids)
    metrics["model"] = str(args.onnx)
    metrics["decoder"] = args.decoder
    metrics["res"] = res
    metrics["images"] = len(ids)
    metrics["full_val2017"] = full_val2017
    metrics["datasets"] = edge_runtime.coco_ap_dataset(len(ids), full_val2017)
    metrics["image_ids_sha256"] = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    if meta:
        if "model_family" in meta:
            metrics["model_family"] = str(meta["model_family"])
        if "decoder_layers" in meta:
            metrics["decoder_layers"] = int(meta["decoder_layers"])
    (args.out / "ap.json").write_text(json.dumps(metrics, indent=2))
    print(f"[eval] AP={metrics['AP']:.4f} AP50={metrics['AP50']:.4f} "
          f"-> {args.out / 'ap.json'}", flush=True)


if __name__ == "__main__":
    main()
