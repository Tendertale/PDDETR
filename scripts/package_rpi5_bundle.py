"""Package the Raspberry Pi 5 deployment bundle (rpi5_bundle.tar.gz).

Layout inside the tarball (bundle root):
  edge_runtime.py, bench_rpi.py, run_rpi.sh, requirements-rpi.txt
  models.json
  models/<name>/model.onnx (+ model_meta.json / refs.npz / consistency.json /
      quant_meta.json when present)
  images/  (fixed 200 val2017 images for e2e benchmarks)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_SEED = 20261028


def select_e2e_images(coco_root: Path, count: int, seed: int) -> list[dict]:
    ann = json.loads((coco_root / "annotations" / "instances_val2017.json").read_text())
    entries = sorted(ann["images"], key=lambda e: int(e["id"]))
    picked = random.Random(seed + 1).sample(entries, min(count, len(entries)))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="output .tar.gz path")
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument("--models-config", type=Path, required=True,
                        help="JSON list: [{name, dir, onnx, res, num_select, precision}]")
    args = parser.parse_args()

    specs = json.loads(args.models_config.read_text())["models"]
    stage = Path(tempfile.mkdtemp(prefix="rpi5_bundle_", dir=str(args.out.parent)))
    try:
        for name in ("edge_runtime.py", "bench_rpi.py", "run_rpi.sh",
                     "requirements-rpi.txt"):
            shutil.copy2(ROOT / "deploy" / "rpi5" / name, stage / name)
        (stage / "run_rpi.sh").chmod(0o755)

        models_json = {"models": []}
        for spec in specs:
            src_dir = Path(spec["dir"])
            dst_dir = stage / "models" / spec["name"]
            dst_dir.mkdir(parents=True, exist_ok=True)
            entry = {"name": spec["name"], "res": int(spec["res"]),
                     "num_select": int(spec["num_select"]),
                     "precision": spec["precision"]}
            shutil.copy2(src_dir / spec["onnx"], dst_dir / "model.onnx")
            entry["onnx"] = f"models/{spec['name']}/model.onnx"
            for extra, key in (("model_meta.json", None), ("quant_meta.json", None),
                               ("model.quant_meta.json", None),
                               ("fp16_cast_report.json", None),
                               ("consistency.json", None), ("refs.npz", "refs")):
                src = src_dir / extra
                if src.exists():
                    shutil.copy2(src, dst_dir / extra)
                    if key:
                        entry[key] = f"models/{spec['name']}/{extra}"
            models_json["models"].append(entry)
            print(f"[bundle] added {spec['name']}", flush=True)

        images_dir = stage / "images"
        images_dir.mkdir()
        for entry in select_e2e_images(args.coco_root, args.images, BUNDLE_SEED):
            shutil.copy2(args.coco_root / "val2017" / entry["file_name"],
                         images_dir / entry["file_name"])
        (stage / "models.json").write_text(json.dumps(models_json, indent=2))

        with tarfile.open(args.out, "w:gz") as tar:
            tar.add(stage, arcname="rpi5_bundle")
        size_mb = args.out.stat().st_size / 1e6
        print(f"[bundle] wrote {args.out} ({size_mb:.1f} MB, "
              f"{len(models_json['models'])} models, "
              f"{len(list(images_dir.iterdir()))} images)", flush=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
