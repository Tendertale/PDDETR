"""Prepare, export, quantize, evaluate, and bundle Wave 1 edge experiments.

Reads an experiment matrix JSON (see configs/edge_experiment_matrix.example.json),
runs export_edge_onnx.py -> quantize_edge_int8.py -> optional eval_edge_onnx_coco.py
-> package_rpi5_bundle.py, or prints the full plan with --dry-run.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_cmd(cmd: list[str], dry_run: bool) -> None:
    print(f"[cmd] {shlex.join(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def _export_cmd(exp: dict, model_spec: dict, exp_dir: Path, coco_root: str) -> list[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "export_edge_onnx.py"),
        "--kind", model_spec["kind"],
        "--checkpoint", str(model_spec["checkpoint"]),
        "--resolution", str(int(model_spec["resolution"])),
        "--out", str(exp_dir),
        "--coco-root", str(coco_root),
    ]
    if model_spec.get("base_checkpoint"):
        cmd.extend(["--base-checkpoint", str(model_spec["base_checkpoint"])])
    if model_spec.get("stage2_config"):
        cmd.extend(["--stage2-config", str(model_spec["stage2_config"])])
    if exp.get("simplify"):
        cmd.append("--simplify")
    if exp.get("fold_layerscale"):
        cmd.append("--fold-layerscale")
    if exp.get("eager_attention"):
        cmd.append("--eager-attention")
    return cmd


def _quant_cmd(exp: dict, model_spec: dict, src_dir: Path, exp_dir: Path,
               coco_root: str) -> list[str]:
    variant = exp.get("quant_variant", "int8_dynamic")
    cmd = [
        sys.executable, str(ROOT / "scripts" / "quantize_edge_int8.py"),
        "--onnx", str(src_dir / "model.onnx"),
        "--out", str(exp_dir / "model.onnx"),
        "--meta", str(exp_dir / "quant_meta.json"),
        "--variant", variant,
    ]
    if exp.get("dynamic_per_channel"):
        cmd.append("--dynamic-per-channel")
    if exp.get("dynamic_include_conv"):
        cmd.append("--dynamic-include-conv")
    if exp.get("vit_fusion"):
        cmd.extend(["--vit-fusion", str(exp["vit_fusion"])])
    if exp.get("quantize_attention"):
        cmd.append("--quantize-attention")
    if exp.get("act_type"):
        cmd.extend(["--act-type", str(exp["act_type"])])
    if exp.get("groups"):
        cmd.extend(["--groups", str(exp["groups"])])
    for expected in exp.get("expect_op_counts", []):
        cmd.extend(["--expect-op-count", expected])
    if variant != "int8_dynamic":
        cmd.extend(["--coco-root", str(coco_root),
                    "--res", str(int(model_spec["resolution"]))])
    return cmd


def _eval_cmd(model_spec: dict, exp_dir: Path, coco_root: str, num_select: int,
              eval_limit: int | None, eval_workers: int, eval_threads: int,
              eval_image_ids: Path | None, eval_decoder: str,
              eval_spinning: bool) -> list[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_edge_onnx_coco.py"),
        "--onnx", str(exp_dir / "model.onnx"),
        "--res", str(int(model_spec["resolution"])),
        "--num-select", str(int(num_select)),
        "--coco-root", str(coco_root),
        "--decoder", eval_decoder,
        "--workers", str(int(eval_workers)),
        "--threads", str(int(eval_threads)),
        "--out", str(exp_dir),
    ]
    if eval_image_ids is not None:
        cmd.extend(["--image-ids", str(eval_image_ids)])
    if eval_limit is not None:
        cmd.extend(["--limit", str(int(eval_limit))])
    if eval_limit is None and eval_image_ids is None:
        cmd.append("--require-full-val2017")
    if eval_spinning:
        cmd.append("--spinning")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, default=None,
                        help="overrides coco_root in --config")
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--eval-image-ids", type=Path, default=None)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--eval-threads", type=int, default=4)
    parser.add_argument("--eval-decoder", choices=["cv2", "pil"], default="cv2")
    parser.add_argument("--eval-spinning", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    coco_root = str(args.coco_root) if args.coco_root is not None else str(cfg["coco_root"])
    num_select = int(cfg.get("num_select", 300))
    bundle_images = int(cfg.get("bundle_images", 200))
    checkpoints = cfg["checkpoints"]
    experiments = cfg["experiments"]

    out_dir = args.out_dir
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    models_config = {"models": []}
    for exp in experiments:
        name = exp["name"]
        model_spec = checkpoints[exp["model_key"]]
        exp_dir = out_dir / name
        onnx_path = exp_dir / "model.onnx"

        if exp.get("quantize_from"):
            src_dir = out_dir / exp["quantize_from"]
            if args.skip_existing and onnx_path.exists():
                if exp.get("expect_op_counts"):
                    check_cmd = _quant_cmd(exp, model_spec, src_dir, exp_dir, coco_root)
                    _run_cmd([*check_cmd, "--check", str(onnx_path)], args.dry_run)
                print(f"[skip] {name} quantize (exists: {onnx_path})", flush=True)
            else:
                if not args.dry_run:
                    exp_dir.mkdir(parents=True, exist_ok=True)
                    for sidecar in ("model_meta.json", "refs.npz"):
                        if (src_dir / sidecar).exists():
                            shutil.copy2(src_dir / sidecar, exp_dir / sidecar)
                _run_cmd(_quant_cmd(exp, model_spec, src_dir, exp_dir, coco_root),
                         args.dry_run)
        else:
            consistency_path = exp_dir / "consistency.json"
            consistency = json.loads(consistency_path.read_text()) if consistency_path.is_file() else {}
            if (args.skip_existing and onnx_path.exists() and consistency.get("passed") is True
                    and consistency.get("finite") is True and (exp_dir / "model_meta.json").is_file()):
                print(f"[skip] {name} export (verified: {onnx_path})", flush=True)
            else:
                _run_cmd(_export_cmd(exp, model_spec, exp_dir, coco_root),
                         args.dry_run)

        if not args.skip_eval:
            ap_path = exp_dir / "ap.json"
            diagnostic = args.eval_limit is not None or args.eval_image_ids is not None
            prior_ap = json.loads(ap_path.read_text()) if ap_path.is_file() else {}
            eligible_ap = diagnostic or (prior_ap.get("images") == 5000 and prior_ap.get("full_val2017") is True)
            if args.skip_existing and ap_path.is_file() and eligible_ap:
                print(f"[skip] {name} eval (exists: {ap_path})", flush=True)
            else:
                _run_cmd(_eval_cmd(
                    model_spec, exp_dir, coco_root,
                    int(exp.get("num_select", num_select)),
                    args.eval_limit, args.eval_workers, args.eval_threads,
                    args.eval_image_ids, args.eval_decoder, args.eval_spinning,
                ), args.dry_run)

        entry = {
            "name": name,
            "dir": str(exp_dir),
            "onnx": "model.onnx",
            "res": int(model_spec["resolution"]),
            "num_select": int(exp.get("num_select", num_select)),
            "precision": exp["precision"],
        }
        for opt_key in ("group", "baseline", "nano_ref", "notes"):
            if exp.get(opt_key) is not None:
                entry[opt_key] = exp[opt_key]
        models_config["models"].append(entry)

    models_config_path = out_dir / "models_config.json"
    models_config_text = json.dumps(models_config, indent=2)
    if args.dry_run:
        print(f"\n[dry-run] generated {models_config_path}:\n{models_config_text}\n",
              flush=True)
    else:
        models_config_path.write_text(models_config_text)
        print(f"[prep] wrote {models_config_path}", flush=True)

    bundle_cmd = [
        sys.executable, str(ROOT / "scripts" / "package_rpi5_bundle.py"),
        "--coco-root", coco_root,
        "--out", str(out_dir / "rpi5_bundle.tar.gz"),
        "--images", str(bundle_images),
        "--models-config", str(models_config_path),
    ]
    _run_cmd(bundle_cmd, args.dry_run)


if __name__ == "__main__":
    main()
