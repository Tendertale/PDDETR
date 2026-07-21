#!/usr/bin/env python3
"""按 VibeRDP 口径评估外部检测器的 COCO 精度、延迟和参数量。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    repo: str
    weights: str
    config: str | None = None
    url: str | None = None
    ref_params_m: float | None = None


MODELS: dict[str, ModelSpec] = {
    "RT-DETR-R34": ModelSpec(
        name="RT-DETR-R34",
        family="rtdetr",
        repo="https://github.com/lyuwenyu/RT-DETR",
        config="rtdetr_pytorch/configs/rtdetr/rtdetr_r34vd_6x_coco.yml",
        weights="rtdetr_r34vd_dec4_6x_coco_from_paddle.pth",
        url="https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r34vd_dec4_6x_coco_from_paddle.pth",
        ref_params_m=31.0,
    ),
    "RT-DETR-R50": ModelSpec(
        name="RT-DETR-R50",
        family="rtdetr",
        repo="https://github.com/lyuwenyu/RT-DETR",
        config="rtdetr_pytorch/configs/rtdetr/rtdetr_r50vd_6x_coco.yml",
        weights="rtdetr_r50vd_6x_coco_from_paddle.pth",
        url="https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth",
        ref_params_m=42.0,
    ),
    "RT-DETR-R101": ModelSpec(
        name="RT-DETR-R101",
        family="rtdetr",
        repo="https://github.com/lyuwenyu/RT-DETR",
        config="rtdetr_pytorch/configs/rtdetr/rtdetr_r101vd_6x_coco.yml",
        weights="rtdetr_r101vd_6x_coco_from_paddle.pth",
        url="https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r101vd_6x_coco_from_paddle.pth",
        ref_params_m=76.0,
    ),
    "YOLOv8m": ModelSpec("YOLOv8m", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov8m.pt"),
    "YOLOv8l": ModelSpec("YOLOv8l", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov8l.pt"),
    "YOLOv8x": ModelSpec("YOLOv8x", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov8x.pt"),
    "YOLOv5n": ModelSpec("YOLOv5n", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov5nu.pt"),
    "YOLOv5s": ModelSpec("YOLOv5s", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov5su.pt"),
    "YOLOv5m": ModelSpec("YOLOv5m", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov5mu.pt"),
    "YOLOv5l": ModelSpec("YOLOv5l", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov5lu.pt"),
    "YOLOv5x": ModelSpec("YOLOv5x", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolov5xu.pt"),
    "YOLO26s": ModelSpec("YOLO26s", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolo26s.pt"),
    "YOLO26m": ModelSpec("YOLO26m", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolo26m.pt"),
    "YOLO26l": ModelSpec("YOLO26l", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolo26l.pt", ref_params_m=24.8),
    "YOLO26x": ModelSpec("YOLO26x", "ultralytics", "https://github.com/ultralytics/ultralytics", "yolo26x.pt", ref_params_m=55.7),
}

ULTRALYTICS_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"

FIELDS = [
    "model",
    "repo",
    "weights",
    "params_m",
    "map50_95",
    "map50",
    "latency_ms_mean",
    "latency_ms_p50",
    "latency_ms_p90",
    "latency_ms_p95",
    "fps",
    "imgsz",
    "batch",
    "device",
    "measure_images",
    "status",
    "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--coco-dir", type=Path, default=Path("/home/ardeon/datasets/coco2017"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/home/ardeon/datasets/weights/external_detectors"))
    parser.add_argument("--rtdetr-repo", type=Path, default=Path("/home/ardeon/ComputerVision/external_models/RT-DETR"))
    parser.add_argument("--ultralytics-repo", type=Path, default=Path("/home/ardeon/ComputerVision/external_models/ultralytics"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/external_eval"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-iters", type=int, default=50)
    parser.add_argument("--measure-images", type=int, default=5000)
    parser.add_argument("--skip-map", action="store_true")
    return parser.parse_args()


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def write_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "external_eval_results.json"
    csv_path = output_dir / "external_eval_results.csv"
    md_path = output_dir / "external_eval_results.md"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows([{key: row.get(key) for key in FIELDS} for row in rows])
    lines = ["| " + " | ".join(FIELDS) + " |", "|" + "|".join(["---"] * len(FIELDS)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")) for key in FIELDS) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_existing_rows(output_dir: Path) -> list[dict[str, Any]]:
    json_path = output_dir / "external_eval_results.json"
    if not json_path.exists():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"结果文件格式错误: {json_path}")
    return [row for row in data if isinstance(row, dict)]


def upsert_row(rows: list[dict[str, Any]], row: dict[str, Any]) -> list[dict[str, Any]]:
    return [old for old in rows if old.get("model") != row.get("model")] + [row]


def eval_ultralytics(spec: ModelSpec, args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(args.ultralytics_repo))
    from ultralytics import YOLO

    weight_path = args.weights_dir / spec.weights
    download(f"{ULTRALYTICS_RELEASE}/{spec.weights}", weight_path)
    model = YOLO(str(weight_path))
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    metrics = None
    if not args.skip_map:
        data_yaml = prepare_yolo_coco_view(args)
        metrics = model.val(
            data=str(data_yaml),
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.num_workers,
            plots=False,
            save_json=True,
            verbose=False,
        )
    latency = benchmark_ultralytics(model, args)
    return {
        "model": spec.name,
        "repo": spec.repo,
        "weights": str(weight_path),
        "params_m": round(params_m, 3),
        "map50_95": round(float(metrics.box.map), 6) if metrics is not None else None,
        "map50": round(float(metrics.box.map50), 6) if metrics is not None else None,
        **latency,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "status": "ok",
        "error": "",
    }


def prepare_yolo_coco_view(args: argparse.Namespace) -> Path:
    """生成 Ultralytics 可直接读取的 COCO val YOLO 标签视图。"""
    import shutil

    view = args.output_dir / "coco_yolo_view"
    image_dir = view / "images" / "val2017"
    label_dir = view / "labels" / "val2017"
    done = view / ".labels_done"
    if not done.exists():
        if view.exists():
            shutil.rmtree(view)
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        ann_path = args.coco_dir / "annotations" / "instances_val2017.json"
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        cat_ids = sorted(cat["id"] for cat in data["categories"])
        cat_to_yolo = {cat_id: idx for idx, cat_id in enumerate(cat_ids)}
        images = {int(img["id"]): img for img in data["images"]}
        labels: dict[int, list[str]] = defaultdict(list)
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            img = images[int(ann["image_id"])]
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w <= 0 or h <= 0:
                continue
            xc = (x + w / 2.0) / float(img["width"])
            yc = (y + h / 2.0) / float(img["height"])
            labels[int(ann["image_id"])].append(
                f"{cat_to_yolo[int(ann['category_id'])]} {xc:.8f} {yc:.8f} {w / float(img['width']):.8f} {h / float(img['height']):.8f}\n"
            )
        for image_id, img in images.items():
            src = args.coco_dir / "val2017" / img["file_name"]
            dst = image_dir / img["file_name"]
            if not dst.exists():
                dst.symlink_to(src)
            (label_dir / Path(img["file_name"]).with_suffix(".txt").name).write_text(
                "".join(labels.get(image_id, [])),
                encoding="utf-8",
            )
        done.write_text("ok\n", encoding="utf-8")
    for cache in [image_dir.with_suffix(".cache"), image_dir / "val2017.cache", args.coco_dir / "val2017.cache"]:
        if cache.exists():
            cache.unlink()
    data_yaml = args.output_dir / "coco_ultralytics.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {view}",
                "train: images/val2017",
                "val: images/val2017",
                "names:",
                *[f"  {idx}: class_{idx}" for idx in range(80)],
                "",
            ]
        ),
        encoding="utf-8",
    )
    return data_yaml


def benchmark_ultralytics(model: Any, args: argparse.Namespace) -> dict[str, Any]:
    import cv2
    from ultralytics.data.augment import LetterBox

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    model.model.to(device).eval()
    image_paths = sorted((args.coco_dir / "val2017").glob("*.jpg"))[: args.measure_images]
    if not image_paths:
        raise FileNotFoundError(f"COCO val images not found: {args.coco_dir / 'val2017'}")
    transform = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False, stride=32)
    latencies: list[float] = []

    def load_tensor(path: Path) -> torch.Tensor:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        image = transform(image=image)
        image = image[..., ::-1].transpose(2, 0, 1)
        image = torch.from_numpy(image.copy()).float().div_(255.0).unsqueeze(0)
        return image.to(device)

    with torch.inference_mode():
        for path in image_paths[: args.warmup_iters]:
            tensor = load_tensor(path)
            _ = model.model(tensor)
            del tensor
        sync_cuda(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for path in image_paths:
            tensor = load_tensor(path)
            sync_cuda(device)
            start = time.perf_counter()
            _ = model.model(tensor)
            sync_cuda(device)
            latencies.append((time.perf_counter() - start) * 1000.0)
            del tensor
    values = torch.tensor(latencies, dtype=torch.float64)
    mean_ms = float(values.mean().item())
    return {
        "latency_ms_mean": round(mean_ms, 6),
        "latency_ms_p50": round(float(torch.quantile(values, 0.50).item()), 6),
        "latency_ms_p90": round(float(torch.quantile(values, 0.90).item()), 6),
        "latency_ms_p95": round(float(torch.quantile(values, 0.95).item()), 6),
        "fps": round(1000.0 / mean_ms, 6),
        "measure_images": len(latencies),
    }


def make_rtdetr_config(spec: ModelSpec, args: argparse.Namespace) -> Path:
    assert spec.config is not None
    src = args.rtdetr_repo / spec.config
    sys.path.insert(0, str(args.rtdetr_repo / "rtdetr_pytorch"))
    from src.core.yaml_utils import load_config

    cfg = load_config(str(src))
    cfg.pop("__include__", None)
    cfg["output_dir"] = str(args.output_dir / spec.name)
    cfg["device"] = args.device
    cfg["val_dataloader"]["batch_size"] = args.batch
    cfg["val_dataloader"]["num_workers"] = args.num_workers
    cfg["val_dataloader"]["dataset"]["img_folder"] = str(args.coco_dir / "val2017")
    cfg["val_dataloader"]["dataset"]["ann_file"] = str(args.coco_dir / "annotations" / "instances_val2017.json")
    out = args.output_dir / "rtdetr_configs" / f"{spec.name}.yml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def eval_rtdetr(spec: ModelSpec, args: argparse.Namespace) -> dict[str, Any]:
    assert spec.url is not None
    weight_path = args.weights_dir / spec.weights
    download(spec.url, weight_path)
    cfg_path = make_rtdetr_config(spec, args)
    repo = args.rtdetr_repo / "rtdetr_pytorch"
    stats = None if args.skip_map else eval_rtdetr_map(cfg_path, weight_path, repo)
    params_m = rtdetr_params_m(spec, cfg_path, weight_path, repo)
    latency = benchmark_rtdetr(spec, cfg_path, weight_path, repo, args)
    return {
        "model": spec.name,
        "repo": spec.repo,
        "weights": str(weight_path),
        "params_m": round(params_m, 3),
        "map50_95": round(stats["map50_95"], 6) if stats is not None else None,
        "map50": round(stats["map50"], 6) if stats is not None else None,
        **latency,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "status": "ok",
        "error": "",
    }


def load_rtdetr_model(cfg_path: Path, weight_path: Path, repo: Path) -> tuple[Any, Any]:
    sys.path.insert(0, str(repo))
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(cfg_path), resume=str(weight_path))
    model = cfg.model
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    model.load_state_dict(state)
    return model, cfg


def eval_rtdetr_map(cfg_path: Path, weight_path: Path, repo: Path) -> dict[str, float]:
    model, cfg = load_rtdetr_model(cfg_path, weight_path, repo)
    from src.data import get_coco_api_from_dataset
    from src.misc import dist
    from src.solver.det_engine import evaluate

    device = torch.device(cfg.device if torch.cuda.is_available() or not str(cfg.device).startswith("cuda") else "cpu")
    model = model.to(device)
    criterion = cfg.criterion.to(device)
    loader = dist.warp_loader(cfg.val_dataloader, shuffle=cfg.val_dataloader.shuffle)
    base_ds = get_coco_api_from_dataset(loader.dataset)
    stats, _evaluator = evaluate(model, criterion, cfg.postprocessor, loader, base_ds, device, cfg.output_dir)
    bbox = stats.get("coco_eval_bbox", [])
    if len(bbox) < 2:
        raise RuntimeError("RT-DETR evaluator did not return bbox COCO stats.")
    return {"map50_95": float(bbox[0]), "map50": float(bbox[1])}


def rtdetr_params_m(spec: ModelSpec, cfg_path: Path, weight_path: Path, repo: Path) -> float:
    model, _cfg = load_rtdetr_model(cfg_path, weight_path, repo)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    return params_m if params_m > 0 else float(spec.ref_params_m or 0.0)


def benchmark_rtdetr(spec: ModelSpec, cfg_path: Path, weight_path: Path, repo: Path, args: argparse.Namespace) -> dict[str, Any]:
    model, cfg = load_rtdetr_model(cfg_path, weight_path, repo)
    from src.misc import dist

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    model = model.to(device).eval()
    loader = dist.warp_loader(cfg.val_dataloader, shuffle=cfg.val_dataloader.shuffle)
    latencies: list[float] = []
    seen = 0
    with torch.inference_mode():
        for idx, (samples, _targets) in enumerate(loader):
            samples = samples.to(device)
            if idx < args.warmup_iters:
                _ = model(samples)
                continue
            if seen >= args.measure_images:
                break
            sync_cuda(device)
            start = time.perf_counter()
            _ = model(samples)
            sync_cuda(device)
            latencies.append((time.perf_counter() - start) * 1000.0)
            seen += int(samples.tensors.shape[0]) if hasattr(samples, "tensors") else args.batch
    if not latencies:
        raise RuntimeError("No RT-DETR latency samples collected.")
    values = torch.tensor(latencies, dtype=torch.float64)
    mean_ms = float(values.mean().item())
    return {
        "latency_ms_mean": round(mean_ms, 6),
        "latency_ms_p50": round(float(torch.quantile(values, 0.50).item()), 6),
        "latency_ms_p90": round(float(torch.quantile(values, 0.90).item()), 6),
        "latency_ms_p95": round(float(torch.quantile(values, 0.95).item()), 6),
        "fps": round(1000.0 / mean_ms, 6),
        "measure_images": seen,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_existing_rows(args.output_dir)
    for name in args.models:
        spec = MODELS[name]
        try:
            row = eval_ultralytics(spec, args) if spec.family == "ultralytics" else eval_rtdetr(spec, args)
        except Exception as exc:
            row = {
                "model": spec.name,
                "repo": spec.repo,
                "weights": spec.weights,
                "params_m": finite_or_none(spec.ref_params_m),
                "map50_95": None,
                "map50": None,
                "latency_ms_mean": None,
                "latency_ms_p50": None,
                "latency_ms_p90": None,
                "latency_ms_p95": None,
                "fps": None,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "device": args.device,
                "measure_images": args.measure_images,
                "status": "failed",
                "error": str(exc).replace("\n", " ")[:1000],
            }
        rows = upsert_row(rows, row)
        write_outputs(rows, args.output_dir)
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
