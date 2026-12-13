"""Measure encoder/full-model/end-to-end latency for source, Stage 1 and Stage 2 models."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.models.backbone.encoder_pruning import (
    load_stage1_checkpoint,
    load_stage2_checkpoint,
)
from rfdetr.util.encoder_experiments import write_json
from rfdetr.models.backbone.encoder_recovery import (
    coco_dataset as _coco_dataset,
    configure_runtime as _configure_runtime,
    device_name as _device_name,
    load_source as _load_source,
    require as _require,
    sync as _sync,
)


def _validate_latency_config(config: Mapping[str, Any]) -> None:
    _require(config, ["model_checkpoint", "coco_root", "output_dir", "seed",
                      "model.resolution", "runtime.device", "runtime.precision",
                      "runtime.allow_tf32", "runtime.cudnn_benchmark",
                      "latency.models", "latency.batch_sizes", "latency.image_count",
                      "latency.warmup", "latency.rounds", "latency.measurements"])
    latency = config["latency"]
    if not isinstance(latency["models"], list) or not latency["models"]:
        raise ValueError("latency.models must be a nonempty list")
    for entry in latency["models"]:
        if (not isinstance(entry, Mapping) or entry.get("kind") not in {"source", "stage1", "stage2"}
                or not entry.get("label")):
            raise ValueError("latency.models entries need a label and kind in {source,stage1,stage2}")
        if entry["kind"] != "source" and not entry.get("checkpoint"):
            raise ValueError(f"latency model {entry['label']} needs a checkpoint")
    labels = [entry["label"] for entry in latency["models"]]
    if len(set(labels)) != len(labels):
        raise ValueError("latency.models labels must be unique")
    batch_sizes = latency["batch_sizes"]
    if (not isinstance(batch_sizes, list) or not batch_sizes
            or any(type(b) is not int or b < 1 for b in batch_sizes)):
        raise ValueError("latency.batch_sizes must be a nonempty list of positive integers")
    if (type(latency["image_count"]) is not int or latency["image_count"] < 1
            or type(latency["warmup"]) is not int or latency["warmup"] < 0
            or type(latency["measurements"]) is not int or latency["measurements"] < 1
            or type(latency["rounds"]) is not int or latency["rounds"] < 1):
        raise ValueError("latency.image_count/warmup/measurements/rounds are invalid")


def _load_latency_model(entry: Mapping[str, Any], config: Mapping[str, Any],
                        device: torch.device):
    model, _backbone, args, _info = _load_source(config, device)
    kind = entry["kind"]
    if kind == "stage1":
        model, _payload = load_stage1_checkpoint(str(entry["checkpoint"]), model, device)
    elif kind == "stage2":
        model, _payload = load_stage2_checkpoint(str(entry["checkpoint"]), model, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, args


def _backbone_of(model: torch.nn.Module) -> torch.nn.Module:
    return model.backbone[0].encoder.encoder


@torch.no_grad()
def _time_callable(device: torch.device, fn, warmup: int,
                   measurements: int) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(measurements):
        _sync(device)
        started = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


@torch.no_grad()
def _latency_worker(config: Mapping[str, Any], round_index: int, output_path: Path) -> None:
    device, seed = _configure_runtime(config)
    latency = config["latency"]
    data = _coco_dataset(Path(config["coco_root"]), "val", int(config["model"]["resolution"]))
    image_count = min(int(latency["image_count"]), len(data))
    indices = random.Random(int(config["seed"]) + round_index).sample(range(len(data)), image_count)
    models = []
    for entry in latency["models"]:
        model, args = _load_latency_model(entry, config, device)
        _criterion, postprocess = build_criterion_and_postprocessors(args)
        models.append((entry["label"], entry["kind"], model,
                       _backbone_of(model), postprocess))
    measurements: dict[str, Any] = {label: {"scopes": {}} for label, _k, _m, _b, _p in models}
    for batch_size in latency["batch_sizes"]:
        for scope in ("encoder_forward", "full_model_forward"):
            for order in (list(range(len(models))), list(reversed(range(len(models))))):
                for index in order:
                    label, _kind, model, backbone, _post = models[index]
                    resolution = int(config["model"]["resolution"])
                    images = torch.randn(
                        [batch_size, 3, resolution, resolution],
                        generator=torch.Generator().manual_seed(seed + index),
                        dtype=torch.float32).to(device)
                    callable_ = (lambda: backbone(images)) if scope == "encoder_forward" \
                        else (lambda: model(images))
                    cell = f"{scope}:b{batch_size}"
                    print(f"[latency] round {round_index + 1} {label} {cell}", flush=True)
                    try:
                        samples = _time_callable(device, callable_, int(latency["warmup"]),
                                                 int(latency["measurements"]))
                    except torch.cuda.OutOfMemoryError:
                        print(f"[latency] OOM: {label} {cell} skipped", flush=True)
                        del images
                        torch.cuda.empty_cache()
                        continue
                    slot = measurements[label]["scopes"].setdefault(
                        cell, {"per_image_ms": [], "batch_ms": []})
                    slot["per_image_ms"].extend(s / batch_size for s in samples)
                    slot["batch_ms"].extend(samples)
                    del images
    for batch_size in latency["batch_sizes"]:
        for order in (list(range(len(models))), list(reversed(range(len(models))))):
            for index in order:
                label, _kind, model, _bb, postprocess = models[index]
                if latency.get("skip_end_to_end"):
                    continue
                print(f"[latency] round {round_index + 1} {label} end_to_end:b{batch_size}", flush=True)
                per_image = []
                batch_ms = []
                for w in range(int(latency["warmup"])):
                    warm_indices = [indices[(w * batch_size + j) % len(indices)]
                                    for j in range(batch_size)]
                    warm_items = [data[i] for i in warm_indices]
                    batch = torch.stack([item[0] for item in warm_items]).to(device)
                    sizes = torch.stack([item[1]["orig_size"] for item in warm_items]).to(device)
                    prediction = postprocess(model(batch), sizes)
                    for row in prediction:
                        {key: value.cpu() for key, value in row.items() if torch.is_tensor(value)}
                _sync(device)
                position = 0
                while position < len(indices):
                    batch_indices = indices[position:position + batch_size]
                    _sync(device)
                    started = time.perf_counter()
                    items = [data[i] for i in batch_indices]
                    batch = torch.stack([item[0] for item in items]).to(device)
                    sizes = torch.stack([item[1]["orig_size"] for item in items]).to(device)
                    predictions = postprocess(model(batch), sizes)
                    for row in predictions:
                        {key: value.cpu() for key, value in row.items() if torch.is_tensor(value)}
                    _sync(device)
                    elapsed = (time.perf_counter() - started) * 1000.0
                    per_image.extend([elapsed / len(batch_indices)] * len(batch_indices))
                    batch_ms.append(elapsed)
                    position += batch_size
                cell = f"end_to_end:b{batch_size}"
                slot = measurements[label]["scopes"].setdefault(
                    cell, {"per_image_ms": [], "batch_ms": []})
                slot["per_image_ms"].extend(per_image)
                slot["batch_ms"].extend(batch_ms)
    write_json(output_path, {
        "round": round_index + 1, "seed": int(config["seed"]) + round_index,
        "device_name": _device_name(device),
        "models": [{"label": label, "kind": kind} for label, kind, _m, _b, _p in models],
        "image_indices": indices, "measurements": measurements})


def _stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1) + 0.5))]
    return {"mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples),
            "p95_ms": p95, "count": len(samples)}


def _aggregate(round_paths: list[Path]) -> dict[str, Any]:
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in round_paths]
    labels = [entry["label"] for entry in payloads[0]["models"]]
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for payload in payloads:
        for label in labels:
            for cell, values in payload["measurements"][label]["scopes"].items():
                slot = cells.setdefault((label, cell), {"rounds": [], "all": []})
                per_image = values["per_image_ms"]
                slot["rounds"].append(_stats(per_image))
                slot["all"].extend(per_image)
    summary: dict[str, Any] = {}
    for (label, cell), slot in sorted(cells.items()):
        summary.setdefault(label, {})[cell] = {"rounds": slot["rounds"],
                                               "across_rounds": _stats(slot["all"])}
    ratios: dict[str, Any] = {}
    reference = summary.get("source")
    if reference is not None:
        for label in labels:
            if label == "source":
                continue
            for cell, stats in summary[label].items():
                if cell in reference:
                    base = reference[cell]["across_rounds"]
                    ratios.setdefault(label, {})[cell] = {
                        "mean_ratio": stats["across_rounds"]["mean_ms"] / base["mean_ms"],
                        "p50_ratio": stats["across_rounds"]["p50_ms"] / base["p50_ms"]}
    return {"labels": labels, "device_name": payloads[0]["device_name"],
            "summary": summary, "ratios_vs_source": ratios}


def _markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Encoder latency summary", "",
             f"Device: {report['device_name']}", "",
             "| model | scope | mean ms/img | P50 ms/img | P95 ms/img | n |",
             "|---|---|---:|---:|---:|---:|"]
    for label in report["labels"]:
        for cell, stats in report["summary"].get(label, {}).items():
            merged = stats["across_rounds"]
            lines.append(f"| {label} | {cell} | {merged['mean_ms']:.3f} | "
                         f"{merged['p50_ms']:.3f} | {merged['p95_ms']:.3f} | {merged['count']} |")
    lines.append("")
    return "\n".join(lines)


def run_latency(config: Mapping[str, Any], config_path: Path) -> Path:
    _validate_latency_config(config)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    rounds = int(config["latency"]["rounds"])
    script = Path(__file__).resolve()
    round_paths = []
    for round_index in range(rounds):
        round_path = output / f"latency_round_{round_index + 1}.json"
        subprocess.run([sys.executable, str(script), "__latency-worker", "--config",
                        str(config_path.resolve()), "--round-index", str(round_index),
                        "--round-output", str(round_path)], cwd=ROOT, check=True)
        round_paths.append(round_path)
    report = _aggregate(round_paths)
    report["round_files"] = [str(path.resolve()) for path in round_paths]
    report["latency_config"] = dict(config["latency"])
    report_path = output / "latency_report.json"
    write_json(report_path, report)
    (output / "latency_summary.md").write_text(_markdown(report), encoding="utf-8")
    print(f"Wrote latency report: {report_path}", flush=True)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?")
    parser.add_argument("config_positional", nargs="?")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--round-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--round-output", type=Path, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.command == "__latency-worker":
        if cli.config is None or cli.round_index is None or cli.round_output is None:
            parser.error("latency worker requires --config, --round-index, --round-output")
        config = json.loads(cli.config.read_text(encoding="utf-8"))
        _validate_latency_config(config)
        _latency_worker(config, cli.round_index, cli.round_output)
        return
    config_path = cli.config or (Path(cli.config_positional) if cli.config_positional
                                 else (Path(cli.command) if cli.command else None))
    if config_path is None:
        parser.error("Provide a latency config JSON path")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_latency(config, config_path)


if __name__ == "__main__":
    main()
