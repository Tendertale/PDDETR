"""Shared data, COCO evaluation and status helpers for Encoder experiments."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from rfdetr.datasets.coco import CocoDetection, make_coco_transforms
from rfdetr.datasets.coco_eval import CocoEvaluator
from rfdetr.models import build_criterion_and_postprocessors
from rfdetr.util.misc import nested_tensor_from_tensor_list


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def report(output: Path, phase: str, **data: object) -> None:
    payload = {"phase": phase, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **data}
    write_json(output / "status.json", payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def dataset(root: Path, split: str, resolution: int) -> CocoDetection:
    return CocoDetection(
        root / f"{split}2017",
        root / "annotations" / f"instances_{split}2017.json",
        transforms=make_coco_transforms("val_speed", resolution),
    )


def images(data: CocoDetection, count: int):
    for index in range(min(count, len(data))):
        image, target = data[index]
        yield int(target["image_id"]), image, target


def images_by_ids(data: CocoDetection, image_ids: list[int]):
    if len(image_ids) != len(set(image_ids)) or not image_ids:
        raise ValueError("Image ID list must be nonempty and unique")
    lookup = {int(image_id): index for index, image_id in enumerate(data.ids)}
    missing = [image_id for image_id in image_ids if image_id not in lookup]
    if missing:
        raise ValueError(f"Image IDs missing from dataset: {missing[:8]}")
    for image_id in image_ids:
        image, target = data[lookup[image_id]]
        actual_id = int(target["image_id"])
        if actual_id != image_id:
            raise ValueError(f"Dataset ID mapping changed for image {image_id}")
        yield image_id, image, target


def _iter_eval_chunks(selected, batch_size: int):
    chunk = []
    for item in selected:
        chunk.append(item)
        if len(chunk) == batch_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


@torch.no_grad()
def measure_ap(model, args, data, count, device, output, label, image_ids=None,
               batch_size: int = 16, on_image=None):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"measure_ap requires a positive integer batch_size, got {batch_size}")
    model.eval()
    _, postprocessors = build_criterion_and_postprocessors(args)
    evaluator = CocoEvaluator(data.coco, ("bbox",), max_dets=100)
    ids = []
    with (output / f"{label}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        selected = images(data, count) if image_ids is None else images_by_ids(data, image_ids)
        for chunk in _iter_eval_chunks(selected, batch_size):
            tensors = [item[1] for item in chunk]
            if all(t.shape == tensors[0].shape for t in tensors[1:]):
                batch_inputs = torch.stack(tensors, dim=0).to(device)
            else:
                batch_inputs = nested_tensor_from_tensor_list(tensors).to(device)
            orig_sizes = torch.stack([item[2]["orig_size"] for item in chunk], dim=0).to(device)
            predictions = model(batch_inputs)
            results = postprocessors(predictions, orig_sizes)
            for (image_id, _, _), raw_result in zip(chunk, results):
                result = {key: value.detach().cpu() for key, value in raw_result.items()}
                for row in evaluator.prepare_for_coco_detection({image_id: result}):
                    stream.write(json.dumps(row) + "\n")
                evaluator.update({image_id: result})
                ids.append(image_id)
                if on_image is not None:
                    on_image(len(ids))
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.coco_eval["bbox"].stats
    indices = {"AP": 0, "AP50": 1, "AP75": 2, "APS": 3, "APM": 4, "APL": 5, "AR100": 8}
    return {"metrics": {name: float(stats[index]) * 100 if stats[index] >= 0 else None for name, index in indices.items()},
            "image_ids": ids, "sample_count": len(ids), "scale": "0-100", "max_dets": 100,
            "split": "val2017", "full_coco_val2017": len(ids) == len(data) == 5000}
