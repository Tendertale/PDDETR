#!/usr/bin/env python3
"""Create a fixed 500-image latency sample from COCO val2017."""

import argparse
import json
import platform
import random
import re
import sys
from pathlib import Path


SAMPLE_COUNT = 500


def read_val_image_ids(coco_root: Path) -> tuple[list[int], int]:
    annotations = coco_root / "annotations" / "instances_val2017.json"
    image_root = coco_root / "val2017"
    payload = json.loads(annotations.read_text(encoding="utf-8-sig"))
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not images:
        raise ValueError("val2017 annotations must contain a nonempty images list")

    image_ids = []
    filenames = set()
    seen_ids = set()
    missing_files = []
    missing_count = 0
    for row in images:
        if not isinstance(row, dict):
            raise ValueError("Each val2017 image entry must be an object")
        image_id = row.get("id")
        filename = row.get("file_name")
        if type(image_id) is not int or image_id <= 0:
            raise ValueError("val2017 image IDs must be positive integers")
        if image_id in seen_ids:
            raise ValueError(f"Duplicate val2017 image ID: {image_id}")
        if (not isinstance(filename, str) or not filename or Path(filename).name != filename
                or "/" in filename or "\\" in filename):
            raise ValueError(f"Invalid val2017 file_name for image {image_id}")
        if filename in filenames:
            raise ValueError(f"Duplicate val2017 file_name: {filename}")
        seen_ids.add(image_id)
        filenames.add(filename)
        image_ids.append(image_id)
        if not (image_root / filename).is_file():
            missing_count += 1
            if len(missing_files) < 8:
                missing_files.append(f"{image_id}:{filename}")

    if missing_count:
        raise ValueError(
            f"{missing_count} val2017 image files are missing; first entries: {missing_files}"
        )
    if len(image_ids) < SAMPLE_COUNT:
        raise ValueError(f"Need at least {SAMPLE_COUNT} val2017 images; found {len(image_ids)}")
    return sorted(image_ids), len(images)


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare(coco_root: Path, seed: int, version: str, output_dir: Path) -> list[Path]:
    if seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ValueError("version must be 1-64 letters, digits, dots, underscores, or hyphens")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    image_ids, population_count = read_val_image_ids(coco_root)
    sample = random.Random(seed).sample(image_ids, SAMPLE_COUNT)
    output_dir.mkdir(parents=True)
    annotation_path = (coco_root / "annotations" / "instances_val2017.json").resolve()
    image_root = (coco_root / "val2017").resolve()
    latency_file = output_dir / f"val_latency_ids_{SAMPLE_COUNT}.json"
    write_json(latency_file, {
        "version": version,
        "split": "val2017",
        "sample_count": SAMPLE_COUNT,
        "seed": seed,
        "sampling_order": "one shared ordered 500-image sample reused by every latency round",
        "image_ids": sample,
    })

    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, {
        "version": version,
        "split": "val2017",
        "seed": seed,
        "sampling_algorithm": "random.Random(seed).sample(sorted(unique_image_ids), 500)",
        "python_version": platform.python_version(),
        "population_count": population_count,
        "sample_count": SAMPLE_COUNT,
        "source_annotations": str(annotation_path),
        "image_root": str(image_root),
        "latency_file": latency_file.name,
    })
    return [latency_file, manifest_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--version", required=True, help="Manual ID-list version; no hash is used")
    parser.add_argument("--output-dir", type=Path, required=True)
    cli = parser.parse_args()
    if not cli.coco_root.is_dir():
        parser.error(f"COCO root does not exist: {cli.coco_root}")
    try:
        written = prepare(cli.coco_root, cli.seed, cli.version, cli.output_dir)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    for path in written:
        print(path.resolve())


if __name__ == "__main__":
    main()
