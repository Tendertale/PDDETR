#!/usr/bin/env python3
"""Import Medium quality CSV + existing LatencyTable → Catalog → dry-run / short TierPPO.

Writes provenance under outputs/calib_reuse_run/.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from RLUpdate.catalog.builder import build_action_catalog
from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.serialization import (
    load_latency_table,
    load_quality_table,
    save_action_catalog,
    save_quality_table,
)
from RLUpdate.src.calibrate_quality import build_quality_table


def _git_meta() -> dict[str, str]:
    meta = {"commit": "unknown", "branch": "unknown", "dirty": "unknown"}
    try:
        meta["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["dirty"] = "yes" if dirty else "no"
    except (OSError, subprocess.CalledProcessError):
        pass
    return meta


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def import_quality_csv(
    csv_path: Path,
    *,
    detector_pth: Path,
    input_resolution: int,
    model_size: str = "medium",
) -> tuple[object, list[dict[str, object]]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows_raw = list(csv.DictReader(handle))
    if not rows_raw:
        raise ValueError(f"empty quality CSV: {csv_path}")

    rows: list[dict[str, object]] = []
    for index, row in enumerate(rows_raw):
        try:
            rows.append(
                {
                    "depth": int(row["depth"]),
                    "query": int(row["query"]),
                    "ap": float(row["ap"]),
                    "ap50": float(row["ap50"]),
                    "ap75": float(row["ap75"]),
                }
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid CSV row {index}: {row}") from error

    expected = tuple(PairKey(depth=int(r["depth"]), query=int(r["query"])) for r in rows)
    num_images = int(rows_raw[0].get("num_images") or 5000)
    table = build_quality_table(
        model_size=model_size,
        base_detector_pth=detector_pth,
        precision="fp32",
        input_resolution=input_resolution,
        dataset_name="coco",
        dataset_split="val2017",
        dataset_protocol={
            "annotation": "instances_val2017.json",
            "batch_size": 1,
            "eval_scope": rows_raw[0].get("eval_scope", "full_val"),
            "source_csv": str(csv_path),
        },
        postprocess={"num_select": 300, "max_dets": 100, "source": "imported_quality_csv"},
        num_images=num_images,
        rows=rows,
        expected_pairs=expected,
    )
    return table, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quality-csv",
        type=Path,
        default=_ROOT / "标定数据" / "Medium质量标定.csv",
    )
    parser.add_argument(
        "--latency-table",
        type=Path,
        default=_ROOT
        / "Outputs"
        / "local_rtx4070_medium"
        / "latency_full_grid"
        / "rtx4070_medium_latency_table.json",
    )
    parser.add_argument(
        "--detector",
        type=Path,
        default=Path(r"D:\datasets\WEIGHTS\rf-detr-medium.pth"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--input-resolution", type=int, default=None)
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (_ROOT / "Outputs" / "calib_reuse_run" / ts)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.quality_csv.is_file():
        raise FileNotFoundError(args.quality_csv)
    if not args.latency_table.is_file():
        raise FileNotFoundError(args.latency_table)
    if not args.detector.is_file():
        raise FileNotFoundError(args.detector)

    latency = load_latency_table(args.latency_table)
    resolution = int(args.input_resolution or latency.identity.input_resolution)

    provenance = {
        "result_source": {
            "script": "scripts/import_quality_csv_and_run_catalog_flow.py",
            "quality_csv": str(args.quality_csv.resolve()),
            "latency_table": str(args.latency_table.resolve()),
            "detector_weights": str(args.detector.resolve()),
            "purpose": "functional test: import prior calibration → QualityTable → Catalog",
            "design_docs": [
                "Spec/Plan/device-catalog-tier-routing-design.md",
                "Spec/Train/commands.md",
            ],
        },
        "git": _git_meta(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "input_resolution_used": resolution,
            "latency_identity": {
                "model_size": latency.identity.model_size,
                "detector_artifact_hash": latency.identity.detector_artifact_hash,
                "precision": latency.identity.precision,
                "input_resolution": latency.identity.input_resolution,
            },
        },
        "output_dir": str(out_dir),
        "created_utc": ts,
    }
    _write_json(out_dir / "provenance.json", provenance)

    quality, rows = import_quality_csv(
        args.quality_csv,
        detector_pth=args.detector,
        input_resolution=resolution,
        model_size=latency.identity.model_size,
    )
    quality_path = save_quality_table(quality, out_dir / "quality_table.json")
    sealed_quality = load_quality_table(quality_path)

    identity_match = sealed_quality.identity == latency.identity
    grid_match = set(sealed_quality.pairs) == set(latency.pairs)
    _write_json(
        out_dir / "import_report.json",
        {
            "quality_path": str(quality_path),
            "quality_pairs": len(sealed_quality.pairs),
            "latency_pairs": len(latency.pairs),
            "identity_match": identity_match,
            "grid_match": grid_match,
            "quality_identity": {
                "model_size": sealed_quality.identity.model_size,
                "detector_artifact_hash": sealed_quality.identity.detector_artifact_hash,
                "precision": sealed_quality.identity.precision,
                "input_resolution": sealed_quality.identity.input_resolution,
            },
            "csv_rows_imported": len(rows),
            "num_images": sealed_quality.num_images,
        },
    )
    if not identity_match:
        raise RuntimeError(
            "Quality/Latency CalibrationIdentity mismatch after import; "
            f"quality={sealed_quality.identity} latency={latency.identity}"
        )
    if not grid_match:
        raise RuntimeError("Quality/Latency Pair grids differ after import")

    catalog = build_action_catalog(sealed_quality, latency)
    catalog_path = save_action_catalog(catalog, out_dir / "action_catalog.json")
    # reload to ensure seal/hash validates
    from RLUpdate.catalog.serialization import load_action_catalog

    sealed_catalog = load_action_catalog(catalog_path)
    route_summary = {
        route.value: {
            "pair_ids_by_tier": list(route_map.pair_ids_by_tier),
            "max_ap_drop": route_map.max_ap_drop,
            "fallback_pair_id": route_map.fallback_pair_id,
        }
        for route, route_map in sealed_catalog.routes.items()
    }
    _write_json(
        out_dir / "catalog_report.json",
        {
            "catalog_path": str(catalog_path),
            "catalog_hash": sealed_catalog.catalog_hash,
            "pair_count": len(sealed_catalog.pairs),
            "routes": route_summary,
            "metadata": {
                "model_size": sealed_catalog.metadata.model_size,
                "detector_artifact_hash": sealed_catalog.metadata.detector_artifact_hash,
                "input_resolution": sealed_catalog.metadata.input_resolution,
                "device_fingerprint": sealed_catalog.metadata.device_fingerprint,
                "quality_source_hash": sealed_catalog.metadata.quality_source_hash,
                "latency_source_hash": sealed_catalog.metadata.latency_source_hash,
            },
        },
    )

    summary = f"""# Calibration reuse run

## Result source

| Field | Value |
|---|---|
| Script | `scripts/import_quality_csv_and_run_catalog_flow.py` |
| Quality CSV | `{args.quality_csv}` |
| Latency JSON | `{args.latency_table}` |
| Detector | `{args.detector}` |
| Output | `{out_dir}` |
| Git | `{provenance['git'].get('branch')}@{str(provenance['git'].get('commit'))[:12]}` |

## Checks

- Identity match: **{identity_match}**
- Grid match (1200 expected): **{grid_match}** (quality={len(sealed_quality.pairs)}, latency={len(latency.pairs)})
- Catalog pairs (candidate set, not full grid): **{len(sealed_catalog.pairs)}**
- Catalog hash: `{sealed_catalog.catalog_hash}`

## Routes

```json
{json.dumps(route_summary, indent=2, ensure_ascii=False)}
```

## Artifacts

- `provenance.json`
- `quality_table.json` (imported + sealed)
- `import_report.json`
- `action_catalog.json`
- `catalog_report.json`
- `summary.md`
"""
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    _write_json(
        out_dir / "summary.json",
        {
            "status": "ok",
            "output_dir": str(out_dir),
            "catalog_path": str(catalog_path),
            "identity_match": identity_match,
            "grid_match": grid_match,
            "catalog_pair_count": len(sealed_catalog.pairs),
        },
    )
    print(f"[calib-flow] OK output={out_dir}")
    print(f"[calib-flow] catalog={catalog_path}")
    print(f"[calib-flow] catalog_pairs={len(sealed_catalog.pairs)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"[calib-flow] FAIL: {exc}", file=sys.stderr)
        raise
