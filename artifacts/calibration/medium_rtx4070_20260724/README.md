# Medium @ RTX4070 calibration artifact package

Sealed tables and reports for **functional** reuse of prior quality/latency calibration.
This package is what should live in git; raw `Outputs/` stays local/ignored.

## What this is

| Path | Role |
|---|---|
| `source_latency/rtx4070_medium_latency_table.json` | Full-grid LatencyTable (previous device calibration) |
| `source_latency/latency_d4_q300_smoke.json` | Earlier smoke latency point (optional context) |
| `reuse_run/quality_table.json` | QualityTable imported from `标定数据/Medium质量标定.csv` |
| `reuse_run/action_catalog.json` | ActionCatalog = Quality ⋈ Latency |
| `reuse_run/import_report.json` | identity_match / grid_match checks |
| `reuse_run/catalog_report.json` | 3 routes × 4 tiers summary |
| `reuse_run/provenance.json` | Input paths, git, environment |
| `reuse_run/summary.md` | Human summary of the reuse run |
| `tier_ppo_ep1_meta/*` | Short TierPPO (1 epoch, 8 rollouts) **metadata only** |

## Identity (must match)

- model_size: `medium`
- detector_artifact_hash: `749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8`
- precision: `fp32`
- input_resolution: `576`
- batch_size: `1`

Weights used for hash: `D:\datasets\WEIGHTS\rf-detr-medium.pth` (not stored in git).

## What is NOT in this package

- Full TierPPO checkpoints (`*.pth` / `*.pt`, ~50MB+) — still gitignored; keep local under `Outputs/`.
- Fresh full-val COCO AP re-evaluation.
- Claims of SOTA accuracy/latency gains from the short TierPPO run.

## How to re-verify

```powershell
uv run python -m RLUpdate.catalog.cli build `
  --quality-table artifacts/calibration/medium_rtx4070_20260724/reuse_run/quality_table.json `
  --latency-table artifacts/calibration/medium_rtx4070_20260724/source_latency/rtx4070_medium_latency_table.json `
  --output /tmp/catalog_rebuild.json --overwrite
```

`load_quality_table` / `load_latency_table` / `load_action_catalog` should accept the sealed JSON hashes without error.

## Rigor note

- **Calibration tables**: production-grade inputs (1200 pairs quality + latency).
- **Catalog join**: design-compliant (exact grid + identity).
- **TierPPO ep1**: pipeline smoke only (8 steps); not an academic training result.
