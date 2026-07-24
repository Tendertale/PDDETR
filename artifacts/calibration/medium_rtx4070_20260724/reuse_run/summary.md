# Calibration reuse run

## Result source

| Field | Value |
|---|---|
| Script | `scripts/import_quality_csv_and_run_catalog_flow.py` |
| Quality CSV | `C:\Users\Ardeon\Documents\PMDETR\标定数据\Medium质量标定.csv` |
| Latency JSON | `C:\Users\Ardeon\Documents\PMDETR\Outputs\local_rtx4070_medium\latency_full_grid\rtx4070_medium_latency_table.json` |
| Detector | `D:\datasets\WEIGHTS\rf-detr-medium.pth` |
| Output | `C:\Users\Ardeon\Documents\PMDETR\Outputs\calib_reuse_run\20260724T175920Z` |
| Git | `plan/backbone-full-light-ffn@ee4e87907ed8` |

## Checks

- Identity match: **True**
- Grid match (1200 expected): **True** (quality=1200, latency=1200)
- Catalog pairs (candidate set, not full grid): **307**
- Catalog hash: `01352aa8f8a2cedef480e9ec29a6ecc5399a0e69241efac1151a8445106f6e4c`

## Routes

```json
{
  "accuracy": {
    "pair_ids_by_tier": [
      "d3_q198",
      "d3_q276",
      "d4_q202",
      "d4_q300"
    ],
    "max_ap_drop": 0.005,
    "fallback_pair_id": "d4_q300"
  },
  "balanced": {
    "pair_ids_by_tier": [
      "d3_q97",
      "d3_q97",
      "d3_q276",
      "d4_q300"
    ],
    "max_ap_drop": 0.01,
    "fallback_pair_id": "d4_q300"
  },
  "latency": {
    "pair_ids_by_tier": [
      "d2_q274",
      "d2_q274",
      "d3_q97",
      "d4_q300"
    ],
    "max_ap_drop": 0.03,
    "fallback_pair_id": "d4_q300"
  }
}
```

## Artifacts

- `provenance.json`
- `quality_table.json` (imported + sealed)
- `import_report.json`
- `action_catalog.json`
- `catalog_report.json`
- `summary.md`


## TierPPO (epoch=1, short rollout)

| Field | Value |
|---|---|
| Status | completed |
| Epochs | 1 |
| Rollout steps | 8 |
| Dataset | D:\\datasets\\COCO2017 |
| Detector | D:\\datasets\\WEIGHTS\\rf-detr-medium.pth |
| Catalog | this run action_catalog.json |
| Log | tier_ppo_ep1_console.log |
| Checkpoints under | tier_ppo_ep1/ |

Source note: training reward/metrics from short functional run only; not full-val AP evaluation.
