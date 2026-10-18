# PMDETR terminology

Only `AGENTS.md` and `current.md` are maintained day to day (current also holds recent history and next steps; no separate ledger or execution specs). This file is an on-demand terminology reference. `Spec/Archive/` and `实验结果/归档/` are retention-only and not loaded by default. No hash verification is configured.

The current mainline is **Encoder structured pruning** of RF-DETR's DINOv2 Small encoder: stage 1 prunes MLP hidden channels with in-training EMA scores under a param/latency LUT budget (implemented and run 20261014, see `current.md`); stage 2 prunes paired QK and independent V (pending). Entry point `scripts/run_encoder_stage1.py`; improvement basis in `Spec/Project/Stage1改进指令_20261014.md`. The terms below describe the existing Decoder routing module (a separate workline).

## Core terms

- **PairKey**: one fixed decoder configuration `(D,Q)`.
- **QualityTable**: server-side full-validation quality evidence for every Pair
  of one detector artifact, precision and protocol.
- **LatencyTable**: target-device P50/P95/FPS evidence for the same Pair grid,
  runtime and batch size one.
- **ActionCatalog**: a target-device artifact that joins the two tables and
  maps each route/tier to a legal Pair.
- **Tier**: one of four device-independent image-complexity levels predicted by
  the Router Actor.
- **Route**: `accuracy`, `balanced`, or `latency` objective configuration.

## Non-negotiable boundaries

- Batch size is exactly one in calibration, TierPPO, evaluation and deployment.
- Actor inputs are image/CCM features only. Device facts and Pair metrics are
  training-Critic context only.
- The detector is FP32, frozen and in evaluation mode during TierPPO.
- Evaluation routes deterministically and never exposes targets to the
  controller; targets belong only to criterion/COCO metric code.
- Deployment contains detector, RouterArtifact, ActionCatalog and Manifest. It
  has no Critic, reward, optimizer, rollout buffer or COCO evaluator.
- Any detector version/weights, precision, input resolution, post-processing, runtime or
  quantization-profile change invalidates the relevant calibration artifact.

## Metric vocabulary

- `catalog_pair_latency_weighted_p50_ms` is a diagnostic aggregate of selected
  Pair calibration values.
- `measured_end_to_end_latency_p50_ms` and P95 measure the complete runtime
  route plus detector forward on the target device.
- COCO AP/AP50/AP75 remain dataset-level accuracy metrics and are never used as
  per-image routing input.
