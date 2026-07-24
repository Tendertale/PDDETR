# Device-calibrated four-tier routing design

## Research claim

The RF-DETR decoder configuration `(D,Q)` has device/runtime/precision-specific
latency plateaus and jumps. PMDETR calibrates those discontinuities first,
retains Pareto and jump-boundary Pairs, then learns image complexity routing
over four device-independent tiers.

## Artifact graph

```mermaid
flowchart LR
  Q["Server QualityTable"] --> C["ActionCatalog"]
  L["Device LatencyTable"] --> C
  I["Image, batch=1"] --> E["Frozen encoder"]
  E --> M["Existing CCM"]
  M --> R["TierRouter: 4 logits"]
  R --> X["Catalog resolver"]
  C --> X
  X --> P["One fixed (D,Q) Pair"]
  P --> D["One decoder execution"]
```

## Fixed contracts

1. Quality and latency tables have the same exact Pair grid and detector
   identity. Joining mismatched tables fails.
2. ActionCatalog contains routes `accuracy`, `balanced`, `latency`; each route
   maps tiers `0..3` to fixed Pairs with nondecreasing AP.
3. Actor inputs contain image/CCM features only. The Actor never receives a
   device fingerprint, Pair ID, latency or route context.
4. The training Critic may consume a 15-value context: route one-hot plus four
   tier values of normalized AP drop/P50/P95.
5. TierPPO is FP32 and freezes the detector. It samples raw tiers without
   confidence fallback; the reference is route tier 3.
6. Evaluation/deployment use argmax plus one-tier confidence promotion when
   margin is below the configured threshold. They do not create Critic,
   optimizer, reward or rollout state.
7. All formal detector execution uses batch size one. There is no regrouping,
   scatter, max-depth execution or Cartesian reconstruction.

## Academic metric boundary

| Stage | Accuracy evidence | Latency evidence | What is forbidden |
|---|---|---|---|
| Calibration | Full COCO AP/AP50/AP75 | Fixed Pair P50/P95/FPS | Policy overhead |
| TierPPO | Selected/reference criterion loss | Catalog Pair P50 | Detector gradients, wall-clock reward |
| Evaluation | COCO AP/AP50/AP75 | Separate measured end-to-end P50/P95/FPS | Target-conditioned routing, optimizer |
| Deployment | None | Runtime measurement outside session | Targets, reward, Critic, PPO |

`catalog_pair_latency_weighted_p50_ms` is a diagnostic value; it must never be
reported as measured end-to-end latency.

## Quantization status

`precision` and `quantization_profile_hash` are artifact identity fields. A
future quantized detector requires a new QualityTable and per-device
LatencyTable before Catalog creation. This revision does not implement any
quantization, export or engine compilation path.
