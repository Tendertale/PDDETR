# PMDETR implementation status

## Formal mainline

The repository now has one calibrated routing mainline:

`QualityTable + LatencyTable → ActionCatalog → four-tier Router → fixed (D,Q) decoder execution`

The detector is frozen during FP32 TierPPO. The router learns image-dependent
tier selection; the catalog resolves that tier differently for each device.

## Implemented boundaries

- Strict, hashed calibration and catalog schemas.
- Batch-size-one decoder execution through `DecoderExecution`.
- Frozen-detector TierPPO with asymmetric catalog-aware Critic.
- Deployable RouterArtifact separated from training checkpoint state.
- Deterministic evaluation reports that distinguish calibrated Pair latency
  from measured end-to-end latency.
- Non-quantized deployment Manifest/session with hash, resolution, precision,
  route and batch-size validation.

## Out of scope for this revision

- Detector or Router quantization implementation.
- PTQ/QAT, ONNX, TensorRT and engine compilation.
- Full server calibration, COCO training and benchmark execution on this local
  development machine.
