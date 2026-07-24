# PMDETR Device-Calibrated Tier Routing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Replace the independent depth/query training mainline with a batch-size-one, device-calibrated four-tier Router whose device-specific ActionCatalog resolves every tier to one fixed decoder (D,Q) pair.

**Architecture:** Server-side QualityTable and per-device LatencyTable artifacts are joined into a strict ActionCatalog. The existing CCM implementation remains intact and feeds a four-logit TierRouter; PPO trains the existing CCM parameters, TierRouter, and a training-only asymmetric Critic while the detector stays frozen in FP32. Evaluation and deployment load a RouterArtifact plus ActionCatalog and never load reward, rollout, optimizer, Critic, or ground-truth routing logic.

**Tech Stack:** Python 3.12, uv, PyTorch, RF-DETR, pycocotools, pytest, JSON/CSV calibration artifacts.

---

## 0. Scope lock and current precision conclusion

This plan implements calibration assets, ActionCatalog construction, tier routing, TierPPO, deterministic evaluation, and a non-quantized deployment boundary.

The following constraints are fixed:

- Detector rollout batch size is exactly 1.
- One image selects one tier, and one tier resolves to one fixed (D,Q) pair.
- The detector checkpoint is frozen for the complete TierPPO run.
- The Router Actor always emits exactly four logits and never consumes device identity, pair indices, or latency values.
- Device and route context is visible only to the training Critic.
- Existing CCM classes, input-source choices, pretraining flow, and checkpoint semantics are reused.
- Query PPO descriptions, Query DPO, independent query policy, independent depth/query composition, and Cartesian reconstruction are removed from the formal path.
- Quantization is represented only by precision and quantization_profile_hash metadata. This phase does not modify PTQ, QAT, ONNX, TensorRT, or static quantized engine code.

### Current training precision

There are two existing training paths and they do not share the same precision behavior:

1. RLUpdate PPO and CCM training are currently FP32.
   - RLUpdate/train/depth/workflow.py performs ordinary forward, backward, and optimizer.step calls without autocast or GradScaler.
   - RLUpdate/train/ccm/pretrain.py also performs ordinary FP32 backward and optimizer.step calls.
   - Modules are moved with module.to(device), not module.half() or module.bfloat16().

2. Generic RF-DETR detector fine-tuning uses mixed precision when entered through the high-level wrapper.
   - src/rfdetr/config.py sets ModelConfig.amp=True.
   - src/rfdetr/engine.py selects BF16 on supported CUDA devices and FP16 otherwise, then uses autocast and GradScaler.
   - src/rfdetr/main.py itself defaults amp=False when invoked directly.
   - Therefore this path is AMP, not pure FP16, and its effective compute dtype depends on the GPU and entrypoint.

The formal TierPPO path in this plan remains FP32. It must record training_precision=fp32 in resolved_config.json, training checkpoints, and RouterArtifact. No new AMP switch is introduced in this phase.

## 1. Target dependency graph

~~~mermaid
flowchart LR
    QA["Server QualityTable"] --> CB["CatalogBuilder"]
    LA["Device LatencyTable"] --> CB
    CB --> AC["ActionCatalog"]
    IMG["Image, batch=1"] --> DETE["Frozen detector encoder"]
    DETE --> CCM["Existing CCM"]
    CCM --> ACT["TierRouter: 4 logits"]
    ACT --> RES["CatalogResolver"]
    AC --> RES
    RES --> PAIR["One fixed D,Q pair"]
    PAIR --> DEC["One decoder execution"]
    AC --> CRIT["Training-only catalog context"]
    CCM --> CRIT
    CRIT --> PPO["TierPPO update"]
    ACT --> PPO
~~~

Dependency rules:

- RLUpdate/catalog has no torch dependency except the optional context-tensor adapter in RLUpdate/policy/catalog_context.py.
- RLUpdate/policy may depend on RLUpdate/catalog and existing CCM classes.
- RLUpdate/runtime may depend on catalog and policy inference interfaces, but not on reward or training workflow modules.
- RLUpdate/evaluation may depend on runtime, catalog, RF-DETR evaluator, and artifact readers, but not on PPO reward or optimizer code.
- RLUpdate/deployment may depend on runtime and artifact readers only.
- src/rfdetr remains unaware of ActionCatalog, routes, PPO, and device metadata; it only understands an explicit DecoderExecution(depth, query).

## 2. File map

### Create

- RLUpdate/catalog/__init__.py — public catalog domain exports.
- RLUpdate/catalog/models.py — PairKey, calibration records, route definitions, ActionCatalog.
- RLUpdate/catalog/serialization.py — canonical JSON, SHA-256, strict load/save.
- RLUpdate/catalog/builder.py — table join, tolerant Pareto, jump candidate union, tier mapping.
- RLUpdate/catalog/cli.py — ActionCatalog construction command.
- RLUpdate/policy/__init__.py — policy exports.
- RLUpdate/policy/tier_agent.py — existing-CCM adapter, TierRouter, Critic, TierPPOAgent.
- RLUpdate/policy/catalog_context.py — deterministic 15-value Critic context.
- RLUpdate/policy/pair_reward.py — selected/reference quality and catalog-latency reward.
- RLUpdate/runtime/__init__.py — runtime exports.
- RLUpdate/runtime/controller.py — TierPairController and deterministic fallback.
- RLUpdate/runtime/pair_executor.py — batch-size-one detector execution seam.
- src/rfdetr/models/decoder_execution.py — detector-native depth/query execution value.
- RLUpdate/train/tier/__init__.py — TierPPO runner export.
- RLUpdate/train/tier/workflow.py — frozen detector rollout and PPO update.
- RLUpdate/train/artifacts.py — training checkpoint and deployable RouterArtifact separation.
- RLUpdate/evaluation/__init__.py — evaluation exports.
- RLUpdate/evaluation/cli.py — deterministic COCO and latency evaluation.
- RLUpdate/evaluation/report.py — stable evaluation report schema.
- RLUpdate/deployment/__init__.py — deployment exports.
- RLUpdate/deployment/manifest.py — non-quantized deployment manifest plus future precision metadata.
- RLUpdate/deployment/session.py — deterministic batch-size-one PyTorch inference session.
- scripts/run_tier_experiments.py — reproducible experiment orchestration.
- tests/catalog/test_models.py
- tests/catalog/test_serialization.py
- tests/catalog/test_builder.py
- tests/calibration/test_quality_table.py
- tests/calibration/test_latency_table.py
- tests/runtime/test_decoder_execution.py
- tests/runtime/test_tier_controller.py
- tests/policy/test_tier_agent.py
- tests/policy/test_pair_reward.py
- tests/policy/test_rollout_context.py
- tests/train/test_tier_config.py
- tests/train/test_tier_workflow.py
- tests/evaluation/test_tier_evaluation.py
- tests/deployment/test_manifest.py
- tests/deployment/test_session.py
- tests/test_import_boundaries.py

### Modify

- pyproject.toml — uv-managed package and dependency definition.
- .gitignore — track uv.lock.
- src/rfdetr/models/lwdetr.py — explicit single-pair decoder execution and typed routing metadata.
- RLUpdate/src/calibrate_quality.py — formal QualityTable JSON and artifact identity.
- RLUpdate/src/calibrate.py — formal detector-only LatencyTable with P50/P95.
- RLUpdate/src/rollout.py — add Critic catalog context to transitions.
- RLUpdate/src/ppo.py — retain algorithm; add focused shape and finite-value validation only.
- RLUpdate/train/config.py — replace old stage configs with TierPPOConfig.
- RLUpdate/train/cli.py — expose tier_ppo and ccm_pretrain only.
- RLUpdate/train/dispatch.py — dispatch tier_ppo and ccm_pretrain only.
- RLUpdate/train/defaults/coco_nano.json
- RLUpdate/train/defaults/coco_base.json
- RLUpdate/train/defaults/coco_medium.json
- RLUpdate/train/defaults/coco_large.json
- tests/test_calibrate_quality.py — migrate fixed action test to DecoderExecution.
- tests/test_prune_action_space.py — replace with catalog tests, then remove this file.
- README.md
- RLUpdate/README.md
- CONTEXT.md
- update.md
- Spec/Train/commands.md
- Spec/Plan/device-catalog-tier-routing-design.md

### Keep structurally unchanged

- RLUpdate/src/LightCCM.py
- RLUpdate/src/complexity.py
- RLUpdate/train/ccm/pretrain.py
- src/rfdetr/deploy/export.py
- src/rfdetr/deploy/_onnx/
- Any PTQ, QAT, TensorRT, or quantized engine implementation.

Imports in unchanged CCM files may only be adjusted if a moved type makes an import path invalid; no layer, channel, input, loss, or checkpoint-key change is allowed.

### Remove after replacement tests pass

- RLUpdate/train/query/
- RLUpdate/train/ab/
- RLUpdate/train/mix/
- RLUpdate/train/det/
- RLUpdate/train/depth/
- RLUpdate/src/dpo_scorer.py
- RLUpdate/src/checkpoint_adapter.py
- RLUpdate/src/action_space_manifest.py
- RLUpdate/src/action_spaces.py
- RLUpdate/src/prune_action_space.py
- RLUpdate/src/calibration_utility.py
- RLUpdate/src/config.py
- RLUpdate/src/agents.py
- RLUpdate/src/reward.py
- RLUpdate/src/eval.py
- RLUpdate/src/deploy_depth_controller.py
- RLUpdate/src/deploy_checkpoint.py
- RLUpdate/src/deploy_eval.py
- RLUpdate/src/eval_ccm_direct.py
- RLUpdate/src/eval_dispatch_comparison.py
- RLUpdate/src/eval_dispatch_overhead.py
- RLUpdate/src/refer_cali.py
- RLUpdate/src/profile_policy_distribution.py
- RLUpdate/src/offline_grid_calibration.py
- scripts/run_stage_a_experiments.py
- scripts/run_experiments.py

Historical experiment outputs and Spec/History are not rewritten or deleted.

## Task 1: Establish the uv baseline

**Files:**

- Modify: pyproject.toml
- Modify: .gitignore
- Modify: README.md
- Create: uv.lock
- Test: tests/test_import_boundaries.py

- [ ] **Step 1: Replace the pytest-only project definition**

Use this dependency contract in pyproject.toml:

~~~toml
[build-system]
requires = ["hatchling>=1.26,<2"]
build-backend = "hatchling.build"

[project]
name = "pmdetr"
version = "0.1.0"
description = "Device-calibrated dynamic decoder routing for RF-DETR"
requires-python = ">=3.12,<3.13"
dependencies = [
  "albumentations>=1.4,<2",
  "einops>=0.8,<1",
  "matplotlib>=3.9,<4",
  "numpy>=1.26,<3",
  "pandas>=2.2,<3",
  "peft>=0.14,<1",
  "pillow>=10,<12",
  "pycocotools>=2.0.8,<3",
  "pydantic>=2.9,<3",
  "pyyaml>=6,<7",
  "requests>=2.32,<3",
  "scipy>=1.13,<2",
  "supervision>=0.25,<1",
  "torch>=2.5,<2.7",
  "torchvision>=0.20,<0.22",
  "tqdm>=4.66,<5",
  "transformers==4.47.1"
]

[dependency-groups]
dev = [
  "pytest>=8.3,<9",
  "pytest-cov>=5,<7"
]

[tool.hatch.build.targets.wheel]
packages = ["src/rfdetr", "RLUpdate"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = [".", "src"]
addopts = "-ra"
~~~

Why: transformers==4.47.1 preserves the API used by the current RF-DETR fork, while uv.lock makes the import baseline reproducible.

- [ ] **Step 2: Track the lockfile**

Delete the uv.lock line from .gitignore. Do not add a machine-specific CUDA index to pyproject.toml. Select a CUDA-specific wheel source through the execution environment when a target server requires it.

- [ ] **Step 3: Add import-boundary smoke tests**

~~~python
from __future__ import annotations

import importlib


def test_formal_entrypoints_import() -> None:
    for module_name in (
        "rfdetr",
        "RLUpdate.train",
        "RLUpdate.src.calibrate",
        "RLUpdate.src.calibrate_quality",
    ):
        assert importlib.import_module(module_name) is not None
~~~

- [ ] **Step 4: Lock and verify**

Run:

~~~powershell
uv lock
uv sync --group dev
uv run pytest -q
uv run python -m RLUpdate.train --help
~~~

Expected: the existing nine tests pass before algorithmic refactoring, and the train help command exits with code 0.

- [ ] **Step 5: Commit**

~~~powershell
git add pyproject.toml uv.lock .gitignore README.md tests/test_import_boundaries.py
git commit -m "build: establish uv project baseline"
~~~

## Task 2: Introduce strict calibration and catalog domain types

**Files:**

- Create: RLUpdate/catalog/__init__.py
- Create: RLUpdate/catalog/models.py
- Create: RLUpdate/catalog/serialization.py
- Test: tests/catalog/test_models.py
- Test: tests/catalog/test_serialization.py

- [ ] **Step 1: Write failing PairKey and catalog invariant tests**

~~~python
from __future__ import annotations

import pytest

from RLUpdate.catalog.models import (
    ActionCatalog,
    CatalogMetadata,
    CatalogPair,
    ObjectiveRoute,
    PairKey,
    RouteTierMap,
    TIER_COUNT,
)


def test_pair_key_is_positive_and_stable() -> None:
    assert PairKey(2, 128).pair_id == "d2_q128"
    with pytest.raises(ValueError, match="positive"):
        PairKey(0, 128)


def test_catalog_resolves_exact_tier_pair() -> None:
    pair = CatalogPair(
        key=PairKey(2, 128),
        ap=0.49,
        ap50=0.68,
        ap75=0.52,
        ap_drop=0.01,
        latency_p50_ms=4.0,
        latency_p95_ms=4.5,
        speedup_vs_reference=1.5,
        is_pareto=True,
        is_jump_boundary=False,
    )
    route = RouteTierMap(
        route=ObjectiveRoute.BALANCED,
        pair_ids_by_tier=(pair.key.pair_id,) * TIER_COUNT,
        max_ap_drop=0.01,
        fallback_pair_id=pair.key.pair_id,
    )
    metadata = CatalogMetadata(
        model_size="medium",
        detector_artifact_hash="detector-hash",
        precision="fp32",
        quantization_profile_hash=None,
        input_resolution=640,
        batch_size=1,
        device_fingerprint="device-hash",
        runtime_name="pytorch",
        runtime_version="2.5.1",
        quality_source_hash="quality-hash",
        latency_source_hash="latency-hash",
    )
    catalog = ActionCatalog(
        schema_version=3,
        metadata=metadata,
        pairs=(pair,),
        routes={ObjectiveRoute.BALANCED: route},
        catalog_hash="test-hash",
    )
    assert catalog.resolve(ObjectiveRoute.BALANCED, 3) == pair
    with pytest.raises(ValueError, match="tier"):
        catalog.resolve(ObjectiveRoute.BALANCED, 4)
~~~

Run:

~~~powershell
uv run pytest tests/catalog/test_models.py -q
~~~

Expected: collection fails because RLUpdate.catalog does not exist.

- [ ] **Step 2: Implement the immutable domain model**

RLUpdate/catalog/models.py must define these public constants and types:

~~~python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


ACTION_CATALOG_SCHEMA_VERSION = 3
CALIBRATION_TABLE_SCHEMA_VERSION = 1
TIER_COUNT = 4


class ObjectiveRoute(str, Enum):
    ACCURACY = "accuracy"
    BALANCED = "balanced"
    LATENCY = "latency"


@dataclass(frozen=True, order=True)
class PairKey:
    depth: int
    query: int

    def __post_init__(self) -> None:
        if self.depth < 1 or self.query < 1:
            raise ValueError("depth and query must be positive")

    @property
    def pair_id(self) -> str:
        return f"d{self.depth}_q{self.query}"


@dataclass(frozen=True)
class QualityMetrics:
    ap: float
    ap50: float
    ap75: float


@dataclass(frozen=True)
class LatencyMetrics:
    eval_latency_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    fps: float


@dataclass(frozen=True)
class CalibrationIdentity:
    model_size: str
    detector_artifact_hash: str
    precision: str
    quantization_profile_hash: str | None
    input_resolution: int


@dataclass(frozen=True)
class QualityTable:
    schema_version: int
    identity: CalibrationIdentity
    dataset_name: str
    dataset_split: str
    dataset_protocol_hash: str
    postprocess_hash: str
    num_images: int
    pairs: Mapping[PairKey, QualityMetrics]
    table_hash: str


@dataclass(frozen=True)
class LatencyTable:
    schema_version: int
    identity: CalibrationIdentity
    device_fingerprint: str
    runtime_name: str
    runtime_version: str
    batch_size: int
    warmup_iters: int
    measure_iters: int
    timing_scope: str
    pairs: Mapping[PairKey, LatencyMetrics]
    table_hash: str


@dataclass(frozen=True)
class CalibrationBundle:
    identity: CalibrationIdentity
    quality: Mapping[PairKey, QualityMetrics]
    latency: Mapping[PairKey, LatencyMetrics]
    quality_source_hash: str
    latency_source_hash: str
    device_fingerprint: str
    runtime_name: str
    runtime_version: str
    batch_size: int


@dataclass(frozen=True)
class RouteConfig:
    quality_weight: float
    latency_weight: float
    max_ap_drop: float


@dataclass(frozen=True)
class CatalogPair:
    key: PairKey
    ap: float
    ap50: float
    ap75: float
    ap_drop: float
    latency_p50_ms: float
    latency_p95_ms: float
    speedup_vs_reference: float
    is_pareto: bool
    is_jump_boundary: bool


@dataclass(frozen=True)
class RouteTierMap:
    route: ObjectiveRoute
    pair_ids_by_tier: tuple[str, str, str, str]
    max_ap_drop: float
    fallback_pair_id: str


@dataclass(frozen=True)
class CatalogMetadata:
    model_size: str
    detector_artifact_hash: str
    precision: str
    quantization_profile_hash: str | None
    input_resolution: int
    batch_size: int
    device_fingerprint: str
    runtime_name: str
    runtime_version: str
    quality_source_hash: str
    latency_source_hash: str


@dataclass(frozen=True)
class ActionCatalog:
    schema_version: int
    metadata: CatalogMetadata
    pairs: tuple[CatalogPair, ...]
    routes: Mapping[ObjectiveRoute, RouteTierMap]
    catalog_hash: str

    def resolve(self, route: ObjectiveRoute, tier: int) -> CatalogPair:
        if tier < 0 or tier >= TIER_COUNT:
            raise ValueError(f"tier must be in [0, {TIER_COUNT - 1}], got {tier}")
        pair_by_id = {pair.key.pair_id: pair for pair in self.pairs}
        route_map = self.routes[route]
        return pair_by_id[route_map.pair_ids_by_tier[tier]]
~~~

Add post-init validation for finite metrics, schema version, batch_size==1, unique/sorted Pair keys, exactly four tier entries, resolvable pair IDs, nondecreasing tier AP, and fallback membership. RouteConfig must validate nonnegative weights, a weight sum of 1 within 1e-9, and nonnegative max_ap_drop.

- [ ] **Step 3: Implement canonical serialization**

serialization.py must:

- encode enums as their string values;
- sort Pair rows by (depth, query);
- sort route keys by route value;
- serialize with ensure_ascii=False, sort_keys=True, and separators=(",", ":");
- compute SHA-256 after removing catalog_hash or table_hash;
- reject a load when the declared hash differs from the computed hash;
- write UTF-8 without a BOM;
- reject unknown schema versions.

Public signatures:

~~~python
def canonical_json_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_payload(payload: dict[str, object], hash_field: str) -> str:
    unhashed = dict(payload)
    unhashed.pop(hash_field, None)
    return hashlib.sha256(canonical_json_bytes(unhashed)).hexdigest()


def save_action_catalog(catalog: ActionCatalog, path: str | Path) -> Path:
    payload = action_catalog_to_dict(catalog)
    payload["catalog_hash"] = sha256_payload(payload, "catalog_hash")
    output = Path(path).expanduser().resolve()
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def load_action_catalog(path: str | Path) -> ActionCatalog:
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    expected = sha256_payload(payload, "catalog_hash")
    if payload.get("catalog_hash") != expected:
        raise ValueError("ActionCatalog hash mismatch")
    return action_catalog_from_dict(payload)
~~~

- [ ] **Step 4: Add round-trip and tamper tests**

Tests must prove:

- save then load preserves equality;
- pair order is canonical even if construction input order differs;
- changing one latency value causes hash rejection;
- an unknown field or schema version is rejected;
- a catalog with batch_size other than 1 is rejected.

Run:

~~~powershell
uv run pytest tests/catalog/test_models.py tests/catalog/test_serialization.py -q
~~~

Expected: all tests pass.

- [ ] **Step 5: Commit**

~~~powershell
git add RLUpdate/catalog tests/catalog
git commit -m "feat: add strict calibration catalog model"
~~~

## Task 3: Emit reusable QualityTable and per-device LatencyTable artifacts

**Files:**

- Modify: RLUpdate/src/calibrate_quality.py
- Modify: RLUpdate/src/calibrate.py
- Create: src/rfdetr/models/decoder_execution.py
- Modify: tests/test_calibrate_quality.py
- Create: tests/calibration/test_quality_table.py
- Create: tests/calibration/test_latency_table.py
- Create: RLUpdate/runtime/pair_executor.py

- [ ] **Step 1: Write failing artifact identity tests**

Construct temporary checkpoint bytes, a two-pair quality report, and a two-pair latency report. Assert:

- detector_artifact_hash is the SHA-256 of checkpoint bytes;
- quality metadata contains dataset protocol and postprocess hashes;
- latency metadata contains device fingerprint, runtime name/version, batch_size=1, timing_scope=model_forward, warmup, and measurement counts;
- eval_latency_ms equals latency_p50_ms for every pair;
- nonfinite latency and missing Pair rows fail.

Run:

~~~powershell
uv run pytest tests/calibration -q
~~~

Expected: failures because the formal table writers do not exist.

- [ ] **Step 2: Make QualityTable JSON the formal server artifact**

Keep CSV output as a human-readable diagnostic. The formal output JSON must be:

~~~json
{
  "schema_version": 1,
  "kind": "quality_table",
  "metadata": {
    "model_size": "medium",
    "detector_artifact_hash": "sha256",
    "precision": "fp32",
    "quantization_profile_hash": null,
    "dataset_name": "coco",
    "dataset_split": "val2017",
    "dataset_protocol_hash": "sha256",
    "input_resolution": 640,
    "postprocess_hash": "sha256",
    "num_images": 5000
  },
  "pairs": [
    {"depth": 1, "query": 128, "ap": 0.45, "ap50": 0.64, "ap75": 0.48}
  ],
  "table_hash": "sha256"
}
~~~

Rules:

- base_detector_pth must resolve to a real file for a formal run.
- batch-size must equal 1.
- fp16_eval may retain its existing behavior; metadata must say fp16 when it is enabled and fp32 otherwise.
- quantization_profile_hash remains null in this phase.
- one full validation pass is required for every Pair.
- the JSON table hash uses the same canonical hash rule as ActionCatalog.

- [ ] **Step 3: Add the explicit execution value and replace controller-based fixed calibration**

Create the detector-native value first:

~~~python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderExecution:
    depth: int
    query: int

    def validate(self, max_depth: int, max_query: int, batch_size: int) -> None:
        if batch_size != 1:
            raise ValueError(f"dynamic decoder execution requires batch_size=1, got {batch_size}")
        if self.depth < 1 or self.depth > max_depth:
            raise ValueError(f"depth must be in [1, {max_depth}], got {self.depth}")
        if self.query < 1 or self.query > max_query:
            raise ValueError(f"query must be in [1, {max_query}], got {self.query}")
~~~

Then pair_executor.py must expose:

~~~python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from RLUpdate.catalog.models import PairKey
from rfdetr.models.decoder_execution import DecoderExecution


@dataclass
class DetectorPairExecutor:
    model: Any

    def execute(self, samples: Any, pair: PairKey, targets: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        batch_size = int(samples.tensors.shape[0])
        if batch_size != 1:
            raise ValueError(f"DetectorPairExecutor requires batch_size=1, got {batch_size}")
        execution = DecoderExecution(depth=pair.depth, query=pair.query)
        return self.model(samples, targets=targets, decoder_execution=execution)
~~~

Do not retain FixedActionController as a compatibility adapter. Task 5 connects DecoderExecution to LWDETR.forward before calibration is considered end-to-end complete.

- [ ] **Step 4: Make LatencyTable JSON the formal device artifact**

Remove ShadowController, synthetic policy construction, real_latency, controller_overhead_ms, and raw_latency dual semantics. Measure only fixed-pair detector forward.

For each Pair, retain all measured samples long enough to compute mean, P50, P95, and FPS. Emit:

~~~json
{
  "schema_version": 1,
  "kind": "latency_table",
  "metadata": {
    "model_size": "medium",
    "detector_artifact_hash": "sha256",
    "device_fingerprint": "sha256",
    "runtime_name": "pytorch",
    "runtime_version": "2.5.1",
    "precision": "fp32",
    "quantization_profile_hash": null,
    "input_resolution": 640,
    "batch_size": 1,
    "warmup_iters": 200,
    "measure_iters": 500,
    "timing_scope": "model_forward"
  },
  "pairs": [
    {
      "depth": 1,
      "query": 128,
      "eval_latency_ms": 3.8,
      "latency_ms_mean": 3.9,
      "latency_ms_p50": 3.8,
      "latency_ms_p95": 4.4,
      "fps": 263.1578947368
    }
  ],
  "table_hash": "sha256"
}
~~~

Device fingerprint is the canonical hash of device name, CUDA capability, CUDA runtime, operating system, processor architecture, runtime name, and runtime version. Do not include a hostname or user name.

- [ ] **Step 5: Verify calibration unit tests**

Run:

~~~powershell
uv run pytest tests/test_calibrate_quality.py tests/calibration -q
uv run python -m RLUpdate.src.calibrate_quality --help
uv run python -m RLUpdate.src.calibrate --help
~~~

Expected: tests pass; both commands show table artifact arguments and batch-size-one semantics.

- [ ] **Step 6: Commit**

~~~powershell
git add RLUpdate/src/calibrate.py RLUpdate/src/calibrate_quality.py RLUpdate/runtime/pair_executor.py src/rfdetr/models/decoder_execution.py tests
git commit -m "feat: emit quality and device latency tables"
~~~

## Task 4: Build the device-specific four-tier ActionCatalog

**Files:**

- Create: RLUpdate/catalog/builder.py
- Create: RLUpdate/catalog/cli.py
- Modify: RLUpdate/catalog/models.py
- Test: tests/catalog/test_builder.py
- Remove after tests pass: RLUpdate/src/prune_action_space.py
- Remove after tests pass: RLUpdate/src/action_space_manifest.py

- [ ] **Step 1: Write failing table-alignment and tier-map tests**

Use an in-memory 2-depth by 4-query grid. Tests must cover:

- mismatched model, detector hash, precision, resolution, and Pair sets;
- duplicate Pair keys;
- reference selection by AP, then AP50, depth, and query;
- tolerant Pareto behavior with AP epsilon 0.001 and latency ratio 0.02;
- all three route limits: 0.005, 0.010, and 0.030;
- exactly four tier entries for every route;
- duplicate Pair assignments when fewer than four distinct choices exist;
- nondecreasing AP as tier rises;
- no selected Pair outside the aligned grid;
- deterministic hash regardless of input row order.

Run:

~~~powershell
uv run pytest tests/catalog/test_builder.py -q
~~~

Expected: import or assertion failures.

- [ ] **Step 2: Implement strict table joining**

Public signature:

~~~python
def join_calibration_tables(
    quality: QualityTable,
    latency: LatencyTable,
) -> CalibrationBundle:
    if quality.identity != latency.identity:
        raise ValueError("quality and latency identities do not match")
    quality_keys = set(quality.pairs)
    latency_keys = set(latency.pairs)
    if quality_keys != latency_keys:
        raise ValueError(
            f"Pair grids are not aligned: missing_latency={sorted(quality_keys - latency_keys)}, "
            f"missing_quality={sorted(latency_keys - quality_keys)}"
        )
    return CalibrationBundle(
        identity=quality.identity,
        quality=quality.pairs,
        latency=latency.pairs,
        quality_source_hash=quality.table_hash,
        latency_source_hash=latency.table_hash,
        device_fingerprint=latency.device_fingerprint,
        runtime_name=latency.runtime_name,
        runtime_version=latency.runtime_version,
        batch_size=latency.batch_size,
    )
~~~

Latency-specific metadata remains available for CatalogMetadata. Do not truncate to the Pair intersection.

- [ ] **Step 3: Implement route constants in one source**

~~~python
DEFAULT_ROUTE_CONFIGS = {
    ObjectiveRoute.ACCURACY: RouteConfig(
        quality_weight=1.0,
        latency_weight=0.0,
        max_ap_drop=0.005,
    ),
    ObjectiveRoute.BALANCED: RouteConfig(
        quality_weight=0.5,
        latency_weight=0.5,
        max_ap_drop=0.010,
    ),
    ObjectiveRoute.LATENCY: RouteConfig(
        quality_weight=0.0,
        latency_weight=1.0,
        max_ap_drop=0.030,
    ),
}
~~~

Validation must require nonnegative weights, weights summing to 1 within 1e-9, and nonnegative max_ap_drop.

- [ ] **Step 4: Implement tolerant Pareto and candidate union**

A point A dominates B only when both dimensions are not worse beyond tolerance and at least one dimension is strictly better beyond tolerance:

~~~python
def dominates(a: CatalogPair, b: CatalogPair, ap_epsilon: float, latency_ratio: float) -> bool:
    quality_not_worse = a.ap >= b.ap - ap_epsilon
    latency_not_worse = a.latency_p50_ms <= b.latency_p50_ms * (1.0 + latency_ratio)
    quality_strict = a.ap > b.ap + ap_epsilon
    latency_strict = a.latency_p50_ms < b.latency_p50_ms * (1.0 - latency_ratio)
    return quality_not_worse and latency_not_worse and (quality_strict or latency_strict)
~~~

Candidate union is exactly:

- quality reference;
- global tolerant Pareto points;
- both sides of every validated query-latency jump;
- fastest feasible point for each route.

After union, remove points beyond the latency route AP gate and points that are significantly dominated unless they are validated jump boundaries.

- [ ] **Step 5: Implement deterministic tier mapping**

~~~python
def allowed_drop(max_ap_drop: float, tier: int) -> float:
    if tier < 0 or tier >= TIER_COUNT:
        raise ValueError(f"tier must be in [0, {TIER_COUNT - 1}]")
    difficulty = tier / (TIER_COUNT - 1)
    return max_ap_drop * (1.0 - difficulty)


def choose_tier_pair(
    candidates: tuple[CatalogPair, ...],
    max_ap_drop: float,
    tier: int,
    ap_epsilon: float,
) -> CatalogPair:
    feasible = [
        pair
        for pair in candidates
        if pair.ap_drop <= allowed_drop(max_ap_drop, tier) + ap_epsilon
    ]
    if not feasible:
        raise ValueError(f"route has no feasible Pair for tier={tier}")
    return min(
        feasible,
        key=lambda pair: (
            pair.latency_p50_ms,
            -pair.ap,
            pair.latency_p95_ms,
            pair.key.depth,
            pair.key.query,
        ),
    )
~~~

After choosing all four entries, verify tier AP is nondecreasing. Tier 3 is also the route fallback.

- [ ] **Step 6: Implement catalog CLI**

Command:

~~~powershell
uv run python -m RLUpdate.catalog.cli build --quality-table C:artifactsquality_table.json --latency-table C:artifactsdevice_latency_table.json --output C:artifactsaction_catalog.json
~~~

CLI options may override route limits and jump tolerances, but defaults come from DEFAULT_ROUTE_CONFIGS. The CLI writes only after all validation succeeds and refuses to overwrite unless --overwrite is explicitly passed.

- [ ] **Step 7: Run catalog tests and migrate the old selector tests**

Run:

~~~powershell
uv run pytest tests/catalog -q
~~~

Expected: all catalog tests pass. Remove tests/test_prune_action_space.py only after equivalent mismatch, jump, Pareto, manifest round-trip, and source-hash coverage exists in tests/catalog.

- [ ] **Step 8: Commit**

~~~powershell
git add RLUpdate/catalog tests/catalog
git rm RLUpdate/src/prune_action_space.py RLUpdate/src/action_space_manifest.py tests/test_prune_action_space.py
git commit -m "feat: generate device action catalogs"
~~~

## Task 5: Give RF-DETR one explicit batch-size-one decoder execution contract

**Files:**

- Modify: src/rfdetr/models/decoder_execution.py only if validation messages need alignment
- Modify: src/rfdetr/models/lwdetr.py
- Test: tests/runtime/test_decoder_execution.py
- Modify: tests/test_calibrate_quality.py

- [ ] **Step 1: Write failing execution-contract tests**

~~~python
from __future__ import annotations

import pytest

from rfdetr.models.decoder_execution import DecoderExecution


def test_decoder_execution_validates_model_limits() -> None:
    execution = DecoderExecution(depth=2, query=128)
    execution.validate(max_depth=4, max_query=300, batch_size=1)

    with pytest.raises(ValueError, match="batch_size=1"):
        execution.validate(max_depth=4, max_query=300, batch_size=2)
    with pytest.raises(ValueError, match="depth"):
        DecoderExecution(depth=5, query=128).validate(4, 300, 1)
    with pytest.raises(ValueError, match="query"):
        DecoderExecution(depth=2, query=301).validate(4, 300, 1)
~~~

Add an LWDETR seam test with a fake transformer that records run_layers and query embedding length. Assert one call receives exactly depth=2 and query=128.

Run:

~~~powershell
uv run pytest tests/runtime/test_decoder_execution.py -q
~~~

Expected: the DecoderExecution value tests pass, while the LWDETR seam test fails because forward does not yet consume decoder_execution.

- [ ] **Step 2: Lock the detector-native execution value**

~~~python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderExecution:
    depth: int
    query: int

    def validate(self, max_depth: int, max_query: int, batch_size: int) -> None:
        if batch_size != 1:
            raise ValueError(f"dynamic decoder execution requires batch_size=1, got {batch_size}")
        if self.depth < 1 or self.depth > max_depth:
            raise ValueError(f"depth must be in [1, {max_depth}], got {self.depth}")
        if self.query < 1 or self.query > max_query:
            raise ValueError(f"query must be in [1, {max_query}], got {self.query}")
~~~

This is the same value introduced in Task 3. Do not add route, tier, Catalog, PPO, or device fields to it; those belong outside src/rfdetr.

- [ ] **Step 3: Replace grouped and batch-max behavior in LWDETR.forward**

Change the public signature to:

~~~python
def forward(
    self,
    samples: NestedTensor,
    targets=None,
    decoder_execution: DecoderExecution | None = None,
):
~~~

Resolution order:

1. If decoder_execution is provided, validate it and bypass the Pair controller.
2. Otherwise, if pair_controller is attached, require batch size 1 and require the controller to return both num_layers and num_queries.
3. Otherwise execute the detector default depth and query count.

For explicit/controller execution:

- run_layers is exactly the selected depth;
- refpoint_embed_weight and query_feat_weight are sliced to exactly selected query count;
- the transformer is called exactly once;
- no max across a batch is used;
- no grouped dispatch, scatter, layer padding, or per-sample query mask is used;
- outputs contain executed_depth and executed_query scalar tensors plus routing_meta only when a controller was used.

Delete _pad_layer_outputs, _dispatch_transformer_by_depth, _force_uniform_depth_in_eval, batch-max query selection, and the grouped use_dispatch branch.

Rename set_rl_agent to set_pair_controller and store the module as pair_controller. No compatibility alias is retained.

- [ ] **Step 4: Decouple policy stochasticity from detector training mode**

The frozen detector remains model.eval() throughout TierPPO. Controller stochasticity is based on pair_controller.training, not self.training:

~~~python
controller_output = self.pair_controller.get_action(
    top_feature,
    deterministic=not self.pair_controller.training,
    complexity_input=complexity_input,
    complexity_spatial_shapes=complexity_spatial_shapes,
)
~~~

This prevents group_detr training behavior and detector BatchNorm/dropout behavior from changing while PPO samples actions.

- [ ] **Step 5: Verify exact execution**

Run:

~~~powershell
uv run pytest tests/runtime/test_decoder_execution.py tests/test_calibrate_quality.py -q
uv run python -m compileall -q src/rfdetr RLUpdate
~~~

Expected: exact one-call execution tests pass and source compilation succeeds.

- [ ] **Step 6: Commit**

~~~powershell
git add src/rfdetr/models/decoder_execution.py src/rfdetr/models/lwdetr.py tests/runtime tests/test_calibrate_quality.py
git commit -m "refactor: execute one fixed decoder pair per image"
~~~

## Task 6: Replace independent policies with an existing-CCM four-tier policy

**Files:**

- Create: RLUpdate/policy/tier_agent.py
- Create: RLUpdate/policy/catalog_context.py
- Create: RLUpdate/runtime/controller.py
- Test: tests/policy/test_tier_agent.py
- Test: tests/runtime/test_tier_controller.py
- Remove after migration: RLUpdate/src/agents.py

- [ ] **Step 1: Write failing Actor/Critic separation tests**

Tests must prove:

- Actor output shape is batch by 4.
- The same image and Router weights produce identical logits for two different catalogs.
- Changing CatalogContext changes Critic values but not Actor logits.
- stochastic training executes the sampled tier without confidence fallback.
- deterministic evaluation promotes one tier when top1-top2 margin is below threshold.
- the same deterministic tier resolves to different Pairs in two device catalogs.
- controller output always includes one depth and one query tensor.

Run:

~~~powershell
uv run pytest tests/policy/test_tier_agent.py tests/runtime/test_tier_controller.py -q
~~~

Expected: import failures.

- [ ] **Step 2: Define policy outputs and fixed dimensions**

~~~python
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


TIER_COUNT = 4
ROUTE_COUNT = 3
PAIR_METRICS_PER_TIER = 3
CATALOG_CONTEXT_DIM = ROUTE_COUNT + TIER_COUNT * PAIR_METRICS_PER_TIER


@dataclass(frozen=True)
class TierPolicyOutput:
    tier: Tensor
    logits: Tensor
    log_prob: Tensor
    entropy: Tensor
    value: Tensor
    embedding: Tensor
~~~

- [ ] **Step 3: Reuse CCM without changing CCM source files**

Move the existing _StateEncoder behavior and IndependentDepthPPOAgent complexity-input adapter into TierRouter, preserving:

- ccm_variant construction in the workflow;
- complexity_input_source values flatten_token and projector_p4;
- CountingComplexityModule and build_light_ccm invocation;
- existing CCM embedding_dim handling;
- complexity_bypass_threshold behavior, now mapping to tier 0;
- aux_head and complexity_head losses during PPO update.

Do not change the code in LightCCM.py, complexity.py, or ccm/pretrain.py.

TierRouter owns image encoding and a four-output actor. TierCritic is a separate module:

~~~python
class TierCritic(nn.Module):
    def __init__(self, image_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(image_dim + CATALOG_CONTEXT_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, image_embedding: Tensor, catalog_context: Tensor) -> Tensor:
        if catalog_context.shape[-1] != CATALOG_CONTEXT_DIM:
            raise ValueError(
                f"catalog context width must be {CATALOG_CONTEXT_DIM}, got {catalog_context.shape[-1]}"
            )
        return self.network(torch.cat((image_embedding, catalog_context), dim=-1))
~~~

TierPPOAgent composes router and critic. Router never receives catalog_context.

- [ ] **Step 4: Build deterministic Critic context**

For the active route, context is:

- three-value route one-hot in accuracy, balanced, latency order;
- for tier 0 through 3: normalized ap_drop, normalized P50, normalized P95.

Normalize AP drop by max(route.max_ap_drop, 1e-12). Normalize latency to [0,1] using the minimum and maximum P50/P95 among the route tiers. A zero range maps to 0. The output width is exactly 15 and dtype follows the Router image embedding.

- [ ] **Step 5: Implement TierPairController**

Controller responsibilities:

1. Ask TierPPOAgent for one requested tier.
2. During training, execute requested_tier exactly.
3. During deterministic evaluation/deployment, compare the two largest logits without softmax.
4. If margin is below margin_threshold, execute min(requested_tier+1, 3).
5. Resolve the executed tier through the active ActionCatalog and route.
6. Return num_layers, num_queries, raw_tier_action, requested_tier, executed_tier, catalog_hash, route, fallback_used, confidence_margin, log_prob, value, and entropy.

Controller must expose existing uses_complexity and complexity_input_source attributes so LWDETR can reuse its current feature extraction path.

- [ ] **Step 6: Verify policy and runtime behavior**

Run:

~~~powershell
uv run pytest tests/policy/test_tier_agent.py tests/runtime/test_tier_controller.py -q
~~~

Expected: all tests pass.

- [ ] **Step 7: Commit**

~~~powershell
git add RLUpdate/policy RLUpdate/runtime/controller.py tests/policy tests/runtime
git rm RLUpdate/src/agents.py
git commit -m "feat: add device-independent tier policy"
~~~

## Task 7: Replace depth/query reward semantics with Pair reward and Critic context rollout

**Files:**

- Create: RLUpdate/policy/pair_reward.py
- Modify: RLUpdate/src/rollout.py
- Modify: RLUpdate/src/ppo.py
- Test: tests/policy/test_pair_reward.py
- Test: tests/policy/test_rollout_context.py
- Remove after migration: RLUpdate/src/reward.py

- [ ] **Step 1: Write failing reward tests**

Use scalar tensors and assert:

- selected loss equal to reference loss gives quality_score=1;
- faster selected Pair gives positive latency_score;
- a selected Pair slower than reference is clamped to zero latency benefit;
- quality tolerance violation adds a penalty;
- zero latency range does not divide by zero;
- NaN losses or nonpositive latency fail;
- reward uses catalog latency, not a wall-clock value measured during training.

- [ ] **Step 2: Implement the pure reward function**

~~~python
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from RLUpdate.catalog.models import RouteConfig


@dataclass(frozen=True)
class PairReward:
    reward: Tensor
    task_delta: Tensor
    quality_score: Tensor
    latency_score: Tensor
    quality_violation: Tensor


def compute_pair_reward(
    selected_loss: Tensor,
    reference_loss: Tensor,
    selected_latency_ms: float,
    reference_latency_ms: float,
    fastest_latency_ms: float,
    route: RouteConfig,
    quality_temperature: float,
    image_quality_tolerance: float,
    quality_penalty_coef: float,
) -> PairReward:
    if quality_temperature <= 0:
        raise ValueError("quality_temperature must be positive")
    if min(selected_latency_ms, reference_latency_ms, fastest_latency_ms) <= 0:
        raise ValueError("catalog latency values must be positive")
    if not torch.isfinite(selected_loss).all() or not torch.isfinite(reference_loss).all():
        raise ValueError("detection losses must be finite")

    task_delta = (selected_loss - reference_loss).clamp_min(0.0)
    quality_score = torch.exp(-task_delta / quality_temperature)
    latency_range = max(reference_latency_ms - fastest_latency_ms, 1e-12)
    latency_score_value = max(reference_latency_ms - selected_latency_ms, 0.0) / latency_range
    latency_score = torch.full_like(task_delta, min(latency_score_value, 1.0))
    quality_violation = (task_delta - image_quality_tolerance).clamp_min(0.0)
    reward = (
        route.quality_weight * quality_score
        + route.latency_weight * latency_score
        - quality_penalty_coef * quality_violation
    )
    return PairReward(
        reward=reward,
        task_delta=task_delta,
        quality_score=quality_score,
        latency_score=latency_score,
        quality_violation=quality_violation,
    )
~~~

- [ ] **Step 3: Extend transitions with Critic context**

Add critic_context to PPOTransition and PPOMinibatch. _collate must stack every context to shape batch by 15 and reject mixed missing/present contexts.

Keep existing complexity_input, complexity_spatial_shapes, complexity_score, complexity_target, and aux_target behavior unchanged because they support the existing CCM.

- [ ] **Step 4: Add finite and shape validation to PPO**

Keep compute_gae and ppo_clipped_actor_critic_loss equations unchanged. Add explicit checks that rewards, values, log probabilities, advantages, and returns are finite and have matching flattened lengths. Do not add query- or depth-specific arguments.

- [ ] **Step 5: Verify reward and rollout**

Run:

~~~powershell
uv run pytest tests/policy/test_pair_reward.py tests/policy/test_rollout_context.py -q
~~~

Expected: all tests pass.

- [ ] **Step 6: Commit**

~~~powershell
git add RLUpdate/policy/pair_reward.py RLUpdate/src/rollout.py RLUpdate/src/ppo.py tests/policy
git commit -m "refactor: train PPO on calibrated pair rewards"
~~~

Do not remove RLUpdate/src/reward.py until Task 8 no longer imports it.

## Task 8: Replace the training graph with frozen-detector FP32 TierPPO

**Files:**

- Create: RLUpdate/train/tier/__init__.py
- Create: RLUpdate/train/tier/workflow.py
- Create: RLUpdate/train/artifacts.py
- Modify: RLUpdate/train/config.py
- Modify: RLUpdate/train/cli.py
- Modify: RLUpdate/train/dispatch.py
- Modify: RLUpdate/train/defaults/coco_nano.json
- Modify: RLUpdate/train/defaults/coco_base.json
- Modify: RLUpdate/train/defaults/coco_medium.json
- Modify: RLUpdate/train/defaults/coco_large.json
- Test: tests/train/test_tier_config.py
- Test: tests/train/test_tier_workflow.py

- [ ] **Step 1: Write failing configuration tests**

Tests must assert:

- TRAIN_MODES equals ("tier_ppo", "ccm_pretrain").
- tier_ppo requires at least one ActionCatalog path.
- ccm_pretrain does not require a Catalog.
- routes are a nonempty subset of accuracy, balanced, latency.
- runtime detector batch size cannot be configured away from 1.
- training_precision is exactly fp32 and has no CLI override.
- old mode values and old query/DPO flags are argparse errors.
- dry-run loads and validates Catalog hashes without loading detector weights or COCO data.

- [ ] **Step 2: Replace DepthConfig, QueryConfig, AdaptConfig, and MixTrainStages**

Use:

~~~python
@dataclass(frozen=True)
class TierPPOConfig:
    catalog_paths: tuple[Path, ...]
    routes: tuple[str, ...] = ("accuracy", "balanced", "latency")
    epochs: int = 1
    rollout_steps: int = 64
    minibatch_size: int = 16
    learning_rate: float = 3e-4
    quality_temperature: float = 0.1
    image_quality_tolerance: float = 0.05
    quality_penalty_coef: float = 2.0
    complexity_loss_coef: float = 0.5
    collapse_penalty_coef: float = 0.1
    entropy_coef: float = 0.01
    margin_threshold: float = 0.15
    complexity_bypass_threshold: float | None = None
    ccm_variant: str = "baseline"
    ccm_hidden_channels: int | None = None
    complexity_input_source: str = "flatten_token"
    use_ccm: bool = True
    use_state_spatial_encoder: bool = False
    training_precision: str = "fp32"

    def batch_config(self) -> RLBatchConfig:
        return RLBatchConfig(
            detector_rollout_batch_size=1,
            rollout_steps_per_update=self.rollout_steps,
            ppo_minibatch_size=self.minibatch_size,
        )
~~~

TrainConfig retains ModelConfig, DatasetConfig, RuntimeConfig, CcmPretrainConfig, provenance, and artifact-writing helpers. It replaces depth/query/adapt/mix fields with tier_ppo.

- [ ] **Step 3: Simplify CLI and dispatch**

Keep general dataset, model, output, seed, CCM, and PPO hyperparameter flags. Add repeatable --catalog-json and --routes. Remove:

- decoder/query candidate flags;
- latency-profile reward flags;
- detector adaptation flags;
- stage flags;
- DPO flags;
- independent depth/query summary blocks.

run_mode maps only tier_ppo and ccm_pretrain.

- [ ] **Step 4: Separate deployable RouterArtifact from training checkpoint**

Training checkpoint contains:

~~~python
{
    "schema_version": 1,
    "artifact_type": "tier_ppo_training_checkpoint",
    "epoch": epoch,
    "training_precision": "fp32",
    "model_size": config.model.size,
    "detector_artifact_hash": detector_hash,
    "tier_count": 4,
    "ccm_config": ccm_config,
    "router_state": agent.router.state_dict(),
    "critic_state": agent.critic.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "seen_catalog_hashes": sorted(seen_catalog_hashes),
    "metrics": metrics,
}
~~~

RouterArtifact contains:

~~~python
{
    "schema_version": 1,
    "artifact_type": "tier_router",
    "training_precision": "fp32",
    "model_size": config.model.size,
    "detector_artifact_hash": detector_hash,
    "tier_count": 4,
    "ccm_config": ccm_config,
    "router_state": agent.router.state_dict(),
    "seen_catalog_hashes": sorted(seen_catalog_hashes),
}
~~~

RouterArtifact must not contain pair lists, route maps, Critic weights, optimizer state, rollout data, reward coefficients, or dataset targets.

- [ ] **Step 5: Build the workflow around injectable seams**

Public runner:

~~~python
def run_tier_ppo(
    config: TrainConfig,
    *,
    catalog_loader: Callable[[Path], ActionCatalog] = load_action_catalog,
    model_builder: Callable[..., Any] = build_model_wrapper,
    data_loader_builder: Callable[..., DataLoader] = build_train_loader,
    criterion_builder: Callable[..., Any] = build_criterion,
) -> dict[str, Any]:
    return TierPPOWorkflow(
        config=config,
        catalog_loader=catalog_loader,
        model_builder=model_builder,
        data_loader_builder=data_loader_builder,
        criterion_builder=criterion_builder,
    ).run()
~~~

Workflow initialization must:

1. Load and validate all catalogs.
2. Require identical model_size, detector hash, precision, resolution, and tier_count across training catalogs.
3. Load detector once, call float(), call eval(), and set requires_grad_(False) on every detector parameter.
4. Build the existing CCM variant and input mode without modifying CCM implementation.
5. Build TierRouter and Critic in FP32.
6. Hash detector parameters before training.

- [ ] **Step 6: Collect one transition per original image**

For each rollout step:

1. Select one catalog and one route using the seeded training RNG.
2. Set controller context.
3. Move one batch to device and assert batch size 1.
4. Under torch.no_grad(), execute the sampled selected Pair.
5. Under torch.no_grad(), execute route tier 3 as the reference Pair through decoder_execution, bypassing the controller.
6. Compute weighted detector criterion loss for selected and reference outputs.
7. Compute Pair reward from the two losses and catalog latency.
8. Store detached policy state, existing CCM input, raw tier, executed tier, old log probability, value, reward, done, auxiliary CCM targets, and 15-value Critic context.
9. Record route, tier, Pair, task_delta, quality_score, latency_score, and fallback counters in rollout metrics.

The detector never enters train mode and no detector gradient graph is retained.

- [ ] **Step 7: Update PPO in FP32**

For every PPO minibatch:

1. Recompute the existing CCM embedding from stored input.
2. Recompute Router log probability and entropy for raw_tier.
3. Compute Critic value from image embedding plus critic_context.
4. Compute unchanged GAE and clipped PPO loss.
5. Add existing CCM auxiliary losses with complexity_loss_coef.
6. Add collapse penalty across tier IDs 0 through 3.
7. Backpropagate only through CCM, Router, and Critic.
8. Clip trainable gradients at max norm 1.0.
9. Step the optimizer.

Do not enter autocast and do not create GradScaler.

- [ ] **Step 8: Enforce artifact and detector invariants**

After every epoch:

- assert every detector parameter remains equal to its initial value or verify one stable parameter hash;
- save latest training checkpoint;
- save best RouterArtifact by deterministic validation route score;
- write tier/Pair distributions and catalog hashes;
- fail if any Router parameter dtype is not torch.float32;
- fail if a Router Actor output width is not 4.

- [ ] **Step 9: Test with fake dependencies**

The workflow unit test uses:

- two tiny catalogs whose same tier maps to different Pairs;
- a fake batch-size-one loader;
- a fake frozen detector that records explicit Pair calls;
- a fake criterion returning deterministic selected/reference losses;
- two rollout steps and one PPO minibatch.

Assertions:

- detector parameters do not change;
- each image produces exactly one selected and one reference forward;
- all calls use batch size 1;
- PPO updates Router or Critic parameters;
- Actor still has four outputs;
- RouterArtifact excludes Critic, optimizer, and Pair lists;
- report records training_precision=fp32.

Run:

~~~powershell
uv run pytest tests/train/test_tier_config.py tests/train/test_tier_workflow.py -q
uv run python -m RLUpdate.train --mode tier_ppo --catalog-json tests/fixtures/catalog_a.json --dry-run
~~~

Expected: tests pass and dry-run prints validated catalog hashes without loading COCO.

- [ ] **Step 10: Commit**

~~~powershell
git add RLUpdate/train RLUpdate/policy RLUpdate/src/rollout.py tests/train
git commit -m "feat: train fp32 tier router on frozen detector"
~~~

## Task 9: Add deterministic evaluation with academic metric boundaries

**Files:**

- Create: RLUpdate/evaluation/__init__.py
- Create: RLUpdate/evaluation/report.py
- Create: RLUpdate/evaluation/cli.py
- Test: tests/evaluation/test_tier_evaluation.py
- Remove after migration: RLUpdate/src/eval.py

- [ ] **Step 1: Write failing evaluation-boundary tests**

Tests must prove:

- all modules are eval/frozen;
- Router selection uses argmax;
- targets are supplied only to COCO evaluator/criterion and never to controller.get_action;
- no reward function is called;
- no optimizer is constructed;
- report distinguishes catalog_pair_latency_p50_ms from measured_end_to_end_latency_p50_ms;
- report includes AP, AP50, AP75, P50, P95, FPS, tier distribution, Pair distribution, fallback rate, detector hash, Router hash, Catalog hash, route, and precision;
- a mismatched detector/Router/Catalog hash fails before data loading.

- [ ] **Step 2: Define report schema**

~~~python
@dataclass(frozen=True)
class TierEvaluationReport:
    detector_artifact_hash: str
    router_artifact_hash: str
    catalog_hash: str
    route: str
    precision: str
    num_images: int
    coco_ap: float
    coco_ap50: float
    coco_ap75: float
    measured_end_to_end_latency_p50_ms: float
    measured_end_to_end_latency_p95_ms: float
    measured_end_to_end_fps: float
    catalog_pair_latency_weighted_p50_ms: float
    tier_distribution: dict[str, int]
    pair_distribution: dict[str, int]
    fallback_rate: float
~~~

The catalog-weighted latency is diagnostic and must not be labeled as measured end-to-end latency.

- [ ] **Step 3: Implement deterministic evaluation**

Evaluation sequence:

1. Load and hash detector, RouterArtifact, and ActionCatalog.
2. Validate model size, detector hash, precision, resolution, tier count, and catalog hash.
3. Build existing CCM from RouterArtifact configuration.
4. Load Router state only; do not instantiate Critic.
5. Attach TierPairController with deterministic behavior.
6. Run COCO evaluation with batch size 1.
7. Run a separate warmup/measurement pass around the complete model forward to capture Router plus resolver plus detector latency.
8. Aggregate routing_meta without allowing targets to influence routing.
9. Write one immutable JSON report.

- [ ] **Step 4: Add CLI**

~~~powershell
uv run python -m RLUpdate.evaluation.cli --detector C:artifactsdetector.pth --router C:artifacts
outer.pt --catalog C:artifactsaction_catalog.json --route balanced --dataset-dir C:datasetscoco2017 --output C:
esultsalanced_eval.json
~~~

- [ ] **Step 5: Verify evaluation**

Run:

~~~powershell
uv run pytest tests/evaluation/test_tier_evaluation.py -q
uv run python -m RLUpdate.evaluation.cli --help
~~~

Expected: tests pass; help command exits 0.

- [ ] **Step 6: Commit**

~~~powershell
git add RLUpdate/evaluation tests/evaluation
git rm RLUpdate/src/eval.py
git commit -m "feat: evaluate deterministic tier routing"
~~~

## Task 10: Declare a clean non-quantized deployment boundary

**Files:**

- Create: RLUpdate/deployment/__init__.py
- Create: RLUpdate/deployment/manifest.py
- Create: RLUpdate/deployment/session.py
- Test: tests/deployment/test_manifest.py
- Test: tests/deployment/test_session.py

- [ ] **Step 1: Write failing manifest and session tests**

Tests must prove:

- deployment manifest contains detector, Router, Catalog hashes and one route;
- manifest batch_size is exactly 1;
- manifest precision matches Catalog precision;
- quantization_profile_hash is copied as metadata and may be null;
- loading fails on any hash mismatch;
- session rejects batch size 2;
- session never imports Critic, PPO, rollout, reward, COCO evaluator, or optimizer;
- one predict call resolves one Pair and performs one detector decoder execution.

- [ ] **Step 2: Define deployment manifest**

~~~python
@dataclass(frozen=True)
class DeploymentManifest:
    schema_version: int
    detector_path: str
    detector_artifact_hash: str
    router_path: str
    router_artifact_hash: str
    catalog_path: str
    catalog_hash: str
    route: str
    precision: str
    quantization_profile_hash: str | None
    input_resolution: int
    batch_size: int = 1
~~~

Validation rejects batch_size other than 1 and cross-artifact metadata mismatches.

- [ ] **Step 3: Implement the PyTorch deployment session**

TierInferenceSession loads:

- detector;
- deployable RouterArtifact;
- ActionCatalog;
- DeploymentManifest;
- existing CCM specified by RouterArtifact;
- deterministic TierPairController.

predict accepts one already-preprocessed NestedTensor or one image through the existing RF-DETR preprocessing adapter, then performs one model forward. It does not accept targets and does not expose a training flag.

- [ ] **Step 4: Keep quantization declaration-only**

Do not edit:

- src/rfdetr/deploy/export.py;
- src/rfdetr/deploy/_onnx;
- TensorRT flags;
- Router PTQ/QAT;
- detector PTQ/QAT;
- quantized engine compilation.

The only quantization-related behavior in this task is metadata equality checking.

- [ ] **Step 5: Verify deployment boundary**

Run:

~~~powershell
uv run pytest tests/deployment -q
~~~

Expected: tests pass.

- [ ] **Step 6: Commit**

~~~powershell
git add RLUpdate/deployment tests/deployment
git commit -m "feat: declare tier routing deployment bundle"
~~~

## Task 11: Remove the retired training and checkpoint architecture

**Files:**

- Modify: RLUpdate/train/dispatch.py
- Modify: RLUpdate/train/cli.py
- Modify: RLUpdate/train/config.py
- Replace: RLUpdate/src/smoke.py with a TierRouter smoke test or remove it
- Remove: files listed in the removal map in Section 2
- Test: tests/test_import_boundaries.py

- [ ] **Step 1: Confirm no formal module still imports retired symbols**

Run before deletion:

~~~powershell
rg -n "QueryDPO|query_dpo|query_ppo|IndependentRLController|IndependentDepthPPOAgent|depth_ppo|mix_train|ab_ppo" RLUpdate src scripts tests README.md CONTEXT.md update.md
~~~

Classify every hit as one of:

- migrated to tier semantics;
- deleted old implementation;
- historical specification outside the formal code/document set.

No runtime compatibility adapters are permitted.

- [ ] **Step 2: Delete old workflows and adapters**

Delete the exact paths in the Section 2 removal list after Tasks 4 through 10 pass. Update benchmark_query_waveforms.py and calibrate_benchmark.py to use DecoderExecution or DetectorPairExecutor if they remain part of the performance-jump experiment; otherwise remove them in the same commit.

- [ ] **Step 3: Replace smoke coverage**

The smoke test must build:

- one fake four-tier Router;
- one tiny ActionCatalog;
- one deterministic balanced route controller;
- one batch-size-one fake detector execution.

It must assert the resolved depth/query pair, not independent depth/query policy outputs.

- [ ] **Step 4: Verify source references**

Run:

~~~powershell
rg -n "QueryDPO|query_dpo|query_ppo|IndependentRLController|IndependentDepthPPOAgent|depth_ppo|mix_train|ab_ppo" RLUpdate src scripts tests README.md CONTEXT.md update.md
uv run python -m compileall -q src RLUpdate scripts
uv run pytest -q
~~~

Expected:

- rg returns no hits in the searched formal paths;
- compileall succeeds;
- all tests pass.

- [ ] **Step 5: Commit**

~~~powershell
git add -A RLUpdate src scripts tests README.md CONTEXT.md update.md
git commit -m "refactor: remove independent query and depth mainline"
~~~

## Task 12: Align documentation and experiment orchestration with the paper

**Files:**

- Modify: README.md
- Modify: RLUpdate/README.md
- Modify: CONTEXT.md
- Modify: update.md
- Modify: Spec/Train/commands.md
- Modify: Spec/Plan/device-catalog-tier-routing-design.md
- Create: scripts/run_tier_experiments.py
- Test: tests/test_import_boundaries.py

- [ ] **Step 1: Document the three contributions with one vocabulary**

Use only these paper-level terms:

1. device/runtime/precision-dependent (D,Q) performance jumps;
2. server QualityTable plus per-device LatencyTable producing route-specific ActionCatalog;
3. existing-CCM four-tier PPO with device-independent tier and device-specific Pair resolution.

Do not describe an independent query policy, query preference scorer, detector adaptation stage, or batch regrouping as part of the method.

- [ ] **Step 2: Document the exact operational sequence**

Server quality calibration:

~~~powershell
uv run python -m RLUpdate.src.calibrate_quality --model-size medium --base-detector-pth C:weights
f-detr-medium.pth --dataset-dir C:datasetscoco2017 --batch-size 1 --output-csv C:artifactsquality_grid.csv --output-json C:artifactsquality_table.json
~~~

Target-device latency calibration:

~~~powershell
uv run python -m RLUpdate.src.calibrate --model-size medium --base-detector-pth C:weights
f-detr-medium.pth --dataset-dir C:datasetscoco2017 --device cuda --output-json C:artifactsdevice_latency_table.json
~~~

Catalog build:

~~~powershell
uv run python -m RLUpdate.catalog.cli build --quality-table C:artifactsquality_table.json --latency-table C:artifactsdevice_latency_table.json --output C:artifactsaction_catalog.json
~~~

FP32 TierPPO:

~~~powershell
uv run python -m RLUpdate.train --mode tier_ppo --catalog-json C:artifactsaction_catalog.json --dataset-dir C:datasetscoco2017 --base-detector-pth C:weights
f-detr-medium.pth
~~~

Deterministic evaluation:

~~~powershell
uv run python -m RLUpdate.evaluation.cli --detector C:weights
f-detr-medium.pth --router C:artifacts	ier_router.pt --catalog C:artifactsaction_catalog.json --route balanced --dataset-dir C:datasetscoco2017 --output C:
esultsalanced_eval.json
~~~

- [ ] **Step 3: Implement reproducible experiment specs**

run_tier_experiments.py must read a JSON RunSpec containing artifact paths, routes, seeds, and output root. It runs each command through sys.executable, records argv as a JSON array, records exit code and artifact hashes, refuses to overwrite a completed run, and supports --dry-run.

Required experiment rows:

- fixed reference Pair;
- fixed fastest feasible Pair;
- fixed balanced Pair;
- random tier;
- existing CCM rule mapping without PPO;
- depth-only PPO baseline from a frozen historical result file, not from an active formal workflow;
- TierPPO plus ActionCatalog.

Ablations in this phase:

- no quality penalty;
- no jump-boundary retention;
- no confidence fallback;
- one training Catalog versus multiple training Catalogs.

CCM architecture/input ablations and FP16/INT8 Router work are not created as implementation tasks in this phase.

- [ ] **Step 4: State quantization status accurately**

Documentation may state:

- precision and quantization profile are artifact identity fields;
- a quantized detector will require a new QualityTable and per-device LatencyTable;
- a new Catalog can be generated without retraining Router.

Documentation must also state that this phase does not implement or validate quantization.

- [ ] **Step 5: Commit**

~~~powershell
git add README.md RLUpdate/README.md CONTEXT.md update.md Spec/Train/commands.md Spec/Plan/device-catalog-tier-routing-design.md scripts/run_tier_experiments.py
git commit -m "docs: align tier routing research workflow"
~~~

## Task 13: Run the final verification matrix

**Files:**

- No new production files.
- Update tests only when a failing assertion reveals a plan/code mismatch; do not weaken invariants to make tests pass.

- [ ] **Step 1: Verify the uv environment and all unit tests**

~~~powershell
uv sync --group dev
uv run pytest -q
~~~

Expected: all tests pass with no collection errors.

- [ ] **Step 2: Verify formal CLIs**

~~~powershell
uv run python -m RLUpdate.train --help
uv run python -m RLUpdate.src.calibrate_quality --help
uv run python -m RLUpdate.src.calibrate --help
uv run python -m RLUpdate.catalog.cli --help
uv run python -m RLUpdate.evaluation.cli --help
~~~

Expected: every command exits 0; only tier_ppo and ccm_pretrain are training modes.

- [ ] **Step 3: Verify source and package integrity**

~~~powershell
uv run python -m compileall -q src RLUpdate scripts
rg -n "QueryDPO|query_dpo|query_ppo|IndependentRLController|IndependentDepthPPOAgent|depth_ppo|mix_train|ab_ppo" RLUpdate src scripts tests README.md CONTEXT.md update.md
~~~

Expected: compileall succeeds and rg returns no formal-path hits.

- [ ] **Step 4: Verify CCM and quantization scope did not expand**

~~~powershell
git diff --exit-code origin/main -- RLUpdate/src/LightCCM.py RLUpdate/src/complexity.py RLUpdate/train/ccm/pretrain.py src/rfdetr/deploy/export.py src/rfdetr/deploy/_onnx
~~~

Expected: exit code 0. An import-only adjustment to an unchanged CCM file must be separately reviewed and must not alter state-dict keys or computation.

- [ ] **Step 5: Verify FP32 TierPPO**

Add a test that inspects the fake workflow run and asserts every trainable floating parameter is torch.float32. Then run:

~~~powershell
uv run pytest tests/train/test_tier_workflow.py -q
rg -n "autocast|GradScaler|float16|bfloat16|half\(" RLUpdate/train/tier RLUpdate/policy
~~~

Expected: FP32 assertions pass; rg returns no precision-changing operations in TierPPO or Router code.

- [ ] **Step 6: Run fixture-level end-to-end flow**

Using tiny synthetic table fixtures:

~~~powershell
uv run python -m RLUpdate.catalog.cli build --quality-table tests/fixtures/quality_table.json --latency-table tests/fixtures/latency_table_device_a.json --output .test-output/action_catalog.json
uv run python -m RLUpdate.train --mode tier_ppo --catalog-json .test-output/action_catalog.json --dry-run
~~~

Expected: Catalog builds, hashes validate, and dry-run reports tier_count=4, batch_size=1, and training_precision=fp32.

- [ ] **Step 7: Record hardware-dependent acceptance separately**

The following require the user-provided COCO dataset, detector checkpoint, server GPU, and each target device:

- complete server QualityTable;
- complete per-device LatencyTable;
- real Catalogs for accuracy, balanced, and latency routes;
- full TierPPO training;
- COCO AP/AP50/AP75 evaluation;
- measured end-to-end P50/P95/FPS;
- zero-update device swap evaluation.

Code completion does not claim these experiments have run. Each experiment report must include detector, Router, Catalog, device, runtime, precision, dataset protocol, and command hashes.

- [ ] **Step 8: Final commit**

~~~powershell
git add -A
git commit -m "test: verify calibrated tier routing pipeline"
~~~

## 3. Acceptance criteria

The implementation is accepted only when all conditions hold:

- A server QualityTable and device LatencyTable with identical Pair grids generate one hash-validated ActionCatalog.
- Every route has four ordered tiers; duplicate Pair assignments are allowed, uncalibrated Pairs are impossible.
- The same Router and image produce the same requested tier under two device catalogs.
- The two catalogs may resolve that tier to different (D,Q) Pairs.
- Detector rollout batch size other than 1 fails before decoder execution.
- One accepted request invokes the decoder exactly once with one depth and one query count.
- TierPPO keeps detector parameters unchanged and trains in FP32.
- Router Actor emits four logits and consumes no device or latency context.
- Critic consumes route/catalog context and is absent from RouterArtifact and deployment.
- Evaluation routes without GT influence and reports actual COCO metrics plus measured end-to-end latency.
- Deployment loads detector, RouterArtifact, ActionCatalog, and manifest only.
- Active source and documentation contain no Query DPO/PPO or independent depth/query mainline.
- Existing CCM and quantization/export implementation files remain structurally unchanged.
- Quantization appears only as declared artifact metadata and future compatibility semantics.

## 4. Primary implementation risks and controls

- Pair/action index drift: use PairKey and pair_id everywhere; never persist a positional action index as deployment identity.
- Detector hash invalidation: validate before data loading and verify again when writing RouterArtifact.
- Training/evaluation mode coupling: keep detector.eval() and use controller.training for stochastic PPO actions.
- Reward/action mismatch: disable confidence fallback for stochastic training; enable it only for deterministic evaluation/deployment.
- Hidden batch-max behavior: delete grouped dispatch and validate batch size at DecoderExecution, executor, controller, and data loader boundaries.
- Catalog leakage into Actor: expose catalog_context only on the Critic method signature and test logits across catalogs.
- Metric ambiguity: distinguish catalog Pair P50 from measured dynamic end-to-end P50 in every report.
- Precision ambiguity: record fp32 in every TierPPO artifact and do not expose an AMP flag in the formal training CLI.
- Scope expansion: no CCM topology/input redesign and no quantization code change in this phase.
