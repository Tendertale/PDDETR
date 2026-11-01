import importlib
import json
from pathlib import Path

import pytest
import torch

from rfdetr.models.backbone.encoder_attention_budget import AttentionWidthLatencyLUT
from rfdetr.models.backbone.encoder_budget_allocator import MultiBatchLUT
from rfdetr.models.backbone.encoder_iterative import MLPWidthLatencyLUT


def _luts(attention_execution=None, mlp_execution="eager"):
    base = {"device": "cuda:0", "precision": "FP32", "scope": "encoder_forward"}
    mlp = MLPWidthLatencyLUT({
        "context": {**base, "batch_size": 2, "execution": mlp_execution},
        "entries": [{"block": 0, "width": 1536, "mean_ms": 1.0, "p50_ms": 1.0}],
    })
    context = {**base, "batch_size": 2, "structure_fingerprint": [1536]}
    if attention_execution is not None:
        context["execution"] = attention_execution
    attention = AttentionWidthLatencyLUT({
        "context": context,
        "baseline": {"mean_ms": 1.0, "p50_ms": 1.0},
        "entries": [{"block": 0, "kind": "qk", "width": 64, "mean_ms": 1.0, "p50_ms": 1.0}],
    })
    return mlp, attention


def test_legacy_attention_lut_without_execution_matches_eager_mlp():
    mlp, attention = _luts()
    lut = MultiBatchLUT({2: mlp}, {2: attention}, layers=1)
    assert lut.context["execution"] == "eager"


def test_explicit_mismatched_execution_is_rejected():
    mlp, attention = _luts(attention_execution="graph")
    with pytest.raises(ValueError, match="LUT contexts differ"):
        MultiBatchLUT({2: mlp}, {2: attention}, layers=1)


def test_v2_checkpoint_validation_uses_stage1_quota(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    run_encoder_stage1 = importlib.import_module("run_encoder_stage1")
    plan_path = tmp_path / "pipeline_budget.json"
    plan_path.write_text(json.dumps({
        "target_latency_ratio": 0.75,
        "stage1_quota": {"latency_ratio_b": {"2": 0.90, "4": 0.88}},
        "t0_ms_b": {"2": 8.0, "4": 12.0},
    }), encoding="utf-8")
    config = {
        "pipeline_version": 2, "pipeline_budget_path": str(plan_path),
        "model_checkpoint": str(tmp_path / "source.pth"),
        "output_dir": str(tmp_path),
        "budget": {"target_latency_ratio": 0.75},
    }
    monkeypatch.setattr(run_encoder_stage1, "_source_config", lambda *_: {"model": "source"})
    payload = {
        "source_checkpoint_path": config["model_checkpoint"],
        "source_model_config": {"model": "source"},
        "baseline_latency_mean_ms": 12.0,
        "baseline_latency_p50_ms": 12.0,
        "target_latency_ratio": 0.90,
    }
    validate = run_encoder_stage1._validate_reusable_artifact
    validate(config, payload, "stage1_masked.pth", torch.device("cpu"))
    with pytest.raises(ValueError, match="target_latency_ratio"):
        validate(config, {**payload, "target_latency_ratio": 0.75},
                 "stage1_masked.pth", torch.device("cpu"))
