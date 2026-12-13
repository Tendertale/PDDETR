import importlib
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from rfdetr.models.backbone.encoder_attention_budget import (
    AttentionWidthLatencyLUT,
    allocate_attention_budget,
    allocation_report,
    uniform_allocation,
)
from rfdetr.models.backbone.encoder_budget_allocator import MultiBatchLUT
from rfdetr.models.backbone.encoder_iterative import (
    MLPWidthLatencyLUT,
    Stage1Budget,
    Stage1PruningController,
    WindowScoreEMA,
)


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


def test_window_score_ema_updates_only_live_channels():
    ema = WindowScoreEMA([2], decay=0.5, device="cpu")
    ema.accumulate([torch.tensor([4.0, 16.0])])
    assert torch.equal(ema.finish_window()[0], torch.tensor([4.0, 16.0]))
    ema.accumulate([torch.tensor([8.0, 4.0])])
    assert torch.equal(ema.finish_window()[0], torch.tensor([6.0, 10.0]))
    ema.remove_channels(0, [0])
    ema.accumulate([torch.tensor([100.0, 2.0])])
    assert torch.equal(ema.finish_window()[0], torch.tensor([0.0, 6.0]))


def test_stage1_budget_accounts_for_attention_reserve():
    budget = Stage1Budget(1_000_000, 0.20, 0.25, 10_000)
    assert budget.stage1_cap == 150_000
    assert budget.can_remove_group(12_304)
    budget.consume(12_304)
    assert budget.remaining == 137_696


def test_mlp_width_lut_exact_lookup():
    context = {"device": "cpu", "input_shape": [1, 3, 576, 576], "batch_size": 1,
               "precision": "FP32", "allow_tf32": False, "cudnn_benchmark": False,
               "scope": "encoder_forward", "statistic": "mean"}
    lut = MLPWidthLatencyLUT({"context": context, "entries": [
        {"block": 0, "width": 1536, "mean_ms": 10.0, "p50_ms": 9.0},
        {"block": 0, "width": 1520, "mean_ms": 8.0, "p50_ms": 7.0},
    ]})
    assert lut.predict_mean([1520], [1536], 100.0) == 98.0
    with pytest.raises(ValueError):
        lut.predict_mean([1504], [1536], 100.0)


def test_stage1_controller_masks_parameters_and_optimizer_state():
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.fc1 = torch.nn.Linear(4, 4)
    layer.mlp.fc2 = torch.nn.Linear(4, 4)
    toy = torch.nn.Module()
    toy.encoder = torch.nn.Module()
    toy.encoder.layer = torch.nn.ModuleList([layer])
    ema = WindowScoreEMA([4], decay=0.5, device="cpu")
    ema.accumulate([torch.tensor([1.0, 2.0, 10.0, 20.0])])
    ema.finish_window()
    budget = Stage1Budget(100, 0.50, 0.20, 10)
    controller = Stage1PruningController(
        toy, ema, budget, min_width=2, granularity=2, target_latency_ratio=0.75, max_rounds=4
    )
    groups = controller.legal_groups()
    assert len(groups) == 1 and groups[0]["channels"] == [0, 1]
    with pytest.raises(ValueError):
        controller.apply_group_mask(5, [0, 1])
    assert budget.used == 0

    mlp = layer.mlp
    optimizer = torch.optim.AdamW(toy.parameters(), lr=1e-2)
    inputs = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))
    mlp.fc2(torch.relu(mlp.fc1(inputs))).sum().backward()
    optimizer.step()
    controller.apply_group_mask(0, [0, 1], optimizer)
    assert torch.count_nonzero(mlp.fc1.weight[:2]) == 0
    assert torch.count_nonzero(mlp.fc1.bias[:2]) == 0
    assert torch.count_nonzero(mlp.fc2.weight[:, :2]) == 0
    assert torch.count_nonzero(optimizer.state[mlp.fc1.weight]["exp_avg"][:2]) == 0
    assert torch.count_nonzero(optimizer.state[mlp.fc2.weight]["exp_avg_sq"][:, :2]) == 0
    assert controller.stop_state(0.90, 1, 10) == "TARGET_UNREACHABLE_MIN_WIDTH"


def _synthetic_lut(layers: int, widths: list[int]) -> AttentionWidthLatencyLUT:
    entries = []
    for block in range(layers):
        for kind_index, kind in enumerate(("qk", "v")):
            for width in widths:
                saved = 0.05 * (64 - width) + 0.01 * block + 0.005 * kind_index
                entries.append({"block": block, "kind": kind, "width": width,
                                "mean_ms": 10.0 - saved, "p50_ms": 9.0 - saved})
    return AttentionWidthLatencyLUT({
        "context": {"device": "cpu", "input_shape": [16, 3, 576, 576], "batch_size": 16,
                    "precision": "FP32", "allow_tf32": False, "cudnn_benchmark": False,
                    "scope": "encoder_forward", "statistic": "mean",
                    "structure_fingerprint": "test"},
        "baseline": {"mean_ms": 10.0, "p50_ms": 9.0},
        "entries": entries})


def test_allocator_bruteforce() -> None:
    widths = [64, 60, 56]
    layers = 3
    lut = _synthetic_lut(layers, widths)
    generator = torch.Generator().manual_seed(8)
    sens_qk = [{w: float(torch.rand(1, generator=generator) * (64 - w)) for w in widths}
               for _ in range(layers)]
    sens_v = [{w: float(torch.rand(1, generator=generator) * (64 - w)) for w in widths}
              for _ in range(layers)]
    unit_costs = {"qk": 10, "v": 7}
    heads, step, min_width, original = 6, 4, 56, 64
    budget = 800
    cost_qk, cost_v = 10 * heads * step, 7 * heads * step
    result = allocate_attention_budget(
        lut, sens_qk, sens_v, budget, unit_costs, heads, step, min_width,
        original, gamma_cfg=1.0, baseline_ms=10.0)
    max_gain = sum(-lut.delta(b, "qk", 56, 64) - lut.delta(b, "v", 56, 64) for b in range(layers))
    max_sens = sum(sens_qk[b][56] + sens_v[b][56] for b in range(layers))
    gamma = 1.0 * max_gain / max_sens
    best = None
    for combo in itertools.product([(wq, wv) for wq in widths for wv in widths], repeat=layers):
        groups_q = sum((original - wq) // step for wq, _ in combo)
        groups_v = sum((original - wv) // step for _, wv in combo)
        if groups_q * cost_qk + groups_v * cost_v > budget:
            continue
        value = 0.0
        for block, (wq, wv) in enumerate(combo):
            value += (-lut.delta(block, "qk", wq, original)
                      - lut.delta(block, "v", wv, original)
                      - gamma * (sens_qk[block][wq] + sens_v[block][wv]))
        if best is None or value > best[0]:
            best = (value, combo)
    dp_combo = tuple(zip(result["qk_widths"], result["v_widths"]))
    assert result["objective"] == pytest.approx(best[0], abs=1e-9, rel=0)
    assert dp_combo == best[1]
    report = allocation_report(lut, sens_qk, sens_v, budget, unit_costs, heads,
                               step, min_width, original, 1.0, 10.0)
    for name, plan in report.items():
        assert plan["parameters_used"] <= budget, name
    uniform = uniform_allocation(lut, layers, budget, unit_costs, heads,
                                 step, min_width, original, 10.0)
    assert uniform["parameters_used"] <= budget


def test_attention_lut_exact_lookup() -> None:
    lut = _synthetic_lut(1, [64, 56])
    assert lut.value(0, "qk", 64, "mean_ms") == 10.0
    assert lut.delta(0, "qk", 56, 64) == pytest.approx(-0.4, abs=1e-9, rel=0)
    with pytest.raises(ValueError):
        lut.value(0, "qk", 60, "mean_ms")


def test_latency_end_to_end_accounting(tmp_path, monkeypatch) -> None:
    """Warmup must not consume timed images; report both batch and per-image latency."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import measure_encoder_latency as latency

    class Detector(torch.nn.Module):
        def forward(self, images):
            return images.mean(dim=(1, 2, 3))

    class Data:
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return torch.ones(3, 2, 2), {"orig_size": torch.tensor([2, 2])}

    detector = Detector()
    config = {
        "seed": 1, "coco_root": "unused", "model": {"resolution": 2},
        "latency": {"models": [{"kind": "source", "label": "source"}],
                    "batch_sizes": [2], "image_count": 3, "warmup": 2,
                    "measurements": 1},
    }
    def postprocess(predictions, sizes):
        return [{"value": value} for value in predictions]

    path = tmp_path / "round.json"
    with (
        patch.object(latency, "_configure_runtime", return_value=(torch.device("cpu"), 1)),
        patch.object(latency, "_coco_dataset", return_value=Data()),
        patch.object(latency, "_load_latency_model", return_value=(detector, None)),
        patch.object(latency, "_backbone_of", return_value=detector),
        patch.object(latency, "build_criterion_and_postprocessors", return_value=(None, postprocess)),
    ):
        latency._latency_worker(config, 0, path)

    cells = json.loads(path.read_text(encoding="utf-8"))["measurements"]["source"]["scopes"]
    values = cells["end_to_end:b2"]
    assert len(values["per_image_ms"]) == 6
    assert len(values["batch_ms"]) == 4
    assert all(ms > 0 for ms in values["per_image_ms"])
