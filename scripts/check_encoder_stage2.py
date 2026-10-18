"""Check Stage 2 attention-pruning library primitives (no GPU, no checkpoints)."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
    WindowedDinov2WithRegistersLayer,
)
from rfdetr.models.backbone.encoder_attention_budget import (
    AttentionWidthLatencyLUT,
    allocate_attention_budget,
    allocation_report,
    attention_mac_reduction_estimate,
    attention_unit_costs,
    option_sensitivity,
    uniform_allocation,
)
from rfdetr.models.backbone.encoder_pruning import (
    build_stage2_dense_model,
    load_stage2_checkpoint,
    prune_encoder,
    save_stage1_checkpoint,
)
from rfdetr.models.backbone.encoder_scores import (
    snp_qk_scores,
    snp_qk_scores_layers,
    snp_value_residual_scores,
    taylor_attention_unit_scores,
    vbmf_rank,
)


def _tiny_config() -> WindowedDinov2WithRegistersConfig:
    config = WindowedDinov2WithRegistersConfig(
        hidden_size=384,
        num_hidden_layers=2,
        num_attention_heads=6,
        image_size=32,
        patch_size=16,
        num_channels=3,
        qkv_bias=True,
        num_register_tokens=2,
        num_windows=1,
        out_features=["stage2"],
        reshape_hidden_states=False,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        drop_path_rate=0.0,
    )
    config._attn_implementation = "eager"
    return config


def _tiny_backbone() -> WindowedDinov2WithRegistersBackbone:
    torch.manual_seed(0)
    backbone = WindowedDinov2WithRegistersBackbone(_tiny_config())
    return backbone.eval()


def _feature_maps(backbone, pixel: torch.Tensor) -> list[torch.Tensor]:
    with torch.no_grad():
        result = backbone(pixel)
    maps = result.feature_maps if hasattr(result, "feature_maps") else result[0]
    return list(maps)


def _keep_48(head: int) -> list[int]:
    removed = {(head + 4 * i) % 64 for i in range(16)}
    return sorted(set(range(64)) - removed)


def check_qk_temperature_fold_identity() -> None:
    backbone = _tiny_backbone()
    keep = [_keep_48(h) for h in range(6)]
    masked = copy.deepcopy(backbone)
    attn = masked.encoder.layer[0].attention.attention
    with torch.no_grad():
        for head, row in enumerate(keep):
            removed = sorted(set(range(64)) - set(row))
            for name in ("query", "key"):
                linear = getattr(attn, name)
                linear.weight[[head * 64 + c for c in removed]] = 0
                linear.bias[[head * 64 + c for c in removed]] = 0
    dense = copy.deepcopy(backbone)
    ledger, folds = build_stage2_dense_model(
        dense, {0: {"qk": keep}}, "preserve_original_temperature")
    if abs(folds[0] - (48 / 64) ** 0.5) > 1e-7 or int(ledger[0]["qk_per_head"]) != 48:
        raise AssertionError("Stage 2 dense build returned an unexpected ledger/fold")
    pixel = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    for masked_map, dense_map in zip(_feature_maps(masked, pixel), _feature_maps(dense, pixel)):
        if not torch.allclose(masked_map, dense_map, atol=1e-5):
            raise AssertionError("masked QK vs pruned+folded outputs differ")


def check_v_o_prune_identity() -> None:
    backbone = _tiny_backbone()
    keep = [_keep_48(h) for h in range(6)]
    masked = copy.deepcopy(backbone)
    layer = masked.encoder.layer[0]
    attn = layer.attention.attention
    with torch.no_grad():
        for head, row in enumerate(keep):
            removed = sorted(set(range(64)) - set(row))
            attn.value.weight[[head * 64 + c for c in removed]] = 0
            attn.value.bias[[head * 64 + c for c in removed]] = 0
            layer.attention.output.dense.weight[:, [head * 64 + c for c in removed]] = 0
    dense = copy.deepcopy(backbone)
    prune_encoder(dense, {0: {"v": keep}})
    pixel = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    for masked_map, dense_map in zip(_feature_maps(masked, pixel), _feature_maps(dense, pixel)):
        if not torch.allclose(masked_map, dense_map, atol=1e-6):
            raise AssertionError("masked V/O vs pruned outputs differ")


def check_taylor_v_o_identity() -> None:
    torch.manual_seed(0)
    layer = WindowedDinov2WithRegistersLayer(_tiny_config()).eval()
    hidden = torch.randn(1, 12, 384)
    output = layer(hidden)[0]
    (output * torch.randn(output.shape, generator=torch.Generator().manual_seed(3))).sum().backward()
    scores = taylor_attention_unit_scores(layer)
    if scores["qk_q"].shape != (6, 64) or scores["v_o"].shape != (6, 64):
        raise AssertionError("taylor_attention_unit_scores returned wrong shapes")
    if not torch.allclose(scores["v_v"], scores["v_o"], atol=1e-6, rtol=1e-4):
        raise AssertionError("V-row first-order terms differ from O-column terms")


def check_snp_rank_one_cosine_identity() -> None:
    generator = torch.Generator().manual_seed(4)
    q = torch.randn(1, 1, 12, 5, generator=generator)
    k = torch.randn(1, 1, 12, 5, generator=generator)
    scores, ranks = snp_qk_scores(q, k)
    a = q[0, 0] @ k[0, 0].transpose(-1, -2)
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    left, right = u.transpose(-1, -2) @ q[0, 0], vh @ k[0, 0]
    denominator = q[0, 0].norm(dim=-2) * k[0, 0].norm(dim=-2)
    explicit = (left * right).abs().sum(dim=-2) / denominator
    if not torch.allclose(scores[0], explicit, atol=1e-6):
        raise AssertionError("snp_qk_scores differs from the explicit rank-one cosine sum")
    if int(ranks[0, 0]) != int((s > torch.finfo(s.dtype).eps * s.shape[-1] * s[0]).sum()):
        raise AssertionError("snp_qk_scores rank count differs from the tolerance count")


def check_vbmf_rank_sanity() -> None:
    generator = torch.Generator().manual_seed(5)
    signal = (torch.randn(300, 5, generator=generator)
              @ (torch.diag(torch.tensor([40.0, 30.0, 20.0, 10.0, 8.0]))
                 @ torch.randn(5, 300, generator=generator)))
    matrix = signal + 0.05 * torch.randn(300, 300, generator=generator)
    singular = torch.linalg.svdvals(matrix)
    clamped, raw = vbmf_rank(singular, 300, 300)
    if int(clamped) != 5:
        raise AssertionError(f"VBMF rank on rank-5-plus-noise matrix is {int(clamped)}, raw={int(raw)}")
    qlayers = [torch.randn(2, 6, 12, 8, generator=torch.Generator().manual_seed(6))]
    klayers = [torch.randn(2, 6, 12, 8, generator=torch.Generator().manual_seed(7))]
    default_scores, default_ranks = snp_qk_scores_layers(qlayers, klayers)
    full_scores, full_ranks = snp_qk_scores_layers(qlayers, klayers, rank_policy="full")
    if not (torch.equal(default_scores[0], full_scores[0]) and torch.equal(default_ranks[0], full_ranks[0])):
        raise AssertionError("rank_policy='full' must reproduce the default behaviour")
    vbmf_scores, vbmf_ranks = snp_qk_scores_layers(qlayers, klayers, rank_policy="vbmf")
    if vbmf_ranks[0].min() < 1 or vbmf_ranks[0].max() > 8:
        raise AssertionError("VBMF ranks must be clamped into [1, width]")
    try:
        snp_qk_scores_layers(qlayers, klayers, mode="reference", rank_policy="vbmf")
    except ValueError:
        pass
    else:
        raise AssertionError("reference mode must reject a non-full rank policy")


def check_vbmf_core_rank_sanity() -> None:
    """VBMF on the width x width core must recover the planted 3-direction rank."""
    generator = torch.Generator().manual_seed(10)
    tokens, width = 200, 16
    basis, _ = torch.linalg.qr(torch.randn(tokens, width, generator=generator))
    mixing_p, _ = torch.linalg.qr(torch.randn(width, width, generator=generator))
    mixing_q, _ = torch.linalg.qr(torch.randn(width, width, generator=generator))
    strong = torch.tensor([10.0, 7.0, 5.0] + [0.1] * (width - 3))
    q = basis @ torch.diag(strong) @ mixing_p.transpose(-1, -2)
    k = basis @ mixing_q.transpose(-1, -2)
    k = k + 0.002 * torch.randn(k.shape, generator=generator)
    scores, ranks, raw = snp_qk_scores_layers(
        [q.reshape(1, 1, tokens, width)], [k.reshape(1, 1, tokens, width)],
        mode="fast", rank_policy="vbmf", return_raw_ranks=True)
    if int(ranks[0][0, 0]) != 3 or int(raw[0][0, 0]) != 3:
        raise AssertionError(
            f"VBMF core rank is {int(raw[0][0, 0])} (clamped {int(ranks[0][0, 0])}), expected 3")
    if scores[0].shape != (1, width):
        raise AssertionError("snp_qk_scores_layers returned a bad score shape")


def _twelve_layer_config() -> WindowedDinov2WithRegistersConfig:
    config = WindowedDinov2WithRegistersConfig(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        image_size=32,
        patch_size=16,
        num_channels=3,
        qkv_bias=True,
        num_register_tokens=2,
        num_windows=1,
        out_features=["stage2", "stage5", "stage8", "stage11"],
        reshape_hidden_states=False,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        drop_path_rate=0.0,
    )
    config._attn_implementation = "eager"
    return config


def check_stage2_plan_roundtrip() -> None:
    """Plan -> physical dense build -> checkpoint save -> strict Stage 2 reload."""
    from run_encoder_stage2 import _plan_from_allocation
    generator = torch.Generator().manual_seed(11)

    class Wrapper(torch.nn.Module):
        def __init__(self, backbone: torch.nn.Module) -> None:
            super().__init__()
            self.detector_backbone = backbone

    heads, original = 6, 64
    qk_orders = [[list(torch.randperm(original, generator=generator)) for _h in range(heads)]
                 for _b in range(12)]
    v_orders = [[list(torch.randperm(original, generator=generator)) for _h in range(heads)]
                for _b in range(12)]
    qk_widths = [48 if b % 3 == 0 else 64 for b in range(12)]
    v_widths = [56 if b % 4 == 0 else 64 for b in range(12)]
    plan = _plan_from_allocation(qk_widths, v_widths, qk_orders, v_orders, original)
    if set(plan) != {b for b in range(12) if qk_widths[b] != 64 or v_widths[b] != 64}:
        raise AssertionError("_plan_from_allocation kept unchanged blocks in the plan")
    backbone = WindowedDinov2WithRegistersBackbone(_twelve_layer_config()).eval()
    model = Wrapper(backbone)
    _ledger, folds = build_stage2_dense_model(model, plan, "preserve_original_temperature")
    for block, spec in plan.items():
        attn = backbone.encoder.layer[block].attention.attention
        if "qk" in spec and int(attn.qk_head_size) != len(spec["qk"][0]):
            raise AssertionError("Dense build produced the wrong QK width")
        if "v" in spec and int(attn.value_head_size) != len(spec["v"][0]):
            raise AssertionError("Dense build produced the wrong V width")
    payload = {
        "stage": "stage2_dense_unrecovered",
        "stage1_dense_plan": {},
        "stage2_plan": {str(block): spec for block, spec in plan.items()},
        "qk_scale_policy": "preserve_original_temperature",
        "qk_scale_fold": {str(block): float(factor) for block, factor in folds.items()},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "stage2_dense_unrecovered.pth")
        save_stage1_checkpoint(path, model, payload)
        fresh = Wrapper(WindowedDinov2WithRegistersBackbone(_twelve_layer_config()).eval())
        reloaded, reloaded_payload = load_stage2_checkpoint(path, fresh, "cpu")
    reloaded_bb = reloaded.detector_backbone
    for block, spec in plan.items():
        attn = reloaded_bb.encoder.layer[block].attention.attention
        if "qk" in spec and int(attn.qk_head_size) != len(spec["qk"][0]):
            raise AssertionError("Reloaded Stage 2 checkpoint lost its QK width")
        if "v" in spec and int(attn.value_head_size) != len(spec["v"][0]):
            raise AssertionError("Reloaded Stage 2 checkpoint lost its V width")
    if reloaded_payload.get("stage") != "stage2_dense_unrecovered":
        raise AssertionError("Reloaded payload lost the Stage 2 stage tag")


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


def check_allocator_bruteforce() -> None:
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
    if abs(result["objective"] - best[0]) > 1e-9 or dp_combo != best[1]:
        raise AssertionError(f"DP allocation {dp_combo} differs from brute force {best[1]}")
    report = allocation_report(lut, sens_qk, sens_v, budget, unit_costs, heads,
                               step, min_width, original, 1.0, 10.0)
    for name, plan in report.items():
        if plan["parameters_used"] > budget:
            raise AssertionError(f"{name} allocation exceeds the parameter budget")
    uniform = uniform_allocation(lut, layers, budget, unit_costs, heads,
                                 step, min_width, original, 10.0)
    if uniform["parameters_used"] > budget:
        raise AssertionError("uniform allocation exceeds the parameter budget")


def check_attention_lut_exact_lookup() -> None:
    lut = _synthetic_lut(1, [64, 56])
    if lut.value(0, "qk", 64, "mean_ms") != 10.0:
        raise AssertionError("LUT baseline point lookup failed")
    if abs(lut.delta(0, "qk", 56, 64) - (-0.4)) > 1e-9:
        raise AssertionError("LUT delta lookup failed")
    try:
        lut.value(0, "qk", 60, "mean_ms")
    except ValueError:
        pass
    else:
        raise AssertionError("Missing attention LUT point must raise")


def check_residual_v_score_shape() -> None:
    layer = WindowedDinov2WithRegistersLayer(_tiny_config()).eval()
    rms = torch.rand(384, generator=torch.Generator().manual_seed(9)) + 0.5
    scores = snp_value_residual_scores(layer, rms)
    if scores.shape != (6, 64) or not torch.isfinite(scores).all():
        raise AssertionError("snp_value_residual_scores returned a bad shape")


def check_unit_costs_and_macs() -> None:
    backbone = _tiny_backbone()
    costs = attention_unit_costs(backbone)
    if costs != {"qk": 770, "v": 769}:
        raise AssertionError(f"attention unit costs differ from the expected 770/769: {costs}")
    estimate = attention_mac_reduction_estimate(
        backbone, (64, 64), [48, 64], [48, 64])
    if not 0 < estimate["mac_reduction_ratio"] < 1 or estimate["evidence"] != "ESTIMATE":
        raise AssertionError("attention MAC reduction estimate is inconsistent")


def check_stage2_config_schema() -> None:
    """Example and remote configs must validate for every public Stage 2 action."""
    from run_encoder_stage2 import STAGE2_ACTIONS, _validate_stage2_config
    from measure_encoder_latency import _validate_latency_config
    failures = []
    for filename in ("encoder_stage2_attn.example.json", "encoder_stage2_attn_remote.json"):
        config = json.loads((ROOT / "configs" / filename).read_text(encoding="utf-8"))
        for action in sorted(STAGE2_ACTIONS):
            try:
                _validate_stage2_config(config, action)
            except Exception as error:
                failures.append(f"{filename}/{action}: {error}")
        try:
            _validate_latency_config(config)
        except Exception as error:
            failures.append(f"{filename}/latency: {error}")
        unsupported = copy.deepcopy(config)
        unsupported["calibration"]["student_mode"] = "train"
        try:
            _validate_stage2_config(unsupported, "calibrate")
        except ValueError:
            pass
        else:
            failures.append(f"{filename}/calibrate accepted unsupported student_mode=train")
    if failures:
        raise AssertionError("Stage 2 config schema failed for " + "; ".join(failures))


def check_latency_end_to_end_accounting() -> None:
    """Warmup must not consume timed images; report both batch and per-image latency."""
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
    post = lambda predictions, sizes: [{"value": value} for value in predictions]
    with (tempfile.TemporaryDirectory() as tmp,
        patch.object(latency, "_configure_runtime", return_value=(torch.device("cpu"), 1)),
        patch.object(latency, "_coco_dataset", return_value=Data()),
        patch.object(latency, "_load_latency_model", return_value=(detector, None)),
        patch.object(latency, "_backbone_of", return_value=detector),
        patch.object(latency, "build_criterion_and_postprocessors", return_value=(None, post))):
        path = Path(tmp) / "round.json"
        latency._latency_worker(config, 0, path)
        cells = json.loads(path.read_text(encoding="utf-8"))["measurements"]["source"]["scopes"]
    values = cells["end_to_end:b2"]
    if len(values["per_image_ms"]) != 6 or len(values["batch_ms"]) != 4:
        raise AssertionError("End-to-end timing skipped images or omitted batch latency after warmup")
    if any(ms <= 0 for ms in values["per_image_ms"]):
        raise AssertionError("End-to-end per-image latency must be positive")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=False)
    cli = parser.parse_args()
    checks = [
        ("qk_temperature_fold_identity", check_qk_temperature_fold_identity),
        ("v_o_prune_identity", check_v_o_prune_identity),
        ("taylor_v_o_identity", check_taylor_v_o_identity),
        ("snp_rank_one_cosine_identity", check_snp_rank_one_cosine_identity),
        ("vbmf_rank_sanity", check_vbmf_rank_sanity),
        ("vbmf_core_rank_sanity", check_vbmf_core_rank_sanity),
        ("allocator_bruteforce", check_allocator_bruteforce),
        ("attention_lut_exact_lookup", check_attention_lut_exact_lookup),
        ("residual_v_score_shape", check_residual_v_score_shape),
        ("unit_costs_and_macs", check_unit_costs_and_macs),
        ("stage2_plan_roundtrip", check_stage2_plan_roundtrip),
        ("stage2_config_schema", check_stage2_config_schema),
        ("latency_end_to_end_accounting", check_latency_end_to_end_accounting),
    ]
    results: dict[str, str] = {}
    for name, check in checks:
        try:
            check()
        except Exception as error:
            results[name] = f"FAIL: {error}"
        else:
            results[name] = "PASS"
    config_report: dict[str, object] = {"path": str(cli.config) if cli.config else "not_provided"}
    if cli.config is not None:
        from run_encoder_stage2 import _validate_stage2_config
        try:
            config = json.loads(cli.config.read_text(encoding="utf-8"))
            action = str(config.get("action", ""))
            _validate_stage2_config(config, action)
        except Exception as error:
            config_report = {"status": "NOT_READY", "reason": str(error)}
        else:
            config_report = {"status": "PASS", "action": action}
    print(json.dumps({"config": config_report,
                      "checks": results}, ensure_ascii=False, indent=2))
    if any(value != "PASS" for value in results.values()) or config_report.get("status") == "NOT_READY":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
