"""Unit tests for Full/Light FFN routing helpers."""

from __future__ import annotations

import copy

import torch

from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from rfdetr.models.backbone.ffn_routing import (
    FullLightDynamicFFN,
    ScaledDinov2MLP,
    apply_dynamic_full_light_ffn,
    apply_fixed_light_ffn,
    default_last_n_layers,
    get_vit_encoder_layers,
    profile_backbone_ffn,
)


def _tiny(num_layers: int = 4) -> WindowedDinov2WithRegistersBackbone:
    config = WindowedDinov2WithRegistersConfig(
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_register_tokens=0,
        mlp_ratio=4.0,
        use_swiglu_ffn=False,
        out_features=[f"stage{num_layers}"],
        out_indices=[num_layers],
        num_windows=1,
        window_block_indexes=list(range(num_layers)),
    )
    return WindowedDinov2WithRegistersBackbone(config)


def test_default_last_n_layers() -> None:
    assert default_last_n_layers(4, 2) == [2, 3]
    assert default_last_n_layers(2, 2) == [0, 1]
    assert default_last_n_layers(1, 2) == [0]


def test_fixed_light_reduces_mlp_width() -> None:
    model = _tiny()
    layers = get_vit_encoder_layers(model)
    before = layers[3].mlp.fc1.out_features
    apply_fixed_light_ffn(model, [3], light_scale=0.5)
    after = layers[3].mlp.fc1.out_features
    assert isinstance(layers[3].mlp, ScaledDinov2MLP)
    assert after == max(1, before // 2) or after < before


def test_dynamic_top1_sparse_eval() -> None:
    model = _tiny()
    apply_dynamic_full_light_ffn(model, [2, 3], light_scale=0.5)
    layers = get_vit_encoder_layers(model)
    for idx in (2, 3):
        mlp = layers[idx].mlp
        assert isinstance(mlp, FullLightDynamicFFN)
        mlp.reset_forward_counts()
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        _ = model(x)
    for idx in (2, 3):
        full_c, light_c = layers[idx].mlp.path_forward_counts()
        assert full_c + light_c == 1
        assert full_c == 0 or light_c == 0


def test_dynamic_backward() -> None:
    model = _tiny()
    apply_dynamic_full_light_ffn(model, [3], light_scale=0.5)
    model.train()
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    loss = out.feature_maps[0].float().pow(2).mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_profile_smoke() -> None:
    model = _tiny()
    x = torch.randn(1, 3, 32, 32)
    report = profile_backbone_ffn(model, x, warmup=1, runs=2, last_n_default=2)
    assert report.candidate_layers == [2, 3]
    assert any(s.name == "e2e" for s in report.sections)
    data = report.as_dict()
    assert "sections" in data


def test_deepcopy_baseline_vs_light_forward_shape() -> None:
    baseline = _tiny()
    light = copy.deepcopy(baseline)
    apply_fixed_light_ffn(light, default_last_n_layers(4, 2), light_scale=0.5)
    x = torch.randn(1, 3, 32, 32)
    baseline.eval()
    light.eval()
    with torch.no_grad():
        b = baseline(x).feature_maps[0]
        l = light(x).feature_maps[0]
    assert b.shape == l.shape
