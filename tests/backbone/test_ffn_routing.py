"""Unit tests for Full/Light FFN routing helpers."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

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


def _tiny(
    num_layers: int = 4, *, num_windows: int = 1
) -> WindowedDinov2WithRegistersBackbone:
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
        num_windows=num_windows,
        window_block_indexes=list(range(num_layers)),
    )
    return WindowedDinov2WithRegistersBackbone(config)


def test_default_last_n_layers() -> None:
    assert default_last_n_layers(4, 2) == [2, 3]
    assert default_last_n_layers(2, 2) == [0, 1]
    assert default_last_n_layers(1, 2) == [0]


def test_encoder_layer_lookup_supports_production_wrapper_depth() -> None:
    class Wrapper(nn.Module):
        def __init__(self, encoder: nn.Module) -> None:
            super().__init__()
            self.encoder = encoder

    tiny = _tiny()
    production_shape = Wrapper(Wrapper(tiny))
    assert get_vit_encoder_layers(production_shape) is get_vit_encoder_layers(tiny)


def test_fixed_light_reduces_mlp_width() -> None:
    model = _tiny()
    layers = get_vit_encoder_layers(model)
    before = layers[3].mlp.fc1.out_features
    apply_fixed_light_ffn(model, [3], light_scale=0.5)
    after = layers[3].mlp.fc1.out_features
    assert isinstance(layers[3].mlp, ScaledDinov2MLP)
    assert after == max(1, before // 2) or after < before


def test_light_path_uses_deterministic_compressed_pretrained_init() -> None:
    model = _tiny()
    original = get_vit_encoder_layers(model)[3].mlp
    original_fc1 = original.fc1.weight.detach().clone()
    original_fc2 = original.fc2.weight.detach().clone()
    source_width = original_fc1.shape[0]

    apply_dynamic_full_light_ffn(model, [3], light_scale=0.5)
    dynamic = get_vit_encoder_layers(model)[3].mlp
    assert isinstance(dynamic, FullLightDynamicFFN)
    indices = torch.linspace(
        0, source_width - 1, steps=dynamic.light.hidden_features
    ).round().long()
    torch.testing.assert_close(
        dynamic.light.fc1.weight,
        original_fc1.index_select(0, indices),
    )
    torch.testing.assert_close(
        dynamic.light.fc2.weight,
        original_fc2.index_select(1, indices),
    )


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
    dynamic = FullLightDynamicFFN(8, routing_group_size=4)
    dynamic.train()
    torch.manual_seed(0)
    x = torch.randn(8, 3, 8)
    loss = dynamic(x).float().pow(2).mean()
    loss.backward()
    for parameter in (dynamic.router.weight, dynamic.router.bias):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_dynamic_bs1_executes_one_path_and_windows_share_image_decision() -> None:
    dynamic = FullLightDynamicFFN(8, routing_group_size=4)
    dynamic.eval()
    dynamic.reset_forward_counts()
    with torch.no_grad():
        _ = dynamic(torch.randn(4, 3, 8))
    full_count, light_count = dynamic.path_forward_counts()
    assert full_count + light_count == 1
    assert dynamic.last_image_path_indices is not None
    assert dynamic.last_window_path_indices is not None
    assert dynamic.last_image_path_indices.shape == (1,)
    assert torch.equal(
        dynamic.last_window_path_indices,
        dynamic.last_image_path_indices.repeat_interleave(4),
    )


def test_dynamic_two_images_may_use_different_paths() -> None:
    dynamic = FullLightDynamicFFN(4, routing_group_size=4)
    dynamic.eval()
    with torch.no_grad():
        dynamic.router.weight.zero_()
        dynamic.router.weight[0, 0] = -1.0
        dynamic.router.weight[1, 0] = 1.0
        dynamic.router.bias.zero_()
    first_image = -torch.ones(4, 2, 4)
    second_image = torch.ones(4, 2, 4)
    with torch.no_grad():
        _ = dynamic(torch.cat((first_image, second_image), dim=0))
    assert torch.equal(dynamic.last_image_path_indices, torch.tensor([0, 1]))
    assert torch.equal(dynamic.last_window_path_indices, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]))


def test_dynamic_eval_is_deterministic() -> None:
    dynamic = FullLightDynamicFFN(8, routing_group_size=4)
    dynamic.eval()
    x = torch.randn(8, 3, 8)
    with torch.no_grad():
        _ = dynamic(x)
        first = dynamic.last_window_path_indices.clone()
        _ = dynamic(x)
    assert torch.equal(first, dynamic.last_window_path_indices)


def test_dynamic_eval_autocast_preserves_input_dtype() -> None:
    """Validation keeps FP32 residual-stream tensors around BF16 FFN kernels."""
    dynamic = FullLightDynamicFFN(8, routing_group_size=4)
    dynamic.eval()
    x = torch.randn(4, 3, 8, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = dynamic(x)
    assert output.dtype == x.dtype


def test_dynamic_rejects_invalid_window_group() -> None:
    dynamic = FullLightDynamicFFN(8, routing_group_size=4)
    with pytest.raises(ValueError, match="divisible"):
        dynamic(torch.randn(3, 2, 8))


def test_dynamic_full_matches_baseline() -> None:
    baseline = _tiny()
    dynamic = copy.deepcopy(baseline)
    apply_dynamic_full_light_ffn(dynamic, [3], light_scale=0.5)
    dynamic_mlp = get_vit_encoder_layers(dynamic)[3].mlp
    assert isinstance(dynamic_mlp, FullLightDynamicFFN)
    with torch.no_grad():
        dynamic_mlp.router.weight.zero_()
        dynamic_mlp.router.bias.copy_(torch.tensor([10.0, -10.0]))
    x = torch.randn(1, 3, 32, 32)
    baseline.eval()
    dynamic.eval()
    with torch.no_grad():
        expected = baseline(x).feature_maps[0]
        actual = dynamic(x).feature_maps[0]
    torch.testing.assert_close(actual, expected)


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
