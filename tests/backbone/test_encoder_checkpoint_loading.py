import copy
from pathlib import Path

import torch
from torch import nn

from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from rfdetr.models.backbone.encoder_pruning import (
    build_stage1_dense_model,
    build_stage2_dense_model,
    load_compressed_encoder_checkpoint,
    load_stage2_checkpoint,
    save_stage1_checkpoint,
    truncate_decoder_layers,
)


def test_legacy_stage2_checkpoint_rebuilds_medium_d2_with_one_read(tmp_path, monkeypatch):
    config = WindowedDinov2WithRegistersConfig(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        mlp_ratio=0.25,
        image_size=32,
        patch_size=16,
        num_windows=1,
        out_features=["stage3", "stage6", "stage9", "stage12"],
    )
    fresh = nn.Module()
    fresh.encoder = WindowedDinov2WithRegistersBackbone(config)
    fresh.transformer = nn.Module()
    fresh.transformer.dec_layers = 4
    fresh.transformer.decoder = nn.Module()
    fresh.transformer.decoder.num_layers = 4
    fresh.transformer.decoder.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(4))

    dense = copy.deepcopy(fresh)
    mlp_plan = {0: {"mlp": list(range(32))}}
    attn_plan = {0: {"qk": [list(range(32)) for _ in range(6)]}}
    scale_policy = "preserve_original_temperature"
    build_stage1_dense_model(dense, mlp_plan)
    _, folds = build_stage2_dense_model(dense, attn_plan, scale_policy)
    truncate_decoder_layers(dense, 2)

    checkpoint = tmp_path / "legacy-medium-d2.pth"
    save_stage1_checkpoint(str(checkpoint), dense, {
        "stage": "stage2_dense_recovered",
        "stage1_dense_plan": {"0": mlp_plan[0]},
        "stage2_plan": {"0": attn_plan[0]},
        "qk_scale_policy": scale_policy,
        "qk_scale_fold": {"0": folds[0]},
        "decoder_layers": 2,
    })
    load_calls = []
    torch_load = torch.load

    def counted_load(path, **kwargs):
        load_calls.append(path)
        return torch_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", counted_load)
    restored, payload = load_compressed_encoder_checkpoint(str(checkpoint), fresh, "cpu")

    assert load_calls == [str(checkpoint)]
    assert payload["stage"] == "stage2_dense_recovered"
    assert restored.transformer.dec_layers == restored.transformer.decoder.num_layers == 2
    assert len(restored.transformer.decoder.layers) == 2
    saved = dense.state_dict()
    actual = restored.state_dict()
    assert saved.keys() == actual.keys()
    assert all(torch.equal(saved[key], actual[key]) for key in saved)



def test_stage2_allocation_roundtrips_through_strict_reload(tmp_path):
    from rfdetr.models.backbone.encoder_stages import plan_from_allocation as _plan_from_allocation

    config = WindowedDinov2WithRegistersConfig(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        mlp_ratio=0.25,
        image_size=32,
        patch_size=16,
        num_register_tokens=2,
        num_windows=1,
        out_features=["stage2", "stage5", "stage8", "stage11"],
    )
    generator = torch.Generator().manual_seed(11)
    blocks, heads, original = 12, 6, 64
    qk_orders = [[torch.randperm(original, generator=generator).tolist() for _ in range(heads)]
                 for _ in range(blocks)]
    v_orders = [[torch.randperm(original, generator=generator).tolist() for _ in range(heads)]
                for _ in range(blocks)]
    qk_widths = [48 if block % 3 == 0 else original for block in range(blocks)]
    v_widths = [56 if block % 4 == 0 else original for block in range(blocks)]
    plan = _plan_from_allocation(qk_widths, v_widths, qk_orders, v_orders, original)
    assert set(plan) == {
        block for block in range(blocks)
        if qk_widths[block] != original or v_widths[block] != original
    }

    dense = nn.Module()
    dense.detector_backbone = WindowedDinov2WithRegistersBackbone(config)
    scale_policy = "preserve_original_temperature"
    _, folds = build_stage2_dense_model(dense, plan, scale_policy)
    checkpoint = tmp_path / "stage2_dense_unrecovered.pth"
    save_stage1_checkpoint(str(checkpoint), dense, {
        "stage": "stage2_dense_unrecovered",
        "stage1_dense_plan": {},
        "stage2_plan": {str(block): spec for block, spec in plan.items()},
        "qk_scale_policy": scale_policy,
        "qk_scale_fold": {str(block): factor for block, factor in folds.items()},
    })

    fresh = nn.Module()
    fresh.detector_backbone = WindowedDinov2WithRegistersBackbone(config)
    reloaded, payload = load_stage2_checkpoint(str(checkpoint), fresh, "cpu")
    assert payload["stage"] == "stage2_dense_unrecovered"
    for block, layer in enumerate(reloaded.detector_backbone.encoder.layer):
        assert layer.attention.attention.qk_head_size == qk_widths[block]
        assert layer.attention.attention.value_head_size == v_widths[block]

    saved_state = dense.state_dict()
    reloaded_state = reloaded.state_dict()
    assert saved_state.keys() == reloaded_state.keys()
    assert all(torch.equal(saved_state[key], reloaded_state[key]) for key in saved_state)
