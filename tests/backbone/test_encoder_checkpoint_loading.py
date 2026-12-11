import copy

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
