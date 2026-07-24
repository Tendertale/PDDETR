#!/usr/bin/env python3
"""Local smoke for Full/Light FFN (P0 micro profile + Fixed-Light + Dynamic Top-1).

Runs without pretrained weights or COCO. Exit 0 on success.

  uv run python scripts/smoke_full_light_ffn.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

# Ensure repo root on path when executed as a script.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from rfdetr.models.backbone.dinov2_with_windowed_attn import (  # noqa: E402
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from rfdetr.models.backbone.ffn_routing import (  # noqa: E402
    FullLightDynamicFFN,
    apply_dynamic_full_light_ffn,
    apply_fixed_light_ffn,
    default_last_n_layers,
    get_vit_encoder_layers,
    profile_backbone_ffn,
    suggest_candidate_layers,
)


def build_tiny_backbone(num_layers: int = 4) -> WindowedDinov2WithRegistersBackbone:
    """Tiny windowed DINOv2 backbone (no hub download)."""
    config = WindowedDinov2WithRegistersConfig(
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_register_tokens=0,
        mlp_ratio=4.0,
        hidden_act="gelu",
        use_swiglu_ffn=False,
        out_features=[f"stage{num_layers}"],
        out_indices=[num_layers],
        num_windows=1,
        window_block_indexes=list(range(num_layers)),
        apply_layernorm=True,
        reshape_hidden_states=True,
    )
    return WindowedDinov2WithRegistersBackbone(config)


def _forward_ok(model: torch.nn.Module, x: torch.Tensor) -> tuple[int, tuple[int, ...]]:
    out = model(x)
    # BackboneOutput or tuple
    if hasattr(out, "feature_maps"):
        fmap = out.feature_maps[0]
    else:
        fmap = out[0][0] if isinstance(out[0], (tuple, list)) else out[0]
    return len(out.feature_maps) if hasattr(out, "feature_maps") else 1, tuple(fmap.shape)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] device={device}")

    baseline = build_tiny_backbone(num_layers=4).to(device).eval()
    x = torch.randn(1, 3, 32, 32, device=device)

    n_maps, shape = _forward_ok(baseline, x)
    print(f"[smoke] baseline forward ok feature_maps={n_maps} shape={shape}")

    # --- P0 micro profile ---
    report = profile_backbone_ffn(baseline, x, warmup=2, runs=8, last_n_default=2)
    suggested = suggest_candidate_layers(report, top_k=2)
    default_s = default_last_n_layers(4, 2)
    # Smoke uses plan default last-2; P0 table still prints suggested layers for decisions.
    candidate = default_s
    print(f"[smoke] P0 default_last2={default_s} suggested_by_ms={suggested} using S={candidate}")
    print(f"[smoke] P0 report: {json.dumps(report.as_dict(), indent=2)}")

    # --- P0.5 Fixed-Light ---
    fixed = copy.deepcopy(baseline)
    replaced = apply_fixed_light_ffn(fixed, candidate, light_scale=0.5)
    n_maps_l, shape_l = _forward_ok(fixed, x)
    assert shape_l == shape, f"Fixed-Light shape mismatch {shape_l} vs {shape}"
    print(f"[smoke] Fixed-Light forward ok layers={replaced} shape={shape_l}")

    # Param count signal (not wall-clock proof on CPU micro models)
    def count_params(m: torch.nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    base_params = count_params(baseline)
    light_params = count_params(fixed)
    print(f"[smoke] params baseline={base_params} fixed_light={light_params} delta={light_params - base_params}")
    if light_params >= base_params:
        raise RuntimeError("Fixed-Light should reduce parameter count on replaced MLPs")

    # --- P1 Dynamic Top-1 sparse ---
    dynamic = copy.deepcopy(baseline)
    dyn_layers = apply_dynamic_full_light_ffn(dynamic, candidate, light_scale=0.5, router_noise_std=0.0)
    layers = get_vit_encoder_layers(dynamic)
    for idx in dyn_layers:
        mlp = layers[idx].mlp
        assert isinstance(mlp, FullLightDynamicFFN)
        mlp.reset_forward_counts()

    dynamic.eval()
    with torch.no_grad():
        _ = dynamic(x)

    for idx in dyn_layers:
        mlp = layers[idx].mlp
        assert isinstance(mlp, FullLightDynamicFFN)
        full_c, light_c = mlp.path_forward_counts()
        total = full_c + light_c
        print(f"[smoke] layer {idx} path counts full={full_c} light={light_c}")
        if total != 1:
            raise RuntimeError(
                f"Top-1 sparse failed at layer {idx}: expected exactly one path forward, got full={full_c} light={light_c}"
            )
        other = light_c if full_c == 1 else full_c
        if other != 0:
            raise RuntimeError(f"Non-selected path executed at layer {idx}")

    n_maps_d, shape_d = _forward_ok(dynamic, x)
    assert shape_d == shape, f"Dynamic shape mismatch {shape_d} vs {shape}"
    print(f"[smoke] Dynamic Top-1 forward ok layers={dyn_layers} shape={shape_d}")

    # Train-step smoke: one backward through dynamic paths
    dynamic.train()
    x_t = torch.randn(2, 3, 32, 32, device=device, requires_grad=False)
    out = dynamic(x_t)
    fmap = out.feature_maps[0]
    loss = fmap.float().pow(2).mean()
    loss.backward()
    grad_ok = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in dynamic.parameters()
        if p.requires_grad
    )
    if not grad_ok:
        raise RuntimeError("Dynamic FFN backward produced no gradients")
    print(f"[smoke] Dynamic train backward ok loss={float(loss.detach()):.6f}")

    print("[smoke] PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 — smoke must print failure clearly
        print(f"[smoke] FAIL: {exc}", file=sys.stderr)
        raise
