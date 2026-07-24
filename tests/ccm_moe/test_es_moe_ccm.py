"""EsMoeLightConvCCM integration with ComplexityOutput contract."""

from __future__ import annotations

import copy

import torch

from RLUpdate.policy.ccm_factory import build_existing_ccm
from RLUpdate.src.LightCCM import build_light_ccm, infer_light_ccm_variant
from RLUpdate.src.ccm_moe import EsMoeLightConvCCM
from RLUpdate.src.complexity import ComplexityOutput


def _fake_targets(batch: int = 2) -> list[dict]:
    return [{"area": torch.tensor([100.0, 2000.0, 10000.0])} for _ in range(batch)]


def test_es_moe_ccm_spatial_and_token_inputs() -> None:
    ccm = EsMoeLightConvCCM(in_channels=32, hidden_channels=32, num_buckets=4, num_experts=4, top_k=2)
    spatial = torch.randn(2, 32, 8, 8)
    out = ccm(spatial, targets=_fake_targets(2))
    assert isinstance(out, ComplexityOutput)
    assert out.embedding.shape == (2, 4)
    assert out.score.shape == (2,)

    tokens = spatial.flatten(2).transpose(1, 2)  # [B, HW, C]
    shapes = torch.tensor([[8, 8]])
    out2 = ccm(tokens, spatial_shapes=shapes, targets=_fake_targets(2))
    assert out2.embedding.shape == (2, 4)


def test_es_moe_ccm_train_aux_includes_moe() -> None:
    ccm = EsMoeLightConvCCM(in_channels=16, hidden_channels=16, num_buckets=4, num_experts=4, top_k=1)
    ccm.train()
    out = ccm(torch.randn(2, 16, 6, 6), targets=_fake_targets(2))
    assert out.aux_loss is not None
    assert torch.isfinite(out.aux_loss)
    assert "moe_aux" in ccm.last_loss_breakdown or "ccm_mse" in ccm.last_loss_breakdown
    out.aux_loss.backward()


def test_es_moe_ccm_eval_no_aux_residue() -> None:
    ccm = EsMoeLightConvCCM(in_channels=16, hidden_channels=16, num_buckets=4)
    ccm.train()
    _ = ccm(torch.randn(1, 16, 4, 4), targets=_fake_targets(1))
    ccm.eval()
    out = ccm(torch.randn(1, 16, 4, 4), targets=None)
    assert out.aux_loss is None
    assert out.embedding.shape == (1, 4)


def test_factory_and_build_light_ccm() -> None:
    module = build_existing_ccm(
        feature_dim=64,
        variant="es_moe_light_conv",
        hidden_channels=32,
        use_ccm=True,
        num_experts=4,
        top_k=2,
    )
    assert isinstance(module, EsMoeLightConvCCM)
    alias = build_light_ccm(
        "es_moe",
        in_channels=64,
        hidden_channels=32,
        num_buckets=4,
        num_experts=3,
        top_k=1,
    )
    assert isinstance(alias, EsMoeLightConvCCM)
    assert alias.num_experts == 3


def test_infer_variant_from_state() -> None:
    ccm = EsMoeLightConvCCM(in_channels=16, hidden_channels=16, num_buckets=4)
    # Mimic RouterArtifact key prefix.
    state = {f"complexity_module.{k}": v for k, v in ccm.state_dict().items()}
    assert infer_light_ccm_variant(state) == "es_moe_light_conv"


def test_state_dict_roundtrip() -> None:
    ccm = EsMoeLightConvCCM(in_channels=16, hidden_channels=16, num_buckets=4, num_experts=4, top_k=2)
    other = EsMoeLightConvCCM(in_channels=16, hidden_channels=16, num_buckets=4, num_experts=4, top_k=2)
    other.load_state_dict(copy.deepcopy(ccm.state_dict()))
    x = torch.randn(1, 16, 5, 5)
    ccm.eval()
    other.eval()
    with torch.no_grad():
        a = ccm(x).embedding
        b = other(x).embedding
    assert torch.allclose(a, b, atol=1e-5)
