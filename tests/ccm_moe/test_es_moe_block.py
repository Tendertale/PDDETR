"""CCM ES-MoE block unit tests (YOLO-Master style routing)."""

from __future__ import annotations

import copy

import pytest
import torch

from RLUpdate.src.ccm_moe.block import CcmEsMoEBlock
from RLUpdate.src.ccm_moe.router import CcmUltraEfficientRouter


def test_router_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        CcmUltraEfficientRouter(in_channels=16, num_experts=4, top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        CcmUltraEfficientRouter(in_channels=16, num_experts=4, top_k=5)


def test_block_shape_and_topk() -> None:
    block = CcmEsMoEBlock(channels=32, num_experts=4, top_k=2)
    x = torch.randn(3, 32, 12, 10)
    out = block(x)
    assert out.shape == x.shape
    snapshot = block.routing_snapshot()
    assert "topk_indices" in snapshot
    assert len(snapshot["topk_indices"]) == 3
    assert len(snapshot["topk_indices"][0]) == 2


def test_block_train_aux_and_eval_clear() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=1, balance_loss_coeff=0.05)
    x = torch.randn(2, 16, 8, 8)

    block.train()
    _ = block(x)
    assert block.aux_loss is not None
    assert torch.isfinite(block.aux_loss)
    assert block.aux_loss.requires_grad

    block.eval()
    _ = block(x)
    assert block.aux_loss is None


def test_block_gradient_reaches_router() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=2)
    x = torch.randn(2, 16, 6, 6, requires_grad=True)
    block.train()
    out = block(x)
    loss = out.mean() + (block.aux_loss if block.aux_loss is not None else 0.0)
    loss.backward()
    router_grads = [p.grad for p in block.router.parameters() if p.grad is not None]
    assert router_grads, "router must receive gradients"
    assert any(g.abs().sum() > 0 for g in router_grads)


def test_block_state_dict_roundtrip() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=3, top_k=1)
    clone = CcmEsMoEBlock(channels=16, num_experts=3, top_k=1)
    state = copy.deepcopy(block.state_dict())
    clone.load_state_dict(state)
    x = torch.randn(1, 16, 4, 4)
    block.eval()
    clone.eval()
    with torch.no_grad():
        assert torch.allclose(block(x), clone(x), atol=1e-5)
