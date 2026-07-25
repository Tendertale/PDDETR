"""CCM ES-MoE block unit tests (YOLO-Master style routing)."""

from __future__ import annotations

import copy

import pytest
import torch

from RLUpdate.src.ccm_moe.block import CcmEsMoEBlock
from RLUpdate.src.ccm_moe.router import CcmUltraEfficientRouter


def _routed_forward_counts(block: CcmEsMoEBlock, x: torch.Tensor) -> list[int]:
    counts = [0] * block.num_experts
    hooks = [
        expert.register_forward_hook(lambda _module, _args, _output, index=index: counts.__setitem__(index, counts[index] + 1))
        for index, expert in enumerate(block.experts)
    ]
    try:
        _ = block(x)
    finally:
        for hook in hooks:
            hook.remove()
    return counts


def _dense_reference(block: CcmEsMoEBlock, x: torch.Tensor) -> torch.Tensor:
    route = block.router(x, top_k=block.top_k)
    mixed = x.new_zeros(x.shape)
    for expert_index, expert in enumerate(block.experts):
        slot_mask = route.topk_indices.eq(expert_index)
        weight = (route.topk_weights * slot_mask.to(route.topk_weights.dtype)).sum(dim=1)
        mixed = mixed + expert(x) * weight.reshape(-1, 1, 1, 1)
    if block.shared_expert is not None:
        mixed = mixed + block.shared_expert(x)
    return mixed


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


def test_top1_calls_only_selected_expert() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=1, use_shared_expert=True)
    block.eval()
    counts = _routed_forward_counts(block, torch.randn(1, 16, 6, 6))
    assert sum(count > 0 for count in counts) == 1


def test_top2_calls_at_most_two_experts_for_bs1() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=2, use_shared_expert=True)
    block.eval()
    counts = _routed_forward_counts(block, torch.randn(1, 16, 6, 6))
    assert sum(count > 0 for count in counts) == 2


def test_sparse_dispatch_matches_dense_reference() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=2, noise_std=0.0)
    block.eval()
    x = torch.randn(3, 16, 6, 6)
    with torch.no_grad():
        sparse = block(x)
        dense = _dense_reference(block, x)
    torch.testing.assert_close(sparse, dense)


def test_unselected_expert_has_no_forward() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=1, use_shared_expert=False)
    block.eval()
    counts = _routed_forward_counts(block, torch.randn(1, 16, 6, 6))
    assert counts.count(0) == 3


def test_sparse_dispatch_backward() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=2, noise_std=0.0)
    x = torch.randn(2, 16, 6, 6, requires_grad=True)
    block.train()
    output = block(x)
    loss = output.square().mean() + block.aux_loss
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    router_grads = [parameter.grad for parameter in block.router.parameters() if parameter.grad is not None]
    assert router_grads and all(torch.isfinite(gradient).all() for gradient in router_grads)
    selected = {index for row in block.routing_snapshot()["topk_indices"] for index in row}
    for index in selected:
        expert_grads = [parameter.grad for parameter in block.experts[index].parameters() if parameter.requires_grad]
        assert any(gradient is not None and torch.isfinite(gradient).all() for gradient in expert_grads)


def test_eval_routing_is_deterministic() -> None:
    block = CcmEsMoEBlock(channels=16, num_experts=4, top_k=2, noise_std=5.0)
    block.eval()
    x = torch.randn(2, 16, 6, 6)
    with torch.no_grad():
        _ = block(x)
        first = block.routing_snapshot()["topk_indices"]
        _ = block(x)
    assert block.routing_snapshot()["topk_indices"] == first
