#!/usr/bin/env python3
"""Local behavioral smoke for true sparse CCM ES-MoE dispatch.

Runs without training data and checks sparse execution, dense-equivalent values,
and finite gradients.  It is a mechanism check, not an AP or latency result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from RLUpdate.src.ccm_moe.block import CcmEsMoEBlock  # noqa: E402


def dense_reference(block: CcmEsMoEBlock, x: torch.Tensor) -> torch.Tensor:
    route = block.router(x, top_k=block.top_k)
    mixed = x.new_zeros(x.shape)
    for expert_index, expert in enumerate(block.experts):
        slot_mask = route.topk_indices.eq(expert_index)
        weights = (route.topk_weights * slot_mask.to(route.topk_weights.dtype)).sum(dim=1)
        mixed = mixed + expert(x) * weights.reshape(-1, 1, 1, 1)
    if block.shared_expert is not None:
        mixed = mixed + block.shared_expert(x)
    return mixed


def counted_forward(block: CcmEsMoEBlock, x: torch.Tensor) -> tuple[torch.Tensor, list[int], int]:
    routed_counts = [0] * block.num_experts
    shared_count = [0]
    hooks = [
        expert.register_forward_hook(
            lambda _module, _args, _output, index=index: routed_counts.__setitem__(index, routed_counts[index] + 1)
        )
        for index, expert in enumerate(block.experts)
    ]
    if block.shared_expert is not None:
        hooks.append(
            block.shared_expert.register_forward_hook(
                lambda _module, _args, _output: shared_count.__setitem__(0, shared_count[0] + 1)
            )
        )

    def cleanup() -> None:
        for hook in hooks:
            hook.remove()

    try:
        output = block(x)
    finally:
        cleanup()
    return output, routed_counts, shared_count[0]


def run_case(batch_size: int, top_k: int, shared: bool) -> None:
    torch.manual_seed(1000 + batch_size * 10 + top_k + int(shared))
    block = CcmEsMoEBlock(
        channels=16,
        num_experts=4,
        top_k=top_k,
        noise_std=0.0,
        use_shared_expert=shared,
    ).eval()
    x = torch.randn(batch_size, 16, 6, 6)
    with torch.no_grad():
        output, counts, shared_count = counted_forward(block, x)
        reference = dense_reference(block, x)
    error = float((output - reference).abs().max())
    if not torch.isfinite(output).all() or error > 1e-5:
        raise RuntimeError(f"sparse output failed finite/reference check: max_abs_error={error}")
    selected = block.routing_snapshot()["topk_indices"]
    expected_selected = len({index for row in selected for index in row})
    if sum(count > 0 for count in counts) != expected_selected:
        raise RuntimeError(f"routed call count {counts} differs from selected experts {selected}")
    if batch_size == 1 and sum(count > 0 for count in counts) != top_k:
        raise RuntimeError(f"bs=1 top-{top_k} executed {counts}, expected exactly {top_k} routed experts")
    if shared_count != int(shared):
        raise RuntimeError(f"shared expert calls={shared_count}, expected {int(shared)}")

    block.train()
    train_x = x.detach().clone().requires_grad_(True)
    train_output = block(train_x)
    loss = train_output.square().mean() + block.aux_loss
    if not torch.isfinite(train_output).all() or not torch.isfinite(loss):
        raise RuntimeError("training output or loss contains NaN/Inf")
    loss.backward()
    router_grads = [parameter.grad for parameter in block.router.parameters() if parameter.grad is not None]
    if train_x.grad is None or not torch.isfinite(train_x.grad).all():
        raise RuntimeError("backward did not produce finite input gradients")
    if (
        not router_grads
        or not all(torch.isfinite(gradient).all() for gradient in router_grads)
        or not any(gradient.abs().sum() > 0 for gradient in router_grads)
    ):
        raise RuntimeError("backward did not produce finite input and router gradients")
    train_selected = {
        index for row in block.routing_snapshot()["topk_indices"] for index in row
    }
    for expert_index in train_selected:
        expert_grads = [
            parameter.grad
            for parameter in block.experts[expert_index].parameters()
            if parameter.grad is not None
        ]
        if (
            not expert_grads
            or not all(torch.isfinite(gradient).all() for gradient in expert_grads)
            or not any(gradient.abs().sum() > 0 for gradient in expert_grads)
        ):
            raise RuntimeError(
                f"selected expert {expert_index} did not receive finite non-zero gradients"
            )
    print(
        f"[ccm-smoke] bs={batch_size} top_k={top_k} shared={shared} "
        f"selected={selected} routed_counts={counts} shared_count={shared_count} "
        f"shape={tuple(output.shape)} max_abs_error={error:.3e} "
        f"router_grad=ok selected_expert_grad=ok"
    )


def main() -> int:
    for batch_size, top_k, shared in ((1, 1, True), (1, 2, True), (3, 1, False), (3, 2, False)):
        run_case(batch_size, top_k, shared)
    print("[ccm-smoke] PASS (mechanism only; does not establish AP or wall-clock gains)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"[ccm-smoke] FAIL: {exc}", file=sys.stderr)
        raise
