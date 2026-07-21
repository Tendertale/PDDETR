# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Optimizer helpers for RF-DETR training workflows."""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

import torch
from torch.optim import Optimizer


class Adan(Optimizer):
    """Adan optimizer.

    This implementation is tailored for RF-DETR RL fine-tuning, where PPO updates
    benefit from faster adaptation than Adam-style first/second moment tracking.

    Args:
        params: Parameters to optimize.
        lr: Learning rate.
        betas: Exponential decay factors for gradient, gradient difference, and
            squared update statistics.
        eps: Numerical stability term added to the denominator.
        weight_decay: Decoupled weight decay.
        no_prox: If True, use decoupled weight decay; otherwise apply proximal
            weight decay after the update.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float, float] = (0.98, 0.92, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        no_prox: bool = True,
    ) -> None:
        if lr <= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps <= 0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if len(betas) != 3:
            raise ValueError(f"betas must contain exactly 3 values, got {len(betas)}")
        for idx, beta in enumerate(betas, start=1):
            if beta < 0 or beta >= 1:
                raise ValueError(f"Invalid beta parameter at index {idx}: {beta}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "no_prox": no_prox,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        """Perform one optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2, beta3 = group["betas"]
            lr = float(group["lr"])
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            no_prox = bool(group["no_prox"])

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("Adan does not support sparse gradients.")

                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_diff"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                    state["prev_grad"] = torch.zeros_like(param)

                exp_avg = state["exp_avg"]
                exp_avg_diff = state["exp_avg_diff"]
                exp_avg_sq = state["exp_avg_sq"]
                prev_grad = state["prev_grad"]

                state["step"] += 1
                step = int(state["step"])

                if step == 1:
                    grad_diff = torch.zeros_like(grad)
                else:
                    grad_diff = grad - prev_grad

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_diff.mul_(beta2).add_(grad_diff, alpha=1.0 - beta2)

                update = grad + (1.0 - beta2) * grad_diff
                exp_avg_sq.mul_(beta3).addcmul_(update, update, value=1.0 - beta3)

                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step
                bias_correction3 = 1.0 - beta3**step

                denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction3)
                denom.add_(eps)

                update_direction = exp_avg / bias_correction1
                if step > 1:
                    update_direction = update_direction + ((1.0 - beta2) * exp_avg_diff / bias_correction2)

                if weight_decay != 0 and no_prox:
                    param.mul_(1.0 - lr * weight_decay)

                param.addcdiv_(update_direction, denom, value=-lr)

                if weight_decay != 0 and not no_prox:
                    param.div_(1.0 + lr * weight_decay)

                prev_grad.copy_(grad)

        return loss


def build_rl_optimizer(
    params: Iterable[torch.nn.Parameter],
    lr: float,
    weight_decay: float = 0.0,
    betas: Sequence[float] = (0.98, 0.92, 0.99),
    eps: float = 1e-8,
) -> Adan:
    """Build the default PPO optimizer used by RL fine-tuning code paths."""
    return Adan(
        params=params,
        lr=lr,
        betas=(float(betas[0]), float(betas[1]), float(betas[2])),
        eps=eps,
        weight_decay=weight_decay,
        no_prox=True,
    )
