from __future__ import annotations

import torch

from rfdetr.util.optim import build_rl_optimizer


class RLTrainer:
    """兼容旧测试的轻量 RLTrainer 入口。"""

    def __init__(
        self,
        *,
        model,
        agent: torch.nn.Module,
        dataloader,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
    ) -> None:
        self.model = model
        self.agent = agent
        self.dataloader = dataloader
        self.device = device
        self.optimizer = build_rl_optimizer(
            self.agent.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

