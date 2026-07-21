# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Inference-time RL policy module for decoder-depth routing."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


class InferenceRLAgent(nn.Module):
    """Policy/value network that selects a decoder layer budget.

    This module intentionally covers only inference/smoke-test routing. It does
    not implement PPO updates, preference building, or DPO training.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        action_dim: int = 6,
        sampling_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be > 0, got {feature_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {action_dim}")
        if sampling_temperature <= 0:
            raise ValueError(f"sampling_temperature must be > 0, got {sampling_temperature}")

        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.sampling_temperature = float(sampling_temperature)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))
        spatial_channels = max(8, hidden_dim // 2)
        group_count = 8 if spatial_channels >= 8 else 1
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(feature_dim, spatial_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=group_count, num_channels=spatial_channels),
            nn.GELU(),
            nn.Conv2d(spatial_channels, spatial_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=group_count, num_channels=spatial_channels),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.spatial_feature_dim = spatial_channels * 2 * 2
        fused_feature_dim = feature_dim * 2 + self.spatial_feature_dim
        self.encoder = nn.Sequential(
            nn.Linear(fused_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.actor_layer = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.414)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return policy logits and value estimate for feature tensor `x`."""
        if x.dim() == 4:
            pooled_mean = self.gap(x).flatten(1)
            pooled_max = self.gmp(x).flatten(1)
            spatial_feat = self.spatial_encoder(x).flatten(1)
            fused = torch.cat([pooled_mean, pooled_max, spatial_feat], dim=1)
        elif x.dim() == 2:
            if x.shape[1] != self.feature_dim:
                raise ValueError(f"Expected 2D features with dim={self.feature_dim}, got {tuple(x.shape)}")
            spatial_zeros = torch.zeros(
                (x.shape[0], self.spatial_feature_dim),
                dtype=x.dtype,
                device=x.device,
            )
            fused = torch.cat([x, x, spatial_zeros], dim=1)
        else:
            raise ValueError(f"Unsupported input shape for RL agent: {tuple(x.shape)}")

        encoded = self.encoder(fused)
        return self.actor_layer(encoded), self.critic(encoded)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        max_layers: int | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select decoder depth and return policy metadata."""
        logits, value = self(x)
        sampled_temperature = self.sampling_temperature if temperature is None else float(temperature)
        sampled_temperature = max(sampled_temperature, 1e-6)
        dist = Categorical(logits=logits / sampled_temperature)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()

        requested_num_layers = action + 1
        num_layers = requested_num_layers
        if max_layers is not None:
            if max_layers < 1:
                raise ValueError(f"max_layers must be >= 1, got {max_layers}")
            num_layers = num_layers.clamp(min=1, max=int(max_layers))

        action_dict = {
            "num_layers": num_layers,
            "requested_num_layers": requested_num_layers,
            "raw_action": action,
        }
        return action_dict, dist.log_prob(action), value, dist.entropy()
