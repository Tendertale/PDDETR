# ------------------------------------------------------------------------

# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]

"""Independent PPO policy modules for VibeRDP dynamic execution."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical

from RLUpdate.src.action_spaces import DecoderDepthActionSpace
from RLUpdate.src.complexity import (
    ComplexityOutput,
    CountingComplexityModule,
)


class _StateEncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        complexity_feature_dim: int = 0,
        use_spatial_encoder: bool = False,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be > 0, got {feature_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if complexity_feature_dim < 0:
            raise ValueError(f"complexity_feature_dim must be >= 0, got {complexity_feature_dim}")
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.complexity_feature_dim = int(complexity_feature_dim)
        self.use_spatial_encoder = bool(use_spatial_encoder)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))
        if self.use_spatial_encoder:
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
        else:
            self.spatial_encoder = None
            self.spatial_feature_dim = 0
        fused_feature_dim = feature_dim * 2 + self.spatial_feature_dim + self.complexity_feature_dim
        self.encoder = nn.Sequential(
            nn.Linear(fused_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def _prepare_complexity_features(self, x: torch.Tensor, complexity_features: torch.Tensor | None) -> torch.Tensor:
        if self.complexity_feature_dim == 0:
            if complexity_features is not None:
                raise ValueError("complexity_features were provided but complexity_feature_dim is 0")
            return torch.empty((x.shape[0], 0), dtype=x.dtype, device=x.device)
        if complexity_features is None:
            return torch.zeros((x.shape[0], self.complexity_feature_dim), dtype=x.dtype, device=x.device)
        if complexity_features.dim() != 2:
            raise ValueError(f"complexity_features must be [B,D], got {tuple(complexity_features.shape)}")
        if complexity_features.shape[0] != x.shape[0]:
            raise ValueError(
                f"complexity_features batch size must be {x.shape[0]}, got {complexity_features.shape[0]}"
            )
        if complexity_features.shape[1] != self.complexity_feature_dim:
            raise ValueError(
                f"complexity_features dim must be {self.complexity_feature_dim}, got {complexity_features.shape[1]}"
            )
        return complexity_features.to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor, complexity_features: torch.Tensor | None = None) -> torch.Tensor:
        if x.dim() == 4:
            pooled_mean = self.gap(x).flatten(1)
            pooled_max = self.gmp(x).flatten(1)
            fused_parts = [pooled_mean, pooled_max]
            if self.spatial_encoder is not None:
                fused_parts.append(self.spatial_encoder(x).flatten(1))
            fused = torch.cat(fused_parts, dim=1)
        elif x.dim() == 2:
            if x.shape[1] != self.feature_dim:
                raise ValueError(f"Expected 2D features with dim={self.feature_dim}, got {tuple(x.shape)}")
            fused_parts = [x, x]
            if self.spatial_feature_dim > 0:
                spatial_zeros = torch.zeros((x.shape[0], self.spatial_feature_dim), dtype=x.dtype, device=x.device)
                fused_parts.append(spatial_zeros)
            fused = torch.cat(fused_parts, dim=1)
        else:
            raise ValueError(f"Unsupported PPO policy input shape: {tuple(x.shape)}")
        complexity = self._prepare_complexity_features(x, complexity_features)
        fused = torch.cat([fused, complexity], dim=1)
        return self.encoder(fused)


class _IndependentCategoricalPPOAgent(nn.Module):
    action_key: str
    requested_key: str
    raw_action_key: str

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        action_values: tuple[int, ...],
        complexity_feature_dim: int = 0,
        use_state_spatial_encoder: bool = False,
    ) -> None:
        super().__init__()
        if not action_values:
            raise ValueError("action_values must not be empty")
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.complexity_feature_dim = int(complexity_feature_dim)
        self.use_state_spatial_encoder = bool(use_state_spatial_encoder)
        self.action_values = tuple(int(value) for value in action_values)
        self.state_encoder = _StateEncoder(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            complexity_feature_dim=complexity_feature_dim,
            use_spatial_encoder=self.use_state_spatial_encoder,
        )
        self.actor = nn.Linear(hidden_dim, len(self.action_values))
        self.critic = nn.Linear(hidden_dim, 1)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.414)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    @property
    def action_dim(self) -> int:
        return len(self.action_values)

    def forward(
        self,
        x: torch.Tensor,
        complexity_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.state_encoder(x, complexity_features=complexity_features)
        return self.actor(encoded), self.critic(encoded)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        complexity_features: torch.Tensor | None = None,
        **_: Any,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        logits, value = self(x, complexity_features=complexity_features)
        dist = Categorical(logits=logits / float(temperature))
        raw_action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        values = torch.tensor(self.action_values, dtype=torch.long, device=raw_action.device)
        selected = values[raw_action]
        action = {
            self.action_key: selected,
            self.requested_key: selected,
            self.raw_action_key: raw_action,
        }
        return action, dist.log_prob(raw_action), value, dist.entropy()

    def evaluate_actions(
        self,
        x: torch.Tensor,
        raw_actions: torch.Tensor,
        temperature: float = 1.0,
        complexity_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        logits, value = self(x, complexity_features=complexity_features)
        dist = Categorical(logits=logits / float(temperature))
        raw_actions = raw_actions.to(device=logits.device, dtype=torch.long)
        return dist.log_prob(raw_actions), value, dist.entropy()


class IndependentDepthPPOAgent(_IndependentCategoricalPPOAgent):
    action_key = "num_layers"
    requested_key = "requested_num_layers"
    raw_action_key = "raw_depth_action"

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        action_space: DecoderDepthActionSpace,
        complexity_module: CountingComplexityModule | None = None,
        complexity_feature_dim: int = 0,
        complexity_bypass_threshold: float | None = None,
        complexity_input_source: str = "flatten_token",
        use_state_spatial_encoder: bool = False,
    ) -> None:
        self.action_space = action_space
        if complexity_module is not None:
            inferred_feature_dim = int(complexity_module.embedding_dim)
            if complexity_feature_dim not in (0, inferred_feature_dim):
                raise ValueError(
                    "complexity_feature_dim must match CCM embedding_dim when a "
                    f"complexity module is provided, got {complexity_feature_dim} and {inferred_feature_dim}"
                )
            complexity_feature_dim = inferred_feature_dim
        super().__init__(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            action_values=action_space.candidates,
            complexity_feature_dim=complexity_feature_dim,
            use_state_spatial_encoder=use_state_spatial_encoder,
        )
        self.complexity_module = complexity_module
        self.complexity_bypass_threshold = complexity_bypass_threshold
        normalized_input_source = str(complexity_input_source).strip().lower()
        if normalized_input_source not in {"flatten_token", "projector_p4"}:
            raise ValueError(
                "complexity_input_source must be 'flatten_token' or 'projector_p4', "
                f"got {complexity_input_source!r}"
            )
        # 记录 CCM 输入来源，供 detector forward / evaluate / checkpoint 恢复时统一使用。
        self.complexity_input_source = normalized_input_source
        self.uses_complexity = self.complexity_module is not None

    def infer_complexity(self, x: torch.Tensor) -> ComplexityOutput | None:
        """根据 detector feature 预测样本复杂度。"""
        if self.complexity_module is None:
            return None
        return self.infer_complexity_from_input(x)

    def infer_complexity_from_input(
        self,
        x: torch.Tensor,
        *,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput | None:
        """按 CCM 的输入约定从 feature 或 memory 预测复杂度。

        targets 可选: 传入 COCO GT 时 CCM v2 计算 aux_regression_loss.
        """
        if self.complexity_module is None:
            return None
        source = x if complexity_input is None else complexity_input
        if source.dim() not in (3, 4):
            raise ValueError(
                "Complexity-conditioned depth PPO expects spatial detector features with "
                f"rank 3 or 4, got shape {tuple(source.shape)}"
            )
        if source.dim() == 3:
            return self.complexity_module(source, spatial_shapes=complexity_spatial_shapes, targets=targets)
        return self.complexity_module(source, targets=targets)

    def _score_to_complexity_bucket(self, score: torch.Tensor) -> torch.Tensor | None:
        if self.complexity_module is None:
            return None
        num_buckets = int(getattr(self.complexity_module, "num_buckets", 0))
        if num_buckets <= 0:
            return None
        score = score.detach().reshape(-1)
        normalized = score.sigmoid().clamp(0.0, 1.0 - torch.finfo(score.dtype).eps)
        buckets = torch.clamp((normalized * num_buckets).to(dtype=torch.long), min=0, max=num_buckets - 1)
        return buckets

    def _resolve_complexity_features(
        self,
        x: torch.Tensor,
        complexity_features: torch.Tensor | None = None,
        *,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> tuple[torch.Tensor | None, ComplexityOutput | None]:
        if complexity_features is not None:
            return complexity_features, None
        complexity_output = self.infer_complexity_from_input(
            x,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        if complexity_output is None:
            return None, None
        return complexity_output.embedding, complexity_output

    def forward(
        self,
        x: torch.Tensor,
        complexity_features: torch.Tensor | None = None,
        *,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        complexity_features, _ = self._resolve_complexity_features(
            x,
            complexity_features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        return super().forward(x, complexity_features=complexity_features)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        complexity_features: torch.Tensor | None = None,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        complexity_features, complexity_output = self._resolve_complexity_features(
            x,
            complexity_features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        # ── Complexity bypass (inference only) ──
        # 低复杂度图像跳过 Actor, 直接选 min depth, 节省 StateEncoder ~1-2%.
        # 训练时始终走完整 controller (bypass 仅 eval mode 生效).
        if (
            not self.training
            and self.complexity_bypass_threshold is not None
            and complexity_output is not None
        ):
            score = complexity_output.score.detach()
            if score.numel() == 1 and float(score.item()) < self.complexity_bypass_threshold:
                device = score.device
                min_idx = 0
                selected = torch.tensor([self.action_values[min_idx]], device=device, dtype=torch.long)
                action = {
                    self.action_key: selected,
                    self.requested_key: selected,
                    self.raw_action_key: torch.tensor([min_idx], device=device, dtype=torch.long),
                    "complexity_score": score,
                }
                bucket = self._score_to_complexity_bucket(score)
                if bucket is not None:
                    action["complexity_bucket"] = bucket.to(device=device)
                return (
                    action,
                    torch.zeros(1, device=device),
                    torch.zeros(1, device=device),
                    torch.zeros(1, device=device),
                )
        # ── Normal path: StateEncoder + Actor ──
        action, log_prob, value, entropy = super().get_action(
            x,
            deterministic=deterministic,
            temperature=temperature,
            complexity_features=complexity_features,
            **kwargs,
        )
        if complexity_output is not None:
            action["complexity_score"] = complexity_output.score.detach()
            bucket = self._score_to_complexity_bucket(complexity_output.score)
            if bucket is not None:
                action["complexity_bucket"] = bucket.to(device=action["complexity_score"].device)
            if complexity_output.aux_loss is not None:
                action["complexity_aux_loss"] = complexity_output.aux_loss
        return action, log_prob, value, entropy

    def evaluate_actions(
        self,
        x: torch.Tensor,
        raw_actions: torch.Tensor,
        temperature: float = 1.0,
        complexity_features: torch.Tensor | None = None,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        complexity_features, _ = self._resolve_complexity_features(
            x,
            complexity_features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        return super().evaluate_actions(
            x,
            raw_actions,
            temperature=temperature,
            complexity_features=complexity_features,
        )


class IndependentRLController(nn.Module):
    """Inference wrapper for depth policy plus query selector/policy."""

    sampling_temperature = 1.0

    def __init__(
        self,
        depth_agent: IndependentDepthPPOAgent | None,
        query_agent: nn.Module | None,
        *,
        complexity_query_budgets: tuple[int, ...] | None = None,
        fixed_query_budget: int | None = None,
    ):
        super().__init__()
        if depth_agent is None and query_agent is None:
            raise ValueError("At least one independent PPO agent must be provided")
        self.depth_agent = depth_agent
        self.query_agent = query_agent
        self.complexity_query_budgets = (
            tuple(int(value) for value in complexity_query_budgets)
            if complexity_query_budgets is not None
            else None
        )
        self.fixed_query_budget = (
            int(fixed_query_budget) if fixed_query_budget is not None else None
        )
        self.complexity_input_source = (
            str(depth_agent.complexity_input_source)
            if depth_agent is not None and hasattr(depth_agent, "complexity_input_source")
            else "flatten_token"
        )
        self.uses_complexity = (
            depth_agent is not None
            and bool(getattr(depth_agent, "uses_complexity", False))
        )

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        max_layers: int | None = None,
        temperature: float | None = None,
        complexity_features: torch.Tensor | None = None,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        sampled_temperature = self.sampling_temperature if temperature is None else float(temperature)
        action: dict[str, torch.Tensor] = {}
        log_prob: dict[str, torch.Tensor] = {}
        value: dict[str, torch.Tensor] = {}
        entropy: dict[str, torch.Tensor] = {}
        complexity_output = None
        if self.depth_agent is not None:
            depth_action, depth_log_prob, depth_value, depth_entropy = self.depth_agent.get_action(
                x,
                deterministic=deterministic,
                temperature=sampled_temperature,
                complexity_features=complexity_features,
                complexity_input=complexity_input,
                complexity_spatial_shapes=complexity_spatial_shapes,
                targets=targets,
            )
            if max_layers is not None:
                depth_action["num_layers"] = depth_action["num_layers"].clamp(min=1, max=int(max_layers))
            if "complexity_score" in depth_action:
                complexity_output = depth_action
            action.update(depth_action)
            log_prob["depth"] = depth_log_prob
            value["depth"] = depth_value
            entropy["depth"] = depth_entropy
        if self.fixed_query_budget is not None:
            batch_size = x.shape[0]
            budget = int(self.fixed_query_budget)
            selected_queries = torch.full((batch_size,), budget, device=x.device, dtype=torch.long)
            action["num_queries"] = selected_queries
            action["requested_num_queries"] = selected_queries
            action["raw_query_action"] = torch.zeros(batch_size, device=x.device, dtype=torch.long)
            zero_query = torch.zeros(batch_size, device=x.device, dtype=depth_log_prob.dtype)
            log_prob["query"] = zero_query
            value["query"] = zero_query.unsqueeze(-1)
            entropy["query"] = zero_query
        elif self.query_agent is None and self.complexity_query_budgets is not None:
            if "complexity_bucket" not in action:
                raise ValueError(
                    "complexity_query_budgets requires depth_agent to expose complexity_bucket"
                )
            complexity_bucket = action["complexity_bucket"].reshape(-1).to(device=x.device, dtype=torch.long)
            if complexity_bucket.numel() == 0:
                raise ValueError("complexity_bucket must not be empty")
            budget_values = torch.tensor(self.complexity_query_budgets, device=x.device, dtype=torch.long)
            if int(complexity_bucket.max().item()) >= int(budget_values.numel()):
                raise ValueError(
                    "complexity_bucket index is out of range for complexity_query_budgets: "
                    f"{complexity_bucket.tolist()} vs {list(self.complexity_query_budgets)}"
                )
            selected_queries = budget_values[complexity_bucket]
            action["num_queries"] = selected_queries
            action["requested_num_queries"] = selected_queries
            action["raw_query_action"] = complexity_bucket
            zero_query = torch.zeros(selected_queries.shape[0], device=x.device, dtype=depth_log_prob.dtype)
            log_prob["query"] = zero_query
            value["query"] = zero_query.unsqueeze(-1)
            entropy["query"] = zero_query
        elif self.query_agent is not None:
            query_action, query_log_prob, query_value, query_entropy = self.query_agent.get_action(
                x,
                deterministic=deterministic,
                temperature=sampled_temperature,
                complexity_features=complexity_features,
            )
            action.update(query_action)
            log_prob["query"] = query_log_prob
            value["query"] = query_value
            entropy["query"] = query_entropy
        # [历史代码] depth-only 模式如果显式提供 complexity_query_budgets，
        # 则按 CCM bucket 做 query budget 映射；否则保持 detector 默认值。
        return action, log_prob, value, entropy
