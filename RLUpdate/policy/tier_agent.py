"""由可复用 TierRouter 与训练期 Critic 组成的 PPO Agent。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from RLUpdate.catalog.models import TIER_COUNT
from RLUpdate.src.complexity import ComplexityOutput

from .catalog_context import CATALOG_CONTEXT_DIM, expand_catalog_context
from .router import RouterEncoding, TierRouter, initialize_router_module


@dataclass(frozen=True)
class TierPolicyOutput:
    tier: Tensor
    logits: Tensor
    log_prob: Tensor
    entropy: Tensor
    value: Tensor
    embedding: Tensor
    complexity_output: ComplexityOutput | None = None
    complexity_bypassed: Tensor | None = None


class TierCritic(nn.Module):
    """训练期价值头；Catalog 上下文不能进入 Router Actor。"""

    def __init__(self, image_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.image_dim = int(image_dim)
        self.network = nn.Sequential(
            nn.Linear(self.image_dim + CATALOG_CONTEXT_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(initialize_router_module)

    def forward(self, image_embedding: Tensor, catalog_context: Tensor) -> Tensor:
        if image_embedding.dim() != 2 or image_embedding.shape[1] != self.image_dim:
            raise ValueError(f"image embedding must be [B,{self.image_dim}], got {tuple(image_embedding.shape)}")
        if catalog_context.shape != (image_embedding.shape[0], CATALOG_CONTEXT_DIM):
            raise ValueError(f"catalog context width must be {CATALOG_CONTEXT_DIM}, got {tuple(catalog_context.shape)}")
        return self.network(
            torch.cat(
                (image_embedding, catalog_context.to(dtype=image_embedding.dtype, device=image_embedding.device)),
                dim=-1,
            )
        )


class TierPPOAgent(nn.Module):
    """组合图像侧 Router 与可读取 Catalog 上下文的训练期 Critic。"""

    def __init__(
        self,
        *,
        feature_dim: int,
        hidden_dim: int,
        complexity_module: nn.Module | None = None,
        complexity_bypass_threshold: float | None = None,
        complexity_input_source: str = "flatten_token",
        use_state_spatial_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.router = TierRouter(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            complexity_module=complexity_module,
            complexity_bypass_threshold=complexity_bypass_threshold,
            complexity_input_source=complexity_input_source,
            use_state_spatial_encoder=use_state_spatial_encoder,
        )
        self.critic = TierCritic(image_dim=self.router.hidden_dim, hidden_dim=hidden_dim)

    @staticmethod
    def _distribution(logits: Tensor, temperature: float) -> Categorical:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        return Categorical(logits=logits / float(temperature))

    def _policy_output(
        self,
        encoding: RouterEncoding,
        catalog_context: Tensor,
        tier: Tensor,
        *,
        temperature: float,
        allow_bypass: bool,
    ) -> TierPolicyOutput:
        context = expand_catalog_context(catalog_context, encoding.embedding.shape[0])
        distribution = self._distribution(encoding.logits, temperature)
        bypassed = torch.zeros_like(tier, dtype=torch.bool)
        if (
            allow_bypass
            and self.router.complexity_bypass_threshold is not None
            and encoding.complexity_output is not None
        ):
            bypassed = encoding.complexity_output.score.detach().reshape(-1) < self.router.complexity_bypass_threshold
            tier = torch.where(bypassed, torch.zeros_like(tier), tier)
        return TierPolicyOutput(
            tier=tier,
            logits=encoding.logits,
            log_prob=distribution.log_prob(tier),
            entropy=distribution.entropy(),
            value=self.critic(encoding.embedding, context).squeeze(-1),
            embedding=encoding.embedding,
            complexity_output=encoding.complexity_output,
            complexity_bypassed=bypassed,
        )

    def get_action(
        self,
        features: Tensor,
        *,
        catalog_context: Tensor,
        deterministic: bool,
        temperature: float = 1.0,
        complexity_input: Tensor | None = None,
        complexity_spatial_shapes: Tensor | None = None,
        targets: list[dict[str, Any]] | None = None,
    ) -> TierPolicyOutput:
        """训练 rollout 或确定性诊断时选择 tier 并预测价值。"""
        encoding = self.router(
            features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        distribution = self._distribution(encoding.logits, temperature)
        selected = torch.argmax(encoding.logits, dim=-1) if deterministic else distribution.sample()
        return self._policy_output(
            encoding,
            catalog_context,
            selected,
            temperature=temperature,
            allow_bypass=not self.training,
        )

    def evaluate_actions(
        self,
        features: Tensor,
        raw_tiers: Tensor,
        *,
        catalog_context: Tensor,
        temperature: float = 1.0,
        complexity_input: Tensor | None = None,
        complexity_spatial_shapes: Tensor | None = None,
        targets: list[dict[str, Any]] | None = None,
    ) -> TierPolicyOutput:
        """PPO 更新时重算已采样 tier 的 log-prob、熵与价值。"""
        encoding = self.router(
            features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        raw_tiers = raw_tiers.to(device=encoding.logits.device, dtype=torch.long).reshape(-1)
        if raw_tiers.shape[0] != encoding.logits.shape[0]:
            raise ValueError("raw_tiers must have one value per router input")
        if torch.any(raw_tiers < 0) or torch.any(raw_tiers >= self.router.actor.out_features):
            raise ValueError("raw_tiers must be valid four-tier indices")
        return self._policy_output(
            encoding,
            catalog_context,
            raw_tiers,
            temperature=temperature,
            allow_bypass=False,
        )


__all__ = ["RouterEncoding", "TIER_COUNT", "TierCritic", "TierPPOAgent", "TierPolicyOutput", "TierRouter"]
