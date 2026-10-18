"""训练和推理共享的四 tier 图像侧路由组件。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from RLUpdate.catalog.models import TIER_COUNT
from RLUpdate.src.complexity import ComplexityOutput


@dataclass(frozen=True)
class RouterEncoding:
    embedding: Tensor
    logits: Tensor
    complexity_output: ComplexityOutput | None


@dataclass(frozen=True)
class TierRoutingOutput:
    tier: Tensor
    logits: Tensor
    log_prob: Tensor
    entropy: Tensor
    embedding: Tensor
    complexity_output: ComplexityOutput | None = None
    complexity_bypassed: Tensor | None = None


class _ImageStateEncoder(nn.Module):
    """只编码图像特征；设备和 Pair 元数据绝不进入 Actor。"""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        complexity_feature_dim: int,
        *,
        use_spatial_encoder: bool,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or hidden_dim < 1 or complexity_feature_dim < 0:
            raise ValueError("feature and hidden dimensions must be positive")
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.complexity_feature_dim = int(complexity_feature_dim)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))
        if use_spatial_encoder:
            spatial_channels = max(8, hidden_dim // 2)
            group_count = 8 if spatial_channels % 8 == 0 else 1
            self.spatial_encoder: nn.Module | None = nn.Sequential(
                nn.Conv2d(feature_dim, spatial_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(group_count, spatial_channels),
                nn.GELU(),
                nn.Conv2d(spatial_channels, spatial_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(group_count, spatial_channels),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.spatial_feature_dim = spatial_channels * 4
        else:
            self.spatial_encoder = None
            self.spatial_feature_dim = 0
        self.network = nn.Sequential(
            nn.Linear(feature_dim * 2 + self.spatial_feature_dim + complexity_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, features: Tensor, complexity_embedding: Tensor | None) -> Tensor:
        if features.dim() == 4:
            parts = [self.gap(features).flatten(1), self.gmp(features).flatten(1)]
            if self.spatial_encoder is not None:
                parts.append(self.spatial_encoder(features).flatten(1))
        elif features.dim() == 2:
            if features.shape[1] != self.feature_dim:
                raise ValueError(f"expected feature dim {self.feature_dim}, got {features.shape[1]}")
            parts = [features, features]
            if self.spatial_feature_dim:
                parts.append(torch.zeros((features.shape[0], self.spatial_feature_dim), dtype=features.dtype, device=features.device))
        else:
            raise ValueError(f"router features must be [B,C,H,W] or [B,C], got {tuple(features.shape)}")
        if self.complexity_feature_dim:
            if complexity_embedding is None:
                parts.append(torch.zeros((features.shape[0], self.complexity_feature_dim), dtype=features.dtype, device=features.device))
            else:
                if complexity_embedding.shape != (features.shape[0], self.complexity_feature_dim):
                    raise ValueError("complexity embedding must match router batch and configured width")
                parts.append(complexity_embedding.to(device=features.device, dtype=features.dtype))
        elif complexity_embedding is not None:
            raise ValueError("complexity embedding was supplied but no CCM is configured")
        return self.network(torch.cat(parts, dim=1))


def initialize_router_module(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=1.414)
        nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")


class TierRouter(nn.Module):
    """将检测器/CCM 特征映射为四个与设备无关的 tier logits。

    Router 输出抽象复杂度级别，不输出 Pair ID；具体 `(D,Q)` 必须由当前设备的
    ActionCatalog 在运行时解析，才能支持新设备免重训。
    """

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
        if complexity_bypass_threshold is not None and complexity_bypass_threshold < 0.0:
            raise ValueError("complexity_bypass_threshold must be nonnegative")
        source = str(complexity_input_source).strip().lower()
        if source not in {"flatten_token", "projector_p4"}:
            raise ValueError("complexity_input_source must be flatten_token or projector_p4")
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.complexity_module = complexity_module
        self.complexity_input_source = source
        self.complexity_bypass_threshold = complexity_bypass_threshold
        self.uses_complexity = complexity_module is not None
        complexity_dim = int(getattr(complexity_module, "embedding_dim")) if complexity_module is not None else 0
        if complexity_module is not None and complexity_dim < 1:
            raise ValueError("configured CCM must expose a positive embedding_dim")
        self.state_encoder = _ImageStateEncoder(
            feature_dim=self.feature_dim,
            hidden_dim=self.hidden_dim,
            complexity_feature_dim=complexity_dim,
            use_spatial_encoder=use_state_spatial_encoder,
        )
        self.actor = nn.Linear(self.hidden_dim, TIER_COUNT)
        # An injected CCM may be pre-trained, so initialization is intentionally
        # limited to the new state encoder and actor.
        self.state_encoder.apply(initialize_router_module)
        self.actor.apply(initialize_router_module)

    def _infer_complexity(
        self,
        features: Tensor,
        *,
        complexity_input: Tensor | None,
        complexity_spatial_shapes: Tensor | None,
        targets: list[dict[str, Any]] | None,
    ) -> ComplexityOutput | None:
        if self.complexity_module is None:
            return None
        source = features if complexity_input is None else complexity_input
        if source.dim() == 3:
            output = self.complexity_module(source, spatial_shapes=complexity_spatial_shapes, targets=targets)
        elif source.dim() == 4:
            output = self.complexity_module(source, targets=targets)
        else:
            raise ValueError("CCM input must be flattened [B,HW,C] or spatial [B,C,H,W] features")
        if not isinstance(output, ComplexityOutput):
            raise ValueError("configured CCM must return ComplexityOutput")
        return output

    def encode(
        self,
        features: Tensor,
        *,
        complexity_input: Tensor | None = None,
        complexity_spatial_shapes: Tensor | None = None,
        targets: list[dict[str, Any]] | None = None,
    ) -> RouterEncoding:
        complexity_output = self._infer_complexity(
            features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        embedding = self.state_encoder(
            features,
            complexity_output.embedding if complexity_output is not None else None,
        )
        return RouterEncoding(embedding=embedding, logits=self.actor(embedding), complexity_output=complexity_output)

    def forward(self, features: Tensor, **kwargs: Any) -> RouterEncoding:
        return self.encode(features, **kwargs)


class TierInferencePolicy(nn.Module):
    """推理专用策略，刻意不包含 Critic、PPO 或奖励状态。"""

    def __init__(self, router: TierRouter) -> None:
        super().__init__()
        self.router = router

    @staticmethod
    def _distribution(logits: Tensor, temperature: float) -> Categorical:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        return Categorical(logits=logits / float(temperature))

    def get_action(
        self,
        features: Tensor,
        *,
        deterministic: bool,
        temperature: float = 1.0,
        complexity_input: Tensor | None = None,
        complexity_spatial_shapes: Tensor | None = None,
        targets: list[dict[str, Any]] | None = None,
    ) -> TierRoutingOutput:
        """根据图像特征选择 tier；确定性模式使用 argmax 与可选复杂度提升。"""
        encoding = self.router(
            features,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        # Deployment/evaluation only consumes the deterministic tier and logits
        # (for the confidence fallback).  Constructing Categorical would add a
        # softmax plus log-probability/entropy kernels whose results are never
        # read on that path.  Keep the training/sampling path unchanged.
        if deterministic:
            selected = torch.argmax(encoding.logits, dim=-1)
            log_prob = torch.zeros_like(selected, dtype=encoding.logits.dtype)
            entropy = torch.zeros_like(selected, dtype=encoding.logits.dtype)
        else:
            distribution = self._distribution(encoding.logits, temperature)
            selected = distribution.sample()
            log_prob = distribution.log_prob(selected)
            entropy = distribution.entropy()
        bypassed = torch.zeros_like(selected, dtype=torch.bool)
        if (
            not self.training
            and self.router.complexity_bypass_threshold is not None
            and encoding.complexity_output is not None
        ):
            bypassed = encoding.complexity_output.score.detach().reshape(-1) < self.router.complexity_bypass_threshold
            selected = torch.where(bypassed, torch.zeros_like(selected), selected)
        return TierRoutingOutput(
            tier=selected,
            logits=encoding.logits,
            log_prob=log_prob,
            entropy=entropy,
            embedding=encoding.embedding,
            complexity_output=encoding.complexity_output,
            complexity_bypassed=bypassed,
        )


__all__ = ["RouterEncoding", "TierInferencePolicy", "TierRouter", "TierRoutingOutput", "initialize_router_module"]
