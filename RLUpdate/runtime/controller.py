"""将设备无关 tier 解析为当前 Catalog 中一个固定 Pair 的运行时控制器。"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from RLUpdate.catalog.models import ActionCatalog, ObjectiveRoute, TIER_COUNT
from RLUpdate.policy.catalog_context import build_catalog_context


class TierPairController(nn.Module):
    """解析一个 tier，而不把 Pair 选择暴露给 Actor。"""

    sampling_temperature = 1.0

    def __init__(
        self,
        *,
        agent: nn.Module,
        catalog: ActionCatalog,
        route: ObjectiveRoute | str,
        margin_threshold: float = 0.15,
    ) -> None:
        super().__init__()
        if margin_threshold < 0.0:
            raise ValueError("margin_threshold must be nonnegative")
        self.agent = agent
        self.margin_threshold = float(margin_threshold)
        self.set_active_catalog(catalog, route)
        router = getattr(agent, "router", None)
        if router is None:
            raise ValueError("tier controller requires a policy object exposing router")
        self.complexity_input_source = router.complexity_input_source
        self.uses_complexity = router.uses_complexity

    @property
    def catalog(self) -> ActionCatalog:
        return self._catalog

    @property
    def route(self) -> ObjectiveRoute:
        return self._route

    def set_active_catalog(
        self,
        catalog: ActionCatalog,
        route: ObjectiveRoute | str,
    ) -> None:
        """在训练跨设备 Catalog 时切换解析表，不修改 Router 权重。"""
        try:
            normalized_route = ObjectiveRoute(route)
        except ValueError as error:
            raise ValueError(f"unknown ObjectiveRoute: {route}") from error
        if normalized_route not in catalog.routes:
            raise ValueError(f"route {normalized_route.value} is not available in catalog")
        self._catalog = catalog
        self._route = normalized_route

    def get_action(
        self,
        features: Tensor,
        deterministic: bool = False,
        max_depth: int | None = None,
        temperature: float | None = None,
        complexity_input: Tensor | None = None,
        complexity_spatial_shapes: Tensor | None = None,
        **_: Any,
    ) -> tuple[dict[str, Any], Tensor, Tensor, Tensor]:
        """返回单图 `(D,Q)` 动作及 PPO 所需统计量。

        训练模式保留原始采样 tier，保证 PPO 概率和实际动作一致；评估/部署模式才
        允许置信度不足时向更保守的 tier 提升一档。
        """
        if features.shape[0] != 1:
            raise ValueError(
                f"TierPairController requires batch_size=1, got {features.shape[0]}"
            )
        effective_temperature = (
            self.sampling_temperature if temperature is None else float(temperature)
        )
        policy_kwargs: dict[str, Any] = {
            "deterministic": deterministic,
            "temperature": effective_temperature,
            "complexity_input": complexity_input,
            "complexity_spatial_shapes": complexity_spatial_shapes,
        }
        if hasattr(self.agent, "critic"):
            # Catalog context is a Critic-only training input.  InferencePolicy
            # intentionally has no Critic, so materialising this device tensor
            # for every image only adds routing overhead.
            policy_kwargs["catalog_context"] = build_catalog_context(
                self.catalog, self.route, like=features
            )
        output = self.agent.get_action(features, **policy_kwargs)
        requested = output.tier.reshape(-1)
        bypassed = (
            output.complexity_bypassed.reshape(-1)
            if output.complexity_bypassed is not None
            else torch.zeros_like(requested, dtype=torch.bool)
        )
        top_two = torch.topk(output.logits, k=2, dim=-1).values
        confidence_margin = top_two[:, 0] - top_two[:, 1]
        if deterministic:
            fallback_used = (confidence_margin < self.margin_threshold) & ~bypassed
            executed = torch.clamp(
                requested + fallback_used.to(dtype=requested.dtype),
                max=TIER_COUNT - 1,
            )
        else:
            fallback_used = torch.zeros_like(requested, dtype=torch.bool)
            executed = requested
        pair = self.catalog.resolve(self.route, int(executed.item()))
        if max_depth is not None and pair.key.depth > int(max_depth):
            raise ValueError(
                f"catalog pair depth {pair.key.depth} exceeds detector max_depth={max_depth}"
            )
        action: dict[str, Any] = {
            "depth": torch.full_like(executed, pair.key.depth),
            "query": torch.full_like(executed, pair.key.query),
            "depth_int": int(pair.key.depth),
            "query_int": int(pair.key.query),
            "pair_id": pair.key.pair_id,
            "raw_tier_action": requested,
            "requested_tier": requested,
            "executed_tier": executed,
            "catalog_hash": self.catalog.catalog_hash,
            "route": self.route.value,
            "fallback_used": fallback_used,
            "confidence_margin": confidence_margin,
        }
        if output.complexity_output is not None:
            action["complexity_score"] = output.complexity_output.score.detach()
            if output.complexity_output.aux_loss is not None:
                action["complexity_aux_loss"] = output.complexity_output.aux_loss
        value = getattr(output, "value", torch.zeros_like(output.log_prob))
        return action, output.log_prob, value, output.entropy

