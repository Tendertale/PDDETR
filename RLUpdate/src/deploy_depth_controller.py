from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from RLUpdate.src.complexity import ComplexityOutput


@dataclass(frozen=True)
class DeployDepthDecision:
    """部署态 depth 决策结果。"""

    selected_depth: torch.Tensor
    top1_index: torch.Tensor
    top2_index: torch.Tensor
    margin: torch.Tensor
    fallback_used: torch.Tensor
    utility: torch.Tensor


def _resolve_fallback_index(
    *,
    top1_index: torch.Tensor,
    top2_index: torch.Tensor,
    depth_values: torch.Tensor,
    safe_fallback: str,
) -> torch.Tensor:
    if safe_fallback == "top1":
        return top1_index
    top1_depth = depth_values[top1_index]
    top2_depth = depth_values[top2_index]
    if safe_fallback == "deeper_of_top2":
        return torch.where(top1_depth >= top2_depth, top1_index, top2_index)
    if safe_fallback == "shallower_of_top2":
        return torch.where(top1_depth <= top2_depth, top1_index, top2_index)
    raise ValueError(f"Unsupported safe_fallback: {safe_fallback}")


def select_depth_with_margin_fallback(
    utility: torch.Tensor,
    depth_candidates: tuple[int, ...],
    margin_threshold: float,
    safe_fallback: str = "deeper_of_top2",
) -> DeployDepthDecision:
    """按 top1-top2 margin 做保守回退，避免部署态在边界样本上过浅。"""
    if utility.dim() != 2:
        raise ValueError(f"utility must be [B,K], got {tuple(utility.shape)}")
    if not depth_candidates:
        raise ValueError("depth_candidates must not be empty")
    if utility.shape[1] != len(depth_candidates):
        raise ValueError(
            "utility depth dim must match depth_candidates: "
            f"{utility.shape[1]} vs {len(depth_candidates)}"
        )
    if len(depth_candidates) == 1:
        top1_index = torch.zeros(utility.shape[0], device=utility.device, dtype=torch.long)
        depth = torch.full_like(top1_index, int(depth_candidates[0]))
        margin = torch.full((utility.shape[0],), float("inf"), device=utility.device, dtype=utility.dtype)
        fallback_used = torch.zeros(utility.shape[0], device=utility.device, dtype=torch.bool)
        return DeployDepthDecision(
            selected_depth=depth,
            top1_index=top1_index,
            top2_index=top1_index,
            margin=margin,
            fallback_used=fallback_used,
            utility=utility,
        )

    top2_value, top2_index = torch.topk(utility, k=2, dim=-1)
    top1_index = top2_index[:, 0]
    runner_up_index = top2_index[:, 1]
    margin = top2_value[:, 0] - top2_value[:, 1]
    fallback_used = margin < float(margin_threshold)
    depth_values = torch.tensor(depth_candidates, device=utility.device, dtype=torch.long)
    selected_index = top1_index.clone()
    fallback_index = _resolve_fallback_index(
        top1_index=top1_index,
        top2_index=runner_up_index,
        depth_values=depth_values,
        safe_fallback=safe_fallback,
    )
    selected_index = torch.where(fallback_used, fallback_index, selected_index)
    selected_depth = depth_values[selected_index]
    return DeployDepthDecision(
        selected_depth=selected_depth,
        top1_index=top1_index,
        top2_index=runner_up_index,
        margin=margin,
        fallback_used=fallback_used,
        utility=utility,
    )


class DeployDepthController(nn.Module):
    """LightCCM embedding -> 小 MLP -> depth utility。"""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        depth_candidates: tuple[int, ...],
        margin_threshold: float = 0.08,
        safe_fallback: str = "deeper_of_top2",
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {embedding_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if not depth_candidates:
            raise ValueError("depth_candidates must not be empty")
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth_candidates = tuple(int(value) for value in depth_candidates)
        self.margin_threshold = float(margin_threshold)
        self.safe_fallback = str(safe_fallback)
        self.head = nn.Sequential(
            nn.Linear(self.embedding_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, len(self.depth_candidates)),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.dim() != 2:
            raise ValueError(f"embedding must be [B,H], got {tuple(embedding.shape)}")
        if embedding.shape[1] != self.embedding_dim:
            raise ValueError(
                f"embedding dim must be {self.embedding_dim}, got {embedding.shape[1]}"
            )
        return self.head(embedding)

    def decide(self, embedding: torch.Tensor) -> DeployDepthDecision:
        utility = self(embedding)
        return select_depth_with_margin_fallback(
            utility=utility,
            depth_candidates=self.depth_candidates,
            margin_threshold=self.margin_threshold,
            safe_fallback=self.safe_fallback,
        )


class DeployDepthPolicy(nn.Module):
    """可直接挂到 detector 的部署态 depth policy。"""

    def __init__(
        self,
        *,
        complexity_module: nn.Module,
        controller: DeployDepthController,
        fixed_query_budget: int | None = None,
        complexity_input_source: str = "flatten_token",
    ) -> None:
        super().__init__()
        self.complexity_module = complexity_module
        self.controller = controller
        self.fixed_query_budget = int(fixed_query_budget) if fixed_query_budget is not None else None
        normalized_input_source = str(complexity_input_source).strip().lower()
        if normalized_input_source not in {"flatten_token", "projector_p4"}:
            raise ValueError(
                "complexity_input_source must be 'flatten_token' or 'projector_p4', "
                f"got {complexity_input_source!r}"
            )
        self.complexity_input_source = normalized_input_source

    def _infer_complexity(
        self,
        x: torch.Tensor,
        *,
        complexity_input: torch.Tensor | None = None,
        complexity_spatial_shapes: torch.Tensor | None = None,
        targets: list[dict] | None = None,
    ) -> ComplexityOutput:
        source = x if complexity_input is None else complexity_input
        if source.dim() == 3:
            output = self.complexity_module(
                source,
                spatial_shapes=complexity_spatial_shapes,
                targets=targets,
            )
        elif source.dim() == 4:
            output = self.complexity_module(source, targets=targets)
        else:
            raise ValueError(
                "DeployDepthPolicy expects complexity source rank 3/4, "
                f"got {tuple(source.shape)}"
            )
        if not isinstance(output, ComplexityOutput):
            raise TypeError(f"complexity_module must return ComplexityOutput, got {type(output)!r}")
        return output

    def _score_to_bucket(self, score: torch.Tensor) -> torch.Tensor | None:
        num_buckets = int(getattr(self.complexity_module, "num_buckets", 0))
        if num_buckets <= 0:
            return None
        score = score.detach().reshape(-1)
        normalized = score.sigmoid().clamp(0.0, 1.0 - torch.finfo(score.dtype).eps)
        return torch.clamp(
            (normalized * num_buckets).to(dtype=torch.long),
            min=0,
            max=num_buckets - 1,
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
        **_: Any,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del deterministic, temperature, complexity_features
        complexity_output = self._infer_complexity(
            x,
            complexity_input=complexity_input,
            complexity_spatial_shapes=complexity_spatial_shapes,
            targets=targets,
        )
        decision = self.controller.decide(complexity_output.embedding)
        selected_depth = decision.selected_depth
        if max_layers is not None:
            selected_depth = selected_depth.clamp(min=1, max=int(max_layers))
        action: dict[str, torch.Tensor] = {
            "num_layers": selected_depth,
            "requested_num_layers": selected_depth,
            "raw_depth_action": decision.top1_index.to(dtype=torch.long),
            "complexity_score": complexity_output.score.detach(),
            "controller_margin": decision.margin.detach(),
            "controller_fallback_used": decision.fallback_used.detach(),
            "controller_utility": decision.utility.detach(),
        }
        action["complexity_input_source"] = self.complexity_input_source
        bucket = self._score_to_bucket(complexity_output.score)
        if bucket is not None:
            action["complexity_bucket"] = bucket.to(device=selected_depth.device, dtype=torch.long)
        if self.fixed_query_budget is not None:
            batch_size = int(x.shape[0])
            query = torch.full(
                (batch_size,),
                int(self.fixed_query_budget),
                device=selected_depth.device,
                dtype=torch.long,
            )
            action["num_queries"] = query
            action["requested_num_queries"] = query
            action["raw_query_action"] = torch.zeros(batch_size, device=selected_depth.device, dtype=torch.long)

        zeros = torch.zeros(selected_depth.shape[0], device=selected_depth.device, dtype=torch.float32)
        log_prob = {"depth": zeros}
        value = {"depth": zeros.unsqueeze(-1)}
        entropy = {"depth": zeros}
        if self.fixed_query_budget is not None:
            log_prob["query"] = zeros
            value["query"] = zeros.unsqueeze(-1)
            entropy["query"] = zeros
        return action, log_prob, value, entropy
