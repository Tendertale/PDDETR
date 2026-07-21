# ------------------------------------------------------------------------
# ------------------------------------------------------------------------

"""轻量 Bradley-Terry Query Scorer，用于 Query DPO 与 Mix Stage C。"""

from __future__ import annotations

import torch
from torch import nn


class QueryDPOScorer(nn.Module):
    """Bradley-Terry 风格的 query budget 偏好评分器。

    输入 detector state feature 与候选 query budget 索引，输出该组合
    的偏好分数。分数越高，表示当前图像越倾向使用该 query budget。
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        num_budget_candidates: int = 8,
        budget_embedding_dim: int = 16,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.budget_embedding_dim = int(budget_embedding_dim)
        self.num_budget_candidates = int(num_budget_candidates)

        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.budget_embedding = nn.Embedding(num_budget_candidates, budget_embedding_dim)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim + budget_embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=0.5)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, state_feature: torch.Tensor, budget_index: torch.Tensor) -> torch.Tensor:
        """返回每个样本与候选 budget 的偏好分数。"""
        if state_feature.dim() == 4:
            state_feature = state_feature.mean(dim=[2, 3])
        if state_feature.shape[-1] != self.feature_dim:
            raise ValueError(
                f"state_feature must have dim {self.feature_dim}, got {state_feature.shape[-1]}"
            )
        encoded = self.feature_encoder(state_feature)
        budget_emb = self.budget_embedding(budget_index)
        combined = torch.cat([encoded, budget_emb], dim=-1)
        return self.scorer(combined).squeeze(-1)


class InferenceQuerySelector(nn.Module):
    """把 QueryDPOScorer 包成推理时的 query budget 选择器。"""

    action_key = "num_queries"
    requested_key = "requested_num_queries"
    raw_action_key = "raw_query_action"

    def __init__(self, query_scorer: QueryDPOScorer, query_candidates: tuple[int, ...]) -> None:
        super().__init__()
        if not query_candidates:
            raise ValueError("query_candidates must not be empty")
        expected_candidates = getattr(query_scorer, "num_budget_candidates", None)
        if expected_candidates is not None and int(expected_candidates) != len(query_candidates):
            raise ValueError(
                "query_candidates length must match query_scorer.num_budget_candidates: "
                f"candidates={len(query_candidates)}, scorer={int(expected_candidates)}"
            )
        self.query_scorer = query_scorer
        self.query_candidates = tuple(int(value) for value in query_candidates)
        self.register_buffer(
            "_candidate_values",
            torch.tensor(self.query_candidates, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_candidate_indices",
            torch.arange(len(self.query_candidates), dtype=torch.long),
            persistent=False,
        )

    def _pool_state_feature(self, state_feature: torch.Tensor) -> torch.Tensor:
        if state_feature.dim() == 4:
            return state_feature.mean(dim=(2, 3))
        if state_feature.dim() == 2:
            return state_feature
        raise ValueError(f"Unsupported state_feature shape for query selection: {tuple(state_feature.shape)}")

    def score_candidates(self, state_feature: torch.Tensor) -> torch.Tensor:
        """一次性给所有候选 budget 打分。"""
        pooled = self._pool_state_feature(state_feature)
        if pooled.dim() != 2:
            raise ValueError(f"pooled state_feature must be 2D, got {tuple(pooled.shape)}")
        try:
            scorer_device = next(self.query_scorer.parameters()).device
        except StopIteration:
            scorer_device = pooled.device
        pooled = pooled.to(device=scorer_device)
        batch_size, feature_dim = pooled.shape
        candidate_count = int(self._candidate_indices.numel())
        expanded_state = pooled.unsqueeze(1).expand(batch_size, candidate_count, feature_dim).reshape(
            batch_size * candidate_count,
            feature_dim,
        )
        budget_index = self._candidate_indices.to(device=scorer_device).unsqueeze(0).expand(
            batch_size,
            candidate_count,
        ).reshape(-1)
        with torch.no_grad():
            scores = self.query_scorer(expanded_state, budget_index)
        return scores.reshape(batch_size, candidate_count)

    def get_action(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        complexity_features: torch.Tensor | None = None,
        **_: object,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        del deterministic, complexity_features
        scores = self.score_candidates(x)
        raw_action = torch.argmax(scores, dim=-1)
        selected = self._candidate_values.to(device=scores.device)[raw_action]
        zeros = torch.zeros(raw_action.shape[0], device=scores.device, dtype=scores.dtype)
        action = {
            self.action_key: selected,
            self.requested_key: selected,
            self.raw_action_key: raw_action,
            "query_scores": scores.detach(),
        }
        return action, zeros, zeros.unsqueeze(-1), zeros


def compute_dpo_loss(
    scores_A: torch.Tensor,
    scores_B: torch.Tensor,
    preferences: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Bradley-Terry DPO loss。

    `preferences=1` 表示 A 优于 B，`preferences=0` 表示 B 优于 A。
    Mix/query_dpo 的 dominance pair 通常传入 chosen vs rejected，因此
    preference 多数情况下为 1。
    """
    scores_A = scores_A.reshape(-1)
    scores_B = scores_B.reshape(-1)
    preferences = preferences.reshape(-1).to(device=scores_A.device, dtype=scores_A.dtype)
    log_ratio = (scores_A - scores_B) / float(beta)
    chosen = preferences * log_ratio + (1.0 - preferences) * (-log_ratio)
    return -torch.nn.functional.logsigmoid(chosen).mean()


__all__ = ["InferenceQuerySelector", "QueryDPOScorer", "compute_dpo_loss"]
