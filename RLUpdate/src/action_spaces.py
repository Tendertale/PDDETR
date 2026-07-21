# ------------------------------------------------------------------------
# todo:显示注明不同配置的action space的适用范围,例如哪些配置适用于Small Base Nano
# ------------------------------------------------------------------------

"""Action-space definitions for independent VibeRDP PPO policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

DEFAULT_DECODER_DEPTH_CANDIDATES = (1, 2, 3, 4)
DEFAULT_QUERY_BUDGET_CANDIDATES = (128, 192, 256, 300)
MIN_QUERY_BUDGET = 52
MAX_QUERY_BUDGET = 300


def _unique_ints(values: Iterable[int], name: str) -> tuple[int, ...]:
    parsed = tuple(int(value) for value in values)
    if not parsed:
        raise ValueError(f"{name} must not be empty")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must not contain duplicate values: {parsed}")
    return parsed


@dataclass(frozen=True)
class DecoderDepthActionSpace:
    """Discrete decoder-depth action space."""

    dec_layers: int
    candidates: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        dec_layers = int(self.dec_layers)
        if dec_layers < 1:
            raise ValueError(f"dec_layers must be >= 1, got {self.dec_layers}")
        if self.candidates is None:
            candidates = tuple(value for value in DEFAULT_DECODER_DEPTH_CANDIDATES if value <= dec_layers)
        else:
            candidates = _unique_ints(self.candidates, "decoder depth candidates")
            invalid = [value for value in candidates if value < 1 or value > dec_layers]
            if invalid:
                raise ValueError(
                    "decoder depth candidates must be between 1 and "
                    f"dec_layers={dec_layers}, got invalid values {invalid}"
                )
        if not candidates:
            raise ValueError("decoder depth candidates must not be empty after model-depth validation")
        object.__setattr__(self, "dec_layers", dec_layers)
        object.__setattr__(self, "candidates", candidates)

    @property
    def action_dim(self) -> int:
        return len(self.candidates)

    def value_for_action(self, action: int) -> int:
        try:
            return int(self.candidates[int(action)])
        except IndexError as exc:
            raise ValueError(f"decoder depth action index out of range: {action}") from exc


@dataclass(frozen=True)
class QueryBudgetActionSpace:
    """Model-aware query-budget action space."""

    model_size: str
    num_queries: int
    candidates: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        num_queries = int(self.num_queries)
        if num_queries < MIN_QUERY_BUDGET:
            raise ValueError(f"num_queries must be >= {MIN_QUERY_BUDGET}, got {self.num_queries}")
        raw_candidates = (
            DEFAULT_QUERY_BUDGET_CANDIDATES
            if self.candidates is None
            else _unique_ints(self.candidates, "query budget candidates")
        )
        invalid = [value for value in raw_candidates if value < MIN_QUERY_BUDGET or value > MAX_QUERY_BUDGET]
        if invalid:
            raise ValueError(
                "query budget candidates must be between "
                f"{MIN_QUERY_BUDGET} and {MAX_QUERY_BUDGET}, got invalid values {invalid}"
            )
        max_budget = min(MAX_QUERY_BUDGET, num_queries)
        candidates = tuple(value for value in raw_candidates if value <= max_budget)
        if not candidates:
            raise ValueError(
                "query budget candidates must not be empty after clipping to "
                f"num_queries={num_queries}"
            )
        object.__setattr__(self, "model_size", str(self.model_size).strip().lower())
        object.__setattr__(self, "num_queries", num_queries)
        object.__setattr__(self, "candidates", candidates)

    @property
    def action_dim(self) -> int:
        return len(self.candidates)

    def value_for_action(self, action: int) -> int:
        try:
            return int(self.candidates[int(action)])
        except IndexError as exc:
            raise ValueError(f"query budget action index out of range: {action}") from exc
