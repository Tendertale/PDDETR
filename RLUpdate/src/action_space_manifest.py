"""PRUNE 动作空间工件的稳定读写接口。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PrunedActionSpace:
    """单个 profile 的稀疏 `(depth, query)` 动作空间。"""

    model_size: str
    profile: str
    selected_pairs: tuple[tuple[int, int], ...]
    depth_candidates: tuple[int, ...]
    query_candidates_union: tuple[int, ...]
    sparse_pair_count: int
    cartesian_compat_count: int


def _parse_pairs(values: Any) -> tuple[tuple[int, int], ...]:
    if not isinstance(values, list) or not values:
        raise ValueError("selected_pairs must be a non-empty list")
    parsed: list[tuple[int, int]] = []
    for item in values:
        if not isinstance(item, dict) or "depth" not in item or "query" not in item:
            raise ValueError("each selected pair must contain depth and query")
        pair = (int(item["depth"]), int(item["query"]))
        if pair[0] < 1 or pair[1] < 1:
            raise ValueError(f"invalid selected pair: {pair}")
        parsed.append(pair)
    if len(set(parsed)) != len(parsed):
        raise ValueError("selected_pairs must not contain duplicates")
    return tuple(parsed)


def load_pruned_action_space(
    path: str | Path,
    *,
    profile: str = "balanced",
    expected_model_size: str | None = None,
) -> PrunedActionSpace:
    """加载筛选工件，并校验 profile、模型和派生候选一致性。"""

    manifest_path = Path(path).expanduser().resolve()
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_size = str(report.get("model_size", "")).strip().lower()
    if not model_size:
        raise ValueError("action-space manifest is missing model_size")
    if expected_model_size is not None and model_size != str(expected_model_size).strip().lower():
        raise ValueError(
            f"action-space model mismatch: expected {expected_model_size}, got {model_size}"
        )

    profiles = report.get("profiles")
    if not isinstance(profiles, dict) or profile not in profiles:
        available = sorted(profiles) if isinstance(profiles, dict) else []
        raise ValueError(f"unknown action-space profile {profile!r}; available={available}")
    payload = profiles[profile]
    if not isinstance(payload, dict):
        raise ValueError(f"invalid action-space profile payload: {profile}")

    selected_pairs = _parse_pairs(payload.get("selected_pairs"))
    depths = tuple(sorted({depth for depth, _ in selected_pairs}))
    queries = tuple(sorted({query for _, query in selected_pairs}))
    sparse_count = len(selected_pairs)
    cartesian_count = len(depths) * len(queries)

    declared_depths = tuple(int(value) for value in payload.get("depth_candidates", depths))
    declared_queries = tuple(int(value) for value in payload.get("query_candidates_union", queries))
    if declared_depths != depths:
        raise ValueError(f"depth_candidates mismatch: declared={declared_depths}, derived={depths}")
    if declared_queries != queries:
        raise ValueError(
            "query_candidates_union mismatch: "
            f"declared={declared_queries}, derived={queries}"
        )
    if int(payload.get("sparse_pair_count", sparse_count)) != sparse_count:
        raise ValueError("sparse_pair_count does not match selected_pairs")
    if int(payload.get("cartesian_compat_count", cartesian_count)) != cartesian_count:
        raise ValueError("cartesian_compat_count does not match derived candidate unions")

    return PrunedActionSpace(
        model_size=model_size,
        profile=profile,
        selected_pairs=selected_pairs,
        depth_candidates=depths,
        query_candidates_union=queries,
        sparse_pair_count=sparse_count,
        cartesian_compat_count=cartesian_count,
    )
