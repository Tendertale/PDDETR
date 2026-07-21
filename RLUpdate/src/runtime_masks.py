# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

import torch


def resolve_executed_queries(
    action_dict: dict[str, torch.Tensor],
    *,
    batch_size: int,
    num_queries: int,
    device: torch.device,
    group_detr: int = 1,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """将 RL agent 的 query budget 转为有效 mask，适配 group_detr 展开。

    训练态 group_detr > 1 时，detector forward 中实际 query 宽度为
    budget × group_detr，mask 需按组展开以对齐 tensor 形状。
    """
    if "num_queries" not in action_dict:
        return None, None
    executed_queries = action_dict["num_queries"].reshape(-1).to(device=device, dtype=torch.long)
    executed_queries = executed_queries.clamp(min=1, max=int(num_queries))
    max_query_budget = int(executed_queries.max().item())
    if group_detr > 1:
        expanded_budget = max_query_budget * group_detr
        query_positions = torch.arange(expanded_budget, device=device).unsqueeze(0)
        expanded_executed = executed_queries * group_detr
        valid_query_mask = query_positions < expanded_executed.unsqueeze(1)
    else:
        query_positions = torch.arange(max_query_budget, device=device).unsqueeze(0)
        valid_query_mask = query_positions < executed_queries.unsqueeze(1)
    if executed_queries.shape[0] != int(batch_size):
        raise ValueError(f"executed_queries batch size must be {batch_size}, got {executed_queries.shape[0]}")
    return executed_queries, valid_query_mask
