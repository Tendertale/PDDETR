# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from RLUpdate.train.ab import run_ab_ppo
from RLUpdate.train.ccm import run_ccm_pretrain
from RLUpdate.train.depth import run_depth_cycle
from RLUpdate.train.depth import run_depth_ppo
from RLUpdate.train.mix import run_mix_train
from RLUpdate.train.query import run_query_dpo

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


Runner = Callable[["TrainConfig"], dict[str, Any]]

MODE_RUNNERS: dict[str, Runner] = {
    "ab_ppo": run_ab_ppo,
    "ccm_pretrain": run_ccm_pretrain,
    "depth_cycle": run_depth_cycle,
    "depth_ppo": run_depth_ppo,
    "mix_train": run_mix_train,
    "query_dpo": run_query_dpo,
}


def run_mode(
    config: "TrainConfig",
    runner_map: dict[str, Runner] | None = None,
) -> dict[str, Any]:
    """按 mode 分发到具体训练实现。"""
    runners = dict(MODE_RUNNERS)
    if runner_map is not None:
        runners.update(runner_map)
    try:
        return runners[config.mode](config)
    except KeyError as exc:
        raise ValueError(f"Unsupported RLUpdate train mode: {config.mode}") from exc


__all__ = ["MODE_RUNNERS", "run_mode"]
