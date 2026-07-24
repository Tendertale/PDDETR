"""按训练模式延迟导入 workflow，保持正式入口与已移除路径隔离。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


Runner = Callable[["TrainConfig"], dict[str, Any]]


def run_mode(config: "TrainConfig", runner_map: dict[str, Runner] | None = None) -> dict[str, Any]:
    """调用正式训练模式；测试可注入 runner_map 避免加载真实模型。"""
    if runner_map is not None and config.mode in runner_map:
        return runner_map[config.mode](config)
    if config.mode == "tier_ppo":
        from RLUpdate.train.tier.workflow import run_tier_ppo

        return run_tier_ppo(config)
    if config.mode == "ccm_pretrain":
        from RLUpdate.train.ccm import run_ccm_pretrain

        return run_ccm_pretrain(config)
    raise ValueError(f"Unsupported RLUpdate train mode: {config.mode}")


__all__ = ["run_mode"]
