# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
from typing import Any, Mapping


_OPTIM_MODULE_PATH = Path(__file__).resolve().parents[3] / "src" / "rfdetr" / "util" / "optim.py"
_OPTIM_SPEC = importlib.util.spec_from_file_location("rlupdate_train_optim", _OPTIM_MODULE_PATH)
if _OPTIM_SPEC is None or _OPTIM_SPEC.loader is None:
    raise ImportError(f"Could not load optimizer module from {_OPTIM_MODULE_PATH}")
_OPTIM_MODULE = importlib.util.module_from_spec(_OPTIM_SPEC)
_OPTIM_SPEC.loader.exec_module(_OPTIM_MODULE)


@dataclass(frozen=True)
class EvalGateConfig:
    """描述 checkpoint 是否过关的阈值。

    2026-05-13 收紧 (Plan 决策 6):
      - min_accuracy_proxy_mean: 0.0 → 0.1
      - max_collapse_penalty: 0.3 → 0.1
      - 新增 min_unique_actions: 2 (防止策略塌缩到单一 depth)
    """

    min_accuracy_proxy_mean: float = 0.0  # v7: accuracy gated by COCO mAP eval, not proxy
    max_collapse_penalty: float = 0.1
    min_reward_mean: float = 0.0
    min_unique_actions: int = 2


def build_rl_optimizer(params, *, lr: float):
    """构建 RL 训练使用的优化器。"""
    return _OPTIM_MODULE.build_rl_optimizer(params, lr=lr)


def passes_eval_gate(metrics: Mapping[str, Any], gate_config: EvalGateConfig | None = None) -> bool:
    """判断当前策略指标是否达到保存门槛。

    metrics 需包含:
      - accuracy_proxy_mean, reward_mean, collapse_penalty
      - num_unique_actions (optional, default 999 跳过检查)
    """
    config = gate_config or EvalGateConfig()
    accuracy_proxy_mean = float(metrics.get("accuracy_proxy_mean", 0.0))
    reward_mean = float(metrics.get("reward_mean", 0.0))
    collapse_penalty = float(metrics.get("collapse_penalty", 0.0))
    num_unique_actions = int(metrics.get("num_unique_actions", 999))
    return (
        accuracy_proxy_mean >= config.min_accuracy_proxy_mean
        and reward_mean >= config.min_reward_mean
        and collapse_penalty <= config.max_collapse_penalty
        and num_unique_actions >= config.min_unique_actions
    )


def evaluate_policy_checkpoint(metrics: Mapping[str, Any], gate_config: EvalGateConfig | None = None) -> dict[str, Any]:
    """生成便于落盘的 checkpoint 评估摘要。"""
    passed = passes_eval_gate(metrics, gate_config=gate_config)
    return {
        "passed": passed,
        "accuracy_proxy_mean": float(metrics.get("accuracy_proxy_mean", 0.0)),
        "reward_mean": float(metrics.get("reward_mean", 0.0)),
        "collapse_penalty": float(metrics.get("collapse_penalty", 0.0)),
        "mean_executed_layers": float(metrics.get("mean_executed_layers", 0.0)),
        "num_unique_actions": int(metrics.get("num_unique_actions", 0)),
    }


__all__ = ["EvalGateConfig", "build_rl_optimizer", "evaluate_policy_checkpoint", "passes_eval_gate"]
