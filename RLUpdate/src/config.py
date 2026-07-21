# ------------------------------------------------------------------------

"""Default runtime values for VibeRDP RLUpdate smoke/eval entrypoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RLUpdateDefaults:
    """Default CLI values for local RLUpdate verification."""

    dataset_dir: str = str(Path.home() / "datasets" / "coco2017")
    dataset_file: str = "auto"
    model_size: str = "base"
    detector_pth: str = "/home/ardeon/datasets/weights/rf-detr-base.pth"
    joint_checkpoint: str = "best_joint_checkpoint.pth"
    output_dir: str = "output_RLUpdate"
    profile: str = "speed_first"
    eval_output_json: str = "rlupdate_eval_report.json"
    smoke_output_json: str = "rlupdate_smoke_report.json"


@dataclass(frozen=True)
class MixJointConfig:
    """Stage C 联合训练超参数。

    Depth agent 继续 PPO 更新，Query scorer 用 rollout 构造的 pairwise
    preference 做 DPO 更新。detector 是否训练由上游 Stage B 决定。
    """

    epochs: int = 5
    rollout_steps: int = 64
    minibatch_size: int = 16
    learning_rate: float = 3e-4
    accuracy_coef: float = 0.1
    speed_coef: float = 1.0
    complexity_coef: float = 0.05
    complexity_loss_coef: float = 0.5
    collapse_penalty_coef: float = 0.1
    dpo_beta: float = 0.1
    dpo_weight: float = 0.5
    freeze_ccm: bool = False
    enable_latency_reward: bool = False
    latency_profile_json: str | None = None
    pair_construction: str = "dominance"
    images_per_epoch: int = 500


@dataclass(frozen=True)
class MixTrainStages:
    """控制 mix_train 中哪些阶段执行及 checkpoint 来源。"""

    skip_a: bool = True
    skip_b: bool = True
    stage_a_checkpoint: str | None = None
    stage_b_checkpoint: str | None = None
    base_detector_pth: str | None = None


DEFAULTS = RLUpdateDefaults()


__all__ = [
    "DEFAULTS",
    "MixJointConfig",
    "MixTrainStages",
    "RLUpdateDefaults",
]
