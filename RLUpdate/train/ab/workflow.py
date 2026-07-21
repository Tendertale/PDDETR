# ------------------------------------------------------------------------
# ABPPO: Stage A (depth_ppo) → Stage B (detector_adapt) 两阶段训练.
#
# 与 mix_train (A→B→C) 的区别: 不执行 Stage C (joint Depth PPO + Query DPO).
# Stage B 使用 build_stageb_depth_controller 构建 controller,
# 训练时通过 stochastic 采样保留 Stage A 学到的分布形态.
# ------------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from RLUpdate.train.config import with_artifact_provenance
from RLUpdate.train.config import write_cycle_report
from RLUpdate.train.depth.workflow import with_stage_output_dir
from RLUpdate.train.det.adapter import run_detector_adapt

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


def _pick_best_checkpoint(report: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = report.get(key)
        if isinstance(value, str) and value:
            return value
    raise KeyError(f"No checkpoint found in report under keys {keys}")


def _resolve_reused_checkpoint(stage: str, checkpoint: str | None) -> str:
    if not checkpoint:
        raise ValueError(f"{stage} checkpoint is required when skipping that stage")
    return checkpoint


def run_ab_ppo(config: "TrainConfig") -> dict[str, Any]:
    """运行 Depth PPO → Detector Adapt 两阶段流程。

    Stage A: depth_ppo — 训练深度选择策略.
    Stage B: detector_adapt — Stochastic 采样 + fixed_query_budget,
              将 detector decoder/head 适配到 policy 的完整分布.
    """
    from RLUpdate.train.depth import run_depth_ppo

    cycle_output_dir = Path(config.runtime.output_dir)
    cycle_output_dir.mkdir(parents=True, exist_ok=True)
    mix_cfg = config.mix

    # ── Stage A: depth_ppo ──
    # 当 --stage-a-checkpoint 已指定且文件存在时，自动跳过 Stage A
    skip_a = mix_cfg.skip_a or (mix_cfg.stage_a_checkpoint is not None and Path(mix_cfg.stage_a_checkpoint).is_file())
    if skip_a and mix_cfg.stage_a_checkpoint:
        depth_checkpoint = _resolve_reused_checkpoint("stage_a", mix_cfg.stage_a_checkpoint)
        stage_a = with_artifact_provenance(config, {
            "status": "reused",
            "mode": "depth_ppo",
            "checkpoint": depth_checkpoint,
            "best_checkpoint": depth_checkpoint,
            "source": "user_provided_checkpoint",
        })
    else:
        stage_a_config = with_stage_output_dir(
            config,
            mode="depth_ppo",
            stage_dir=cycle_output_dir / "stage_a_depth_ppo",
        )
        stage_a = run_depth_ppo(stage_a_config)
        depth_checkpoint = _pick_best_checkpoint(stage_a, "best_checkpoint", "checkpoint")

    # ── Stage B: detector_adapt ──
    # 当 --stage-b-checkpoint 已指定且文件存在时，自动跳过 Stage B
    skip_b = mix_cfg.skip_b or (mix_cfg.stage_b_checkpoint is not None and Path(mix_cfg.stage_b_checkpoint).is_file())
    if skip_b and mix_cfg.stage_b_checkpoint:
        detector_checkpoint = _resolve_reused_checkpoint("stage_b", mix_cfg.stage_b_checkpoint)
        stage_b = with_artifact_provenance(config, {
            "status": "reused",
            "mode": "depth_adapt",
            "final_checkpoint": detector_checkpoint,
            "source": "user_provided_checkpoint",
        })
    else:
        stage_b_config = with_stage_output_dir(
            config,
            mode="depth_adapt",
            stage_dir=cycle_output_dir / "stage_b_detector_adapt",
        )
        stage_b = run_detector_adapt(
            stage_b_config,
            depth_checkpoint_path=depth_checkpoint,
            detector_checkpoint_path=config.model.base_detector_pth,
        )
        detector_checkpoint = _pick_best_checkpoint(stage_b, "final_checkpoint")

    report = {
        "status": "completed",
        "mode": "ab_ppo",
        "stage_a": stage_a,
        "stage_b": stage_b,
        "depth_best_checkpoint": depth_checkpoint,
        "detector_checkpoint": detector_checkpoint,
        "output_dir": str(cycle_output_dir),
        "git_commit_consistent": len({
            stage_a.get("git_commit"),
            stage_b.get("git_commit"),
        }) == 1,
    }
    report = with_artifact_provenance(config, report)
    write_cycle_report(config, report)
    return report


__all__ = ["run_ab_ppo"]
