# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch import nn

from RLUpdate.src.agents import IndependentRLController
from RLUpdate.src.modeling import build_model_wrapper
from RLUpdate.train.config import log_dir
from RLUpdate.train.config import save_checkpoint_artifact
from RLUpdate.train.config import with_artifact_provenance
from RLUpdate.train.config import write_final_report

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


TRAINABLE_DEPTH_ADAPT_KEYS = ("transformer.decoder", "class_embed", "bbox_embed")
BEST_CHECKPOINT_NAMES = (
    "checkpoint_best_total.pth",
    "checkpoint_best_regular.pth",
    "checkpoint_best_ema.pth",
)


# [已移除 2026-05-27] GreedyDepthPolicy 强制 deterministic=True 导致 Stage B 中
# 整个 batch 坍缩到同一 depth，丢失 Stage A 学到的分布多样性。
# 替换为 build_stageb_depth_controller，直接返回 IndependentRLController，
# 在 model.training=True 时自然执行 stochastic 采样。
#
# class GreedyDepthPolicy(nn.Module):
#     """把 depth controller 固定为贪心推理策略。"""
#
#     def __init__(self, controller: Any) -> None:
#         super().__init__()
#         self.controller = controller
#         if hasattr(self.controller, "eval"):
#             self.controller.eval()
#
#     def get_action(
#         self,
#         x: torch.Tensor,
#         deterministic: bool = False,
#         **kwargs: Any,
#     ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
#         """忽略外部随机标记，始终返回确定性动作。"""
#         del deterministic
#         with torch.no_grad():
#             return self.controller.get_action(x, deterministic=True, **kwargs)


def freeze_detector_for_depth_adapt(model: nn.Module, controller: nn.Module | None = None) -> None:
    """冻结除 decoder/head 外的大部分 detector 参数。"""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if controller is not None:
        for parameter in controller.parameters():
            parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if any(key in name for key in TRAINABLE_DEPTH_ADAPT_KEYS):
            parameter.requires_grad_(True)


def build_stageb_depth_controller(
    *,
    model_size: str,
    depth_checkpoint_path: str | Path,
    device: str,
    fixed_query_budget: int | None = None,
) -> IndependentRLController:
    """从 depth checkpoint 构建 Stage B controller。

    直接返回 IndependentRLController (无 wrapper)，Stage B 训练时
    model.training=True → deterministic=False → Categorical 采样，
    保留 Stage A 学到的完整分布形态。
    """
    from RLUpdate.src.checkpoint_adapter import build_independent_controller_from_checkpoints
    from RLUpdate.src.modeling import get_model_spec

    hidden_dim = int(get_model_spec(model_size).config_cls()().hidden_dim)
    controller, _ = build_independent_controller_from_checkpoints(
        depth_checkpoint_path=depth_checkpoint_path,
        detector_feature_dim=hidden_dim,
        device=device,
        fixed_query_budget=fixed_query_budget,
    )
    if controller.depth_agent is None:
        raise ValueError("Depth checkpoint did not produce a depth PPO agent")
    return controller


def build_detector_train_kwargs(config: "TrainConfig", output_dir: Path) -> dict[str, Any]:
    """整理 detector adapt 阶段传给 wrapper.train 的参数。"""
    kwargs = {
        "dataset_dir": str(config.dataset.dir),
        "coco_path": str(config.dataset.dir),
        "dataset_file": config.dataset.file,
        "output_dir": str(output_dir),
        "batch_size": int(config.adapt.batch_size),
        "epochs": int(config.adapt.epochs),
        "grad_accum_steps": int(config.adapt.grad_accum_steps),
        "lr": float(config.adapt.learning_rate),
        "device": config.runtime.device,
        "num_workers": int(config.adapt.num_workers),
        "seed": int(config.runtime.seed),
        "run_test": bool(config.adapt.run_test),
        "square_resize_div_64": True,
    }
    if config.provenance is not None:
        kwargs["git_commit"] = config.provenance.git_commit
    return kwargs


def attach_git_commit_to_detector_outputs(output_dir: Path, git_commit: str) -> None:
    """为下钻 detector 训练的关键 checkpoint / 日志补统一 git_commit。"""
    checkpoint_names = (
        "checkpoint.pth",
        "checkpoint_best_regular.pth",
        "checkpoint_best_ema.pth",
        "checkpoint_best_total.pth",
        "final_best.pth",
    )
    for checkpoint_name in checkpoint_names:
        checkpoint_path = output_dir / checkpoint_name
        if not checkpoint_path.exists():
            continue
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            payload["git_commit"] = git_commit
            torch.save(payload, checkpoint_path)

    log_path = output_dir / "log.txt"
    if log_path.exists():
        rewritten_lines: list[str] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                payload["git_commit"] = git_commit
            rewritten_lines.append(json.dumps(payload, ensure_ascii=False))
        log_path.write_text("\n".join(rewritten_lines) + ("\n" if rewritten_lines else ""), encoding="utf-8")


def finalize_detector_checkpoint(output_dir: Path) -> Path:
    """把 detector 最佳权重统一复制成 final_best.pth。"""
    for checkpoint_name in BEST_CHECKPOINT_NAMES:
        candidate = output_dir / checkpoint_name
        if candidate.exists():
            final_path = output_dir / "final_best.pth"
            shutil.copy2(candidate, final_path)
            return final_path
    raise FileNotFoundError(f"No best detector checkpoint found under {output_dir}")


def run_detector_adapt(
    config: "TrainConfig",
    *,
    depth_checkpoint_path: str,
    detector_checkpoint_path: str,
    wrapper_builder: Callable[..., Any] = build_model_wrapper,
    controller_builder: Callable[..., Any] = build_stageb_depth_controller,
    finalize_checkpoint: Callable[[Path], Path] = finalize_detector_checkpoint,
) -> dict[str, Any]:
    """运行 detector adapt 阶段。"""
    output_dir = log_dir(config)
    wrapper = wrapper_builder(
        config.model.size,
        pretrain_weights=str(detector_checkpoint_path),
        device=config.runtime.device,
    )
    model = wrapper.model.model.to(config.runtime.device)
    controller = controller_builder(
        model_size=config.model.size,
        depth_checkpoint_path=depth_checkpoint_path,
        device=config.runtime.device,
        fixed_query_budget=config.adapt.fixed_query_budget,
    )
    if not hasattr(model, "set_rl_agent"):
        raise ValueError("Detector model does not expose set_rl_agent for dynamic depth adaptation")
    model.set_rl_agent(controller)
    freeze_detector_for_depth_adapt(model, controller)
    wrapper.train(**build_detector_train_kwargs(config, output_dir))
    final_checkpoint = finalize_checkpoint(output_dir)
    report = with_artifact_provenance(config, {
        "status": "completed",
        "mode": "depth_adapt",
        "output_dir": str(output_dir),
        "depth_checkpoint": str(depth_checkpoint_path),
        "detector_checkpoint": str(detector_checkpoint_path),
        "final_checkpoint": str(final_checkpoint),
        "train": {
            "epochs": int(config.adapt.epochs),
            "batch_size": int(config.adapt.batch_size),
            "grad_accum_steps": int(config.adapt.grad_accum_steps),
            "learning_rate": float(config.adapt.learning_rate),
            "num_workers": int(config.adapt.num_workers),
            "run_test": bool(config.adapt.run_test),
        },
    })
    write_final_report(config, report)
    return report


__all__ = [
    "build_detector_train_kwargs",
    "build_stageb_depth_controller",
    "freeze_detector_for_depth_adapt",
    "run_detector_adapt",
]
