from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from rfdetr.models.backbone.encoder_distill import gt_anchored_positive_soft_kd
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.util.wandb_logger import EncoderWandbLogger, get_active_wandb_logger, validate_wandb_config


@pytest.mark.parametrize("case", ["positive_only", "identical", "no_hits", "empty", "better_only"])
def test_gt_anchored_kd(case):
    groups, queries = 13, 300
    criterion = SimpleNamespace(group_detr=groups, training=True, matcher=HungarianMatcher())
    gt_boxes = torch.tensor([[0.4, 0.4, 0.2, 0.2], [0.8, 0.8, 0.1, 0.1]])
    labels = torch.tensor([1, 2])
    targets = [{"boxes": gt_boxes, "labels": labels}, {"boxes": gt_boxes[:0], "labels": labels[:0]}]
    positives = torch.arange(groups) * queries
    student_boxes = torch.tensor([0.1, 0.1, 0.1, 0.1]).repeat(2, groups * queries, 1)
    student_boxes[0, positives] = gt_boxes[0]
    student_boxes[0, positives + 1] = gt_boxes[1]
    logits = torch.full((2, groups * queries, 91), -7.0)
    logits[0, positives, 1] = 2.0
    logits[0, positives + 1, 2] = 3.0
    hs = torch.ones((2, groups * queries, 256))
    teacher_boxes = student_boxes[:, :queries].clone()
    teacher_logits = logits[:, :queries].clone()
    teacher_logits[0, 1, 2] = -7.0  # The box matches, but the GT class does not hit.
    teacher_logits[0, 1, 3] = 4.0
    teacher_hs = hs[:, :queries].clone()
    if case != "identical":
        teacher_logits[0, 0, 1] = 4.0
        teacher_hs[0, 0, 0] = 2.0
    if case == "no_hits":
        teacher_boxes[:, 0] = torch.tensor([0.1, 0.1, 0.1, 0.1])
    if case == "empty":
        targets[0] = targets[1]
    if case == "better_only":
        logits[0, positives[1::2], 1] = 5.0
        positives = positives[::2]
    logits.requires_grad_()
    hs.requires_grad_()

    cls_loss, hs_loss, gt_total, gt_hit, pairs = gt_anchored_positive_soft_kd(
        criterion, {"pred_logits": logits, "pred_boxes": student_boxes},
        {"pred_logits": teacher_logits, "pred_boxes": teacher_boxes},
        targets, hs, teacher_hs, temperature=2.0, iou_threshold=0.5,
        score_threshold=0.3, only_when_teacher_better=case == "better_only",
    )
    (cls_loss + hs_loss).backward()
    assert gt_total == (0 if case == "empty" else 2)
    assert gt_hit == (0 if case in {"no_hits", "empty"} else 1)
    assert pairs == (0 if case in {"no_hits", "empty"} else positives.numel())
    if case in {"identical", "no_hits", "empty"}:
        assert 0.0 <= cls_loss.item() < 1e-6
        assert 0.0 <= hs_loss.item() < 1e-6

    with_gradients = torch.zeros_like(logits[..., 0], dtype=torch.bool)
    if case in {"positive_only", "better_only"}:
        with_gradients[0, positives] = True
    for gradient in (logits.grad, hs.grad):
        assert torch.isfinite(gradient).all()
        assert torch.equal(gradient.abs().sum(-1) > 0, with_gradients)



def test_foreground_feature_loss_supports_per_image_weights():
    from rfdetr.models.backbone.encoder_recovery import (
        feature_loss as _feature_loss,
        foreground_weights as _foreground_weights,
    )

    generator = torch.Generator().manual_seed(0)
    student = [torch.randn(1, 4, 6, 6, generator=generator) for _ in range(4)]
    teacher = [torch.randn(1, 4, 6, 6, generator=generator) for _ in range(4)]
    target = {"boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1]])}
    used, _ = _feature_loss(student, teacher, 1e-6)
    used_zero, plain_zero = _feature_loss(student, teacher, 1e-6, target=target, fg_weight=0.0)
    assert torch.equal(used, used_zero)
    assert torch.equal(used_zero, plain_zero)

    used_fg, plain_fg = _feature_loss(student, teacher, 1e-6, target=target, fg_weight=3.0)
    assert not torch.equal(used_fg, plain_fg)
    device = torch.device("cpu")
    weights = _foreground_weights((6, 6), target, 3.0, device)
    batched = _foreground_weights((6, 6), [target, target], 3.0, device)
    assert batched.shape == (2, 6, 6)
    assert torch.equal(batched[0], weights)
    assert weights.max() > 1.0 and weights.min() >= 1.0


def test_stage1_wandb_auto_mode_without_credentials(tmp_path):
    config = {
        "output_dir": str(tmp_path),
        "model": {"family": "rfdetr_medium"},
        "logging": {
            "wandb": {
                "enabled": True,
                "mode": "auto",
                "project": "PMDETR-Encoder",
                "tags": ["unit_test"],
                "log_every_n_steps": 2,
            }
        },
    }
    validate_wandb_config(config)
    fake_run = MagicMock()
    fake_run.dir = str(tmp_path / "wandb" / "offline-run-test" / "files")
    fake_run.id = "test1234"
    fake_run.url = None
    fake_run.summary = {}
    fake_wandb = MagicMock()
    fake_wandb.init.return_value = fake_run
    with (
        patch("rfdetr.util.wandb_logger.wandb", fake_wandb),
        patch("rfdetr.util.wandb_logger._has_wandb_credentials", return_value=False),
        EncoderWandbLogger(config, stage="stage1", action="prune") as logger,
    ):
        assert get_active_wandb_logger() is logger
        assert logger.active_mode == "offline"
        logger.log({"prune/optimizer_step": 1, "prune/total_loss": 5.0})
        logger.log_widths("prune_round/mlp_width", [1536, 1520], {"prune_round/round": 1})
        logger.update_summary({"stop_state": "TARGET_REACHED"})

    assert get_active_wandb_logger() is None
    assert (tmp_path / "wandb_run.json").is_file()
    assert fake_run.summary.get("stop_state") == "TARGET_REACHED"
