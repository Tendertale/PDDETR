from types import SimpleNamespace

import pytest
import torch

from rfdetr.models.backbone.encoder_distill import gt_anchored_positive_soft_kd
from rfdetr.models.matcher import HungarianMatcher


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
