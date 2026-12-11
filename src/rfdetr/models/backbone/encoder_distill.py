"""GT-anchored output distillation for Encoder recovery."""

import torch
from torch.nn import functional as F

from rfdetr.util.box_ops import box_cxcywh_to_xyxy, box_iou


def gt_anchored_positive_soft_kd(
    criterion, outputs, teacher_outputs, targets, student_hs, teacher_hs,
    *, temperature, iou_threshold, score_threshold, only_when_teacher_better,
):
    """Align each student's matched positive queries to a teacher hit on the same GT."""
    student_logits = outputs["pred_logits"]
    teacher_logits = teacher_outputs["pred_logits"]
    device = student_logits.device
    gt_total = sum(len(target["labels"]) for target in targets)
    gt_hit = 0
    batch_ids, student_ids, teacher_ids = [], [], []

    if gt_total:
        with torch.no_grad():
            group_detr = criterion.group_detr if criterion.training else 1
            main_outputs = {key: value for key, value in outputs.items() if key != "aux_outputs"}
            student_matches = criterion.matcher(main_outputs, targets, group_detr=group_detr)
            teacher_matches = criterion.matcher(teacher_outputs, targets, group_detr=1)
            for batch, (target, (sq, sg), (tq, tg)) in enumerate(
                zip(targets, student_matches, teacher_matches)
            ):
                if tq.numel() == 0:
                    continue
                sq, sg = sq.to(device), sg.to(device)
                tq, tg = tq.to(device), tg.to(device)
                labels = target["labels"]
                teacher_boxes = box_cxcywh_to_xyxy(teacher_outputs["pred_boxes"][batch, tq])
                gt_boxes = box_cxcywh_to_xyxy(target["boxes"][tg])
                iou = box_iou(teacher_boxes, gt_boxes)[0].diagonal()
                confidence = teacher_logits[batch, tq, labels[tg]].sigmoid()
                hit = (iou >= iou_threshold) & (confidence >= score_threshold)
                matched_gt = tg[hit]
                gt_hit += matched_gt.numel()
                teacher_by_gt = torch.full_like(labels, -1)
                teacher_by_gt[matched_gt] = tq[hit]
                aligned_tq = teacher_by_gt[sg]
                keep = aligned_tq >= 0
                sq, sg, aligned_tq = sq[keep], sg[keep], aligned_tq[keep]
                if only_when_teacher_better:
                    teacher_score = teacher_logits[batch, aligned_tq, labels[sg]].sigmoid()
                    student_score = student_logits[batch, sq, labels[sg]].sigmoid()
                    better = teacher_score > student_score
                    sq, aligned_tq = sq[better], aligned_tq[better]
                batch_ids.append(torch.full_like(sq, batch))
                student_ids.append(sq)
                teacher_ids.append(aligned_tq)

    pos_pairs = sum(indices.numel() for indices in student_ids)
    if not pos_pairs:
        zero_cls = student_logits[:, :0].float().sum()
        zero_hs = student_hs[:, :0].float().sum()
        return zero_cls, zero_hs, gt_total, gt_hit, pos_pairs

    batch_ids = torch.cat(batch_ids)
    student_ids = torch.cat(student_ids)
    teacher_ids = torch.cat(teacher_ids)
    z_s = student_logits[batch_ids, student_ids].float() / temperature
    z_t = teacher_logits[batch_ids, teacher_ids].detach().float() / temperature
    p_t = z_t.sigmoid()
    cross_entropy = F.binary_cross_entropy_with_logits(z_s, p_t, reduction="none")
    entropy = F.binary_cross_entropy_with_logits(z_t, p_t, reduction="none")
    cls_loss = (cross_entropy - entropy).clamp_min(0.0).sum(-1).mean() * temperature**2

    h_s = student_hs[batch_ids, student_ids].float()
    h_t = teacher_hs[batch_ids, teacher_ids].detach().float()
    shape = (h_s.shape[-1],)
    hs_l1 = F.smooth_l1_loss(F.layer_norm(h_s, shape), F.layer_norm(h_t, shape))
    hs_cos = (1.0 - F.cosine_similarity(h_s, h_t, dim=-1)).clamp_min(0.0)
    # Cosine distance is undefined for zero vectors; identical states still have zero loss.
    hs_cos = hs_cos.masked_fill((h_s == h_t).all(dim=-1), 0.0).mean()
    return cls_loss, hs_l1 + hs_cos, gt_total, gt_hit, pos_pairs
