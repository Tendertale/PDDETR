# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Reward utilities for independent PPO training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def _box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)


def _box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = _box_cxcywh_to_xyxy(boxes1)
    boxes2 = _box_cxcywh_to_xyxy(boxes2)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-8)


def _focal_matching_cost(flat_logits: torch.Tensor, out_prob: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
    """Focal-loss based classification cost, matching HungarianMatcher formulation.

    pos_cost = alpha * (1-p)^gamma * (-logsigmoid(logit))
    neg_cost = (1-alpha) * p^gamma * (-logsigmoid(-logit))
    cost_class = pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]
    """
    alpha = 0.25
    gamma = 2.0
    neg_cost = (1.0 - alpha) * (out_prob ** gamma) * (-F.logsigmoid(-flat_logits))
    pos_cost = alpha * ((1.0 - out_prob) ** gamma) * (-F.logsigmoid(flat_logits))
    return pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]


def compute_batch_detection_proxy(
    outputs: Mapping[str, torch.Tensor],
    targets: Sequence[Mapping[str, torch.Tensor]],
) -> torch.Tensor:
    """Per-image detection quality via SetCriterion-style focal loss (v6, 2026-05-15).

    Computes full per-image focal BCE + L1 + IoU loss instead of crude pair_score.
    Key advantage over v5: unmatched query background suppression loss is sensitive
    to decoder depth — shallower decoders produce higher objectness on unmatched
    queries, which this loss penalizes.
    """

    pred_logits = outputs["pred_logits"]
    pred_boxes = outputs["pred_boxes"]
    if pred_logits.dim() != 3 or pred_boxes.dim() != 3:
        raise ValueError("pred_logits and pred_boxes must be batched tensors")
    if pred_logits.shape[:2] != pred_boxes.shape[:2]:
        raise ValueError("pred_logits and pred_boxes must have matching batch/query dimensions")
    if len(targets) != pred_logits.shape[0]:
        raise ValueError(f"targets length must match batch size {pred_logits.shape[0]}, got {len(targets)}")

    scores: list[torch.Tensor] = []
    class_probs = pred_logits.sigmoid()
    objectness = class_probs.max(dim=-1).values

    for batch_idx, target in enumerate(targets):
        labels = target.get("labels")
        boxes = target.get("boxes")
        if labels is None or boxes is None:
            raise ValueError("Each target must contain labels and boxes")
        labels = labels.to(device=pred_logits.device, dtype=torch.long)
        boxes = boxes.to(device=pred_boxes.device, dtype=pred_boxes.dtype)

        if labels.numel() == 0:
            scores.append((1.0 - objectness[batch_idx].mean()).clamp(min=0.0, max=1.0))
            continue

        valid_labels = labels.clamp(min=0, max=pred_logits.shape[-1] - 1)

        # ── Hungarian matching (same as HungarianMatcher) ──
        logits_i = pred_logits[batch_idx]         # [Q, C]
        probs_i = class_probs[batch_idx]          # [Q, C]
        boxes_i = pred_boxes[batch_idx]           # [Q, 4]
        Q, C = logits_i.shape

        cost_class = _focal_matching_cost(logits_i, probs_i, valid_labels)  # [Q, num_gt]
        cost_bbox = torch.cdist(boxes_i, boxes, p=1)
        ious_match = _box_iou(boxes_i, boxes)
        cost_matrix = cost_bbox + cost_class + (-ious_match)

        cost_np = cost_matrix.float().detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost_np)

        if len(row_ind) == 0:
            scores.append(torch.zeros((), dtype=pred_boxes.dtype, device=pred_boxes.device))
            continue

        matched_q = torch.as_tensor(row_ind, device=pred_logits.device, dtype=torch.long)
        matched_g = torch.as_tensor(col_ind, device=pred_logits.device, dtype=torch.long)
        num_gt = max(1, len(labels))

        # ── Classification loss: focal BCE, same as SetCriterion ──
        target_cls = torch.zeros(Q, C, device=pred_logits.device, dtype=pred_logits.dtype)
        target_cls[matched_q, valid_labels[matched_g]] = 1.0

        ce = F.binary_cross_entropy_with_logits(logits_i, target_cls, reduction="none")
        p_t = probs_i * target_cls + (1.0 - probs_i) * (1.0 - target_cls)
        focal_weight = (1.0 - p_t) ** 2
        alpha_t = 0.25 * target_cls + 0.75 * (1.0 - target_cls)
        class_loss = (alpha_t * focal_weight * ce).sum() / num_gt

        # ── Box loss: L1 + IoU on matched pairs ──
        bbox_l1 = F.l1_loss(boxes_i[matched_q], boxes[matched_g])
        iou_matched = ious_match[matched_q, matched_g]
        iou_loss = (1.0 - iou_matched).mean()

        total_loss = class_loss + bbox_l1 + iou_loss

        # ── Quality: lower loss → higher quality, with sigmoid scaling ──
        quality = 1.0 / (1.0 + total_loss)
        scores.append(quality.clamp(min=0.0, max=1.0))

    return torch.stack(scores)


def compute_image_complexity_from_targets(targets: Sequence[Mapping[str, torch.Tensor]]) -> torch.Tensor:
    """图片复杂度计算逻辑Per-image COCO GT complexity oracle (v9, 2026-05-19: 7:2:1 + three factors).

    complexity = 0.3 * eff_norm + 0.4 * small_factor + 0.3 * count_factor
      eff_norm     = (small*7 + medium*2 + large*1) / (total * 7)
      small_factor = (small / total) ** 0.6
      count_factor = min(1, total / 10) ** 0.5

    With complexity_coef=0.75, the intended depth bands are:
      c < 0.35  → depth=1
      0.35-0.85 → depth=2
      c > 0.85  → depth=3
    """
    batch_scores: list[float] = []
    for t in targets:
        areas = t.get("area")
        if areas is None or areas.numel() == 0:
            batch_scores.append(0.0)
            continue
        small = (areas < 1024).float()
        medium = ((areas >= 1024) & (areas < 9216)).float()
        large = (areas >= 9216).float()
        s, m, l = float(small.sum()), float(medium.sum()), float(large.sum())
        total = s + m + l
        if total <= 0:
            batch_scores.append(0.0)
            continue

        eff_norm = (s * 7.0 + m * 2.0 + l * 1.0) / (total * 7.0)
        small_factor = (s / total) ** 0.6
        count_factor = min(1.0, total / 10.0) ** 0.5
        score = 0.3 * eff_norm + 0.4 * small_factor + 0.3 * count_factor
        batch_scores.append(max(0.0, min(1.0, score)))
    return torch.tensor(batch_scores, dtype=torch.float32)


def compute_query_speed_from_latency(
    *,
    executed_query: torch.Tensor,
    executed_depth: torch.Tensor | None,
    latency_map: dict[tuple[int, int], float],
    speed_coef: float = 1.0,
    speed_range: tuple[float, float] = (0.7, 1.0),
) -> torch.Tensor:
    """Query PPO speed reward from real calibration-table latency (O(Q²)-aware).

    Unlike depth (linear saving per layer), query latency is non-linear due to
    O(Q²) self-attention. This function looks up real ms from the calibration
    table and normalizes to [speed_base, 1.0].

    If executed_depth is None, uses the query-only latency (depth fixed at 3).
    2026-05-20: missing calibration entries now fail closed instead of being
    interpreted as zero latency.
    """
    base, top = float(speed_range[0]), float(speed_range[1])
    rng = top - base
    if rng <= 0:
        raise ValueError(f"speed_range must be strictly increasing, got {speed_range}")

    if not latency_map:
        raise ValueError("latency_map must contain at least one calibration entry")

    executed_query = executed_query.reshape(-1).to(dtype=torch.long)
    batch_size = executed_query.numel()

    if executed_depth is None:
        executed_depth = torch.full_like(executed_query, 3)
    else:
        executed_depth = executed_depth.reshape(-1).to(device=executed_query.device, dtype=torch.long)
        if executed_depth.shape != executed_query.shape:
            raise ValueError("executed_depth and executed_query must have matching flattened shapes")

    latency_keys = [
        (int(executed_depth[i].item()), int(executed_query[i].item()))
        for i in range(batch_size)
    ]
    missing = [key for key in latency_keys if key not in latency_map]
    if missing:
        raise ValueError(f"latency_map missing entries for executed actions: {missing[:5]}")

    latencies = torch.tensor(
        [latency_map[key] for key in latency_keys],
        dtype=torch.float32, device=executed_query.device,
    )

    all_lats = torch.tensor(list(latency_map.values()), dtype=torch.float32, device=executed_query.device)
    min_lat, max_lat = all_lats.min(), all_lats.max()
    lat_range = max_lat - min_lat
    if lat_range <= 0:
        lat_range = 1.0

    norm_lat = (max_lat - latencies) / lat_range
    return float(speed_coef) * (base + rng * norm_lat.clamp(0.0, 1.0))


def compute_ppo_rewards(
    *,
    actions: torch.Tensor,
    executed_depth: torch.Tensor,
    max_depth: int,
    min_depth: int,
    speed_coef: float = 1.0,
    complexity_score: torch.Tensor | None = None,
    complexity_coef: float = 0.75,
    executed_query: torch.Tensor | None = None,
    latency_map: dict[tuple[int, int], float] | None = None,
    accuracy_proxy: torch.Tensor | None = None,
    accuracy_coef: float = 0.0,
) -> torch.Tensor:
    """Content-aware PPO reward (v11, 2026-06-10: stronger low-latency bias).

    R = 1.0 + speed_bonus + complexity_align - accuracy_penalty

    speed_bonus        = speed_coef * speed_delta * depth_saving
                         v11 提高 speed_delta，并拉大浅层/深层奖励差距
    complexity_align   = complexity_coef * (1 - |norm_depth - complexity|)
    accuracy_penalty   = accuracy_coef * (1 - detection_quality)
                         detection_quality ∈ [0, 1] from compute_batch_detection_proxy

    v11 目标:
      - medium / large 更明确偏向低延迟动作
      - complexity alignment 继续约束不要完全塌缩
      - accuracy penalty 对轻微精度波动更宽容，对明显退化更敏感

    Content-aware behavior calibrated on COCO:
      - c < 0.35: depth=1 for simple images
      - 0.35 <= c < 0.85: depth=2 for moderate complexity
      - c >= 0.85: depth=3 for long-tail small-object scenes

    Collapse penalty 在 buffer 级别施加.
    """
    actions = actions.reshape(-1).to(dtype=torch.long)
    executed_depth = executed_depth.reshape(-1).to(device=actions.device, dtype=torch.float32)

    if actions.shape != executed_depth.shape:
        raise ValueError("actions and executed_depth must have matching flattened shapes")

    depth_range = float(max_depth - min_depth)
    speed_delta = 0.22  # v11: stronger latency preference

    # ── Speed reward ──
    if executed_query is not None and latency_map is not None:
        speed_reward = compute_query_speed_from_latency(
            executed_query=executed_query,
            executed_depth=executed_depth,
            latency_map=latency_map,
            speed_coef=speed_coef,
        )
    elif accuracy_proxy is not None:
        # v11: all depths still keep positive base reward, but shallow actions
        # receive a much stronger latency incentive.
        depth_saving = (float(max_depth) - executed_depth) / max(depth_range, 1.0)
        layer_weight = 0.2 + 0.8 * depth_saving
        speed_reward = 1.0 + float(speed_coef) * speed_delta * layer_weight
    else:
        # v11 fallback: even在无 accuracy_proxy 情况下，也更偏向浅层低延迟动作。
        depth_saving = (float(max_depth) - executed_depth) / max(depth_range, 1.0)
        speed_reward = float(speed_coef) * (0.4 + 0.6 * depth_saving)

    # ── Complexity alignment: reward depth matching image complexity ──
    complexity_reward = torch.zeros_like(speed_reward)
    if complexity_score is not None:
        complexity_score_flat = complexity_score.reshape(-1).to(device=actions.device, dtype=torch.float32)
        if complexity_score_flat.shape != actions.shape:
            raise ValueError("complexity_score must have matching flattened shape")
        norm_depth = (executed_depth - float(min_depth)) / max(depth_range, 1.0)
        alignment = 1.0 - (norm_depth - complexity_score_flat).abs()
        complexity_reward = float(complexity_coef) * alignment.clamp(min=0.0)

    # ── Accuracy penalty: detection quality loss (v11 uses squared gap) ──
    accuracy_penalty = torch.zeros_like(speed_reward)
    if accuracy_proxy is not None and accuracy_coef > 0:
        accuracy_proxy = accuracy_proxy.reshape(-1).to(device=actions.device, dtype=torch.float32)
        if accuracy_proxy.shape != actions.shape:
            raise ValueError("accuracy_proxy must have matching flattened shape")
        quality_gap = (1.0 - accuracy_proxy).clamp(min=0.0)
        accuracy_penalty = float(accuracy_coef) * quality_gap.square()

    return speed_reward + complexity_reward - accuracy_penalty


def compute_complexity_action_alignment_reward(
    *,
    actions: torch.Tensor,
    complexity_score: torch.Tensor,
    action_candidates: Sequence[int],
    reward_scale: float = 1.0,
) -> torch.Tensor:
    """Reward actions whose normalized budget matches image complexity.

    Low-complexity images prefer lower actions; high-complexity images prefer
    higher actions. This gives PPO a content-aware direction without making
    raw profiling latency the dominant per-step reward.
    """

    if not action_candidates:
        raise ValueError("action_candidates must not be empty")
    candidates = torch.tensor(
        [int(value) for value in action_candidates],
        dtype=torch.float32,
        device=actions.device,
    )
    if candidates.numel() == 1:
        normalized_actions = torch.zeros_like(actions.reshape(-1), dtype=torch.float32)
    else:
        min_action = candidates.min()
        max_action = candidates.max()
        if min_action == max_action:
            raise ValueError("action_candidates must contain at least two distinct values")
        normalized_actions = (actions.reshape(-1).to(dtype=torch.float32) - min_action) / (max_action - min_action)
    complexity_score = complexity_score.reshape(-1).to(device=actions.device, dtype=torch.float32).clamp(0.0, 1.0)
    if normalized_actions.shape != complexity_score.shape:
        raise ValueError("actions and complexity_score must have matching flattened shapes")
    return float(reward_scale) * (1.0 - (normalized_actions - complexity_score).abs()).clamp(min=0.0, max=1.0)


def compute_action_distribution_collapse_penalty(
    *,
    actions: torch.Tensor,
    action_candidates: Sequence[int],
    min_normalized_entropy: float = 0.35,
    penalty_coef: float = 0.1,
) -> torch.Tensor:
    """Return a rollout-window penalty when policy actions collapse to one option."""

    if not action_candidates:
        raise ValueError("action_candidates must not be empty")
    if min_normalized_entropy < 0 or min_normalized_entropy > 1:
        raise ValueError("min_normalized_entropy must be in [0, 1]")
    if penalty_coef < 0:
        raise ValueError("penalty_coef must be >= 0")
    actions = actions.reshape(-1).to(dtype=torch.long)
    if actions.numel() == 0:
        raise ValueError("actions must not be empty")
    candidates = [int(value) for value in action_candidates]
    counts = torch.tensor(
        [(actions == candidate).sum().item() for candidate in candidates],
        dtype=torch.float32,
        device=actions.device,
    )
    probabilities = counts / counts.sum().clamp(min=1.0)
    nonzero = probabilities > 0
    entropy = -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
    max_entropy = math.log(len(candidates)) if len(candidates) > 1 else 1.0
    normalized_entropy = entropy / max_entropy
    shortfall = torch.clamp(
        torch.tensor(float(min_normalized_entropy), dtype=torch.float32, device=actions.device) - normalized_entropy,
        min=0.0,
    )
    return shortfall * float(penalty_coef)
