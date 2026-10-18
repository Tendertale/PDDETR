"""Pre-run Stage 1 feasibility: LUT latency floors and MAC reduction estimates.

Pure computation over the measured MLP-width LUT and the analytical MAC model.
Every returned value is a design prediction/estimate, not a measurement.
"""

from collections.abc import Mapping, Sequence

from torch import nn

from rfdetr.models.backbone.encoder_iterative import MLPWidthLatencyLUT
from rfdetr.models.backbone.encoder_pruning import encoder_macs


def lut_floor_by_width(lut: MLPWidthLatencyLUT, original_widths: Sequence[int],
                       min_width: int, step: int, baseline_ms: float) -> dict:
    """LUT prediction when every layer is cut down to ``min_width``."""
    min_width, step = int(min_width), int(step)
    if step < 1 or any((int(width) - min_width) % step for width in original_widths):
        raise ValueError("min_width must be reachable from every original width in step units")
    widths = [min_width for _ in original_widths]
    mean = lut.predict_mean(widths, original_widths, baseline_ms)
    p50 = lut.predict_p50(widths, original_widths, baseline_ms)
    return {"widths": widths, "floor_mean_ms": mean, "floor_p50_ms": p50,
            "floor_ratio": mean / float(baseline_ms)}


def lut_floor_by_budget(lut: MLPWidthLatencyLUT, original_widths: Sequence[int],
                        min_width: int, granularity: int, group_cost: int,
                        stage1_cap: int, baseline_ms: float) -> dict:
    """Minimum LUT-predicted latency over width combos within the parameter cap.

    Exact dynamic program: each layer picks a width on the granularity grid,
    each deleted group costs ``group_cost`` parameters, total groups are
    bounded by ``floor(stage1_cap / group_cost)``.
    """
    granularity, group_cost = int(granularity), int(group_cost)
    if granularity < 1 or group_cost < 1 or stage1_cap < 0:
        raise ValueError("granularity, group_cost, and stage1_cap are invalid")
    max_groups = int(stage1_cap) // group_cost
    infinity = float("inf")
    delta = [0.0] + [infinity] * max_groups
    parents = []
    for block, original in enumerate(original_widths):
        original = int(original)
        widths = [w for w in range(int(min_width), original + 1, granularity)]
        if widths[-1] != original:
            widths.append(original)
        options = [((original - w) // granularity, w,
                    lut._value(block, w, "mean_ms") - lut._value(block, original, "mean_ms"))
                   for w in widths]
        updated = [infinity] * (max_groups + 1)
        parent = [None] * (max_groups + 1)
        for used, value in enumerate(delta):
            if value == infinity:
                continue
            for groups, width, change in options:
                total_groups = used + groups
                if total_groups <= max_groups and value + change < updated[total_groups]:
                    updated[total_groups] = value + change
                    parent[total_groups] = (used, width)
        delta = updated
        parents.append(parent)
    best_groups = min(range(max_groups + 1), key=lambda groups: delta[groups])
    if delta[best_groups] == infinity:
        raise ValueError("No legal MLP width combination fits the Stage 1 parameter cap")
    widths = [0] * len(original_widths)
    groups = best_groups
    for block in range(len(parents) - 1, -1, -1):
        previous, width = parents[block][groups]
        widths[block], groups = width, previous
    mean = float(baseline_ms) + delta[best_groups]
    return {"best_widths": widths, "groups_used": best_groups,
            "parameters_used": best_groups * group_cost,
            "floor_mean_ms": mean, "floor_ratio": mean / float(baseline_ms)}


def mac_reduction_estimate(root: nn.Module, image_size: tuple[int, int],
                           widths: Sequence[int]) -> dict:
    """Analytical covered-MACs at ``widths`` relative to the current structure.

    MLP MACs scale linearly with hidden width; the original per-block width is
    recovered as ``mlp_macs / (sequences * tokens * 2 * hidden)`` where hidden
    appears once in fc1 and once in fc2.
    """
    stats = encoder_macs(root, image_size)
    blocks = stats["blocks"]
    if len(blocks) != len(list(widths)):
        raise ValueError("widths must match the number of executed Encoder blocks")
    removed = 0.0
    for row, width in zip(blocks, widths):
        denominator = row["sequences"] * row["tokens_per_sequence"]
        original = row["mlp_macs"] / (denominator * 2 * 384)
        removed += row["mlp_macs"] * (1.0 - int(width) / original)
    total = float(stats["covered_macs"])
    mlp_total = float(sum(row["mlp_macs"] for row in blocks))
    return {"covered_macs_original": total,
            "covered_macs_at_widths": total - removed,
            "mac_reduction_ratio": removed / total,
            "mlp_macs_share_of_covered": mlp_total / total,
            "evidence": "ESTIMATE"}


def stage2_upper_bound_estimate(stats: Mapping, remaining_parameters: int) -> dict:
    """Estimate the MAC reduction if all remaining budget went to QK/V groups.

    A QK or V/O group costs ~18,480 parameters (six heads x four channels).
    Per channel-head pair a group removes ``2 * tokens * hidden`` projection
    MACs plus ``tokens^2`` score/weighted-value MACs in its layer; the average
    across executed layers is used.
    """
    blocks = stats["blocks"]
    hidden = 384
    per_group = 24 * sum(row["sequences"] * row["tokens_per_sequence"]
                         * (2 * hidden + row["tokens_per_sequence"])
                         for row in blocks) / len(blocks)
    groups = int(remaining_parameters) // 18_480
    removed = groups * per_group
    total = float(stats["covered_macs"])
    return {"remaining_parameters": int(remaining_parameters),
            "qk_or_v_groups": groups,
            "mac_reduction_ratio_est": removed / total,
            "evidence": "ESTIMATE"}
