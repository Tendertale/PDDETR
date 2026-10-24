"""Pure diagnostic functions for Encoder Stage 1 (D2-D5).

No file I/O and no config parsing here; callers supply tensors, backbones and
detectors. All statistics accumulate in float64.
"""

import copy
import math
from dataclasses import dataclass
import random
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from rfdetr.models.backbone.encoder_pruning import _backbone


TAP_SEGMENTS: dict[str, list[int]] = {
    "S1": [0, 1, 2], "S2": [3, 4, 5], "S3": [6, 7, 8], "S4": [9, 10, 11],
}


def capture_block_outputs(backbone) -> tuple[dict[int, torch.Tensor], list]:
    """Hook every ``backbone.encoder.layer[i]`` and store ``output[0]`` (the
    residual stream before the backbone layernorm, in window layout).
    Returns (store, handles); the caller removes the handles."""
    store: dict[int, torch.Tensor] = {}
    handles = []
    for index, layer in enumerate(backbone.encoder.layer):
        def capture(_module, _inputs, output, i=index):
            store[i] = output[0].detach()
        handles.append(layer.register_forward_hook(capture))
    return store, handles


def capture_mlp_inputs(backbone, blocks: Sequence[int]) -> tuple[dict[int, torch.Tensor], list]:
    """Forward-pre hooks on ``layer[i].mlp`` saving the norm2 output that feeds
    the MLP. Used by D5 ridge/bias compensation."""
    store: dict[int, torch.Tensor] = {}
    handles = []
    for block in blocks:
        def capture(_module, inputs, i=int(block)):
            store[i] = inputs[0].detach()
        handles.append(backbone.encoder.layer[int(block)].mlp.register_forward_pre_hook(capture))
    return store, handles


def _channel_last(student: torch.Tensor, teacher: torch.Tensor,
                  token_dim_last: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (N, C) float64 views; the channel axis is C in both layouts."""
    s = student.detach().to(torch.float64)
    t = teacher.detach().to(torch.float64)
    if s.shape != t.shape:
        raise ValueError(f"Student/teacher shapes differ: {tuple(s.shape)} vs {tuple(t.shape)}")
    if s.ndim < 2:
        raise ValueError("Expected at least a channel and a token dimension")
    if token_dim_last:
        return s.reshape(-1, s.shape[-1]), t.reshape(-1, t.shape[-1])
    return s.reshape(s.shape[0], -1).T, t.reshape(t.shape[0], -1).T


def decompose_error(student: torch.Tensor, teacher: torch.Tensor,
                    token_dim_last: bool) -> dict:
    """Split the student/teacher error into a per-channel mean-shift part and a
    structural residual.

    ``token_dim_last=True`` treats the last axis as channels (block outputs
    ``(tokens, C)``); ``False`` treats the first axis as channels and the rest
    as tokens (tap outputs ``(C, H, W)``).
    """
    s, t = _channel_last(student, teacher, token_dim_last)
    e = s - t
    n = e.shape[0]
    mu = e.mean(dim=0)
    error_energy = float(e.square().sum())
    mean_energy = n * float(mu.square().sum())
    residual_energy = max(error_energy - mean_energy, 0.0)
    teacher_energy = float(t.square().sum())
    eps = 1e-12
    mean_fraction = mean_energy / error_energy if error_energy > 0 else 0.0
    s_flat, t_flat = s.reshape(-1), t.reshape(-1)
    both_zero = not torch.any(s_flat) and not torch.any(t_flat)
    cosine = 1.0 if both_zero else float(
        torch.nn.functional.cosine_similarity(s_flat, t_flat, dim=0, eps=1e-12))
    return {
        "rel_mse": error_energy / max(teacher_energy, eps),
        "nrmse": math.sqrt(error_energy) / max(math.sqrt(teacher_energy), eps),
        "cosine": cosine,
        "mean_fraction": min(mean_fraction, 1.0),
        "residual_fraction": max(1.0 - mean_fraction, 0.0),
        "residual_energy": residual_energy,
    }


def _foreground_cells(height: int, width: int, boxes_cxcywh: torch.Tensor | None) -> torch.Tensor:
    """Boolean (H, W) mask of cells covered by any normalized cxcywh box;
    equivalent to ``_foreground_map(..., fg_weight=1) > 1``."""
    mask = torch.zeros((height, width), dtype=torch.bool)
    if boxes_cxcywh is None or boxes_cxcywh.numel() == 0:
        return mask
    for box in boxes_cxcywh.detach().float().cpu().tolist():
        cx, cy, bw, bh = box
        x0 = min(width - 1, max(0, math.floor((cx - bw / 2) * width)))
        x1 = min(width, max(x0 + 1, math.ceil((cx + bw / 2) * width)))
        y0 = min(height - 1, max(0, math.floor((cy - bh / 2) * height)))
        y1 = min(height, max(y0 + 1, math.ceil((cy + bh / 2) * height)))
        mask[y0:y1, x0:x1] = True
    return mask


def fg_bg_rel_mse(student: torch.Tensor, teacher: torch.Tensor,
                  boxes_cxcywh: torch.Tensor | None) -> dict:
    """Foreground/background relative MSE on a tap output (C, H, W)."""
    if student.shape != teacher.shape or student.ndim != 3:
        raise ValueError("fg_bg_rel_mse expects equal (C, H, W) tensors")
    s = student.detach().to(torch.float64)
    t = teacher.detach().to(torch.float64)
    mask = _foreground_cells(int(s.shape[-2]), int(s.shape[-1]), boxes_cxcywh).to(s.device)
    error_map = (s - t).square().sum(dim=0)
    teacher_map = t.square().sum(dim=0)
    eps = 1e-12
    rel_fg = float(error_map[mask].sum() / teacher_map[mask].sum().clamp_min(eps)) if mask.any() else None
    rel_bg = (float(error_map[~mask].sum() / teacher_map[~mask].sum().clamp_min(eps))
              if (~mask).any() else None)
    return {"rel_mse_fg": rel_fg, "rel_mse_bg": rel_bg,
            "fg_cell_fraction": float(mask.float().mean())}


def swap_blocks(target_detector: nn.Module, donor_detector: nn.Module,
                blocks: Sequence[int]) -> None:
    """Replace ``target`` encoder.layer[i] with deepcopies of the donor's.
    Fixed structure (heads, qk/v widths, hidden size) must match; MLP width may
    differ."""
    target_backbone = _backbone(target_detector)
    donor_backbone = _backbone(donor_detector)
    layers = target_backbone.encoder.layer
    for index in blocks:
        index = int(index)
        if not 0 <= index < len(layers):
            raise ValueError(f"Invalid 0-based block index: {index}")
        target_attn = layers[index].attention.attention
        donor_attn = donor_backbone.encoder.layer[index].attention.attention
        if (target_attn.num_attention_heads != donor_attn.num_attention_heads
                or target_attn.qk_head_size != donor_attn.qk_head_size
                or target_attn.value_head_size != donor_attn.value_head_size):
            raise ValueError(f"Attention structure differs at block {index}")
        layers[index] = copy.deepcopy(donor_backbone.encoder.layer[index])


def control_keep_indices(source_backbone, widths: Sequence[int], method: str,
                         seed: int | None = None,
                         act_norms: dict[int, torch.Tensor] | None = None,
                         given_plan: Mapping | None = None) -> dict[int, dict[str, list[int]]]:
    """Stage 1 dense plan {block: {"mlp": keep}} for one control method.

    ``random`` samples without replacement per layer; ``magnitude`` keeps the
    top ``||fc1.weight[j,:]|| * ||fc2.weight[:,j]||`` channels; ``wanda`` keeps
    the top ``||fc2.weight[:,j]|| * act_norms[block][j]`` channels where
    ``act_norms`` are per-channel L2 norms of the post-GELU activations on the
    calibration set; ``given`` copies ``given_plan``. Indices are ascending and
    exactly ``widths[i]`` wide, so the result feeds build_stage1_dense_model.
    """
    if method not in {"random", "magnitude", "wanda", "given"}:
        raise ValueError(f"Unknown control method: {method}")
    layers = source_backbone.encoder.layer
    if len(widths) != len(layers):
        raise ValueError("widths must cover every Encoder block")
    plan: dict[int, dict[str, list[int]]] = {}
    for block, layer in enumerate(layers):
        width = int(widths[block])
        full = int(layer.mlp.fc1.out_features)
        if not 1 <= width <= full:
            raise ValueError(f"Control width {width} out of range at block {block}")
        if method == "given":
            if not isinstance(given_plan, Mapping):
                raise ValueError("method='given' requires given_plan")
            spec = given_plan.get(block, given_plan.get(str(block)))
            keep = [int(v) for v in spec["mlp"]]
        elif method == "random":
            keep = random.Random((seed or 0) + block).sample(range(full), width)
        else:
            fc1_rows = layer.mlp.fc1.weight.detach().float().norm(dim=1)
            fc2_cols = layer.mlp.fc2.weight.detach().float().norm(dim=0)
            if method == "magnitude":
                score = fc1_rows * fc2_cols
            else:
                if act_norms is None or block not in act_norms:
                    raise ValueError("method='wanda' requires per-block activation norms")
                score = fc2_cols * act_norms[block].detach().float().to(fc2_cols.device)
            keep = torch.topk(score, width).indices.tolist()
        keep = sorted(set(keep))
        if len(keep) != width:
            raise ValueError(f"Control plan at block {block} does not keep {width} channels")
        if any(index < 0 or index >= full for index in keep):
            raise ValueError(f"Control plan index out of range at block {block}")
        plan[block] = {"mlp": keep}
    return plan


@dataclass
class RidgeStats:
    """float64 accumulators for the augmented ridge solve of D5."""
    gram: torch.Tensor          # (k+1, k+1), augmented with a constant-1 column
    cross: torch.Tensor         # (k+1, hidden)
    count: int
    removed_mean: torch.Tensor  # (r,), running mean of removed-channel activations


def accumulate_mlp_stats(stats: RidgeStats | None, x_norm2: torch.Tensor,
                         src_fc1: nn.Linear, src_fc2: nn.Linear,
                         activation: nn.Module, keep: torch.Tensor,
                         removed: torch.Tensor,
                         target: torch.Tensor | None) -> RidgeStats:
    """Accumulate the ridge normal equations for one layer.

    ``h_full = activation(src_fc1(x_norm2))``; the regression target is
    ``src_fc2(h_full)`` (local mode, ``target=None``) or a caller-supplied
    teacher MLP output. ``h_keep`` augmented by a constant column builds the
    (k+1) Gram and cross matrices."""
    x = x_norm2.detach().to(torch.float64).reshape(-1, x_norm2.shape[-1])
    h_full = activation(torch.nn.functional.linear(
        x, src_fc1.weight.detach().to(torch.float64),
        None if src_fc1.bias is None else src_fc1.bias.detach().to(torch.float64)))
    if target is None:
        y = torch.nn.functional.linear(
            h_full, src_fc2.weight.detach().to(torch.float64),
            None if src_fc2.bias is None else src_fc2.bias.detach().to(torch.float64))
    else:
        y = target.detach().to(torch.float64).reshape(-1, target.shape[-1])
        if y.shape[0] != x.shape[0]:
            raise ValueError("Teacher target token count differs from the student input")
    keep = keep.to(h_full.device, dtype=torch.long)
    removed = removed.to(h_full.device, dtype=torch.long)
    h_keep = h_full[:, keep]
    design = torch.cat([h_keep, torch.ones((h_keep.shape[0], 1), dtype=h_full.dtype,
                                           device=h_full.device)], dim=1)
    batch = x.shape[0]
    if stats is None:
        hidden = int(y.shape[-1])
        stats = RidgeStats(
            gram=torch.zeros((design.shape[1], design.shape[1]), dtype=torch.float64,
                             device=design.device),
            cross=torch.zeros((design.shape[1], hidden), dtype=torch.float64,
                              device=design.device),
            count=0,
            removed_mean=torch.zeros((int(removed.numel()),), dtype=torch.float64,
                                     device=h_full.device))
    stats.gram += design.T @ design
    stats.cross += design.T @ y
    if removed.numel():
        removed_sum = h_full[:, removed].sum(dim=0)
        stats.removed_mean = (stats.removed_mean * stats.count + removed_sum) / (stats.count + batch)
    stats.count += batch
    return stats


def solve_bias_only(src_fc2: nn.Linear, keep: torch.Tensor, removed: torch.Tensor,
                    removed_mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W' = W2[:, keep]; b' = b2 + W2[:, removed] @ removed_mean. fp32 out."""
    w2 = src_fc2.weight.detach().to(torch.float64)
    b2 = src_fc2.bias.detach().to(torch.float64)
    keep = keep.to(w2.device, dtype=torch.long)
    removed = removed.to(w2.device, dtype=torch.long)
    bias = b2 + w2[:, removed] @ removed_mean.detach().to(torch.float64)
    return w2[:, keep].float(), bias.float()


def solve_ridge(stats: RidgeStats, lam_rel: float) -> tuple[torch.Tensor, torch.Tensor]:
    """lam = lam_rel * mean(diag(gram[:k,:k])); the bias column is not
    regularized. Returns (W' (hidden,k), b' (hidden,)) in fp32."""
    k = stats.gram.shape[0] - 1
    lam = float(lam_rel) * float(stats.gram[:k, :k].diagonal().mean())
    penalty = torch.eye(k + 1, dtype=stats.gram.dtype, device=stats.gram.device)
    penalty[k, k] = 0.0
    theta = torch.linalg.solve(stats.gram + lam * penalty, stats.cross)
    return theta[:k].T.float(), theta[k].float()
