"""Stage 2 attention-width latency LUT and exact budget allocation.

The LUT is profiled on the Stage 1 dense structure at batch 16; predictions are
additive deltas over an uncut baseline and are design estimates, not measurements.
The allocator solves an exact dynamic program over (qk width, v width) per layer
under the remaining Stage 1 parameter budget.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import nn

from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
)
from rfdetr.models.backbone.encoder_pruning import encoder_macs


class AttentionWidthLatencyLUT:
    """Exact (block, kind, width) lookup and baseline-anchored latency prediction."""

    _CONTEXT_KEYS = (
        "device", "input_shape", "batch_size", "precision", "allow_tf32",
        "cudnn_benchmark", "scope", "statistic", "structure_fingerprint",
    )
    _KINDS = ("qk", "v")

    def __init__(self, payload: Mapping[str, object]):
        context = payload.get("context")
        baseline = payload.get("baseline")
        entries = payload.get("entries")
        if (not isinstance(context, Mapping) or not isinstance(baseline, Mapping)
                or not isinstance(entries, list) or not entries):
            raise ValueError("Attention LUT needs a context, a baseline, and nonempty entries")
        self.context = dict(context)
        self.device_name = self.context.get("device_name")
        self.baseline: dict[str, float] = {}
        for name in ("mean_ms", "p50_ms"):
            value = baseline.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Attention LUT baseline has invalid {name}")
            self.baseline[name] = float(value)
        self.entries: dict[tuple[int, str, int], dict[str, object]] = {}
        for row in entries:
            if not isinstance(row, Mapping):
                raise ValueError("Attention LUT entries must be objects")
            block, kind, width = row.get("block"), row.get("kind"), row.get("width")
            if (type(block) is not int or block < 0 or kind not in self._KINDS
                    or type(width) is not int or width <= 0):
                raise ValueError("Attention LUT needs block>=0, kind in {qk,v}, width>0")
            key = (block, kind, width)
            if key in self.entries:
                raise ValueError(f"Duplicate attention LUT point: {key}")
            for name in ("mean_ms", "p50_ms"):
                value = row.get(name)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Attention LUT point {key} has invalid {name}")
            self.entries[key] = dict(row)

    @classmethod
    def load(cls, path: str | Path) -> "AttentionWidthLatencyLUT":
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(payload)

    def validate_context(self, expected: Mapping[str, object], device_name: str | None = None) -> None:
        mismatches = {
            key: (expected.get(key), self.context.get(key))
            for key in self._CONTEXT_KEYS
            if key in expected and expected.get(key) != self.context.get(key)
        }
        if device_name is not None and self.device_name != device_name:
            mismatches["device_name"] = (device_name, self.device_name)
        if mismatches:
            raise ValueError(f"Attention LUT context differs from the run configuration: {mismatches}")

    def value(self, block: int, kind: str, width: int, statistic: str) -> float:
        if statistic not in {"mean_ms", "p50_ms"}:
            raise ValueError("LUT statistic must be mean_ms or p50_ms")
        if kind not in self._KINDS:
            raise ValueError("LUT kind must be 'qk' or 'v'")
        row = self.entries.get((block, kind, width))
        if row is None:
            raise ValueError(f"Attention LUT has no exact point for block={block}, kind={kind}, width={width}")
        return float(row[statistic])

    def delta(self, block: int, kind: str, width: int, original_width: int,
              statistic: str = "mean_ms") -> float:
        """Latency change at ``width`` relative to ``original_width`` (negative = saved)."""
        return (self.value(block, kind, int(width), statistic)
                - self.value(block, kind, int(original_width), statistic))

    def predict(self, qk_widths: Sequence[int], v_widths: Sequence[int],
                original_qk: int, original_v: int, statistic: str = "mean_ms") -> float:
        """Additive prediction: uncut baseline plus per-layer, per-kind deltas."""
        if statistic not in {"mean_ms", "p50_ms"}:
            raise ValueError("LUT statistic must be mean_ms or p50_ms")
        if len(qk_widths) != len(v_widths) or not qk_widths:
            raise ValueError("QK and V width lists must be nonempty and aligned")
        prediction = self.baseline[statistic]
        for block, (wq, wv) in enumerate(zip(qk_widths, v_widths)):
            prediction += self.delta(block, "qk", int(wq), int(original_qk), statistic)
            prediction += self.delta(block, "v", int(wv), int(original_v), statistic)
        if not math.isfinite(prediction) or prediction <= 0:
            raise ValueError(f"Attention LUT produced a nonpositive/nonfinite prediction: {prediction}")
        return prediction


def attention_unit_costs(backbone: nn.Module) -> dict[str, int]:
    """Parameters per (head, channel) attention unit: QK pair and V/O pair."""
    costs: dict[str, int] | None = None
    for block, layer in enumerate(backbone.encoder.layer):
        attn = layer.attention.attention
        dense = layer.attention.output.dense
        qk = (attn.query.in_features + int(attn.query.bias is not None)
              + attn.key.in_features + int(attn.key.bias is not None))
        v = (attn.value.in_features + int(attn.value.bias is not None)
             + dense.weight.shape[0])
        current = {"qk": qk, "v": v}
        if costs is None:
            costs = current
        elif costs != current:
            raise ValueError(f"Attention unit costs differ at block {block}")
    if costs is None:
        raise ValueError("Backbone has no encoder layers")
    return costs


def option_sensitivity(order: Sequence[Sequence[int]], taylor: torch.Tensor,
                       width_grid: Sequence[int]) -> dict[int, float]:
    """First-order cost S(w) of pruning to width w under a per-head score order.

    ``order[h]`` lists channel indices sorted by ascending score (pruned first).
    ``S(w)`` sums the squared Taylor terms of the ``width - w`` lowest channels
    of every head.
    """
    if taylor.ndim != 2 or taylor.shape[0] != len(order):
        raise ValueError("taylor must be [heads, width] aligned with order")
    width = taylor.shape[1]
    index = torch.as_tensor([list(row) for row in order], dtype=torch.long)
    if index.shape != taylor.shape or any(
            sorted(row) != list(range(width)) for row in index.tolist()):
        raise ValueError("order must be a per-head permutation of channel indices")
    cumulative = taylor.detach().float().gather(1, index).cumsum(dim=1)
    sensitivity = {}
    for raw in width_grid:
        w = int(raw)
        if not 0 <= w <= width:
            raise ValueError(f"width grid point {w} outside [0, {width}]")
        removed = width - w
        sensitivity[w] = float(cumulative[:, removed - 1].sum()) if removed else 0.0
    return sensitivity


def _check_sensitivities(sens_qk: Sequence[Mapping[int, float]],
                         sens_v: Sequence[Mapping[int, float]],
                         widths: Sequence[int]) -> int:
    if not sens_qk or len(sens_qk) != len(sens_v):
        raise ValueError("QK and V sensitivity lists must be nonempty and aligned")
    for block, (sq, sv) in enumerate(zip(sens_qk, sens_v)):
        for name, sens in (("sens_qk", sq), ("sens_v", sv)):
            if not isinstance(sens, Mapping) or set(sens) != set(widths):
                raise ValueError(f"{name}[{block}] must map every grid width to a cost")
    return len(sens_qk)


def allocate_attention_budget(
    lut: AttentionWidthLatencyLUT,
    sens_qk: Sequence[Mapping[int, float]],
    sens_v: Sequence[Mapping[int, float]],
    budget_params: int,
    unit_costs: Mapping[str, int],
    heads: int,
    step: int,
    min_width: int,
    original_width: int,
    gamma_cfg: float,
    baseline_ms: float,
    mode: str = "objective",
    couple_qk_v: bool = False,
) -> dict[str, object]:
    """Exact DP allocation of the parameter budget over per-layer (qk, v) widths.

    Each layer picks one width per kind on the ``min_width..original_width`` step
    grid; removing one group = ``heads * step`` units of one kind. The objective
    is total LUT latency saved minus ``gamma`` times total Taylor sensitivity,
    with ``gamma = gamma_cfg * max_possible_latency_gain / max_possible_sensitivity``.
    Modes: ``objective`` (default), ``latency_only`` (gamma=0), and
    ``sensitivity_only`` (lexicographic: spend as many groups as possible, then
    minimize sensitivity).
    """
    if mode not in {"objective", "latency_only", "sensitivity_only"}:
        raise ValueError("mode must be 'objective', 'latency_only', or 'sensitivity_only'")
    if (heads < 1 or step < 1 or min_width < 1 or min_width > original_width
            or (original_width - min_width) % step or budget_params < 0
            or not math.isfinite(float(baseline_ms)) or baseline_ms <= 0
            or not math.isfinite(float(gamma_cfg)) or gamma_cfg < 0):
        raise ValueError("Allocation grid, budget, baseline, or gamma_cfg is invalid")
    widths = list(range(original_width, min_width - 1, -step))
    layers = _check_sensitivities(sens_qk, sens_v, widths)
    cost_qk = int(unit_costs["qk"]) * heads * step
    cost_v = int(unit_costs["v"]) * heads * step
    max_groups_qk = budget_params // cost_qk
    max_groups_v = budget_params // cost_v

    max_gain, max_sens = 0.0, 0.0
    for block in range(layers):
        max_gain += (-lut.delta(block, "qk", min_width, original_width)
                     - lut.delta(block, "v", min_width, original_width))
        max_sens += float(sens_qk[block][min_width]) + float(sens_v[block][min_width])
    gamma = float(gamma_cfg) * (max_gain / max_sens) if max_sens > 0 else 0.0
    if mode == "latency_only":
        gamma = 0.0
    sens_bonus = max_sens + 1.0

    options = []
    for block in range(layers):
        block_options = []
        qk_delta = {w: lut.delta(block, "qk", w, original_width) for w in widths}
        v_delta = {w: lut.delta(block, "v", w, original_width) for w in widths}
        for wq in widths:
            for wv in ((wq,) if couple_qk_v else widths):
                groups_q = (original_width - wq) // step
                groups_v = (original_width - wv) // step
                gain = -qk_delta[wq] - v_delta[wv]
                sens = float(sens_qk[block][wq]) + float(sens_v[block][wv])
                if mode == "sensitivity_only":
                    value = sens_bonus * (groups_q + groups_v) - sens
                else:
                    value = gain - gamma * sens
                block_options.append((groups_q, groups_v, value, wq, wv, gain, sens))
        options.append(block_options)

    infinity = float("inf")
    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    parents: list[dict[tuple[int, int], tuple[tuple[int, int], tuple]]] = []
    for block_options in options:
        updated: dict[tuple[int, int], float] = {}
        parent: dict[tuple[int, int], tuple[tuple[int, int], tuple]] = {}
        for (used_q, used_v), value in dp.items():
            for option in block_options:
                gq, gv, gain = option[0], option[1], option[2]
                state = (used_q + gq, used_v + gv)
                if state[0] > max_groups_qk or state[1] > max_groups_v:
                    continue
                if value + gain > updated.get(state, -infinity):
                    updated[state] = value + gain
                    parent[state] = ((used_q, used_v), option)
        dp = updated
        parents.append(parent)
    feasible = [state for state in dp if state[0] * cost_qk + state[1] * cost_v <= budget_params]
    if not feasible:
        raise ValueError("No attention width allocation fits the parameter budget")
    best = max(feasible, key=lambda state: dp[state])
    qk_widths, v_widths = [0] * layers, [0] * layers
    state = best
    for block in range(layers - 1, -1, -1):
        previous, option = parents[block][state]
        qk_widths[block], v_widths[block] = option[3], option[4]
        state = previous
    parameters_used = best[0] * cost_qk + best[1] * cost_v
    predicted = lut.predict(qk_widths, v_widths, original_width, original_width)
    return {
        "mode": mode,
        "gamma": gamma,
        "gamma_cfg": float(gamma_cfg),
        "qk_widths": qk_widths,
        "v_widths": v_widths,
        "groups": {"qk": best[0], "v": best[1]},
        "parameters_used": parameters_used,
        "budget_params": int(budget_params),
        "predicted_mean_ms": predicted,
        "predicted_ratio": predicted / float(baseline_ms),
        "objective": dp[best],
        "couple_qk_v": bool(couple_qk_v),
        "evidence": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
    }


def uniform_allocation(
    lut: AttentionWidthLatencyLUT,
    layers: int,
    budget_params: int,
    unit_costs: Mapping[str, int],
    heads: int,
    step: int,
    min_width: int,
    original_width: int,
    baseline_ms: float,
    couple_qk_v: bool = False,
) -> dict[str, object]:
    """Control allocation: remove groups round-robin over (layer, kind) until the
    budget is exhausted or every width reaches ``min_width``. When ``couple_qk_v``
    is set a layer's QK and V groups are only removed together."""
    if layers < 1:
        raise ValueError("uniform_allocation needs at least one layer")
    cost_qk = int(unit_costs["qk"]) * heads * step
    cost_v = int(unit_costs["v"]) * heads * step
    qk_widths = [int(original_width)] * layers
    v_widths = [int(original_width)] * layers
    remaining = int(budget_params)
    groups_q, groups_v = 0, 0
    progress = True
    while progress:
        progress = False
        for block in range(layers):
            if couple_qk_v:
                if (qk_widths[block] - step >= min_width
                        and v_widths[block] - step >= min_width
                        and remaining >= cost_qk + cost_v):
                    qk_widths[block] -= step
                    v_widths[block] -= step
                    remaining -= cost_qk + cost_v
                    groups_q += 1
                    groups_v += 1
                    progress = True
                continue
            if qk_widths[block] - step >= min_width and remaining >= cost_qk:
                qk_widths[block] -= step
                remaining -= cost_qk
                groups_q += 1
                progress = True
            if v_widths[block] - step >= min_width and remaining >= cost_v:
                v_widths[block] -= step
                remaining -= cost_v
                groups_v += 1
                progress = True
    predicted = lut.predict(qk_widths, v_widths, original_width, original_width)
    return {
        "mode": "uniform",
        "qk_widths": qk_widths,
        "v_widths": v_widths,
        "groups": {"qk": groups_q, "v": groups_v},
        "parameters_used": groups_q * cost_qk + groups_v * cost_v,
        "budget_params": int(budget_params),
        "predicted_mean_ms": predicted,
        "predicted_ratio": predicted / float(baseline_ms),
        "couple_qk_v": bool(couple_qk_v),
        "evidence": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
    }


def allocation_report(lut: AttentionWidthLatencyLUT,
                      sens_qk: Sequence[Mapping[int, float]],
                      sens_v: Sequence[Mapping[int, float]],
                      budget_params: int,
                      unit_costs: Mapping[str, int],
                      heads: int, step: int, min_width: int,
                      original_width: int, gamma_cfg: float,
                      baseline_ms: float,
                      couple_qk_v: bool = False) -> dict[str, object]:
    """Main objective allocation plus the three controls."""
    common = dict(lut=lut, sens_qk=sens_qk, sens_v=sens_v, budget_params=budget_params,
                  unit_costs=unit_costs, heads=heads, step=step, min_width=min_width,
                  original_width=original_width, gamma_cfg=gamma_cfg, baseline_ms=baseline_ms,
                  couple_qk_v=couple_qk_v)
    return {
        "objective": allocate_attention_budget(**common, mode="objective"),
        "latency_only": allocate_attention_budget(**common, mode="latency_only"),
        "sensitivity_only": allocate_attention_budget(**common, mode="sensitivity_only"),
        "uniform": uniform_allocation(lut, len(sens_qk), budget_params, unit_costs,
                                      heads, step, min_width, original_width, baseline_ms,
                                      couple_qk_v=couple_qk_v),
    }


class WeightedMultiBatchAttentionLUT:
    """Weighted adapter over per-batch attention LUTs for the single-LUT DP interface.

    ``delta`` is ``sum_b w_b * delta_b / baseline_b`` and ``predict`` the weighted
    mean ratio, so callers pass ``baseline_ms=1.0``. ``ratios()`` stays the
    unweighted per-batch view used for target checking.
    """

    def __init__(self, luts: Mapping[int, AttentionWidthLatencyLUT],
                 weights: Mapping[int, float] | None = None):
        if not luts:
            raise ValueError("At least one attention LUT is required")
        self.luts = {int(b): lut for b, lut in luts.items()}
        if weights is None:
            weights = {b: 1.0 for b in self.luts}
        if set(int(b) for b in weights) != set(self.luts):
            raise ValueError("Weights must cover exactly the LUT batch keys")
        total = 0.0
        self.weights: dict[int, float] = {}
        for batch in self.luts:
            value = float(weights[batch])
            if not math.isfinite(value) or value < 0:
                raise ValueError("Batch weights must be finite and nonnegative")
            self.weights[batch] = value
            total += value
        if total <= 0:
            raise ValueError("Batch weights must have a positive sum")
        self.weights = {b: value / total for b, value in self.weights.items()}
        self.baseline = {"mean_ms": 1.0, "p50_ms": 1.0}

    def delta(self, block: int, kind: str, width: int, original_width: int,
              statistic: str = "mean_ms") -> float:
        return sum(self.weights[batch] * lut.delta(block, kind, width, original_width, statistic)
                   / lut.baseline[statistic] for batch, lut in self.luts.items())

    def predict(self, qk_widths: Sequence[int], v_widths: Sequence[int],
                original_qk: int, original_v: int, statistic: str = "mean_ms") -> float:
        ratios = self.ratios(qk_widths, v_widths, original_qk, original_v, statistic)
        return sum(self.weights[batch] * ratio for batch, ratio in ratios.items())

    def ratios(self, qk_widths: Sequence[int], v_widths: Sequence[int],
               original_qk: int, original_v: int, statistic: str = "mean_ms") -> dict[int, float]:
        return {batch: lut.predict(qk_widths, v_widths, original_qk, original_v, statistic)
                / lut.baseline[statistic] for batch, lut in self.luts.items()}


class NormalizedMultiBatchAttentionLUT(WeightedMultiBatchAttentionLUT):
    """Equal-weight adapter: the batch-mean latency ratio over all batches."""

    def __init__(self, luts: Mapping[int, AttentionWidthLatencyLUT]):
        super().__init__(luts)


def allocate_latency_constrained(
    luts: Mapping[int, AttentionWidthLatencyLUT],
    target_ratio_b: Mapping[int, float],
    sens_qk: Sequence[Mapping[int, float]],
    sens_v: Sequence[Mapping[int, float]],
    budget_params: int,
    unit_costs: Mapping[str, int],
    heads: int,
    step: int,
    min_width: int,
    original_width: int,
    gamma_max: float = 1e3,
    iterations: int = 40,
    couple_qk_v: bool = False,
    weight_iterations: int = 12,
) -> dict[str, object]:
    """Minimum-sensitivity allocation whose per-batch LUT ratios meet the targets.

    Bisection on ``gamma_cfg`` of the exact objective DP: larger gamma trades
    latency gain for lower sensitivity, so the largest feasible gamma is kept.
    Ratios are relative to each LUT baseline (the Stage 1 model). Because the DP
    optimizes a weighted batch mean, each solve tries several weight vectors —
    warm start, equal weights, one-hot poles, then multiplicative-weights updates
    that push weight onto the currently worst batch — and keeps the first plan
    meeting every target (or the minimum worst-excess one).
    """
    batches = sorted(int(b) for b in luts)
    eta = 1.0
    base = dict(sens_qk=sens_qk, sens_v=sens_v, budget_params=budget_params,
                unit_costs=unit_costs, heads=heads, step=step, min_width=min_width,
                original_width=original_width, baseline_ms=1.0, couple_qk_v=couple_qk_v)

    def solve(gamma_cfg: float, mode: str, weights: Mapping[int, float]) -> dict[str, object]:
        adapter = WeightedMultiBatchAttentionLUT(luts, weights)
        result = allocate_attention_budget(lut=adapter, gamma_cfg=gamma_cfg, mode=mode, **base)
        ratios = adapter.ratios(result["qk_widths"], result["v_widths"], original_width, original_width)
        excess = max(ratios[b] - float(target_ratio_b[b]) for b in ratios)
        result["predicted_ratio_b"] = {str(b): r for b, r in ratios.items()}
        result["meets_targets"] = excess <= 0.0
        result["worst_excess"] = excess
        result["batch_weights"] = {str(b): adapter.weights[b] for b in batches}
        return result

    def adaptive(gamma_cfg: float, mode: str,
                 warm: Mapping[int, float] | None = None) -> dict[str, object]:
        equal = {b: 1.0 / len(batches) for b in batches}
        candidates: list[dict[int, float]] = []
        if warm is not None:
            warm = {int(b): float(w) for b, w in warm.items()}
            candidates.append({b: float(warm[b]) for b in batches})
        candidates.append(equal)
        candidates.extend({b: 1.0 if b == pole else 0.0 for b in batches} for pole in batches)
        best: dict[str, object] | None = None
        last_ratios: dict[str, float] | None = None
        seen: set[tuple[float, ...]] = set()

        def attempt(weights: Mapping[int, float]) -> bool:
            nonlocal best, last_ratios
            key = tuple(round(float(weights[b]), 9) for b in batches)
            if key in seen:
                return False
            seen.add(key)
            result = solve(gamma_cfg, mode, weights)
            last_ratios = result["predicted_ratio_b"]
            if best is None or result["worst_excess"] < best["worst_excess"]:
                best = result
            return bool(result["meets_targets"])

        for weights in candidates:
            if attempt(weights):
                return best
        current = dict(equal)
        for _ in range(int(weight_iterations)):
            ratios = last_ratios or best["predicted_ratio_b"]
            excess_b = {b: max(float(ratios[str(b)]) - float(target_ratio_b[b]), 0.0)
                        for b in batches}
            max_excess = max(excess_b.values())
            updated = {b: current[b] * math.exp(eta * excess_b[b] / max(max_excess, 1e-12))
                       for b in batches}
            total = sum(updated.values())
            current = {b: value / total for b, value in updated.items()}
            if attempt(current):
                return best
        return best

    fastest = adaptive(0.0, "latency_only")
    if not fastest["meets_targets"]:
        slack = 0.005
        max_excess = float(fastest["worst_excess"]) + slack
        fast_weights = {int(b): float(w) for b, w in fastest["batch_weights"].items()}
        low, high, best_unreach = 0.0, min(float(gamma_max), 2.0), fastest
        for _ in range(min(int(iterations), 20)):
            mid = (low + high) / 2.0
            candidate = solve(mid, "objective", fast_weights)
            if float(candidate["worst_excess"]) <= max_excess:
                low, best_unreach = mid, candidate
            else:
                high = mid
        best_unreach.update({"mode": "latency_constrained", "status": "TARGET_UNREACHABLE",
                             "target_ratio_b": {str(b): float(v) for b, v in target_ratio_b.items()}})
        return best_unreach
    best = adaptive(float(gamma_max), "objective", warm=fastest["batch_weights"])
    if not best["meets_targets"]:
        low, high, best = 0.0, float(gamma_max), fastest
        for _ in range(int(iterations)):
            mid = (low + high) / 2
            candidate = adaptive(mid, "objective", warm=best["batch_weights"])
            if candidate["meets_targets"]:
                low, best = mid, candidate
            else:
                high = mid
    best.update({"mode": "latency_constrained", "status": "TARGET_REACHED",
                 "target_ratio_b": {str(b): float(v) for b, v in target_ratio_b.items()}})
    return best


def _backbone(root: nn.Module) -> WindowedDinov2WithRegistersBackbone:
    matches = [m for m in root.modules() if isinstance(m, WindowedDinov2WithRegistersBackbone)]
    if len(matches) != 1:
        raise ValueError(f"Expected one windowed DINOv2 backbone, found {len(matches)}")
    return matches[0]


def attention_mac_reduction_estimate(root: nn.Module, image_size: tuple[int, int],
                                     qk_widths: Sequence[int],
                                     v_widths: Sequence[int]) -> dict[str, object]:
    """Analytical covered-MACs after attention pruning (estimate, not a measurement).

    Projection MACs scale linearly with per-head width (Q,K ∝ qk width; V,O ∝ v
    width); attention-score MACs scale with qk width and weighted-value MACs with
    v width. Other covered terms (patch projection, MLP) are unchanged.
    """
    stats = encoder_macs(root, image_size)
    blocks = stats["blocks"]
    backbone = _backbone(root)
    if len(blocks) != len(list(qk_widths)) or len(blocks) != len(list(v_widths)):
        raise ValueError("qk_widths/v_widths must match the number of executed Encoder blocks")
    estimated = float(stats["patch_projection_macs"])
    for row, layer, wq, wv in zip(blocks, backbone.encoder.layer, qk_widths, v_widths):
        attn = layer.attention.attention
        hidden = attn.query.in_features
        heads = attn.num_attention_heads
        oq, ov = attn.qk_head_size, attn.value_head_size
        if not (1 <= int(wq) <= oq and 1 <= int(wv) <= ov):
            raise ValueError(f"Block {row['block']} widths must lie within the original heads")
        sequences, tokens = row["sequences"], row["tokens_per_sequence"]
        projection = sequences * tokens * hidden * heads * (2 * int(wq) + 2 * int(wv))
        score = row["attention_score_macs"] * int(wq) / oq
        weighted_value = row["weighted_value_macs"] * int(wv) / ov
        estimated += projection + score + weighted_value + row["mlp_macs"]
    total = float(stats["covered_macs"])
    return {
        "covered_macs_original": total,
        "covered_macs_estimated": estimated,
        "mac_reduction_ratio": (total - estimated) / total,
        "evidence": "ESTIMATE",
    }
