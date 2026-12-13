"""Pipeline v2 compression-budget allocator (pure computation).

Latency is the primary budget, measured per batch size in one shared context
(device, precision, eager, scope). Parameters and covered MACs are reported as
constraints/structure. Every prediction here is a design estimate built from
additive LUT deltas, not a hardware measurement.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from rfdetr.models.backbone.encoder_attention_budget import AttentionWidthLatencyLUT
from rfdetr.models.backbone.encoder_iterative import MLPWidthLatencyLUT

_BATCH_KEYS = {"batch_size", "input_shape", "structure_fingerprint"}


def _shared_context(context: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in context.items() if key not in _BATCH_KEYS}


class MultiBatchLUT:
    """Per-batch MLP width LUTs (and optionally attention LUTs) in one context."""

    def __init__(self, mlp: Mapping[int, MLPWidthLatencyLUT],
                 attention: Mapping[int, AttentionWidthLatencyLUT] | None = None,
                 original_mlp_width: int = 1536, original_attn_width: int = 64,
                 layers: int = 12):
        if not mlp:
            raise ValueError("MultiBatchLUT needs at least one MLP LUT")
        self.batches = sorted(int(b) for b in mlp)
        self.mlp = {int(b): lut for b, lut in mlp.items()}
        self.attention = {int(b): lut for b, lut in (attention or {}).items()}
        if self.attention and sorted(self.attention) != self.batches:
            raise ValueError("MLP and attention LUTs must cover the same batch sizes")
        self.original_mlp_width = int(original_mlp_width)
        self.original_attn_width = int(original_attn_width)
        self.layers = int(layers)
        reference = None
        for batch in self.batches:
            luts = [self.mlp[batch]] + ([self.attention[batch]] if self.attention else [])
            for lut in luts:
                if int(lut.context.get("batch_size", -1)) != batch:
                    raise ValueError(f"LUT for batch {batch} records batch_size={lut.context.get('batch_size')}")
                shared = _shared_context(lut.context)
                # The attention profiler runs eagerly but older LUTs omitted this field.
                if isinstance(lut, AttentionWidthLatencyLUT) and "execution" not in shared:
                    shared["execution"] = "eager"
                if reference is None:
                    reference = shared
                elif shared != reference:
                    raise ValueError(f"LUT contexts differ beyond batch size: {shared} vs {reference}")
        self.context = reference or {}
        self.t0 = {batch: statistics_mean(
            [self.mlp[batch]._value(block, self.original_mlp_width, "mean_ms")
             for block in range(self.layers)]) for batch in self.batches}

    def mlp_delta(self, batch: int, block: int, width: int) -> float:
        lut = self.mlp[batch]
        return (lut._value(block, int(width), "mean_ms")
                - lut._value(block, self.original_mlp_width, "mean_ms"))

    def attn_delta(self, batch: int, block: int, kind: str, width: int) -> float:
        if not self.attention:
            return 0.0
        return self.attention[batch].delta(block, kind, int(width), self.original_attn_width)

    def ratios(self, mlp_widths: Sequence[int], qk_widths: Sequence[int] | None = None,
               v_widths: Sequence[int] | None = None) -> dict[int, float]:
        qk_widths = list(qk_widths or [self.original_attn_width] * self.layers)
        v_widths = list(v_widths or [self.original_attn_width] * self.layers)
        out = {}
        for batch in self.batches:
            latency = self.t0[batch]
            for block in range(self.layers):
                latency += self.mlp_delta(batch, block, mlp_widths[block])
                latency += self.attn_delta(batch, block, "qk", qk_widths[block])
                latency += self.attn_delta(batch, block, "v", v_widths[block])
            out[batch] = latency / self.t0[batch]
        return out

    def max_ratio(self, *args, **kwargs) -> float:
        return max(self.ratios(*args, **kwargs).values())

    def mean_normalized_mlp_saving(self, block: int, width_before: int, width_after: int) -> float:
        """Mean over batches of the latency ratio saved by one width step (positive = saved)."""
        return statistics_mean([
            (self.mlp_delta(batch, block, width_before) - self.mlp_delta(batch, block, width_after))
            / self.t0[batch] for batch in self.batches])


def statistics_mean(values: Sequence[float]) -> float:
    values = [float(v) for v in values]
    if not values:
        raise ValueError("mean of an empty sequence")
    return sum(values) / len(values)


def _grid(original: int, minimum: int, step: int) -> list[int]:
    if step < 1 or minimum > original or (original - minimum) % step:
        raise ValueError(f"Width grid {original}->{minimum} step {step} is not exact")
    return list(range(original, minimum - 1, -step))


def plan_pipeline_budget(lut: MultiBatchLUT, target_ratio: float, param_cap_ratio: float,
                         encoder_parameters: int, mlp_channel_cost: int,
                         attn_unit_costs: Mapping[str, int], heads: int,
                         mlp_min: int, mlp_step: int, attn_min: int, attn_step: int,
                         bucket_parameters: int = 1024) -> dict[str, object]:
    """Feasibility and two-stage split of the compression budget.

    Joint exact DP over per-layer MLP widths and per-layer (QK, V) widths with a
    parameter-bucket state. The DP objective is the weighted sum over batch sizes
    of the predicted latency-ratio delta; because a mean-optimal plan can be
    lopsided when batches conflict, several weight vectors are tried (equal,
    one-hot poles, multiplicative-weights updates that push weight onto the
    currently worst batch). ``max_ratio`` over batches is re-checked on every
    reconstructed plan. Returns the lowest-``max_ratio`` plan within the
    parameter cap (feasibility) and the cheapest plan meeting ``target_ratio``
    (split). The MLP part of the split defines the Stage 1 quota.
    """
    if not lut.attention:
        raise ValueError("plan_pipeline_budget needs attention planning LUTs")
    if not 0 < target_ratio <= 1 or not 0 < param_cap_ratio < 1:
        raise ValueError("target_ratio and param_cap_ratio are invalid")
    cap = int(round(encoder_parameters * param_cap_ratio))
    buckets = cap // int(bucket_parameters)
    mlp_grid = _grid(lut.original_mlp_width, mlp_min, mlp_step)
    attn_grid = _grid(lut.original_attn_width, attn_min, attn_step)
    t0 = lut.t0
    batches = lut.batches

    def normalized(values: Mapping[int, float], weights: Mapping[int, float]) -> float:
        return sum(weights[b] * values[b] / t0[b] for b in batches)

    layer_options: list[list[tuple[int, Mapping[int, float], tuple]]] = []
    for block in range(lut.layers):
        options = []
        for width in mlp_grid:
            params = (lut.original_mlp_width - width) * int(mlp_channel_cost)
            deltas = {b: lut.mlp_delta(b, block, width) for b in batches}
            options.append((params, deltas, ("mlp", block, width)))
        layer_options.append(options)
    for block in range(lut.layers):
        options = []
        delta = {(kind, width): {b: lut.attn_delta(b, block, kind, width) for b in batches}
                 for kind in ("qk", "v") for width in attn_grid}
        for wq in attn_grid:
            for wv in attn_grid:
                params = ((lut.original_attn_width - wq) * heads * int(attn_unit_costs["qk"])
                          + (lut.original_attn_width - wv) * heads * int(attn_unit_costs["v"]))
                deltas = {b: delta["qk", wq][b] + delta["v", wv][b] for b in batches}
                options.append((params, deltas, ("attn", block, wq, wv)))
        layer_options.append(options)

    infinity = math.inf

    def run_dp(weights: Mapping[int, float]) -> tuple[np.ndarray, list[np.ndarray]]:
        dp = np.full(buckets + 1, infinity)
        dp[0] = 0.0
        choices: list[np.ndarray] = []
        for options in layer_options:
            new = np.full(buckets + 1, infinity)
            choice = np.full(buckets + 1, -1, dtype=np.int32)
            for index, (params, deltas, _tag) in enumerate(options):
                value = normalized(deltas, weights)
                shift = math.ceil(params / bucket_parameters)
                if shift > buckets:
                    continue
                candidate = np.full(buckets + 1, infinity)
                candidate[shift:] = dp[:buckets + 1 - shift] + value
                better = candidate < new
                new[better] = candidate[better]
                choice[better] = index
            dp = new
            choices.append(choice)
        return dp, choices

    def reconstruct(bucket: int, choices: list[np.ndarray]) -> dict[str, object]:
        mlp_widths = [lut.original_mlp_width] * lut.layers
        qk = [lut.original_attn_width] * lut.layers
        v = [lut.original_attn_width] * lut.layers
        params_used = {"mlp": 0, "attn": 0}
        state = bucket
        for layer_index in range(len(layer_options) - 1, -1, -1):
            index = int(choices[layer_index][state])
            params, _value, tag = layer_options[layer_index][index]
            if tag[0] == "mlp":
                mlp_widths[tag[1]] = tag[2]
                params_used["mlp"] += params
            else:
                qk[tag[1]], v[tag[1]] = tag[2], tag[3]
                params_used["attn"] += params
            state -= math.ceil(params / bucket_parameters)
        ratios = lut.ratios(mlp_widths, qk, v)
        stage1_ratios = lut.ratios(mlp_widths)
        return {"mlp_widths": mlp_widths, "qk_widths": qk, "v_widths": v,
                "parameters": params_used, "ratios_b": {str(b): r for b, r in ratios.items()},
                "max_ratio": max(ratios.values()),
                "stage1_ratios_b": {str(b): r for b, r in stage1_ratios.items()}}

    floor_plan: dict[str, object] | None = None
    split_plan: dict[str, object] | None = None
    seen_weights: set[tuple[float, ...]] = set()
    last_floor: dict[str, object] | None = None
    eta = 1.0

    def evaluate(weights: Mapping[int, float]) -> None:
        nonlocal floor_plan, split_plan, last_floor
        total = sum(float(weights[b]) for b in batches)
        normalized_weights = {b: float(weights[b]) / total for b in batches}
        key = tuple(round(normalized_weights[b], 9) for b in batches)
        if key in seen_weights:
            return
        seen_weights.add(key)
        dp, choices = run_dp(normalized_weights)
        reachable = [b for b in range(buckets + 1) if dp[b] < infinity]
        if not reachable:
            return
        floor = reconstruct(min(reachable, key=lambda b: dp[b]), choices)
        floor["batch_weights"] = {str(b): normalized_weights[b] for b in batches}
        last_floor = floor
        if floor_plan is None or floor["max_ratio"] < floor_plan["max_ratio"]:
            floor_plan = floor
        running = infinity
        for bucket in reachable:
            if dp[bucket] >= running:
                continue
            running = dp[bucket]
            plan = reconstruct(bucket, choices)
            if plan["max_ratio"] <= target_ratio:
                plan["batch_weights"] = {str(b): normalized_weights[b] for b in batches}
                used = int(plan["parameters"]["mlp"]) + int(plan["parameters"]["attn"])
                if (split_plan is None
                        or used < int(split_plan["parameters"]["mlp"]) + int(split_plan["parameters"]["attn"])
                        or (used == int(split_plan["parameters"]["mlp"]) + int(split_plan["parameters"]["attn"])
                            and plan["max_ratio"] < split_plan["max_ratio"])):
                    split_plan = plan
                break

    evaluate({b: 1.0 for b in batches})
    mw_floor = last_floor
    for pole in batches:
        evaluate({b: 1.0 if b == pole else 0.0 for b in batches})
    moving = {b: 1.0 for b in batches}
    for _ in range(8):
        if mw_floor is None:
            break
        ratios = {int(b): float(r) for b, r in mw_floor["ratios_b"].items()}
        worst = max(ratios.values())
        if worst <= 0:
            break
        moving = {b: moving[b] * math.exp(eta * (ratios[b] - worst) / worst) for b in batches}
        evaluate(moving)
        mw_floor = last_floor

    if floor_plan is None:
        raise ValueError("No pipeline budget allocation fits the parameter cap")
    feasible = floor_plan["max_ratio"] <= target_ratio
    # Latency is the primary objective: the executed split is the lowest-latency
    # plan within the parameter cap (floor plan). The cheapest plan that just meets
    # the target (split plan) is reported for reference only.
    chosen = floor_plan
    stage1_cap = int(chosen["parameters"]["mlp"])
    return {
        "evidence": "DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT",
        "target_latency_ratio": float(target_ratio),
        "objective": "max_over_batches (DP on weighted per-batch ratio sums over several weight vectors, max re-checked)",
        "batches": batches,
        "t0_ms_b": {str(b): t0[b] for b in batches},
        "param_cap_ratio": float(param_cap_ratio),
        "encoder_parameters": int(encoder_parameters),
        "param_cap": cap,
        "feasible": bool(feasible),
        "status": "FEASIBLE" if feasible else "TARGET_INFEASIBLE_BY_DESIGN",
        "floor_plan": floor_plan,
        "split_plan": split_plan,
        "chosen_plan": "floor",
        "stage1_quota": {"latency_ratio_b": chosen["stage1_ratios_b"],
                         "param_cap": stage1_cap},
        "stage2_plan_quota": {"latency_ratio_b": chosen["ratios_b"],
                              "param_cap": cap - stage1_cap},
        "reference_widths": {"mlp": chosen["mlp_widths"], "qk": chosen["qk_widths"],
                             "v": chosen["v_widths"]},
        "grids": {"mlp": mlp_grid, "attn": attn_grid, "bucket_parameters": int(bucket_parameters)},
    }


def rebudget_stage2(target_ratio: float, source_ms_b: Mapping[int, float],
                    stage1_measured_ms_b: Mapping[int, float],
                    stage1_predicted_ratio_b: Mapping[int, float] | None = None) -> dict[str, object]:
    """Stage 2 latency targets from the measured Stage 1 model (kappa correction).

    ``target_vs_stage1_b`` is the ratio the Stage 2 model must reach relative to
    the measured Stage 1 model so that the final model meets ``target_ratio``
    relative to the measured source model, per batch size.
    """
    batches = sorted(int(b) for b in source_ms_b)
    if sorted(int(b) for b in stage1_measured_ms_b) != batches:
        raise ValueError("Source and Stage 1 latency measurements cover different batch sizes")
    result: dict[str, object] = {"target_latency_ratio": float(target_ratio), "batches": batches}
    targets, kappa, measured_ratio = {}, {}, {}
    for batch in batches:
        source = float(source_ms_b[batch])
        stage1 = float(stage1_measured_ms_b[batch])
        measured_ratio[str(batch)] = stage1 / source
        targets[str(batch)] = target_ratio * source / stage1
        if stage1_predicted_ratio_b is not None:
            predicted_saving = 1.0 - float(stage1_predicted_ratio_b[batch])
            kappa[str(batch)] = ((1.0 - stage1 / source) / predicted_saving
                                 if predicted_saving > 0 else None)
    result.update({"source_ms_b": {str(b): float(source_ms_b[b]) for b in batches},
                   "stage1_measured_ms_b": {str(b): float(stage1_measured_ms_b[b]) for b in batches},
                   "stage1_measured_ratio_b": measured_ratio,
                   "kappa_b": kappa or None,
                   "target_vs_stage1_b": targets,
                   "evidence": "MEASURED_INPUTS_DESIGN_TARGET"})
    return result
