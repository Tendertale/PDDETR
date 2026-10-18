"""Fixed-head DINOv2 Small experiment checks; no training or device inference."""

import math
import statistics
from collections.abc import Mapping, Sequence

import torch

from rfdetr.models.backbone.encoder_pruning import (
    _indices,
    _per_head,
    count_encoder_parameters,
)

SCORING_PROTOCOL = "nvit-method23-q-v-half-snp-local-v1"
PARAMETER_TOLERANCE = 4620
MAX_CANDIDATES = 15
ALLOCATION_KINDS = ("mlp", "qk", "v")


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear interpolation at (n - 1) * fraction, including endpoint values."""
    if not values or not 0 <= fraction <= 1:
        raise ValueError("Percentile needs nonempty values and a fraction in [0,1]")
    ordered = sorted(float(value) for value in values)
    if not all(math.isfinite(value) for value in ordered):
        raise ValueError("Percentile values must be finite")
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_outputs(rows: Sequence[Mapping]) -> list[dict]:
    """Aggregate each of exactly four outputs across the same unique images."""
    groups = {index: {} for index in range(4)}
    for row in rows:
        output, image_id = row["output"], row["image_id"]
        if type(output) is not int or output not in groups:
            raise ValueError("Expected four output indices 0..3")
        if image_id in groups[output]:
            raise ValueError(f"Duplicate image/output pair: {image_id}/{output}")
        nrmse, cosine = float(row["nrmse"]), float(row["cosine"])
        if not math.isfinite(nrmse) or nrmse < 0 or not math.isfinite(cosine):
            raise ValueError("Feature metrics must be finite; NRMSE must be nonnegative")
        groups[output][image_id] = (nrmse, cosine)
    image_ids = set(groups[0])
    if not image_ids or any(set(group) != image_ids for group in groups.values()):
        raise ValueError("All four outputs need the same nonempty image set")
    return [
        {"output": output, "image_count": len(group),
         "nrmse_p95": percentile([value[0] for value in group.values()], .95),
         "nrmse_median": statistics.median(value[0] for value in group.values()),
         "cosine_median": statistics.median(value[1] for value in group.values())}
        for output, group in groups.items()
    ]


def validate_budget(target_ratio: float, tolerance: int) -> None:
    if not math.isfinite(target_ratio) or not 0 < target_ratio < 1:
        raise ValueError("Encoder target ratio must be in (0,1)")
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("Budget tolerance must be a nonnegative integer")


def candidate_gate(row: Mapping, target_removed: int, tolerance: int,
                   limits: Sequence[float] | None,
                   metric_key: str = "output_nrmse_p95") -> dict:
    """Software eligibility only; it is not AP or user acceptance."""
    if type(target_removed) is not int or target_removed <= 0:
        raise ValueError("Target removed parameters must be a positive integer")
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("Tolerance must be a nonnegative integer")
    if limits is None:
        return {"status": "NOT_EVALUABLE", "reasons": ["four_output_limits_missing"]}
    if len(limits) != 4 or any(not math.isfinite(float(v)) or float(v) < 0 for v in limits):
        raise ValueError("Exactly four finite nonnegative feature limits are required")
    values = row.get(metric_key)
    removed = row.get("encoder_param_reduction")
    if type(removed) is not int or not isinstance(values, (list, tuple)) or len(values) != 4:
        return {"status": "NOT_EVALUABLE", "reasons": ["candidate_measurements_missing"]}
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in values):
        return {"status": "NOT_EVALUABLE", "reasons": ["invalid_feature_measurements"]}
    checks = [{"metric": "budget_error_parameters", "actual": abs(removed - target_removed),
               "limit": tolerance, "eligible": removed > 0 and abs(removed - target_removed) <= tolerance}]
    checks.extend({"metric": f"{metric_key}[{i}]", "actual": float(value),
                   "limit": float(limit), "eligible": float(value) <= float(limit)}
                  for i, (value, limit) in enumerate(zip(values, limits)))
    return {"status": "ELIGIBLE" if all(check["eligible"] for check in checks) else "REJECTED",
            "checks": checks}


def select_candidate(rows: Sequence[Mapping], target_removed: int, tolerance: int,
                     limits: Sequence[float] | None) -> dict:
    eligible, judgments = [], []
    for row in rows:
        judgment = candidate_gate(row, target_removed, tolerance, limits)
        if judgment["status"] == "ELIGIBLE":
            timings = [row.get("forward_mean_ms"), row.get("forward_p50_ms")]
            if any(value is None or not math.isfinite(float(value)) or float(value) <= 0 for value in timings):
                judgment = {"status": "NOT_EVALUABLE", "reasons": ["forward_latency_missing_or_invalid"]}
            else:
                eligible.append(row)
        judgments.append({"candidate": row["candidate"], **judgment})
    if not eligible:
        status = "NOT_EVALUABLE" if not judgments or any(
            row["status"] == "NOT_EVALUABLE" for row in judgments) else "NO_ELIGIBLE_CANDIDATE"
        return {"status": status, "selected_candidate": None, "judgments": judgments}
    selected = min(eligible, key=lambda row: (row["forward_mean_ms"], row["forward_p50_ms"], row["candidate"]))
    return {"status": "SELECTED", "selected_candidate": selected["candidate"],
            "selection_rule": "encoder_forward_mean_then_p50_then_candidate_id", "judgments": judgments}


def assert_small_reference(backbone) -> None:
    config = backbone.config
    if config.hidden_size != 384 or len(backbone.encoder.layer) != 12 or len(config.out_features) != 4:
        raise ValueError("Only the current four-output DINOv2 Small is supported")
    for layer in backbone.encoder.layer:
        attn = layer.attention.attention
        if (attn.num_attention_heads, attn.qk_head_size, attn.value_head_size) != (6, 64, 64):
            raise ValueError("Reference must have the original six heads and 64/64 channels")
        if not hasattr(layer.mlp, "fc1") or not hasattr(layer.mlp, "fc2") or layer.mlp.fc1.out_features != 1536:
            raise ValueError("Reference requires the current static DINOv2 Small MLP")


def validate_fixed_head_plan(reference, plan: Mapping) -> None:
    assert_small_reference(reference)
    for block, spec in plan.items():
        if type(block) is not int or not 0 <= block < 12:
            raise ValueError("Block index must be a 0-based DINOv2 Small block")
        if not isinstance(spec, Mapping) or set(spec) - {"heads", "mlp", "qk", "v"}:
            raise ValueError("Unknown fixed-head plan field")
        layer = reference.encoder.layer[block]
        heads = list(range(layer.attention.attention.num_attention_heads))
        if "heads" in spec and list(spec["heads"]) != heads:
            raise ValueError("Head deletion or reordering is forbidden")
        for name, width in (("qk", 64), ("v", 64)):
            keep = _per_head(spec.get(name), heads, width, name)
            if len(keep[0]) < width - width // 2:
                raise ValueError(f"{name} exceeds the existing 50% per-head deletion limit")
        keep_mlp = _indices(spec.get("mlp"), 1536, "mlp")
        if len(keep_mlp) < 1152:
            raise ValueError("MLP exceeds the existing 25% deletion limit")


def plan_from_width_counts(reference, gradient_scores: Sequence[Mapping],
                           qk_scores: Sequence[torch.Tensor],
                           value_scores: Sequence[torch.Tensor],
                           counts: Sequence[Mapping]) -> dict:
    """Build legal independent per-layer MLP/QK/V widths by deleting low scores."""
    assert_small_reference(reference)
    layers = reference.encoder.layer
    if not (len(gradient_scores) == len(qk_scores) == len(value_scores) == len(counts) == len(layers)):
        raise ValueError("Score and width-count lists must cover every Encoder layer")
    plan = {}
    for index, (layer, gradient, qk, value, row) in enumerate(
            zip(layers, gradient_scores, qk_scores, value_scores, counts)):
        if set(row) != set(ALLOCATION_KINDS):
            raise ValueError("Each layer needs explicit MLP, QK and V deletion counts")
        mlp_width = layer.mlp.fc1.out_features
        attention = layer.attention.attention
        widths = {"mlp": mlp_width, "qk": attention.qk_head_size, "v": attention.value_head_size}
        score_arrays = {"mlp": torch.as_tensor(gradient["mlp"]).reshape(-1),
                        "qk": torch.as_tensor(qk), "v": torch.as_tensor(value)}
        keep = {}
        for kind in ALLOCATION_KINDS:
            count = row[kind]
            if type(count) is not int or count < 0:
                raise ValueError("Deletion counts must be nonnegative integers")
            max_removed = widths[kind] // (4 if kind == "mlp" else 2)
            if count > max_removed:
                raise ValueError(f"{kind} width limit exceeded at block {index}")
            scores = score_arrays[kind].float()
            expected = ((attention.num_attention_heads, widths[kind]) if kind != "mlp" else (widths[kind],))
            if tuple(scores.shape) != expected or not bool(torch.isfinite(scores).all()) or bool((scores < 0).any()):
                raise ValueError(f"Invalid {kind} scores at block {index}; expected {expected} finite nonnegative values")
            if kind == "mlp":
                removed = set(torch.argsort(scores, stable=True)[:count].tolist())
                keep[kind] = [channel for channel in range(widths[kind]) if channel not in removed]
            else:
                keep[kind] = []
                for head in range(attention.num_attention_heads):
                    removed = set(torch.argsort(scores[head], stable=True)[:count].tolist())
                    keep[kind].append([channel for channel in range(widths[kind]) if channel not in removed])
        plan[index] = keep
    validate_fixed_head_plan(reference, plan)
    return plan


def finite_budget_search(reference, gradient_scores: Sequence[Mapping],
                         qk_scores: Sequence[torch.Tensor],
                         value_scores: Sequence[torch.Tensor], target_removed: int,
                         tolerance: int, max_plans: int = 3, beam_width: int = 3) -> dict:
    """Deterministic bounded search over layer-local one-unit MLP/QK/V actions."""
    if type(target_removed) is not int or target_removed <= 0:
        raise ValueError("Target removed parameters must be a positive integer")
    if type(tolerance) is not int or tolerance < 0 or type(max_plans) is not int or max_plans < 1:
        raise ValueError("Search tolerance and plan limit must be positive integers")
    if type(beam_width) is not int or beam_width < 1:
        raise ValueError("Beam width must be a positive integer")
    layers = reference.encoder.layer
    if not (len(gradient_scores) == len(qk_scores) == len(value_scores) == len(layers)):
        raise ValueError("Score lists must cover every Encoder layer")

    # Each action advances one layer's next-lowest-score unit; QK/V advance all heads together.
    actions = []
    for index, (layer, gradient, qk, value) in enumerate(zip(layers, gradient_scores, qk_scores, value_scores)):
        attention = layer.attention.attention
        score_arrays = {"mlp": torch.as_tensor(gradient["mlp"]).reshape(-1).float(),
                        "qk": torch.as_tensor(qk).float(), "v": torch.as_tensor(value).float()}
        shapes = {"mlp": (layer.mlp.fc1.out_features,),
                  "qk": (attention.num_attention_heads, attention.qk_head_size),
                  "v": (attention.num_attention_heads, attention.value_head_size)}
        for kind in ALLOCATION_KINDS:
            scores = score_arrays[kind]
            if tuple(scores.shape) != shapes[kind] or not bool(torch.isfinite(scores).all()) or bool((scores < 0).any()):
                raise ValueError(f"Invalid {kind} scores at block {index}; expected {shapes[kind]} finite nonnegative values")
            if kind == "mlp":
                sequence = torch.sort(scores, stable=True).values.tolist()
                cost = layer.mlp.fc1.in_features + int(layer.mlp.fc1.bias is not None) + layer.mlp.fc2.out_features
                maximum = layer.mlp.fc1.out_features // 4
            elif kind == "qk":
                sequence = torch.sort(scores, dim=1, stable=True).values.sum(dim=0).tolist()
                cost = attention.num_attention_heads * (
                    attention.query.in_features + int(attention.query.bias is not None)
                    + attention.key.in_features + int(attention.key.bias is not None))
                maximum = attention.qk_head_size // 2
            else:
                sequence = torch.sort(scores, dim=1, stable=True).values.sum(dim=0).tolist()
                cost = attention.num_attention_heads * (
                    attention.value.in_features + int(attention.value.bias is not None)
                    + layer.attention.output.dense.out_features)
                maximum = attention.value_head_size // 2
            actions.append({"block": index, "kind": kind, "scores": sequence,
                            "cost": int(cost), "maximum": int(maximum)})

    if not actions:
        return {"status": "NOT_FOUND", "plans": [], "expanded_states": 0, "max_depth": 0}
    minimum_cost = min(action["cost"] for action in actions)
    max_depth = math.ceil((target_removed + tolerance) / minimum_cost)
    lower, upper = target_removed - tolerance, target_removed + tolerance
    # A node stores action counts, total parameter cost and cumulative construction score.
    frontier = [(tuple(0 for _ in actions), 0, 0.0)]
    terminal, seen_terminal = [], set()
    expanded = 0
    for _depth in range(1, max_depth + 1):
        next_states = {}
        for counts, cost_so_far, score_so_far in frontier:
            for action_index, action in enumerate(actions):
                current = counts[action_index]
                if current >= action["maximum"]:
                    continue
                new_cost = cost_so_far + action["cost"]
                if new_cost > upper:
                    continue
                new_counts = list(counts)
                new_counts[action_index] += 1
                new_counts = tuple(new_counts)
                new_score = score_so_far + float(action["scores"][current])
                expanded += 1
                node = (new_counts, new_cost, new_score)
                if new_cost >= lower:
                    if new_counts not in seen_terminal:
                        seen_terminal.add(new_counts)
                        terminal.append(node)
                    continue
                previous = next_states.get(new_counts)
                if previous is None or (new_score / new_cost, abs(target_removed - new_cost), new_counts) < (
                        previous[2] / previous[1], abs(target_removed - previous[1]), previous[0]):
                    next_states[new_counts] = node
        if len(terminal) >= max_plans:
            break
        frontier = sorted(next_states.values(), key=lambda node: (
            node[2] / node[1], abs(target_removed - node[1]), node[0]))[:beam_width]
        if not frontier:
            break

    terminal.sort(key=lambda node: (node[2] / node[1], abs(target_removed - node[1]), node[0]))
    plans = []
    for rank, (counts, removed, score) in enumerate(terminal[:max_plans], start=1):
        width_counts = [{kind: 0 for kind in ALLOCATION_KINDS} for _ in layers]
        for action, count in zip(actions, counts):
            width_counts[action["block"]][action["kind"]] = count
        plan = plan_from_width_counts(reference, gradient_scores, qk_scores, value_scores, width_counts)
        plans.append({"plan_id": f"adaptive_{rank:02d}", "width_counts": width_counts,
                      "parameters_removed": removed, "construction_score": score,
                      "score_per_parameter": score / removed, "plan": plan})
    return {"status": "FOUND" if plans else "NOT_FOUND", "plans": plans,
            "expanded_states": expanded, "max_depth": max_depth,
            "beam_width": beam_width, "max_plans": max_plans,
            "budget_window": [lower, upper], "action_count": len(actions)}


def parameter_accounting(reference, candidate, ledger: Sequence[Mapping]) -> dict:
    """Settle actual matrix counts and verify original head/channel mapping."""
    def size(linear):
        return linear.weight.numel() + (0 if linear.bias is None else linear.bias.numel())

    by_block = {row["block"]: row for row in ledger}
    if len(by_block) != len(ledger):
        raise ValueError("Duplicate ledger blocks")
    removed = {"mlp": 0, "qk": 0, "v": 0}
    for block, (original, pruned) in enumerate(zip(reference.encoder.layer, candidate.encoder.layer)):
        a, b = original.attention.attention, pruned.attention.attention
        row = by_block.get(block, {})
        heads = row.get("keep_heads", list(range(a.num_attention_heads)))
        if heads != list(range(a.num_attention_heads)) or b.num_attention_heads != a.num_attention_heads:
            raise ValueError("Original head count and ordering were not preserved")
        qk = row.get("keep_qk", [list(range(a.qk_head_size)) for _ in heads])
        value = row.get("keep_v", [list(range(a.value_head_size)) for _ in heads])
        mlp = row.get("keep_mlp")
        if mlp is None:
            mlp = list(range(original.mlp.fc1.out_features))
        qk_idx = torch.tensor([h * a.qk_head_size + c for h, channels in enumerate(qk) for c in channels], device=a.query.weight.device)
        v_idx = torch.tensor([h * a.value_head_size + c for h, channels in enumerate(value) for c in channels], device=a.value.weight.device)
        mlp_idx = torch.tensor(mlp, device=original.mlp.fc1.weight.device)
        for source, actual, indices, dim in (
            (a.query, b.query, qk_idx, 0), (a.key, b.key, qk_idx, 0),
            (a.value, b.value, v_idx, 0), (original.attention.output.dense, pruned.attention.output.dense, v_idx, 1),
            (original.mlp.fc1, pruned.mlp.fc1, mlp_idx, 0), (original.mlp.fc2, pruned.mlp.fc2, mlp_idx, 1),
        ):
            if not torch.equal(actual.weight, source.weight.index_select(dim, indices)):
                raise ValueError(f"Weight mapping differs at block {block}")
            if source.bias is not None:
                expected = source.bias.index_select(0, indices) if dim == 0 else source.bias
                if actual.bias is None or not torch.equal(actual.bias, expected):
                    raise ValueError(f"Bias mapping differs at block {block}")
        removed["qk"] += size(a.query) + size(a.key) - size(b.query) - size(b.key)
        removed["v"] += size(a.value) + size(original.attention.output.dense) - size(b.value) - size(pruned.attention.output.dense)
        removed["mlp"] += size(original.mlp.fc1) + size(original.mlp.fc2) - size(pruned.mlp.fc1) - size(pruned.mlp.fc2)
    actual = count_encoder_parameters(reference) - count_encoder_parameters(candidate)
    state = candidate.state_dict()
    state_count = sum(state[name].numel() for name, _ in candidate.named_parameters())
    if (len(candidate.encoder.layer) != 12 or state_count != count_encoder_parameters(candidate)
            or actual != sum(removed.values()) or actual != sum(row["parameters_removed"] for row in ledger)):
        raise ValueError("Actual parameters, component counts, state_dict and ledger do not settle")
    attention_removed = removed["qk"] + removed["v"]
    return {"parameters_removed": actual, "components": removed,
            "p_eff": removed["mlp"] / actual if actual else None,
            "q_eff": removed["qk"] / attention_removed if attention_removed else None,
            "head_mapping_verified": True, "state_dict_parameters": state_count}
