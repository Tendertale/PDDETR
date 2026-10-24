"""State and decisions for Stage 1 MLP-only iterative pruning."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import nn


class MLPWidthLatencyLUT:
    """Exact-width lookup and baseline-anchored Encoder latency prediction."""

    _CONTEXT_KEYS = (
        "device", "input_shape", "batch_size", "precision", "allow_tf32",
        "cudnn_benchmark", "scope", "statistic",
    )

    def __init__(self, payload: Mapping[str, object]):
        context = payload.get("context")
        entries = payload.get("entries")
        if not isinstance(context, Mapping) or not isinstance(entries, list) or not entries:
            raise ValueError("LUT needs a context object and nonempty entries list")
        self.context = dict(context)
        self.device_name = self.context.get("device_name")
        self.entries: dict[tuple[int, int], dict[str, object]] = {}
        for row in entries:
            if not isinstance(row, Mapping):
                raise ValueError("LUT entries must be objects")
            block, width = row.get("block"), row.get("width")
            if type(block) is not int or type(width) is not int or block < 0 or width <= 0:
                raise ValueError("LUT block and width must be positive integer coordinates")
            key = (block, width)
            if key in self.entries:
                raise ValueError(f"Duplicate LUT point: block={block}, width={width}")
            for name in ("mean_ms", "p50_ms"):
                value = row.get(name)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"LUT point {key} has invalid {name}")
            self.entries[key] = dict(row)

    @classmethod
    def load(cls, path: str | Path) -> "MLPWidthLatencyLUT":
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
            raise ValueError(f"LUT context differs from the run configuration: {mismatches}")

    def _value(self, block: int, width: int, statistic: str) -> float:
        row = self.entries.get((block, width))
        if row is None:
            raise ValueError(f"LUT has no exact point for block={block}, width={width}")
        return float(row[statistic])

    def predict(self, widths: Sequence[int], original_widths: Sequence[int], baseline_ms: float,
                statistic: str = "mean_ms") -> float:
        if statistic not in {"mean_ms", "p50_ms"}:
            raise ValueError("LUT statistic must be mean_ms or p50_ms")
        if len(widths) != len(original_widths) or not widths:
            raise ValueError("Current and original MLP widths must be nonempty and aligned")
        if not math.isfinite(float(baseline_ms)) or baseline_ms <= 0:
            raise ValueError("Baseline latency must be finite and positive")
        prediction = float(baseline_ms)
        for block, (width, original) in enumerate(zip(widths, original_widths)):
            prediction += self._value(block, int(width), statistic) - self._value(block, int(original), statistic)
        if not math.isfinite(prediction) or prediction <= 0:
            raise ValueError(f"LUT produced a nonpositive/nonfinite prediction: {prediction}")
        return prediction

    def predict_mean(self, widths: Sequence[int], original_widths: Sequence[int], baseline_mean_ms: float) -> float:
        return self.predict(widths, original_widths, baseline_mean_ms, "mean_ms")

    def predict_p50(self, widths: Sequence[int], original_widths: Sequence[int], baseline_p50_ms: float) -> float:
        return self.predict(widths, original_widths, baseline_p50_ms, "p50_ms")


class WindowScoreEMA:
    """Accumulate per-step squared scores, then update EMA for live channels."""

    def __init__(self, widths: Sequence[int], decay: float, device: torch.device | str):
        if not widths or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("EMA widths must be a nonempty sequence of positive integers")
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = float(decay)
        self.device = torch.device(device)
        self.sums = [torch.zeros(width, device=self.device, dtype=torch.float32) for width in widths]
        self.ema = [torch.zeros_like(values) for values in self.sums]
        self.seen = [torch.zeros(width, device=self.device, dtype=torch.bool) for width in widths]
        self.active = [torch.ones(width, device=self.device, dtype=torch.bool) for width in widths]
        self.steps = 0

    def accumulate(self, scores: Sequence[torch.Tensor]) -> None:
        if len(scores) != len(self.sums):
            raise ValueError("One score vector is required for each MLP layer")
        for layer, (score, total, active) in enumerate(zip(scores, self.sums, self.active)):
            if score.ndim != 1 or score.numel() != total.numel():
                raise ValueError(f"MLP score shape differs at block {layer}")
            score = score.detach().to(device=self.device, dtype=torch.float32)
            if not torch.isfinite(score).all():
                raise ValueError(f"Nonfinite MLP score at block {layer}")
            total.add_(score * active)
        self.steps += 1

    def finish_window(self) -> list[torch.Tensor]:
        if self.steps < 1:
            raise ValueError("Cannot finish an empty MLP scoring window")
        updated = []
        for total, ema, seen, active in zip(self.sums, self.ema, self.seen, self.active):
            mean = total / self.steps
            first = active & ~seen
            later = active & seen
            ema[first] = mean[first]
            ema[later] = self.decay * ema[later] + (1.0 - self.decay) * mean[later]
            seen[active] = True
            total.zero_()
            updated.append(ema.detach().clone())
        self.steps = 0
        return updated

    def remove_channels(self, block: int, channels: Sequence[int]) -> None:
        if not 0 <= block < len(self.active):
            raise ValueError(f"Invalid MLP block index: {block}")
        if not channels:
            raise ValueError("At least one channel must be removed")
        index = torch.as_tensor(list(channels), dtype=torch.long, device=self.device)
        if torch.any(index < 0) or torch.any(index >= self.active[block].numel()):
            raise ValueError("Removed MLP channel index is out of range")
        if not self.active[block][index].all():
            raise ValueError("Cannot remove an MLP channel more than once")
        self.active[block][index] = False
        self.sums[block][index] = 0
        self.ema[block][index] = 0
        self.seen[block][index] = False


class Stage1Budget:
    """Keep Stage 1 within the global parameter budget and attention reserve."""

    def __init__(self, encoder_parameters: int, target_reduction_ratio: float,
                 reserve_fraction: float, reserve_min_parameters: int,
                 stage1_cap: int | None = None):
        if encoder_parameters <= 0 or not 0 < target_reduction_ratio < 1:
            raise ValueError("Encoder parameters and target reduction ratio are invalid")
        if not 0 <= reserve_fraction < 1 or reserve_min_parameters < 0:
            raise ValueError("Attention reserve configuration is invalid")
        self.original_parameters = int(encoder_parameters)
        self.total = round(self.original_parameters * target_reduction_ratio)
        if stage1_cap is not None:
            if not 0 <= int(stage1_cap) <= self.total:
                raise ValueError("stage1_cap must lie within the total parameter deletion budget")
            reserve_fraction, reserve_min_parameters = 0.0, self.total - int(stage1_cap)
        self.reserved = max(round(self.total * reserve_fraction), int(reserve_min_parameters))
        self.stage1_cap = self.total - self.reserved
        if self.stage1_cap < 0:
            raise ValueError("Attention reserve exceeds the total parameter deletion budget")
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.stage1_cap - self.used

    def can_remove_group(self, parameter_cost: int) -> bool:
        return parameter_cost > 0 and parameter_cost <= self.remaining

    def consume(self, parameter_cost: int) -> None:
        if not self.can_remove_group(parameter_cost):
            raise ValueError("MLP group would exceed the Stage 1 parameter cap")
        self.used += int(parameter_cost)

    def snapshot(self) -> dict[str, int]:
        return {
            "P0": self.original_parameters,
            "B_total": self.total,
            "B_reserved": self.reserved,
            "B_stage1_cap": self.stage1_cap,
            "B_stage1_used": self.used,
            "B_stage1_remaining": self.remaining,
            "P_active_est": self.original_parameters - self.used,
        }


class Stage1PruningController:
    """Choose one globally lowest-score legal MLP group and maintain its masks."""

    def __init__(self, backbone: nn.Module, ema: WindowScoreEMA, budget: Stage1Budget,
                 min_width: int, granularity: int, target_latency_ratio: float,
                 max_rounds: int):
        self.backbone = backbone
        self.layers = backbone.encoder.layer
        if len(self.layers) != len(ema.active):
            raise ValueError("EMA layer count differs from the Encoder")
        if min_width < 1 or granularity < 1 or max_rounds < 1 or not 0 < target_latency_ratio <= 1:
            raise ValueError("Pruning controller limits are invalid")
        self.ema = ema
        self.budget = budget
        self.min_width = int(min_width)
        self.granularity = int(granularity)
        self.target_latency_ratio = float(target_latency_ratio)
        self.max_rounds = int(max_rounds)
        self.original_widths = []
        self.active_indices = []
        self.live_masks = []
        self.has_inactive = []
        self.channel_costs = []
        for block, layer in enumerate(self.layers):
            mlp = layer.mlp
            if not (hasattr(mlp, "fc1") and hasattr(mlp, "fc2")):
                raise ValueError(f"Block {block} MLP does not expose fc1/fc2")
            if mlp.fc1.out_features != mlp.fc2.in_features:
                raise ValueError(f"Block {block} MLP projection dimensions differ")
            width = int(mlp.fc1.out_features)
            self.original_widths.append(width)
            self.active_indices.append(list(range(width)))
            self.live_masks.append(torch.ones(width, dtype=torch.bool, device=mlp.fc1.weight.device))
            self.has_inactive.append(False)
            self.channel_costs.append(mlp.fc1.in_features + int(mlp.fc1.bias is not None) + mlp.fc2.out_features)
        self.prune_rounds = 0

    @property
    def widths(self) -> list[int]:
        return [len(indices) for indices in self.active_indices]

    def legal_groups(self) -> list[dict[str, object]]:
        groups = []
        for block, active in enumerate(self.active_indices):
            if len(active) - self.granularity < self.min_width:
                continue
            scores = self.ema.ema[block].detach().float().cpu().tolist()
            ordered = sorted(active, key=lambda channel: (scores[channel], channel))
            channels = tuple(ordered[:self.granularity])
            cost = self.channel_costs[block] * self.granularity
            if self.budget.can_remove_group(cost):
                groups.append({
                    "block": block,
                    "channels": list(channels),
                    "score": float(sum(scores[channel] for channel in channels)),
                    "parameter_cost": cost,
                    "width_before": len(active),
                    "width_after": len(active) - self.granularity,
                })
        return sorted(groups, key=lambda row: (row["score"], row["block"], row["channels"]))

    def select_lowest_group(self) -> dict[str, object] | None:
        groups = self.legal_groups()
        return groups[0] if groups else None

    def select_latency_normalized_group(self, latency_saving, epsilon: float) -> dict[str, object] | None:
        """Pick the legal group with the lowest ``score / max(saving, epsilon)``.

        ``latency_saving(block, width_before, width_after)`` returns the predicted
        latency saved by the step (any positive unit); savings at or below
        ``epsilon`` are clamped so such groups sort last but stay legal.
        """
        if not epsilon > 0:
            raise ValueError("epsilon must be positive")
        groups = self.legal_groups()
        for group in groups:
            saving = float(latency_saving(group["block"], group["width_before"], group["width_after"]))
            group["latency_saving"] = saving
            group["selection_value"] = group["score"] / max(saving, float(epsilon))
        groups.sort(key=lambda row: (row["selection_value"], row["block"]))
        return groups[0] if groups else None

    @staticmethod
    def reset_optimizer_state(optimizer: torch.optim.Optimizer | None, parameter: nn.Parameter) -> None:
        """Zero AdamW moments of one parameter after a closed-form weight update."""
        if optimizer is None:
            return
        for value in optimizer.state.get(parameter, {}).values():
            if torch.is_tensor(value) and value.shape == parameter.shape:
                value.zero_()

    def stop_state_v2(self, predicted_ratios: Mapping[int, float], quota_ratios: Mapping[int, float],
                      optimizer_steps: int, max_optimizer_steps: int) -> str | None:
        """Pipeline v2 stop: every batch at/below its Stage 1 latency quota, or a limit hit."""
        if all(float(predicted_ratios[b]) <= float(quota_ratios[b]) for b in quota_ratios):
            return "STAGE1_QUOTA_REACHED"
        if self.prune_rounds >= self.max_rounds:
            return "TARGET_UNREACHABLE_MAX_ROUNDS"
        if optimizer_steps >= max_optimizer_steps:
            return "TARGET_UNREACHABLE_MAX_STEPS"
        if self.legal_groups():
            return None
        if not any(width - self.granularity >= self.min_width for width in self.widths):
            return "TARGET_UNREACHABLE_MIN_WIDTH"
        return "STAGE1_PARAM_CAP_REACHED"

    def _zero_state(self, optimizer: torch.optim.Optimizer | None, parameter: nn.Parameter,
                    channel_index: torch.Tensor, axis: int) -> None:
        if parameter.grad is not None:
            if axis == 0:
                parameter.grad.index_fill_(0, channel_index, 0)
            else:
                parameter.grad.index_fill_(1, channel_index, 0)
        if optimizer is None:
            return
        for value in optimizer.state.get(parameter, {}).values():
            if torch.is_tensor(value) and value.shape == parameter.shape:
                if axis == 0:
                    value.index_fill_(0, channel_index, 0)
                else:
                    value.index_fill_(1, channel_index, 0)

    @torch.no_grad()
    def apply_group_mask(self, block: int, channels: Sequence[int],
                         optimizer: torch.optim.Optimizer | None = None) -> dict[str, object]:
        if type(block) is not int or not 0 <= block < len(self.layers):
            raise ValueError(f"Invalid MLP block index: {block}")
        selected = tuple(sorted(set(int(channel) for channel in channels)))
        if len(selected) != self.granularity:
            raise ValueError(f"A pruning event must remove exactly {self.granularity} channels")
        if any(channel not in self.active_indices[block] for channel in selected):
            raise ValueError("Pruning group contains an inactive or unknown channel")
        width_after = len(self.active_indices[block]) - len(selected)
        if width_after < self.min_width:
            raise ValueError("Pruning group would violate min_mlp_width")
        cost = self.channel_costs[block] * len(selected)
        self.budget.consume(cost)
        mlp = self.layers[block].mlp
        removed = set(selected)
        index = torch.as_tensor(selected, dtype=torch.long, device=mlp.fc1.weight.device)
        mlp.fc1.weight.index_fill_(0, index, 0)
        self._zero_state(optimizer, mlp.fc1.weight, index, 0)
        if mlp.fc1.bias is not None:
            mlp.fc1.bias.index_fill_(0, index, 0)
            self._zero_state(optimizer, mlp.fc1.bias, index, 0)
        mlp.fc2.weight.index_fill_(1, index, 0)
        self._zero_state(optimizer, mlp.fc2.weight, index, 1)
        self.live_masks[block][index] = False
        self.has_inactive[block] = True
        self.active_indices[block] = [channel for channel in self.active_indices[block] if channel not in removed]
        self.ema.remove_channels(block, selected)
        self.prune_rounds += 1
        return {"block": block, "channels": list(selected), "parameter_cost": cost,
                "width_before": width_after + len(selected), "width_after": width_after,
                "remaining_budget": self.budget.remaining}

    @torch.no_grad()
    def mask_mlp_gradients(self) -> None:
        for block, layer in enumerate(self.layers):
            if not self.has_inactive[block]:
                continue
            inactive = ~self.live_masks[block]
            mlp = layer.mlp
            if mlp.fc1.weight.grad is not None:
                mlp.fc1.weight.grad[inactive] = 0
            if mlp.fc1.bias is not None and mlp.fc1.bias.grad is not None:
                mlp.fc1.bias.grad[inactive] = 0
            if mlp.fc2.weight.grad is not None:
                mlp.fc2.weight.grad[:, inactive] = 0

    @torch.no_grad()
    def enforce_mlp_masks(self, optimizer: torch.optim.Optimizer | None = None) -> None:
        for block, layer in enumerate(self.layers):
            if not self.has_inactive[block]:
                continue
            inactive = ~self.live_masks[block]
            mlp = layer.mlp
            mlp.fc1.weight[inactive] = 0
            if mlp.fc1.bias is not None:
                mlp.fc1.bias[inactive] = 0
            mlp.fc2.weight[:, inactive] = 0
            for parameter, axis in ((mlp.fc1.weight, 0), (mlp.fc1.bias, 0), (mlp.fc2.weight, 1)):
                if parameter is None:
                    continue
                if optimizer is None:
                    continue
                for value in optimizer.state.get(parameter, {}).values():
                    if torch.is_tensor(value) and value.shape == parameter.shape:
                        if axis == 0:
                            value[inactive] = 0
                        else:
                            value[:, inactive] = 0

    def stop_state(self, predicted_latency_ratio: float, optimizer_steps: int,
                   max_optimizer_steps: int) -> str | None:
        if predicted_latency_ratio <= self.target_latency_ratio:
            return "TARGET_REACHED"
        if self.prune_rounds >= self.max_rounds:
            return "TARGET_UNREACHABLE_MAX_ROUNDS"
        if optimizer_steps >= max_optimizer_steps:
            return "TARGET_UNREACHABLE_MAX_STEPS"
        if self.legal_groups():
            return None
        capacity = any(width - self.granularity >= self.min_width for width in self.widths)
        if not capacity:
            return "TARGET_UNREACHABLE_MIN_WIDTH"
        affordable = any(
            width - self.granularity >= self.min_width
            and self.budget.can_remove_group(self.channel_costs[block] * self.granularity)
            for block, width in enumerate(self.widths)
        )
        if not affordable:
            return "TARGET_UNREACHABLE_RESERVED_BUDGET"
        return "TARGET_UNREACHABLE_NO_ACTION"

    def dense_plan(self) -> dict[int, dict[str, list[int]]]:
        return {block: {"mlp": sorted(indices)} for block, indices in enumerate(self.active_indices)}

    def snapshot(self) -> dict[str, object]:
        return {**self.budget.snapshot(), "active_mlp_widths": self.widths,
                "prune_rounds": self.prune_rounds, "min_mlp_width": self.min_width,
                "granularity_mlp": self.granularity}
