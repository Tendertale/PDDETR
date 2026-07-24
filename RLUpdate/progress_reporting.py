"""Stable, human-readable progress logging for long-running RLUpdate jobs.

The reporter deliberately uses RF-DETR's logger and smoothing primitives instead
of a live terminal UI.  That keeps logs readable when stdout is redirected and
keeps presentation state out of training checkpoints.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
import math
import time
from typing import Any

import torch

from rfdetr.util.logger import get_logger
from rfdetr.util.misc import MetricLogger, SmoothedValue


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"progress metric must be numeric, got {type(value).__name__}")
    number = float(value)
    return number if math.isfinite(number) else None


def _format_value(value: float) -> str:
    return f"{value:.3e}" if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e4) else f"{value:.4f}"


def _format_memory(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return "device=cpu"
    try:
        gib = 1024.0**3
        return (
            f"allocated={torch.cuda.memory_allocated(device) / gib:.2f}GB "
            f"reserved={torch.cuda.memory_reserved(device) / gib:.2f}GB "
            f"peak={torch.cuda.max_memory_allocated(device) / gib:.2f}GB"
        )
    except RuntimeError:
        return "vram=unavailable"


def format_result_table(title: str, metrics: Mapping[str, object]) -> str:
    """Return one deterministic ASCII table suitable for regular log files."""
    rows = [(str(key), str(value)) for key, value in metrics.items() if value is not None]
    label_width = max([len("metric"), *(len(label) for label, _ in rows)])
    value_width = max([len("value"), *(len(value) for _, value in rows)])
    border = f"+-{'-' * label_width}-+-{'-' * value_width}-+"
    lines = [title, border, f"| {'metric'.ljust(label_width)} | {'value'.ljust(value_width)} |", border]
    lines.extend(f"| {label.ljust(label_width)} | {value.ljust(value_width)} |" for label, value in rows)
    lines.append(border)
    return "\n".join(lines)


class BatchProgressReporter:
    """Emit periodic, complete Batch reports using RF-DETR's logging stack."""

    def __init__(
        self,
        label: str,
        *,
        print_freq: int = 10,
        device: torch.device | str = "cpu",
        logger: Any | None = None,
        clock: Any = time.perf_counter,
    ) -> None:
        if int(print_freq) < 1:
            raise ValueError("print_freq must be positive")
        self.label = str(label)
        self.print_freq = int(print_freq)
        self.device = torch.device(device)
        self.logger = logger or get_logger()
        self.clock = clock
        self.epoch = 1
        self.total_epochs = 1
        self.total_steps = 1
        self._epoch_started_at = 0.0
        self._last_finished_at = 0.0
        self._meters = MetricLogger(delimiter=" ")
        for name in ("data_time", "iteration_time", "iter_per_sec", "depth", "queries"):
            self._meters.add_meter(name, SmoothedValue(window_size=20, fmt="{avg:.4f}"))

    def start_epoch(self, epoch: int, total_epochs: int, total_steps: int) -> None:
        if epoch < 1 or total_epochs < epoch or total_steps < 1:
            raise ValueError("invalid progress epoch or step bounds")
        self.epoch = int(epoch)
        self.total_epochs = int(total_epochs)
        self.total_steps = int(total_steps)
        self._epoch_started_at = self.clock()
        self._last_finished_at = self._epoch_started_at
        self._meters = MetricLogger(delimiter=" ")
        for name in ("data_time", "iteration_time", "iter_per_sec", "depth", "queries"):
            self._meters.add_meter(name, SmoothedValue(window_size=20, fmt="{avg:.4f}"))

    def begin_batch(self) -> tuple[float, float]:
        started_at = self.clock()
        return started_at, max(0.0, started_at - self._last_finished_at)

    def finish_batch(
        self,
        *,
        step: int,
        started_at: float,
        data_time: float,
        losses: Mapping[str, object] = {},
        optimizer: Mapping[str, object] = {},
        dynamic: Mapping[str, object] = {},
        extra: Mapping[str, object] = {},
    ) -> None:
        if step < 1 or step > self.total_steps:
            raise ValueError("step must be within the configured epoch")
        finished_at = self.clock()
        iteration_time = max(0.0, finished_at - started_at)
        values: dict[str, float] = {
            "data_time": data_time,
            "iteration_time": iteration_time,
            "iter_per_sec": 1.0 / iteration_time if iteration_time > 0.0 else 0.0,
        }
        for group in (losses, optimizer, dynamic):
            for name, raw_value in group.items():
                value = _as_float(raw_value)
                if value is not None:
                    values[str(name)] = value
        self._meters.update(**values)
        self._last_finished_at = finished_at
        if step == 1 or step % self.print_freq == 0 or step == self.total_steps:
            self._emit(step, losses=losses, optimizer=optimizer, dynamic=dynamic, extra=extra)

    def _average(self, name: str) -> float | None:
        return self._meters.meters[name].global_avg if name in self._meters.meters else None

    def _emit(
        self,
        step: int,
        *,
        losses: Mapping[str, object],
        optimizer: Mapping[str, object],
        dynamic: Mapping[str, object],
        extra: Mapping[str, object],
    ) -> None:
        elapsed = self.clock() - self._epoch_started_at
        average_iteration = self._average("iteration_time") or 0.0
        eta_seconds = max(0.0, self.total_steps - step) * average_iteration
        groups = [
            f"[{self.label}] epoch={self.epoch}/{self.total_epochs} step={step}/{self.total_steps} eta={timedelta(seconds=int(eta_seconds))}",
        ]
        if losses:
            groups.append("loss " + " ".join(
                f"{name}={_format_value(self._average(name) or 0.0)}" for name in losses if self._average(name) is not None
            ))
        if optimizer:
            groups.append("optim " + " ".join(
                f"{name}={_format_value(_as_float(value) or 0.0)}" for name, value in optimizer.items() if _as_float(value) is not None
            ))
        groups.append(
            "perf "
            f"iter_s={_format_value(self._average('iter_per_sec') or 0.0)} "
            f"data_time={_format_value(self._average('data_time') or 0.0)}s "
            f"iteration_time={_format_value(self._average('iteration_time') or 0.0)}s"
        )
        groups.append("vram " + _format_memory(self.device))
        if dynamic:
            rendered: list[str] = []
            for name, value in dynamic.items():
                current = _as_float(value)
                average = self._average(str(name))
                if current is not None and average is not None:
                    rendered.append(f"{name}={_format_value(current)} mean_{name}={_format_value(average)}")
            if rendered:
                groups.append("routing " + " ".join(rendered))
        if extra:
            rendered_extra = [f"{name}={value}" for name, value in extra.items() if value is not None]
            if rendered_extra:
                groups.append("meta " + " ".join(rendered_extra))
        self.logger.info(" | ".join(groups) + f" elapsed={elapsed:.1f}s")

    def log_summary(self, title: str, metrics: Mapping[str, object]) -> None:
        self.logger.info("\n%s", format_result_table(title, metrics))


__all__ = ["BatchProgressReporter", "format_result_table"]
