"""Flushed, line-oriented training progress for terminals and redirected logs."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
import time

from rfdetr.util.experiment_tracking import log_metrics


class TrainingProgress:
    def __init__(self, label: str, *, every: int = 10, seconds: float = 10.0):
        self.label = label
        self.every = every
        self.seconds = seconds

    def start_epoch(self, epoch: int, epochs: int, batches: int) -> None:
        self.epoch, self.epochs, self.batches = epoch, epochs, batches
        self.started = self.last_print = time.perf_counter()
        self.count = 0
        self.sums: dict[str, float] = {}
        self.latest: dict[str, float] = {}
        self._emit(0, "starting")

    def update(self, batch: int, losses: Mapping[str, float], *, detail: str = "") -> None:
        self.count += 1
        self.latest = dict(losses)
        for name, value in losses.items():
            self.sums[name] = self.sums.get(name, 0.0) + value
        now = time.perf_counter()
        if batch == 1 or batch == self.batches or batch % self.every == 0 or now - self.last_print >= self.seconds:
            self._emit(batch, detail)

    def _emit(self, batch: int, detail: str) -> None:
        now = time.perf_counter()
        elapsed = now - self.started
        fraction = batch / self.batches if self.batches else 0.0
        filled = min(20, int(20 * fraction))
        bar = "#" * filled + "-" * (20 - filled)
        eta_seconds = elapsed / batch * (self.batches - batch) if batch else 0.0
        eta = str(timedelta(seconds=int(eta_seconds))) if batch else "--:--:--"
        losses = " ".join(f"{name}={value:.4f}" for name, value in self.latest.items()) or "loss=--"
        print(f"[{self.label}] epoch={self.epoch}/{self.epochs} batch={batch}/{self.batches} "
              f"[{bar}] {fraction:.1%} ETA_epoch={eta} elapsed={timedelta(seconds=int(elapsed))} "
              f"{losses} {detail}".rstrip(), flush=True)
        prefix = f"progress.{self.label}"
        metrics = {
            f"{prefix}.epoch": self.epoch,
            f"{prefix}.batch": batch,
            f"{prefix}.fraction": fraction,
            f"{prefix}.eta_seconds": eta_seconds,
        }
        metrics.update({f"loss.{self.label}.current.{name}": value
                        for name, value in self.latest.items()})
        if self.count:
            metrics.update({f"loss.{self.label}.running_mean.{name}": value / self.count
                            for name, value in self.sums.items()})
        log_metrics(metrics, step=(self.epoch - 1) * self.batches + batch)
        self.last_print = now

    def finish_epoch(self, *, detail: str = "") -> None:
        self._emit(self.count, detail)
        averages = " ".join(f"batch_mean_{name}={value / self.count:.4f}" for name, value in self.sums.items()) if self.count else "loss=-- (no batches)"
        print(f"[{self.label}] epoch={self.epoch}/{self.epochs} summary batches={self.count}/{self.batches} "
              f"{averages} {detail}".rstrip(), flush=True)
        metrics = {f"loss.{self.label}.epoch_mean.{name}": value / self.count
                   for name, value in self.sums.items()} if self.count else {}
        if metrics:
            log_metrics(metrics, step=(self.epoch - 1) * self.batches + self.count)
