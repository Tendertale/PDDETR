"""Opt-in MLflow tracking for existing PMDETR experiment loops."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable


class _ActiveRun:
    def __init__(self, client: Any, run: Any, *, owned: bool) -> None:
        self.client = client
        self.run = run
        self.owned = owned
        self.enabled = True
        self.warned = False
        self.event_step = 0


_ACTIVE_RUN: ContextVar[_ActiveRun | None] = ContextVar("pmdetr_mlflow_run", default=None)


def _message(text: str) -> None:
    print(f"[mlflow] {text}", file=sys.stderr, flush=True)


def _safe_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:250] or "value"


def _params(value: Any, prefix: str = "") -> dict[str, str]:
    flattened: dict[str, str] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_params(child, name))
    elif value is not None:
        if isinstance(value, (list, tuple)):
            try:
                rendered = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
            except (TypeError, ValueError):
                return flattened
        elif isinstance(value, (str, int, float, bool)):
            rendered = str(value)
        else:
            return flattened
        if prefix and len(rendered) <= 500:
            flattened[_safe_key(prefix)] = rendered
    return flattened


def _scalar_metrics(value: Any, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_scalar_metrics(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if prefix and math.isfinite(number):
            flattened[_safe_key(prefix)] = number
    return flattened


def encoder_report_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Extract measured AP and latency, plus structural counts, from a pipeline report."""
    metrics = _scalar_metrics(report["structure"], "structure")
    metrics.update(_scalar_metrics(report.get("latency_summary"), "latency"))
    for stage, record in report["ap"].items():
        if record is None:
            continue
        metrics.update(_scalar_metrics(record.get("metrics", record), f"ap.{stage}"))
        metrics.update(_scalar_metrics(record.get("ap_drop_pp"), f"ap.{stage}.ap_drop_pp"))
    return metrics


def _disable(state: _ActiveRun, operation: str, error: Exception) -> None:
    state.enabled = False
    if not state.warned:
        _message(f"tracking disabled after {operation} failed: {error!r}")
        state.warned = True


def log_metrics(metrics: Mapping[str, object], *, step: int | None = None) -> None:
    """Log finite scalar metrics when a tracking run is active; otherwise do nothing."""
    state = _ACTIVE_RUN.get()
    if state is None or not state.enabled:
        return

    clean: dict[str, float] = {}
    for key, raw in metrics.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if math.isfinite(value):
            clean[_safe_key(str(key))] = value
    if not clean:
        return

    if step is None:
        step = state.event_step
        state.event_step += 1
    else:
        step = max(0, int(step))
        state.event_step = max(state.event_step, step + 1)
    try:
        state.client.log_metrics(clean, step=step)
    except Exception as error:
        _disable(state, "metric logging", error)


def log_event(phase: str, payload: Mapping[str, object]) -> None:
    """Record a status phase and any scalar values carried by its status event."""
    state = _ACTIVE_RUN.get()
    if state is None or not state.enabled:
        return
    try:
        state.client.set_tag("pmdetr.last_phase", str(phase)[:500])
    except Exception as error:
        _disable(state, "phase tagging", error)
        return

    metrics = _scalar_metrics(payload, f"event.{phase}")
    log_metrics(metrics)


def log_artifact(path: Path) -> None:
    """Attach a report when a training run is being tracked."""
    state = _ACTIVE_RUN.get()
    if state is not None and state.enabled:
        try:
            state.client.log_artifact(str(path))
        except Exception as error:
            _disable(state, "artifact logging", error)


@contextmanager
def tracking_run(
    run_name: str,
    *,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, object] | None = None,
):
    """Start an MLflow run only when explicitly enabled with MLFLOW_TRACKING_URI."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        yield None
        return
    if os.getenv("RANK", "0") not in {"", "0"}:
        yield None
        return
    existing = _ACTIVE_RUN.get()
    if existing is not None:
        yield existing.run
        return

    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "PMDETR"))
        external_run = mlflow.active_run()
        owned = external_run is None
        run = mlflow.start_run(run_name=run_name, tags=dict(tags or {})) if owned else external_run
    except Exception as error:
        _message(f"not tracking this run ({error!r}); experiment execution continues")
        yield None
        return

    state = existing or _ActiveRun(mlflow, run, owned=owned)
    token = _ACTIVE_RUN.set(state)
    status = "FINISHED"
    try:
        if owned and params:
            try:
                mlflow.log_params(_params(params))
            except Exception as error:
                _disable(state, "parameter logging", error)
        yield run
    except BaseException:
        status = "FAILED"
        raise
    finally:
        _ACTIVE_RUN.reset(token)
        if state.owned:
            try:
                mlflow.end_run(status=status)
            except Exception as error:
                _disable(state, "run finalization", error)


def tracked_entrypoint(
    entrypoint: str,
    *,
    worker_commands: tuple[str, ...] = (),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a JSON-config CLI action in one run without changing its execution."""
    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            argv = sys.argv[1:]
            if (not os.getenv("MLFLOW_TRACKING_URI") or "--help" in argv
                    or any(command in argv for command in worker_commands)):
                return function(*args, **kwargs)

            cli_params: dict[str, str] = {}
            positionals: list[str] = []
            index = 0
            while index < len(argv):
                arg = argv[index]
                if arg.startswith("--"):
                    key = _safe_key(arg[2:])
                    if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                        cli_params[key] = argv[index + 1]
                        index += 1
                    else:
                        cli_params[key] = "true"
                elif not arg.lower().endswith(".json") and not Path(arg).is_file():
                    positionals.append(arg)
                index += 1

            config_path: Path | None = None
            if "--config" in argv:
                index = argv.index("--config")
                if index + 1 < len(argv):
                    config_path = Path(argv[index + 1])
            if config_path is None:
                config_path = next(
                    (Path(arg) for arg in argv if arg.lower().endswith(".json") and Path(arg).is_file()),
                    None,
                )

            config: dict[str, Any] = dict(cli_params)
            if config_path is not None and config_path.is_file():
                try:
                    loaded = json.loads(config_path.read_text(encoding="utf-8-sig"))
                    if isinstance(loaded, dict):
                        config.update(loaded)
                except (OSError, ValueError):
                    pass

            action = (positionals[0] if positionals else
                      str(config.get("action", entrypoint.rsplit(".", 1)[-1])))
            output_dir = config.get("output_dir") or config.get("output", "")
            run_name = f"{entrypoint}:{action}:{Path(str(output_dir)).name or 'run'}"
            tags = {
                "pmdetr.entrypoint": entrypoint,
                "pmdetr.action": action,
                "pmdetr.output_dir": str(output_dir)[:500],
            }
            if config_path is not None:
                tags["pmdetr.config_path"] = str(config_path.resolve())[:500]
            with tracking_run(run_name, params=config, tags=tags):
                return function(*args, **kwargs)

        return wrapped

    return decorate


EDGE_PARAM_KEYS: tuple[str, ...] = (
    "model",
    "model_family",
    "resolution",
    "precision",
    "datasets",
    "device",
    "decoder_layers",
)

EDGE_METRIC_KEYS: tuple[str, ...] = (
    "mAP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "fwd_p50_ms",
    "core3_ms",
    "core2_ms",
    "FPS_3-1",
    "FPS_2-2",
    "rss_MB",
    "size_MB",
    "total_params_M",
    "enc_params_M",
)

EDGE_TAG_KEYS: tuple[str, ...] = (
    "bench_batch",
    "run_date",
    "source",
    "import_mode",
    "import_id",
    "source_path",
)

_AP_SCALE_KEYS = frozenset({"mAP", "AP50", "AP75", "APs", "APm", "APl", "AR100"})


def normalize_edge_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    """Keep only canonical edge metric keys and enforce 0-100 scale on AP/AR."""
    allowed = set(EDGE_METRIC_KEYS) | {"AR100"}
    out: dict[str, float] = {}
    for key, val in raw.items():
        if key not in allowed or val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        num = float(val)
        if not math.isfinite(num):
            continue
        if key in _AP_SCALE_KEYS:
            if 0.0 < num <= 1.0:
                num *= 100.0
            if not (0.0 <= num <= 100.0):
                raise ValueError(f"AP metric {key}={num} out of [0, 100] range")
        out[key] = round(num, 4)
    return out


def validate_edge_record(
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    tags: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, float], dict[str, str]]:
    """Validate and normalize an edge device record against the canonical schema."""
    missing_p = [k for k in EDGE_PARAM_KEYS if not str(params.get(k, "")).strip()]
    extra_p = [k for k in params if k not in EDGE_PARAM_KEYS]
    if missing_p or extra_p:
        raise ValueError(f"Edge params schema mismatch: missing={missing_p}, extra={extra_p}")

    missing_t = [k for k in EDGE_TAG_KEYS if not str(tags.get(k, "")).strip()]
    extra_t = [k for k in tags if k not in EDGE_TAG_KEYS]
    if missing_t or extra_t:
        raise ValueError(f"Edge tags schema mismatch: missing={missing_t}, extra={extra_t}")

    clean_params = {k: str(params[k]) for k in EDGE_PARAM_KEYS}
    clean_tags = {k: str(tags[k]) for k in EDGE_TAG_KEYS}
    clean_metrics = normalize_edge_metrics(metrics)
    return clean_params, clean_metrics, clean_tags


def log_edge_record(
    run_name: str,
    *,
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    tags: Mapping[str, str],
    artifacts: list[Path] | tuple[Path, ...] = (),
    experiment_name: str = "PMDETR - Pi 5 部署",
    tracking_uri: str | None = None,
) -> str | None:
    """Log one validated edge record via the official MLflow Python SDK."""
    clean_params, clean_metrics, clean_tags = validate_edge_record(params, metrics, tags)
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return None

    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name, tags=clean_tags) as run:
        mlflow.log_params(clean_params)
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)
        for art in artifacts:
            art_path = Path(art)
            if art_path.is_file():
                mlflow.log_artifact(str(art_path))
        return run.info.run_id


__all__ = [
    "EDGE_METRIC_KEYS", "EDGE_PARAM_KEYS", "EDGE_TAG_KEYS",
    "encoder_report_metrics", "log_artifact", "log_edge_record", "log_event",
    "log_metrics", "normalize_edge_metrics", "tracked_entrypoint",
    "tracking_run", "validate_edge_record",
]
