"""Structured W&B metric and summary logger for Encoder pruning & recovery pipelines.

Designed for remote SSH servers (online with automatic offline fallback):
- Logs only structured configurations, step/window/epoch metrics, and summaries.
- Never uploads large model checkpoints (.pth) or raw COCO prediction files.
- Keeps existing terminal progress and local JSON/JSONL files intact.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any

try:
    import wandb
except ImportError:
    wandb = None


VALID_WANDB_MODES = {"auto", "online", "offline", "disabled"}
DEFAULT_PROJECT = "PMDETR-Encoder"

_ACTIVE_WANDB_LOGGER: ContextVar["EncoderWandbLogger | None"] = ContextVar(
    "pmdetr_active_wandb_logger", default=None
)


def get_active_wandb_logger() -> "EncoderWandbLogger | None":
    """Return the active EncoderWandbLogger in the current context, if any."""
    return _ACTIVE_WANDB_LOGGER.get()


def validate_wandb_config(config: Mapping[str, Any]) -> None:
    """Validate optional ``logging.wandb`` configuration section."""
    logging_cfg = config.get("logging")
    if logging_cfg is None:
        return
    if not isinstance(logging_cfg, Mapping):
        raise ValueError("logging must be an object when present")
    wb = logging_cfg.get("wandb")
    if wb is None:
        return
    if not isinstance(wb, Mapping):
        raise ValueError("logging.wandb must be an object")
    allowed = {
        "enabled", "mode", "project", "entity", "name", "group",
        "job_type", "tags", "notes", "run_id", "resume", "log_every_n_steps",
    }
    unknown = set(wb) - allowed
    if unknown:
        raise ValueError(f"Unknown logging.wandb fields: {sorted(unknown)}")
    if "enabled" in wb and type(wb["enabled"]) is not bool:
        raise ValueError("logging.wandb.enabled must be true or false")
    if "mode" in wb and str(wb["mode"]) not in VALID_WANDB_MODES:
        raise ValueError(f"logging.wandb.mode must be one of {sorted(VALID_WANDB_MODES)}")
    for str_key in ("project", "entity", "name", "group", "job_type", "notes", "run_id", "resume"):
        if str_key in wb and wb[str_key] is not None and not isinstance(wb[str_key], str):
            raise ValueError(f"logging.wandb.{str_key} must be a string or null")
    if "tags" in wb and wb["tags"] is not None:
        if not isinstance(wb["tags"], list) or any(not isinstance(t, str) for t in wb["tags"]):
            raise ValueError("logging.wandb.tags must be a list of strings")
    if "log_every_n_steps" in wb and (
        type(wb["log_every_n_steps"]) is not int or wb["log_every_n_steps"] < 1
    ):
        raise ValueError("logging.wandb.log_every_n_steps must be a positive integer")


def _has_wandb_credentials() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc_path = Path.home() / ".netrc"
    if netrc_path.is_file():
        try:
            text = netrc_path.read_text(encoding="utf-8", errors="ignore")
            if "api.wandb.ai" in text:
                return True
        except OSError:
            pass
    if wandb is not None:
        try:
            login_fn = getattr(wandb, "login", None)
            if callable(login_fn):
                return bool(login_fn(prompt=False, anonymous="never"))
        except Exception:
            pass
    return False


def _sanitize_for_wandb(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_wandb(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_wandb(v) for v in value]
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


class EncoderWandbLogger:
    """Structured W&B session manager with auto offline fallback."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        stage: str,
        action: str,
        default_job_type: str | None = None,
    ) -> None:
        validate_wandb_config(config)
        logging_cfg = config.get("logging") if isinstance(config.get("logging"), Mapping) else {}
        wb = logging_cfg.get("wandb") if isinstance(logging_cfg.get("wandb"), Mapping) else {}

        env_mode = os.environ.get("WANDB_MODE", "").strip().lower()
        default_enabled = env_mode != "disabled"
        self.enabled: bool = bool(wb.get("enabled", default_enabled))
        self.configured_mode: str = str(wb.get("mode") or (env_mode if env_mode in VALID_WANDB_MODES else "auto"))
        if self.configured_mode == "disabled":
            self.enabled = False
        self.log_every_n_steps: int = int(wb.get("log_every_n_steps", 1))
        self.stage = stage
        self.action = action
        self.output_dir = Path(config["output_dir"]) if config.get("output_dir") else Path(".")
        self.project: str = str(wb.get("project") or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT)
        self.entity: str | None = wb.get("entity") or os.environ.get("WANDB_ENTITY") or None
        default_name = f"{stage}-{action}-{self.output_dir.name}"
        self.name: str = str(wb.get("name") or default_name)
        self.group: str = str(wb.get("group") or self.output_dir.name)
        self.job_type: str = str(wb.get("job_type") or default_job_type or action)
        user_tags = list(wb.get("tags") or [])
        model_family = (config.get("model") or {}).get("family") if isinstance(config.get("model"), Mapping) else None
        base_tags = [t for t in (stage, action, model_family) if t]
        self.tags: list[str] = list(dict.fromkeys([*base_tags, *user_tags]))
        self.notes: str | None = wb.get("notes")
        self.run_id: str | None = wb.get("run_id")
        self.resume: str | None = wb.get("resume")
        self.config_payload = _sanitize_for_wandb(dict(config))
        self.run: Any = None
        self.active_mode: str = "disabled"
        self._token: Any = None

    def _resolve_initial_mode(self) -> str:
        if not self.enabled or self.configured_mode == "disabled":
            return "disabled"
        if self.configured_mode in {"online", "offline"}:
            return self.configured_mode
        return "online" if _has_wandb_credentials() else "offline"

    def start(self) -> "EncoderWandbLogger":
        mode = self._resolve_initial_mode()
        if mode == "disabled":
            self.active_mode = "disabled"
            return self
        if wandb is None:
            print("[wandb] package 'wandb' is not installed; skipping W&B logging "
                  "(local JSON/JSONL logs remain active).", flush=True)
            self.active_mode = "disabled"
            return self

        self.output_dir.mkdir(parents=True, exist_ok=True)
        init_kwargs: dict[str, Any] = {
            "project": self.project,
            "entity": self.entity,
            "name": self.name,
            "group": self.group,
            "job_type": self.job_type,
            "tags": self.tags,
            "notes": self.notes,
            "config": self.config_payload,
            "dir": str(self.output_dir),
            "reinit": True,
        }
        if self.run_id:
            init_kwargs["id"] = self.run_id
            init_kwargs["resume"] = self.resume or "allow"
        elif self.resume:
            init_kwargs["resume"] = self.resume

        try:
            self.run = wandb.init(mode=mode, **init_kwargs)
            self.active_mode = mode
        except Exception as error:
            if mode == "online" and self.configured_mode == "auto":
                print(f"[wandb] online init failed ({error!r}); falling back to offline mode.", flush=True)
                try:
                    self.run = wandb.init(mode="offline", **init_kwargs)
                    self.active_mode = "offline"
                except Exception as fallback_error:
                    print(f"[wandb] offline fallback failed ({fallback_error!r}); disabling W&B for this run.",
                          flush=True)
                    self.run = None
                    self.active_mode = "disabled"
                    return self
            else:
                print(f"[wandb] init failed in mode={mode!r} ({error!r}); disabling W&B for this run.", flush=True)
                self.run = None
                self.active_mode = "disabled"
                return self

        self._define_axes()
        self._write_metadata_file()
        run_dir = getattr(self.run, "dir", None)
        url = getattr(self.run, "url", None)
        if self.active_mode == "offline":
            sync_target = Path(run_dir).parent if run_dir else (self.output_dir / "wandb" / "latest-run")
            print(f"[wandb] initialized (mode=offline, project={self.project}, name={self.name}). "
                  f"Sync later via: wandb sync {sync_target}", flush=True)
        else:
            print(f"[wandb] initialized (mode={self.active_mode}, project={self.project}, "
                  f"name={self.name}, url={url})", flush=True)
        return self

    def _define_axes(self) -> None:
        if self.run is None:
            return
        try:
            self.run.define_metric("prune/optimizer_step")
            self.run.define_metric("prune/*", step_metric="prune/optimizer_step")
            self.run.define_metric("prune_round/round")
            self.run.define_metric("prune_round/*", step_metric="prune_round/round")
            self.run.define_metric("recovery/optimizer_step")
            self.run.define_metric("recovery/*", step_metric="recovery/optimizer_step")
            self.run.define_metric("recovery_epoch/epoch")
            self.run.define_metric("recovery_epoch/*", step_metric="recovery_epoch/epoch")
            self.run.define_metric("eval/epoch")
            self.run.define_metric("eval/*", step_metric="eval/epoch")
            self.run.define_metric("calibrate/step")
            self.run.define_metric("calibrate/*", step_metric="calibrate/step")
        except Exception:
            pass

    def _write_metadata_file(self) -> None:
        if self.run is None:
            return
        run_dir = getattr(self.run, "dir", None)
        sync_dir = str(Path(run_dir).parent) if run_dir else str(self.output_dir / "wandb")
        record = {
            "stage": self.stage,
            "action": self.action,
            "mode": self.active_mode,
            "project": self.project,
            "entity": self.entity,
            "name": self.name,
            "group": self.group,
            "job_type": self.job_type,
            "run_id": getattr(self.run, "id", None),
            "url": getattr(self.run, "url", None),
            "run_dir": sync_dir,
            "sync_command": f"wandb sync {sync_dir}",
            "artifacts_policy": "metrics_and_config_only_no_checkpoints_or_predictions",
        }
        try:
            (self.output_dir / "wandb_run.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError:
            pass

    def log(self, metrics: Mapping[str, Any], *, commit: bool = True) -> None:
        if self.run is None:
            return
        payload: dict[str, Any] = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float, bool)) and value is not None:
                payload[str(key)] = value
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                if all(isinstance(x, (int, float)) for x in value):
                    payload[str(key)] = list(value)
        if not payload:
            return
        try:
            self.run.log(payload, commit=commit)
        except Exception as error:
            print(f"[wandb] log warning: {error!r}", flush=True)

    def should_log_step(self, step: int) -> bool:
        return step <= 1 or step % self.log_every_n_steps == 0

    def update_summary(self, values: Mapping[str, Any]) -> None:
        if self.run is None:
            return
        try:
            sanitized = _sanitize_for_wandb(dict(values))
            for key, value in sanitized.items():
                self.run.summary[str(key)] = value
        except Exception as error:
            print(f"[wandb] summary warning: {error!r}", flush=True)

    def log_widths(self, prefix: str, widths: Sequence[int], step_metric: dict[str, int] | None = None) -> None:
        if self.run is None or not widths:
            return
        row: dict[str, Any] = dict(step_metric or {})
        for block, width in enumerate(widths):
            row[f"{prefix}/block_{block:02d}"] = int(width)
        row[f"{prefix}/mean"] = sum(int(w) for w in widths) / len(widths)
        row[f"{prefix}/min"] = min(int(w) for w in widths)
        row[f"{prefix}/max"] = max(int(w) for w in widths)
        self.log(row)

    def log_ap_record(self, split_label: str, record: Mapping[str, Any], *, epoch: int | None = None) -> None:
        if self.run is None:
            return
        candidate = (record.get("candidate_result") or {}).get("metrics") or {}
        baseline = (record.get("baseline") or {}).get("metrics") or {}
        payload: dict[str, Any] = {}
        if epoch is not None:
            payload["eval/epoch"] = int(epoch)
        for key in ("AP", "AP50", "AP75", "APS", "APM", "APL"):
            if candidate.get(key) is not None:
                payload[f"eval/{split_label}_{key}"] = float(candidate[key])
            if baseline.get(key) is not None:
                payload[f"eval/baseline_{key}"] = float(baseline[key])
        if record.get("ap_drop_pp") is not None:
            payload[f"eval/{split_label}_ap_drop_pp"] = float(record["ap_drop_pp"])
        self.log(payload)
        summary_update: dict[str, Any] = {
            f"eval/{split_label}/ap_drop_pp": record.get("ap_drop_pp"),
            f"eval/{split_label}/quality_state": record.get("quality_state"),
            f"eval/{split_label}/metrics": candidate,
            "eval/baseline/metrics": baseline,
        }
        self.update_summary(summary_update)

    def finish(self, exit_code: int = 0) -> None:
        if self.run is None:
            return
        try:
            self.run.finish(exit_code=exit_code)
        except Exception as error:
            print(f"[wandb] finish warning: {error!r}", flush=True)
        finally:
            self.run = None

    def __enter__(self) -> "EncoderWandbLogger":
        self._token = _ACTIVE_WANDB_LOGGER.set(self)
        return self.start()

    def __exit__(self, exc_type, _exc, _tb) -> bool:
        try:
            self.finish(exit_code=0 if exc_type is None else 1)
        finally:
            if self._token is not None:
                _ACTIVE_WANDB_LOGGER.reset(self._token)
                self._token = None
        return False
