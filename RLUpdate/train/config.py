"""Configuration and artifact-writing contracts for formal RLUpdate training."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import torch

from RLUpdate.catalog.models import ObjectiveRoute
from RLUpdate.src.modeling import (
    get_default_dec_layers,
    get_default_detector_pth,
    get_model_spec,
)
from RLUpdate.src.rollout import RLBatchConfig
from RLUpdate.train.artifact_provenance import (
    TrainProvenance,
    attach_artifact_provenance,
    get_git_commit,
)


TRAIN_MODES = ("tier_ppo", "ccm_pretrain")
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "defaults"
OUTPUTS_ROOT = (Path.home() / "ComputerVision" / "OnTraining" / "VibeRDP" / "outputs" / "rlupdate").resolve()
_ROUTE_NAMES = frozenset(route.value for route in ObjectiveRoute)
_CCM_VARIANTS = frozenset(
    {
        "baseline",
        "token_pool",
        "light_conv",
        "slim_dilated",
        "es_moe_light_conv",
        "es_moe",
    }
)
_COMPLEXITY_INPUT_SOURCES = frozenset({"flatten_token", "projector_p4"})


def _default_dataset_dir() -> Path:
    configured = os.environ.get("COCO_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.home() / "datasets" / "coco2017").resolve()


def _run_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y-%m-%d_%H")


def _resolve_output_dir(*, output_root: str, mode: str, model_size: str, now: datetime | None = None) -> Path:
    return (
        Path(output_root).expanduser().resolve()
        / "rlupdate"
        / mode
        / model_size
        / _run_stamp(now)
    )


def _coerce_paths(values: object) -> tuple[Path, ...]:
    if values is None:
        return ()
    raw_values: Iterable[object] = (values,) if isinstance(values, (str, Path)) else values  # type: ignore[assignment]
    normalized: list[Path] = []
    for value in raw_values:
        text = str(value).strip()
        if not text:
            raise ValueError("catalog paths must be nonempty")
        normalized.append(Path(text).expanduser().resolve())
    return tuple(normalized)


def _coerce_routes(values: object) -> tuple[str, ...]:
    if values is None:
        return tuple(route.value for route in ObjectiveRoute)
    if isinstance(values, str):
        raw_values = tuple(part.strip() for part in values.split(",") if part.strip())
    else:
        raw_values = tuple(str(value).strip() for value in values)  # type: ignore[arg-type]
    return tuple(value.lower() for value in raw_values)


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or int(value) < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return int(value)


def _require_nonnegative_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{field_name} must be a finite nonnegative number")
    return normalized


def _require_positive_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{field_name} must be a finite positive number")
    return normalized


@dataclass(frozen=True)
class ModelConfig:
    """Detector identity used to reject cross-artifact training mistakes."""

    size: str
    base_detector_pth: str
    dec_layers: int
    num_queries: int
    backbone_modules_pth: str | None = None


@dataclass(frozen=True)
class DatasetConfig:
    file: str
    dir: Path


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "cuda"
    output_dir: Path = Path("outputs")
    num_workers: int = 4
    seed: int = 42
    dry_run: bool = False
    print_freq: int = 10

    def __post_init__(self) -> None:
        if int(self.num_workers) < 0:
            raise ValueError("num_workers must be nonnegative")
        _require_positive_int(self.print_freq, "runtime.print_freq")
        object.__setattr__(self, "output_dir", Path(self.output_dir).expanduser().resolve())


@dataclass(frozen=True)
class TierPPOConfig:
    """标定四 tier 路由的 FP32、batch-size-one 训练配置。"""

    catalog_paths: tuple[Path, ...] = ()
    routes: tuple[str, ...] = tuple(route.value for route in ObjectiveRoute)
    epochs: int = 1
    rollout_steps: int = 64
    minibatch_size: int = 16
    learning_rate: float = 3e-4
    quality_temperature: float = 0.1
    image_quality_tolerance: float = 0.05
    quality_penalty_coef: float = 2.0
    complexity_loss_coef: float = 0.5
    collapse_penalty_coef: float = 0.1
    entropy_coef: float = 0.01
    margin_threshold: float = 0.15
    routing_overhead_ms: float = 0.0
    complexity_bypass_threshold: float | None = None
    ccm_variant: str = "baseline"
    ccm_hidden_channels: int | None = None
    complexity_input_source: str = "flatten_token"
    use_ccm: bool = True
    ccm_checkpoint_pth: Path | None = None
    use_state_spatial_encoder: bool = False
    training_precision: str = "fp32"

    def __post_init__(self) -> None:
        object.__setattr__(self, "catalog_paths", _coerce_paths(self.catalog_paths))
        normalized_routes = _coerce_routes(self.routes)
        if not normalized_routes or any(route not in _ROUTE_NAMES for route in normalized_routes):
            raise ValueError("routes must be a nonempty subset of accuracy, balanced, latency")
        if len(set(normalized_routes)) != len(normalized_routes):
            raise ValueError("routes must not contain duplicates")
        object.__setattr__(self, "routes", normalized_routes)
        if str(self.training_precision).lower() != "fp32":
            raise ValueError("TierPPO training_precision must be fp32")
        object.__setattr__(self, "training_precision", "fp32")
        _require_positive_int(self.epochs, "epochs")
        _require_positive_int(self.rollout_steps, "rollout_steps")
        _require_positive_int(self.minibatch_size, "minibatch_size")
        _require_positive_float(self.learning_rate, "learning_rate")
        _require_positive_float(self.quality_temperature, "quality_temperature")
        for field_name in (
            "image_quality_tolerance",
            "quality_penalty_coef",
            "complexity_loss_coef",
            "collapse_penalty_coef",
            "entropy_coef",
            "margin_threshold",
            "routing_overhead_ms",
        ):
            _require_nonnegative_float(getattr(self, field_name), field_name)
        if self.complexity_bypass_threshold is not None:
            _require_nonnegative_float(self.complexity_bypass_threshold, "complexity_bypass_threshold")
        variant = str(self.ccm_variant).strip().lower()
        if variant not in _CCM_VARIANTS:
            raise ValueError(f"ccm_variant must be one of {sorted(_CCM_VARIANTS)}")
        object.__setattr__(self, "ccm_variant", variant)
        if self.ccm_checkpoint_pth is not None:
            object.__setattr__(
                self,
                "ccm_checkpoint_pth",
                Path(self.ccm_checkpoint_pth).expanduser().resolve(),
            )
            if not self.use_ccm:
                raise ValueError("ccm_checkpoint_pth requires use_ccm=True")
        if self.ccm_hidden_channels is not None:
            _require_positive_int(self.ccm_hidden_channels, "ccm_hidden_channels")
        source = str(self.complexity_input_source).strip().lower()
        if source not in _COMPLEXITY_INPUT_SOURCES:
            raise ValueError("complexity_input_source must be flatten_token or projector_p4")
        object.__setattr__(self, "complexity_input_source", source)
        self.batch_config()

    def batch_config(self) -> RLBatchConfig:
        return RLBatchConfig(
            detector_rollout_batch_size=1,
            rollout_steps_per_update=int(self.rollout_steps),
            ppo_minibatch_size=int(self.minibatch_size),
        )


@dataclass(frozen=True)
class CcmPretrainConfig:
    """既有 CCM 的独立预训练配置；它不改变 Pair 决策结构。"""

    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    train_batches: int | None = None
    val_batches: int = 200
    swap_test_interval: int = 5

    def __post_init__(self) -> None:
        _require_positive_int(self.batch_size, "ccm_pretrain.batch_size")
        _require_positive_int(self.epochs, "ccm_pretrain.epochs")
        _require_positive_float(self.learning_rate, "ccm_pretrain.learning_rate")
        _require_nonnegative_float(self.weight_decay, "ccm_pretrain.weight_decay")
        if self.train_batches is not None:
            _require_positive_int(self.train_batches, "ccm_pretrain.train_batches")
        _require_positive_int(self.val_batches, "ccm_pretrain.val_batches")
        _require_positive_int(self.swap_test_interval, "ccm_pretrain.swap_test_interval")


@dataclass(frozen=True)
class TrainConfig:
    """训练入口解析后的完整配置，并携带可写入工件的来源信息。"""
    mode: str
    model: ModelConfig
    dataset: DatasetConfig
    runtime: RuntimeConfig
    tier_ppo: TierPPOConfig = field(default_factory=TierPPOConfig)
    ccm_pretrain: CcmPretrainConfig = field(default_factory=CcmPretrainConfig)
    config_path: Path | None = None
    provenance: TrainProvenance | None = None

    def __post_init__(self) -> None:
        normalized_mode = str(self.mode).strip().lower()
        if normalized_mode not in TRAIN_MODES:
            raise ValueError(f"Unsupported RLUpdate train mode: {normalized_mode}")
        object.__setattr__(self, "mode", normalized_mode)
        if normalized_mode == "tier_ppo" and not self.tier_ppo.catalog_paths:
            raise ValueError("tier_ppo requires at least one catalog path")

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe resolved configuration without hidden defaults."""

        def normalize(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {str(key): normalize(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [normalize(item) for item in value]
            return value

        payload = normalize(asdict(self))
        payload["config_path"] = str(self.config_path) if self.config_path is not None else None
        if self.provenance is not None:
            payload["git_commit"] = self.provenance.git_commit
            payload["provenance"] = self.provenance.as_dict()
        return payload


def log_dir(config: TrainConfig) -> Path:
    output_dir = Path(config.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _write_json(path: Path, payload: dict[str, Any], *, newline: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=None if newline else 2, ensure_ascii=False)
    with path.open("a" if newline else "w", encoding="utf-8") as handle:
        handle.write(serialized)
        if newline:
            handle.write("\n")
    return path


def attach_provenance_to_config(config: TrainConfig, provenance: TrainProvenance) -> TrainConfig:
    return replace(config, provenance=provenance)


def git_commit(config: TrainConfig) -> str | None:
    return get_git_commit(config.provenance)


def with_artifact_provenance(
    config: TrainConfig,
    payload: dict[str, Any],
    *,
    include_context: bool = False,
) -> dict[str, Any]:
    return attach_artifact_provenance(payload, config.provenance, include_context=include_context)


def write_json_artifact(
    path: Path,
    config: TrainConfig,
    payload: dict[str, Any],
    *,
    newline: bool = False,
    include_context: bool = False,
) -> Path:
    return _write_json(
        path,
        with_artifact_provenance(config, payload, include_context=include_context),
        newline=newline,
    )


def write_resolved_config(config: TrainConfig) -> Path:
    return write_json_artifact(log_dir(config) / "resolved_config.json", config, config.as_dict(), include_context=True)


def write_run_summary(config: TrainConfig, payload: dict[str, Any]) -> Path:
    return write_json_artifact(log_dir(config) / "run_summary.json", config, payload, include_context=True)


def write_train_log(config: TrainConfig, payload: dict[str, Any]) -> Path:
    return write_json_artifact(log_dir(config) / "train_log.jsonl", config, payload, newline=True)


def write_final_report(config: TrainConfig, payload: dict[str, Any]) -> Path:
    return write_json_artifact(log_dir(config) / "final_report.json", config, payload)


def save_checkpoint_artifact(path: Path, config: TrainConfig, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(with_artifact_provenance(config, payload), path)
    return path


def load_config(config_json: str | Path | None, *, model_size_hint: str | None = None) -> dict[str, Any]:
    if config_json is None:
        model_size = (model_size_hint or "base").strip().lower()
        config_path = DEFAULT_CONFIG_DIR / f"coco_{model_size}.json"
    else:
        config_path = Path(config_json).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config JSON not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("training config must be a JSON object")
    return raw


def _merge_override(config_data: dict[str, Any], section: str, key: str, value: Any) -> None:
    if value is None:
        return
    config_data.setdefault(section, {})
    config_data[section][key] = value


def resolve_config(args: Namespace, now: datetime | None = None) -> TrainConfig:
    """合并 JSON 与 CLI 输入，并在执行前固定训练模式和关键约束。"""

    initial_model_size = getattr(args, "model_size", None) or "base"
    raw = load_config(getattr(args, "config_json", None), model_size_hint=initial_model_size)
    _merge_override(raw, "train", "mode", getattr(args, "mode", None))
    _merge_override(raw, "model", "size", getattr(args, "model_size", None))
    _merge_override(raw, "model", "base_detector_pth", getattr(args, "base_detector_pth", None))
    _merge_override(
        raw,
        "model",
        "backbone_modules_pth",
        getattr(args, "backbone_modules_pth", None),
    )
    _merge_override(raw, "dataset", "dir", getattr(args, "dataset_dir", None))
    _merge_override(raw, "dataset", "file", getattr(args, "dataset_file", None))
    _merge_override(raw, "runtime", "output_dir", getattr(args, "output_dir", None))
    _merge_override(raw, "runtime", "device", getattr(args, "device", None))
    _merge_override(raw, "runtime", "num_workers", getattr(args, "num_workers", None))
    _merge_override(raw, "runtime", "seed", getattr(args, "seed", None))
    _merge_override(raw, "runtime", "dry_run", getattr(args, "dry_run", None))
    _merge_override(raw, "runtime", "print_freq", getattr(args, "print_freq", None))

    tier_overrides = {
        "catalog_paths": getattr(args, "catalog_json", None),
        "routes": getattr(args, "routes", None),
        "epochs": getattr(args, "epochs", None),
        "rollout_steps": getattr(args, "rollout_steps_per_update", None),
        "minibatch_size": getattr(args, "ppo_minibatch_size", None),
        "learning_rate": getattr(args, "learning_rate", None),
        "quality_temperature": getattr(args, "quality_temperature", None),
        "image_quality_tolerance": getattr(args, "image_quality_tolerance", None),
        "quality_penalty_coef": getattr(args, "quality_penalty_coef", None),
        "complexity_loss_coef": getattr(args, "complexity_loss_coef", None),
        "collapse_penalty_coef": getattr(args, "collapse_penalty_coef", None),
        "entropy_coef": getattr(args, "entropy_coef", None),
        "margin_threshold": getattr(args, "margin_threshold", None),
        "routing_overhead_ms": getattr(args, "routing_overhead_ms", None),
        "complexity_bypass_threshold": getattr(args, "complexity_bypass_threshold", None),
        "ccm_variant": getattr(args, "ccm_variant", None),
        "ccm_hidden_channels": getattr(args, "ccm_hidden_channels", None),
        "complexity_input_source": getattr(args, "complexity_input_source", None),
        "use_ccm": getattr(args, "use_ccm", None),
        "ccm_checkpoint_pth": getattr(args, "ccm_checkpoint_pth", None),
        "use_state_spatial_encoder": getattr(args, "use_state_spatial_encoder", None),
    }
    for key, value in tier_overrides.items():
        _merge_override(raw, "tier_ppo", key, value)
    for key, argument_name in (
        ("batch_size", "ccm_batch_size"),
        ("epochs", "ccm_epochs"),
        ("learning_rate", "ccm_learning_rate"),
        ("weight_decay", "ccm_weight_decay"),
        ("train_batches", "ccm_train_batches"),
        ("val_batches", "ccm_val_batches"),
        ("swap_test_interval", "ccm_swap_test_interval"),
    ):
        _merge_override(raw, "ccm_pretrain", key, getattr(args, argument_name, None))

    mode = str(raw.get("train", {}).get("mode", "tier_ppo")).strip().lower()
    model_size = str(raw.get("model", {}).get("size", initial_model_size)).strip().lower()
    model_spec = get_model_spec(model_size)
    dataset_file = str(raw.get("dataset", {}).get("file", "coco")).strip().lower()
    if dataset_file != "coco":
        raise ValueError(f"RLUpdate.train currently only supports COCO, got {dataset_file}")
    dataset_dir_raw = raw.get("dataset", {}).get("dir")
    dataset_dir = Path(dataset_dir_raw).expanduser().resolve() if dataset_dir_raw else _default_dataset_dir()
    runtime_data = raw.get("runtime", {})
    runtime = RuntimeConfig(
        device=str(runtime_data.get("device", "cuda")),
        output_dir=_resolve_output_dir(
            output_root=str(runtime_data.get("output_dir", "outputs")),
            mode=mode,
            model_size=model_size,
            now=now,
        ),
        num_workers=int(runtime_data.get("num_workers", 4)),
        seed=int(runtime_data.get("seed", 42)),
        dry_run=bool(runtime_data.get("dry_run", False)),
        print_freq=int(runtime_data.get("print_freq", 10)),
    )
    tier_data = raw.get("tier_ppo", {})
    tier_ppo = TierPPOConfig(
        catalog_paths=_coerce_paths(tier_data.get("catalog_paths")),
        routes=_coerce_routes(tier_data.get("routes")),
        epochs=int(tier_data.get("epochs", 1)),
        rollout_steps=int(tier_data.get("rollout_steps", 64)),
        minibatch_size=int(tier_data.get("minibatch_size", 16)),
        learning_rate=float(tier_data.get("learning_rate", 3e-4)),
        quality_temperature=float(tier_data.get("quality_temperature", 0.1)),
        image_quality_tolerance=float(tier_data.get("image_quality_tolerance", 0.05)),
        quality_penalty_coef=float(tier_data.get("quality_penalty_coef", 2.0)),
        complexity_loss_coef=float(tier_data.get("complexity_loss_coef", 0.5)),
        collapse_penalty_coef=float(tier_data.get("collapse_penalty_coef", 0.1)),
        entropy_coef=float(tier_data.get("entropy_coef", 0.01)),
        margin_threshold=float(tier_data.get("margin_threshold", 0.15)),
        routing_overhead_ms=float(tier_data.get("routing_overhead_ms", 0.0)),
        complexity_bypass_threshold=tier_data.get("complexity_bypass_threshold"),
        ccm_variant=str(tier_data.get("ccm_variant", "baseline")),
        ccm_hidden_channels=(int(tier_data["ccm_hidden_channels"]) if tier_data.get("ccm_hidden_channels") is not None else None),
        complexity_input_source=str(tier_data.get("complexity_input_source", "flatten_token")),
        use_ccm=bool(tier_data.get("use_ccm", True)),
        ccm_checkpoint_pth=tier_data.get("ccm_checkpoint_pth"),
        use_state_spatial_encoder=bool(tier_data.get("use_state_spatial_encoder", False)),
        training_precision=str(tier_data.get("training_precision", "fp32")),
    )
    ccm_data = raw.get("ccm_pretrain", {})
    ccm_pretrain = CcmPretrainConfig(
        batch_size=int(ccm_data.get("batch_size", 16)),
        epochs=int(ccm_data.get("epochs", 50)),
        learning_rate=float(ccm_data.get("learning_rate", 1e-3)),
        weight_decay=float(ccm_data.get("weight_decay", 1e-4)),
        train_batches=(int(ccm_data["train_batches"]) if ccm_data.get("train_batches") is not None else None),
        val_batches=int(ccm_data.get("val_batches", 200)),
        swap_test_interval=int(ccm_data.get("swap_test_interval", 5)),
    )
    model_data = raw.get("model", {})
    model = ModelConfig(
        size=model_size,
        base_detector_pth=str(model_data.get("base_detector_pth") or get_default_detector_pth(model_size)),
        dec_layers=int(model_data.get("dec_layers", get_default_dec_layers(model_size))),
        num_queries=int(model_data.get("num_queries", model_spec.config_cls()().num_queries)),
        backbone_modules_pth=(
            str(Path(model_data["backbone_modules_pth"]).expanduser().resolve())
            if model_data.get("backbone_modules_pth") is not None
            else None
        ),
    )
    config_path = Path(args.config_json).expanduser().resolve() if getattr(args, "config_json", None) else None
    return TrainConfig(
        mode=mode,
        model=model,
        dataset=DatasetConfig(file=dataset_file, dir=dataset_dir),
        runtime=runtime,
        tier_ppo=tier_ppo,
        ccm_pretrain=ccm_pretrain,
        config_path=config_path,
    )


__all__ = [
    "CcmPretrainConfig",
    "DatasetConfig",
    "ModelConfig",
    "RuntimeConfig",
    "TRAIN_MODES",
    "TierPPOConfig",
    "TrainConfig",
    "attach_provenance_to_config",
    "git_commit",
    "load_config",
    "log_dir",
    "resolve_config",
    "save_checkpoint_artifact",
    "with_artifact_provenance",
    "write_final_report",
    "write_json_artifact",
    "write_resolved_config",
    "write_run_summary",
    "write_train_log",
]
