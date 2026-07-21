# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

from argparse import Namespace
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from RLUpdate.src.action_spaces import DEFAULT_QUERY_BUDGET_CANDIDATES
from RLUpdate.src.config import MixTrainStages
from RLUpdate.src.modeling import get_default_dec_layers
from RLUpdate.src.modeling import get_default_detector_pth
from RLUpdate.src.modeling import get_model_spec
from RLUpdate.src.rollout import RLBatchConfig
from RLUpdate.train.artifact_provenance import TrainProvenance
from RLUpdate.train.artifact_provenance import attach_artifact_provenance
from RLUpdate.train.artifact_provenance import get_git_commit


TRAIN_MODES = ("ab_ppo", "depth_ppo", "query_dpo", "depth_cycle", "ccm_pretrain", "mix_train")
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "defaults"
OUTPUTS_ROOT = (Path.home() / "ComputerVision" / "OnTraining" / "VibeRDP" / "outputs" / "rlupdate").resolve()


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _coerce_int_tuple(values: Any, default_values: tuple[int, ...]) -> tuple[int, ...]:
    """把配置值统一整理成整数元组。"""
    if values is None:
        return tuple(int(value) for value in default_values)
    if isinstance(values, str):
        items = [item.strip() for item in values.split(",") if item.strip()]
        return tuple(int(item) for item in items)
    return tuple(int(item) for item in values)


def _default_dataset_dir() -> Path:
    """解析默认的 COCO 数据集目录。"""
    env_root = os.environ.get("COCO_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (Path.home() / "datasets" / "coco2017").resolve()


def _run_stamp(now=None) -> str:
    """生成本次运行使用的时间标签。"""
    return (now or datetime.now()).strftime("%Y-%m-%d_%H")


def _resolve_output_dir(
    *,
    output_root: str,
    mode: str,
    model_size: str,
    now=None,
) -> Path:
    """按 mode 和模型尺寸生成输出目录。"""
    return (
        Path(output_root).expanduser().resolve()
        / "rlupdate"
        / str(mode)
        / str(model_size)
        / _run_stamp(now)
    )


@dataclass(frozen=True)
class ModelConfig:
    """描述 detector 主体配置。"""

    size: str
    base_detector_pth: str
    dec_layers: int
    num_queries: int


@dataclass(frozen=True)
class DatasetConfig:
    """描述训练数据集来源。"""

    file: str
    dir: Path


@dataclass(frozen=True)
class RuntimeConfig:
    """描述运行环境和输出位置。"""

    device: str = "cuda"
    output_dir: Path = Path("outputs")
    num_workers: int = 4
    seed: int = 42
    dry_run: bool = False


@dataclass(frozen=True)
class DepthConfig:
    """描述 depth PPO 的训练超参数。

    2026-05-13 reward 重写: accuracy_coef 语义从 '正向精度奖励权重' 变为
    '容忍带内微小精度 shaping 权重'. 默认值从 2.0 降至 0.1, speed_coef
    从 0.05 升至 1.0, complexity_coef 从 0.25 降至 0.05 (gated).
    2026-05-19 v9: complexity_coef 升至 0.75, 对齐 7:2:1 三因子复杂度公式
    与 COCO 深度分布边界。
    """

    candidates: tuple[int, ...]
    epochs: int = 1
    rollout_steps: int = 64
    minibatch_size: int = 16
    learning_rate: float = 3e-4
    accuracy_coef: float = 0.1  # v10 (2026-05-28): accuracy penalty in per-step reward, 2x amplified in compute_ppo_rewards
    speed_coef: float = 1.0
    complexity_coef: float = 0.75  # v9 (2026-05-19): aligns with 7:2:1 oracle and COCO depth bands
    complexity_loss_coef: float = 0.5
    collapse_penalty_coef: float = 0.1
    entropy_coef: float = 0.01
    complexity_bypass_threshold: float | None = None
    ccm_variant: str = "baseline"
    ccm_hidden_channels: int | None = None
    complexity_input_source: str = "flatten_token"
    use_ccm: bool = True
    use_state_spatial_encoder: bool = False
    enable_latency_reward: bool = False
    latency_profile_json: str | None = None

    def batch_config(self) -> RLBatchConfig:
        """构建 depth PPO 使用的批配置。"""
        return RLBatchConfig(
            detector_rollout_batch_size=1,
            rollout_steps_per_update=int(self.rollout_steps),
            ppo_minibatch_size=int(self.minibatch_size),
        )


@dataclass(frozen=True)
class QueryConfig:
    """Query DPO 训练配置。

    DPO (Direct Preference Optimization) 用于离线训练 query scorer：
    对每张图评估多个候选 budget，构造 pairwise preference，
    用 Bradley-Terry 风格目标学习 content-aware query budget 选择器。
    """

    candidates: tuple[int, ...] = tuple(DEFAULT_QUERY_BUDGET_CANDIDATES)
    epochs: int = 5
    learning_rate: float = 3e-4
    dpo_beta: float = 0.1
    accuracy_coef: float = 1.0
    speed_coef: float = 0.3
    latency_profile_json: str | None = None
    pair_construction: str = "dominance"
    images_per_epoch: int = 500


@dataclass(frozen=True)
class AdaptConfig:
    """描述 detector adapt 阶段的训练超参数。"""

    epochs: int = 1
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 1e-4
    num_workers: int = 0
    run_test: bool = False
    fixed_query_budget: int | None = None


@dataclass(frozen=True)
class CcmPretrainConfig:
    """CCM 独立预训练配置.

    2026-05-19: Phase 8b 新增，先在冻结 detector runtime features 上
    预训练 CCM，再供 PPO 阶段加载使用。
    """

    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    train_batches: int | None = None
    val_batches: int = 200
    swap_test_interval: int = 5


@dataclass(frozen=True)
class TrainConfig:
    """聚合 train 入口用到的全部配置。"""

    mode: str
    model: ModelConfig
    dataset: DatasetConfig
    runtime: RuntimeConfig
    depth: DepthConfig
    query: QueryConfig
    adapt: AdaptConfig
    ccm_pretrain: CcmPretrainConfig = field(default_factory=CcmPretrainConfig)
    config_path: Path | None = None
    mix: MixTrainStages = field(default_factory=lambda: MixTrainStages(skip_a=False, skip_b=False))
    provenance: TrainProvenance | None = None

    def as_dict(self) -> dict[str, Any]:
        """转成可落盘的普通字典。"""
        payload = asdict(self)
        payload["dataset"]["dir"] = str(self.dataset.dir)
        payload["runtime"]["output_dir"] = str(self.runtime.output_dir)
        payload["config_path"] = str(self.config_path) if self.config_path is not None else None
        if self.provenance is not None:
            payload["git_commit"] = self.provenance.git_commit
            payload["provenance"] = self.provenance.as_dict()
        return payload


def log_dir(config: TrainConfig) -> Path:
    """返回并创建本次训练的输出目录。"""
    output_dir = Path(config.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _write_json(path: Path, payload: dict[str, Any], *, newline: bool = False) -> Path:
    """把 JSON 结果写到目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if newline:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False))
            handle.write("\n")
    else:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _normalize_final_report_value(value: Any) -> Any:
    """规范化 final_report 内容。

    规则:
    - 所有 float 保留 6 位小数
    - 所有位于 outputs/rlupdate 下的绝对路径转成相对路径
    """
    if isinstance(value, dict):
        return {str(key): _normalize_final_report_value(subvalue) for key, subvalue in value.items()}
    if isinstance(value, list):
        return [_normalize_final_report_value(item) for item in value]
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else value
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str) and value.startswith("/"):
        try:
            resolved = Path(value).expanduser().resolve()
            if resolved == OUTPUTS_ROOT or OUTPUTS_ROOT in resolved.parents:
                return str(resolved.relative_to(OUTPUTS_ROOT))
        except (OSError, RuntimeError, ValueError):
            return value
    return value


def parse_latency_profile_file(path: str | Path | None) -> dict[tuple[int, int], float]:
    """解析统一 eval 延迟标定文件；其他历史口径不参与训练。"""
    if not path:
        return {}
    profile_file = Path(path).expanduser().resolve()
    if not profile_file.exists():
        return {}
    try:
        raw = json.loads(profile_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}

    if not isinstance(raw, dict):
        return {}
    metric = raw.get("latency_metric")
    if not isinstance(metric, dict) or metric.get("name") != "eval_latency_ms":
        return {}
    entries = raw.get("eval_latency")
    if not isinstance(entries, dict):
        return {}

    latency_map: dict[tuple[int, int], float] = {}
    for key, value in entries.items():
        if not isinstance(value, (int, float)):
            continue
        parts = str(key).split("_")
        if len(parts) != 2:
            continue
        try:
            depth = int(parts[0])
            query = int(parts[1])
        except (ValueError, IndexError):
            continue
        latency_map[(depth, query)] = float(value)
    return latency_map


def _report_path(config: TrainConfig, filename: str) -> Path:
    """拼接输出目录下的报告路径。"""
    return log_dir(config) / filename


def attach_provenance_to_config(config: TrainConfig, provenance: TrainProvenance) -> TrainConfig:
    """把一次运行的 provenance 固定到 TrainConfig。"""
    return replace(config, provenance=provenance)


def git_commit(config: TrainConfig) -> str | None:
    """读取当前 TrainConfig 绑定的 git commit。"""
    return get_git_commit(config.provenance)


def with_artifact_provenance(
    config: TrainConfig,
    payload: dict[str, Any],
    *,
    include_context: bool = False,
) -> dict[str, Any]:
    """给 artifact payload 补充统一 provenance。"""
    return attach_artifact_provenance(
        payload,
        config.provenance,
        include_context=include_context,
    )


def write_json_artifact(
    path: Path,
    config: TrainConfig,
    payload: dict[str, Any],
    *,
    newline: bool = False,
    include_context: bool = False,
) -> Path:
    """向任意 JSON / JSONL 产物写入统一 provenance。"""
    return _write_json(
        path,
        with_artifact_provenance(config, payload, include_context=include_context),
        newline=newline,
    )


def write_resolved_config(config: TrainConfig) -> Path:
    """写出解析后的完整配置。"""
    return write_json_artifact(
        _report_path(config, "resolved_config.json"),
        config,
        config.as_dict(),
        include_context=True,
    )


def write_run_summary(config: TrainConfig, payload: dict[str, Any]) -> Path:
    """写出入口阶段的运行摘要。"""
    return write_json_artifact(
        _report_path(config, "run_summary.json"),
        config,
        payload,
        include_context=True,
    )


def write_train_log(config: TrainConfig, payload: dict[str, Any]) -> Path:
    """追加一条训练过程日志。"""
    return write_json_artifact(
        _report_path(config, "train_log.jsonl"),
        config,
        payload,
        newline=True,
    )


def write_eval_summary(config: TrainConfig, payload: dict[str, Any]) -> Path:
    """写出单次评估摘要。"""
    return write_json_artifact(_report_path(config, "eval_summary.json"), config, payload)


def write_final_report(config: TrainConfig, payload: dict[str, Any]) -> Path:
    """写出最终阶段报告。"""
    return write_json_artifact(
        _report_path(config, "final_report.json"),
        config,
        _normalize_final_report_value(payload),
    )


def write_cycle_report(config: TrainConfig, payload: dict[str, Any]) -> Path:
    """写出 depth cycle 三阶段报告。"""
    return write_json_artifact(_report_path(config, "cycle_report.json"), config, payload)


def _checkpoint_path(config: TrainConfig, stem: str, suffix: str) -> Path:
    """拼接 checkpoint 文件路径。"""
    return log_dir(config) / f"{stem}_{suffix}.pth"


def save_checkpoint_artifact(path: Path, config: TrainConfig, payload: dict[str, Any]) -> Path:
    """向任意 checkpoint payload 顶层写入 provenance。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(with_artifact_provenance(config, payload), path)
    return path


def save_latest_checkpoint(config: TrainConfig, stem: str, payload: dict[str, Any]) -> Path:
    """保存当前阶段的最新 checkpoint。"""
    checkpoint_path = _checkpoint_path(config, stem, "latest")
    return save_checkpoint_artifact(checkpoint_path, config, payload)


def save_best_checkpoint(config: TrainConfig, stem: str, payload: dict[str, Any]) -> Path:
    """保存当前阶段的最佳 checkpoint (按 mAP@50 最高)。"""
    checkpoint_path = _checkpoint_path(config, stem, "best")
    return save_checkpoint_artifact(checkpoint_path, config, payload)


def save_best_latency_checkpoint(config: TrainConfig, stem: str, payload: dict[str, Any]) -> Path:
    """保存当前阶段的最低延迟 checkpoint (独立于 mAP 最优)。"""
    checkpoint_path = _checkpoint_path(config, stem, "best_latency")
    return save_checkpoint_artifact(checkpoint_path, config, payload)


def load_config(config_json: str | Path | None, *, model_size_hint: str | None = None) -> dict[str, Any]:
    """读取默认配置或外部 JSON 配置。"""
    if config_json is None:
        model_size = (model_size_hint or "base").strip().lower()
        config_path = DEFAULT_CONFIG_DIR / f"coco_{model_size}.json"
    else:
        config_path = Path(config_json).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config JSON not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _merge_override(config_data: dict[str, Any], section: str, key: str, value: Any) -> None:
    """把命令行覆盖项写回配置字典。"""
    if value is None:
        return
    config_data.setdefault(section, {})
    config_data[section][key] = value


def resolve_config(args: Namespace, now=None) -> TrainConfig:
    """解析 CLI 与 JSON，构造统一 TrainConfig。"""
    initial_model_size = getattr(args, "model_size", None) or "base"
    raw = load_config(getattr(args, "config_json", None), model_size_hint=initial_model_size)

    _merge_override(raw, "train", "mode", getattr(args, "mode", None))
    _merge_override(raw, "model", "size", getattr(args, "model_size", None))
    _merge_override(raw, "model", "base_detector_pth", getattr(args, "base_detector_pth", None))
    _merge_override(raw, "dataset", "dir", getattr(args, "dataset_dir", None))
    _merge_override(raw, "dataset", "file", getattr(args, "dataset_file", None))
    _merge_override(raw, "runtime", "output_dir", getattr(args, "output_dir", None))
    _merge_override(raw, "runtime", "device", getattr(args, "device", None))
    _merge_override(raw, "runtime", "num_workers", getattr(args, "num_workers", None))
    _merge_override(raw, "runtime", "seed", getattr(args, "seed", None))
    _merge_override(raw, "runtime", "dry_run", getattr(args, "dry_run", None))
    _merge_override(raw, "depth", "epochs", getattr(args, "epochs", None))
    _merge_override(raw, "depth", "rollout_steps", getattr(args, "rollout_steps_per_update", None))
    _merge_override(raw, "depth", "minibatch_size", getattr(args, "ppo_minibatch_size", None))
    _merge_override(raw, "depth", "learning_rate", getattr(args, "learning_rate", None))
    _merge_override(raw, "depth", "candidates", getattr(args, "decoder_depth_candidates", None))
    _merge_override(raw, "depth", "enable_latency_reward", getattr(args, "enable_latency_reward", None))
    _merge_override(raw, "depth", "latency_profile_json", getattr(args, "latency_profile_json", None))
    _merge_override(raw, "depth", "speed_coef", getattr(args, "speed_coef", None))
    _merge_override(raw, "depth", "complexity_coef", getattr(args, "complexity_coef", None))
    _merge_override(raw, "depth", "complexity_loss_coef", getattr(args, "complexity_loss_coef", None))
    _merge_override(raw, "depth", "collapse_penalty_coef", getattr(args, "collapse_penalty_coef", None))
    _merge_override(raw, "depth", "entropy_coef", getattr(args, "entropy_coef", None))
    _merge_override(raw, "depth", "ccm_variant", getattr(args, "ccm_variant", None))
    _merge_override(raw, "depth", "ccm_hidden_channels", getattr(args, "ccm_hidden_channels", None))
    _merge_override(raw, "depth", "complexity_input_source", getattr(args, "complexity_input_source", None))
    _merge_override(raw, "depth", "use_ccm", getattr(args, "use_ccm", None))
    _merge_override(raw, "depth", "use_state_spatial_encoder", getattr(args, "use_state_spatial_encoder", None))
    _merge_override(raw, "query", "candidates", getattr(args, "query_budget_candidates", None))
    _merge_override(raw, "query", "dpo_beta", getattr(args, "dpo_beta", None))
    _merge_override(raw, "adapt", "epochs", getattr(args, "detector_adapt_epochs", None))
    _merge_override(raw, "adapt", "batch_size", getattr(args, "detector_adapt_batch_size", None))
    _merge_override(raw, "adapt", "grad_accum_steps", getattr(args, "detector_adapt_grad_accum_steps", None))
    _merge_override(raw, "adapt", "learning_rate", getattr(args, "detector_adapt_learning_rate", None))
    _merge_override(raw, "adapt", "num_workers", getattr(args, "detector_adapt_num_workers", None))
    _merge_override(raw, "adapt", "run_test", getattr(args, "detector_adapt_run_test", None))
    _merge_override(raw, "adapt", "fixed_query_budget", getattr(args, "fixed_query_budget", None))
    _merge_override(raw, "ccm_pretrain", "batch_size", getattr(args, "ccm_batch_size", None))
    _merge_override(raw, "ccm_pretrain", "epochs", getattr(args, "ccm_epochs", None))
    _merge_override(raw, "ccm_pretrain", "learning_rate", getattr(args, "ccm_learning_rate", None))
    _merge_override(raw, "ccm_pretrain", "weight_decay", getattr(args, "ccm_weight_decay", None))
    _merge_override(raw, "ccm_pretrain", "train_batches", getattr(args, "ccm_train_batches", None))
    _merge_override(raw, "ccm_pretrain", "val_batches", getattr(args, "ccm_val_batches", None))
    _merge_override(raw, "ccm_pretrain", "swap_test_interval", getattr(args, "ccm_swap_test_interval", None))
    _merge_override(raw, "mix", "stage_a_checkpoint", getattr(args, "stage_a_checkpoint", None))
    _merge_override(raw, "mix", "stage_b_checkpoint", getattr(args, "stage_b_checkpoint", None))

    mode = str(raw.get("train", {}).get("mode", "depth_ppo")).strip().lower()
    if mode not in TRAIN_MODES:
        raise ValueError(f"Unsupported RLUpdate train mode: {mode}")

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
    )

    depth_data = raw.get("depth", {})
    depth = DepthConfig(
        candidates=_coerce_int_tuple(depth_data.get("candidates"), (1, 2, 3)),
        epochs=int(depth_data.get("epochs", 1)),
        rollout_steps=int(depth_data.get("rollout_steps", 64)),
        minibatch_size=int(depth_data.get("minibatch_size", 16)),
        learning_rate=float(depth_data.get("learning_rate", 3e-4)),
        accuracy_coef=float(depth_data.get("accuracy_coef", 0.1)),
        speed_coef=float(depth_data.get("speed_coef", 1.0)),
        complexity_coef=float(depth_data.get("complexity_coef", 0.75)),
        complexity_loss_coef=float(depth_data.get("complexity_loss_coef", 0.5)),
        collapse_penalty_coef=float(depth_data.get("collapse_penalty_coef", 0.1)),
        entropy_coef=float(depth_data.get("entropy_coef", 0.01)),
        complexity_bypass_threshold=depth_data.get("complexity_bypass_threshold"),
        ccm_variant=str(depth_data.get("ccm_variant", "baseline")).strip().lower(),
        ccm_hidden_channels=(
            int(depth_data["ccm_hidden_channels"])
            if depth_data.get("ccm_hidden_channels") is not None
            else None
        ),
        complexity_input_source=str(depth_data.get("complexity_input_source", "flatten_token")).strip().lower(),
        use_ccm=bool(depth_data.get("use_ccm", True)),
        use_state_spatial_encoder=bool(depth_data.get("use_state_spatial_encoder", False)),
        enable_latency_reward=bool(depth_data.get("enable_latency_reward", False)),
        latency_profile_json=depth_data.get("latency_profile_json"),
    )

    query_data = raw.get("query", {})
    query = QueryConfig(
        candidates=_coerce_int_tuple(
            query_data.get("candidates"),
            tuple(DEFAULT_QUERY_BUDGET_CANDIDATES),
        ),
        epochs=int(query_data.get("epochs", 5)),
        learning_rate=float(query_data.get("learning_rate", 3e-4)),
        dpo_beta=float(query_data.get("dpo_beta", 0.1)),
        accuracy_coef=float(query_data.get("accuracy_coef", 1.0)),
        speed_coef=float(query_data.get("speed_coef", 0.3)),
        latency_profile_json=query_data.get("latency_profile_json"),
        pair_construction=str(query_data.get("pair_construction", "dominance")),
        images_per_epoch=int(query_data.get("images_per_epoch", 500)),
    )

    adapt_data = raw.get("adapt", {})
    adapt = AdaptConfig(
        epochs=int(adapt_data.get("epochs", 1)),
        batch_size=int(adapt_data.get("batch_size", 1)),
        grad_accum_steps=int(adapt_data.get("grad_accum_steps", 1)),
        learning_rate=float(adapt_data.get("learning_rate", 1e-4)),
        num_workers=int(adapt_data.get("num_workers", runtime.num_workers)),
        run_test=bool(adapt_data.get("run_test", False)),
        fixed_query_budget=_int_or_none(adapt_data.get("fixed_query_budget")),
    )

    ccm_pretrain_data = raw.get("ccm_pretrain", {})
    ccm_train_batches = ccm_pretrain_data.get("train_batches")
    ccm_pretrain = CcmPretrainConfig(
        batch_size=int(ccm_pretrain_data.get("batch_size", 16)),
        epochs=int(ccm_pretrain_data.get("epochs", 50)),
        learning_rate=float(ccm_pretrain_data.get("learning_rate", 1e-3)),
        weight_decay=float(ccm_pretrain_data.get("weight_decay", 1e-4)),
        train_batches=int(ccm_train_batches) if ccm_train_batches is not None else None,
        val_batches=int(ccm_pretrain_data.get("val_batches", 200)),
        swap_test_interval=int(ccm_pretrain_data.get("swap_test_interval", 5)),
    )

    mix_data = raw.get("mix", {})
    stage_a_checkpoint = mix_data.get("stage_a_checkpoint")
    stage_b_checkpoint = mix_data.get("stage_b_checkpoint")
    run_stage_a = bool(getattr(args, "run_stage_a", False))
    run_stage_b = bool(getattr(args, "run_stage_b", False))
    # 2026-05-16: mix_train 支持显式复用 Stage A/B checkpoint；
    # 仅在未显式要求重跑阶段时，才把传入 checkpoint 解释为“跳过该阶段”。
    skip_a = bool(mix_data.get("skip_a", False))
    skip_b = bool(mix_data.get("skip_b", False))
    if stage_a_checkpoint and not run_stage_a and "skip_a" not in mix_data:
        skip_a = True
    if stage_b_checkpoint and not run_stage_b and "skip_b" not in mix_data:
        skip_b = True
    if run_stage_a:
        skip_a = False
    if run_stage_b:
        skip_b = False
    mix = MixTrainStages(
        skip_a=skip_a,
        skip_b=skip_b,
        stage_a_checkpoint=str(stage_a_checkpoint) if stage_a_checkpoint else None,
        stage_b_checkpoint=str(stage_b_checkpoint) if stage_b_checkpoint else None,
    )

    config_path = Path(args.config_json).expanduser().resolve() if getattr(args, "config_json", None) else None
    model = ModelConfig(
        size=model_size,
        base_detector_pth=str(raw.get("model", {}).get("base_detector_pth") or get_default_detector_pth(model_size)),
        dec_layers=int(raw.get("model", {}).get("dec_layers", get_default_dec_layers(model_size))),
        num_queries=int(raw.get("model", {}).get("num_queries", model_spec.config_cls()().num_queries)),
    )
    dataset = DatasetConfig(file=dataset_file, dir=dataset_dir)

    return TrainConfig(
        mode=mode,
        model=model,
        dataset=dataset,
        runtime=runtime,
        depth=depth,
        query=query,
        adapt=adapt,
        ccm_pretrain=ccm_pretrain,
        config_path=config_path,
        mix=mix,
    )


__all__ = [
    "AdaptConfig",
    "CcmPretrainConfig",
    "DatasetConfig",
    "DepthConfig",
    "ModelConfig",
    "QueryConfig",
    "RuntimeConfig",
    "TRAIN_MODES",
    "TrainConfig",
    "attach_provenance_to_config",
    "git_commit",
    "load_config",
    "log_dir",
    "parse_latency_profile_file",
    "resolve_config",
    "save_checkpoint_artifact",
    "save_best_checkpoint",
    "save_latest_checkpoint",
    "with_artifact_provenance",
    "write_cycle_report",
    "write_eval_summary",
    "write_final_report",
    "write_json_artifact",
    "write_resolved_config",
    "write_run_summary",
    "write_train_log",
]
