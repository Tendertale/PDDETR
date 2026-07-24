"""一次性解析外部 ``action_space.json`` v1，生成稀疏 Pair 测试计划。

该适配器刻意不把外部文件转换成 ``ActionCatalog``。原文件只声明 profile 下被选中的
``(D,Q)`` Pair，没有完整的每 Pair 精度、延迟、设备身份或四 tier 映射；强行转换会
制造看似可训练、实际不可追溯的 Catalog。它仅供本次权重的逐 Pair 测试脚本使用。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.provenance import sha256_file


EXTERNAL_ACTION_SPACE_SCHEMA_VERSION = 1
_REQUIRED_PROFILE_NAMES = ("strict", "balanced", "aggressive")


@dataclass(frozen=True)
class ExternalActionPair:
    """外部动作空间中的一个稀疏 Pair 及其原始选择依据。"""

    key: PairKey
    selection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class ExternalActionSpaceV1:
    """与用户提供文件一一对应的只读动作空间快照。"""

    source_path: Path
    source_hash: str
    model_size: str
    baseline_pair: PairKey
    profiles: Mapping[str, tuple[ExternalActionPair, ...]]
    source_hashes: Mapping[str, str]


@dataclass(frozen=True)
class SparsePairTestPlan:
    """按外部 profile 原顺序去重后的逐 Pair 测试清单。"""

    model_size: str
    source_path: Path
    source_hash: str
    profile_names: tuple[str, ...]
    pairs: tuple[PairKey, ...]
    pair_profiles: Mapping[str, tuple[str, ...]]

    def as_dict(self) -> dict[str, object]:
        """转换为可落盘的一次性测试设置，不丢失 Pair 与 profile 的对应关系。"""

        return {
            "adapter": "external_action_space_v1",
            "model_size": self.model_size,
            "source_path": str(self.source_path),
            "source_hash": self.source_hash,
            "profiles": list(self.profile_names),
            "pairs": [
                {
                    "depth": pair.depth,
                    "query": pair.query,
                    "pair_id": pair.pair_id,
                    "profiles": list(self.pair_profiles[pair.pair_id]),
                }
                for pair in self.pairs
            ],
        }


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _require_nonempty_string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a nonempty string")
    return value.strip()


def _parse_pair(value: object, *, context: str) -> ExternalActionPair:
    row = _require_mapping(value, context)
    try:
        key = PairKey(depth=row["depth"], query=row["query"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{context} must contain a valid positive depth/query Pair") from error
    action_key = _require_nonempty_string(row.get("action_key"), f"{context}.action_key")
    if action_key != f"{key.depth}_{key.query}":
        raise ValueError(
            f"{context}.action_key={action_key!r} does not match Pair {key.pair_id!r}"
        )
    raw_reasons = row.get("selection_reasons")
    if not isinstance(raw_reasons, list) or not raw_reasons:
        raise ValueError(f"{context}.selection_reasons must be a nonempty string array")
    reasons = tuple(
        _require_nonempty_string(reason, f"{context}.selection_reasons[{index}]")
        for index, reason in enumerate(raw_reasons)
    )
    return ExternalActionPair(key=key, selection_reasons=reasons)


def load_external_action_space_v1(path: str | Path) -> ExternalActionSpaceV1:
    """严格读取用户提供的 action-space v1 文件，不猜测缺失 Pair 或元数据。"""

    source = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"external action space is not valid JSON: {source}") from error
    root = _require_mapping(payload, "external action space")
    if root.get("schema_version") != EXTERNAL_ACTION_SPACE_SCHEMA_VERSION:
        raise ValueError(
            "external action space schema_version must be "
            f"{EXTERNAL_ACTION_SPACE_SCHEMA_VERSION}"
        )
    model_size = _require_nonempty_string(root.get("model_size"), "model_size")
    # 外部 baseline 不含 action_key；它只需要证明当前权重的全量 Pair 本身有效。
    baseline_action = _require_mapping(root.get("baseline_action"), "baseline_action")
    try:
        baseline_pair = PairKey(
            depth=baseline_action["depth"],
            query=baseline_action["query"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("baseline_action must contain a valid positive depth/query Pair") from error
    raw_profiles = _require_mapping(root.get("profiles"), "profiles")
    missing_profiles = [name for name in _REQUIRED_PROFILE_NAMES if name not in raw_profiles]
    if missing_profiles:
        raise ValueError(f"external action space is missing profiles: {missing_profiles}")
    profiles: dict[str, tuple[ExternalActionPair, ...]] = {}
    for profile_name in _REQUIRED_PROFILE_NAMES:
        profile = _require_mapping(raw_profiles[profile_name], f"profiles.{profile_name}")
        raw_pairs = profile.get("selected_pairs")
        if not isinstance(raw_pairs, list) or not raw_pairs:
            raise ValueError(f"profiles.{profile_name}.selected_pairs must be a nonempty array")
        pairs = tuple(
            _parse_pair(pair, context=f"profiles.{profile_name}.selected_pairs[{index}]")
            for index, pair in enumerate(raw_pairs)
        )
        pair_ids = [pair.key.pair_id for pair in pairs]
        if len(set(pair_ids)) != len(pair_ids):
            raise ValueError(f"profiles.{profile_name}.selected_pairs contains duplicate Pairs")
        profiles[profile_name] = pairs
    raw_sources = _require_mapping(root.get("sources"), "sources")
    source_hashes = {
        name: _require_nonempty_string(value, f"sources.{name}")
        for name, value in raw_sources.items()
        if name.endswith("_sha256")
    }
    if not source_hashes:
        raise ValueError("sources must contain at least one *_sha256 provenance field")
    return ExternalActionSpaceV1(
        source_path=source,
        source_hash=sha256_file(source),
        model_size=model_size,
        baseline_pair=baseline_pair,
        profiles=profiles,
        source_hashes=source_hashes,
    )


def build_sparse_pair_test_plan(
    action_space: ExternalActionSpaceV1,
    *,
    profiles: Sequence[str] = ("all",),
) -> SparsePairTestPlan:
    """从指定 profile 直接生成稀疏 Pair 并集，不执行笛卡尔积补全。

    外部文件已经完成 Pair 筛选；重建 ``depth × query`` 网格会引入文件从未选择的动作，
    改变此前标定结论。因此按 profile 顺序首次出现的 Pair 保留一次，并记录其归属。
    """

    requested = tuple(str(profile).strip() for profile in profiles)
    if not requested or any(not profile for profile in requested):
        raise ValueError("profiles must contain at least one nonempty name")
    if "all" in requested:
        if requested != ("all",):
            raise ValueError("profile 'all' cannot be combined with named profiles")
        selected_profiles = tuple(action_space.profiles)
    else:
        unknown = [name for name in requested if name not in action_space.profiles]
        if unknown:
            raise ValueError(f"unknown action-space profiles: {unknown}")
        if len(set(requested)) != len(requested):
            raise ValueError("profiles must not contain duplicates")
        selected_profiles = requested

    pairs: list[PairKey] = []
    pair_profiles: dict[str, list[str]] = {}
    for profile_name in selected_profiles:
        for external_pair in action_space.profiles[profile_name]:
            pair_id = external_pair.key.pair_id
            if pair_id not in pair_profiles:
                pairs.append(external_pair.key)
                pair_profiles[pair_id] = []
            pair_profiles[pair_id].append(profile_name)
    return SparsePairTestPlan(
        model_size=action_space.model_size,
        source_path=action_space.source_path,
        source_hash=action_space.source_hash,
        profile_names=selected_profiles,
        pairs=tuple(pairs),
        pair_profiles={pair_id: tuple(names) for pair_id, names in pair_profiles.items()},
    )


def validate_pair_capacity(
    plan: SparsePairTestPlan,
    *,
    max_depth: int,
    max_query: int,
) -> None:
    """在加载权重或数据集前确认全部外部 Pair 可由目标模型执行。"""

    invalid = [
        pair.pair_id
        for pair in plan.pairs
        if pair.depth > int(max_depth) or pair.query > int(max_query)
    ]
    if invalid:
        raise ValueError(
            f"action-space Pairs exceed detector capacity depth<={max_depth}, query<={max_query}: {invalid}"
        )


def build_one_off_pair_test_settings(
    plan: SparsePairTestPlan,
    *,
    detector_path: str | Path,
    dataset_dir: str | Path,
    max_depth: int,
    max_query: int,
) -> dict[str, object]:
    """绑定权重、COCO 路径与稀疏 Pair，生成本次文件专用的 FP32 测试设置。

    设置显式保存两份输入的 SHA-256，避免测试时误用同名但已变更的权重或动作空间。
    它不声明量化或部署字段，因为这两项不属于本次训练/评估口径。
    """

    detector = Path(detector_path).expanduser().resolve()
    dataset = Path(dataset_dir).expanduser().resolve()
    if not detector.is_file():
        raise FileNotFoundError(f"detector weight not found: {detector}")
    if not dataset.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset}")
    validate_pair_capacity(plan, max_depth=max_depth, max_query=max_query)
    pairs = [
        {
            "depth": pair.depth,
            "query": pair.query,
            "pair_id": pair.pair_id,
            "profiles": list(plan.pair_profiles[pair.pair_id]),
        }
        for pair in plan.pairs
    ]
    return {
        "schema_version": 1,
        "artifact_type": "external_action_space_sparse_pair_test",
        "action_space": {
            "path": str(plan.source_path),
            "sha256": plan.source_hash,
        },
        "detector": {
            "path": str(detector),
            "sha256": sha256_file(detector),
            "model_size": plan.model_size,
            "max_depth": int(max_depth),
            "max_query": int(max_query),
        },
        "dataset": {
            "path": str(dataset),
            "dataset_file": "coco",
            "split": "val2017",
            "expected_images": 5000,
        },
        "execution": {
            "precision": "fp32",
            "batch_size": 1,
        },
        "profiles": list(plan.profile_names),
        "pairs": pairs,
    }


__all__ = [
    "EXTERNAL_ACTION_SPACE_SCHEMA_VERSION",
    "ExternalActionPair",
    "ExternalActionSpaceV1",
    "SparsePairTestPlan",
    "build_one_off_pair_test_settings",
    "build_sparse_pair_test_plan",
    "load_external_action_space_v1",
    "validate_pair_capacity",
]
