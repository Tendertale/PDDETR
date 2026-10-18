"""加载并验证一次性外部稀疏 Pair 测试设置。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from RLUpdate.catalog.models import PairKey
from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.src.modeling import get_model_spec


SETTINGS_ARTIFACT_TYPE = "external_action_space_sparse_pair_test"


def require_mapping(value: object, context: str) -> Mapping[str, object]:
    """验证 JSON 对象边界，避免测试设置在运行期被静默解释为其他结构。"""

    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a JSON object")
    return value


def load_sparse_pair_test_settings(path: str | Path) -> tuple[Path, dict[str, object], tuple[PairKey, ...]]:
    """加载一个绑定权重与动作空间哈希的 FP32、batch=1 稀疏 Pair 设置。"""

    source = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"settings must be valid JSON: {source}") from error
    root = require_mapping(payload, "settings")
    if root.get("artifact_type") != SETTINGS_ARTIFACT_TYPE:
        raise ValueError(f"settings artifact_type must be {SETTINGS_ARTIFACT_TYPE!r}")
    execution = require_mapping(root.get("execution"), "settings.execution")
    batch_size = execution.get("batch_size")
    if execution.get("precision") != "fp32" or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("sparse Pair testing requires fp32 and a positive integer batch_size")
    action_space = require_mapping(root.get("action_space"), "settings.action_space")
    action_path = Path(str(action_space.get("path", ""))).expanduser().resolve()
    if not action_path.is_file() or sha256_file(action_path) != str(action_space.get("sha256", "")):
        raise ValueError("action-space file hash does not match the one-off test setting")
    detector = require_mapping(root.get("detector"), "settings.detector")
    detector_path = Path(str(detector.get("path", ""))).expanduser().resolve()
    if not detector_path.is_file() or sha256_file(detector_path) != str(detector.get("sha256", "")):
        raise ValueError("detector weight hash does not match the one-off test setting")
    dataset = require_mapping(root.get("dataset"), "settings.dataset")
    dataset_path = Path(str(dataset.get("path", ""))).expanduser().resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset_path}")
    if dataset.get("dataset_file") != "coco" or dataset.get("split") != "val2017":
        raise ValueError("sparse Pair testing requires COCO val2017")
    model_size = str(detector.get("model_size", ""))
    model_config = get_model_spec(model_size).config_cls()()
    if int(detector.get("max_depth", -1)) != int(model_config.dec_layers):
        raise ValueError("settings max_depth does not match the declared RF-DETR model size")
    if int(detector.get("max_query", -1)) != int(model_config.num_queries):
        raise ValueError("settings max_query does not match the declared RF-DETR model size")
    raw_pairs = root.get("pairs")
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ValueError("settings.pairs must be a nonempty array")
    pairs: list[PairKey] = []
    for index, raw_pair in enumerate(raw_pairs):
        pair = require_mapping(raw_pair, f"settings.pairs[{index}]")
        try:
            key = PairKey(depth=pair["depth"], query=pair["query"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"settings.pairs[{index}] is not a valid Pair") from error
        if pair.get("pair_id") != key.pair_id:
            raise ValueError(f"settings.pairs[{index}].pair_id does not match depth/query")
        if key.depth > int(model_config.dec_layers) or key.query > int(model_config.num_queries):
            raise ValueError(f"settings Pair exceeds detector capacity: {key.pair_id}")
        pairs.append(key)
    if len({pair.pair_id for pair in pairs}) != len(pairs):
        raise ValueError("settings.pairs contains duplicate Pairs")
    return source, dict(root), tuple(pairs)


__all__ = ["SETTINGS_ARTIFACT_TYPE", "load_sparse_pair_test_settings", "require_mapping"]
