"""TierPPO 训练工件的验证与序列化边界。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from RLUpdate.catalog.models import ActionCatalog, ObjectiveRoute, TIER_COUNT
from RLUpdate.catalog.serialization import load_action_catalog


TRAINING_CHECKPOINT_SCHEMA_VERSION = 1
ROUTER_ARTIFACT_SCHEMA_VERSION = 1
_ROUTER_ARTIFACT_FORBIDDEN_FIELDS = frozenset(
    {
        "critic_state",
        "optimizer_state",
        "rollout",
        "reward",
        "reward_coefficients",
        "pairs",
        "pair_lists",
        "route_maps",
        "dataset_targets",
    }
)


def validate_training_catalogs(
    catalogs: Sequence[ActionCatalog],
    *,
    expected_model_size: str,
    routes: Sequence[str],
) -> tuple[ActionCatalog, ...]:
    """允许训练跨设备 Catalog，但强制共享同一检测器/精度身份。

    设备延迟可以不同，检测器、输入分辨率和量化身份不能不同；否则 Critic context
    和 Router 的训练样本不再属于同一模型实验。
    """

    if not catalogs:
        raise ValueError("tier_ppo requires at least one loaded ActionCatalog")
    expected_routes = tuple(ObjectiveRoute(route) for route in routes)
    first = catalogs[0]
    identity = first.metadata
    if identity.model_size != expected_model_size:
        raise ValueError("ActionCatalog model_size does not match the training model")
    if identity.precision != "fp32":
        raise ValueError("TierPPO requires fp32 ActionCatalog calibration")
    for catalog in catalogs:
        metadata = catalog.metadata
        if catalog.metadata.batch_size != 1:
            raise ValueError("ActionCatalog batch_size must be 1")
        if len(catalog.routes) == 0 or any(route not in catalog.routes for route in expected_routes):
            raise ValueError("ActionCatalog is missing a requested training route")
        comparable = (
            metadata.model_size,
            metadata.detector_artifact_hash,
            metadata.precision,
            metadata.quantization_profile_hash,
            metadata.input_resolution,
            catalog.schema_version,
        )
        expected = (
            identity.model_size,
            identity.detector_artifact_hash,
            identity.precision,
            identity.quantization_profile_hash,
            identity.input_resolution,
            first.schema_version,
        )
        if comparable != expected:
            raise ValueError("training ActionCatalog identities must match")
        if len(catalog.routes) and any(
            len(route_map.pair_ids_by_tier) != TIER_COUNT
            for route_map in catalog.routes.values()
        ):
            raise ValueError("ActionCatalog must expose exactly four tiers per route")
    return tuple(catalogs)


def load_training_catalogs(
    paths: Sequence[Path],
    *,
    expected_model_size: str,
    routes: Sequence[str],
    loader: Callable[[str | Path], ActionCatalog] = load_action_catalog,
) -> tuple[ActionCatalog, ...]:
    """加载并统一验证训练所需的一个或多个 ActionCatalog。"""
    catalogs = tuple(loader(Path(path).expanduser().resolve()) for path in paths)
    return validate_training_catalogs(
        catalogs,
        expected_model_size=expected_model_size,
        routes=routes,
    )


def build_training_checkpoint(
    *,
    epoch: int,
    model_size: str,
    detector_artifact_hash: str,
    ccm_config: Mapping[str, object],
    router_state: Mapping[str, Any],
    critic_state: Mapping[str, Any],
    optimizer_state: Mapping[str, Any],
    seen_catalog_hashes: Sequence[str],
    metrics: Mapping[str, object],
) -> dict[str, Any]:
    """构建包含 Critic/优化器的可续训 checkpoint，仅供训练恢复。"""
    return {
        "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
        "artifact_type": "tier_ppo_training_checkpoint",
        "epoch": int(epoch),
        "training_precision": "fp32",
        "model_size": model_size,
        "detector_artifact_hash": detector_artifact_hash,
        "tier_count": TIER_COUNT,
        "ccm_config": dict(ccm_config),
        "router_state": dict(router_state),
        "critic_state": dict(critic_state),
        "optimizer_state": dict(optimizer_state),
        "seen_catalog_hashes": sorted(set(seen_catalog_hashes)),
        "metrics": dict(metrics),
    }


def build_router_artifact(
    *,
    model_size: str,
    detector_artifact_hash: str,
    ccm_config: Mapping[str, object],
    router_state: Mapping[str, Any],
    seen_catalog_hashes: Sequence[str],
) -> dict[str, Any]:
    """构建部署/评估可用的 RouterArtifact，主动排除训练期状态。"""
    artifact = {
        "schema_version": ROUTER_ARTIFACT_SCHEMA_VERSION,
        "artifact_type": "tier_router",
        "training_precision": "fp32",
        "model_size": model_size,
        "detector_artifact_hash": detector_artifact_hash,
        "tier_count": TIER_COUNT,
        "ccm_config": dict(ccm_config),
        "router_state": dict(router_state),
        "seen_catalog_hashes": sorted(set(seen_catalog_hashes)),
    }
    validate_router_artifact(artifact)
    return artifact


def validate_router_artifact(payload: Mapping[str, Any]) -> None:
    """拒绝缺字段、错误精度或混入 Critic/优化器的推理工件。"""
    missing = {
        "schema_version",
        "artifact_type",
        "training_precision",
        "model_size",
        "detector_artifact_hash",
        "tier_count",
        "ccm_config",
        "router_state",
        "seen_catalog_hashes",
    } - set(payload)
    if missing:
        raise ValueError(f"RouterArtifact is missing fields: {sorted(missing)}")
    forbidden = _ROUTER_ARTIFACT_FORBIDDEN_FIELDS & set(payload)
    if forbidden:
        raise ValueError(f"RouterArtifact contains training-only fields: {sorted(forbidden)}")
    if payload["schema_version"] != ROUTER_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported RouterArtifact schema version")
    if payload["artifact_type"] != "tier_router":
        raise ValueError("RouterArtifact artifact_type must be tier_router")
    if payload["training_precision"] != "fp32" or payload["tier_count"] != TIER_COUNT:
        raise ValueError("RouterArtifact precision or tier_count is incompatible")


def save_router_artifact(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """校验后保存 RouterArtifact，避免把不完整状态带到评估或部署。"""
    validate_router_artifact(payload)
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), output)
    return output


def load_router_artifact(path: str | Path) -> dict[str, Any]:
    """以 CPU 安全加载 RouterArtifact，并立即验证其边界字段。"""
    payload = torch.load(Path(path).expanduser().resolve(), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("RouterArtifact must be a dictionary")
    validate_router_artifact(payload)
    return payload


__all__ = [
    "ROUTER_ARTIFACT_SCHEMA_VERSION",
    "TRAINING_CHECKPOINT_SCHEMA_VERSION",
    "build_router_artifact",
    "build_training_checkpoint",
    "load_router_artifact",
    "load_training_catalogs",
    "save_router_artifact",
    "validate_router_artifact",
    "validate_training_catalogs",
]
