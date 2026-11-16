"""经过身份校验的部署 Manifest；量化当前只作为元数据声明。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from RLUpdate.catalog.models import ActionCatalog, ObjectiveRoute


DEPLOYMENT_MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DeploymentManifest:
    """描述一个可部署 bundle，并绑定检测器、Router、Catalog 与输入协议。"""
    schema_version: int
    detector_path: str
    detector_artifact_hash: str
    router_path: str
    router_artifact_hash: str
    catalog_path: str
    catalog_hash: str
    route: str
    precision: str
    quantization_profile_hash: str | None
    input_resolution: int
    batch_size: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != DEPLOYMENT_MANIFEST_SCHEMA_VERSION:
            raise ValueError("unsupported DeploymentManifest schema version")
        for field_name in (
            "detector_path",
            "detector_artifact_hash",
            "router_path",
            "router_artifact_hash",
            "catalog_path",
            "catalog_hash",
            "route",
            "precision",
        ):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be nonempty")
        try:
            ObjectiveRoute(self.route)
        except ValueError as error:
            raise ValueError("route must be accuracy, balanced, or latency") from error
        if self.quantization_profile_hash is not None and not str(self.quantization_profile_hash).strip():
            raise ValueError("quantization_profile_hash must be null or nonempty")
        if isinstance(self.input_resolution, bool) or int(self.input_resolution) < 1:
            raise ValueError("input_resolution must be positive")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size != 1:
            raise ValueError("DeploymentManifest batch_size must be 1")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """保存 Manifest；调用方负责先填入实际工件路径和哈希。"""
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return output

    @classmethod
    def load(cls, path: str | Path) -> "DeploymentManifest":
        """严格读取 Manifest，拒绝缺失或额外字段造成的部署漂移。"""
        source = Path(path).expanduser().resolve()
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError("DeploymentManifest must be valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("DeploymentManifest must be a JSON object")
        expected = set(cls.__dataclass_fields__)
        if set(payload) != expected:
            raise ValueError("DeploymentManifest fields do not match the schema")
        return cls(**payload)

    def validate_artifacts(
        self,
        *,
        catalog: ActionCatalog,
        router_artifact: Mapping[str, Any],
        detector_hash: str,
        router_hash: str,
    ) -> None:
        """验证磁盘工件与 Manifest、Catalog 和 RouterArtifact 完全一致。"""
        if self.detector_artifact_hash != detector_hash or catalog.metadata.detector_artifact_hash != detector_hash:
            raise ValueError("DeploymentManifest detector artifact hash mismatch")
        if self.router_artifact_hash != router_hash:
            raise ValueError("DeploymentManifest router artifact hash mismatch")
        if self.catalog_hash != catalog.catalog_hash:
            raise ValueError("DeploymentManifest catalog hash mismatch")
        if self.route not in {route.value for route in catalog.routes}:
            raise ValueError("DeploymentManifest route is unavailable in the ActionCatalog")
        if self.precision != catalog.metadata.precision:
            raise ValueError("DeploymentManifest precision mismatch")
        if self.quantization_profile_hash != catalog.metadata.quantization_profile_hash:
            raise ValueError("DeploymentManifest quantization profile mismatch")
        if self.input_resolution != catalog.metadata.input_resolution:
            raise ValueError("DeploymentManifest input resolution mismatch")
        if router_artifact.get("detector_artifact_hash") != detector_hash:
            raise ValueError("RouterArtifact detector artifact hash mismatch")
        if router_artifact.get("training_precision") != self.precision:
            raise ValueError("RouterArtifact precision mismatch")
        if catalog.catalog_hash not in router_artifact.get("seen_catalog_hashes", ()):
            raise ValueError("RouterArtifact was not trained with this ActionCatalog")


__all__ = ["DEPLOYMENT_MANIFEST_SCHEMA_VERSION", "DeploymentManifest"]
