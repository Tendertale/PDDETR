"""检测器工件与目标设备测量的稳定身份计算。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

from .serialization import canonical_json_bytes


def sha256_file(path: str | Path) -> str:
    """分块计算大文件哈希，避免加载完整权重到内存。"""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"artifact file does not exist: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_payload(payload: Mapping[str, object]) -> str:
    """对规范 JSON 负载求哈希，使字段顺序不影响工件身份。"""
    return hashlib.sha256(canonical_json_bytes(dict(payload))).hexdigest()


def device_fingerprint_from_components(
    *,
    device_name: str,
    cuda_capability: tuple[int, int] | None,
    cuda_runtime: str | None,
    operating_system: str,
    processor_architecture: str,
    runtime_name: str,
    runtime_version: str,
) -> str:
    """Hash reproducible hardware/runtime facts without host or user identity."""

    fields = {
        "device_name": device_name,
        "cuda_capability": list(cuda_capability) if cuda_capability is not None else None,
        "cuda_runtime": cuda_runtime,
        "operating_system": operating_system,
        "processor_architecture": processor_architecture,
        "runtime_name": runtime_name,
        "runtime_version": runtime_version,
    }
    required_strings = (
        device_name,
        operating_system,
        processor_architecture,
        runtime_name,
        runtime_version,
    )
    if any(not isinstance(value, str) or not value.strip() for value in required_strings):
        raise ValueError("device fingerprint components must contain nonempty strings")
    return sha256_canonical_payload(fields)
