from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrainProvenance:
    """描述一次 RLUpdate 训练运行绑定的 Git provenance。"""

    git_commit: str
    created_commit: bool
    commit_message: str | None
    source: str
    entrypoint: str
    scope_path: str
    tracked_paths: tuple[str, ...]
    head_before: str | None = None
    dry_run: bool = False

    def as_dict(self) -> dict[str, Any]:
        """转成可直接落盘的普通字典。"""
        return {
            "git_commit": self.git_commit,
            "created_commit": self.created_commit,
            "commit_message": self.commit_message,
            "source": self.source,
            "entrypoint": self.entrypoint,
            "scope_path": self.scope_path,
            "tracked_paths": list(self.tracked_paths),
            "head_before": self.head_before,
            "dry_run": self.dry_run,
        }


def get_git_commit(provenance: TrainProvenance | None) -> str | None:
    """提取当前运行应写入 artifact 的 Git SHA。"""
    if provenance is None:
        return None
    return provenance.git_commit


def attach_artifact_provenance(
    payload: dict[str, Any],
    provenance: TrainProvenance | None,
    *,
    include_context: bool = False,
) -> dict[str, Any]:
    """就地补充 artifact 需要的 provenance 字段。"""
    git_commit = get_git_commit(provenance)
    if git_commit is not None:
        payload.setdefault("git_commit", git_commit)
    if include_context and provenance is not None:
        payload.setdefault("provenance", provenance.as_dict())
    return payload


__all__ = [
    "TrainProvenance",
    "attach_artifact_provenance",
    "get_git_commit",
]
