from __future__ import annotations

from pathlib import Path
import subprocess

from RLUpdate.train.artifact_provenance import TrainProvenance


REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPE_PATH = "RLUpdate"
IGNORED_DIR_NAMES = {
    "outputs",
    "logs",
    "log",
    "dataset",
    "datasets",
    "cache",
    ".pytest_cache",
    "__pycache__",
}
IGNORED_SUFFIXES = {
    ".pth",
    ".pt",
    ".ckpt",
    ".npz",
    ".npy",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".bmp",
    ".webp",
    ".csv",
    ".log",
}
COMMIT_AFTER_TRAIN_FILES = (
    "resolved_config.json",
    "run_summary.json",
    "cycle_report.json",
    "eval_summary.json",
    "stage_eval_summary.csv",
)


def _run_git(repo_root: Path, *args: str) -> str:
    """执行 git 命令并返回标准输出。"""
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _normalize_status_path(raw_path: str) -> str:
    """把 porcelain 输出里的路径字段规范成单一路径。"""
    path_text = raw_path.strip()
    if " -> " in path_text:
        return path_text.split(" -> ", maxsplit=1)[1].strip()
    return path_text


def _is_artifact_path(path_text: str, *, scope_path: str) -> bool:
    """过滤 outputs / logs / dataset 等实验产物。"""
    path = Path(path_text)
    try:
        relative = path.relative_to(scope_path)
    except ValueError:
        return True
    if any(part in IGNORED_DIR_NAMES for part in relative.parts):
        return True
    if relative.suffix.lower() in IGNORED_SUFFIXES:
        return True
    return False


def list_dirty_scope_paths(
    *,
    repo_root: Path = REPO_ROOT,
    scope_path: str = SCOPE_PATH,
) -> tuple[str, ...]:
    """列出 scope 内代码侧的脏文件路径，供训练前 provenance 记录使用。"""
    output = _run_git(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        scope_path,
    )
    if not output:
        return ()
    dirty_paths: list[str] = []
    for line in output.splitlines():
        if len(line) < 4:
            continue
        path_text = _normalize_status_path(line[3:])
        if not path_text.startswith(f"{scope_path}/"):
            continue
        if _is_artifact_path(path_text, scope_path=scope_path):
            continue
        dirty_paths.append(path_text)
    return tuple(dict.fromkeys(dirty_paths))


def _format_run_label(run_name: str) -> str:
    """把输出目录名规整成 commit message 里的 run 标签。"""
    parts = str(run_name).split("-")
    if len(parts) == 3 and len(parts[0]) == 4:
        return "-".join(parts[1:])
    return str(run_name)


def build_commit_message(mode: str, *, run_name: str, code_sha: str) -> str:
    """生成固定格式的训练后自动提交消息。"""
    return f"commit-after-train: mode={mode} run={_format_run_label(run_name)} code_sha={code_sha}"


def list_commit_after_train_paths(
    output_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[str, ...]:
    """列出本次实验目录下允许纳入训练后自动 commit 的 artifact。"""
    resolved_output_dir = output_dir.expanduser().resolve()
    resolved_repo_root = repo_root.expanduser().resolve()
    paths: list[str] = []
    for filename in COMMIT_AFTER_TRAIN_FILES:
        artifact_path = resolved_output_dir / filename
        if not artifact_path.is_file():
            continue
        try:
            repo_relative = artifact_path.relative_to(resolved_repo_root)
        except ValueError as exc:
            raise ValueError(f"Artifact path is outside repo root: {artifact_path}") from exc
        paths.append(repo_relative.as_posix())
    return tuple(paths)


def commit_after_train_artifacts(
    *,
    mode: str,
    output_dir: Path,
    code_sha: str,
    repo_root: Path = REPO_ROOT,
) -> str | None:
    """仅提交本次实验目录白名单 artifact，忽略 checkpoint 和日志副产物。"""
    commit_paths = list_commit_after_train_paths(output_dir, repo_root=repo_root)
    if not commit_paths:
        return None
    _run_git(repo_root, "add", "-f", "--", *commit_paths)
    staged_output = _run_git(repo_root, "diff", "--cached", "--name-only", "--", *commit_paths)
    staged_paths = tuple(path for path in staged_output.splitlines() if path)
    if not staged_paths:
        return None
    commit_message = build_commit_message(mode, run_name=Path(output_dir).name, code_sha=code_sha)
    _run_git(repo_root, "commit", "--only", "-m", commit_message, "--", *commit_paths)
    return _run_git(repo_root, "rev-parse", "HEAD")


def prepare_train_provenance(
    *,
    mode: str,
    dry_run: bool,
    repo_root: Path = REPO_ROOT,
    scope_path: str = SCOPE_PATH,
    now=None,
) -> TrainProvenance:
    """在真实训练前准备统一 provenance，仅绑定当前代码 SHA。"""
    head_before = _run_git(repo_root, "rev-parse", "HEAD")
    dirty_paths = list_dirty_scope_paths(repo_root=repo_root, scope_path=scope_path)

    return TrainProvenance(
        git_commit=head_before,
        created_commit=False,
        commit_message=None,
        source="commit-after-train",
        entrypoint="RLUpdate.train",
        scope_path=scope_path,
        tracked_paths=dirty_paths,
        head_before=head_before,
        dry_run=bool(dry_run),
    )


__all__ = [
    "REPO_ROOT",
    "SCOPE_PATH",
    "build_commit_message",
    "commit_after_train_artifacts",
    "list_commit_after_train_paths",
    "list_dirty_scope_paths",
    "prepare_train_provenance",
]
