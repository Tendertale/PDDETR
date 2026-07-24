"""根据 JSON RunSpec 执行可复现的 Catalog / 四档路由实验。

脚本只编排已有命令，不把训练、评估和部署逻辑复制到一个难以测试的巨型入口中。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from RLUpdate.catalog.provenance import sha256_file


def _load_spec(path: str | Path) -> dict[str, Any]:
    """读取并验证最小 RunSpec 结构，拒绝以非对象 JSON 隐式驱动实验。"""
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("RunSpec must be a JSON object")
    if not isinstance(payload.get("output_root"), str) or not isinstance(payload.get("runs"), list):
        raise ValueError("RunSpec requires output_root and runs")
    return payload


def _artifact_hashes(paths: list[str]) -> dict[str, str | None]:
    """为本次实验引用的工件生成哈希，保证结果可追溯到精确输入。"""
    result: dict[str, str | None] = {}
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        result[str(path)] = sha256_file(path) if path.is_file() else None
    return result


def _artifact_paths(item: dict[str, Any], field: str) -> list[str]:
    """从一行 RunSpec 读取工件路径数组，并在执行前统一校验其类型。"""
    values = item.get(field, [])
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{field} must be a string array when provided")
    return values


def run_spec(spec: dict[str, Any], *, dry_run: bool) -> list[dict[str, Any]]:
    """执行声明的实验行并写出可追溯的阶段记录。

    每个阶段仍保有独立 CLI 与工件边界；这里仅负责按同一份输入将它们串为论文可复
    现实验，而不跨越训练、评估或部署各自的职责。
    """
    output_root = Path(spec["output_root"]).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    names = set()
    for item in spec["runs"]:
        if not isinstance(item, dict):
            raise ValueError("every RunSpec run must be an object")
        name = item.get("name")
        argv = item.get("argv")
        input_artifacts = _artifact_paths(item, "artifacts")
        output_artifacts = _artifact_paths(item, "output_artifacts")
        if not isinstance(name, str) or not name or not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
            raise ValueError("every run needs nonempty name and argv string array")
        if name in names:
            raise ValueError(f"duplicate RunSpec name: {name}")
        names.add(name)
        run_dir = output_root / name
        record_path = run_dir / "run.json"
        if record_path.exists():
            existing = json.loads(record_path.read_text(encoding="utf-8"))
            if existing.get("status") == "completed":
                raise FileExistsError(f"completed experiment already exists: {run_dir}")
        command = [sys.executable, *argv]
        record = {
            "name": name,
            "argv": command,
            "input_artifact_hashes": _artifact_hashes(input_artifacts),
            "dry_run": bool(dry_run),
        }
        if dry_run:
            record["status"] = "planned"
            record["exit_code"] = None
        else:
            run_dir.mkdir(parents=True, exist_ok=False)
            completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=False)
            record["exit_code"] = int(completed.returncode)
            record["status"] = "completed" if completed.returncode == 0 else "failed"
            # Output hashes bind a reported metric to the exact artifacts emitted by this run.
            record["output_artifact_hashes"] = _artifact_hashes(output_artifacts)
        if not dry_run:
            record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(record)
    return rows


def build_parser() -> argparse.ArgumentParser:
    """构建实验编排 CLI 参数。"""
    parser = argparse.ArgumentParser(description="Run PMDETR tier experiment rows from JSON.")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """运行 RunSpec 命令行入口。"""
    args = build_parser().parse_args(argv)
    records = run_spec(_load_spec(args.spec), dry_run=args.dry_run)
    print(json.dumps(records, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
