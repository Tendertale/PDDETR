# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def prepare_repo_paths() -> None:
    """把仓库根目录和 src 目录加入导入路径。"""
    for path in (SRC_DIR, REPO_ROOT):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


prepare_repo_paths()


def main(argv=None):
    """转发到 train CLI 主入口。"""
    from RLUpdate.train.cli import main as cli_main

    return cli_main(argv)


__all__ = ["main", "prepare_repo_paths"]
