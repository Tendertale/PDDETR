"""Deterministic, target-separated evaluation for calibrated tier routing."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def prepare_repo_paths() -> None:
    """Make source-tree evaluation runnable without an editable install."""
    for path in (SRC_DIR, REPO_ROOT):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


prepare_repo_paths()

from RLUpdate.evaluation.report import TierEvaluationReport

__all__ = ["TierEvaluationReport", "prepare_repo_paths"]
