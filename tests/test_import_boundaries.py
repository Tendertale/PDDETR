from __future__ import annotations

import importlib


def test_formal_entrypoints_import() -> None:
    for module_name in (
        "rfdetr",
        "RLUpdate.catalog",
        "RLUpdate.policy.tier_agent",
        "RLUpdate.runtime.inference_policy",
        "RLUpdate.train",
        "RLUpdate.evaluation.cli",
        "RLUpdate.deployment.cli",
        "RLUpdate.deployment.session",
        "RLUpdate.src.calibrate",
        "RLUpdate.src.calibrate_quality",
        "RLUpdate.src.smoke",
    ):
        assert importlib.import_module(module_name) is not None
