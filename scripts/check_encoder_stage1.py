"""Check Stage 1 config/state logic and any available detector checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from rfdetr.models.backbone.encoder_iterative import (
    MLPWidthLatencyLUT,
    Stage1Budget,
    WindowScoreEMA,
)
from rfdetr.models.backbone.encoder_pruning import (
    load_stage1_checkpoint,
    validate_stage1_dense_structure,
)
from run_encoder_stage1 import (
    _compare_masked_and_dense,
    _dense_plan,
    _feature_loss,
    _foreground_weights,
    _load_source,
    _masked_payload,
    _normalize_action,
    _validate_config,
    read_json,
)


def check_state_primitives() -> dict[str, str]:
    ema = WindowScoreEMA([2], decay=0.5, device="cpu")
    ema.accumulate([torch.tensor([4.0, 16.0])])
    first = ema.finish_window()[0]
    ema.accumulate([torch.tensor([8.0, 4.0])])
    second = ema.finish_window()[0]
    if not torch.equal(first, torch.tensor([4.0, 16.0])) or not torch.equal(second, torch.tensor([6.0, 10.0])):
        raise AssertionError("WindowScoreEMA update differs from the configured EMA formula")
    ema.remove_channels(0, [0])

    budget = Stage1Budget(1_000_000, 0.20, 0.25, 10_000)
    if budget.stage1_cap != 150_000 or not budget.can_remove_group(12_304):
        raise AssertionError("Stage1Budget reserve/cap calculation is inconsistent")
    budget.consume(12_304)

    context = {"device": "cpu", "input_shape": [1, 3, 576, 576], "batch_size": 1,
               "precision": "FP32", "allow_tf32": False, "cudnn_benchmark": False,
               "scope": "encoder_forward", "statistic": "mean"}
    lut = MLPWidthLatencyLUT({"context": context, "entries": [
        {"block": 0, "width": 1536, "mean_ms": 10.0, "p50_ms": 9.0},
        {"block": 0, "width": 1520, "mean_ms": 8.0, "p50_ms": 7.0},
    ]})
    if lut.predict_mean([1520], [1536], 100.0) != 98.0:
        raise AssertionError("MLPWidthLatencyLUT baseline anchoring is inconsistent")
    try:
        lut.predict_mean([1504], [1536], 100.0)
    except ValueError:
        pass
    else:
        raise AssertionError("MLPWidthLatencyLUT must reject a missing exact width point")

    torch.manual_seed(0)
    student = [torch.randn(1, 4, 6, 6) for _ in range(4)]
    teacher = [torch.randn(1, 4, 6, 6) for _ in range(4)]
    target = {"boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1]])}
    used, _ = _feature_loss(student, teacher, 1e-6)
    used_zero, plain_zero = _feature_loss(student, teacher, 1e-6, target=target, fg_weight=0.0)
    if not torch.equal(used, used_zero) or not torch.equal(used_zero, plain_zero):
        raise AssertionError("fg_weight=0 feature loss must equal the unweighted loss")
    used_fg, plain_fg = _feature_loss(student, teacher, 1e-6, target=target, fg_weight=3.0)
    if torch.equal(used_fg, plain_fg):
        raise AssertionError("fg_weight>0 must change the feature loss")
    weights = _foreground_weights((6, 6), target, 3.0, torch.device("cpu"))
    batched = _foreground_weights((6, 6), [target, target], 3.0, torch.device("cpu"))
    if batched.shape != (2, 6, 6) or not torch.equal(batched[0], weights):
        raise AssertionError("Batched foreground weights must be per-image maps")
    if not (weights.max() > 1.0 and weights.min() >= 1.0):
        raise AssertionError("Foreground weight map must boost only box-covered cells")
    return {"window_ema": "PASS", "reserved_budget": "PASS", "exact_lut_lookup": "PASS",
            "foreground_feature_loss": "PASS"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cli = parser.parse_args()
    config = read_json(cli.config)
    actions = {"profile-lut", "prune", "densify", "evaluate-before", "distill",
               "evaluate-after", "feasibility", "evaluate-epochs", "run-all"}
    action = _normalize_action(str(config.get("action", "")))
    if action not in actions:
        raise ValueError(f"Unknown Stage 1 action: {action!r}")
    try:
        _validate_config(config, action)
    except (KeyError, TypeError, ValueError) as error:
        config_result: dict[str, object] = {"status": "NOT_READY", "action": action, "reason": str(error)}
    else:
        config_result = {"status": "PASS", "action": action}
    state_results = check_state_primitives()
    checkpoint = config.get("model_checkpoint")
    model_result = "DEFERRED_MODEL_CHECKPOINT_NULL"
    dense_result = "DEFERRED_DENSE_CHECKPOINT_MISSING"
    if checkpoint is not None:
        device = torch.device(config["runtime"]["device"])
        model, backbone, _args, _incompatible = _load_source(config, device)
        with torch.no_grad():
            sample = torch.zeros((1, 3, int(config["model"]["resolution"]),
                                  int(config["model"]["resolution"])), device=device)
            result = backbone(sample)
            maps = result.feature_maps if hasattr(result, "feature_maps") else result[0]
        if len(maps) != 4:
            raise AssertionError("DINOv2 Small did not return four Encoder outputs")
        model_result = "PASS"
        output_dir = Path(config["output_dir"]) if config.get("output_dir") else None
        dense_path = output_dir / "stage1_dense_unrecovered.pth" if output_dir else None
        if dense_path is not None and dense_path.is_file():
            dense = copy.deepcopy(model)
            dense, payload = load_stage1_checkpoint(str(dense_path), dense, device)
            plan = _dense_plan(payload)
            validate_stage1_dense_structure(model, dense, plan)
            masked_path = output_dir / "stage1_masked.pth"
            if masked_path.is_file():
                masked_payload = _masked_payload(masked_path)
                model.load_state_dict(masked_payload["full_detector_state_dict"], strict=True)
                _compare_masked_and_dense(model, dense, config, device)
                dense_result = "PASS_STRICT_RELOAD_AND_MASKED_DENSE_EQUIVALENCE"
            else:
                dense_result = "PASS_STRICT_RELOAD_AND_STRUCTURE"
    print(json.dumps({"config": config_result, "state_primitives": state_results,
                      "source_model": model_result, "dense_checkpoint": dense_result},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
