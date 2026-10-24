"""Check Stage 1 config/state logic and any available detector checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from rfdetr.models.backbone.encoder_iterative import (
    MLPWidthLatencyLUT,
    Stage1Budget,
    Stage1PruningController,
    WindowScoreEMA,
)
from rfdetr.models.backbone.encoder_pruning import (
    load_stage1_checkpoint,
    validate_stage1_dense_structure,
)
from rfdetr.util.wandb_logger import EncoderWandbLogger, get_active_wandb_logger, validate_wandb_config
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

    class _ToyMLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 4, bias=True)
            self.fc2 = torch.nn.Linear(4, 4, bias=True)

    class _ToyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _ToyMLP()

    class _ToyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Module()
            self.encoder.layer = torch.nn.ModuleList([_ToyLayer()])

    toy = _ToyBackbone()
    toy_ema = WindowScoreEMA([4], decay=0.5, device="cpu")
    toy_ema.accumulate([torch.tensor([1.0, 2.0, 10.0, 20.0])])
    toy_ema.finish_window()
    toy_budget = Stage1Budget(100, 0.50, 0.20, 10)
    ctrl = Stage1PruningController(
        toy, toy_ema, toy_budget, min_width=2, granularity=2, target_latency_ratio=0.75, max_rounds=4
    )
    groups = ctrl.legal_groups()
    if len(groups) != 1 or groups[0]["channels"] != [0, 1]:
        raise AssertionError("legal_groups must return only the lowest-score group per block")
    try:
        ctrl.apply_group_mask(5, [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("apply_group_mask must reject out-of-range block index before consuming budget")
    opt = torch.optim.AdamW(toy.parameters(), lr=1e-2)
    x = torch.randn(2, 4)
    loss = toy.encoder.layer[0].mlp.fc2(torch.relu(toy.encoder.layer[0].mlp.fc1(x))).sum()
    loss.backward()
    opt.step()
    ctrl.apply_group_mask(0, [0, 1], opt)
    mlp0 = toy.encoder.layer[0].mlp
    if (mlp0.fc1.weight[:2].abs().max() > 0 or mlp0.fc1.bias[:2].abs().max() > 0
            or mlp0.fc2.weight[:, :2].abs().max() > 0
            or opt.state[mlp0.fc1.weight]["exp_avg"][:2].abs().max() > 0
            or opt.state[mlp0.fc2.weight]["exp_avg_sq"][:, :2].abs().max() > 0):
        raise AssertionError("apply_group_mask must zero fc1 rows, fc1 bias, fc2 cols, and AdamW states")
    if ctrl.stop_state(0.90, 1, 10) != "TARGET_UNREACHABLE_MIN_WIDTH":
        raise AssertionError("stop_state must report TARGET_UNREACHABLE_MIN_WIDTH when at min_width")

    with tempfile.TemporaryDirectory() as tmp_dir:
        wb_cfg = {
            "output_dir": tmp_dir,
            "model": {"family": "rfdetr_medium"},
            "logging": {
                "wandb": {
                    "enabled": True,
                    "mode": "auto",
                    "project": "PMDETR-Encoder",
                    "tags": ["unit_test"],
                    "log_every_n_steps": 2,
                }
            },
        }
        validate_wandb_config(wb_cfg)
        fake_run = MagicMock()
        fake_run.dir = str(Path(tmp_dir) / "wandb" / "offline-run-test" / "files")
        fake_run.id = "test1234"
        fake_run.url = None
        fake_run.summary = {}
        fake_wandb = MagicMock()
        fake_wandb.init.return_value = fake_run
        with patch("rfdetr.util.wandb_logger.wandb", fake_wandb), \
             patch("rfdetr.util.wandb_logger._has_wandb_credentials", return_value=False):
            with EncoderWandbLogger(wb_cfg, stage="stage1", action="prune") as wb:
                if get_active_wandb_logger() is not wb or wb.active_mode != "offline":
                    raise AssertionError("Auto mode without credentials must fall back to offline")
                wb.log({"prune/optimizer_step": 1, "prune/total_loss": 5.0})
                wb.log_widths("prune_round/mlp_width", [1536, 1520], {"prune_round/round": 1})
                wb.update_summary({"stop_state": "TARGET_REACHED"})
        if get_active_wandb_logger() is not None:
            raise AssertionError("Active W&B logger must reset on exit")
        if not (Path(tmp_dir) / "wandb_run.json").is_file() or fake_run.summary.get("stop_state") != "TARGET_REACHED":
            raise AssertionError("W&B logger must write wandb_run.json and update run.summary")

    return {"window_ema": "PASS", "reserved_budget": "PASS", "exact_lut_lookup": "PASS",
            "foreground_feature_loss": "PASS", "controller_mask_and_stop": "PASS",
            "wandb_logger": "PASS"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cli = parser.parse_args()
    config = read_json(cli.config)
    actions = {"profile-lut", "prune", "densify", "evaluate-before", "distill",
               "evaluate-after", "feasibility", "evaluate-epochs", "run-all",
               "plan-budget", "compensate-ls"}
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
    if checkpoint is not None and not Path(str(checkpoint)).is_file():
        model_result = "DEFERRED_MODEL_CHECKPOINT_NOT_ON_THIS_HOST"
    elif checkpoint is not None:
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
                _compare_masked_and_dense(model, dense, plan, config, device)
                dense_result = "PASS_STRICT_RELOAD_AND_MASKED_DENSE_EQUIVALENCE"
            else:
                dense_result = "PASS_STRICT_RELOAD_AND_STRUCTURE"
    print(json.dumps({"config": config_result, "state_primitives": state_results,
                      "source_model": model_result, "dense_checkpoint": dense_result},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
