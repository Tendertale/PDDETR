"""Unified v2 Encoder pruning CLI: Stage 1 (MLP), Stage 2 (QK/V), and full Pipeline.

Examples:
    python scripts/run_encoder.py pipeline --config configs/encoder_pipeline_v2_remote.json
    python scripts/run_encoder.py stage2-all --config configs/encoder_stage2_coupled_384_remote.json
    python scripts/run_encoder.py stage2-distill --config configs/exp_kd_a_384_d2_remote.json
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from rfdetr.models.backbone.encoder_pruning import (
    count_encoder_parameters,
    encoder_macs,
    load_stage1_checkpoint,
    load_stage2_checkpoint,
)
from rfdetr.models.backbone.encoder_recovery import (
    RIDGE_CHECKPOINT,
    STAGE1_FILES,
    STAGE2_FILES,
    configure_runtime,
    distill_recovery,
    evaluate_stage,
    load_source,
    read_json,
    v2_batches,
)
from rfdetr.models.backbone.encoder_stages import (
    allocate_stage2,
    attention_luts,
    calibrate_stage2,
    compensate_stage1,
    densify_stage1,
    densify_stage2,
    load_stage1_start,
    plan_budget,
    profile_batches,
    profile_lut_worker,
    prune_stage1,
)
from rfdetr.util.encoder_experiments import write_json


def _smoke_override(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    cfg["latency_context"]["batch_sizes"] = [1]
    for key in ("lut_profile_mlp", "lut_profile_attention"):
        cfg[key].update(rounds=1, warmup_per_point=1, measurements_per_point=2)
    cfg["stage1_training"]["max_optimizer_steps"] = 20
    cfg["stage1_pruning"].update(score_window_steps=10, max_prune_rounds=1)
    cfg["stage1_compensation"].update(calib_images=8, holdout_images=4, batch_size=2)
    cfg["stage2_calibration"].update(images=8, stability_check=False, batch_size_activations=4)
    cfg["stage2_densify"]["o_proj_ls"].update(calib_images=8, holdout_images=4, batch_size=2)
    cfg["latency_measure"].update(warmup=1, rounds=1, measurements=2, image_count=2)
    return cfg


class EncoderPipeline:
    """End-to-end v2 Encoder pipeline (resumable by artifact presence, direct in-process calls)."""

    def __init__(self, config: dict[str, Any], smoke: bool = False):
        self.smoke = smoke
        self.cfg = _smoke_override(config) if smoke else config
        self.root = Path(self.cfg["output_dir"])
        self.batches = v2_batches(self.cfg)
        self.luts = self.root / "luts"
        self.stage1 = self.root / "stage1"
        self.stage2 = self.root / "stage2"
        self.configs = self.root / "configs"
        self.mlp_lut = str(self.luts / "mlp_width_lut_b{batch}.json")
        self.attn_plan_lut = str(self.luts / "attention_plan_lut_b{batch}.json")
        self.attn_s2_lut = str(self.luts / "attention_stage2_lut_b{batch}.json")
        self.plan_path = self.root / "pipeline_budget.json"

    def _base(self, prune_attn: bool) -> dict[str, Any]:
        c = self.cfg
        return {
            "pipeline_version": 2,
            "model_checkpoint": c["model_checkpoint"],
            "coco_root": c["coco_root"],
            "seed": c["seed"],
            "model": {**c["model"], "prune_qk": prune_attn, "prune_v": prune_attn},
            "runtime": c["runtime"],
            "latency_context": c["latency_context"],
            "budget": c["budget"],
        }

    def _s1_cfg(self, output: Path | None = None) -> dict[str, Any]:
        c = self.cfg
        return {
            **self._base(False),
            "output_dir": str(output or self.stage1),
            "latency_lut_path": self.mlp_lut,
            "attention_plan_lut_path": self.attn_plan_lut,
            "pipeline_budget_path": str(self.plan_path),
            "lut_profile": c["lut_profile_mlp"],
            "training_data": c["training_data"],
            "teacher": c["teacher"],
            "stage1_training": c["stage1_training"],
            "pruning": c["stage1_pruning"],
            "densify": c["stage1_densify"],
            "compensation": c["stage1_compensation"],
            "recovery": c["stage1_recovery"],
            "evaluation": c["evaluation"],
        }

    def _s1_start(self) -> str:
        return str(self.stage1 / (RIDGE_CHECKPOINT if self.smoke else STAGE1_FILES.recovered))

    def _s2_final(self) -> str:
        return str(self.stage2 / (STAGE2_FILES.dense_unrecovered if self.smoke else STAGE2_FILES.recovered))

    def _s2_cfg(self, *, stage1_ckpt: str | None = None, lut_tpl: str | None = None,
                output: Path | None = None) -> dict[str, Any]:
        c = self.cfg
        alloc = dict(c["stage2_allocation"])
        alloc.update(budget_source="pipeline_rebudget", plan_choice="latency_constrained",
                     x2_latency_report=str(self.root / "latency_stage1" / "latency_report.json"),
                     source_label="source", stage1_label="stage1")
        return {
            **self._base(True),
            "output_dir": str(output or self.stage2),
            "stage1_checkpoint": stage1_ckpt or self._s1_start(),
            "attention_lut_path": lut_tpl or self.attn_s2_lut,
            "pipeline_budget_path": str(self.plan_path),
            "lut_profile_attention": c["lut_profile_attention"],
            "training_data": c["training_data"],
            "teacher": c["teacher"],
            "calibration": c["stage2_calibration"],
            "scoring": c["stage2_scoring"],
            "allocation": alloc,
            "densify": c["stage2_densify"],
            "recovery": c["stage2_recovery"],
            "evaluation": c["evaluation"],
        }

    def _write_cfg(self, name: str, data: dict[str, Any]) -> Path:
        self.configs.mkdir(parents=True, exist_ok=True)
        path = self.configs / f"{name}.json"
        write_json(path, data)
        return path

    def _measure_latency(self, out_dir: Path, models: list[dict[str, Any]]) -> None:
        lat = dict(self.cfg["latency_measure"])
        lat.update(batch_sizes=self.batches, models=models)
        path = self._write_cfg(out_dir.name, {
            "model_checkpoint": self.cfg["model_checkpoint"], "coco_root": self.cfg["coco_root"],
            "output_dir": str(out_dir), "seed": self.cfg["seed"], "model": self.cfg["model"],
            "runtime": self.cfg["runtime"], "latency": lat,
        })
        subprocess.run([sys.executable, str(ROOT / "scripts" / "measure_encoder_latency.py"),
                        "--config", str(path)], cwd=ROOT, check=True)

    def _luts_exist(self, tpl: str) -> bool:
        return all(Path(tpl.format(batch=b)).is_file() for b in self.batches)

    def run(self, only: list[str] | None = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ridge = self.stage1 / "stage1_compensation.json"
        if ridge.exists() and read_json(ridge).get("recovery_start") != RIDGE_CHECKPOINT:
            raise ValueError("Prior validation-selected Ridge run. Use a new output_dir.")
        alloc = self.stage2 / "stage2_allocation.json"
        if alloc.exists() and "latency_gate" in read_json(alloc):
            raise ValueError("Prior latency-gated allocation. Use a new output_dir.")

        s1, s2 = self.stage1, self.stage2
        steps = [
            ("lut_mlp", lambda: self._luts_exist(self.mlp_lut),
             lambda: profile_batches(self._s1_cfg(self.root / "lut_mlp"), self._write_cfg("lut_mlp", self._s1_cfg(self.root / "lut_mlp")), __file__, attention=False)),
            ("lut_attention_plan", lambda: self._luts_exist(self.attn_plan_lut),
             lambda: profile_batches(self._s2_cfg(stage1_ckpt=self.cfg["model_checkpoint"], lut_tpl=self.attn_plan_lut, output=self.root / "lut_attn_plan"),
                                     self._write_cfg("lut_attn_plan", self._s2_cfg(stage1_ckpt=self.cfg["model_checkpoint"], lut_tpl=self.attn_plan_lut, output=self.root / "lut_attn_plan")),
                                     __file__, attention=True)),
            ("plan_budget", lambda: self.plan_path.is_file(), lambda: plan_budget(self._s1_cfg())),
            ("stage1_prune", lambda: (s1 / STAGE1_FILES.dense_unrecovered).is_file(), lambda: prune_stage1(self._s1_cfg())),
            ("stage1_eval_before", lambda: (s1 / STAGE1_FILES.ap_before).is_file(), lambda: evaluate_stage(self._s1_cfg(), STAGE1_FILES, "before")),
            ("stage1_compensate", lambda: (s1 / RIDGE_CHECKPOINT).is_file() and (s1 / "stage1_compensation.json").is_file(),
             lambda: compensate_stage1(self._s1_cfg())),
        ]
        if not self.smoke:
            steps += [
                ("stage1_eval_ridge", lambda: (s1 / "ap_ridge.json").is_file(), lambda: evaluate_stage(self._s1_cfg(), STAGE1_FILES, "ridge")),
                ("stage1_distill", lambda: (s1 / STAGE1_FILES.recovered).is_file(), lambda: distill_recovery(self._s1_cfg(), STAGE1_FILES)),
                ("stage1_eval_after", lambda: (s1 / STAGE1_FILES.ap_after).is_file(), lambda: evaluate_stage(self._s1_cfg(), STAGE1_FILES, "after")),
            ]
        steps += [
            ("latency_stage1", lambda: (self.root / "latency_stage1" / "latency_report.json").is_file(),
             lambda: self._measure_latency(self.root / "latency_stage1", [
                 {"label": "source", "kind": "source", "checkpoint": self.cfg["model_checkpoint"]},
                 {"label": "stage1", "kind": "stage1", "checkpoint": self._s1_start()},
             ])),
            ("stage2_lut", lambda: self._luts_exist(self.attn_s2_lut),
             lambda: profile_batches(self._s2_cfg(), self._write_cfg("stage2_lut", self._s2_cfg()), __file__, attention=True)),
            ("stage2_calibrate", lambda: (s2 / "stage2_scores.json").is_file(), lambda: calibrate_stage2(self._s2_cfg())),
            ("stage2_allocate", lambda: (s2 / "stage2_allocation.json").is_file(), lambda: allocate_stage2(self._s2_cfg())),
            ("stage2_densify", lambda: (s2 / STAGE2_FILES.dense_unrecovered).is_file(), lambda: densify_stage2(self._s2_cfg())),
            ("stage2_eval_before", lambda: (s2 / STAGE2_FILES.ap_before).is_file(), lambda: evaluate_stage(self._s2_cfg(), STAGE2_FILES, "before")),
        ]
        if not self.smoke:
            steps += [
                ("stage2_distill", lambda: (s2 / STAGE2_FILES.recovered).is_file(), lambda: distill_recovery(self._s2_cfg(), STAGE2_FILES)),
                ("stage2_eval_after", lambda: (s2 / STAGE2_FILES.ap_after).is_file(), lambda: evaluate_stage(self._s2_cfg(), STAGE2_FILES, "after")),
            ]
        steps += [
            ("latency_final", lambda: (self.root / "latency_final" / "latency_report.json").is_file(),
             lambda: self._measure_latency(self.root / "latency_final", [
                 {"label": "source", "kind": "source", "checkpoint": self.cfg["model_checkpoint"]},
                 {"label": "stage1", "kind": "stage1", "checkpoint": self._s1_start()},
                 {"label": "stage2", "kind": "stage2", "checkpoint": self._s2_final()},
             ])),
            ("report", lambda: (self.root / "pipeline_report.json").is_file(), self.write_report),
        ]
        for name, done, fn in steps:
            if (not only or name in only) and not done():
                print(f"[pipeline] running {name}", flush=True)
                fn()

    def write_report(self) -> None:
        dev = torch.device("cpu")
        res = int(self.cfg["model"]["resolution"])
        model, bb, _, _ = load_source(self._s1_cfg(), dev)

        def stats(b):
            m = encoder_macs(b, (res, res))
            return {
                "encoder_parameters": count_encoder_parameters(b),
                "covered_macs": float(m["covered_macs"]),
                "mlp_widths": [int(l.mlp.fc1.out_features) for l in b.encoder.layer],
                "qk_widths": [int(l.attention.attention.qk_head_size) for l in b.encoder.layer],
                "v_widths": [int(l.attention.attention.value_head_size) for l in b.encoder.layer],
            }

        src = stats(bb)
        s1_m, _ = load_stage1_checkpoint(self._s1_start(), copy.deepcopy(model), dev)
        s1_s = stats(s1_m.backbone[0].encoder.encoder)
        s2_m, _ = load_stage2_checkpoint(self._s2_final(), model, dev)
        s2_s = stats(s2_m.backbone[0].encoder.encoder)
        for row in (s1_s, s2_s):
            row["param_reduction"] = 1 - row["encoder_parameters"] / src["encoder_parameters"]
            row["mac_reduction"] = 1 - row["covered_macs"] / src["covered_macs"]

        lat = read_json(self.root / "latency_final" / "latency_report.json")
        ratios = lat.get("ratios_vs_source", {})
        tag = time.strftime("%m%d")
        s2_comp = bool((self.cfg.get("stage2_densify") or {}).get("o_proj_ls", {}).get("enabled"))
        s2_pre_key = f"qkv_svd_ridge_{tag}" if s2_comp else f"qkv_raw_{tag}"
        ap_of = lambda p: ({"AP": d["candidate_result"]["metrics"]["AP"], "ap_drop_pp": d["ap_drop_pp"]}
                           if p.is_file() and (d := read_json(p)) else None)
        write_json(self.root / "pipeline_report.json", {
            "run_date": tag,
            "smoke": self.smoke,
            "target_latency_ratio": float(self.cfg["budget"]["target_latency_ratio"]),
            "device_name": lat["device_name"],
            "encoder_latency_ratio_final_b": {b: ratios.get("stage2", {}).get(f"encoder_forward:b{b}", {}).get("mean_ratio") for b in self.batches},
            "latency_ratios_vs_source": ratios,
            "structure": {"source": src, "stage1": s1_s, "stage2": s2_s},
            "ap": {
                f"mlp_raw_{tag}": ap_of(self.stage1 / STAGE1_FILES.ap_before),
                f"mlp_ridge_{tag}": ap_of(self.stage1 / "ap_ridge.json"),
                f"mlp_recovered_{tag}": ap_of(self.stage1 / STAGE1_FILES.ap_after),
                s2_pre_key: ap_of(self.stage2 / STAGE2_FILES.ap_before),
                f"qkv_recovered_{tag}": ap_of(self.stage2 / STAGE2_FILES.ap_after),
            },
        })


def run_stage2_all(config: dict[str, Any], config_path: Path) -> None:
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device, _ = configure_runtime(config)
    start = load_stage1_start(config, device)
    widths = start[5]
    tpl = str(config["attention_lut_path"])
    if any(not Path(tpl.format(batch=b)).is_file() for b in v2_batches(config)):
        if config["allocation"].get("external_lut"):
            raise FileNotFoundError(f"External attention LUTs missing for {tpl}")
        profile_batches(config, config_path, __file__, attention=True)
    luts = attention_luts(config, device, widths)
    if not (out / "stage2_scores.json").is_file():
        calibrate_stage2(config)
    if not (out / "stage2_allocation.json").is_file():
        allocate_stage2(config, start=start, luts=luts)
    if not (out / STAGE2_FILES.dense_unrecovered).is_file():
        densify_stage2(config, device=device, start=start)
    del start
    if not (out / STAGE2_FILES.ap_before).is_file():
        evaluate_stage(config, STAGE2_FILES, "before")
    if config.get("recovery", {}).get("enabled") and not (out / STAGE2_FILES.recovered).is_file():
        distill_recovery(config, STAGE2_FILES)
    if (out / STAGE2_FILES.recovered).is_file() and not (out / STAGE2_FILES.ap_after).is_file():
        evaluate_stage(config, STAGE2_FILES, "after")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=[
        "pipeline", "plan-budget", "profile-lut", "profile-attn-lut",
        "stage1-prune", "stage1-densify", "stage1-compensate", "stage1-distill", "stage1-eval",
        "stage2-calibrate", "stage2-allocate", "stage2-densify", "stage2-distill", "stage2-eval", "stage2-all",
        "__lut-worker", "__attn-lut-worker",
    ])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--which", choices=["before", "ridge", "after", "epochs"], default="after")
    p.add_argument("--only", default="", help="comma-separated pipeline steps")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--round-index", type=int, default=0)
    p.add_argument("--round-output", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    cli = p.parse_args()
    cfg = read_json(cli.config)

    if cli.action == "__lut-worker":
        profile_lut_worker(cfg, cli.round_index, cli.round_output, cli.batch_size, attention=False)
    elif cli.action == "__attn-lut-worker":
        profile_lut_worker(cfg, cli.round_index, cli.round_output, cli.batch_size, attention=True)
    elif cli.action == "pipeline":
        EncoderPipeline(cfg, smoke=cli.smoke).run([s for s in cli.only.split(",") if s] or None)
    elif cli.action == "plan-budget":
        plan_budget(cfg)
    elif cli.action == "profile-lut":
        profile_batches(cfg, cli.config, __file__, attention=False)
    elif cli.action == "profile-attn-lut":
        profile_batches(cfg, cli.config, __file__, attention=True)
    elif cli.action == "stage1-prune":
        prune_stage1(cfg)
    elif cli.action == "stage1-densify":
        densify_stage1(cfg)
    elif cli.action == "stage1-compensate":
        compensate_stage1(cfg)
    elif cli.action == "stage1-distill":
        distill_recovery(cfg, STAGE1_FILES)
    elif cli.action == "stage1-eval":
        evaluate_stage(cfg, STAGE1_FILES, cli.which)
    elif cli.action == "stage2-calibrate":
        calibrate_stage2(cfg)
    elif cli.action == "stage2-allocate":
        allocate_stage2(cfg)
    elif cli.action == "stage2-densify":
        densify_stage2(cfg)
    elif cli.action == "stage2-distill":
        distill_recovery(cfg, STAGE2_FILES)
    elif cli.action == "stage2-eval":
        evaluate_stage(cfg, STAGE2_FILES, cli.which)
    elif cli.action == "stage2-all":
        run_stage2_all(cfg, cli.config)


if __name__ == "__main__":
    main()
