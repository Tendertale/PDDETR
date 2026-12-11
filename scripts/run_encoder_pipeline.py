"""Encoder pruning pipeline v2: one config, one command, LUT -> X4 -> report.

Steps (each skipped when its artifact already exists, so a rerun resumes):
  E0 lut_mlp / lut_attn_plan      per-batch width LUTs on the source model
  E1 plan_budget                  allocator: feasibility + Stage 1/Stage 2 split
  E3 stage1_prune                 iterative MLP pruning (latency-normalized) + densify
  X1 stage1_eval_before           val2017 AP of the dense model
     stage1_compensate            fc2 ridge refit, kept only if AP improves
  E4 stage1_distill               R3 recovery (v2 recipe + output_kd)
  X2 stage1_eval_after, latency_stage1
  E5 stage2_lut / calibrate / allocate (latency_constrained) / densify (+ O-proj LS)
  X3 stage2_eval_before
  E6 stage2_distill
  X4 stage2_eval_after, latency_final, report

Usage:
    python scripts/run_encoder_pipeline.py --config configs/encoder_pipeline_v2_remote.json [--smoke]
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))

from rfdetr.util.experiment_tracking import (
    encoder_report_metrics,
    log_artifact,
    log_metrics,
    tracking_run,
)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _smoke(config: dict[str, Any]) -> dict[str, Any]:
    """Tiny sizes that exercise every code path quickly (no training epochs)."""
    config = copy.deepcopy(config)
    config["output_dir"] = str(Path(config["output_dir"]) / "smoke")
    config["latency_context"]["batch_sizes"] = [2, 4]
    for key in ("lut_profile_mlp", "lut_profile_attention"):
        config[key].update({"rounds": 2, "warmup_per_point": 1, "measurements_per_point": 2})
    config["stage1_training"]["max_optimizer_steps"] = 120
    config["pruning"].update({"score_window_steps": 20, "max_prune_rounds": 6})
    config["compensation"].update({"calib_images": 4, "holdout_images": 2, "batch_size": 2})
    config["calibration"].update({"images": 4, "batch_size_activations": 2})
    config["stage2_densify"]["o_proj_ls"].update({"calib_images": 4, "holdout_images": 2, "batch_size": 2})
    config["latency"].update({"image_count": 4, "warmup": 1, "rounds": 1, "measurements": 2,
                              "skip_end_to_end": True})
    config["smoke"] = True
    return config


class Pipeline:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.root = Path(config["output_dir"])
        self.smoke = bool(config.get("smoke"))
        self.batches = [int(b) for b in config["latency_context"]["batch_sizes"]]
        self.paths = {
            "mlp_lut": str(self.root / "lut" / "mlp_width_lut_b{batch}.json"),
            "attn_plan_lut": str(self.root / "lut" / "attention_plan_lut_b{batch}.json"),
            "stage2_lut": str(self.root / "stage2" / "attention_width_lut_b{batch}.json"),
            "budget": str(self.root / "plan" / "pipeline_budget.json"),
        }
        self.stage1 = self.root / "stage1"
        self.stage2 = self.root / "stage2"
        self.configs = self.root / "configs"
        self.status_path = self.root / "pipeline_status.json"

    # ------------------------------------------------------------- configs
    def _common(self, prune_attention: bool) -> dict[str, Any]:
        c = self.config
        model = dict(c["model"])
        model.update({"prune_qk": prune_attention, "prune_v": prune_attention})
        return {"pipeline_version": 2, "model_checkpoint": c["model_checkpoint"],
                "coco_root": c["coco_root"], "seed": c["seed"], "model": model,
                "runtime": c["runtime"], "latency_context": c["latency_context"],
                "budget": c["budget"], "pipeline_budget_path": self.paths["budget"]}

    def stage1_config(self, output_dir: Path) -> dict[str, Any]:
        c = self.config
        cfg = self._common(False)
        cfg.update({"output_dir": str(output_dir), "latency_lut_path": self.paths["mlp_lut"],
                    "attention_plan_lut_path": self.paths["attn_plan_lut"],
                    "lut_profile": c["lut_profile_mlp"], "training_data": c["training_data"],
                    "teacher": c["teacher"], "stage1_training": c["stage1_training"],
                    "pruning": c["pruning"], "densify": c["densify"],
                    "compensation": c["compensation"], "recovery": c["recovery"],
                    "evaluation": c["evaluation"]})
        return cfg

    def stage2_config(self, output_dir: Path, stage1_checkpoint: str, lut_path: str) -> dict[str, Any]:
        c = self.config
        cfg = self._common(True)
        allocation = dict(c["stage2_allocation"])
        allocation.update({"budget_source": "pipeline_rebudget", "plan_choice": "latency_constrained",
                           "x2_latency_report": str(self.root / "latency_stage1" / "latency_report.json"),
                           "source_label": "source", "stage1_label": "stage1"})
        cfg.update({"output_dir": str(output_dir), "stage1_checkpoint": stage1_checkpoint,
                    "attention_lut_path": lut_path,
                    "lut_profile_attention": c["lut_profile_attention"],
                    "training_data": c["training_data"], "teacher": c["teacher"],
                    "calibration": c["calibration"], "scoring": c["scoring"],
                    "allocation": allocation, "densify": c["stage2_densify"],
                    "recovery": c["recovery"], "evaluation": c["evaluation"]})
        return cfg

    def latency_config(self, output_dir: Path, models: list[dict[str, str]]) -> dict[str, Any]:
        c = self.config
        latency = dict(c["latency"])
        latency.update({"models": models, "batch_sizes": self.batches})
        return {"model_checkpoint": c["model_checkpoint"], "coco_root": c["coco_root"],
                "output_dir": str(output_dir), "seed": c["seed"], "model": c["model"],
                "runtime": c["runtime"], "latency": latency}

    def _stage1_start(self) -> str:
        name = "stage1_dense_unrecovered.pth" if self.smoke else "stage1_dense_recovered.pth"
        return str(self.stage1 / name)

    def _stage2_final(self) -> str:
        name = "stage2_dense_unrecovered.pth" if self.smoke else "stage2_dense_recovered.pth"
        return str(self.stage2 / name)

    # -------------------------------------------------------------- runner
    def _run(self, script: str, action: str | None, config: dict[str, Any], name: str) -> None:
        path = self.configs / f"{name}.json"
        _write(path, config)
        command = [sys.executable, str(SCRIPTS / script)]
        if action:
            command.append(action)
        command += ["--config", str(path)]
        print(f"[pipeline] $ {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

    def _luts_exist(self, template: str) -> bool:
        return all(Path(template.format(batch=b)).is_file() for b in self.batches)

    def steps(self) -> list[tuple[str, Callable[[], bool], Callable[[], None]]]:
        s1, s2 = self.stage1, self.stage2
        stage1 = lambda d=s1: self.stage1_config(d)
        attn_plan = self.stage2_config(self.root / "lut_attn_plan", "source", self.paths["attn_plan_lut"])
        stage2 = lambda: self.stage2_config(s2, self._stage1_start(), self.paths["stage2_lut"])
        steps = [
            ("lut_mlp", lambda: self._luts_exist(self.paths["mlp_lut"]),
             lambda: self._run("run_encoder_stage1.py", "profile-lut", stage1(self.root / "lut_mlp"), "lut_mlp")),
            ("lut_attn_plan", lambda: self._luts_exist(self.paths["attn_plan_lut"]),
             lambda: self._run("run_encoder_stage2.py", "profile-attn-lut", attn_plan, "lut_attn_plan")),
            ("plan_budget", lambda: Path(self.paths["budget"]).is_file(),
             lambda: self._run("run_encoder_stage1.py", "plan-budget", stage1(self.root / "plan"), "plan_budget")),
            ("stage1_prune", lambda: (s1 / "stage1_dense_unrecovered.pth").is_file(),
             lambda: self._run("run_encoder_stage1.py", "prune", stage1(), "stage1")),
            ("stage1_eval_before", lambda: (s1 / "ap_before.json").is_file(),
             lambda: self._run("run_encoder_stage1.py", "evaluate-before", stage1(), "stage1")),
            ("stage1_compensate", lambda: (s1 / "stage1_compensation.json").is_file(),
             lambda: self._run("run_encoder_stage1.py", "compensate-ls", stage1(), "stage1")),
        ]
        if not self.smoke:
            steps += [
                ("stage1_distill", lambda: (s1 / "stage1_dense_recovered.pth").is_file(),
                 lambda: self._run("run_encoder_stage1.py", "distill", stage1(), "stage1")),
                ("stage1_eval_after", lambda: (s1 / "ap_after.json").is_file(),
                 lambda: self._run("run_encoder_stage1.py", "evaluate-after", stage1(), "stage1")),
            ]
        steps += [
            ("latency_stage1", lambda: (self.root / "latency_stage1" / "latency_report.json").is_file(),
             lambda: self._run("measure_encoder_latency.py", None, self.latency_config(
                 self.root / "latency_stage1",
                 [{"label": "source", "kind": "source"},
                  {"label": "stage1", "kind": "stage1", "checkpoint": self._stage1_start()}]),
                 "latency_stage1")),
            ("stage2_lut", lambda: self._luts_exist(self.paths["stage2_lut"]),
             lambda: self._run("run_encoder_stage2.py", "profile-attn-lut", stage2(), "stage2")),
            ("stage2_calibrate", lambda: (s2 / "stage2_scores.json").is_file(),
             lambda: self._run("run_encoder_stage2.py", "calibrate", stage2(), "stage2")),
            ("stage2_allocate", lambda: (s2 / "stage2_allocation.json").is_file(),
             lambda: self._run("run_encoder_stage2.py", "allocate", stage2(), "stage2")),
            ("stage2_densify", lambda: (s2 / "stage2_dense_unrecovered.pth").is_file(),
             lambda: self._run("run_encoder_stage2.py", "densify", stage2(), "stage2")),
            ("stage2_eval_before", lambda: (s2 / "ap_before.json").is_file(), self._stage2_eval_before),
        ]
        if not self.smoke:
            steps += [
                ("stage2_distill", lambda: (s2 / "stage2_dense_recovered.pth").is_file(),
                 lambda: self._run("run_encoder_stage2.py", "distill", stage2(), "stage2")),
                ("stage2_eval_after", lambda: (s2 / "ap_after.json").is_file(),
                 lambda: self._run("run_encoder_stage2.py", "evaluate-after", stage2(), "stage2")),
            ]
        steps += [
            ("latency_final", lambda: (self.root / "latency_final" / "latency_report.json").is_file(),
             lambda: self._run("measure_encoder_latency.py", None, self.latency_config(
                 self.root / "latency_final",
                 [{"label": "source", "kind": "source"},
                  {"label": "stage1", "kind": "stage1", "checkpoint": self._stage1_start()},
                  {"label": "stage2", "kind": "stage2", "checkpoint": self._stage2_final()}]),
                 "latency_final")),
            ("report", lambda: False, self.report),
        ]
        return steps

    def _stage2_eval_before(self) -> None:
        baseline = self.stage1 / "baseline_ap.json"
        if baseline.is_file() and not (self.stage2 / "baseline_ap.json").is_file():
            shutil.copy2(baseline, self.stage2 / "baseline_ap.json")
        self._run("run_encoder_stage2.py", "evaluate-before",
                  self.stage2_config(self.stage2, self._stage1_start(), self.paths["stage2_lut"]), "stage2")

    def run(self, only: list[str] | None = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        status = _read(self.status_path) if self.status_path.is_file() else {"steps": {}}
        steps = self.steps()
        for index, (name, done, action) in enumerate(steps, 1):
            if only and name not in only:
                continue
            if done():
                print(f"[pipeline] step {index}/{len(steps)} {name}: already done, skipped", flush=True)
                status["steps"].setdefault(name, {"state": "done_existing"})
                continue
            print(f"[pipeline] step {index}/{len(steps)} {name}: start "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            status["steps"][name] = {"state": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            _write(self.status_path, status)
            started = time.time()
            try:
                action()
            except Exception as error:
                status["steps"][name].update({"state": "failed", "error": repr(error)})
                _write(self.status_path, status)
                print(f"[pipeline] step {name} FAILED: {error!r}", flush=True)
                raise
            status["steps"][name].update({"state": "completed",
                                          "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "seconds": round(time.time() - started, 1)})
            _write(self.status_path, status)
            print(f"[pipeline] step {index}/{len(steps)} {name}: completed in "
                  f"{(time.time() - started) / 60:.1f} min", flush=True)

    # -------------------------------------------------------------- report
    def report(self) -> None:
        import torch

        from rfdetr.models.backbone.encoder_pruning import (
            count_encoder_parameters,
            encoder_macs,
            load_stage1_checkpoint,
            load_stage2_checkpoint,
        )
        from run_encoder_stage1 import _load_source

        cfg = self.stage1_config(self.stage1)
        device = torch.device("cpu")
        resolution = int(self.config["model"]["resolution"])

        def structure(loader, path):
            model, backbone, _args, _info = _load_source(cfg, device)
            if loader is not None:
                model, _payload = loader(str(path), model, device)
                backbone = model.backbone[0].encoder.encoder
            stats = encoder_macs(backbone, (resolution, resolution))
            return {"encoder_parameters": count_encoder_parameters(backbone),
                    "covered_macs": float(stats["covered_macs"]),
                    "mlp_widths": [int(l.mlp.fc1.out_features) for l in backbone.encoder.layer],
                    "qk_widths": [int(l.attention.attention.qk_head_size) for l in backbone.encoder.layer],
                    "v_widths": [int(l.attention.attention.value_head_size) for l in backbone.encoder.layer]}

        source = structure(None, None)
        stage1 = structure(load_stage1_checkpoint, self._stage1_start())
        stage2 = structure(load_stage2_checkpoint, self._stage2_final())
        for row in (stage1, stage2):
            row["param_reduction"] = 1 - row["encoder_parameters"] / source["encoder_parameters"]
            row["mac_reduction"] = 1 - row["covered_macs"] / source["covered_macs"]

        def ap(path: Path):
            if not path.is_file():
                return None
            record = _read(path)
            return {"AP": record["candidate_result"]["metrics"]["AP"],
                    "metrics": record["candidate_result"]["metrics"],
                    "ap_drop_pp": record.get("ap_drop_pp")}

        latency = _read(self.root / "latency_final" / "latency_report.json")
        target = float(self.config["budget"]["target_latency_ratio"])
        ratios = latency.get("ratios_vs_source", {})
        final_ratio = {b: ratios.get("stage2", {}).get(f"encoder_forward:b{b}", {}).get("mean_ratio")
                       for b in self.batches}
        valid = [r for r in final_ratio.values() if r is not None]
        worst = max(valid) if valid else None
        if worst is None:
            verdict = "NOT_EVALUABLE"
        elif worst <= target:
            verdict = "TARGET_MET"
        elif worst <= target + 0.02:
            verdict = "MISSED_WITHIN_LUT_ERROR"
        else:
            verdict = "MISSED"
        payload = {
            "smoke": self.smoke,
            "target_latency_ratio": target,
            "latency_verdict": verdict,
            "encoder_latency_ratio_final_b": final_ratio,
            "latency_ratios_vs_source": ratios,
            "latency_summary": latency.get("summary"),
            "plan": _read(Path(self.paths["budget"])) if Path(self.paths["budget"]).is_file() else None,
            "structure": {"source": source, "stage1": stage1, "stage2": stage2},
            "ap": {"baseline": (_read(self.stage1 / "baseline_ap.json")["result"]["metrics"]
                                if (self.stage1 / "baseline_ap.json").is_file() else None),
                   "X1_stage1_dense": ap(self.stage1 / "ap_before.json"),
                   "X2_stage1_recovered": ap(self.stage1 / "ap_after.json"),
                   "X3_stage2_dense": ap(self.stage2 / "ap_before.json"),
                   "X4_stage2_recovered": ap(self.stage2 / "ap_after.json")},
            "stage1_compensation": (_read(self.stage1 / "stage1_compensation.json")
                                    if (self.stage1 / "stage1_compensation.json").is_file() else None),
            "stage2_allocation_status": (_read(self.stage2 / "stage2_allocation.json").get("allocation_status")
                                         if (self.stage2 / "stage2_allocation.json").is_file() else None),
            "evidence": {"latency": "measured", "ap": "measured", "structure": "structural",
                         "plan": "design_prediction"},
        }
        report_path = self.root / "pipeline_report.json"
        _write(report_path, payload)
        log_metrics(encoder_report_metrics(payload))
        log_artifact(report_path)
        lines = ["# Encoder 剪枝管线 v2 结果", "",
                 f"- 延迟目标（Encoder 前向，三个 batch 都要满足）：≤ {target}；判定：`{verdict}`", ""]
        lines += ["| batch | stage1 比例 | stage2（最终）比例 |", "|---:|---:|---:|"]
        for b in self.batches:
            s1 = ratios.get("stage1", {}).get(f"encoder_forward:b{b}", {}).get("mean_ratio")
            lines.append(f"| {b} | {s1} | {final_ratio[b]} |")
        lines += ["", "| 出口 | AP | ΔAP（pp） |", "|---|---:|---:|"]
        for key, value in payload["ap"].items():
            if key == "baseline":
                lines.append(f"| 原始 | {value.get('AP') if value else None} | — |")
            else:
                lines.append(f"| {key} | {value['AP'] if value else None} | "
                             f"{value['ap_drop_pp'] if value else None} |")
        lines += ["", "| 模型 | Encoder 参数 | 参数下降 | covered MACs 下降 |", "|---|---:|---:|---:|",
                  f"| 原始 | {source['encoder_parameters']} | — | — |",
                  f"| Stage 1 | {stage1['encoder_parameters']} | {stage1['param_reduction']:.4f} | {stage1['mac_reduction']:.4f} |",
                  f"| Stage 2 | {stage2['encoder_parameters']} | {stage2['param_reduction']:.4f} | {stage2['mac_reduction']:.4f} |",
                  "", f"- MLP 宽度：`{stage2['mlp_widths']}`",
                  f"- QK 宽度：`{stage2['qk_widths']}`", f"- V 宽度：`{stage2['v_widths']}`"]
        (self.root / "pipeline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, no training epochs")
    parser.add_argument("--only", nargs="*", help="run only the named steps")
    cli = parser.parse_args()
    config = _read(cli.config)
    if config.get("pipeline_version") != 2:
        raise SystemExit("run_encoder_pipeline.py requires pipeline_version=2")
    if cli.smoke:
        config = _smoke(config)
    pipeline = Pipeline(config)
    params = {
        "resolution": config.get("model", {}).get("resolution"),
        "batch_sizes": pipeline.batches,
        "smoke": pipeline.smoke,
    }
    tags = {"pmdetr.kind": "encoder_pipeline", "pmdetr.source": "execution"}
    with tracking_run(f"encoder_pipeline:{pipeline.root.name}", params=params, tags=tags):
        pipeline.run(cli.only)


if __name__ == "__main__":
    main()
