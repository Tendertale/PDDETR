"""End-to-end decoder pipeline: compressed Encoder -> calibration -> catalogs -> CCM -> TierPPO -> eval.

One config, one command; every step is skipped when its artifact already exists,
so a rerun resumes (including after an external latency table is dropped in).

Steps:
  encoder_pipeline     scripts/run_encoder_pipeline.py -> stage2_dense_recovered.pth
  quality_table        per-Pair val2017 AP (server) -> quality_table.json
  latency_table_<name> server measurement, or an externally produced table (e.g. rpi5)
  catalog_<name>       QualityTable x LatencyTable -> ActionCatalog bound to the ckpt hash
  ccm_pretrain         frozen compressed-encoder features, strict artifact identity
  router_overhead      measured get_action cost (when routing_overhead_ms == "measure")
  tier_ppo             per-epoch deployable routers under routers/
  eval_<router>_<route>_<catalog>   deterministic COCO eval (TierEvaluator)
  select               best-AP router per (route, catalog) -> selected/
  report               pipeline_report.json + pipeline_report.md

Usage:
    python scripts/run_decoder_pipeline.py --config configs/decoder_pipeline_remote.json [--dry-run] [--only ...]
"""

from __future__ import annotations

import argparse
import json
import os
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
sys.path.insert(0, str(ROOT))


def _read(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    extra = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env["PYTHONPATH"] = extra + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else extra
    return env


class DecoderPipeline:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.root = Path(config["output_dir"])
        self.status_path = self.root / "pipeline_status.json"
        self.configs = self.root / "configs"
        self.dry_run = False

    # ------------------------------------------------------------- paths
    @property
    def encoder_output_dir(self) -> Path:
        enc = self.config.get("encoder", {})
        if enc.get("output_dir"):
            return Path(enc["output_dir"])
        return Path(_read(ROOT / enc["pipeline_config"])["output_dir"])

    @property
    def compressed_checkpoint(self) -> Path:
        external = self.config.get("encoder", {}).get("external_checkpoint")
        if external:
            return Path(external)
        name = "stage2_dense_unrecovered.pth" if self.config.get("encoder", {}).get("smoke") else "stage2_dense_recovered.pth"
        return self.encoder_output_dir / "stage2" / name

    @property
    def ccm_dir(self) -> Path:
        return self.root / "ccm"

    @property
    def ppo_dir(self) -> Path:
        return self.root / "ppo"

    def _latest_run_dir(self, base: Path, mode: str) -> Path | None:
        """RLUpdate.train 的实际落盘目录是 <base>/rlupdate/<mode>/<size>/<时间戳>。"""
        pattern = f"rlupdate/{mode}/{self.config['model_size']}/*/final_report.json"
        reports = sorted(base.glob(pattern))
        return reports[-1].parent if reports else None

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval"

    def _latency_table_path(self, entry: dict[str, Any]) -> Path:
        if entry.get("mode") == "external":
            path = Path(entry["path"])
            return path if path.is_absolute() else self.root / "latency" / path
        return self.root / "latency" / f"latency_{entry['name']}.json"

    def _catalog_path(self, name: str) -> Path:
        return self.root / "catalogs" / f"catalog_{name}.json"

    def _available_catalogs(self) -> list[str]:
        return [entry["name"] for entry in self.config.get("latency_tables", [])]

    # ------------------------------------------------------------- runner
    def _run(self, argv: list[str], name: str) -> None:
        print(f"[pipeline] {name} $ {' '.join(str(a) for a in argv)}", flush=True)
        if self.dry_run:
            return
        subprocess.run([str(a) for a in argv], cwd=ROOT, check=True, env=_env())

    def _train(self, mode: str, output_dir: Path, extra: list[str]) -> list[str]:
        c = self.config
        return [
            sys.executable, "-m", "RLUpdate.train",
            "--mode", mode,
            "--model-size", c["model_size"],
            "--dataset-dir", c["coco_root"],
            "--output-dir", str(output_dir),
            "--device", c["device"],
            "--num-workers", str(c.get("num_workers", 4)),
            "--seed", str(c["seed"]),
            "--base-detector-pth", c["base_detector_pth"],
            "--backbone-modules-pth", str(self.compressed_checkpoint),
            "--print-freq", str(c.get("print_freq", 50)),
            *extra,
        ]

    # ------------------------------------------------------------- steps
    def _step_encoder(self) -> None:
        enc = self.config["encoder"]
        derived = dict(_read(ROOT / enc["pipeline_config"]))
        derived["output_dir"] = str(self.encoder_output_dir)
        derived.update(enc.get("config_overrides", {}))
        derived_path = self.configs / "encoder_pipeline_derived.json"
        if not self.dry_run:
            _write(derived_path, derived)
        argv = [sys.executable, str(SCRIPTS / "run_encoder.py"), "pipeline", "--config", str(derived_path)]
        if enc.get("smoke"):
            argv.append("--smoke")
        self._run(argv, "encoder_pipeline")
        if not self.dry_run and not self.compressed_checkpoint.is_file():
            raise RuntimeError(f"encoder pipeline finished but {self.compressed_checkpoint} is missing")

    def _step_quality(self) -> None:
        q = self.config["quality_calibration"]
        out_table = self.root / "quality" / "quality_table.json"
        argv = [
            sys.executable, "-m", "RLUpdate.src.calibrate_quality",
            "--model-size", self.config["model_size"],
            "--base-detector-pth", self.config["base_detector_pth"],
            "--backbone-modules-pth", str(self.compressed_checkpoint),
            "--dataset-dir", self.config["coco_root"],
            "--depth-candidates", ",".join(str(d) for d in q["depth_candidates"]),
            "--query-candidates", ",".join(str(n) for n in q["query_candidates"]),
            "--dec-layers", str(q.get("dec_layers", 4)),
            "--device", self.config["device"],
            "--batch-size", str(q.get("batch_size", 1)),
            "--num-workers", str(q.get("num_workers", 2)),
            "--output-csv", str(self.root / "quality" / "quality_pairs.csv"),
            "--output-table", str(out_table),
            "--print-freq", str(self.config.get("print_freq", 50)),
        ]
        if q.get("fp16_eval"):
            argv.append("--fp16-eval")
        if q.get("square_resize_div_64", True):
            argv.append("--square-resize-div-64")
        self._run(argv, "quality_table")

    def _step_latency(self, entry: dict[str, Any]) -> Callable[[], None]:
        table = self._latency_table_path(entry)
        if entry.get("mode") == "external":
            def check() -> None:
                if not table.is_file():
                    hint = (
                        f"external latency table missing: {table}\n"
                        f"produce it on the target device, e.g.:\n"
                        f"  python -m RLUpdate.src.calibrate --model-size {self.config['model_size']} "
                        f"--base-detector-pth <base.pth> --backbone-modules-pth {self.compressed_checkpoint} "
                        f"--dataset-dir <coco_val> --device cpu --output-table latency_{entry['name']}.json\n"
                        f"then copy it to {table} and rerun this command."
                    )
                    if entry.get("required", True) and not self.dry_run:
                        raise RuntimeError(hint)
                    print(f"[pipeline] latency table for catalog_{entry['name']} pending:\n{hint}", flush=True)
            return check
        def measure() -> None:
            argv = [
                sys.executable, "-m", "RLUpdate.src.calibrate",
                "--model-size", self.config["model_size"],
                "--base-detector-pth", self.config["base_detector_pth"],
                "--backbone-modules-pth", str(self.compressed_checkpoint),
                "--dataset-dir", self.config["coco_root"],
                "--device", entry.get("device", self.config["device"]),
                "--warmup", str(entry.get("warmup", 200)),
                "--measure", str(entry.get("measure", 500)),
                "--num-workers", str(entry.get("num_workers", 4)),
                "--output-table", str(table),
                "--print-freq", str(self.config.get("print_freq", 10)),
            ]
            if entry.get("fp16_eval"):
                argv.append("--fp16-eval")
            self._run(argv, f"latency_table_{entry['name']}")
        return measure

    def _step_catalog(self, entry: dict[str, Any]) -> Callable[[], None]:
        table = self._latency_table_path(entry)
        output = self._catalog_path(entry["name"])
        def build() -> None:
            if entry.get("mode") == "external" and not table.is_file():
                if entry.get("required", True) and not self.dry_run:
                    raise RuntimeError(f"cannot build catalog_{entry['name']}: missing {table}")
                print(f"[pipeline] catalog_{entry['name']} skipped (missing external table)", flush=True)
                return
            cat = self.config["catalog"]
            self._run([
                sys.executable, "-m", "RLUpdate.catalog.cli", "build",
                "--quality-table", str(self.root / "quality" / "quality_table.json"),
                "--latency-table", str(table),
                "--output", str(output),
                "--accuracy-max-ap-drop", str(cat.get("accuracy_max_ap_drop", 0.005)),
                "--balanced-max-ap-drop", str(cat.get("balanced_max_ap_drop", 0.010)),
                "--latency-max-ap-drop", str(cat.get("latency_max_ap_drop", 0.030)),
            ], f"catalog_{entry['name']}")
        return build

    def _catalog_ready(self, entry: dict[str, Any]) -> bool:
        if entry.get("mode") == "external" and not self._latency_table_path(entry).is_file():
            return not entry.get("required", True)
        return self._catalog_path(entry["name"]).is_file()

    def _step_ccm(self) -> None:
        c = self.config["ccm_pretrain"]
        self._run(self._train("ccm_pretrain", self.ccm_dir, [
            "--ccm-variant", c.get("variant", "baseline"),
            "--ccm-hidden-channels", str(c["hidden_channels"]),
            "--complexity-input-source", c.get("complexity_input_source", "flatten_token"),
            "--ccm-epochs", str(c.get("epochs", 50)),
            "--ccm-batch-size", str(c.get("batch_size", 16)),
            "--ccm-learning-rate", str(c.get("learning_rate", 1e-3)),
            "--ccm-weight-decay", str(c.get("weight_decay", 1e-4)),
        ]), "ccm_pretrain")

    def _ccm_run_dir(self) -> Path | None:
        return self._latest_run_dir(self.ccm_dir, "ccm_pretrain")

    def _ppo_run_dir(self) -> Path | None:
        return self._latest_run_dir(self.ppo_dir, "tier_ppo")

    def _ccm_best(self) -> Path:
        run_dir = self._ccm_run_dir()
        if run_dir is None:
            if self.dry_run:
                return self.ccm_dir / "<best_ccm_from_final_report>.pth"
            raise RuntimeError(f"no completed ccm_pretrain run under {self.ccm_dir}")
        report = _read(run_dir / "final_report.json")
        return Path(report.get("best_checkpoint") or report["final_checkpoint"])

    def _step_router_overhead(self) -> None:
        """测量部署形态 CCM+Router 的 get_action 开销，作为奖励的 routing_overhead_ms。"""
        if self.dry_run:
            print("[pipeline] router_overhead: dry-run, in-process measurement skipped", flush=True)
            return
        import torch

        from RLUpdate.catalog.serialization import load_action_catalog
        from RLUpdate.policy.ccm_factory import build_existing_ccm
        from RLUpdate.policy.router import TierInferencePolicy
        from RLUpdate.policy.tier_agent import TierPPOAgent
        from RLUpdate.runtime.controller import TierPairController
        from RLUpdate.src.calibrate import _build_data_loader, _build_model, measure_router_overhead_ms
        from RLUpdate.src.modeling import get_model_spec
        from RLUpdate.src.trained_modules import load_pretrained_ccm

        c = self.config
        ccm_cfg = c["ccm_pretrain"]
        ppo = c["tier_ppo"]
        device = torch.device(c["device"])
        model = _build_model(
            c["model_size"], c["base_detector_pth"], str(device),
            backbone_modules_pth=str(self.compressed_checkpoint),
        ).to(device).eval()
        model_cfg = get_model_spec(c["model_size"]).config_cls()()
        ccm = build_existing_ccm(
            feature_dim=int(model_cfg.hidden_dim),
            variant=ccm_cfg.get("variant", "baseline"),
            hidden_channels=int(ccm_cfg["hidden_channels"]),
            use_ccm=True,
        )
        load_pretrained_ccm(
            ccm, self._ccm_best(),
            base_detector_pth=c["base_detector_pth"],
            backbone_modules_pth=str(self.compressed_checkpoint),
            expected_model_size=c["model_size"],
            expected_variant=ccm_cfg.get("variant", "baseline"),
            expected_input_source=ccm_cfg.get("complexity_input_source", "flatten_token"),
            expected_hidden_channels=int(ccm_cfg["hidden_channels"]),
        )
        agent = TierPPOAgent(
            feature_dim=int(model_cfg.hidden_dim),
            hidden_dim=max(128, int(model_cfg.hidden_dim) // 2),
            complexity_module=ccm,
            complexity_input_source=ccm_cfg.get("complexity_input_source", "flatten_token"),
        ).to(device).float().eval()
        deploy_policy = TierInferencePolicy(agent.router).to(device).float().eval()
        catalog = load_action_catalog(self._catalog_path(ppo["training_catalog"]))
        controller = TierPairController(
            agent=deploy_policy, catalog=catalog, route=ppo["routes"][0],
            margin_threshold=float(ppo.get("margin_threshold", 0.15)),
        ).to(device).eval()

        loader = _build_data_loader(c["coco_root"], 0, int(model_cfg.resolution), model_size=c["model_size"])
        samples, _ = next(iter(loader))
        with torch.no_grad():
            features, _ = model.backbone(samples.to(device))
            top_feature = features[0].decompose()[0].detach()
            if ccm_cfg.get("complexity_input_source", "flatten_token") == "projector_p4":
                complexity_input, spatial_shapes = top_feature, None
            else:
                h, w = int(top_feature.shape[-2]), int(top_feature.shape[-1])
                complexity_input = top_feature.flatten(2).transpose(1, 2)
                spatial_shapes = torch.tensor([[h, w]], dtype=torch.long)
        metrics = measure_router_overhead_ms(
            controller, top_feature,
            complexity_input=complexity_input, complexity_spatial_shapes=spatial_shapes,
            device=device, warmup=20, measure=100,
        )
        out = self.root / "router_overhead.json"
        _write(out, {"routing_overhead_ms": metrics.latency_mean_ms,
                     "p50_ms": metrics.latency_p50_ms, "p95_ms": metrics.latency_p95_ms})
        print(f"[pipeline] router_overhead mean={metrics.latency_mean_ms:.3f} ms", flush=True)

    def _routing_overhead_value(self) -> float:
        value = self.config["tier_ppo"].get("routing_overhead_ms", 0.0)
        if value == "measure":
            if self.dry_run:
                return 0.0
            return float(_read(self.root / "router_overhead.json")["routing_overhead_ms"])
        return float(value)

    def _step_ppo(self) -> None:
        ppo = self.config["tier_ppo"]
        catalogs = [
            self._catalog_path(name)
            for name in ([ppo["training_catalog"]] + [n for n in self._available_catalogs() if n != ppo["training_catalog"]])
            if self._catalog_path(name).is_file()
        ]
        extra = [
            "--routes", ",".join(ppo["routes"]),
            "--epochs", str(ppo["epochs"]),
            "--rollout-steps-per-update", str(ppo["rollout_steps_per_update"]),
            "--ppo-minibatch-size", str(ppo["ppo_minibatch_size"]),
            "--learning-rate", str(ppo["learning_rate"]),
            "--margin-threshold", str(ppo.get("margin_threshold", 0.15)),
            "--routing-overhead-ms", str(self._routing_overhead_value()),
            "--ccm-variant", self.config["ccm_pretrain"].get("variant", "baseline"),
            "--ccm-hidden-channels", str(self.config["ccm_pretrain"]["hidden_channels"]),
            "--complexity-input-source", self.config["ccm_pretrain"].get("complexity_input_source", "flatten_token"),
            "--ccm-checkpoint-pth", str(self._ccm_best()),
        ]
        for catalog in catalogs:
            extra += ["--catalog-json", str(catalog)]
        if ppo.get("complexity_bypass_threshold") is not None:
            extra += ["--complexity-bypass-threshold", str(ppo["complexity_bypass_threshold"])]
        self._run(self._train("tier_ppo", self.ppo_dir, extra), "tier_ppo")

    def _eval_candidates(self) -> list[tuple[str, Path]]:
        candidates: list[tuple[str, Path]] = []
        run_dir = self._ppo_run_dir()
        if run_dir is None:
            return candidates
        routers = {int(p.stem.rsplit("_", 1)[1]): p for p in (run_dir / "routers").glob("tier_router_epoch_*.pt")}
        for epoch in self.config["evaluation"]["epochs"]:
            if epoch in routers:
                candidates.append((f"epoch_{epoch}", routers[epoch]))
        if self.config["evaluation"].get("include_training_best", True):
            best = run_dir / "tier_router_training_best.pt"
            if best.is_file():
                candidates.append(("training_best", best))
        return candidates

    def _eval_targets(self) -> list[tuple[str, Path, str, str]]:
        """枚举 (tag, router, route, catalog) 评估组合；router 在 PPO 完成后才存在。"""
        eval_cfg = self.config["evaluation"]
        catalog_filter = eval_cfg.get("catalogs") or self._available_catalogs()
        return [
            (tag, router, route, catalog_name)
            for tag, router in self._eval_candidates()
            for route in eval_cfg["routes"]
            for catalog_name in catalog_filter
            if self._catalog_path(catalog_name).is_file()
        ]

    def _eval_output(self, tag: str, route: str, catalog_name: str) -> Path:
        return self.eval_dir / f"eval_{tag}_{route}_{catalog_name}.json"

    def _eval_done(self) -> bool:
        if self._ppo_run_dir() is None:
            return False
        return all(
            self._eval_output(tag, route, catalog_name).is_file()
            for tag, _router, route, catalog_name in self._eval_targets()
        )

    def _step_eval(self) -> None:
        for tag, router, route, catalog_name in self._eval_targets():
            output = self._eval_output(tag, route, catalog_name)
            if output.is_file():
                print(f"[pipeline] eval_{tag}_{route}_{catalog_name}: exists, skipped", flush=True)
                continue
            self._run([
                sys.executable, "-m", "RLUpdate.evaluation.cli",
                "--detector", self.config["base_detector_pth"],
                "--backbone-modules", str(self.compressed_checkpoint),
                "--router", str(router),
                "--catalog", str(self._catalog_path(catalog_name)),
                "--route", route,
                "--dataset-dir", self.config["coco_root"],
                "--output", str(output),
                "--device", self.config["device"],
                "--warmup-images", str(self.config["evaluation"].get("warmup_images", 10)),
                "--measurement-images", str(self.config["evaluation"].get("measurement_images", 100)),
                "--print-freq", str(self.config["evaluation"].get("print_freq", 50)),
            ], f"eval_{tag}_{route}_{catalog_name}")

    def _step_select(self) -> None:
        if self.dry_run:
            print("[pipeline] select: dry-run, skipped", flush=True)
            return
        from RLUpdate.catalog.serialization import load_action_catalog

        eval_cfg = self.config["evaluation"]
        cat_cfg = self.config.get("catalog", {})
        default_drops = {"accuracy": 0.005, "balanced": 0.010, "latency": 0.030}
        selection: dict[str, Any] = {}
        selected_dir = self.root / "selected"
        for catalog_name in eval_cfg.get("catalogs") or self._available_catalogs():
            cat_path = self._catalog_path(catalog_name)
            if not cat_path.is_file():
                continue
            catalog = load_action_catalog(cat_path)
            ref_ap = max(float(p.ap) for p in catalog.pairs)
            ref_lat_ms = max(float(p.latency_p50_ms) for p in catalog.pairs)
            fast_lat_ms = min(float(p.latency_p50_ms) for p in catalog.pairs)
            lat_span = max(ref_lat_ms - fast_lat_ms, 1e-6)
            for route in eval_cfg["routes"]:
                max_ap_drop = float(cat_cfg.get(f"{route}_max_ap_drop", default_drops.get(route, 0.010)))
                all_cands: list[dict[str, Any]] = []
                for tag, router in self._eval_candidates():
                    report_path = self._eval_output(tag, route, catalog_name)
                    if not report_path.is_file():
                        continue
                    report = _read(report_path)
                    all_cands.append({"tag": tag, "router": str(router), "report": report})
                if not all_cands:
                    continue
                feasible = [
                    c for c in all_cands
                    if (ref_ap - float(c["report"]["coco_ap"])) <= (max_ap_drop + 1e-4)
                ]
                pool = feasible if feasible else all_cands

                def _score(cand: dict[str, Any]) -> tuple[float, ...]:
                    rep = cand["report"]
                    ap = float(rep["coco_ap"])
                    cat_lat = float(rep.get("catalog_pair_latency_weighted_p50_ms", ref_lat_ms))
                    meas_lat = float(rep.get("measured_end_to_end_latency_p50_ms", ref_lat_ms))
                    if route == "accuracy":
                        return (round(ap, 4), -cat_lat, -meas_lat)
                    if route == "latency":
                        return (-round(cat_lat, 4), round(ap, 4), -meas_lat)
                    ap_norm = max(1.0 - max(ref_ap - ap, 0.0) / max(max_ap_drop, 1e-6), 0.0)
                    lat_norm = (ref_lat_ms - cat_lat) / lat_span
                    return (round(0.5 * ap_norm + 0.5 * lat_norm, 6), round(ap, 4), -cat_lat)

                best = max(pool, key=_score)
                dest = selected_dir / f"router_{route}_{catalog_name}.pt"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best["router"], dest)
                selection[f"{route}/{catalog_name}"] = {
                    "selected_tag": best["tag"],
                    "selection_criterion": f"route_aware_{route} (max_ap_drop={max_ap_drop:.4f})",
                    "router": str(dest),
                    "coco_ap": best["report"]["coco_ap"],
                    "coco_ap50": best["report"]["coco_ap50"],
                    "catalog_pair_latency_weighted_p50_ms": best["report"].get("catalog_pair_latency_weighted_p50_ms"),
                    "measured_p50_ms": best["report"]["measured_end_to_end_latency_p50_ms"],
                    "tier_distribution": best["report"]["tier_distribution"],
                    "pair_distribution": best["report"].get("pair_distribution"),
                    "fallback_rate": best["report"]["fallback_rate"],
                }
        _write(self.root / "selection_report.json", selection)
        print(json.dumps(selection, indent=2, ensure_ascii=False), flush=True)

    def _step_report(self) -> None:
        if self.dry_run:
            print("[pipeline] report: dry-run, skipped", flush=True)
            return
        payload: dict[str, Any] = {
            "compressed_encoder_checkpoint": str(self.compressed_checkpoint),
            "compressed_checkpoint_exists": self.compressed_checkpoint.is_file(),
            "encoder_pipeline_report": str(self.encoder_output_dir / "pipeline_report.json"),
            "quality_table": str(self.root / "quality" / "quality_table.json"),
            "latency_tables": {e["name"]: str(self._latency_table_path(e)) for e in self.config.get("latency_tables", [])},
            "catalogs": {n: str(self._catalog_path(n)) for n in self._available_catalogs()},
            "ccm_final_report": str(self._ccm_run_dir() / "final_report.json") if self._ccm_run_dir() else None,
            "ppo_final_report": str(self._ppo_run_dir() / "final_report.json") if self._ppo_run_dir() else None,
            "routing_overhead_ms": (
                _read(self.root / "router_overhead.json").get("routing_overhead_ms")
                if (self.root / "router_overhead.json").is_file() else None
            ),
            "latency_measurement_scope": "device_forward_plus_routing_only (excludes image decode, preprocess, H2D transfer, and postprocess)",
            "evaluation": {},
        }
        for report_path in sorted(self.eval_dir.glob("eval_*.json")):
            report = _read(report_path)
            payload["evaluation"][report_path.stem] = {
                "coco_ap": report.get("coco_ap"),
                "coco_ap50": report.get("coco_ap50"),
                "catalog_pair_latency_weighted_p50_ms": report.get("catalog_pair_latency_weighted_p50_ms"),
                "measured_p50_ms": report.get("measured_end_to_end_latency_p50_ms"),
                "fallback_rate": report.get("fallback_rate"),
            }
        if (self.root / "selection_report.json").is_file():
            payload["selection"] = _read(self.root / "selection_report.json")
        _write(self.root / "pipeline_report.json", payload)

        lines = ["# Decoder pipeline report", ""]
        lines.append(f"- compressed encoder: `{self.compressed_checkpoint}`")
        lines.append("- latency scope: `device_forward_plus_routing_only` (warmup=10, measure=100; excludes image IO, preprocess, H2D, postprocess)")
        for key, value in payload["evaluation"].items():
            lines.append(f"- {key}: AP={value.get('coco_ap')} AP50={value.get('coco_ap50')} "
                         f"cat_p50={value.get('catalog_pair_latency_weighted_p50_ms')}ms "
                         f"forward_p50={value.get('measured_p50_ms')}ms fallback={value.get('fallback_rate')}")
        if payload.get("selection"):
            lines += ["", "## 部署候选（按各 Route 精度约束与延迟效用选优）"]
            for key, value in payload["selection"].items():
                lines.append(f"- {key}: {value['selected_tag']} AP={value.get('coco_ap')} "
                             f"cat_p50={value.get('catalog_pair_latency_weighted_p50_ms')}ms "
                             f"forward_p50={value.get('measured_p50_ms')}ms")
        (self.root / "pipeline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)

    # ------------------------------------------------------------- driver
    def steps(self) -> list[tuple[str, Callable[[], bool], Callable[[], None]]]:
        steps: list[tuple[str, Callable[[], bool], Callable[[], None]]] = []
        enc = self.config.get("encoder", {})
        if enc.get("enabled", True) and not enc.get("external_checkpoint"):
            steps.append((
                "encoder_pipeline",
                lambda: self.compressed_checkpoint.is_file()
                        and (self.encoder_output_dir / "pipeline_report.json").is_file(),
                self._step_encoder,
            ))
        steps.append((
            "quality_table",
            lambda: (self.root / "quality" / "quality_table.json").is_file(),
            self._step_quality,
        ))
        for entry in self.config.get("latency_tables", []):
            steps.append((
                f"latency_table_{entry['name']}",
                lambda e=entry: self._latency_table_path(e).is_file()
                                or (e.get("mode") == "external" and not e.get("required", True)),
                self._step_latency(entry),
            ))
        for entry in self.config.get("latency_tables", []):
            steps.append((
                f"catalog_{entry['name']}",
                lambda e=entry: self._catalog_ready(e),
                self._step_catalog(entry),
            ))
        steps.append((
            "ccm_pretrain",
            lambda: self._ccm_run_dir() is not None
                    and (self._ccm_run_dir() / "ccm_pretrained.pth").is_file(),
            self._step_ccm,
        ))
        if self.config["tier_ppo"].get("routing_overhead_ms") == "measure":
            steps.append((
                "router_overhead",
                lambda: (self.root / "router_overhead.json").is_file(),
                self._step_router_overhead,
            ))
        steps.append((
            "tier_ppo",
            lambda: self._ppo_run_dir() is not None,
            self._step_ppo,
        ))
        steps.append(("eval_routers", self._eval_done, self._step_eval))
        steps.append(("select", lambda: (self.root / "selection_report.json").is_file(), self._step_select))
        steps.append(("report", lambda: False, self._step_report))
        return steps

    def run(self, only: list[str] | None = None, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        if not dry_run:
            self.root.mkdir(parents=True, exist_ok=True)
        status = _read(self.status_path) if self.status_path.is_file() else {"steps": {}}
        steps = self.steps()
        for index, (name, done, action) in enumerate(steps, 1):
            if only and name not in only:
                continue
            if done():
                print(f"[pipeline] step {index}/{len(steps)} {name}: already done, skipped", flush=True)
                status["steps"].setdefault(name, {"state": "done_existing"})
                if status["steps"][name].get("state") in {"failed", "running"}:
                    status["steps"][name] = {"state": "done_existing"}
                continue
            print(f"[pipeline] step {index}/{len(steps)} {name}: start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            status["steps"][name] = {"state": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            if not self.dry_run:
                _write(self.status_path, status)
            started = time.time()
            try:
                action()
            except Exception as error:
                status["steps"][name].update({"state": "failed", "error": repr(error)})
                if not self.dry_run:
                    _write(self.status_path, status)
                print(f"[pipeline] step {name} FAILED: {error!r}", flush=True)
                raise
            status["steps"][name].update({"state": "completed",
                                          "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "seconds": round(time.time() - started, 1)})
            if not self.dry_run:
                _write(self.status_path, status)
            print(f"[pipeline] step {index}/{len(steps)} {name}: completed in {(time.time() - started) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the step plan and commands without executing")
    parser.add_argument("--only", nargs="*", help="run only the named steps")
    cli = parser.parse_args()
    config = _read(cli.config)
    if config.get("pipeline_version") != 1:
        raise SystemExit("run_decoder_pipeline.py requires pipeline_version=1")
    DecoderPipeline(config).run(cli.only, dry_run=cli.dry_run)


if __name__ == "__main__":
    main()
