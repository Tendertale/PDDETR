#!/usr/bin/env python3
"""Run P0 → P0.5 → P1 Full/Light FFN pipeline with a fixed epoch count.

Writes structured results under outputs/ with explicit provenance (git, device,
data source, script). Default uses a tiny DINOv2 (no hub download) so the flow
is runnable without a full detector finetune.

  uv run python scripts/run_full_light_ffn_pipeline.py --epochs 1
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

_ROOT = Path(__file__).resolve().parents[1]
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rfdetr.models.backbone.dinov2_with_windowed_attn import (  # noqa: E402
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from rfdetr.models.backbone.ffn_routing import (  # noqa: E402
    FullLightDynamicFFN,
    apply_dynamic_full_light_ffn,
    apply_fixed_light_ffn,
    default_last_n_layers,
    get_vit_encoder_layers,
    profile_backbone_ffn,
    suggest_candidate_layers,
)


def _git_meta() -> dict[str, str]:
    meta = {"commit": "unknown", "branch": "unknown", "dirty": "unknown"}
    try:
        meta["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["dirty"] = "yes" if dirty else "no"
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    return meta


def build_tiny_backbone(num_layers: int = 4) -> WindowedDinov2WithRegistersBackbone:
    config = WindowedDinov2WithRegistersConfig(
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_register_tokens=0,
        mlp_ratio=4.0,
        hidden_act="gelu",
        use_swiglu_ffn=False,
        out_features=[f"stage{num_layers}"],
        out_indices=[num_layers],
        num_windows=1,
        window_block_indexes=list(range(num_layers)),
        apply_layernorm=True,
        reshape_hidden_states=True,
    )
    return WindowedDinov2WithRegistersBackbone(config)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def train_one_epoch(
    model: nn.Module,
    device: torch.device,
    *,
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    lr: float,
) -> dict[str, Any]:
    """Synthetic reconstruction loss on feature maps — proves trainability only."""
    model.train()
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for step in range(1, steps_per_epoch + 1):
            x = torch.randn(batch_size, 3, 32, 32, device=device)
            out = model(x)
            fmap = out.feature_maps[0]
            # Cheap target: drive features toward zero mean energy (stable for smoke).
            loss = fmap.float().pow(2).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optim.step()
            epoch_loss += float(loss.detach())
            history.append(
                {
                    "epoch": float(epoch),
                    "step": float(step),
                    "loss": float(loss.detach()),
                    "grad_norm": grad_norm,
                }
            )
        epoch_loss /= max(1, steps_per_epoch)
    return {
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "final_mean_loss": epoch_loss,
        "history_tail": history[-min(5, len(history)) :],
        "loss_source": "synthetic_feature_map_mse (not COCO / not detection AP)",
    }


@torch.inference_mode()
def time_e2e_ms(model: nn.Module, x: torch.Tensor, *, warmup: int, runs: int) -> float:
    device = x.device
    model.eval()
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(runs):
            _ = model(x)
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end) / max(1, runs))
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(x)
    return float((time.perf_counter() - t0) * 1000.0 / max(1, runs))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Full/Light FFN local pipeline")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--last-n", type=int, default=2, help="default candidate layer count")
    parser.add_argument("--light-scale", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timing-runs", type=int, default=15)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="default: outputs/full_light_ffn/<timestamp>_ep{N}/",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.output_dir) if args.output_dir else (
        _ROOT / "outputs" / "full_light_ffn" / f"{ts}_ep{int(args.epochs)}"
    )
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "result_source": {
            "pipeline": "scripts/run_full_light_ffn_pipeline.py",
            "plan_doc": "Spec/Plan/backbone-full-light-ffn-plan.md",
            "implementation": "src/rfdetr/models/backbone/ffn_routing.py",
            "model_kind": "tiny WindowedDinov2WithRegistersBackbone (random init, no hub weights)",
            "data_kind": "synthetic Gaussian images only",
            "not_included": [
                "COCO detection training/eval",
                "QualityTable / LatencyTable full grid",
                "CCM / TierPPO / ActionCatalog",
                "real rf-detr-*.pth backbone finetune",
            ],
            "why_not_full_pmdetr": (
                "This run validates Full/Light FFN plumbing (P0/P0.5/P1). "
                "PMDETR TierPPO needs ActionCatalog from quality+latency tables; "
                "detector finetune is a separate stage after FFN Go decision."
            ),
        },
        "git": _git_meta(),
        "environment": {
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cwd": str(Path.cwd()),
            "repo_root": str(_ROOT),
        },
        "hyperparameters": {
            "epochs": int(args.epochs),
            "steps_per_epoch": int(args.steps_per_epoch),
            "batch_size": int(args.batch_size),
            "num_layers": int(args.num_layers),
            "last_n_default": int(args.last_n),
            "light_scale": float(args.light_scale),
            "lr": float(args.lr),
            "warmup": int(args.warmup),
            "timing_runs": int(args.timing_runs),
        },
        "output_dir": str(out_dir),
        "created_utc": ts,
    }
    write_json(out_dir / "provenance.json", provenance)

    # ----- P0 -----
    baseline = build_tiny_backbone(args.num_layers).to(device)
    x = torch.randn(1, 3, 32, 32, device=device)
    with torch.no_grad():
        base_out = baseline.eval()(x)
    profile = profile_backbone_ffn(
        baseline,
        x,
        warmup=args.warmup,
        runs=args.timing_runs,
        last_n_default=args.last_n,
    )
    suggested = suggest_candidate_layers(profile, top_k=args.last_n)
    default_s = default_last_n_layers(args.num_layers, args.last_n)
    # Plan: default last-n; P0 may override later. Smoke uses default last-n for train stages.
    candidate_s = default_s
    p0 = {
        "stage": "P0_profile",
        "source": "profile_backbone_ffn + suggest_candidate_layers",
        "default_last_n_layers": default_s,
        "suggested_by_ffn_microbench_ms": suggested,
        "candidate_layers_used_downstream": candidate_s,
        "decision_note": (
            "Downstream P0.5/P1 use default last-n layers; suggested list is decision aid only "
            "(tiny random model microbench is not production layer ranking)."
        ),
        "profile": profile.as_dict(),
        "baseline_feature_map_shape": list(base_out.feature_maps[0].shape),
        "baseline_params": count_params(baseline),
        "baseline_e2e_ms": time_e2e_ms(baseline, x, warmup=args.warmup, runs=args.timing_runs),
    }
    write_json(out_dir / "p0_profile.json", p0)

    # ----- P0.5 Fixed-Light -----
    fixed = copy.deepcopy(baseline)
    replaced_light = apply_fixed_light_ffn(fixed, candidate_s, light_scale=args.light_scale)
    fixed_e2e = time_e2e_ms(fixed, x, warmup=args.warmup, runs=args.timing_runs)
    train_light = train_one_epoch(
        fixed,
        device,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    p05 = {
        "stage": "P0.5_fixed_light",
        "source": "apply_fixed_light_ffn + synthetic train_one_epoch",
        "compared_against": "baseline (original FFN; no separate Fixed-Full module)",
        "replaced_layers": replaced_light,
        "light_scale": args.light_scale,
        "params": count_params(fixed),
        "params_delta_vs_baseline": count_params(fixed) - count_params(baseline),
        "e2e_ms": fixed_e2e,
        "e2e_ms_baseline": p0["baseline_e2e_ms"],
        "e2e_speedup_ratio_baseline_over_light": (
            float(p0["baseline_e2e_ms"]) / fixed_e2e if fixed_e2e > 0 else None
        ),
        "train": train_light,
        "go_no_go_hint": {
            "params_reduced": count_params(fixed) < count_params(baseline),
            "note": (
                "Wall-clock speedup on tiny random models is not conclusive. "
                "Use real detector + target GPU for production Go/No-Go."
            ),
        },
    }
    write_json(out_dir / "p05_fixed_light.json", p05)

    # ----- P1 Dynamic -----
    dynamic = copy.deepcopy(baseline)
    replaced_dyn = apply_dynamic_full_light_ffn(
        dynamic, candidate_s, light_scale=args.light_scale, router_noise_std=0.0
    )
    layers = get_vit_encoder_layers(dynamic)
    for idx in replaced_dyn:
        mlp = layers[idx].mlp
        assert isinstance(mlp, FullLightDynamicFFN)
        mlp.reset_forward_counts()
    dynamic.eval()
    with torch.no_grad():
        _ = dynamic(x)
    sparse_counts = {}
    for idx in replaced_dyn:
        mlp = layers[idx].mlp
        assert isinstance(mlp, FullLightDynamicFFN)
        full_c, light_c = mlp.path_forward_counts()
        sparse_counts[str(idx)] = {
            "full_forwards": full_c,
            "light_forwards": light_c,
            "top1_ok": (full_c + light_c) == 1 and (full_c == 0 or light_c == 0),
        }
    dyn_e2e = time_e2e_ms(dynamic, x, warmup=args.warmup, runs=args.timing_runs)
    train_dyn = train_one_epoch(
        dynamic,
        device,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    p1 = {
        "stage": "P1_dynamic_full_light",
        "source": "apply_dynamic_full_light_ffn + synthetic train_one_epoch",
        "acceptance_frame": (
            "Tradeoff vs baseline/Fixed-Light — not required to beat both on AP and latency"
        ),
        "replaced_layers": replaced_dyn,
        "eval_top1_sparse_counts_bs1": sparse_counts,
        "all_layers_top1_sparse_ok": all(v["top1_ok"] for v in sparse_counts.values()),
        "params": count_params(dynamic),
        "e2e_ms": dyn_e2e,
        "e2e_ms_baseline": p0["baseline_e2e_ms"],
        "e2e_ms_fixed_light": fixed_e2e,
        "train": train_dyn,
    }
    write_json(out_dir / "p1_dynamic.json", p1)

    summary_md = f"""# Full/Light FFN pipeline run

## Result source (must read)

| Field | Value |
|---|---|
| Script | `scripts/run_full_light_ffn_pipeline.py` |
| Plan | `Spec/Plan/backbone-full-light-ffn-plan.md` |
| Code | `src/rfdetr/models/backbone/ffn_routing.py` |
| Model | tiny Windowed DINOv2, **random init**, no hub / no `rf-detr-*.pth` |
| Data | **synthetic** Gaussian tensors only |
| Epochs | **{args.epochs}** (steps/epoch={args.steps_per_epoch}) |
| Device | `{device}` |
| Git | `{provenance["git"].get("branch")}@{provenance["git"].get("commit", "")[:12]}` dirty={provenance["git"].get("dirty")} |
| Output dir | `{out_dir}` |

**Not in this run:** COCO AP, Quality/Latency full grid, CCM, TierPPO, ActionCatalog,
real detector finetune. Those are later PMDETR stages after FFN Go.

## Stages

### P0 profile
- Default candidate layers S = `{candidate_s}`
- Microbench-suggested (informational) = `{suggested}`
- Baseline e2e ≈ **{p0["baseline_e2e_ms"]:.4f} ms**
- Details: `p0_profile.json`

### P0.5 Fixed-Light
- Replaced layers: `{replaced_light}`
- Params: baseline {p0["baseline_params"]} → light {p05["params"]} (Δ {p05["params_delta_vs_baseline"]})
- e2e ≈ **{fixed_e2e:.4f} ms** (vs baseline {p0["baseline_e2e_ms"]:.4f} ms)
- Train final mean loss: **{train_light["final_mean_loss"]:.6f}**
  - loss source: `{train_light["loss_source"]}`
- Details: `p05_fixed_light.json`

### P1 Dynamic Top-1
- Replaced layers: `{replaced_dyn}`
- BS=1 sparse OK: **{p1["all_layers_top1_sparse_ok"]}** → `{sparse_counts}`
- e2e ≈ **{dyn_e2e:.4f} ms**
- Train final mean loss: **{train_dyn["final_mean_loss"]:.6f}**
- Details: `p1_dynamic.json`

## Artifacts in this directory

- `provenance.json` — full provenance block
- `p0_profile.json`
- `p05_fixed_light.json`
- `p1_dynamic.json`
- `summary.md` — this file
"""
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    # Machine-readable rollup
    write_json(
        out_dir / "summary.json",
        {
            "status": "ok" if p1["all_layers_top1_sparse_ok"] else "sparse_check_failed",
            "output_dir": str(out_dir),
            "provenance_file": str(out_dir / "provenance.json"),
            "p0": {"candidate_s": candidate_s, "baseline_e2e_ms": p0["baseline_e2e_ms"]},
            "p05": {
                "params_delta": p05["params_delta_vs_baseline"],
                "e2e_ms": fixed_e2e,
                "final_loss": train_light["final_mean_loss"],
            },
            "p1": {
                "top1_sparse_ok": p1["all_layers_top1_sparse_ok"],
                "e2e_ms": dyn_e2e,
                "final_loss": train_dyn["final_mean_loss"],
            },
        },
    )

    print(f"[pipeline] wrote results to {out_dir}")
    print(f"[pipeline] status={ 'ok' if p1['all_layers_top1_sparse_ok'] else 'FAIL' }")
    return 0 if p1["all_layers_top1_sparse_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
