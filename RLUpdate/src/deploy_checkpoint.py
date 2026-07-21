from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from RLUpdate.src.LightCCM import build_light_ccm
from RLUpdate.src.deploy_depth_controller import DeployDepthController, DeployDepthPolicy


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _infer_light_ccm_meta(light_ccm_state: dict[str, torch.Tensor]) -> dict[str, int | str]:
    if "conv.weight" in light_ccm_state:
        variant = "light_conv"
        conv_weight = light_ccm_state["conv.weight"]
        in_channels = int(conv_weight.shape[1])
        hidden_channels = int(conv_weight.shape[0])
        embedding_dim = int(light_ccm_state["regressor.2.weight"].shape[0])
        num_buckets = embedding_dim
    elif "mlp.0.weight" in light_ccm_state:
        variant = "token_pool"
        mlp_weight = light_ccm_state["mlp.0.weight"]
        in_channels = int(mlp_weight.shape[1])
        hidden_channels = int(mlp_weight.shape[0])
        embedding_dim = int(light_ccm_state["mlp.2.weight"].shape[0])
        num_buckets = embedding_dim
    elif "proj.weight" in light_ccm_state and "counter.0.weight" in light_ccm_state:
        variant = "slim_dilated"
        proj_weight = light_ccm_state["proj.weight"]
        in_channels = int(proj_weight.shape[1])
        hidden_channels = int(proj_weight.shape[0])
        embedding_dim = int(light_ccm_state["regressor.weight"].shape[0])
        num_buckets = embedding_dim
    else:
        raise ValueError("Unsupported light_ccm_state payload; cannot infer LightCCM metadata.")
    return {
        "variant": variant,
        "in_channels": in_channels,
        "hidden_channels": hidden_channels,
        "embedding_dim": embedding_dim,
        "num_buckets": num_buckets,
    }


def build_deploy_depth_checkpoint_payload(
    *,
    model_size: str,
    ccm_variant: str,
    depth_candidates: tuple[int, ...],
    light_ccm_state: dict[str, torch.Tensor],
    controller_state: dict[str, torch.Tensor],
    margin_threshold: float,
    safe_fallback: str = "deeper_of_top2",
    fixed_query_budget: int | None = None,
    complexity_input_source: str = "flatten_token",
) -> dict[str, Any]:
    if "head.0.weight" not in controller_state:
        raise ValueError("controller_state must include head.0.weight")
    hidden_dim = int(controller_state["head.0.weight"].shape[0])
    return {
        "mode": "deploy_depth_controller",
        "model_size": str(model_size),
        "ccm_variant": str(ccm_variant),
        "depth_candidates": [int(value) for value in depth_candidates],
        "light_ccm_state": dict(light_ccm_state),
        "controller_state": dict(controller_state),
        "controller_hidden_dim": hidden_dim,
        "margin_threshold": float(margin_threshold),
        "safe_fallback": str(safe_fallback),
        "fixed_query_budget": int(fixed_query_budget) if fixed_query_budget is not None else None,
        "complexity_input_source": str(complexity_input_source).strip().lower(),
    }


def load_deploy_depth_controller_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    path = _resolve_path(checkpoint_path)
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Deploy checkpoint must be a dictionary, got {type(checkpoint)!r}")
    light_ccm_state = checkpoint.get("light_ccm_state")
    controller_state = checkpoint.get("controller_state")
    if not isinstance(light_ccm_state, dict) or not isinstance(controller_state, dict):
        raise ValueError("Deploy checkpoint must contain 'light_ccm_state' and 'controller_state'.")

    meta = _infer_light_ccm_meta(light_ccm_state)
    complexity_module = build_light_ccm(
        str(checkpoint.get("ccm_variant", meta["variant"])),
        in_channels=int(meta["in_channels"]),
        hidden_channels=int(meta["hidden_channels"]),
        num_buckets=int(checkpoint.get("complexity_num_buckets", meta["num_buckets"])),
        embedding_dim=int(meta["embedding_dim"]),
    )
    complexity_module.load_state_dict(light_ccm_state, strict=True)

    controller = DeployDepthController(
        embedding_dim=int(meta["embedding_dim"]),
        hidden_dim=int(checkpoint.get("controller_hidden_dim", controller_state["head.0.weight"].shape[0])),
        depth_candidates=tuple(int(value) for value in checkpoint["depth_candidates"]),
        margin_threshold=float(checkpoint.get("margin_threshold", 0.08)),
        safe_fallback=str(checkpoint.get("safe_fallback", "deeper_of_top2")),
    )
    controller.load_state_dict(controller_state, strict=True)

    policy = DeployDepthPolicy(
        complexity_module=complexity_module,
        controller=controller,
        fixed_query_budget=checkpoint.get("fixed_query_budget"),
        complexity_input_source=str(checkpoint.get("complexity_input_source", "flatten_token")).strip().lower(),
    )
    policy = policy.to(device)
    policy.eval()
    return policy, {
        "mode": str(checkpoint.get("mode", "deploy_depth_controller")),
        "model_size": checkpoint.get("model_size"),
        "ccm_variant": checkpoint.get("ccm_variant", meta["variant"]),
        "depth_candidates": [int(value) for value in checkpoint["depth_candidates"]],
        "embedding_dim": int(meta["embedding_dim"]),
        "controller_hidden_dim": int(controller.hidden_dim),
        "margin_threshold": float(controller.margin_threshold),
        "safe_fallback": str(controller.safe_fallback),
        "fixed_query_budget": checkpoint.get("fixed_query_budget"),
        "complexity_input_source": str(checkpoint.get("complexity_input_source", "flatten_token")).strip().lower(),
        "checkpoint_path": str(path),
    }
