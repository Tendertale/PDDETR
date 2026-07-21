# ------------------------------------------------------------------------
# todo:简写该文件的变量名,类名等,并添加注释说明其功能
# ------------------------------------------------------------------------

"""Checkpoint adapters for RLUpdate evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from RLUpdate.src.action_spaces import DEFAULT_DECODER_DEPTH_CANDIDATES, DEFAULT_QUERY_BUDGET_CANDIDATES
from RLUpdate.src.action_spaces import DecoderDepthActionSpace
from RLUpdate.src.LightCCM import build_light_ccm, infer_light_ccm_variant
from RLUpdate.src.agents import IndependentDepthPPOAgent, IndependentRLController
from RLUpdate.src.complexity import CountingComplexityModule
from RLUpdate.src.dpo_scorer import InferenceQuerySelector, QueryDPOScorer
from rfdetr.models import InferenceRLAgent


@dataclass(frozen=True)
class InferenceAgentDims:
    feature_dim: int
    hidden_dim: int
    action_dim: int


def _looks_like_agent_state(payload: dict[str, Any]) -> bool:
    return "actor_layer.weight" in payload and "encoder.0.weight" in payload


def extract_rl_agent_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Extract an RL agent state dict from supported checkpoint payloads."""
    if "rl_agent" in checkpoint:
        state = checkpoint["rl_agent"]
    elif "rl_agent_state_dict" in checkpoint:
        state = checkpoint["rl_agent_state_dict"]
    elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        state = checkpoint["state_dict"]
    elif _looks_like_agent_state(checkpoint):
        state = checkpoint
    else:
        raise ValueError(
            "Checkpoint does not contain a supported RL agent state. "
            "Expected 'rl_agent', 'rl_agent_state_dict', 'state_dict', or a raw InferenceRLAgent state dict."
        )
    if not isinstance(state, dict):
        raise ValueError(f"RL agent state must be a dictionary, got {type(state)!r}")
    tensor_state = {key: value for key, value in state.items() if torch.is_tensor(value)}
    if not _looks_like_agent_state(tensor_state):
        raise ValueError(
            "Only InferenceRLAgent checkpoints are supported by this adapter. "
            "Expected keys including 'actor_layer.weight' and 'encoder.0.weight'."
        )
    return tensor_state


def infer_inference_agent_dims(
    agent_state: dict[str, torch.Tensor],
    detector_feature_dim: int | None = None,
) -> InferenceAgentDims:
    """Infer InferenceRLAgent dimensions from its state dict."""
    required = ("spatial_encoder.0.weight", "encoder.0.weight", "actor_layer.weight")
    missing = [key for key in required if key not in agent_state]
    if missing:
        raise ValueError(f"Could not infer InferenceRLAgent dimensions. Missing keys: {missing}")

    feature_dim = int(agent_state["spatial_encoder.0.weight"].shape[1])
    hidden_dim = int(agent_state["encoder.0.weight"].shape[0])
    action_dim = int(agent_state["actor_layer.weight"].shape[0])

    if detector_feature_dim is not None and feature_dim != int(detector_feature_dim):
        raise ValueError(
            "RL checkpoint feature_dim does not match detector hidden_dim: "
            f"checkpoint={feature_dim}, detector={detector_feature_dim}"
        )
    return InferenceAgentDims(feature_dim=feature_dim, hidden_dim=hidden_dim, action_dim=action_dim)


def build_inference_agent_from_checkpoint(
    checkpoint: dict[str, Any],
    detector_feature_dim: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[InferenceRLAgent, InferenceAgentDims]:
    """Build and load an InferenceRLAgent from a supported checkpoint payload."""
    state = extract_rl_agent_state(checkpoint)
    dims = infer_inference_agent_dims(state, detector_feature_dim=detector_feature_dim)
    agent = InferenceRLAgent(
        feature_dim=dims.feature_dim,
        hidden_dim=dims.hidden_dim,
        action_dim=dims.action_dim,
    )
    agent.load_state_dict(state, strict=True)
    if device is not None:
        agent = agent.to(device)
    agent.eval()
    return agent, dims


def _looks_like_independent_agent_state(payload: dict[str, Any]) -> bool:
    return "actor.weight" in payload and "state_encoder.encoder.0.weight" in payload


def _extract_independent_state(checkpoint: dict[str, Any], names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    for name in names:
        if name in checkpoint and isinstance(checkpoint[name], dict):
            state = checkpoint[name]
            break
    else:
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state = checkpoint["state_dict"]
        elif _looks_like_independent_agent_state(checkpoint):
            state = checkpoint
        else:
            raise ValueError(f"Checkpoint does not contain a supported independent PPO state. Expected one of {names}.")
    tensor_state = {key: value for key, value in state.items() if torch.is_tensor(value)}
    if not _looks_like_independent_agent_state(tensor_state):
        raise ValueError(
            "Independent PPO checkpoint state must include 'actor.weight' and "
            "'state_encoder.encoder.0.weight'."
        )
    return tensor_state


def _infer_complexity_feature_dim_from_state(state: dict[str, torch.Tensor]) -> int:
    """Infer CCM embedding dim that is concatenated into StateEncoder input."""
    aux_weight = state.get("complexity_module.aux_head.weight")
    if aux_weight is not None:
        return int(aux_weight.shape[1])
    for key in (
        "complexity_module.mlp.2.weight",
        "complexity_module.regressor.weight",
        "complexity_module.regressor.2.weight",
        "complexity_module.classifier.weight",
    ):
        weight = state.get(key)
        if weight is not None:
            return int(weight.shape[0])
    return 0


def _infer_independent_dims(state: dict[str, torch.Tensor], detector_feature_dim: int | None = None) -> dict[str, int]:
    required = ("state_encoder.encoder.0.weight", "actor.weight")
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError(f"Could not infer independent PPO dimensions. Missing keys: {missing}")
    use_state_spatial_encoder = "state_encoder.spatial_encoder.0.weight" in state
    if use_state_spatial_encoder:
        feature_dim = int(state["state_encoder.spatial_encoder.0.weight"].shape[1])
    else:
        fused_dim = int(state["state_encoder.encoder.0.weight"].shape[1])
        complexity_feature_dim = _infer_complexity_feature_dim_from_state(state)
        if detector_feature_dim is not None:
            feature_dim = int(detector_feature_dim)
            expected_fused_dim = feature_dim * 2 + complexity_feature_dim
            if fused_dim != expected_fused_dim:
                raise ValueError(
                    "Independent PPO checkpoint fused state dim does not match detector/CCM dims: "
                    f"fused={fused_dim}, expected={expected_fused_dim}"
                )
        else:
            base_dim = fused_dim - complexity_feature_dim
            if base_dim <= 0 or base_dim % 2 != 0:
                raise ValueError(
                    "Could not infer feature_dim from no-spatial StateEncoder checkpoint: "
                    f"fused={fused_dim}, complexity={complexity_feature_dim}"
                )
            feature_dim = base_dim // 2
    hidden_dim = int(state["actor.weight"].shape[1])
    action_dim = int(state["actor.weight"].shape[0])
    if detector_feature_dim is not None and feature_dim != int(detector_feature_dim):
        raise ValueError(
            "Independent PPO checkpoint feature_dim does not match detector hidden_dim: "
            f"checkpoint={feature_dim}, detector={detector_feature_dim}"
    )
    return {
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "action_dim": action_dim,
        "use_state_spatial_encoder": use_state_spatial_encoder,
    }


def _build_independent_depth_agent_from_state(
    checkpoint: dict[str, Any],
    *,
    detector_feature_dim: int | None = None,
) -> tuple[IndependentDepthPPOAgent, dict[str, int]]:
    depth_state = _extract_independent_state(checkpoint, ("depth_agent", "depth_agent_state_dict", "rl_depth_agent"))
    depth_dims = _infer_independent_dims(depth_state, detector_feature_dim=detector_feature_dim)
    depth_candidates = _candidate_values(
        checkpoint,
        ("depth_candidates", "decoder_depth_candidates", "action_values"),
        DEFAULT_DECODER_DEPTH_CANDIDATES,
        depth_dims["action_dim"],
    )
    depth_complexity_module = _build_complexity_module_from_state(
        checkpoint,
        depth_state,
        expected_in_channels=depth_dims["feature_dim"],
    )
    depth_agent = IndependentDepthPPOAgent(
        feature_dim=depth_dims["feature_dim"],
        hidden_dim=depth_dims["hidden_dim"],
        action_space=DecoderDepthActionSpace(dec_layers=max(depth_candidates), candidates=depth_candidates),
        complexity_module=depth_complexity_module,
        complexity_input_source=str(checkpoint.get("complexity_input_source", "flatten_token")).strip().lower(),
        use_state_spatial_encoder=bool(depth_dims["use_state_spatial_encoder"]),
    )
    # CCM v1 → v2 key migration: classifier → regressor
    if "complexity_module.classifier.weight" in depth_state and "complexity_module.regressor.weight" not in depth_state:
        depth_state = dict(depth_state)
        depth_state["complexity_module.regressor.weight"] = depth_state.pop("complexity_module.classifier.weight")
        depth_state["complexity_module.regressor.bias"] = depth_state.pop("complexity_module.classifier.bias")
    _load_depth_agent_state(depth_agent, depth_state)
    return depth_agent, {
        "feature_dim": depth_dims["feature_dim"],
        "hidden_dim": depth_dims["hidden_dim"],
        "depth_action_dim": depth_dims["action_dim"],
        "use_state_spatial_encoder": depth_dims["use_state_spatial_encoder"],
    }


def _looks_like_query_scorer_state(payload: dict[str, Any]) -> bool:
    return "feature_encoder.0.weight" in payload and "budget_embedding.weight" in payload and "scorer.0.weight" in payload


def _extract_query_scorer_state(checkpoint: dict[str, Any], names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    for name in names:
        if name in checkpoint and isinstance(checkpoint[name], dict):
            state = checkpoint[name]
            break
    else:
        if _looks_like_query_scorer_state(checkpoint):
            state = checkpoint
        else:
            raise ValueError(f"Checkpoint does not contain a supported QueryDPOScorer state. Expected one of {names}.")
    tensor_state = {key: value for key, value in state.items() if torch.is_tensor(value)}
    if not _looks_like_query_scorer_state(tensor_state):
        raise ValueError(
            "QueryDPOScorer checkpoint state must include 'feature_encoder.0.weight', "
            "'budget_embedding.weight', and 'scorer.0.weight'."
        )
    return tensor_state


def _infer_query_scorer_dims(
    state: dict[str, torch.Tensor],
    detector_feature_dim: int | None = None,
) -> dict[str, int]:
    required = ("feature_encoder.0.weight", "budget_embedding.weight", "scorer.0.weight")
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError(f"Could not infer QueryDPOScorer dimensions. Missing keys: {missing}")
    feature_dim = int(state["feature_encoder.0.weight"].shape[1])
    hidden_dim = int(state["feature_encoder.0.weight"].shape[0])
    num_budget_candidates = int(state["budget_embedding.weight"].shape[0])
    budget_embedding_dim = int(state["budget_embedding.weight"].shape[1])
    scorer_input_dim = int(state["scorer.0.weight"].shape[1])
    if scorer_input_dim != hidden_dim + budget_embedding_dim:
        raise ValueError(
            "QueryDPOScorer scorer input dim does not match feature encoder + budget embedding dims: "
            f"scorer={scorer_input_dim}, encoder={hidden_dim}, budget={budget_embedding_dim}"
        )
    if detector_feature_dim is not None and feature_dim != int(detector_feature_dim):
        raise ValueError(
            "QueryDPOScorer feature_dim does not match detector hidden_dim: "
            f"checkpoint={feature_dim}, detector={detector_feature_dim}"
        )
    return {
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "num_budget_candidates": num_budget_candidates,
        "budget_embedding_dim": budget_embedding_dim,
    }


def _build_complexity_module_from_state(
    checkpoint: dict[str, Any],
    state: dict[str, torch.Tensor],
    *,
    expected_in_channels: int,
) -> torch.nn.Module | None:
    variant = str(checkpoint.get("ccm_variant", "")).strip().lower()
    inferred_variant = infer_light_ccm_variant(state)
    if inferred_variant is not None:
        variant = inferred_variant
    if variant in {"token_pool", "light_conv", "slim_dilated"}:
        if variant == "token_pool":
            mlp_weight = state["complexity_module.mlp.0.weight"]
            in_channels = int(mlp_weight.shape[1])
            hidden_channels = int(mlp_weight.shape[0])
            embedding_dim = int(state["complexity_module.mlp.2.weight"].shape[0])
        elif variant == "light_conv":
            conv_weight = state["complexity_module.conv.weight"]
            in_channels = int(conv_weight.shape[1])
            hidden_channels = int(conv_weight.shape[0])
            final_linear_weight = state["complexity_module.regressor.2.weight"]
            embedding_dim = int(final_linear_weight.shape[0])
        else:
            proj_weight = state["complexity_module.proj.weight"]
            in_channels = int(proj_weight.shape[1])
            hidden_channels = int(proj_weight.shape[0])
            embedding_dim = int(state["complexity_module.regressor.weight"].shape[0])
        if in_channels != int(expected_in_channels):
            raise ValueError(
                "Complexity module input channels do not match detector feature dim: "
                f"module={in_channels}, detector={expected_in_channels}"
            )
        return build_light_ccm(
            variant,
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_buckets=int(checkpoint.get("complexity_num_buckets", embedding_dim)),
            embedding_dim=embedding_dim,
        )
    if "complexity_module.proj.weight" not in state:
        return None
    proj_weight = state["complexity_module.proj.weight"]
    in_channels = int(proj_weight.shape[1])
    hidden_channels = int(proj_weight.shape[0])

    # CCM v2: regressor, CCM v1: classifier
    if "complexity_module.regressor.weight" in state:
        regressor_weight = state["complexity_module.regressor.weight"]
        embedding_dim = int(regressor_weight.shape[0])
        if in_channels != int(expected_in_channels):
            raise ValueError(
                "Complexity module input channels do not match detector feature dim: "
                f"module={in_channels}, detector={expected_in_channels}"
            )
        return CountingComplexityModule(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim,
        )
    elif "complexity_module.classifier.weight" in state:
        classifier_weight = state["complexity_module.classifier.weight"]
        num_buckets = int(classifier_weight.shape[0])
        if in_channels != int(expected_in_channels):
            raise ValueError(
                "Complexity module input channels do not match detector feature dim: "
                f"module={in_channels}, detector={expected_in_channels}"
            )
        return CountingComplexityModule(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_buckets=num_buckets,
            embedding_dim=num_buckets,
        )
    else:
        raise ValueError(
            "Complexity module state is incomplete: missing complexity_module.regressor.weight"
            " (v2) or complexity_module.classifier.weight (v1)"
        )


_OPTIONAL_DEPTH_MIGRATION_KEYS = frozenset({
    "complexity_module.complexity_head.weight",
    "complexity_module.complexity_head.bias",
})


def _load_depth_agent_state(depth_agent: IndependentDepthPPOAgent, depth_state: dict[str, torch.Tensor]) -> None:
    """Load depth PPO state while allowing explicitly new initialized heads.

    2026-05-20: Stage A checkpoints from before the GT complexity regressor do
    not contain complexity_head.*. Keep those new parameters initialized, but
    still fail closed for every other missing or unexpected key.
    """
    result = depth_agent.load_state_dict(depth_state, strict=False)
    hard_missing = [key for key in result.missing_keys if key not in _OPTIONAL_DEPTH_MIGRATION_KEYS]
    if hard_missing or result.unexpected_keys:
        messages = []
        if hard_missing:
            messages.append(f"Missing key(s) in depth checkpoint: {hard_missing}")
        if result.unexpected_keys:
            messages.append(f"Unexpected key(s) in depth checkpoint: {result.unexpected_keys}")
        raise RuntimeError("; ".join(messages))


def _candidate_values(checkpoint: dict[str, Any], keys: tuple[str, ...], defaults: tuple[int, ...], action_dim: int) -> tuple[int, ...]:
    for key in keys:
        if key in checkpoint:
            values = tuple(int(value) for value in checkpoint[key])
            if len(values) != action_dim:
                raise ValueError(f"{key} length {len(values)} does not match checkpoint action_dim {action_dim}")
            return values
    if action_dim > len(defaults):
        raise ValueError(f"Cannot infer {action_dim} action candidates from defaults {defaults}")
    return tuple(defaults[:action_dim])


def _load_checkpoint(path) -> dict[str, Any]:
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"RL checkpoint must be a dictionary, got {type(checkpoint)!r}")
    return checkpoint


def build_independent_depth_agent_from_checkpoint(
    checkpoint_path,
    *,
    detector_feature_dim: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[IndependentDepthPPOAgent, dict[str, int]]:
    """Build and load an independent depth PPO agent from a checkpoint file."""
    checkpoint = _load_checkpoint(checkpoint_path)
    depth_agent, dims = _build_independent_depth_agent_from_state(
        checkpoint,
        detector_feature_dim=detector_feature_dim,
    )
    if device is not None:
        depth_agent = depth_agent.to(device)
    return depth_agent, dims


def _build_query_scorer_from_state(
    checkpoint: dict[str, Any],
    *,
    detector_feature_dim: int | None = None,
) -> tuple[QueryDPOScorer, dict[str, int], tuple[int, ...]]:
    query_state = _extract_query_scorer_state(checkpoint, ("query_scorer", "query_scorer_state_dict", "rl_query_scorer"))
    query_dims = _infer_query_scorer_dims(query_state, detector_feature_dim=detector_feature_dim)
    query_candidates = _candidate_values(
        checkpoint,
        ("query_candidates", "query_budget_candidates", "action_values"),
        DEFAULT_QUERY_BUDGET_CANDIDATES,
        query_dims["num_budget_candidates"],
    )
    query_scorer = QueryDPOScorer(
        feature_dim=query_dims["feature_dim"],
        hidden_dim=query_dims["hidden_dim"],
        num_budget_candidates=query_dims["num_budget_candidates"],
        budget_embedding_dim=query_dims["budget_embedding_dim"],
    )
    query_scorer.load_state_dict(query_state, strict=True)
    return query_scorer, query_dims, query_candidates


def build_stagec_controller_from_checkpoint(
    checkpoint: dict[str, Any],
    *,
    detector_feature_dim: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[IndependentRLController, dict[str, int]]:
    """从 Stage C 联合 checkpoint 构造 depth + query scorer 推理控制器。"""
    depth_agent, depth_dims = _build_independent_depth_agent_from_state(
        checkpoint,
        detector_feature_dim=detector_feature_dim,
    )
    query_scorer, query_dims, query_candidates = _build_query_scorer_from_state(
        checkpoint,
        detector_feature_dim=depth_dims["feature_dim"],
    )
    controller = IndependentRLController(
        depth_agent=depth_agent,
        query_agent=InferenceQuerySelector(query_scorer=query_scorer, query_candidates=query_candidates),
    )
    if device is not None:
        controller = controller.to(device)
    controller.eval()
    return controller, {
        "feature_dim": depth_dims["feature_dim"],
        "hidden_dim": depth_dims["hidden_dim"],
        "depth_action_dim": depth_dims["depth_action_dim"],
        "query_action_dim": query_dims["num_budget_candidates"],
    }


def build_independent_controller_from_checkpoints(
    *,
    depth_checkpoint_path=None,
    query_checkpoint_path=None,
    combined_checkpoint_path=None,
    detector_feature_dim: int | None = None,
    device: torch.device | str | None = None,
    fixed_query_budget: int | None = None,
) -> tuple[IndependentRLController, dict[str, int]]:
    """Build an independent depth/query PPO controller from one or two checkpoints.

    2026-05-07: depth-only 恢复路径不再从 checkpoint 重建隐式 query budget 映射，
    避免 controller 在未显式启用 query PPO 时继续产出 num_queries。
    """
    if combined_checkpoint_path is None and depth_checkpoint_path is None:
        raise ValueError("At least one independent PPO checkpoint path is required")

    combined_checkpoint = _load_checkpoint(combined_checkpoint_path) if combined_checkpoint_path is not None else None
    depth_checkpoint = combined_checkpoint if depth_checkpoint_path is None else _load_checkpoint(depth_checkpoint_path)

    depth_agent = None
    complexity_query_budgets: tuple[int, ...] | None = None
    dims: dict[str, int] = {}
    for source in (combined_checkpoint, depth_checkpoint):
        if source is not None and "complexity_query_budgets" in source:
            complexity_query_budgets = tuple(int(value) for value in source["complexity_query_budgets"])
            break
    if depth_checkpoint is not None:
        effective_depth_checkpoint_path = depth_checkpoint_path if depth_checkpoint_path is not None else combined_checkpoint_path
        depth_agent, depth_dims = build_independent_depth_agent_from_checkpoint(
            effective_depth_checkpoint_path,
            detector_feature_dim=detector_feature_dim,
        )
        dims.update(depth_dims)

    if query_checkpoint_path is not None:
        raise ValueError(
            "Independent query PPO checkpoints are no longer supported. "
            "Use --joint-checkpoint with a Stage C mix_latest.pth / mix_best.pth instead."
        )

    controller = IndependentRLController(
        depth_agent=depth_agent,
        query_agent=None,
        complexity_query_budgets=complexity_query_budgets,
        fixed_query_budget=fixed_query_budget,
    )
    if device is not None:
        controller = controller.to(device)
    controller.eval()
    return controller, dims
