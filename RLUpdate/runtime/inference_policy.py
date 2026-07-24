"""从 RouterArtifact 重建不含训练状态的可部署四 tier 策略。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from RLUpdate.policy.ccm_factory import build_existing_ccm
from RLUpdate.policy.router import TierInferencePolicy, TierRouter


def _required_int(config: Mapping[str, object], field: str) -> int:
    value = config.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"RouterArtifact ccm_config.{field} must be a positive integer")
    return value


def build_inference_policy(router_artifact: Mapping[str, Any]) -> TierInferencePolicy:
    """只恢复 Router/CCM 参数；Critic、优化器和 PPO 状态刻意不参与推理。"""

    raw_config = router_artifact.get("ccm_config")
    if not isinstance(raw_config, Mapping):
        raise ValueError("RouterArtifact must provide a ccm_config mapping")
    feature_dim = _required_int(raw_config, "feature_dim")
    hidden_dim = _required_int(raw_config, "router_hidden_dim")
    variant = raw_config.get("variant")
    use_ccm = raw_config.get("use_ccm")
    input_source = raw_config.get("complexity_input_source")
    spatial = raw_config.get("use_state_spatial_encoder")
    hidden_channels = raw_config.get("hidden_channels")
    threshold = raw_config.get("complexity_bypass_threshold")
    if not isinstance(variant, str) or not isinstance(use_ccm, bool):
        raise ValueError("RouterArtifact has invalid CCM variant or use_ccm")
    if not isinstance(input_source, str) or not isinstance(spatial, bool):
        raise ValueError("RouterArtifact has invalid router input configuration")
    if hidden_channels is not None and (isinstance(hidden_channels, bool) or not isinstance(hidden_channels, int)):
        raise ValueError("RouterArtifact ccm_config.hidden_channels must be an integer or null")
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))):
        raise ValueError("RouterArtifact ccm_config.complexity_bypass_threshold must be numeric or null")
    router = TierRouter(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        complexity_module=build_existing_ccm(
            feature_dim=feature_dim,
            variant=variant,
            hidden_channels=hidden_channels,
            use_ccm=use_ccm,
        ),
        complexity_bypass_threshold=float(threshold) if threshold is not None else None,
        complexity_input_source=input_source,
        use_state_spatial_encoder=spatial,
    )
    state = router_artifact.get("router_state")
    if not isinstance(state, Mapping):
        raise ValueError("RouterArtifact router_state must be a state dictionary")
    router.load_state_dict(dict(state), strict=True)
    return TierInferencePolicy(router).float().eval()


__all__ = ["build_inference_policy"]
