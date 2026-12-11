"""Load trained Dynamic Backbone and CCM artifacts with identity checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from RLUpdate.catalog.provenance import sha256_file
from rfdetr.models.backbone.encoder_pruning import (
    compressed_encoder_stage,
    restore_compressed_encoder_checkpoint,
)
from rfdetr.models.backbone.ffn_routing import (
    FullLightDynamicFFN,
    apply_dynamic_full_light_ffn,
    get_vit_encoder_layers,
)


DYNAMIC_BACKBONE_ARTIFACT_TYPE = "dynamic_full_light_backbone_modules"
COMPRESSED_BACKBONE_ARTIFACT_TYPE = "compressed_encoder_checkpoint"
CCM_ARTIFACT_TYPE = "ccm_pretrained_on_dynamic_backbone"


@dataclass(frozen=True)
class DynamicBackboneLoadReport:
    artifact_path: Path
    artifact_sha256: str
    base_detector_sha256: str
    model_size: str
    layer_indices: tuple[int, ...]
    light_scale: float
    artifact_type: str = DYNAMIC_BACKBONE_ARTIFACT_TYPE
    stage: str | None = None


@dataclass(frozen=True)
class CcmLoadReport:
    artifact_path: Path
    artifact_sha256: str
    base_detector_sha256: str
    model_size: str
    ccm_variant: str
    epoch: int
    backbone_modules_path: Path
    backbone_modules_sha256: str


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def unwrap_detector(wrapper: Any) -> nn.Module:
    """Return the RF-DETR detector from either a wrapper or a detector."""
    if isinstance(wrapper, nn.Module) and hasattr(wrapper, "backbone"):
        return wrapper
    detector = getattr(getattr(wrapper, "model", wrapper), "model", None)
    if not isinstance(detector, nn.Module):
        raise ValueError("RF-DETR wrapper does not expose model.model")
    return detector


def detector_backbone_root(wrapper: Any) -> nn.Module:
    detector = unwrap_detector(wrapper)
    backbone = getattr(detector, "backbone", None)
    if backbone is None:
        raise ValueError("detector has no backbone")
    try:
        root = backbone[0]
    except (TypeError, IndexError, KeyError) as error:
        raise ValueError("detector backbone does not expose backbone[0]") from error
    if not isinstance(root, nn.Module):
        raise ValueError("detector backbone[0] is not a torch module")
    return root


def detector_identity_path(
    base_detector_pth: str | Path,
    backbone_modules_pth: str | Path | None,
) -> Path:
    """Use the trained Backbone artifact as identity when it is present.

    That artifact embeds the original detector hash, so one hash identifies
    both the immutable base detector and the trained Dynamic FFN state.
    """
    selected = backbone_modules_pth if backbone_modules_pth is not None else base_detector_pth
    return Path(selected).expanduser().resolve()


def load_dynamic_backbone_modules(
    wrapper: Any,
    artifact_path: str | Path,
    *,
    base_detector_pth: str | Path,
    expected_model_size: str | None = None,
) -> DynamicBackboneLoadReport:
    """Construct Dynamic Full/Light FFNs and strictly load every selected layer."""
    artifact = Path(artifact_path).expanduser().resolve()
    base_detector = Path(base_detector_pth).expanduser().resolve()
    payload = _require_mapping(
        torch.load(artifact, map_location="cpu", weights_only=False),
        "Dynamic Backbone artifact",
    )
    stage = compressed_encoder_stage(payload)
    if stage is not None:
        # 压缩 Encoder 检查点是 base_detector_pth 之上的整个 backbone 状态。
        recorded_source = Path(str(payload.get("source_checkpoint_path", ""))).expanduser()
        actual_base_hash = sha256_file(base_detector)
        if recorded_source.exists():
            if sha256_file(recorded_source.resolve()) != actual_base_hash:
                raise ValueError("compressed Encoder checkpoint references a different base detector")
        elif recorded_source.name != base_detector.name:
            raise ValueError("compressed Encoder source_checkpoint_path does not match base_detector_pth")
        model_size = str(payload.get("model_size", "")).strip().lower()
        if (expected_model_size is not None and model_size
                and model_size != expected_model_size.strip().lower()):
            raise ValueError(
                f"compressed Encoder model_size mismatch: {model_size!r} != {expected_model_size!r}"
            )
        detector = unwrap_detector(wrapper)
        restore_compressed_encoder_checkpoint(payload, detector, next(detector.parameters()).device)
        return DynamicBackboneLoadReport(
            artifact_path=artifact,
            artifact_sha256=sha256_file(artifact),
            base_detector_sha256=actual_base_hash,
            model_size=model_size or str(expected_model_size or ""),
            layer_indices=(),
            light_scale=1.0,
            artifact_type=COMPRESSED_BACKBONE_ARTIFACT_TYPE,
            stage=stage,
        )
    if payload.get("artifact_type") != DYNAMIC_BACKBONE_ARTIFACT_TYPE:
        raise ValueError(
            f"Dynamic Backbone artifact_type must be {DYNAMIC_BACKBONE_ARTIFACT_TYPE!r}"
        )
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("unsupported Dynamic Backbone artifact schema_version")

    model_size = str(payload.get("model_size", "")).strip().lower()
    if expected_model_size is not None and model_size != expected_model_size.strip().lower():
        raise ValueError(
            f"Dynamic Backbone model_size mismatch: {model_size!r} != {expected_model_size!r}"
        )
    expected_base_hash = str(payload.get("base_detector_sha256", ""))
    actual_base_hash = sha256_file(base_detector)
    if actual_base_hash != expected_base_hash:
        raise ValueError("base detector hash does not match Dynamic Backbone artifact")

    raw_indices = payload.get("layer_indices")
    if not isinstance(raw_indices, (list, tuple)) or not raw_indices:
        raise ValueError("Dynamic Backbone layer_indices must be a nonempty list")
    layer_indices = tuple(int(index) for index in raw_indices)
    if len(set(layer_indices)) != len(layer_indices):
        raise ValueError("Dynamic Backbone layer_indices contains duplicates")
    light_scale = float(payload.get("light_scale", 0.0))
    if not 0.0 < light_scale < 1.0:
        raise ValueError("Dynamic Backbone light_scale must be in (0, 1)")

    root = detector_backbone_root(wrapper)
    replaced = tuple(
        apply_dynamic_full_light_ffn(
            root,
            layer_indices,
            light_scale=light_scale,
            router_noise_std=0.0,
            copy_full_weights=True,
        )
    )
    if replaced != layer_indices:
        raise RuntimeError(
            f"Dynamic Backbone replacement mismatch: expected {layer_indices}, got {replaced}"
        )
    module_states = _require_mapping(payload.get("modules"), "Dynamic Backbone modules")
    layers = get_vit_encoder_layers(root)
    if set(module_states) != {str(index) for index in layer_indices}:
        raise ValueError("Dynamic Backbone modules do not exactly match layer_indices")
    for index in layer_indices:
        module = layers[index].mlp
        if not isinstance(module, FullLightDynamicFFN):
            raise TypeError(f"layer {index} is not FullLightDynamicFFN after replacement")
        state = _require_mapping(module_states[str(index)], f"Dynamic Backbone layer {index}")
        module.load_state_dict(state, strict=True)

    return DynamicBackboneLoadReport(
        artifact_path=artifact,
        artifact_sha256=sha256_file(artifact),
        base_detector_sha256=actual_base_hash,
        model_size=model_size,
        layer_indices=layer_indices,
        light_scale=light_scale,
    )


def load_pretrained_ccm(
    ccm: nn.Module,
    artifact_path: str | Path,
    *,
    base_detector_pth: str | Path,
    backbone_modules_pth: str | Path,
    expected_model_size: str | None = None,
    expected_variant: str | None = None,
    expected_input_source: str | None = None,
    expected_hidden_channels: int | None = None,
) -> CcmLoadReport:
    """Strictly load CCM state and verify its detector/Backbone provenance."""
    artifact = Path(artifact_path).expanduser().resolve()
    base_detector = Path(base_detector_pth).expanduser().resolve()
    backbone_modules = Path(backbone_modules_pth).expanduser().resolve()
    payload = _require_mapping(
        torch.load(artifact, map_location="cpu", weights_only=False),
        "CCM artifact",
    )
    if payload.get("artifact_type") != CCM_ARTIFACT_TYPE:
        raise ValueError(f"CCM artifact_type must be {CCM_ARTIFACT_TYPE!r}")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("unsupported CCM artifact schema_version")

    model_size = str(payload.get("model_size", "")).strip().lower()
    if expected_model_size is not None and model_size != expected_model_size.strip().lower():
        raise ValueError(f"CCM model_size mismatch: {model_size!r} != {expected_model_size!r}")
    variant = str(payload.get("ccm_variant", "")).strip().lower()
    if expected_variant is not None and variant != expected_variant.strip().lower():
        raise ValueError(f"CCM variant mismatch: {variant!r} != {expected_variant!r}")

    if expected_input_source is not None:
        recorded_source = str(payload.get("complexity_input_source", "")).strip().lower()
        if recorded_source != expected_input_source.strip().lower():
            raise ValueError(
                f"CCM complexity_input_source mismatch: {recorded_source!r} != {expected_input_source!r}"
            )
    if expected_hidden_channels is not None:
        recorded_channels = payload.get("ccm_hidden_channels")
        if recorded_channels is None or int(recorded_channels) != int(expected_hidden_channels):
            raise ValueError(
                f"CCM ccm_hidden_channels mismatch: {recorded_channels!r} != {expected_hidden_channels!r}"
            )

    actual_base_hash = sha256_file(base_detector)
    if str(payload.get("base_detector_sha256", "")) != actual_base_hash:
        raise ValueError("base detector hash does not match CCM artifact")
    recorded_backbone_path = Path(str(payload.get("backbone_modules_path", ""))).expanduser()
    actual_backbone_hash = sha256_file(backbone_modules)
    if recorded_backbone_path.exists():
        recorded_backbone_hash = sha256_file(recorded_backbone_path.resolve())
        if recorded_backbone_hash != actual_backbone_hash:
            raise ValueError("CCM artifact references a different Dynamic Backbone artifact")
    elif recorded_backbone_path.name != backbone_modules.name:
        raise ValueError("CCM artifact backbone_modules_path does not match the selected artifact")

    state = _require_mapping(payload.get("complexity_module"), "CCM complexity_module")
    ccm.load_state_dict(state, strict=True)
    return CcmLoadReport(
        artifact_path=artifact,
        artifact_sha256=sha256_file(artifact),
        base_detector_sha256=actual_base_hash,
        model_size=model_size,
        ccm_variant=variant,
        epoch=int(payload.get("epoch", -1)),
        backbone_modules_path=backbone_modules,
        backbone_modules_sha256=actual_backbone_hash,
    )


__all__ = [
    "CCM_ARTIFACT_TYPE",
    "COMPRESSED_BACKBONE_ARTIFACT_TYPE",
    "DYNAMIC_BACKBONE_ARTIFACT_TYPE",
    "CcmLoadReport",
    "DynamicBackboneLoadReport",
    "detector_backbone_root",
    "detector_identity_path",
    "load_dynamic_backbone_modules",
    "load_pretrained_ccm",
    "unwrap_detector",
]
