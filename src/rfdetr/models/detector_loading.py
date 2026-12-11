"""Construct and load the Medium and Nano detectors used by Encoder experiments."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import torch

from rfdetr.config import RFDETRMediumConfig, RFDETRNanoConfig
from rfdetr.models import build_model
from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersBackbone
from rfdetr.models.backbone.encoder_motivation import assert_small_reference
from rfdetr.models.backbone.encoder_pruning import load_stage1_checkpoint


_MODEL_CONFIGS = {"rfdetr_medium": RFDETRMediumConfig, "rfdetr_nano": RFDETRNanoConfig}
SUPPORTED_MODEL_FAMILIES = frozenset(_MODEL_CONFIGS)
SUPPORTED_RESOLUTIONS = frozenset({384, 416, 448, 576})


def pruning_model_family(config: Mapping[str, Any]) -> str:
    """Return validated model family (defaulting to rfdetr_medium for legacy callers)."""
    family = str((config.get("model") or {}).get("family") or "rfdetr_medium")
    if family not in SUPPORTED_MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model.family={family!r}; expected one of {sorted(SUPPORTED_MODEL_FAMILIES)}"
        )
    return family


def _expected_source_resolution(family: str) -> int:
    return 384 if family == "rfdetr_nano" else 576


def validate_supported_resolution(resolution: Any, *, divisor: int = 32) -> int:
    """Validate an encoder input resolution in {384, 416, 448, 576} divisible by patch_size*num_windows."""
    if isinstance(resolution, bool):
        raise ValueError("model.resolution must be an integer in {384, 416, 448, 576}")
    value = int(resolution)
    if value not in SUPPORTED_RESOLUTIONS or value % divisor != 0:
        raise ValueError(
            f"Unsupported model.resolution={value}; expected one of {sorted(SUPPORTED_RESOLUTIONS)} "
            f"divisible by {divisor}"
        )
    return value


def _detector_config(family: str, weights: str | Path, device: torch.device):
    if family not in _MODEL_CONFIGS:
        raise ValueError(f"Unsupported model family: {family!r}")
    return _MODEL_CONFIGS[family](pretrain_weights=str(weights), device=device.type)


def build_detector(family: str, weights: str | Path, device: torch.device):
    """Use the checkpoint path to build the topology without loading DINOv2 weights."""
    from rfdetr.main import populate_args

    args = populate_args(**_detector_config(family, weights, device).model_dump())
    result = build_model(args)
    model = result[0] if isinstance(result, tuple) else result
    return model, args


def load_detector_weights(model: torch.nn.Module, weights: str | Path):
    """Load a plain or model-wrapped state dict and leave key checks to the caller."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, Mapping) and "model" in checkpoint else checkpoint
    return model.load_state_dict(state, strict=False)


def load_detector(weights: Path, device: torch.device, *, family: str = "rfdetr_medium"):
    model, args = build_detector(family, weights, device)
    incompatible = load_detector_weights(model, weights)
    encoder_missing = [key for key in incompatible.missing_keys if key.startswith("backbone.0.encoder.encoder.")]
    encoder_unexpected = [key for key in incompatible.unexpected_keys if key.startswith("backbone.0.encoder.encoder.")]
    if encoder_missing or encoder_unexpected:
        raise RuntimeError(f"Encoder checkpoint mismatch: missing={encoder_missing[:8]}, unexpected={encoder_unexpected[:8]}")
    backbone = model.backbone[0].encoder.encoder
    if not isinstance(backbone, WindowedDinov2WithRegistersBackbone):
        raise TypeError(f"Unexpected Encoder type: {type(backbone).__name__}")
    model.to(device).eval()
    return model, backbone, args, {"missing": incompatible.missing_keys, "unexpected": incompatible.unexpected_keys}


def source_detector_config(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    weights = Path(config["model_checkpoint"]).resolve()
    model_config = _detector_config(pruning_model_family(config), weights, device).model_dump()
    return json.loads(json.dumps(model_config, default=str))


def load_source_detector(
    config: Mapping[str, Any], device: torch.device, resolution: int | None = None,
):
    family = pruning_model_family(config)
    model, backbone, args, incompatible = load_detector(
        Path(config["model_checkpoint"]), device, family=family)
    if incompatible["missing"] or incompatible["unexpected"]:
        raise RuntimeError(
            "Source detector checkpoint is incomplete or incompatible: "
            f"missing={incompatible['missing'][:8]}, unexpected={incompatible['unexpected'][:8]}"
        )
    expected_res = _expected_source_resolution(family)
    if int(args.resolution) != expected_res:
        raise ValueError(f"Loaded {family} source detector resolution must be {expected_res}, got {args.resolution}")
    divisor = int(args.patch_size) * int(args.num_windows)
    raw_res = config["model"]["resolution"] if resolution is None else resolution
    target_resolution = validate_supported_resolution(raw_res, divisor=divisor)
    assert_small_reference(backbone)
    args.resolution = target_resolution
    model.backbone[0].encoder.shape = (target_resolution, target_resolution)
    return model, backbone, args, incompatible


def load_dense_detector(
    config: Mapping[str, Any], checkpoint_path: Path, device: torch.device,
    require_recovery_epochs: int | None = None, loader: Callable = load_stage1_checkpoint,
):
    model, _backbone, args, _incompatible = load_source_detector(config, device)
    model, payload = loader(str(checkpoint_path), model, device,
                            require_recovery_epochs=require_recovery_epochs)
    if Path(payload["source_checkpoint_path"]).resolve() != Path(config["model_checkpoint"]).resolve():
        raise ValueError("Dense checkpoint was built from a different source model checkpoint")
    if payload.get("source_model_config") != source_detector_config(config, device):
        raise ValueError("Dense checkpoint source model config differs from the current RF-DETR source config")
    if payload.get("decoder_layers") is not None:
        args.dec_layers = int(payload["decoder_layers"])
    return model, model.backbone[0].encoder.encoder, args, payload
