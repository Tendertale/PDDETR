# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""Model metadata helpers for RLUpdate entrypoints."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Literal

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfdetr.config import RFDETRBaseConfig
    from rfdetr.detr import RFDETR

ModelSize = Literal["base", "nano", "small", "medium", "large"]


@dataclass(frozen=True)
class RLUpdateModelSpec:
    model_size: ModelSize
    wrapper_module: str
    wrapper_name: str
    config_module: str
    config_name: str
    default_detector_pth: str

    def wrapper_cls(self):
        module = importlib.import_module(self.wrapper_module)
        return getattr(module, self.wrapper_name)

    def config_cls(self):
        module = importlib.import_module(self.config_module)
        return getattr(module, self.config_name)


MODEL_SPECS: dict[ModelSize, RLUpdateModelSpec] = {
    "base": RLUpdateModelSpec("base", "rfdetr", "RFDETRBase", "rfdetr.config", "RFDETRBaseConfig", "rf-detr-base.pth"),
    "nano": RLUpdateModelSpec("nano", "rfdetr", "RFDETRNano", "rfdetr.config", "RFDETRNanoConfig", "rf-detr-nano.pth"),
    "small": RLUpdateModelSpec("small", "rfdetr", "RFDETRSmall", "rfdetr.config", "RFDETRSmallConfig", "rf-detr-small.pth"),
    "medium": RLUpdateModelSpec(
        "medium",
        "rfdetr",
        "RFDETRMedium",
        "rfdetr.config",
        "RFDETRMediumConfig",
        "rf-detr-medium.pth",
    ),
    "large": RLUpdateModelSpec(
        "large",
        "rfdetr",
        "RFDETRLarge",
        "rfdetr.config",
        "RFDETRLargeConfig",
        "rf-detr-large-2026.pth",
    ),
}


def get_model_spec(model_size: str) -> RLUpdateModelSpec:
    normalized = model_size.strip().lower()
    if normalized not in MODEL_SPECS:
        allowed = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unsupported model size: {model_size}. Expected one of: {allowed}.")
    return MODEL_SPECS[normalized]


def get_default_detector_pth(model_size: str) -> str:
    return get_model_spec(model_size).default_detector_pth


def get_default_dec_layers(model_size: str) -> int:
    return int(get_model_spec(model_size).config_cls()().dec_layers)


def get_default_resolution(model_size: str) -> int:
    return int(get_model_spec(model_size).config_cls()().resolution)


def build_model_wrapper(model_size: str, **kwargs: Any) -> "RFDETR":
    return get_model_spec(model_size).wrapper_cls()(**kwargs)
