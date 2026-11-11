# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""RLUpdate 入口共用的 RF-DETR 模型规格与装配函数。

将模型尺寸映射集中在这里，避免标定、训练、评估和部署各自硬编码不同的默认权重、
分辨率或 decoder 上限，进而破坏 Catalog 的身份校验。
"""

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
    """一个 RF-DETR 变体的延迟导入规格。

    模块和类名以字符串保存，避免仅查看配置或运行本机 smoke 时提前导入重量级模型
    依赖；真正需要模型时才通过 ``wrapper_cls`` 与 ``config_cls`` 解析。
    """
    model_size: ModelSize
    wrapper_module: str
    wrapper_name: str
    config_module: str
    config_name: str
    default_detector_pth: str

    def wrapper_cls(self):
        """按需获取对应的 RF-DETR 包装器类。"""
        module = importlib.import_module(self.wrapper_module)
        return getattr(module, self.wrapper_name)

    def config_cls(self):
        """按需获取对应的 RF-DETR 配置类。"""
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
    """规范化模型尺寸并返回唯一规格，拒绝未知别名以避免身份漂移。"""
    normalized = model_size.strip().lower()
    if normalized not in MODEL_SPECS:
        allowed = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unsupported model size: {model_size}. Expected one of: {allowed}.")
    return MODEL_SPECS[normalized]


def get_default_detector_pth(model_size: str) -> str:
    """返回该模型尺寸的默认检测器权重文件名。"""
    return get_model_spec(model_size).default_detector_pth


def get_default_dec_layers(model_size: str) -> int:
    """从官方配置读取该变体可用的最大 decoder 深度。"""
    return int(get_model_spec(model_size).config_cls()().dec_layers)


def get_default_resolution(model_size: str) -> int:
    """从官方配置读取该变体的正式输入分辨率。"""
    return int(get_model_spec(model_size).config_cls()().resolution)


def build_model_wrapper(model_size: str, **kwargs: Any) -> "RFDETR":
    """按已验证规格构建 RF-DETR 包装器，供各阶段共享同一模型入口。"""
    return get_model_spec(model_size).wrapper_cls()(**kwargs)


def is_compressed_encoder_checkpoint(path: str) -> bool:
    """判断权重文件是否为自包含的 Stage 1/2 dense 压缩检查点。"""
    import torch

    from rfdetr.models.backbone.encoder_pruning import compressed_encoder_stage

    payload = torch.load(path, map_location="cpu", weights_only=False)
    return compressed_encoder_stage(payload) is not None
