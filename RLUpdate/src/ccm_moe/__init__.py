"""YOLO-Master 风格 ES-MoE 组件，专用于 CCM 复杂度表征。

本包只服务图像复杂度模块：从 encoder 特征路由到轻量专家并输出
``ComplexityOutput``，不参与 Catalog / Pair 决策。
"""

from __future__ import annotations

from RLUpdate.src.ccm_moe.block import CcmEsMoEBlock
from RLUpdate.src.ccm_moe.ccm import EsMoeLightConvCCM
from RLUpdate.src.ccm_moe.experts import build_default_experts
from RLUpdate.src.ccm_moe.loss import compute_moe_aux_loss
from RLUpdate.src.ccm_moe.router import CcmUltraEfficientRouter

__all__ = [
    "CcmEsMoEBlock",
    "CcmUltraEfficientRouter",
    "EsMoeLightConvCCM",
    "build_default_experts",
    "compute_moe_aux_loss",
]
