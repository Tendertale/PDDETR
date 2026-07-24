"""无 target、batch-size-one 的 PyTorch 部署 Session。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from RLUpdate.catalog.provenance import sha256_file
from RLUpdate.catalog.serialization import load_action_catalog
from RLUpdate.deployment.manifest import DeploymentManifest
from RLUpdate.runtime.controller import TierPairController
from RLUpdate.runtime.inference_policy import build_inference_policy
from RLUpdate.train.artifacts import load_router_artifact


def _unwrap_detector(loaded: Any) -> nn.Module:
    outer = getattr(loaded, "model", loaded)
    inner = getattr(outer, "model", None)
    detector = inner if isinstance(inner, nn.Module) else outer
    if not isinstance(detector, nn.Module):
        raise ValueError("detector_loader must return an object containing an nn.Module")
    return detector


def _default_detector_loader(detector_path: Path, model_size: str, device: torch.device) -> Any:
    from RLUpdate.src.modeling import build_model_wrapper

    return build_model_wrapper(
        model_size,
        num_classes=90,
        pretrain_weights=str(detector_path),
        device=str(device),
    )


class TierInferenceSession:
    """加载自洽 bundle，并在没有训练状态的情况下预测一张图像。"""

    def __init__(
        self,
        manifest: DeploymentManifest | str | Path,
        *,
        device: str = "cuda",
        detector_loader: Callable[..., Any] = _default_detector_loader,
    ) -> None:
        self.manifest = DeploymentManifest.load(manifest) if isinstance(manifest, (str, Path)) else manifest
        self.device = torch.device(device)
        self.catalog = load_action_catalog(self.manifest.catalog_path)
        self.router_artifact = load_router_artifact(self.manifest.router_path)
        self.manifest.validate_artifacts(
            catalog=self.catalog,
            router_artifact=self.router_artifact,
            detector_hash=sha256_file(self.manifest.detector_path),
            router_hash=sha256_file(self.manifest.router_path),
        )
        loaded_detector = detector_loader(
            Path(self.manifest.detector_path),
            self.catalog.metadata.model_size,
            self.device,
        )
        self.detector = _unwrap_detector(loaded_detector).to(self.device).eval()
        self.detector.requires_grad_(False)
        self.inference_policy = build_inference_policy(self.router_artifact).to(self.device).float().eval()
        self.inference_policy.requires_grad_(False)
        self.controller = TierPairController(
            agent=self.inference_policy,
            catalog=self.catalog,
            route=self.manifest.route,
            margin_threshold=float(self.router_artifact["ccm_config"].get("margin_threshold", 0.15)),
        ).to(self.device).eval()
        self.controller.requires_grad_(False)
        if not hasattr(self.detector, "set_pair_controller"):
            raise ValueError("detector must implement set_pair_controller for TierInferenceSession")
        self.detector.set_pair_controller(self.controller)

    def predict(self, samples: Any) -> dict[str, Any]:
        """对一张已预处理图像执行确定性 tier → Pair → decoder 前向。"""
        tensors = getattr(samples, "tensors", None)
        if tensors is None or not hasattr(tensors, "shape"):
            raise ValueError("predict expects one preprocessed NestedTensor-like sample")
        if int(tensors.shape[0]) != 1:
            raise ValueError(f"TierInferenceSession requires batch_size=1, got {tensors.shape[0]}")
        with torch.no_grad():
            return self.detector(samples.to(self.device), targets=None)

    def close(self) -> None:
        """在检测器被其他用途复用前解除 Pair 控制器。"""

        self.detector.set_pair_controller(None)


__all__ = ["TierInferenceSession"]
