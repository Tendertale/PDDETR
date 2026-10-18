"""Full/Light FFN helpers for DINOv2 windowed backbone (P0.5 / P1 prototype).

Internal names follow Spec/Plan/backbone-full-light-ffn-plan.md:
- baseline: original layer MLP
- Fixed-Light: fixed narrow MLP on selected layers
- Dynamic: Top-1 sparse Full/Light path selection

Decoder and CCM are out of scope.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN


def _activation(name: str | Any):
    if isinstance(name, str):
        return ACT2FN[name]
    return name


class ScaledDinov2MLP(nn.Module):
    """Standard DINOv2 MLP with configurable width ratio (Full or Light)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        mlp_ratio: float = 4.0,
        hidden_act: str | Any = "gelu",
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be > 0, got {hidden_size}")
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be > 0, got {mlp_ratio}")
        in_features = out_features = int(hidden_size)
        hidden_features = max(1, int(hidden_size * float(mlp_ratio)))
        self.hidden_size = in_features
        self.mlp_ratio = float(mlp_ratio)
        self.hidden_features = hidden_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.activation = _activation(hidden_act)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=True)
        self.forward_count = 0

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        self.forward_count += 1
        hidden_state = self.fc1(hidden_state)
        hidden_state = self.activation(hidden_state)
        return self.fc2(hidden_state)

    def reset_forward_count(self) -> None:
        self.forward_count = 0

    def load_compressed_from_mlp(self, mlp: nn.Module) -> None:
        """Initialize a narrower MLP from evenly sampled hidden channels.

        The input/output dimensions stay unchanged.  Sampling across the full
        hidden width gives Fixed-Light and Dynamic-Light a deterministic warm
        start instead of discarding the detector's pretrained FFN completely.
        """
        if not (hasattr(mlp, "fc1") and hasattr(mlp, "fc2")):
            return
        source_width = int(mlp.fc1.weight.shape[0])
        if (
            int(mlp.fc1.weight.shape[1]) != self.hidden_size
            or int(mlp.fc2.weight.shape[0]) != self.hidden_size
            or int(mlp.fc2.weight.shape[1]) != source_width
        ):
            return
        indices = torch.linspace(
            0,
            source_width - 1,
            steps=self.hidden_features,
            device=mlp.fc1.weight.device,
        ).round().long()
        with torch.no_grad():
            self.fc1.weight.copy_(mlp.fc1.weight.index_select(0, indices))
            self.fc1.bias.copy_(mlp.fc1.bias.index_select(0, indices))
            self.fc2.weight.copy_(mlp.fc2.weight.index_select(1, indices))
            self.fc2.bias.copy_(mlp.fc2.bias)


class FullLightDynamicFFN(nn.Module):
    """Top-1 sparse Full/Light FFN (image-level router, batch-friendly loop).

    Path 0 = Full (original width), path 1 = Light (narrower).
    Only the selected path module is executed per sample group.
    """

    PATH_FULL = 0
    PATH_LIGHT = 1

    def __init__(
        self,
        hidden_size: int,
        *,
        full_mlp_ratio: float = 4.0,
        light_mlp_ratio: float = 2.0,
        hidden_act: str | Any = "gelu",
        router_noise_std: float = 0.0,
        routing_group_size: int = 1,
        router_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if light_mlp_ratio >= full_mlp_ratio:
            raise ValueError(
                f"light_mlp_ratio ({light_mlp_ratio}) should be < full_mlp_ratio ({full_mlp_ratio})"
            )
        if routing_group_size < 1:
            raise ValueError(f"routing_group_size must be >= 1, got {routing_group_size}")
        if router_temperature <= 0:
            raise ValueError(f"router_temperature must be > 0, got {router_temperature}")
        self.hidden_size = int(hidden_size)
        self.full_mlp_ratio = float(full_mlp_ratio)
        self.light_mlp_ratio = float(light_mlp_ratio)
        # Kept for checkpoint/call-site compatibility.  ST-Gumbel already
        # supplies training-time exploration, so this prototype does not add
        # independent Gaussian router noise on top of it.
        self.router_noise_std = float(router_noise_std)
        self.routing_group_size = int(routing_group_size)
        self.router_temperature = float(router_temperature)
        self.full = ScaledDinov2MLP(hidden_size, mlp_ratio=full_mlp_ratio, hidden_act=hidden_act)
        self.light = ScaledDinov2MLP(hidden_size, mlp_ratio=light_mlp_ratio, hidden_act=hidden_act)
        self.paths = nn.ModuleList([self.full, self.light])
        self.router = nn.Linear(self.hidden_size, 2)
        # These are detached diagnostics, never part of the persisted model state.
        self.last_image_path_indices: torch.Tensor | None = None
        self.last_window_path_indices: torch.Tensor | None = None
        self.last_router_logits: torch.Tensor | None = None
        # Compatibility alias for callers of the original prototype.
        self.last_path_indices: torch.Tensor | None = None

    def reset_forward_counts(self) -> None:
        self.full.reset_forward_count()
        self.light.reset_forward_count()

    def path_forward_counts(self) -> tuple[int, int]:
        return int(self.full.forward_count), int(self.light.forward_count)

    def load_full_from_mlp(self, mlp: nn.Module) -> None:
        """Copy weights from an original Dinov2WithRegistersMLP when shapes match."""
        if not (hasattr(mlp, "fc1") and hasattr(mlp, "fc2")):
            return
        if mlp.fc1.weight.shape != self.full.fc1.weight.shape:
            return
        with torch.no_grad():
            self.full.fc1.weight.copy_(mlp.fc1.weight)
            self.full.fc1.bias.copy_(mlp.fc1.bias)
            self.full.fc2.weight.copy_(mlp.fc2.weight)
            self.full.fc2.bias.copy_(mlp.fc2.bias)

    def load_light_from_mlp(self, mlp: nn.Module) -> None:
        """Warm-start the Light path from a compressed view of the original FFN."""
        self.light.load_compressed_from_mlp(mlp)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if hidden_state.dim() != 3:
            raise ValueError(f"expected [B,T,C], got {tuple(hidden_state.shape)}")
        internal_batch = hidden_state.shape[0]
        if internal_batch % self.routing_group_size != 0:
            raise ValueError(
                "internal batch must be divisible by routing_group_size: "
                f"got {internal_batch} and {self.routing_group_size}"
            )
        image_batch = internal_batch // self.routing_group_size
        pooled_windows = hidden_state.mean(dim=1)
        pooled_images = pooled_windows.reshape(
            image_batch, self.routing_group_size, self.hidden_size
        ).mean(dim=1)
        logits = self.router(pooled_images)
        if self.training:
            image_gate = F.gumbel_softmax(
                logits,
                tau=self.router_temperature,
                hard=True,
                dim=-1,
            )
        else:
            image_path = logits.argmax(dim=-1)
            image_gate = F.one_hot(image_path, num_classes=len(self.paths)).to(logits.dtype)

        image_path = image_gate.argmax(dim=-1)
        window_gate = image_gate.repeat_interleave(self.routing_group_size, dim=0)
        window_path = image_path.repeat_interleave(self.routing_group_size, dim=0)
        self.last_image_path_indices = image_path.detach()
        self.last_window_path_indices = window_path.detach()
        self.last_router_logits = logits.detach()
        self.last_path_indices = self.last_window_path_indices

        # Hard gates keep forward execution sparse; ST-Gumbel preserves router gradients.
        output = hidden_state.new_empty(hidden_state.shape)
        for path_id, expert in enumerate(self.paths):
            mask = window_path == path_id
            if not mask.any():
                continue
            selected_gate = window_gate[mask, path_id].reshape(-1, 1, 1)
            branch_output = expert(hidden_state[mask]) * selected_gate
            # Validation can keep the residual stream in FP32 while autocast
            # executes the expert and gate in BF16. Sparse index writes require
            # an exact dtype match, so restore the residual-stream contract.
            output[mask] = branch_output.to(dtype=output.dtype)
        return output


def get_vit_encoder_layers(module: nn.Module) -> nn.ModuleList:
    """Locate DINOv2 windowed encoder ``layer`` ModuleList from common wrappers."""
    current: Any = module
    visited: set[int] = set()
    # Production RF-DETR Medium nests:
    # Backbone.encoder -> DinoV2.encoder -> WindowedBackbone.encoder -> .layer.
    # Tiny tests may start at any inner level, so unwrap encoder links
    # iteratively instead of assuming one fixed wrapper depth.
    for _ in range(6):
        if id(current) in visited:
            break
        visited.add(id(current))
        layer = getattr(current, "layer", None)
        if isinstance(layer, nn.ModuleList):
            return layer
        current = getattr(current, "encoder", None)
        if current is None:
            break
    raise TypeError(
        "Could not find ViT encoder layers on module "
        f"{type(module).__name__}; expected WindowedDinov2* or DinoV2 wrapper"
    )


def default_last_n_layers(num_layers: int, n: int = 2) -> list[int]:
    """Default candidate set S: last n layer indices (inclusive end)."""
    if num_layers <= 0:
        return []
    n = max(0, min(int(n), int(num_layers)))
    start = int(num_layers) - n
    return list(range(start, int(num_layers)))


def _original_mlp_ratio(mlp: nn.Module, hidden_size: int) -> float:
    if hasattr(mlp, "fc1") and hasattr(mlp.fc1, "out_features"):
        return float(mlp.fc1.out_features) / float(hidden_size)
    return 4.0


def _module_device_dtype(module: nn.Module) -> tuple[torch.device, torch.dtype]:
    try:
        param = next(module.parameters())
        return param.device, param.dtype
    except StopIteration:
        return torch.device("cpu"), torch.float32


def apply_fixed_light_ffn(
    root: nn.Module,
    layer_indices: Sequence[int],
    *,
    light_mlp_ratio: float | None = None,
    light_scale: float = 0.5,
) -> list[int]:
    """Replace selected layers' MLP with Fixed-Light ScaledDinov2MLP.

    Returns the list of layers actually replaced.
    """
    layers = get_vit_encoder_layers(root)
    replaced: list[int] = []
    for raw_idx in layer_indices:
        idx = int(raw_idx)
        if idx < 0 or idx >= len(layers):
            raise IndexError(f"layer index {idx} out of range for {len(layers)} layers")
        old = layers[idx].mlp
        device, dtype = _module_device_dtype(old)
        hidden_size = int(getattr(old, "fc1").in_features) if hasattr(old, "fc1") else int(
            getattr(layers[idx].norm2, "normalized_shape", [0])[0]
        )
        full_ratio = _original_mlp_ratio(old, hidden_size)
        ratio = float(light_mlp_ratio) if light_mlp_ratio is not None else full_ratio * float(light_scale)
        if ratio <= 0 or ratio >= full_ratio:
            ratio = max(full_ratio * 0.5, 0.5)
        # Keep activation simple for the light path; original may be a module from ACT2FN.
        light = ScaledDinov2MLP(hidden_size, mlp_ratio=ratio, hidden_act="gelu")
        light.load_compressed_from_mlp(old)
        layers[idx].mlp = light.to(device=device, dtype=dtype)
        replaced.append(idx)
    return replaced


def apply_dynamic_full_light_ffn(
    root: nn.Module,
    layer_indices: Sequence[int],
    *,
    light_scale: float = 0.5,
    light_mlp_ratio: float | None = None,
    router_noise_std: float = 0.0,
    copy_full_weights: bool = True,
) -> list[int]:
    """Replace selected layers' MLP with Top-1 Full/Light dynamic FFN."""
    layers = get_vit_encoder_layers(root)
    replaced: list[int] = []
    for raw_idx in layer_indices:
        idx = int(raw_idx)
        if idx < 0 or idx >= len(layers):
            raise IndexError(f"layer index {idx} out of range for {len(layers)} layers")
        old = layers[idx].mlp
        hidden_size = int(old.fc1.in_features) if hasattr(old, "fc1") else 0
        if hidden_size <= 0:
            raise ValueError(f"cannot infer hidden size for layer {idx}")
        full_ratio = _original_mlp_ratio(old, hidden_size)
        light_ratio = (
            float(light_mlp_ratio) if light_mlp_ratio is not None else full_ratio * float(light_scale)
        )
        if light_ratio >= full_ratio:
            light_ratio = full_ratio * 0.5
        device, dtype = _module_device_dtype(old)
        dyn = FullLightDynamicFFN(
            hidden_size,
            full_mlp_ratio=full_ratio,
            light_mlp_ratio=light_ratio,
            hidden_act="gelu",
            router_noise_std=router_noise_std,
            routing_group_size=int(getattr(layers[idx], "num_windows", 1)) ** 2,
        )
        dyn = dyn.to(device=device, dtype=dtype)
        if copy_full_weights:
            dyn.load_full_from_mlp(old)
            dyn.load_light_from_mlp(old)
        layers[idx].mlp = dyn
        replaced.append(idx)
    return replaced


@dataclass
class ProfileSection:
    name: str
    ms: float
    notes: str = ""


@dataclass
class ProfileReport:
    device: str
    sections: list[ProfileSection] = field(default_factory=list)
    candidate_layers: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        total = next((s.ms for s in self.sections if s.name == "e2e"), None)
        rows = []
        for section in self.sections:
            pct = (100.0 * section.ms / total) if total and total > 0 else None
            rows.append(
                {
                    "name": section.name,
                    "ms": section.ms,
                    "pct_of_e2e": pct,
                    "notes": section.notes,
                }
            )
        return {
            "device": self.device,
            "candidate_layers": list(self.candidate_layers),
            "sections": rows,
        }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, warmup: int, runs: int) -> float:
    for _ in range(max(0, warmup)):
        fn()
    _sync(device)
    if device.type == "cuda":
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        starter.record()
        for _ in range(max(1, runs)):
            fn()
        ender.record()
        ender.synchronize()
        return float(starter.elapsed_time(ender) / max(1, runs))
    t0 = time.perf_counter()
    for _ in range(max(1, runs)):
        fn()
    t1 = time.perf_counter()
    return float((t1 - t0) * 1000.0 / max(1, runs))


@torch.inference_mode()
def profile_backbone_ffn(
    backbone: nn.Module,
    pixel_values: torch.Tensor,
    *,
    warmup: int = 5,
    runs: int = 20,
    last_n_default: int = 2,
) -> ProfileReport:
    """P0 helper: e2e backbone forward + per-layer FFN-only timing on random tokens."""
    device = pixel_values.device
    backbone = backbone.to(device)
    backbone.eval()

    def e2e():
        return backbone(pixel_values)

    e2e_ms = _time_ms(e2e, device, warmup=warmup, runs=runs)
    report = ProfileReport(device=str(device), sections=[ProfileSection("e2e", e2e_ms, "backbone forward")])

    try:
        layers = get_vit_encoder_layers(backbone)
    except TypeError:
        report.sections.append(ProfileSection("layers", 0.0, "encoder layers not found"))
        return report

    num_layers = len(layers)
    report.candidate_layers = default_last_n_layers(num_layers, last_n_default)

    # Microbench each layer MLP on a synthetic activation matching hidden size.
    # This is a relative FFN cost signal, not full block attention cost.
    for idx, layer in enumerate(layers):
        mlp = layer.mlp
        hidden = int(getattr(getattr(mlp, "fc1", None), "in_features", 0) or getattr(mlp, "hidden_size", 0))
        if hidden <= 0:
            continue
        # Approximate token count from image: (H/patch)*(W/patch) — use 16 tokens for microbench.
        dummy = torch.randn(1, 16, hidden, device=device, dtype=pixel_values.dtype)

        def run_mlp(m=mlp, x=dummy):
            return m(x)

        ms = _time_ms(run_mlp, device, warmup=max(2, warmup // 2), runs=runs)
        note = "candidate" if idx in report.candidate_layers else ""
        report.sections.append(ProfileSection(f"layer_{idx}_ffn", ms, note))

    if report.candidate_layers:
        cand_ms = sum(
            s.ms for s in report.sections if s.name.startswith("layer_") and s.name.endswith("_ffn") and s.notes == "candidate"
        )
        report.sections.append(
            ProfileSection(
                "candidate_ffn_sum",
                cand_ms,
                f"layers={report.candidate_layers} (microbench sum, not e2e exclusive)",
            )
        )
    return report


def suggest_candidate_layers(report: ProfileReport, *, top_k: int = 2) -> list[int]:
    """Pick up to top_k layers by microbench FFN ms (P0 decision aid)."""
    scored: list[tuple[float, int]] = []
    for section in report.sections:
        if not section.name.startswith("layer_") or not section.name.endswith("_ffn"):
            continue
        try:
            idx = int(section.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        scored.append((section.ms, idx))
    scored.sort(reverse=True)
    return [idx for _, idx in scored[: max(0, top_k)]]


__all__ = [
    "FullLightDynamicFFN",
    "ProfileReport",
    "ProfileSection",
    "ScaledDinov2MLP",
    "apply_dynamic_full_light_ffn",
    "apply_fixed_light_ffn",
    "default_last_n_layers",
    "get_vit_encoder_layers",
    "profile_backbone_ffn",
    "suggest_candidate_layers",
]
