"""Edge ONNX export helpers for RF-DETR deployment on ORT CPU (e.g. Raspberry Pi 5).

Graph-level optimizations applied on the export copy (library code untouched):
  1. Position encoding is evaluated eagerly once and baked as a buffer, so the
     exported graph reuses the exact eager values instead of tracing the
     bicubic/antialias interpolation path (which is unavailable at opset 17 and
     diverges from eager semantics at the training resolution).
  2. The uint8 -> /255 -> ImageNet-normalize pipeline is folded into the
     patch-embedding Conv2d (stride == kernel == patch, no padding, so the fold
     is numerically exact).
  3. The graph input is uint8 NHWC RGB ``images: [1, res, res, 3]``; a Cast +
     Transpose inside the graph produces the NCHW float tensor the network
     expects. Outputs are ``boxes`` [1, Q, 4] normalized cxcywh and ``logits``
     [1, Q, C] raw logits.
"""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OPSET_VERSION = 17

_MODEL_KINDS = ("source", "nano", "stage1", "stage2")
_MODEL_FAMILIES = ("medium", "nano")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_edge_model(kind: str, checkpoint: str | Path, device: torch.device,
                     base_checkpoint: str | Path | None = None,
                     family: str = "medium"):
    """Build the detector for ``kind`` and load weights.

    ``source``/``nano`` load ``checkpoint`` directly (Medium / Nano family).
    ``stage1``/``stage2`` build the user-specified base family (``family``,
    default ``"medium"``), then apply the dense recovery checkpoint through the
    encoder-pruning loaders so pruned shapes are reconstructed before strict load.
    """
    if kind not in _MODEL_KINDS:
        raise ValueError(f"kind must be one of {_MODEL_KINDS}, got {kind!r}")
    if family not in _MODEL_FAMILIES:
        raise ValueError(f"family must be one of {_MODEL_FAMILIES}, got {family!r}")
    from rfdetr.config import RFDETRMediumConfig, RFDETRNanoConfig
    from rfdetr.main import populate_args
    from rfdetr.models import build_model
    from rfdetr.models.backbone.encoder_pruning import (
        load_stage1_checkpoint,
        load_stage2_checkpoint,
    )

    resolved_family = "nano" if kind == "nano" else family
    config_cls = RFDETRNanoConfig if resolved_family == "nano" else RFDETRMediumConfig
    base = Path(base_checkpoint) if base_checkpoint is not None else Path(checkpoint)
    no_base = kind in {"stage1", "stage2"} and base_checkpoint is None
    args = populate_args(**config_cls(
        pretrain_weights=None if no_base else str(base), device=device.type
    ).model_dump())
    result = build_model(args)
    model = result[0] if isinstance(result, tuple) else result

    if not no_base:
        state = torch.load(base, map_location="cpu", weights_only=False)
        state = state["model"] if isinstance(state, dict) and "model" in state else state
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Base checkpoint is incompatible with the built model: "
                f"missing={incompatible.missing_keys[:8]}, "
                f"unexpected={incompatible.unexpected_keys[:8]}"
            )

    payload = None
    if kind == "stage1":
        model, payload = load_stage1_checkpoint(str(checkpoint), model, device)
    elif kind == "stage2":
        model, payload = load_stage2_checkpoint(str(checkpoint), model, device)
    if payload is not None and payload.get("decoder_layers") is not None:
        args.dec_layers = int(payload["decoder_layers"])

    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, args, payload


def _dinov2_backbone(model: nn.Module) -> nn.Module:
    from rfdetr.models.backbone.encoder_pruning import _backbone

    return _backbone(model)


def encoder_parameter_count(model: nn.Module) -> int:
    from rfdetr.models.backbone.encoder_pruning import count_encoder_parameters

    return count_encoder_parameters(model)


def model_parameter_breakdown(model: nn.Module) -> dict[str, int]:
    """Return parameter counts broken down by encoder, projector, decoder, and other."""
    total_params = sum(p.numel() for p in model.parameters())
    encoder_params = encoder_parameter_count(model)

    backbone = getattr(model, "backbone", None)
    projector = getattr(backbone, "projector", None)
    if projector is None and isinstance(backbone, (nn.Sequential, nn.ModuleList)) and len(backbone) > 0:
        projector = getattr(backbone[0], "projector", None)
    projector_params = sum(p.numel() for p in projector.parameters()) if projector is not None else 0

    transformer = getattr(model, "transformer", None)
    decoder_params = sum(p.numel() for p in transformer.parameters()) if transformer is not None else 0

    other_params = total_params - encoder_params - projector_params - decoder_params
    return {
        "total_params": total_params,
        "encoder_params": encoder_params,
        "projector_params": projector_params,
        "decoder_params": decoder_params,
        "other_params": other_params,
    }


@torch.no_grad()
def bake_position_encoding(model: nn.Module, resolution: int) -> dict:
    """Evaluate ``interpolate_pos_encoding`` eagerly and pin it as a buffer.

    Eager semantics: identical token grid returns the stored position
    embeddings; otherwise bicubic antialias interpolation at fp32. Either way
    the traced graph sees a constant, matching eager inference exactly.
    """
    embeddings = _dinov2_backbone(model).embeddings
    patch = embeddings.patch_size
    if isinstance(patch, (tuple, list)):
        patch = int(patch[0])
    patch = int(patch)
    if resolution % patch:
        raise ValueError(f"resolution {resolution} is not divisible by patch size {patch}")
    tokens = (resolution // patch) ** 2
    dummy = torch.zeros(1, tokens + 1, embeddings.position_embeddings.shape[-1])
    baked = embeddings.interpolate_pos_encoding(dummy, resolution, resolution).detach().clone()
    embeddings.register_buffer("_edge_baked_pos_embed", baked)

    def _baked(self, _embeddings, _height, _width):
        return self._edge_baked_pos_embed

    embeddings.interpolate_pos_encoding = types.MethodType(_baked, embeddings)
    return {
        "resolution": int(resolution),
        "patch_size": patch,
        "baked_shape": list(baked.shape),
        "interpolated": baked.shape[1] != embeddings.position_embeddings.shape[1]
        or not torch.equal(baked, embeddings.position_embeddings),
    }


@torch.no_grad()
def fold_normalization_into_patch_conv(model: nn.Module,
                                       mean=IMAGENET_MEAN,
                                       std=IMAGENET_STD) -> dict:
    """Fold ``x/255`` + ``(x - mean)/std`` into the patch-embed Conv2d weights."""
    conv = _dinov2_backbone(model).embeddings.patch_embeddings.projection
    if conv.in_channels != 3 or conv.bias is None:
        raise ValueError("Expected a 3-channel patch projection with bias")
    weight = conv.weight.data
    mean_t = torch.as_tensor(mean, dtype=weight.dtype).view(1, 3, 1, 1)
    std_t = torch.as_tensor(std, dtype=weight.dtype).view(1, 3, 1, 1)
    bias_correction = (weight * (mean_t / std_t)).sum(dim=(1, 2, 3))
    conv.bias.data = conv.bias.data - bias_correction
    conv.weight.data = weight / (255.0 * std_t)
    return {"mean": list(mean), "std": list(std)}


@torch.no_grad()
def fold_layerscale_into_linear(model: nn.Module) -> dict:
    """Fold LayerScale ``lambda1`` into preceding Linear weights/biases and replace with Identity."""
    backbone = _dinov2_backbone(model)
    encoder = getattr(backbone, "encoder", None)
    layers = getattr(encoder, "layer", None)
    if layers is None:
        return {"folded_layers": 0, "folded_scales": 0}

    folded_layers = 0
    folded_scales = 0
    for layer in layers:
        attn_out = getattr(getattr(layer, "attention", None), "output", None)
        attn_linear = getattr(attn_out, "dense", None)
        mlp = getattr(layer, "mlp", None)
        mlp_linear = getattr(mlp, "fc2", None) or getattr(mlp, "weights_out", None)

        layer_folded = False
        for scale_attr, linear in (("layer_scale1", attn_linear), ("layer_scale2", mlp_linear)):
            scale = getattr(layer, scale_attr, None)
            if scale is None or isinstance(scale, nn.Identity) or not hasattr(scale, "lambda1"):
                continue
            if linear is None:
                continue
            lam = scale.lambda1.detach()
            if lam.ndim != 1 or linear.out_features != lam.numel():
                raise ValueError(
                    f"LayerScale dimension {tuple(lam.shape)} does not match "
                    f"Linear out_features={linear.out_features}"
                )
            linear.weight.data.mul_(lam.to(dtype=linear.weight.dtype, device=linear.weight.device).view(-1, 1))
            if linear.bias is not None:
                linear.bias.data.mul_(lam.to(dtype=linear.bias.dtype, device=linear.bias.device))
            setattr(layer, scale_attr, nn.Identity())
            folded_scales += 1
            layer_folded = True
        if layer_folded:
            folded_layers += 1

    return {"folded_layers": folded_layers, "folded_scales": folded_scales}


@torch.no_grad()
def convert_dinov2_sdpa_to_eager(model: nn.Module) -> dict:
    """Replace DINOv2 SDPA attention blocks with eager attention in-place.

    Preserves pruned ``qk_head_size``, ``value_head_size``, and ``all_head_size``
    on Stage 2 heterogeneous-width models while exposing explicit
    ``MatMul -> Div -> Softmax -> MatMul`` subgraphs needed by ORT ViT fusion.
    """
    from rfdetr.models.backbone.dinov2_with_windowed_attn import (
        Dinov2WithRegistersAttention,
        Dinov2WithRegistersSdpaAttention,
        Dinov2WithRegistersSdpaSelfAttention,
        Dinov2WithRegistersSelfAttention,
    )

    backbone = _dinov2_backbone(model)
    encoder = getattr(backbone, "encoder", None)
    layers = getattr(encoder, "layer", None)
    if layers is None:
        return {"converted_blocks": [], "converted_count": 0, "heterogeneous_head_blocks": []}

    converted_blocks: list[int] = []
    heterogeneous_blocks: list[int] = []
    for idx, layer in enumerate(layers):
        attn_group = getattr(layer, "attention", None)
        self_attn = getattr(attn_group, "attention", None)
        if attn_group is None or self_attn is None:
            continue
        if int(self_attn.qk_head_size) != int(self_attn.value_head_size) or (
            int(self_attn.qk_head_size) * int(self_attn.num_attention_heads)
            != int(backbone.config.hidden_size)
        ):
            heterogeneous_blocks.append(idx)

        if isinstance(attn_group, Dinov2WithRegistersSdpaAttention) or isinstance(
            self_attn, Dinov2WithRegistersSdpaSelfAttention
        ):
            eager_group = Dinov2WithRegistersAttention(backbone.config)
            eager_self = Dinov2WithRegistersSelfAttention(backbone.config)
            eager_self.num_attention_heads = int(self_attn.num_attention_heads)
            eager_self.attention_head_size = int(self_attn.attention_head_size)
            eager_self.all_head_size = int(self_attn.all_head_size)
            eager_self.qk_head_size = int(self_attn.qk_head_size)
            eager_self.value_head_size = int(self_attn.value_head_size)
            eager_self.query = self_attn.query
            eager_self.key = self_attn.key
            eager_self.value = self_attn.value
            eager_self.dropout = self_attn.dropout

            eager_group.attention = eager_self
            eager_group.output = attn_group.output
            eager_group.pruned_heads = set(getattr(attn_group, "pruned_heads", set()))
            if getattr(attn_group, "_structured_pruned", False):
                eager_group._structured_pruned = True
            layer.attention = eager_group
            converted_blocks.append(idx)

    if getattr(backbone, "config", None) is not None:
        backbone.config._attn_implementation = "eager"
    return {
        "converted_blocks": converted_blocks,
        "converted_count": len(converted_blocks),
        "heterogeneous_head_blocks": heterogeneous_blocks,
    }


class EdgeExportWrapper(nn.Module):
    """uint8 NHWC RGB input -> (boxes, logits) via ``forward_export``."""

    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        self.detector = detector

    def forward(self, images: torch.Tensor):
        tensors = images.permute(0, 3, 1, 2).to(torch.float32)
        pred_boxes, pred_logits = self.detector(tensors)
        return pred_boxes, pred_logits


def _count_unknown_shapes(onnx_model) -> int:
    unknown = 0
    for vi in onnx_model.graph.value_info:
        t = vi.type.tensor_type
        if not t.HasField("shape") or any(
            not d.HasField("dim_value") or d.dim_value <= 0 for d in t.shape.dim
        ):
            unknown += 1
    return unknown


def simplify_onnx_file(output_file: str | Path) -> dict:
    """Run ``onnxsim.simplify`` in-place on a static-shape ONNX file."""
    import onnx

    try:
        import onnxsim
    except ImportError as exc:
        raise ImportError(
            "onnxsim is required when simplify=True; install it via `pip install onnxsim`."
        ) from exc

    output_file = Path(output_file)
    model = onnx.load(str(output_file))
    nodes_before = len(model.graph.node)
    unknown_before = _count_unknown_shapes(onnx.shape_inference.infer_shapes(model))

    model_opt, check_ok = onnxsim.simplify(
        model,
        check_n=0,
        perform_optimization=False,
        dynamic_input_shape=False,
    )
    if not check_ok:
        raise RuntimeError(f"onnxsim validation failed for {output_file}")
    onnx.checker.check_model(model_opt)
    model_opt = onnx.shape_inference.infer_shapes(model_opt)
    onnx.save(model_opt, str(output_file))

    stats = {
        "nodes_before": nodes_before,
        "nodes_after": len(model_opt.graph.node),
        "unknown_shapes_before": unknown_before,
        "unknown_shapes_after": _count_unknown_shapes(model_opt),
    }
    print(
        f"[export] simplify {output_file.name}: "
        f"nodes {stats['nodes_before']}->{stats['nodes_after']}, "
        f"unknown_shapes {stats['unknown_shapes_before']}->{stats['unknown_shapes_after']}",
        flush=True,
    )
    return stats


def export_edge_onnx(model: nn.Module, resolution: int, output_file: str | Path,
                     device: torch.device, *, simplify: bool = False) -> Path:
    """Export the wrapped model to a static-shape, batch-1, opset-17 ONNX graph."""
    wrapper = EdgeExportWrapper(model).to(device).eval()
    dummy = torch.zeros(1, resolution, resolution, 3, dtype=torch.uint8, device=device)
    return _export_graph(
        wrapper, (dummy,), Path(output_file),
        ["images"], ["boxes", "logits"], device, simplify=simplify,
    )


class _SplitEncoderWrapper(nn.Module):
    """uint8 NHWC RGB input -> projector feature levels ``feat_0..feat_{n-1}``."""

    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        self.detector = detector

    def forward(self, images: torch.Tensor):
        tensors = images.permute(0, 3, 1, 2).to(torch.float32)
        srcs, _poss = self.detector.forward_backbone_export(tensors)
        return tuple(srcs)


class _SplitDecoderWrapper(nn.Module):
    """Feature levels + baked position encodings -> fixed ``(D, Q)`` outputs."""

    def __init__(self, detector: nn.Module, poss, depth: int, query: int) -> None:
        super().__init__()
        self.detector = detector
        self.depth = int(depth)
        self.query = int(query)
        self._pos_count = len(poss)
        for index, pos in enumerate(poss):
            self.register_buffer(f"_pos_{index}", pos)

    def forward(self, *feats: torch.Tensor):
        from rfdetr.models.decoder_execution import DecoderExecution

        poss = [getattr(self, f"_pos_{index}") for index in range(self._pos_count)]
        execution = DecoderExecution(depth=self.depth, query=self.query)
        return self.detector.forward_decoder_export(list(feats), poss, execution)


class _SplitRouterWrapper(nn.Module):
    """feat_0 -> (tier logits [1,4], complexity_score [1])."""

    def __init__(self, router: nn.Module) -> None:
        super().__init__()
        self.router = router

    def forward(self, feat0: torch.Tensor):
        encoding = self.router.encode(feat0, complexity_input=feat0)
        if encoding.complexity_output is None:
            score = torch.zeros(feat0.shape[0], dtype=feat0.dtype, device=feat0.device)
        else:
            score = encoding.complexity_output.score.reshape(-1)
        return encoding.logits, score


def _export_graph(wrapper: nn.Module, inputs: tuple, output_file: Path,
                  input_names: list[str], output_names: list[str],
                  device: torch.device, *, simplify: bool = False) -> Path:
    import inspect

    import onnx

    wrapper = wrapper.to(device).eval()
    inputs = tuple(t.to(device) for t in inputs)
    export_kwargs = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        inputs,
        str(output_file),
        input_names=input_names,
        output_names=output_names,
        export_params=True,
        keep_initializers_as_inputs=False,
        do_constant_folding=True,
        verbose=False,
        opset_version=OPSET_VERSION,
        dynamic_axes=None,
        **export_kwargs,
    )
    onnx_model = onnx.load(str(output_file))
    onnx.checker.check_model(onnx_model)
    onnx.shape_inference.infer_shapes(onnx_model)
    if simplify:
        simplify_onnx_file(output_file)
    return output_file


@torch.no_grad()
def export_split_edge_onnx(model: nn.Module, inference_policy: nn.Module,
                           pairs, resolution: int, out_dir: str | Path,
                           device: torch.device, *,
                           routes=None,
                           margin_threshold: float,
                           complexity_bypass_threshold: float | None,
                           metadata=None,
                           simplify: bool = False) -> Path:
    """Export shared encoder + router + fixed-pair decoders as separate graphs.

    ``model`` must already be in export mode with the position encoding baked
    and input normalization folded (same preparation as ``export_edge_onnx``).
    ``pairs`` is a sequence of ``(depth, query)``; ``routes`` optionally maps
    route names to the ordered 4-tier list of those pairs. Position encodings
    depend only on the input shape, so they are computed once here and baked
    into each decoder graph.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, resolution, resolution, 3, dtype=torch.uint8, device=device)
    srcs, poss = model.forward_backbone_export(
        dummy.permute(0, 3, 1, 2).to(torch.float32))
    n_levels = len(srcs)
    feat_names = [f"feat_{i}" for i in range(n_levels)]

    encoder_path = _export_graph(
        _SplitEncoderWrapper(model), (dummy,), out_dir / "encoder.onnx",
        ["images"], feat_names, device, simplify=simplify)

    router = getattr(inference_policy, "router", inference_policy)
    router_path = _export_graph(
        _SplitRouterWrapper(router), (srcs[0],), out_dir / "router.onnx",
        ["feat_0"], ["logits", "complexity_score"], device, simplify=simplify)

    unique_pairs = sorted({(int(d), int(q)) for d, q in pairs})
    decoders: dict[str, dict[str, object]] = {}
    for depth, query in unique_pairs:
        key = f"d{depth}_q{query}"
        path = _export_graph(
            _SplitDecoderWrapper(model, poss, depth, query), tuple(srcs),
            out_dir / f"decoder_{key}.onnx", feat_names, ["boxes", "logits"],
            device, simplify=simplify)
        decoders[key] = {"file": path.name, "depth": depth, "query": query}

    files = {"encoder": encoder_path.name, "router": router_path.name,
             **{key: spec["file"] for key, spec in decoders.items()}}
    manifest = {
        "schema_version": 1,
        "kind": "split_edge",
        "resolution": int(resolution),
        "opset": OPSET_VERSION,
        "input": {"name": "images", "dtype": "uint8", "layout": "NHWC",
                  "shape": [1, int(resolution), int(resolution), 3],
                  "order": "RGB", "range": [0, 255]},
        "features": {name: {"dtype": "float32", "shape": list(srcs[i].shape)}
                     for i, name in enumerate(feat_names)},
        "encoder": {"file": encoder_path.name},
        "router": {"file": router_path.name,
                   "margin_threshold": float(margin_threshold),
                   "complexity_bypass_threshold": (
                       None if complexity_bypass_threshold is None
                       else float(complexity_bypass_threshold))},
        "decoders": decoders,
        "routes": ({name: [f"d{int(d)}_q{int(q)}" for d, q in tier_pairs]
                    for name, tier_pairs in routes.items()}
                   if routes is not None else {}),
        "num_classes": int(model.class_embed.out_features),
        "num_select": int(getattr(model, "num_select", model.num_queries)),
        "sha256": {name: sha256_file(out_dir / file) for name, file in files.items()},
        "metadata": dict(metadata) if metadata else {},
    }
    write_json(out_dir / "split_manifest.json", manifest)
    return out_dir / "split_manifest.json"


def preprocess_reference(uint8_nhwc: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 [1, res, res, 3] RGB -> normalized NCHW float tensor (eager input)."""
    tensor = torch.from_numpy(uint8_nhwc.astype(np.float32) / 255.0)
    mean = torch.as_tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 1, 3)
    std = torch.as_tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 1, 3)
    tensor = (tensor - mean) / std
    return tensor.permute(0, 3, 1, 2).contiguous().to(device)


def write_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
