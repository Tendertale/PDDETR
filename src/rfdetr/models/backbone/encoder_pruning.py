"""Dense, index-based pruning and static accounting for the windowed DINOv2 Encoder.

Plans use current-model indices. Apply a saved plan to the unpruned architecture
before loading a pruned state dict; the original DINOv2 config alone cannot
recreate layer-specific widths.
"""

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from transformers.pytorch_utils import prune_linear_layer

from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
)


def _backbone(root: nn.Module) -> WindowedDinov2WithRegistersBackbone:
    matches = [m for m in root.modules() if isinstance(m, WindowedDinov2WithRegistersBackbone)]
    if len(matches) != 1:
        raise ValueError(f"Expected one windowed DINOv2 backbone, found {len(matches)}")
    return matches[0]


def _indices(raw: Sequence[int] | None, size: int, label: str) -> list[int]:
    values = list(range(size)) if raw is None else list(raw)
    if not values or any(type(v) is not int or v < 0 or v >= size for v in values):
        raise ValueError(f"{label} must contain in-range integer indices and keep at least one element")
    if values != sorted(set(values)):
        raise ValueError(f"{label} indices must be unique and ascending")
    return values


def _per_head(
    raw: Sequence[Sequence[int]] | None, heads: list[int], width: int, label: str
) -> list[list[int]]:
    if raw is None:
        return [list(range(width)) for _ in heads]
    if len(raw) != len(heads):
        raise ValueError(f"{label} needs one index list per retained head")
    selected = [_indices(row, width, f"{label}[{i}]") for i, row in enumerate(raw)]
    if len({len(row) for row in selected}) != 1:
        raise ValueError(f"{label} must retain the same width in each head")
    return selected


def _flat(heads: list[int], channels: list[list[int]], width: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [head * width + channel for head, row in zip(heads, channels) for channel in row],
        dtype=torch.long,
        device=device,
    )


def count_encoder_parameters(root: nn.Module) -> int:
    """Count real parameters of DINOv2 embeddings, blocks and output layer norm."""
    return sum(param.numel() for param in _backbone(root).parameters())


def prune_encoder(root: nn.Module, plan: Mapping[int, Mapping[str, object]]) -> list[dict[str, object]]:
    """Apply dense structural cuts to selected 0-based blocks and return a parameter ledger.

    Per-layer plan keys: ``heads`` (retained head indices), ``qk`` and ``v``
    (retained per-head channel index lists, ordered like ``heads``), ``mlp``
    (retained FFN hidden indices). Omitted keys retain the current dimension.
    Plans must be applied to the same architecture state used to define indices.
    """
    backbone = _backbone(root)
    layers = backbone.encoder.layer
    last_executed = min(len(layers) - 1, int(backbone.config.out_features[-1][5:]))
    prepared = []
    for layer_idx, spec in sorted(plan.items()):
        if type(layer_idx) is not int or not 0 <= layer_idx < len(layers):
            raise ValueError(f"Invalid 0-based block index: {layer_idx}")
        if layer_idx > last_executed:
            raise ValueError(f"Block {layer_idx} is skipped after the last output stage")
        if not isinstance(spec, Mapping) or set(spec) - {"heads", "qk", "v", "mlp"}:
            raise ValueError(f"Unknown pruning fields at block {layer_idx}")
        layer = layers[layer_idx]
        attn = layer.attention.attention
        mlp = layer.mlp
        if (
            attn.query.out_features != attn.num_attention_heads * attn.qk_head_size
            or attn.key.out_features != attn.query.out_features
            or attn.value.out_features != attn.num_attention_heads * attn.value_head_size
            or layer.attention.output.dense.in_features != attn.value.out_features
        ):
            raise ValueError(f"Block {layer_idx} attention dimensions are inconsistent")
        heads = _indices(spec.get("heads"), attn.num_attention_heads, "heads")
        qk = _per_head(spec.get("qk"), heads, attn.qk_head_size, "qk")
        value = _per_head(spec.get("v"), heads, attn.value_head_size, "v")
        if "mlp" in spec and (not hasattr(mlp, "fc1") or not hasattr(mlp, "fc2")):
            raise ValueError(f"Block {layer_idx} MLP type does not support indexed FFN pruning")
        if "mlp" in spec and mlp.fc1.out_features != mlp.fc2.in_features:
            raise ValueError(f"Block {layer_idx} FFN dimensions are inconsistent")
        mlp_keep = _indices(spec.get("mlp"), mlp.fc1.out_features, "mlp") if "mlp" in spec else None
        prepared.append((layer_idx, heads, qk, value, mlp_keep))

    ledger = []
    before = count_encoder_parameters(root)
    for layer_idx, heads, qk, value, mlp_keep in prepared:
        layer = layers[layer_idx]
        group = layer.attention
        attn = group.attention
        old_heads = attn.num_attention_heads
        old_qk = attn.qk_head_size
        old_v = attn.value_head_size
        old_mlp = layer.mlp.fc1.out_features if hasattr(layer.mlp, "fc1") else None

        qk_changed = len(heads) != old_heads or len(qk[0]) != old_qk
        v_changed = len(heads) != old_heads or len(value[0]) != old_v
        if qk_changed:
            qk_rows = _flat(heads, qk, old_qk, attn.query.weight.device)
            attn.query = prune_linear_layer(attn.query, qk_rows)
            attn.key = prune_linear_layer(attn.key, qk_rows)
        if v_changed:
            v_rows = _flat(heads, value, old_v, attn.value.weight.device)
            attn.value = prune_linear_layer(attn.value, v_rows)
            group.output.dense = prune_linear_layer(group.output.dense, v_rows, dim=1)
        attn.num_attention_heads = len(heads)
        attn.qk_head_size = len(qk[0])
        attn.value_head_size = len(value[0])
        attn.attention_head_size = attn.qk_head_size
        attn.all_head_size = attn.num_attention_heads * attn.value_head_size
        if qk_changed or v_changed:
            group._structured_pruned = True

        if mlp_keep is not None and len(mlp_keep) != layer.mlp.fc1.out_features:
            mlp_idx = torch.tensor(mlp_keep, dtype=torch.long, device=layer.mlp.fc1.weight.device)
            layer.mlp.fc1 = prune_linear_layer(layer.mlp.fc1, mlp_idx)
            layer.mlp.fc2 = prune_linear_layer(layer.mlp.fc2, mlp_idx, dim=1)

        after = count_encoder_parameters(root)
        ledger.append(
            {
                "block": layer_idx,
                "keep_heads": heads,
                "keep_qk": qk,
                "keep_v": value,
                "keep_mlp": mlp_keep,
                "old_heads": old_heads,
                "old_qk_per_head": old_qk,
                "old_v_per_head": old_v,
                "old_mlp_hidden": old_mlp,
                "parameters_before": before,
                "parameters_after": after,
                "parameters_removed": before - after,
                "heads": len(heads),
                "heads_removed": old_heads - len(heads),
                "qk_per_head": len(qk[0]),
                "qk_channels_removed_per_head": old_qk - len(qk[0]),
                "v_per_head": len(value[0]),
                "v_channels_removed_per_head": old_v - len(value[0]),
                "mlp_hidden": layer.mlp.fc1.out_features if hasattr(layer.mlp, "fc1") else 0,
            }
        )
        before = after
    return ledger


def plan_from_ledger(ledger: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
    """Rebuild one pruning step from its saved ledger (indices are pre-step indices)."""
    plan = {}
    for row in ledger:
        block = int(row["block"])
        if block in plan:
            raise ValueError(f"Duplicate block {block} in pruning ledger")
        spec = {"heads": row["keep_heads"], "qk": row["keep_qk"], "v": row["keep_v"]}
        if row["keep_mlp"] is not None:
            spec["mlp"] = row["keep_mlp"]
        plan[block] = spec
    return plan


def build_stage1_dense_model(
    model: nn.Module, dense_plan: Mapping[int, Mapping[str, object]]
) -> list[dict[str, object]]:
    """Physically remove Stage 1 MLP channels using their original keep indices."""
    if any(set(spec) != {"mlp"} for spec in dense_plan.values()):
        raise ValueError("Stage 1 dense plans may contain MLP indices only")
    return prune_encoder(model, dense_plan)


def validate_stage1_dense_structure(
    reference: nn.Module,
    dense: nn.Module,
    dense_plan: Mapping[int, Mapping[str, object]],
) -> dict[str, object]:
    """Check fixed Attention and the requested MLP widths after dense rebuild."""
    original = _backbone(reference)
    candidate = _backbone(dense)
    if len(original.encoder.layer) != len(candidate.encoder.layer):
        raise ValueError("Dense Stage 1 model changed the Encoder layer count")
    if original.config.hidden_size != candidate.config.hidden_size:
        raise ValueError("Dense Stage 1 model changed hidden size")
    if original.config.out_features != candidate.config.out_features:
        raise ValueError("Dense Stage 1 model changed its four-output stages")
    widths = []
    for block, (source_layer, dense_layer) in enumerate(zip(original.encoder.layer, candidate.encoder.layer)):
        source_attn = source_layer.attention.attention
        dense_attn = dense_layer.attention.attention
        if (dense_attn.num_attention_heads != source_attn.num_attention_heads
                or dense_attn.qk_head_size != source_attn.qk_head_size
                or dense_attn.value_head_size != source_attn.value_head_size):
            raise ValueError(f"Stage 1 changed fixed head/QK/V dimensions at block {block}")
        expected = dense_plan.get(block, {}).get("mlp", list(range(source_layer.mlp.fc1.out_features)))
        width = int(dense_layer.mlp.fc1.out_features)
        if width != len(expected) or dense_layer.mlp.fc2.in_features != width:
            raise ValueError(f"Stage 1 dense MLP width differs from its plan at block {block}")
        widths.append(width)
    if hasattr(reference, "backbone") and hasattr(dense, "backbone"):
        source_wrapper, dense_wrapper = reference.backbone[0], dense.backbone[0]
        if {key: value.shape for key, value in source_wrapper.projector.state_dict().items()} != {
                key: value.shape for key, value in dense_wrapper.projector.state_dict().items()}:
            raise ValueError("Stage 1 changed Projector structure")
        if hasattr(reference, "transformer") and hasattr(dense, "transformer"):
            if {key: value.shape for key, value in reference.transformer.state_dict().items()} != {
                    key: value.shape for key, value in dense.transformer.state_dict().items()}:
                raise ValueError("Stage 1 changed Decoder structure")
    return {"layer_count": len(widths), "mlp_widths": widths,
            "head_counts": [layer.attention.attention.num_attention_heads for layer in candidate.encoder.layer],
            "qk_widths": [layer.attention.attention.qk_head_size for layer in candidate.encoder.layer],
            "v_widths": [layer.attention.attention.value_head_size for layer in candidate.encoder.layer]}


def save_stage1_checkpoint(path: str, model: nn.Module, payload: Mapping[str, object]) -> None:
    """Save a complete detector state and Stage 1 metadata without hash fields."""
    record = dict(payload)
    record["full_detector_state_dict"] = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    torch.save(record, path)


def _align_position_embeddings(
    state: Mapping[str, torch.Tensor],
    backbone: WindowedDinov2WithRegistersBackbone,
) -> Mapping[str, torch.Tensor]:
    """Interpolate checkpoint position_embeddings if the target backbone uses a different grid."""
    pos_key = "backbone.0.encoder.encoder.embeddings.position_embeddings"
    if pos_key not in state:
        return state
    source = state[pos_key]
    target = backbone.embeddings.position_embeddings
    if source.shape == target.shape:
        return state
    if source.ndim != 3 or target.ndim != 3 or source.shape[0] != target.shape[0] or source.shape[2] != target.shape[2]:
        raise ValueError(f"Incompatible position_embeddings shapes: {tuple(source.shape)} vs {tuple(target.shape)}")
    src_patches = source.shape[1] - 1
    dst_patches = target.shape[1] - 1
    src_side = math.isqrt(src_patches)
    dst_side = math.isqrt(dst_patches)
    if src_side * src_side != src_patches or dst_side * dst_side != dst_patches:
        raise ValueError(f"Non-square position_embeddings grid: {src_patches} vs {dst_patches}")
    cls_tok = source[:, :1, :]
    patch_tok = source[:, 1:, :].reshape(1, src_side, src_side, source.shape[2]).permute(0, 3, 1, 2)
    patch_tok = F.interpolate(
        patch_tok.to(dtype=torch.float32),
        size=(dst_side, dst_side),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).to(dtype=source.dtype)
    patch_tok = patch_tok.permute(0, 2, 3, 1).reshape(1, dst_patches, source.shape[2])
    aligned = dict(state)
    aligned[pos_key] = torch.cat((cls_tok, patch_tok), dim=1)
    return aligned


def load_stage1_checkpoint(
    path: str,
    model: nn.Module,
    device: torch.device | str,
    require_recovery_epochs: int | None = None,
) -> tuple[nn.Module, dict[str, object]]:
    """Rebuild Stage 1 MLP shapes and recorded decoder depth before strict loading."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return _restore_stage1_checkpoint(payload, model, device, require_recovery_epochs)


def _validate_checkpoint_stage(
    payload: object, stage: int, require_recovery_epochs: int | None,
) -> dict[str, object]:
    recovered = f"stage{stage}_dense_recovered"
    if require_recovery_epochs is not None:
        if (not isinstance(payload, dict) or payload.get("stage") != recovered
                or int(payload.get("recovery_epochs_completed") or 0) != int(require_recovery_epochs)):
            raise ValueError(
                f"Stage {stage} checkpoint does not hold exactly {require_recovery_epochs} recovery epochs"
            )
    if not isinstance(payload, dict) or payload.get("stage") not in {
            f"stage{stage}_dense_unrecovered", recovered}:
        raise ValueError(f"Not a Stage {stage} dense detector checkpoint")
    return payload


def _checkpoint_backbone(model: nn.Module, stage: int) -> WindowedDinov2WithRegistersBackbone:
    backbone = _backbone(model)
    if (len(backbone.encoder.layer) != 12 or backbone.config.hidden_size != 384
            or len(backbone.config.out_features) != 4):
        raise ValueError(f"Stage {stage} checkpoint requires the twelve-layer, hidden-384, four-output Small Encoder")
    return backbone


def _load_checkpoint_state(
    model: nn.Module,
    backbone: WindowedDinov2WithRegistersBackbone,
    state: Mapping[str, torch.Tensor],
    device: torch.device | str,
    decoder_layers: int | None,
) -> None:
    if decoder_layers is not None:
        truncate_decoder_layers(model, decoder_layers)
    model.load_state_dict(_align_position_embeddings(state, backbone), strict=True)
    model.to(device).eval()


def _restore_stage1_checkpoint(
    payload: object,
    model: nn.Module,
    device: torch.device | str,
    require_recovery_epochs: int | None = None,
) -> tuple[nn.Module, dict[str, object]]:
    payload = _validate_checkpoint_stage(payload, 1, require_recovery_epochs)
    plan = payload.get("dense_plan")
    state = payload.get("full_detector_state_dict")
    if not isinstance(plan, Mapping) or not isinstance(state, Mapping):
        raise ValueError("Stage 1 checkpoint is missing its dense plan or full detector state")
    normalized_plan = {int(block): spec for block, spec in plan.items()}
    if any(set(spec) != {"mlp"} for spec in normalized_plan.values()):
        raise ValueError("Stage 1 checkpoint contains non-MLP pruning actions")
    recorded_keep = payload.get("per_layer_original_keep_indices")
    if recorded_keep is not None:
        if not isinstance(recorded_keep, Mapping):
            raise ValueError("Stage 1 checkpoint keep-index metadata must be an object")
        recorded = {}
        for block, spec in recorded_keep.items():
            indices = spec["mlp"] if isinstance(spec, Mapping) else spec
            recorded[int(block)] = [int(index) for index in indices]
        if recorded != {block: list(spec["mlp"]) for block, spec in normalized_plan.items()}:
            raise ValueError("Stage 1 checkpoint keep indices differ from its dense plan")
    backbone = _checkpoint_backbone(model, 1)
    original_widths = [layer.mlp.fc1.out_features for layer in backbone.encoder.layer]
    expected_original = payload.get("per_layer_original_width")
    if expected_original is not None and list(expected_original) != original_widths:
        raise ValueError("Stage 1 checkpoint original MLP widths differ from the source architecture")
    build_stage1_dense_model(model, normalized_plan)
    dense_backbone = _backbone(model)
    dense_widths = [layer.mlp.fc1.out_features for layer in dense_backbone.encoder.layer]
    planned_widths = [len(normalized_plan.get(block, {}).get("mlp", list(range(width))))
                      for block, width in enumerate(original_widths)]
    if dense_widths != planned_widths:
        raise ValueError("Stage 1 checkpoint dense MLP widths differ from its plan")
    expected_widths = payload.get("per_layer_dense_width")
    if expected_widths is not None and list(expected_widths) != dense_widths:
        raise ValueError("Stage 1 checkpoint dense widths differ from its metadata")
    for field, current in (
            ("fixed_head_count", [layer.attention.attention.num_attention_heads for layer in dense_backbone.encoder.layer]),
            ("qk_widths", [layer.attention.attention.qk_head_size for layer in dense_backbone.encoder.layer]),
            ("v_widths", [layer.attention.attention.value_head_size for layer in dense_backbone.encoder.layer])):
        expected = payload.get(field)
        if expected is not None and list(expected) != current:
            raise ValueError(f"Stage 1 checkpoint changed fixed Attention metadata: {field}")
    expected_head_indices = payload.get("fixed_head_indices")
    current_head_indices = [list(range(layer.attention.attention.num_attention_heads))
                            for layer in dense_backbone.encoder.layer]
    if expected_head_indices is not None and list(expected_head_indices) != current_head_indices:
        raise ValueError("Stage 1 checkpoint changed original head indices")
    _load_checkpoint_state(model, backbone, state, device, payload.get("decoder_layers"))
    return model, payload


def encoder_macs(root: nn.Module, image_size: tuple[int, int]) -> dict[str, object]:
    """Analytical batch-1 MACs for patch projection and block linear/matmul ops.

    Excludes layer norms, softmax, activations, interpolation, feature reshape,
    downstream Projector/CCM/Decoder and runtime overhead. FLOPs=2*MACs only
    for the counted operations; report this coverage with every result.
    """
    backbone = _backbone(root)
    height, width = image_size
    patch = int(backbone.config.patch_size)
    windows = int(backbone.config.num_windows)
    if height <= 0 or width <= 0 or height % (patch * windows) or width % (patch * windows):
        raise ValueError("image_size must be positive and divisible by patch_size*num_windows")
    h_patches, w_patches = height // patch, width // patch
    window_tokens = (h_patches // windows) * (w_patches // windows) + 1 + backbone.num_register_tokens
    patch_projection = backbone.embeddings.patch_embeddings.projection
    patch_macs = (
        h_patches * w_patches * patch_projection.out_channels
        * patch_projection.in_channels * patch * patch
    )
    block_rows = []
    for i, layer in enumerate(backbone.encoder.layer):
        if i > int(backbone.config.out_features[-1][5:]):
            break
        attn = layer.attention.attention
        output = layer.attention.output.dense
        if not hasattr(layer.mlp, "fc1") or not hasattr(layer.mlp, "fc2"):
            raise ValueError(f"Block {i} MLP needs a separate MAC rule for {type(layer.mlp).__name__}")
        if (
            attn.query.out_features != attn.num_attention_heads * attn.qk_head_size
            or attn.key.out_features != attn.query.out_features
            or attn.value.out_features != attn.num_attention_heads * attn.value_head_size
            or output.in_features != attn.value.out_features
            or not (attn.query.in_features == attn.key.in_features == attn.value.in_features == output.out_features)
            or layer.mlp.fc1.in_features != output.out_features
            or layer.mlp.fc1.out_features != layer.mlp.fc2.in_features
            or layer.mlp.fc2.out_features != output.out_features
        ):
            raise ValueError(f"Block {i} has inconsistent projection dimensions")
        global_attention = i not in backbone.config.window_block_indexes
        sequences = 1 if global_attention else windows * windows
        tokens = window_tokens * windows * windows if global_attention else window_tokens
        projection = sequences * tokens * (
            attn.query.in_features * attn.query.out_features
            + attn.key.in_features * attn.key.out_features
            + attn.value.in_features * attn.value.out_features
            + output.in_features * output.out_features
        )
        score = sequences * attn.num_attention_heads * tokens * tokens * attn.qk_head_size
        weighted_value = sequences * attn.num_attention_heads * tokens * tokens * attn.value_head_size
        mlp = sequences * tokens * (layer.mlp.fc1.in_features * layer.mlp.fc1.out_features + layer.mlp.fc2.in_features * layer.mlp.fc2.out_features)
        block_rows.append(
            {"block": i, "global_attention": global_attention, "sequences": sequences,
             "tokens_per_sequence": tokens, "projection_macs": projection,
             "attention_score_macs": score, "weighted_value_macs": weighted_value,
             "mlp_macs": mlp, "total_macs": projection + score + weighted_value + mlp}
        )
    total = patch_macs + sum(row["total_macs"] for row in block_rows)
    return {"image_size": [height, width], "patch_projection_macs": patch_macs,
            "blocks": block_rows, "covered_macs": total, "covered_flops": 2 * total}


def feature_difference(reference: Sequence[torch.Tensor], candidate: Sequence[torch.Tensor]) -> list[dict[str, float | int]]:
    """Compare each image and Encoder output with identical shape and dtype."""
    if len(reference) != len(candidate) or not reference:
        raise ValueError("Expected equal, non-empty Encoder output lists")
    rows = []
    for i, (a, b) in enumerate(zip(reference, candidate)):
        if a.shape != b.shape:
            raise ValueError(f"Encoder output {i} shape differs: {tuple(a.shape)} vs {tuple(b.shape)}")
        if a.dtype != b.dtype:
            raise ValueError(f"Encoder output {i} dtype differs: {a.dtype} vs {b.dtype}")
        if a.ndim < 2 or a.shape[0] == 0:
            raise ValueError(f"Encoder output {i} needs a non-empty batch dimension")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"Encoder output {i} contains non-finite values")
        for image_index in range(a.shape[0]):
            a_image = a[image_index].detach().float().cpu().reshape(-1)
            b_image = b[image_index].detach().float().cpu().reshape(-1)
            error = a_image - b_image
            both_zero = not torch.any(a_image) and not torch.any(b_image)
            cosine = 1.0 if both_zero else torch.nn.functional.cosine_similarity(
                a_image, b_image, dim=0, eps=1e-12
            ).item()
            rows.append({
                "output": i, "image_in_batch": image_index,
                "mae": error.abs().mean().item(),
                "max_abs": error.abs().max().item(),
                "nrmse": (error.square().mean().sqrt() / a_image.square().mean().sqrt().clamp_min(1e-12)).item(),
                "cosine": cosine,
            })
    return rows


@torch.no_grad()
def fold_qk_temperature(layer: nn.Module, original_qk_width: int) -> float:
    """Fold the 1/sqrt(d) attention temperature into Q after QK width pruning.

    Multiplies query weight rows and bias by ``sqrt(new_width / original_width)``
    so that ``Q'K^T / sqrt(new_width) == QK^T / sqrt(original_width)`` exactly.
    Returns the applied factor; returns 1.0 without touching weights when the
    widths already match.
    """
    attn = layer.attention.attention
    if original_qk_width < 1 or attn.qk_head_size < 1:
        raise ValueError("QK widths must be positive")
    factor = math.sqrt(attn.qk_head_size / int(original_qk_width))
    if factor == 1.0:
        return 1.0
    attn.query.weight.mul_(factor)
    if attn.query.bias is not None:
        attn.query.bias.mul_(factor)
    return factor


def build_stage2_dense_model(
    model: nn.Module, stage2_plan: Mapping[int, Mapping[str, object]],
    qk_scale_policy: str,
) -> tuple[list[dict[str, object]], dict[int, float]]:
    """Physically remove Stage 2 QK/V channels and fold the QK temperature.

    ``stage2_plan`` maps 0-based block indices to ``{"qk": per-head keep lists,
    "v": per-head keep lists}``. ``qk_scale_policy`` is
    ``"preserve_original_temperature"`` (fold Q so the softmax temperature is
    unchanged) or ``"rescale_by_new_width"`` (no fold; the forward divides by the
    new width). Returns the prune ledger and per-block fold factors.
    """
    if not isinstance(stage2_plan, Mapping):
        raise ValueError("Stage 2 dense plan must map block indices to qk/v specs")
    for block, spec in stage2_plan.items():
        if not isinstance(spec, Mapping) or set(spec) - {"qk", "v"} or not spec:
            raise ValueError("Stage 2 dense plans may contain nonempty qk/v index lists only")
    if qk_scale_policy not in {"preserve_original_temperature", "rescale_by_new_width"}:
        raise ValueError("qk_scale_policy must be 'preserve_original_temperature' or 'rescale_by_new_width'")
    layers = _backbone(model).encoder.layer
    ledger = prune_encoder(model, stage2_plan)
    folds: dict[int, float] = {}
    for row in ledger:
        block = int(row["block"])
        factor = 1.0
        if (qk_scale_policy == "preserve_original_temperature"
                and int(row["qk_per_head"]) != int(row["old_qk_per_head"])):
            factor = fold_qk_temperature(layers[block], int(row["old_qk_per_head"]))
        folds[block] = factor
    return ledger, folds


def validate_stage2_dense_structure(
    reference_stage1: nn.Module, dense: nn.Module,
    stage1_plan: Mapping[int, Mapping[str, object]],
    stage2_plan: Mapping[int, Mapping[str, object]],
) -> dict[str, object]:
    """Check head counts, planned QK/V/MLP widths, and untouched subsystems."""
    original = _backbone(reference_stage1)
    candidate = _backbone(dense)
    if len(original.encoder.layer) != len(candidate.encoder.layer):
        raise ValueError("Dense Stage 2 model changed the Encoder layer count")
    if original.config.hidden_size != candidate.config.hidden_size:
        raise ValueError("Dense Stage 2 model changed hidden size")
    if original.config.out_features != candidate.config.out_features:
        raise ValueError("Dense Stage 2 model changed its four-output stages")
    mlp_widths, qk_widths, v_widths, head_counts = [], [], [], []
    for block, (source_layer, dense_layer) in enumerate(zip(original.encoder.layer, candidate.encoder.layer)):
        source_attn = source_layer.attention.attention
        dense_attn = dense_layer.attention.attention
        if dense_attn.num_attention_heads != source_attn.num_attention_heads:
            raise ValueError(f"Stage 2 changed the fixed head count at block {block}")
        spec = stage2_plan.get(block, {})
        expected_qk = len(spec["qk"][0]) if "qk" in spec else source_attn.qk_head_size
        expected_v = len(spec["v"][0]) if "v" in spec else source_attn.value_head_size
        if dense_attn.qk_head_size != expected_qk or dense_attn.value_head_size != expected_v:
            raise ValueError(f"Stage 2 dense attention widths differ from the plan at block {block}")
        expected_mlp = stage1_plan.get(block, {}).get(
            "mlp", list(range(source_layer.mlp.fc1.out_features)))
        width = int(dense_layer.mlp.fc1.out_features)
        if width != len(expected_mlp) or dense_layer.mlp.fc2.in_features != width:
            raise ValueError(f"Stage 2 dense MLP width differs from its plan at block {block}")
        head_counts.append(dense_attn.num_attention_heads)
        qk_widths.append(dense_attn.qk_head_size)
        v_widths.append(dense_attn.value_head_size)
        mlp_widths.append(width)
    if hasattr(reference_stage1, "backbone") and hasattr(dense, "backbone"):
        source_wrapper, dense_wrapper = reference_stage1.backbone[0], dense.backbone[0]
        if {key: value.shape for key, value in source_wrapper.projector.state_dict().items()} != {
                key: value.shape for key, value in dense_wrapper.projector.state_dict().items()}:
            raise ValueError("Stage 2 changed Projector structure")
        if hasattr(reference_stage1, "transformer") and hasattr(dense, "transformer"):
            if {key: value.shape for key, value in reference_stage1.transformer.state_dict().items()} != {
                    key: value.shape for key, value in dense.transformer.state_dict().items()}:
                raise ValueError("Stage 2 changed Decoder structure")
    return {"layer_count": len(mlp_widths), "mlp_widths": mlp_widths,
            "head_counts": head_counts, "qk_widths": qk_widths, "v_widths": v_widths}


def truncate_decoder_layers(model: nn.Module, decoder_layers: int) -> int:
    """Truncate the detector decoder in-place to its first ``decoder_layers`` layers."""
    if isinstance(decoder_layers, bool):
        raise ValueError("decoder_layers must be a positive integer")
    target = int(decoder_layers)
    transformer = getattr(model, "transformer", None)
    decoder = getattr(transformer, "decoder", None) if transformer is not None else None
    layers = getattr(decoder, "layers", None) if decoder is not None else None
    if layers is None:
        raise ValueError("Model does not expose transformer.decoder.layers")
    current = len(layers)
    if target < 1 or target > current:
        raise ValueError(f"decoder_layers must be in [1, {current}], got {target}")
    if target < current:
        decoder.layers = nn.ModuleList(list(layers)[:target])
        decoder.num_layers = target
        transformer.dec_layers = target
    return target


def load_stage2_checkpoint(
    path: str,
    model: nn.Module,
    device: torch.device | str,
    require_recovery_epochs: int | None = None,
) -> tuple[nn.Module, dict[str, object]]:
    """Rebuild Stage 1 + Stage 2 dense shapes before strict full-detector loading."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return _restore_stage2_checkpoint(payload, model, device, require_recovery_epochs)


def _restore_stage2_checkpoint(
    payload: object,
    model: nn.Module,
    device: torch.device | str,
    require_recovery_epochs: int | None = None,
) -> tuple[nn.Module, dict[str, object]]:
    payload = _validate_checkpoint_stage(payload, 2, require_recovery_epochs)
    stage1_plan = payload.get("stage1_dense_plan")
    stage2_plan = payload.get("stage2_plan")
    state = payload.get("full_detector_state_dict")
    policy = payload.get("qk_scale_policy")
    if (not isinstance(stage1_plan, Mapping) or not isinstance(stage2_plan, Mapping)
            or not isinstance(state, Mapping)):
        raise ValueError("Stage 2 checkpoint is missing its plans or full detector state")
    normalized_s1 = {int(block): spec for block, spec in stage1_plan.items()}
    normalized_s2 = {int(block): spec for block, spec in stage2_plan.items()}
    if any(set(spec) != {"mlp"} for spec in normalized_s1.values()):
        raise ValueError("Stage 2 checkpoint stage1 plan contains non-MLP pruning actions")
    if any(set(spec) - {"qk", "v"} or not spec for spec in normalized_s2.values()):
        raise ValueError("Stage 2 checkpoint plan may contain nonempty qk/v index lists only")
    backbone = _checkpoint_backbone(model, 2)
    build_stage1_dense_model(model, normalized_s1)
    _ledger, folds = build_stage2_dense_model(model, normalized_s2, policy)
    saved_folds = payload.get("qk_scale_fold")
    if saved_folds is not None:
        if not isinstance(saved_folds, Mapping):
            raise ValueError("Stage 2 checkpoint qk_scale_fold must be a per-block object")
        for block, factor in folds.items():
            saved = saved_folds.get(str(block), saved_folds.get(block))
            if saved is None or abs(float(saved) - factor) > 1e-6:
                raise ValueError(f"Stage 2 checkpoint fold factor differs at block {block}")
    decoder_layers = payload.get("decoder_layers")
    _load_checkpoint_state(model, backbone, state, device,
                           int(decoder_layers) if decoder_layers is not None else None)
    return model, payload


COMPRESSED_ENCODER_STAGES = frozenset({
    "stage1_dense_unrecovered", "stage1_dense_recovered",
    "stage2_dense_unrecovered", "stage2_dense_recovered",
})


def compressed_encoder_stage(payload: object) -> str | None:
    """Return the compressed-encoder stage name, or None for other payloads."""
    if isinstance(payload, Mapping):
        stage = payload.get("stage")
        if stage in COMPRESSED_ENCODER_STAGES:
            return str(stage)
    return None


def load_compressed_encoder_checkpoint(
    path: str,
    model: nn.Module,
    device: torch.device | str,
) -> tuple[nn.Module, dict[str, object]]:
    """Rebuild the recorded dense shapes, then strictly load a stage checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return restore_compressed_encoder_checkpoint(payload, model, device)


def restore_compressed_encoder_checkpoint(
    payload: object,
    model: nn.Module,
    device: torch.device | str,
) -> tuple[nn.Module, dict[str, object]]:
    """Apply an already deserialized checkpoint after reconstructing its topology."""
    stage = compressed_encoder_stage(payload)
    if stage is None:
        raise ValueError("Not a compressed-encoder stage checkpoint")
    if stage.startswith("stage1_"):
        return _restore_stage1_checkpoint(payload, model, device)
    return _restore_stage2_checkpoint(payload, model, device)
