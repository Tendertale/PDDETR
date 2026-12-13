"""Static INT8 (QDQ) quantization for edge-exported RF-DETR ONNX models.

Two variants:
  int8_full    quantize MatMul/Gemm/Conv everywhere except the patch-embed
               Conv, decoder MSDeformAttn sampling_offsets/attention_weights,
               class_embed/bbox_embed and the two-stage enc_out_*_embed heads.
  int8_encoder quantize only MatMul/Gemm under /detector/backbone/backbone.0/encoder/.

Calibration: 256 fixed-seed train2017 images through edge_runtime.preprocess
(identical to the Pi input pipeline).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "rpi5"))

import numpy as np
import onnx
from onnx import helper
import onnxruntime

import edge_runtime
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantizationMode,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.calibrate import CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process

EXCLUDE_SUBSTRINGS_FULL = (
    "patch_embeddings",
    "sampling_offsets",
    "attention_weights",
    "class_embed",
    "bbox_embed",
)
ENCODER_PREFIX = "/backbone/backbone.0/encoder/"
GROUP_SUBSTRINGS = {
    "encoder": "/backbone/backbone.0/encoder/",
    "projector": "/backbone/backbone.0/projector/",
    "decoder": "/transformer/",
}
CONST_PASSTHROUGH_OPS = {
    "Transpose",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "Tile",
    "Expand",
}
ENCODER_ROLE_SUBSTRINGS = {
    "qkv": ("/attention/attention/query/", "/attention/attention/key/",
            "/attention/attention/value/"),
    "o": ("/attention/output/dense/",),
    "fc1": ("/mlp/fc1/",),
    "fc2": ("/mlp/fc2/",),
}


class U8CalibrationReader(CalibrationDataReader):
    """Feeds preprocessed uint8 inputs; supports ORT's strided calibration.

    ORT keeps every collected intermediate tensor in RAM until the merge
    step, so ``CalibStridedMinMax`` bounds peak memory to ``stride`` images by
    calling ``set_range`` per chunk (intermediate_outputs are cleared between
    chunks while histograms accumulate)."""

    def __init__(self, image_paths, res: int, input_name: str):
        self._paths = list(image_paths)
        self._res = int(res)
        self._input_name = input_name
        self._start = 0
        self._end = len(self._paths)
        self._iter = iter(self._paths[self._start : self._end])

    def __len__(self):
        return len(self._paths)

    def set_range(self, start_index: int, end_index: int):
        self._start = int(start_index)
        self._end = int(end_index)
        self._iter = iter(self._paths[self._start : self._end])

    def get_next(self):
        path = next(self._iter, None)
        if path is None:
            return None
        image_u8, _ = edge_runtime.preprocess(path, self._res)
        return {self._input_name: image_u8}

    def rewind(self):
        self._iter = iter(self._paths[self._start : self._end])


def select_calib_images(coco_root: Path, count: int, seed: int) -> list[Path]:
    ann = json.loads((coco_root / "annotations" / "instances_train2017.json").read_text())
    names = sorted(entry["file_name"] for entry in ann["images"])
    picked = random.Random(seed).sample(names, min(count, len(names)))
    return [coco_root / "train2017" / name for name in picked]


def _is_constant_input(tensor_name: str, model: onnx.ModelProto) -> bool:
    """True when ``tensor_name`` is an initializer or produced from one
    through constant passthrough ops (data input only)."""
    inits = {i.name for i in model.graph.initializer}
    producers = {}
    for n in model.graph.node:
        for o in n.output:
            producers[o] = n
    seen = set()
    stack = [tensor_name]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in inits:
            return True
        producer = producers.get(name)
        if producer is None:
            continue
        if producer.op_type == "Constant":
            return True
        if producer.op_type in CONST_PASSTHROUGH_OPS:
            # Follow only the data input (input[0]), never shape/axes/repeats metadata.
            stack.extend(producer.input[:1])
    return False


def _act_act_matmuls(model: onnx.ModelProto) -> list[str]:
    """MatMul nodes with both operands non-constant (QK^T, attn*V)."""
    names = []
    for n in model.graph.node:
        if n.op_type != "MatMul" or len(n.input) < 2:
            continue
        if not _is_constant_input(n.input[0], model) and \
                not _is_constant_input(n.input[1], model):
            names.append(n.name)
    return names


def _quantizable_nodes(model: onnx.ModelProto, op_types):
    return [n for n in model.graph.node if n.op_type in set(op_types)]


def _matmuls_with_high_rank_weights(model: onnx.ModelProto) -> list[str]:
    """MatMul nodes whose constant weight has rank > 2.

    ORT's QLinearMatMul kernel only supports scalar/size-1 weight zero points
    on batched (rank >= 3) B operands, so per-channel quantization of these
    weights produces models that fail at inference time. Exclude them."""
    inits = {i.name: i for i in model.graph.initializer}
    names = []
    for n in model.graph.node:
        if n.op_type != "MatMul" or len(n.input) < 2:
            continue
        w = inits.get(n.input[1])
        if w is not None and len(w.dims) > 2:
            names.append(n.name)
    return names


def _group_of(node_or_name) -> str:
    if isinstance(node_or_name, str):
        node_name = node_or_name
        op_type = ""
    else:
        node_name = node_or_name.name or ""
        op_type = node_or_name.op_type
    if op_type in {"Attention", "QAttention"} or node_name.startswith("Attention_"):
        return "encoder"
    for group, sub in GROUP_SUBSTRINGS.items():
        if sub in node_name:
            return group
    return "other"


def _weight_is_quantized(node: onnx.NodeProto, producers, initializer_names) -> bool:
    """A node's weight is quantized when one of its inputs is produced by a
    DequantizeLinear whose first input is an (INT8) initializer."""
    for tensor in node.input[:2]:
        producer = producers.get(tensor)
        if producer is None or producer.op_type != "DequantizeLinear":
            continue
        if producer.input and producer.input[0] in initializer_names:
            return True
    return False


def _quant_census(model: onnx.ModelProto, op_types) -> dict:
    """Per-group count of weight-quantized vs FP32 MatMul/Gemm/Conv nodes."""
    producers = {}
    for n in model.graph.node:
        for o in n.output:
            producers[o] = n
    initializer_names = {i.name for i in model.graph.initializer}
    census = {}
    for n in model.graph.node:
        if n.op_type not in set(op_types):
            continue
        group = _group_of(n.name)
        bucket = census.setdefault(group, {"quantized": 0, "fp32": 0,
                                           "quantized_names": []})
        if _weight_is_quantized(n, producers, initializer_names):
            bucket["quantized"] += 1
            bucket["quantized_names"].append(n.name)
        else:
            bucket["fp32"] += 1
    return census


def _validate_quantized(model: onnx.ModelProto, op_types, selected_groups,
                        selected_roles) -> dict:
    """Post-quantization sanity checks; returns the census dict.

    Fails (SystemExit) when a rule-excluded node ended up quantized, or a
    selected group/role has zero quantized nodes."""
    census = _quant_census(model, op_types)
    failures = []
    for n in model.graph.node:
        if n.op_type not in set(op_types):
            continue
        if any(s in n.name for s in EXCLUDE_SUBSTRINGS_FULL):
            producers = {}
            for m in model.graph.node:
                for o in m.output:
                    producers[o] = m
            initializer_names = {i.name for i in model.graph.initializer}
            if _weight_is_quantized(n, producers, initializer_names):
                failures.append(f"excluded node was quantized: {n.name}")
    for group in selected_groups or ():
        if census.get(group, {}).get("quantized", 0) == 0:
            failures.append(f"selected group {group!r} has 0 quantized nodes")
    if selected_roles:
        qnames = []
        for bucket in census.values():
            qnames.extend(bucket["quantized_names"])
        for role in selected_roles:
            subs = ENCODER_ROLE_SUBSTRINGS[role]
            if not any(any(s in name for s in subs) for name in qnames):
                failures.append(f"selected encoder role {role!r} has "
                                "0 quantized nodes")
    report = {g: {"quantized": b["quantized"], "fp32": b["fp32"]}
              for g, b in sorted(census.items())}
    if failures:
        raise SystemExit("[quant] validation FAILED:\n  " +
                         "\n  ".join(failures) +
                         f"\n  census: {json.dumps(report)}")
    return report


def _select_dynamic_nodes(model: onnx.ModelProto, groups, roles,
                          include_conv: bool = False,
                          include_attention: bool = False):
    """Select MatMul (and optionally Conv/Attention) nodes for dynamic INT8.

    Running dynamic quantization without ``quant_pre_process`` keeps ``MatMul``
    nodes intact (instead of fusing them into ``Gemm``, which ORT's dynamic
    quantizer skips).
    """
    op_types = ["MatMul"]
    if include_conv:
        op_types.append("Conv")
    if include_attention:
        op_types.append("Attention")
    raw_nodes = _quantizable_nodes(model, op_types)
    act_act = set(_act_act_matmuls(model))
    high_rank = set(_matmuls_with_high_rank_weights(model))
    excluded = sorted(
        {n.name for n in raw_nodes if any(s in n.name for s in EXCLUDE_SUBSTRINGS_FULL)}
        | act_act
        | high_rank
    )
    excluded_set = set(excluded)
    wanted: list[str] = []
    for n in raw_nodes:
        if n.name in excluded_set:
            continue
        group = _group_of(n)
        if groups and group not in groups:
            continue
        if roles and group == "encoder":
            if n.op_type == "Attention":
                if "qkv" not in roles:
                    continue
            elif not any(any(s in n.name for s in ENCODER_ROLE_SUBSTRINGS[r]) for r in roles):
                continue
        wanted.append(n.name)
    return sorted(wanted), excluded, sorted(act_act), sorted(high_rank)


DYNAMIC_QUANTIZED_OPS = {
    "DynamicQuantizeMatMul",
    "MatMulInteger",
    "MatMulIntegerToFloat",
    "ConvInteger",
    "QAttention",
}


def _dynamic_census(qmodel: onnx.ModelProto) -> dict:
    """Count dynamically quantized vs remaining FP32 MatMul/Gemm/Conv/Attention ops."""
    census = {}
    for n in qmodel.graph.node:
        if n.op_type not in ({"MatMul", "Gemm", "Conv", "Attention"} | DYNAMIC_QUANTIZED_OPS):
            continue
        group = _group_of(n)
        bucket = census.setdefault(group, {"quantized": 0, "fp32": 0})
        if n.op_type in DYNAMIC_QUANTIZED_OPS:
            bucket["quantized"] += 1
        else:
            bucket["fp32"] += 1
    return {g: b for g, b in sorted(census.items())}


def _op_expectation(spec: str) -> tuple[str, str, int]:
    match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)(>=|=)([0-9]+)", spec)
    if match is None:
        raise argparse.ArgumentTypeError("expected OP=COUNT or OP>=COUNT")
    name, comparison, count = match.groups()
    return name, comparison, int(count)


def _validate_dynamic_quantized(qmodel: onnx.ModelProto, selected_groups,
                                expected_ops=()) -> dict:
    failures = []
    counts = Counter(node.op_type for node in qmodel.graph.node)
    for op, comparison, expected in expected_ops:
        count = counts[op]
        if (comparison == "=" and count != expected) or (comparison == ">=" and count < expected):
            failures.append(f"expected {op}{comparison}{expected}, found {count}")

    producers = {out: node for node in qmodel.graph.node for out in node.output}
    int8_weights = {i.name for i in qmodel.graph.initializer
                    if i.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)}
    for node in qmodel.graph.node:
        if not any(part in node.name for part in EXCLUDE_SUBSTRINGS_FULL):
            continue
        if (node.op_type in DYNAMIC_QUANTIZED_OPS or node.op_type.startswith("QLinear")
                or node.op_type in {"QGemm", "QuantizeLinear", "DynamicQuantizeLinear"}
                or _weight_is_quantized(node, producers, int8_weights)):
            failures.append(f"sensitive layer was quantized: {node.name}")
    census = _dynamic_census(qmodel)
    for group in selected_groups or ():
        if census.get(group, {}).get("quantized", 0) == 0:
            failures.append(f"selected group {group!r} has 0 dynamically quantized nodes")
    if failures:
        raise SystemExit("[quant] dynamic validation FAILED:\n  " + "\n  ".join(failures))
    return census


@contextlib.contextmanager
def _in_memory_quantizer_shape_infer():
    """Keep ONNXQuantizer shape inference in memory for custom ``com.microsoft`` ops."""
    from onnxruntime.quantization import base_quantizer as ort_bqmod
    from onnxruntime.quantization import onnx_quantizer as ort_qmod
    from onnxruntime.quantization import quant_utils

    orig_bq = ort_bqmod.save_and_reload_model_with_shape_infer
    orig_oq = ort_qmod.save_and_reload_model_with_shape_infer
    orig_qu = quant_utils.save_and_reload_model_with_shape_infer
    noop = lambda m: m  # noqa: E731
    ort_bqmod.save_and_reload_model_with_shape_infer = noop
    ort_qmod.save_and_reload_model_with_shape_infer = noop
    quant_utils.save_and_reload_model_with_shape_infer = noop
    try:
        yield
    finally:
        ort_bqmod.save_and_reload_model_with_shape_infer = orig_bq
        ort_qmod.save_and_reload_model_with_shape_infer = orig_oq
        quant_utils.save_and_reload_model_with_shape_infer = orig_qu


def _apply_vit_fusion_for_dynamic(model: onnx.ModelProto, mode: str,
                                  *, num_heads: int = 6,
                                  hidden_size: int = 384) -> tuple[onnx.ModelProto, dict]:
    """Run ORT transformer fusion directly without ORT's basic MatMul->Gemm pass.

    Using ``optimize_by_fusion`` keeps linear layers as ``MatMul + Add`` so
    dynamic INT8 quantization still covers encoder linears after fusion, while
    activating ``SkipLayerNormalization``, ``BiasGelu``, and optional ``Attention``.
    """
    from onnxruntime.transformers import optimizer as ort_opt
    from onnxruntime.transformers.fusion_options import FusionOptions
    from onnxruntime.transformers.shape_infer_helper import SymbolicShapeInference

    nodes_before = len(model.graph.node)
    opts = FusionOptions("vit")
    opts.enable_attention = mode == "full"
    opt = ort_opt.optimize_by_fusion(
        onnx.ModelProto.FromString(model.SerializeToString()),
        model_type="vit",
        num_heads=int(num_heads),
        hidden_size=int(hidden_size),
        optimization_options=opts,
    )
    fused = opt.model
    if not any(op.domain == "com.microsoft" for op in fused.opset_import):
        fused.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    fused = SymbolicShapeInference.infer_shapes(
        fused, int_max=2**31 - 1, auto_merge=True, guess_output_rank=True, verbose=0
    )
    op_counts = Counter(n.op_type for n in fused.graph.node)
    stats = {
        "mode": mode,
        "nodes_before": nodes_before,
        "nodes_after": len(fused.graph.node),
        "fused_attention_nodes": int(op_counts.get("Attention", 0)),
        "fused_skiplayernorm_nodes": int(op_counts.get("SkipLayerNormalization", 0)),
        "fused_biasgelu_nodes": int(op_counts.get("BiasGelu", 0)),
    }
    return fused, stats


def _size_meta(src_path: Path, out_path: Path) -> dict:
    src_bytes = src_path.stat().st_size
    out_bytes = out_path.stat().st_size
    reduction = (round((1.0 - out_bytes / src_bytes) * 100.0, 2)
                 if src_bytes > 0 else 0.0)
    return {
        "source_file_size_bytes": src_bytes,
        "file_size_bytes": out_bytes,
        "size_reduction_pct": reduction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="output .onnx path")
    parser.add_argument("--meta", type=Path, default=None,
                        help="quant_meta.json path (default: next to --out)")
    parser.add_argument("--variant",
                        choices=["int8_full", "int8_encoder", "int8_dynamic"],
                        default=None)
    parser.add_argument("--groups", type=str, default=None,
                        help="comma list of encoder,projector,decoder; "
                             "quantize MatMul/Gemm/Conv only in those groups")
    parser.add_argument("--encoder-roles", type=str, default=None,
                        help="comma list of qkv,o,fc1,fc2; restrict encoder "
                             "quantization to these roles (requires encoder "
                             "in --groups)")
    parser.add_argument("--dynamic-per-channel", action="store_true",
                        help="enable per-channel weights in int8_dynamic mode "
                             "(recommended on ARMv8.2 Cortex-A76 for highest AP/speed)")
    parser.add_argument("--dynamic-include-conv", action="store_true",
                        help="also quantize non-excluded Conv nodes (ConvInteger) "
                             "in int8_dynamic mode")
    parser.add_argument("--vit-fusion",
                        choices=["none", "ln_gelu", "full"], default="none",
                        help="offline ORT ViT fusion before int8_dynamic: "
                             "'none' (raw MatMul), 'ln_gelu' (SkipLN+BiasGelu), "
                             "'full' (SkipLN+BiasGelu+Attention)")
    parser.add_argument("--quantize-attention", action="store_true",
                        help="include fused com.microsoft.Attention nodes "
                             "(QAttention) when --vit-fusion full is enabled")
    parser.add_argument("--expect-op-count", action="append", type=_op_expectation, default=[],
                        metavar="OP=COUNT",
                        help="assert a dynamic INT8 operator count (OP=COUNT or OP>=COUNT, repeatable)")
    parser.add_argument("--act-type", choices=["u8", "s8"], default="u8",
                        help="activation quantization type for static QDQ: "
                             "u8 (QUInt8 asymmetric) or s8 (QInt8 symmetric)")
    parser.add_argument("--check", type=Path, default=None, metavar="ONNX",
                        help="only run the weight-quantization census on an "
                             "existing model and exit")
    parser.add_argument("--skip-act-act", action="store_true",
                        help="exclude MatMul nodes whose both inputs are "
                             "non-constant (QK^T, attn*V style)")
    parser.add_argument("--coco-root", type=Path, default=None)
    parser.add_argument("--res", type=int, default=None)
    parser.add_argument("--calib-images", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--calibrate-method",
                        choices=["Percentile", "Entropy", "MinMax"],
                        default="Percentile")
    parser.add_argument("--calib-stride", type=int, default=16,
                        help="CalibStridedMinMax chunk size; bounds calibration "
                             "peak memory to ~stride images' activations. "
                             "Must divide --calib-images.")
    args = parser.parse_args()

    from onnxruntime.quantization import QuantFormat

    op_types = (["MatMul", "Gemm"] if args.variant == "int8_encoder"
                else ["MatMul", "Gemm", "Conv"])

    if args.expect_op_count and args.variant != "int8_dynamic":
        parser.error("--expect-op-count requires --variant int8_dynamic")
    if args.check is not None:
        checked = onnx.load(str(args.check))
        if args.variant == "int8_dynamic":
            onnx.checker.check_model(checked)
            census = _validate_dynamic_quantized(checked, (), args.expect_op_count)
            print(json.dumps(census, indent=2))
            return
        census = _quant_census(checked, op_types)
        print(json.dumps(
            {g: {"quantized": b["quantized"], "fp32": b["fp32"]}
             for g, b in sorted(census.items())}, indent=2))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(args.onnx))
    input_name = model.graph.input[0].name

    groups = None
    if args.groups:
        groups = [g.strip() for g in args.groups.split(",") if g.strip()]
        unknown = set(groups) - set(GROUP_SUBSTRINGS)
        if unknown:
            parser.error(f"unknown groups: {sorted(unknown)}")
        if args.variant != "int8_dynamic":
            args.variant = "int8_groups"
    roles = None
    if args.encoder_roles:
        roles = [r.strip() for r in args.encoder_roles.split(",") if r.strip()]
        unknown = set(roles) - set(ENCODER_ROLE_SUBSTRINGS)
        if unknown:
            parser.error(f"unknown encoder roles: {sorted(unknown)}")
        if not groups or "encoder" not in groups:
            parser.error("--encoder-roles requires 'encoder' in --groups")
    if args.variant is None:
        parser.error("need --variant or --groups")

    if args.quantize_attention and args.vit_fusion != "full":
        parser.error("--quantize-attention requires --vit-fusion full")
    if args.variant == "int8_dynamic":
        fusion_stats = None
        work_model = model
        if args.vit_fusion != "none":
            work_model, fusion_stats = _apply_vit_fusion_for_dynamic(
                model, args.vit_fusion
            )
            print(f"[quant] vit fusion ({args.vit_fusion}): {json.dumps(fusion_stats)}",
                  flush=True)

        dynamic_op_types = ["MatMul"]
        if args.dynamic_include_conv:
            dynamic_op_types.append("Conv")
        if args.quantize_attention:
            dynamic_op_types.append("Attention")

        nodes_to_quantize, excluded, act_act, high_rank = _select_dynamic_nodes(
            work_model, groups, roles,
            include_conv=args.dynamic_include_conv,
            include_attention=bool(args.quantize_attention),
        )
        if not nodes_to_quantize:
            raise RuntimeError(
                f"int8_dynamic matched 0 {'/'.join(dynamic_op_types)} nodes"
            )
        per_channel = bool(args.dynamic_per_channel)
        print(f"[quant] quantize_dynamic vit_fusion={args.vit_fusion} "
              f"per_channel={per_channel} op_types={dynamic_op_types} "
              f"include={len(nodes_to_quantize)} exclude={len(excluded)}",
              flush=True)
        with tempfile.TemporaryDirectory(prefix=".int8-quant-", dir=args.out.parent) as staging:
            candidate = Path(staging) / args.out.name
            if args.vit_fusion == "none":
                quantize_dynamic(
                    str(args.onnx),
                    str(candidate),
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    reduce_range=False,
                    op_types_to_quantize=dynamic_op_types,
                    nodes_to_quantize=nodes_to_quantize,
                )
            else:
                from onnxruntime.quantization.onnx_quantizer import ONNXQuantizer

                with _in_memory_quantizer_shape_infer():
                    quantizer = ONNXQuantizer(
                        model=onnx.ModelProto.FromString(work_model.SerializeToString()),
                        per_channel=per_channel,
                        reduce_range=False,
                        mode=QuantizationMode.IntegerOps,
                        static=False,
                        weight_qType=QuantType.QInt8,
                        activation_qType=QuantType.QUInt8,
                        tensors_range=None,
                        nodes_to_quantize=nodes_to_quantize,
                        nodes_to_exclude=[],
                        op_types_to_quantize=dynamic_op_types,
                        extra_options={},
                    )
                    quantizer.quantize_model()
                    onnx.save(quantizer.model.model, str(candidate))

            qmodel = onnx.load(str(candidate))
            onnx.checker.check_model(qmodel)
            validation = _validate_dynamic_quantized(
                qmodel, groups or ["encoder", "decoder"], args.expect_op_count
            )
            candidate.replace(args.out)
        print(f"[quant] dynamic validation census: {json.dumps(validation)}", flush=True)
        histogram = Counter(n.op_type for n in qmodel.graph.node)
        meta = {
            "variant": "int8_dynamic",
            "ort_version": onnxruntime.__version__,
            "source_onnx": str(args.onnx),
            "quant_format": (
                "DynamicQuantizeMatMul" if args.vit_fusion == "none"
                else "MatMulInteger+ViTFusion"
            ),
            "weight_type": "QInt8",
            "per_channel": per_channel,
            "reduce_range": False,
            "op_types": dynamic_op_types,
            "dynamic_include_conv": bool(args.dynamic_include_conv),
            "vit_fusion": args.vit_fusion,
            "quantize_attention": bool(args.quantize_attention),
            "vit_fusion_stats": fusion_stats,
            "groups": groups,
            "encoder_roles": roles,
            "skip_act_act": True,
            "act_act_excluded": act_act,
            "high_rank_weight_excluded": high_rank,
            "excluded_nodes": excluded,
            "excluded_count": len(excluded),
            "included_count": len(nodes_to_quantize),
            "quant_census": validation,
            "operator_assertions": [f"{op}{comparison}{count}" for op, comparison, count in args.expect_op_count],
            "sensitive_quantized_nodes": 0,
            "op_histogram": dict(histogram),
            **_size_meta(args.onnx, args.out),
        }
        meta_path = args.meta or args.out.with_suffix(".quant_meta.json")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[quant] wrote {args.out} ({meta['file_size_bytes'] / 1e6:.1f} MB) "
              f"DynamicQuantizeMatMul={histogram.get('DynamicQuantizeMatMul', 0)} "
              f"MatMulInteger={histogram.get('MatMulInteger', 0)} "
              f"QAttention={histogram.get('QAttention', 0)} "
              f"ConvInteger={histogram.get('ConvInteger', 0)}",
              flush=True)
        return

    if args.coco_root is None or args.res is None:
        parser.error("--coco-root and --res are required for static quantization")

    pre_path = args.out.with_suffix(".pre.onnx")
    print(f"[quant] quant_pre_process -> {pre_path}", flush=True)
    quant_pre_process(str(args.onnx), str(pre_path), skip_symbolic_shape=False,
                      skip_optimization=False)
    pre_model = onnx.load(str(pre_path))

    # All name-based selection must happen on the PRE-PROCESSED model:
    # quant_pre_process renames nodes (e.g. MatMul+Add fusion creates
    # ".../MatMul/MatMulAddFusion"), so names from the source model silently
    # fail to match.
    rule_excluded = sorted(
        n.name for n in _quantizable_nodes(pre_model, op_types)
        if any(s in n.name for s in EXCLUDE_SUBSTRINGS_FULL))

    # constant folding during pre-process can turn dynamic MatMul B inputs
    # into rank>2 initializers (decoder self_attn V proj); per-channel
    # quantization of those makes QLinearMatMul fail at run time.
    high_rank = _matmuls_with_high_rank_weights(pre_model)
    act_act = _act_act_matmuls(pre_model) if args.skip_act_act else []
    excluded = sorted(set(rule_excluded) | set(high_rank) | set(act_act))
    if high_rank:
        print(f"[quant] +{len(high_rank)} rank>2-weight MatMuls excluded: "
              f"{high_rank}", flush=True)
    if act_act:
        print(f"[quant] +{len(act_act)} act*act MatMuls excluded "
              f"(--skip-act-act): {act_act}", flush=True)

    if groups and "encoder" in groups:
        enc0 = sorted(
            n.name for n in _quantizable_nodes(pre_model, op_types)
            if "/encoder/" in n.name and "layer.0/" in n.name)
        print(f"[quant] encoder layer.0 quantizable nodes ({len(enc0)}):",
              flush=True)
        for name in enc0:
            print(f"    {name}", flush=True)

    nodes_to_quantize = None
    nodes_to_exclude = None
    group_counts = None
    role_counts = None
    if args.variant == "int8_encoder":
        nodes_to_quantize = sorted(
            n.name for n in _quantizable_nodes(pre_model, op_types)
            if ENCODER_PREFIX in n.name and n.name not in set(excluded))
        if not nodes_to_quantize:
            raise RuntimeError(
                f"int8_encoder matched 0 nodes under {ENCODER_PREFIX}; "
                "check the ONNX node naming")
    elif args.variant == "int8_groups":
        group_counts = {}
        for g in groups:
            group_counts[g] = len([
                n for n in _quantizable_nodes(pre_model, op_types)
                if GROUP_SUBSTRINGS[g] in n.name])
        print(f"[quant] group node counts: {group_counts}", flush=True)
        zero = [g for g, c in group_counts.items() if c == 0]
        if zero:
            raise SystemExit(
                f"groups {zero} matched 0 quantizable nodes under "
                f"{[GROUP_SUBSTRINGS[g] for g in zero]}; check node naming")
        wanted = set()
        for n in _quantizable_nodes(pre_model, op_types):
            if not any(GROUP_SUBSTRINGS[g] in n.name for g in groups):
                continue
            if roles and "encoder" in groups and \
                    GROUP_SUBSTRINGS["encoder"] in n.name and \
                    not any(any(s in n.name for s in ENCODER_ROLE_SUBSTRINGS[r])
                            for r in roles):
                continue
            wanted.add(n.name)
        if roles:
            role_counts = {}
            for r in roles:
                subs = ENCODER_ROLE_SUBSTRINGS[r]
                role_counts[r] = len([
                    n for n in wanted
                    if GROUP_SUBSTRINGS["encoder"] in n and
                    any(s in n for s in subs)])
            print(f"[quant] encoder role node counts: {role_counts}",
                  flush=True)
            zero = [r for r, c in role_counts.items() if c == 0]
            if zero:
                raise SystemExit(
                    f"encoder roles {zero} matched 0 nodes; check naming")
        nodes_to_quantize = sorted(wanted - set(excluded))
    else:  # int8_full
        nodes_to_exclude = excluded

    calib_paths = select_calib_images(args.coco_root, args.calib_images, args.seed)
    reader = U8CalibrationReader(calib_paths, args.res, input_name)
    method = {"Percentile": CalibrationMethod.Percentile,
              "Entropy": CalibrationMethod.Entropy,
              "MinMax": CalibrationMethod.MinMax}[args.calibrate_method]
    act_is_s8 = args.act_type == "s8"
    act_type = QuantType.QInt8 if act_is_s8 else QuantType.QUInt8
    act_type_name = "QInt8" if act_is_s8 else "QUInt8"
    act_symmetric = act_is_s8
    print(f"[quant] quantize_static variant={args.variant} act={act_type_name} "
          f"method={args.calibrate_method} calib={len(calib_paths)} imgs "
          f"exclude={len(nodes_to_exclude or [])} include={len(nodes_to_quantize or [])}",
          flush=True)
    quantize_static(
        str(pre_path),
        str(args.out),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=act_type,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        calibrate_method=method,
        op_types_to_quantize=op_types,
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
        extra_options={"ActivationSymmetric": act_symmetric,
                       "WeightSymmetric": True,
                       "CalibStridedMinMax": args.calib_stride},
    )
    pre_path.unlink(missing_ok=True)

    qmodel = onnx.load(str(args.out))
    onnx.checker.check_model(qmodel)
    selected = (groups if args.variant == "int8_groups"
                else (["encoder"] if args.variant == "int8_encoder"
                      else list(GROUP_SUBSTRINGS)))
    validation = _validate_quantized(qmodel, op_types, selected, roles)
    print(f"[quant] validation census: {json.dumps(validation)}", flush=True)
    histogram = Counter(n.op_type for n in qmodel.graph.node)
    qdq_count = sum(histogram[k] for k in ("QuantizeLinear", "DequantizeLinear"))
    meta = {
        "variant": args.variant,
        "ort_version": onnxruntime.__version__,
        "source_onnx": str(args.onnx),
        "quant_format": "QDQ",
        "activation_type": act_type_name,
        "activation_symmetric": act_symmetric,
        "weight_type": "QInt8",
        "per_channel": True,
        "reduce_range": False,
        "calibrate_method": args.calibrate_method,
        "calib_images": len(calib_paths),
        "calib_seed": args.seed,
        "calib_stride": args.calib_stride,
        "op_types": op_types,
        "groups": groups,
        "group_node_counts": group_counts,
        "encoder_roles": roles,
        "encoder_role_node_counts": role_counts,
        "skip_act_act": bool(args.skip_act_act),
        "act_act_excluded": act_act,
        "high_rank_weight_excluded": high_rank,
        "excluded_nodes": excluded,
        "excluded_count": len(excluded),
        "included_count": len(nodes_to_quantize or []),
        "qdq_node_count": int(qdq_count),
        "quant_census": validation,
        "op_histogram": dict(histogram),
        **_size_meta(args.onnx, args.out),
    }
    meta_path = args.meta or args.out.with_suffix(".quant_meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[quant] wrote {args.out} ({meta['file_size_bytes'] / 1e6:.1f} MB) "
          f"qdq_nodes={qdq_count}", flush=True)


if __name__ == "__main__":
    main()
