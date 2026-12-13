"""FP16 cast diagnosis for an edge-exported ONNX model (diagnostic only).

Converts FP32 -> FP16 via onnxconverter_common (installed into a local pydeps
dir, never into the conda env), then for both precisions:
  * counts Cast nodes + op histogram in the original and ORT-optimized graphs
  * profiles 50 forward runs and reports Cast time share
  * compares forward latency (server, 4 threads)
Writes fp16_cast_report.json and the FP16 model into --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy" / "rpi5"))

import numpy as np
import onnx

import edge_runtime

OP_BLOCK_LIST = [
    "LayerNormalization",
    "Softmax",
    "GridSample",
    "ReduceMean",
    "Pow",
    "Sqrt",
    "Exp",
    "Erf",
    "Div",
    "TopK",
]
PROFILE_ITERS = 50


def ensure_occ(pydeps: Path) -> None:
    if (pydeps / "onnxconverter_common").exists():
        return
    pydeps.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--target",
         str(pydeps), "onnxconverter-common"],
        check=True)
    # float16 converter needs packaging + protobuf at runtime; they ship with
    # onnx/onnxruntime already, so --no-deps is enough.


def _is_occ_boundary_cast(name: str) -> bool:
    leaf = name.rsplit("/", 1)[-1]
    return ("_input_cast" in leaf) or ("_output_cast" in leaf)


def _fix_fp16_cast_boundaries(model: onnx.ModelProto) -> int:
    """Flip pre-existing Cast(to=float) nodes to float16 when every consumer is
    in the fp16 domain (not a blocked op and not an occ-inserted boundary
    cast). occ leaves such casts at fp32, producing mixed-type consumers."""
    blocked = {n.name for n in model.graph.node if n.op_type in set(OP_BLOCK_LIST)}
    flipped = 0
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        to_attr = next((a.i for a in node.attribute if a.name == "to"), None)
        if to_attr != onnx.TensorProto.FLOAT:
            continue
        consumers = [c for c in model.graph.node if node.output[0] in c.input]
        if not consumers:
            continue  # graph output: keep fp32
        if all(c.name not in blocked and not _is_occ_boundary_cast(c.name)
               for c in consumers):
            for attr in node.attribute:
                if attr.name == "to":
                    attr.i = onnx.TensorProto.FLOAT16
                    flipped += 1
    return flipped


def convert_to_fp16(onnx_path: Path, out_path: Path, pydeps: Path) -> Path:
    sys.path.insert(0, str(pydeps))
    from onnxconverter_common import float16

    model = onnx.load(str(onnx_path))
    fp16 = float16.convert_float_to_float16(
        model, keep_io_types=True, op_block_list=OP_BLOCK_LIST,
        disable_shape_infer=False)
    _ = out_path  # save happens after the boundary fix below
    # occ's internal shape inference leaves stale value_info types that
    # disagree with cast boundaries (ORT rejects them at load); ORT re-infers
    # types on session creation, so drop them.
    del fp16.graph.value_info[:]
    _fix_fp16_cast_boundaries(fp16)
    onnx.save(fp16, str(out_path))
    onnx.save(fp16, str(out_path))
    onnx.checker.check_model(fp16)
    return out_path


def op_histogram(path: Path) -> dict:
    model = onnx.load(str(path))
    return dict(Counter(n.op_type for n in model.graph.node))


def optimized_graph_stats(model_path: Path, cache_path: Path) -> dict:
    session = edge_runtime.make_session(
        model_path, threads=4, opt_level="extended", optimized_cache=cache_path)
    del session
    hist = op_histogram(cache_path)
    return {"optimized_op_histogram": hist,
            "optimized_cast_count": hist.get("Cast", 0)}


def profile_model(model_path: Path, image_u8: np.ndarray, threads: int,
                  tag: str) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_profiling = True
    session = ort.InferenceSession(str(model_path), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    for _ in range(5):
        session.run(None, {name: image_u8})
    import time

    lat = []
    for _ in range(PROFILE_ITERS):
        t0 = time.perf_counter()
        session.run(None, {name: image_u8})
        lat.append((time.perf_counter() - t0) * 1000)
    profile_path = Path(session.end_profiling())
    events = json.loads(profile_path.read_text())
    profile_path.unlink(missing_ok=True)

    per_op = defaultdict(float)
    per_node = defaultdict(float)
    cast_time = 0.0
    total_kernel = 0.0
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if str(ev.get("cat", "")).lower() not in ("kernel", "node"):
            continue
        dur = float(ev.get("dur", 0))
        op = ev.get("args", {}).get("op_name") or (
            str(ev.get("name", "?")).removesuffix("_kernel_time").rsplit("/", 1)[-1])
        per_op[op] += dur
        per_node[str(ev.get("name", "?")).removesuffix("_kernel_time")] += dur
        total_kernel += dur
        if op == "Cast":
            cast_time += dur
    top = sorted(per_op.items(), key=lambda kv: -kv[1])[:20]
    top_nodes = sorted(per_node.items(), key=lambda kv: -kv[1])[:15]
    return {
        "tag": tag,
        "forward_mean_ms": float(np.mean(lat)),
        "forward_p50_ms": float(np.median(lat)),
        "profile_iters": PROFILE_ITERS,
        "cast_time_share": (cast_time / total_kernel) if total_kernel else 0.0,
        "cast_time_us_total": cast_time,
        "total_kernel_us_total": total_kernel,
        "top_ops_by_time": [{"op": k, "us": v} for k, v in top],
        "top_nodes_by_time": [{"node": k, "us": v} for k, v in top_nodes],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True, help="FP32 edge ONNX")
    parser.add_argument("--out", type=Path, required=True, help="output dir")
    parser.add_argument("--refs", type=Path, required=True, help="refs.npz for input")
    parser.add_argument("--pydeps", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    ensure_occ(args.pydeps)
    fp16_path = args.out / "model_fp16.onnx"
    print(f"[fp16] converting {args.onnx} -> {fp16_path}", flush=True)
    convert_to_fp16(args.onnx, fp16_path, args.pydeps)

    refs = np.load(args.refs)
    image_u8 = np.ascontiguousarray(refs["inputs"][:1])

    report = {"source": str(args.onnx), "fp16_model": str(fp16_path),
              "op_block_list": OP_BLOCK_LIST, "threads": args.threads}
    for tag, path in (("fp32", args.onnx), ("fp16", fp16_path)):
        hist = op_histogram(path)
        opt_cache = args.out / f"opt_{tag}.onnx"
        opt = optimized_graph_stats(path, opt_cache)
        prof = profile_model(path, image_u8, args.threads, tag)
        report[tag] = {
            "file_size_bytes": Path(path).stat().st_size,
            "original_op_histogram": hist,
            "original_cast_count": hist.get("Cast", 0),
            **opt,
            "profile": prof,
        }
        print(f"[fp16] {tag}: casts(orig)={hist.get('Cast', 0)} "
              f"casts(opt)={opt['optimized_cast_count']} "
              f"cast_share={prof['cast_time_share']:.3f} "
              f"mean={prof['forward_mean_ms']:.2f} ms", flush=True)

    fp32_ms = report["fp32"]["profile"]["forward_mean_ms"]
    fp16_ms = report["fp16"]["profile"]["forward_mean_ms"]
    report["fp16_vs_fp32_latency_ratio"] = fp16_ms / fp32_ms if fp32_ms else None
    (args.out / "fp16_cast_report.json").write_text(json.dumps(report, indent=2))
    print(f"[fp16] report -> {args.out / 'fp16_cast_report.json'} "
          f"ratio={report['fp16_vs_fp32_latency_ratio']:.3f}", flush=True)


if __name__ == "__main__":
    main()
