"""Benchmark harness for RF-DETR edge ONNX models (Raspberry Pi 5 / ORT CPU).

Parent process iterates models.json and runs each model in a dedicated
subprocess so peak RSS is measured cleanly. Per model it records:
  1. consistency vs refs.npz (max abs diff, top-100 match rate; informational
     for int8/fp16, no gate)
  2. forward latency (pre-loaded input, session.run only)
  3. e2e_serial: decode + preprocess + run + postprocess per image
  4. e2e_pipelined: same with a pinned Prefetcher reader thread
  5. peak RSS (VmHWM), session-create time, model size
  6. SoC temperature / throttle flags / cpufreq before and after
Outputs bench_summary.json + bench_summary.md in --out.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gc
import io
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import cv2
import numpy as np

cv2.setNumThreads(1)

import edge_runtime

try:
    _INITIAL_AFFINITY = sorted(os.sched_getaffinity(0))
except (AttributeError, OSError):
    _INITIAL_AFFINITY = None


def _resolve_thread_cores(threads: int, worker_cores):
    """Pin ORT to ``worker_cores[:threads]`` while it fits; else reset to initial full mask."""
    if worker_cores and int(threads) <= len(worker_cores):
        return list(worker_cores[: int(threads)])
    if _INITIAL_AFFINITY is not None:
        edge_runtime.pin_process(_INITIAL_AFFINITY)
    return None

SCORE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.99


# ------------------------------- worker side -------------------------------

def _stats(samples):
    ordered = sorted(samples)
    n = len(ordered)
    def pct(q):
        return ordered[min(n - 1, max(0, int(round(q * (n - 1)))))]
    return {
        "mean_ms": statistics.mean(samples),
        "p50_ms": statistics.median(samples),
        "p90_ms": pct(0.90),
        "p95_ms": pct(0.95),
        "min_ms": ordered[0],
        "count": n,
    }


def _peak_rss_kb():
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmHWM"):
                    return int(line.split()[1])
    except OSError:
        pass
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _read_int(path: Path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _soc_status():
    def _cmd(argv):
        try:
            return subprocess.check_output(argv, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    temp_raw = _cmd(["vcgencmd", "measure_temp"])
    temp, temp_source = None, None
    if temp_raw and "=" in temp_raw:
        try:
            temp = float(temp_raw.split("=", 1)[1].split("'")[0])
            temp_source = "vcgencmd"
        except ValueError:
            temp = None
    if temp is None:
        tz = _read_int(Path("/sys/class/thermal/thermal_zone0/temp"))
        if tz is not None:
            temp = round(tz / 1000.0, 2)
            temp_source = "thermal_zone0"

    freq = _read_int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"))
    cpu_freqs = {}
    cpu_root = Path("/sys/devices/system/cpu")
    if cpu_root.is_dir():
        for p in sorted(cpu_root.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
            val = _read_int(p)
            if val is not None:
                cpu_freqs[p.parents[1].name] = val

    governor = None
    for gov_path in (
        Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor"),
        Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    ):
        try:
            governor = gov_path.read_text().strip()
            break
        except OSError:
            pass

    throttled = _cmd(["vcgencmd", "get_throttled"])
    vcio_path = Path("/dev/vcio")
    vcio_readable = os.access(vcio_path, os.R_OK) if vcio_path.exists() else None
    return {
        "temp_c": temp,
        "temp_source": temp_source,
        "throttled": throttled,
        "vcio_readable": vcio_readable,
        "cpu0_freq_khz": freq,
        "cpu_freqs_khz": cpu_freqs or None,
        "governor": governor,
    }


def _iou_xyxy(a, b):
    ix1 = np.maximum(a[0], b[:, 0])
    iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2])
    iy2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _top_dets(boxes, logits, k):
    prob = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))
    flat = prob.reshape(-1).astype(np.float32)
    k = min(k, flat.shape[0])
    part = np.argpartition(-flat, k - 1)[:k]
    top = part[np.argsort(-flat[part])]
    scores = flat[top]
    num_classes = logits.shape[-1]
    query_idx = top // num_classes
    labels = top % num_classes
    cx, cy, w, h = boxes[0, query_idx].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)
    return labels, xyxy, scores


def _consistency(session, refs_path):
    refs = np.load(refs_path)
    inputs = refs["inputs"]
    ref_boxes = refs["ref_boxes"]
    ref_logits = refs["ref_logits"]
    ort_boxes, ort_logits = [], []
    for i in range(inputs.shape[0]):
        boxes, logits = edge_runtime.run_ortvalue(session, inputs[i:i + 1])
        ort_boxes.append(boxes[0])
        ort_logits.append(logits[0])
    ort_boxes = np.stack(ort_boxes)
    ort_logits = np.stack(ort_logits)
    thresholds = (IOU_THRESHOLD, 0.75, 0.50)
    matched_counts = {t: 0 for t in thresholds}
    total_checked = 0
    for i in range(inputs.shape[0]):
        ref_labels, ref_xyxy, ref_scores = _top_dets(
            ref_boxes[i:i + 1], ref_logits[i:i + 1], 100)
        ort_labels, ort_xyxy, _ = _top_dets(
            ort_boxes[i:i + 1], ort_logits[i:i + 1], 100)
        keep = ref_scores > SCORE_THRESHOLD
        total_checked += int(keep.sum())
        for label, box in zip(ref_labels[keep], ref_xyxy[keep]):
            same = ort_labels == label
            if not same.any():
                continue
            max_iou = float(_iou_xyxy(box, ort_xyxy[same]).max())
            for thresh in thresholds:
                if max_iou > thresh:
                    matched_counts[thresh] += 1
    r_flat = ref_logits.reshape(-1).astype(np.float64)
    o_flat = ort_logits.reshape(-1).astype(np.float64)
    logits_r = (
        float(np.corrcoef(r_flat, o_flat)[0, 1])
        if np.std(r_flat) > 0 and np.std(o_flat) > 0 else 1.0
    )
    return {
        "boxes_max_abs_diff": float(np.abs(ref_boxes - ort_boxes).max()),
        "logits_max_abs_diff": float(np.abs(ref_logits - ort_logits).max()),
        "logits_pearson_r": logits_r,
        "match_rate_overall": (matched_counts[IOU_THRESHOLD] / total_checked) if total_checked else 1.0,
        "match_rate_iou75": (matched_counts[0.75] / total_checked) if total_checked else 1.0,
        "match_rate_iou50": (matched_counts[0.50] / total_checked) if total_checked else 1.0,
        "checked": total_checked,
    }


def _forward_bench(session, image_u8, warmup, iters, progress=None):
    for _ in range(warmup):
        edge_runtime.run_ortvalue(session, image_u8)
    samples = []
    for j in range(iters):
        started = time.perf_counter()
        edge_runtime.run_ortvalue(session, image_u8)
        samples.append((time.perf_counter() - started) * 1000.0)
        if progress and (j % 10 == 0 or j == iters - 1):
            progress(j + 1, iters)
    return _stats(samples)


def _list_images(images_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in exts)


def _e2e_serial(session, paths, res, num_select, label, progress=None):
    pre, run, post, total = [], [], [], []
    started_all = time.perf_counter()
    for j, path in enumerate(paths):
        t0 = time.perf_counter()
        image_u8, orig_hw = edge_runtime.preprocess(path, res)
        t1 = time.perf_counter()
        boxes, logits = edge_runtime.run_ortvalue(session, image_u8)
        t2 = time.perf_counter()
        edge_runtime.postprocess(boxes, logits, orig_hw, num_select)
        t3 = time.perf_counter()
        pre.append((t1 - t0) * 1000)
        run.append((t2 - t1) * 1000)
        post.append((t3 - t2) * 1000)
        total.append((t3 - t0) * 1000)
        if progress and (j % 10 == 0 or j == len(paths) - 1):
            progress(f"{label} {j + 1}/{len(paths)}")
    wall_ms = (time.perf_counter() - started_all) * 1000
    out = {
        "images": len(paths),
        "wall_total_ms": wall_ms,
        "throughput_fps": (len(paths) / (wall_ms / 1000.0)) if wall_ms else 0.0,
        "preprocess": _stats(pre),
        "forward": _stats(run),
        "postprocess": _stats(post),
        "e2e": _stats(total),
    }
    if sum(pre) and sum(total):
        out["preprocess_share"] = sum(pre) / sum(total)
    return out


PIPELINE_MODES = ("shared4", "shared4_nospin", "pinned31")


def _e2e_pipelined(paths, res, num_select, onnx_path, mode, threads, reader_core,
                   label, progress=None, worker_cores=None):
    """mode: shared4 (ORT=threads, spinning, unpinned reader),
    shared4_nospin (same, no spinning), pinned31 (reader pinned to
    reader_core, main/ORT pinned to the rest or explicit worker_cores, no spinning)."""
    if mode == "pinned31":
        if worker_cores:
            resolved_workers = sorted(int(c) for c in worker_cores if int(c) != int(reader_core))
            if not resolved_workers:
                resolved_workers = sorted(int(c) for c in worker_cores)
        else:
            try:
                avail = sorted(os.sched_getaffinity(0))
            except (AttributeError, OSError):
                avail = list(range(max(4, int(threads) + 1)))
            resolved_workers = [c for c in avail if c != int(reader_core)][:max(1, int(threads))]
            if not resolved_workers:
                resolved_workers = avail[:max(1, int(threads))]
        edge_runtime.pin_process(resolved_workers)
        ort_threads = max(1, min(int(threads), len(resolved_workers)))
        spinning = False
        prefetch_core = reader_core
    elif mode in ("shared4", "shared4_nospin"):
        resolved_workers = sorted(int(c) for c in worker_cores) if worker_cores else None
        if resolved_workers is None and _INITIAL_AFFINITY is not None:
            edge_runtime.pin_process(_INITIAL_AFFINITY)
        ort_threads = int(threads)
        spinning = mode == "shared4"
        prefetch_core = None
    else:
        raise ValueError(f"unknown pipeline mode {mode}")
    session = edge_runtime.make_session(
        onnx_path, threads=ort_threads, spinning=spinning, worker_cores=resolved_workers)
    fetcher = edge_runtime.Prefetcher(paths, res, maxsize=4,
                                      reader_core=prefetch_core).start()
    run, e2e = [], []
    started_all = time.perf_counter()
    count = 0
    for _path, image_u8, orig_hw in fetcher:
        t0 = time.perf_counter()
        boxes, logits = edge_runtime.run_ortvalue(session, image_u8)
        edge_runtime.postprocess(boxes, logits, orig_hw, num_select)
        elapsed = (time.perf_counter() - t0) * 1000
        run.append(elapsed)
        e2e.append((time.perf_counter() - started_all) * 1000)
        count += 1
        if progress and (count % 10 == 0 or count == len(paths)):
            progress(f"{label} {count}/{len(paths)}")
    fetcher.join()
    wall_ms = (time.perf_counter() - started_all) * 1000
    per_image = [e2e[i] - e2e[i - 1] for i in range(1, len(e2e))]
    del session
    if _INITIAL_AFFINITY is not None:
        edge_runtime.pin_process(_INITIAL_AFFINITY)
    return {
        "images": count,
        "pipeline_mode": mode,
        "reader_core": reader_core if mode == "pinned31" else None,
        "ort_threads": ort_threads,
        "spinning": spinning,
        "wall_total_ms": wall_ms,
        "throughput_fps": (count / (wall_ms / 1000.0)) if wall_ms else 0.0,
        "forward_plus_post": _stats(run),
        "per_image_interval": _stats(per_image) if per_image else None,
    }


def _parse_kv(spec: str | None) -> dict[str, str]:
    if not spec:
        return {}
    out: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"expected key=value in --extra-config, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _node_group(name: str) -> str:
    if "/backbone/backbone.0/encoder/" in name:
        return "encoder_vit"
    if "/backbone/backbone.0/projector/" in name:
        return "encoder_projector"
    if "/transformer/decoder/" in name:
        return "decoder_layers"
    if "/transformer/" in name:
        return "decoder_two_stage"
    return "other"


def _decoder_subop(name: str, op_name: str) -> str:
    if "self_attn" in name:
        return "self_attn"
    if "cross_attn" in name:
        return "cross_attn_gridsample" if op_name == "GridSample" else "cross_attn_other"
    if "/linear1/" in name or "/linear2/" in name:
        return "ffn"
    if "ref_point_head" in name:
        return "ref_point_head"
    return "other"


def _optional_onnx_op_histogram(onnx_path: Path) -> dict[str, int] | None:
    try:
        import onnx
    except ImportError:
        return None
    if not onnx_path.is_file():
        return None
    model = onnx.load(str(onnx_path), load_external_data=False)
    return dict(sorted(Counter(n.op_type for n in model.graph.node).items()))


def _summarize_profile(prof_path: Path, total_runs: int) -> dict:
    events = json.loads(prof_path.read_text(encoding="utf-8"))
    by_op_dur: dict[str, float] = defaultdict(float)
    by_op_cnt: Counter = Counter()
    by_group_dur: dict[str, float] = defaultdict(float)
    dec_sub_dur: dict[str, float] = defaultdict(float)
    by_node_dur: dict[str, float] = defaultdict(float)
    node_ops: dict[str, str] = {}
    total_dur = 0.0

    for ev in events:
        if not isinstance(ev, dict) or str(ev.get("cat", "")).lower() != "node":
            continue
        raw_name = str(ev.get("name", ""))
        if not raw_name.endswith("_kernel_time"):
            continue
        node_name = raw_name[: -len("_kernel_time")]
        op_name = str((ev.get("args") or {}).get("op_name") or "?")
        dur = float(ev.get("dur", 0.0))
        total_dur += dur
        by_op_dur[op_name] += dur
        by_op_cnt[op_name] += 1
        group = _node_group(node_name)
        by_group_dur[group] += dur
        if group == "decoder_layers":
            dec_sub_dur[_decoder_subop(node_name, op_name)] += dur
        by_node_dur[node_name] += dur
        node_ops[node_name] = op_name

    denom = total_dur if total_dur > 0 else 1.0
    runs = max(1, int(total_runs))
    by_op = [
        {
            "op": op,
            "share": dur / denom,
            "ms_per_run": dur / 1000.0 / runs,
            "executed_nodes_per_run": round(by_op_cnt[op] / runs, 2),
        }
        for op, dur in sorted(by_op_dur.items(), key=lambda kv: -kv[1])
    ]
    by_group = {
        grp: {"share": dur / denom, "ms_per_run": dur / 1000.0 / runs}
        for grp, dur in sorted(by_group_dur.items(), key=lambda kv: -kv[1])
    }
    dec_denom = by_group_dur.get("decoder_layers", 0.0) or 1.0
    decoder_subops = {
        sub: {
            "share_of_total": dur / denom,
            "share_of_decoder_layers": dur / dec_denom,
            "ms_per_run": dur / 1000.0 / runs,
        }
        for sub, dur in sorted(dec_sub_dur.items(), key=lambda kv: -kv[1])
    }
    top_nodes = [
        {
            "node": node,
            "op": node_ops.get(node, "?"),
            "share": dur / denom,
            "ms_per_run": dur / 1000.0 / runs,
        }
        for node, dur in sorted(by_node_dur.items(), key=lambda kv: -kv[1])[:15]
    ]
    return {
        "total_kernel_ms_per_run": total_dur / 1000.0 / runs,
        "by_op": by_op[:25],
        "by_group": by_group,
        "decoder_subops": decoder_subops,
        "top_nodes": top_nodes,
    }


def _profile_run(onnx_path: str, image_u8: np.ndarray, threads: int,
                 spinning: bool, worker_cores, warmup: int, iters: int,
                 out_dir: Path, name: str, extra_config: dict | None,
                 provider: str, keep_trace: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_path = out_dir / f"opt_{name}_t{threads}.onnx"
    prof_prefix = out_dir / f"ortprof_{name}_t{threads}"
    session = edge_runtime.make_session(
        onnx_path,
        threads=threads,
        spinning=spinning,
        worker_cores=worker_cores,
        optimized_cache=opt_path,
        profile_prefix=prof_prefix,
        extra_config=extra_config,
        provider=provider,
    )
    fwd = _forward_bench(session, image_u8, warmup, iters)
    prof_file = Path(session.end_profiling())
    del session
    gc.collect()
    summary = _summarize_profile(prof_file, warmup + iters)
    if not keep_trace:
        prof_file.unlink(missing_ok=True)
    else:
        summary["trace_file"] = str(prof_file)
    summary["threads"] = int(threads)
    summary["forward"] = fwd
    summary["optimized_onnx"] = str(opt_path)
    opt_hist = _optional_onnx_op_histogram(opt_path)
    if opt_hist is not None:
        summary["optimized_op_histogram"] = opt_hist
    return summary


def worker(job_path: Path, result_path: Path) -> None:
    job = json.loads(job_path.read_text())
    model = job["model"]
    name = model["name"]
    res = int(model["res"])
    num_select = int(model["num_select"])
    onnx_path = model["onnx"]
    threads = int(job["threads"])
    spinning = bool(job.get("spinning", False))
    worker_cores = job.get("worker_cores")
    if worker_cores:
        worker_cores = [int(c) for c in worker_cores]
    extra_config = job.get("extra_config") or None
    provider = job.get("provider", "cpu")
    warmup = int(job["warmup"])
    iters = int(job["iters"])
    tag = f"[{job['index']}/{job['total']}] {name}"

    def progress(msg):
        print(f"{tag} {msg}", flush=True)

    result = {"name": name, "precision": model.get("precision", "fp32"),
              "threads": threads, "spinning": spinning, "worker_cores": worker_cores,
              "extra_config": extra_config, "provider": provider,
              "soc_before": _soc_status()}
    for opt_key in ("group", "baseline", "nano_ref", "total_params", "encoder_params", "ap"):
        if model.get(opt_key) is not None:
            result[opt_key] = model[opt_key]
    started = time.perf_counter()

    profile_threads = job.get("profile_threads")
    sweep = job.get("sweep_threads")
    if profile_threads:
        refs = np.load(model["refs"]) if model.get("refs") else None
        image_u8 = (refs["inputs"][:1] if refs is not None
                    else np.random.randint(0, 256, (1, res, res, 3), dtype=np.uint8))
        result["profile"] = {}
        prof_dir = Path(job["profile_out"])
        keep_trace = bool(job.get("keep_trace", False))
        for t in profile_threads:
            run_cores = _resolve_thread_cores(int(t), worker_cores)
            progress(f"profile t={t} cores={run_cores} start")
            result["profile"][str(t)] = _profile_run(
                onnx_path, image_u8, int(t), spinning, run_cores,
                warmup, iters, prof_dir, name, extra_config, provider, keep_trace)
    elif sweep:
        refs = np.load(model["refs"]) if model.get("refs") else None
        image_u8 = (refs["inputs"][:1] if refs is not None
                    else np.random.randint(0, 256, (1, res, res, 3), dtype=np.uint8))
        result["sweep"] = {}
        for t in sweep:
            run_cores = _resolve_thread_cores(int(t), worker_cores)
            session = edge_runtime.make_session(
                onnx_path, threads=t, spinning=spinning, worker_cores=run_cores,
                extra_config=extra_config, provider=provider)
            progress(f"forward sweep t={t} spinning={spinning} cores={run_cores} start")
            bench_res = _forward_bench(
                session, image_u8, max(5, warmup // 2), iters,
                progress=lambda j, m, t=t: progress(f"forward t={t} iter {j}/{m}"))
            bench_res["worker_cores"] = run_cores
            result["sweep"][str(t)] = bench_res
            del session
            gc.collect()
    else:
        t0 = time.perf_counter()
        session = edge_runtime.make_session(
            onnx_path, threads=threads, spinning=spinning, worker_cores=worker_cores,
            extra_config=extra_config, provider=provider)
        result["session_create_ms"] = (time.perf_counter() - t0) * 1000
        result["model_size_bytes"] = Path(onnx_path).stat().st_size

        if model.get("refs"):
            progress("consistency")
            result["consistency"] = _consistency(session, model["refs"])

        refs = np.load(model["refs"]) if model.get("refs") else None
        image_u8 = (refs["inputs"][:1] if refs is not None
                    else np.random.randint(0, 256, (1, res, res, 3), dtype=np.uint8))
        result["forward"] = _forward_bench(
            session, image_u8, warmup, iters,
            progress=lambda j, m: progress(f"forward iter {j}/{m}"))

        paths = _list_images(job["images"]) if job.get("images") else []
        if paths:
            rounds = max(1, int(job.get("e2e_rounds", 1)))
            result["e2e_serial_rounds"] = []
            for r in range(rounds):
                progress(f"e2e_serial r{r + 1} start")
                result["e2e_serial_rounds"].append(_e2e_serial(
                    session, paths, res, num_select,
                    f"e2e_serial r{r + 1}", progress))
            result["e2e_serial"] = result["e2e_serial_rounds"][0]
            del session
            gc.collect()
            modes_to_run = job.get("pipeline_modes") or list(PIPELINE_MODES)
            result["e2e_pipelines"] = {}
            for mode in modes_to_run:
                result["e2e_pipelines"][mode] = []
                for r in range(rounds):
                    progress(f"e2e_{mode} r{r + 1} start")
                    result["e2e_pipelines"][mode].append(_e2e_pipelined(
                        paths, res, num_select, onnx_path, mode, threads,
                        int(job.get("reader_core", 0)),
                        f"e2e_{mode} r{r + 1}", progress, worker_cores=worker_cores))
            if "pinned31" in result["e2e_pipelines"] and result["e2e_pipelines"]["pinned31"]:
                result["e2e_pipelined"] = result["e2e_pipelines"]["pinned31"][0]
        else:
            del session
            gc.collect()

    result["soc_after"] = _soc_status()
    result["peak_rss_kb"] = _peak_rss_kb()
    result["elapsed_s"] = round(time.perf_counter() - started, 2)
    result_path.write_text(json.dumps(result, indent=2))
    progress(f"done rss={result['peak_rss_kb']} kB")


# ------------------------------- membw side --------------------------------

def _membw_worker(core: int | None, n_floats: int, iters: int, barrier, out_q) -> None:
    if core is not None:
        edge_runtime.pin_process([core])
    a = np.ones(n_floats, dtype=np.float32)
    b = np.full(n_floats, 2.0, dtype=np.float32)
    c = np.empty(n_floats, dtype=np.float32)
    for _ in range(2):
        np.copyto(c, a)
        np.add(a, b, out=c)

    barrier.wait(timeout=60)
    t0 = time.perf_counter()
    for _ in range(iters):
        np.copyto(c, a)
    barrier.wait(timeout=60)
    copy_s = time.perf_counter() - t0

    barrier.wait(timeout=60)
    t1 = time.perf_counter()
    for _ in range(iters):
        np.add(a, b, out=c)
    barrier.wait(timeout=60)
    add_s = time.perf_counter() - t1

    if out_q is not None:
        out_q.put((copy_s, add_s))


def _membw_bench(threads_list: list[int], total_mb: int, iters: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        avail = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = list(range(max(threads_list)))

    ctx = mp.get_context("spawn")
    rows = []
    total_bytes = int(total_mb) * (1024 * 1024)
    for n in threads_list:
        per_floats = max(1, (total_bytes // 4) // n)
        actual_bytes = per_floats * 4 * n
        barrier = ctx.Barrier(n)
        out_q = ctx.Queue()
        procs = []
        for idx in range(n):
            core = avail[idx % len(avail)] if avail else None
            p = ctx.Process(
                target=_membw_worker,
                args=(core, per_floats, iters, barrier, out_q if idx == 0 else None),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join(timeout=120)
            if p.is_alive():
                p.kill()
                p.join()
                raise RuntimeError("membw worker timed out")
            if p.exitcode != 0:
                raise RuntimeError(f"membw worker failed with exit code {p.exitcode}")
        copy_s, add_s = out_q.get(timeout=5)
        copy_gbps = (2.0 * actual_bytes * iters) / copy_s / 1e9
        add_gbps = (3.0 * actual_bytes * iters) / add_s / 1e9
        rows.append({
            "threads": n,
            "total_array_mb": round(actual_bytes / (1024 * 1024), 2),
            "iters": iters,
            "copy_gbps": round(copy_gbps, 2),
            "add_gbps": round(add_gbps, 2),
        })

    payload = {"runtime": edge_runtime.runtime_info(), "soc": _soc_status(), "results": rows}
    (out_dir / "membw_summary.json").write_text(json.dumps(payload, indent=2))
    md_lines = [
        "# RPi5 Memory Bandwidth Baseline (multi-process numpy)", "",
        "| threads | total array MB | copy GB/s (2*B) | add GB/s (3*B) |",
        "|---:|---:|---:|---:|",
        *[f"| {r['threads']} | {r['total_array_mb']:.1f} | {r['copy_gbps']:.2f} | {r['add_gbps']:.2f} |" for r in rows],
        "",
    ]
    md = "\n".join(md_lines)
    (out_dir / "membw_summary.md").write_text(md)
    print(md, flush=True)


# ------------------------------- parent side -------------------------------

def _cool_down(cool_temp, max_wait_s, idle_sleep_s):
    status = _soc_status()
    if status["temp_c"] is None:
        print(f"[bench] no thermal sensor; sleeping {idle_sleep_s}s between models", flush=True)
        time.sleep(idle_sleep_s)
        return
    waited = 0.0
    while status["temp_c"] is not None and status["temp_c"] >= cool_temp and waited < max_wait_s:
        print(f"[bench] temp {status['temp_c']:.1f}C ({status['temp_source']}) >= {cool_temp}C; cooling...", flush=True)
        time.sleep(10)
        waited += 10
        status = _soc_status()
    if waited >= max_wait_s:
        print(f"[bench] cool-down timeout after {waited:.0f}s "
              f"(temp={status['temp_c']})", flush=True)


def _markdown(results):
    def fps_rounds(entries):
        if not entries:
            return "nan"
        return "/".join(f"{e.get('throughput_fps', float('nan')):.2f}"
                        for e in entries)

    lines = [
        "# RPi5 bench summary", "",
        "| model | precision | fwd p50 ms | fwd p95 ms | serial p50 ms | "
        "serial fps | shared4 fps | shared4_nospin fps | pinned31 fps | "
        "pre share | peak RSS MB | match(0.99/0.75/0.50) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        fwd = r.get("forward") or {}
        serial_rounds = r.get("e2e_serial_rounds") or (
            [r["e2e_serial"]] if r.get("e2e_serial") else [])
        serial = (serial_rounds[0].get("e2e") if serial_rounds else {}) or {}
        pipes = r.get("e2e_pipelines") or {}
        cons = r.get("consistency") or {}
        pre_share = (serial_rounds[0].get("preprocess_share")
                     if serial_rounds else None)
        match_str = (
            f"{cons.get('match_rate_overall', float('nan')):.3f}/"
            f"{cons.get('match_rate_iou75', float('nan')):.3f}/"
            f"{cons.get('match_rate_iou50', float('nan')):.3f}"
        )
        lines.append(
            f"| {r['name']} | {r.get('precision', 'fp32')} "
            f"| {fwd.get('p50_ms', float('nan')):.2f} "
            f"| {fwd.get('p95_ms', float('nan')):.2f} "
            f"| {serial.get('p50_ms', float('nan')):.2f} "
            f"| {fps_rounds(serial_rounds)} "
            f"| {fps_rounds(pipes.get('shared4'))} "
            f"| {fps_rounds(pipes.get('shared4_nospin'))} "
            f"| {fps_rounds(pipes.get('pinned31'))} "
            f"| {(pre_share if pre_share is not None else float('nan')):.2f} "
            f"| {r.get('peak_rss_kb', 0) / 1024:.0f} "
            f"| {match_str} |")
    lines.append("")
    return "\n".join(lines)


def _profile_markdown(results) -> str:
    lines = ["# RPi5 ORT Profile Summary", ""]
    for r in results:
        prof_map = r.get("profile") or {}
        for t, p in prof_map.items():
            fwd = p.get("forward") or {}
            lines.append(f"## {r['name']} (t={t}, fwd p50={fwd.get('p50_ms', float('nan')):.2f} ms)")
            lines.append("")
            lines.append("### Module Groups")
            lines.append("| group | share | ms/run |")
            lines.append("|---|---:|---:|")
            for grp, info in (p.get("by_group") or {}).items():
                lines.append(f"| {grp} | {info['share']*100:.1f}% | {info['ms_per_run']:.2f} |")
            lines.append("")
            lines.append("### Top Ops (executed)")
            lines.append("| op | share | ms/run | nodes/run |")
            lines.append("|---|---:|---:|---:|")
            for item in (p.get("by_op") or [])[:12]:
                lines.append(
                    f"| {item['op']} | {item['share']*100:.1f}% | "
                    f"{item['ms_per_run']:.2f} | {item['executed_nodes_per_run']:.1f} |"
                )
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run")
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("bench_out"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--worker-cores", type=str, default="1,2,3",
                        help="comma-separated CPU cores for ORT inference worker "
                             "(e.g. '1,2,3' for Plan 3+1 isolating core 0 for Qt/IO)")
    parser.add_argument("--spinning", action="store_true",
                        help="enable ORT intra-op busy spinning (off by default)")
    parser.add_argument("--extra-config", type=str, default=None,
                        help="comma-separated ORT session config key=value entries")
    parser.add_argument("--provider", choices=["cpu", "xnnpack"], default="cpu")
    parser.add_argument("--pipeline-modes", type=str, default=None,
                        help="comma-separated subset of shared4,shared4_nospin,pinned31")
    parser.add_argument("--reader-core", type=int, default=0)
    parser.add_argument("--cool-temp", type=float, default=60.0)
    parser.add_argument("--cool-max-wait", type=float, default=120.0)
    parser.add_argument("--cool-sleep", type=float, default=30.0)
    parser.add_argument("--thread-sweep", type=str, default=None,
                        help="e.g. 1,2,3,4; runs forward only")
    parser.add_argument("--sweep-models", type=str, default=None)
    parser.add_argument("--profile", action="store_true",
                        help="run ORT operator/module profiling and save optimized graphs")
    parser.add_argument("--profile-threads", type=str, default="1,3,4")
    parser.add_argument("--profile-models", type=str, default=None)
    parser.add_argument("--keep-trace", action="store_true")
    parser.add_argument("--membw", action="store_true",
                        help="run 1T and multi-process memory bandwidth baseline")
    parser.add_argument("--membw-threads", type=str, default="1,4")
    parser.add_argument("--membw-mb", type=int, default=256)
    parser.add_argument("--membw-iters", type=int, default=12)
    parser.add_argument("--e2e-rounds", type=int, default=1,
                        help="repeat each e2e mode this many times")
    parser.add_argument("--only", type=str, default=None)
    args = parser.parse_args()

    worker_cores = (
        [int(c) for c in args.worker_cores.split(",") if c.strip()]
        if args.worker_cores and args.worker_cores.lower() != "none"
        else None
    )
    pipeline_modes = (
        [m.strip() for m in args.pipeline_modes.split(",") if m.strip()]
        if args.pipeline_modes else None
    )
    extra_config = _parse_kv(args.extra_config)

    if args.command == "__worker__":
        worker(args.job, args.result)
        return

    if args.membw:
        t_list = [int(t) for t in args.membw_threads.split(",") if t.strip()]
        _membw_bench(t_list, args.membw_mb, args.membw_iters, args.out)
        return

    if args.models is None:
        parser.error("--models is required unless --membw is set")

    base = args.models.parent
    models = json.loads(args.models.read_text())["models"]
    for m in models:
        m["onnx"] = str((base / m["onnx"]).resolve())
        if m.get("refs"):
            m["refs"] = str((base / m["refs"]).resolve())
    if args.only:
        wanted = set(args.only.split(","))
        models = [m for m in models if m["name"] in wanted]

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    if args.profile:
        p_threads = [int(t) for t in args.profile_threads.split(",") if t.strip()]
        wanted = (
            set(args.profile_models.split(",")) if args.profile_models
            else {m["name"] for m in models}
        )
        targets = [m for m in models if m["name"] in wanted]
        prof_dir = out_dir / "profiles"
        for i, m in enumerate(targets):
            _cool_down(args.cool_temp, args.cool_max_wait, args.cool_sleep)
            job = {
                "model": m, "index": i + 1, "total": len(targets),
                "threads": args.threads, "spinning": args.spinning,
                "worker_cores": worker_cores, "extra_config": extra_config,
                "provider": args.provider, "warmup": args.warmup, "iters": args.iters,
                "profile_threads": p_threads, "profile_out": str(prof_dir),
                "keep_trace": args.keep_trace,
            }
            results.append(_run_worker(job, out_dir, m["name"]))
        payload = {"runtime": edge_runtime.runtime_info(), "models": results}
        (out_dir / "profile_summary.json").write_text(json.dumps(payload, indent=2))
        md = _profile_markdown(results)
        (out_dir / "profile_summary.md").write_text(md)
        print(f"[bench] profile summary written to {out_dir / 'profile_summary.json'}", flush=True)
        print(md, flush=True)
        return

    # optional thread sweep (forward only) on a subset of models
    if args.thread_sweep:
        sweep = [int(t) for t in args.thread_sweep.split(",")]
        wanted = set(args.sweep_models.split(",")) if args.sweep_models else {
            m["name"] for m in models}
        targets = [m for m in models if m["name"] in wanted]
        for i, m in enumerate(targets):
            _cool_down(args.cool_temp, args.cool_max_wait, args.cool_sleep)
            job = {"model": m, "index": i + 1, "total": len(targets),
                   "threads": args.threads, "spinning": args.spinning,
                   "worker_cores": worker_cores, "extra_config": extra_config,
                   "provider": args.provider, "warmup": args.warmup,
                   "iters": args.iters, "sweep_threads": sweep,
                   "reader_core": args.reader_core}
            results.append(_run_worker(job, out_dir, m["name"]))
        _finish(results, out_dir, models_by_name={m["name"]: m for m in models})
        return

    total = len(models)
    for i, m in enumerate(models):
        _cool_down(args.cool_temp, args.cool_max_wait, args.cool_sleep)
        job = {"model": m, "index": i + 1, "total": total,
               "threads": args.threads, "spinning": args.spinning,
               "worker_cores": worker_cores, "extra_config": extra_config,
               "provider": args.provider, "pipeline_modes": pipeline_modes,
               "warmup": args.warmup, "iters": args.iters,
               "reader_core": args.reader_core,
               "e2e_rounds": args.e2e_rounds,
               "images": str(args.images) if args.images else None}
        results.append(_run_worker(job, out_dir, m["name"]))
    _finish(results, out_dir, models_by_name={m["name"]: m for m in models})


def _run_worker(job, out_dir, name):
    job_path = out_dir / f"_job_{name}.json"
    result_path = out_dir / f"_result_{name}.json"
    job_path.write_text(json.dumps(job))
    cmd = [sys.executable, str(Path(__file__).resolve()), "__worker__",
           "--job", str(job_path), "--result", str(result_path)]
    proc = subprocess.run(cmd)
    if proc.returncode != 0 or not result_path.exists():
        print(f"[bench] worker FAILED for {name} (rc={proc.returncode})", flush=True)
        return {"name": name, "error": f"worker rc={proc.returncode}"}
    result = json.loads(result_path.read_text())
    job_path.unlink(missing_ok=True)
    return result


SCORECARD_COLUMNS = [
    "model", "group", "precision", "total_params_M", "enc_params_M",
    "enc_prune_pct", "size_MB", "size_save_pct", "rss_MB", "ap", "ap_imgs",
    "delta_ap", "fwd_p50_ms", "pinned31_fps", "shared4_fps",
    "pinned31_vs_shared4", "speedup_vs_base",
    "speedup_vs_nano", "match_099_075_050",
]


def _scale_ap(ap_val):
    if ap_val is None:
        return None
    v = float(ap_val)
    return v * 100.0 if v <= 1.0 else v


def _pipeline_mode_fps(r, mode: str):
    pipes = r.get("e2e_pipelines") or {}
    entries = pipes.get(mode) or []
    vals = [e["throughput_fps"] for e in entries if e.get("throughput_fps") is not None]
    return statistics.median(vals) if vals else None


def _pinned31_fps(r):
    return _pipeline_mode_fps(r, "pinned31")


def _scorecard_outputs(results, models_by_name):
    models_by_name = models_by_name or {}
    results_by_name = {r["name"]: r for r in results if "name" in r}

    def _get(r, key):
        if r.get(key) is not None:
            return r[key]
        return models_by_name.get(r["name"], {}).get(key)

    def _ap_info(r):
        ap_obj = _get(r, "ap")
        if isinstance(ap_obj, dict) and ap_obj.get("AP") is not None:
            return _scale_ap(ap_obj["AP"]), ap_obj.get("images")
        return None, (ap_obj.get("images") if isinstance(ap_obj, dict) else None)

    def _speedup(r, ref_r):
        if not ref_r:
            return None
        r_fwd = (r.get("forward") or {}).get("p50_ms")
        ref_fwd = (ref_r.get("forward") or {}).get("p50_ms")
        if r_fwd and ref_fwd and r_fwd > 0:
            return ref_fwd / r_fwd
        r_fps = _pinned31_fps(r)
        ref_fps = _pinned31_fps(ref_r)
        if r_fps and ref_fps and ref_fps > 0:
            return r_fps / ref_fps
        return None

    csv_rows = []
    md_rows = []
    for r in results:
        name = r["name"]
        group = _get(r, "group")
        precision = _get(r, "precision") or "fp32"
        total_params = _get(r, "total_params")
        enc_params = _get(r, "encoder_params")
        size_bytes = r.get("model_size_bytes")
        rss_kb = r.get("peak_rss_kb")
        ap_val, ap_imgs = _ap_info(r)
        fwd_p50 = (r.get("forward") or {}).get("p50_ms")
        p31_fps = _pinned31_fps(r)
        s4_fps = _pipeline_mode_fps(r, "shared4")
        p31_gain = (p31_fps / s4_fps) if (p31_fps and s4_fps and s4_fps > 0) else None

        base_name = _get(r, "baseline")
        base_r = results_by_name.get(base_name) if base_name else None
        nano_name = _get(r, "nano_ref")
        nano_r = results_by_name.get(nano_name) if nano_name else None

        enc_prune_pct = None
        size_save_pct = None
        delta_ap = None
        if base_r is not None:
            base_enc = _get(base_r, "encoder_params")
            if enc_params is not None and base_enc and base_enc > 0:
                enc_prune_pct = 100.0 * (base_enc - enc_params) / base_enc
            base_size = base_r.get("model_size_bytes")
            if size_bytes is not None and base_size and base_size > 0:
                size_save_pct = 100.0 * (base_size - size_bytes) / base_size
            base_ap, _ = _ap_info(base_r)
            if ap_val is not None and base_ap is not None:
                delta_ap = ap_val - base_ap

        sp_base = _speedup(r, base_r)
        sp_nano = _speedup(r, nano_r)

        cons = r.get("consistency") or {}
        if cons:
            match_str = (
                f"{cons.get('match_rate_overall', float('nan')):.3f}/"
                f"{cons.get('match_rate_iou75', float('nan')):.3f}/"
                f"{cons.get('match_rate_iou50', float('nan')):.3f}"
            )
        else:
            match_str = ""

        def fmt(val, spec, md_suffix=""):
            if val is None:
                return "", "-"
            return f"{val:{spec}}", f"{val:{spec}}{md_suffix}"

        c_tot, m_tot = fmt(total_params / 1e6 if total_params is not None else None, ".2f")
        c_enc, m_enc = fmt(enc_params / 1e6 if enc_params is not None else None, ".2f")
        c_prn, m_prn = fmt(enc_prune_pct, ".1f", "%")
        c_sz, m_sz = fmt(size_bytes / 1e6 if size_bytes is not None else None, ".2f")
        c_ssv, m_ssv = fmt(size_save_pct, ".1f", "%")
        c_rss, m_rss = fmt(rss_kb / 1024.0 if rss_kb is not None else None, ".0f")
        c_ap, m_ap = fmt(ap_val, ".2f")
        c_imgs = str(ap_imgs) if ap_imgs is not None else ""
        m_imgs = c_imgs or "-"
        c_dap, m_dap = fmt(delta_ap, "+.2f")
        c_fwd, m_fwd = fmt(fwd_p50, ".2f")
        c_fps, m_fps = fmt(p31_fps, ".2f")
        c_s4, m_s4 = fmt(s4_fps, ".2f")
        c_p31g, m_p31g = fmt(p31_gain, ".2f", "x")
        c_spb, m_spb = fmt(sp_base, ".2f", "x")
        c_spn, m_spn = fmt(sp_nano, ".2f", "x")

        csv_rows.append([
            name, group or "", precision, c_tot, c_enc, c_prn, c_sz, c_ssv,
            c_rss, c_ap, c_imgs, c_dap, c_fwd, c_fps, c_s4, c_p31g, c_spb,
            c_spn, match_str,
        ])
        md_rows.append([
            name, group or "-", precision, m_tot, m_enc, m_prn, m_sz, m_ssv,
            m_rss, m_ap, m_imgs, m_dap, m_fwd, m_fps, m_s4, m_p31g, m_spb,
            m_spn, match_str or "-",
        ])

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(SCORECARD_COLUMNS)
    writer.writerows(csv_rows)
    csv_text = buf.getvalue()

    aligns = [
        "---", "---", "---", "---:", "---:", "---:", "---:", "---:",
        "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
        "---:", "---:", "---:",
    ]
    md_lines = [
        "# RPi5 Edge Scorecard", "",
        "| " + " | ".join(SCORECARD_COLUMNS) + " |",
        "|" + "|".join(aligns) + "|",
        *["| " + " | ".join(row) + " |" for row in md_rows],
        "",
    ]
    return "\n".join(md_lines), csv_text


def _build_edge_record(r, model_info=None):
    """Build canonical edge record (params + paper-standard metrics, 0-100 AP)."""
    import re
    info = model_info or {}
    name = str(r.get("name", ""))
    lower = name.lower()
    res_m = re.search(r"(?:^|[_@])(320|352|384|416|448|576)(?:$|[_@])", lower)
    resolution = str(info.get("resolution") or info.get("res") or (res_m.group(1) if res_m else "unknown"))
    family = str(info.get("model_family") or ("nano" if "nano" in lower else "medium"))
    dec_m = re.search(r"(?:^|_)d([234])(?:$|_)", lower)
    decoder_layers = str(
        info.get("decoder_layers")
        or (dec_m.group(1) if dec_m else ("2" if family == "nano" else "4"))
    )
    precision = str(r.get("precision") or info.get("precision") or "fp32").lower()
    if "int8_dyn" in lower or "int8_dynamic" in lower:
        precision = "int8_dynamic"
    elif "int8_mixed_v3" in lower:
        precision = "int8_mixed_v3"
    elif "int8_full" in lower:
        precision = "int8_full"

    ap_obj = r.get("ap") or info.get("ap") or {}
    ap_imgs = ap_obj.get("images") if isinstance(ap_obj, dict) else None
    if isinstance(ap_obj, dict) and ap_obj.get("datasets"):
        datasets = str(ap_obj["datasets"])
    elif ap_imgs:
        datasets = "coco_val2017" if int(ap_imgs) >= 4900 else f"coco_val{int(ap_imgs)}"
    else:
        datasets = "bench_only"

    metrics = {}
    if isinstance(ap_obj, dict):
        src_ap = ap_obj.get("edge_metrics") if isinstance(ap_obj.get("edge_metrics"), dict) else ap_obj
        for src_k, dst_k in (
            ("mAP", "mAP"), ("AP", "mAP"), ("AP50", "AP50"), ("AP75", "AP75"),
            ("APs", "APs"), ("APm", "APm"), ("APl", "APl"),
        ):
            if dst_k not in metrics and src_ap.get(src_k) is not None:
                metrics[dst_k] = round(_scale_ap(src_ap[src_k]), 4)

    if isinstance(r.get("forward"), dict) and r["forward"].get("p50_ms") is not None:
        metrics["fwd_p50_ms"] = round(float(r["forward"]["p50_ms"]), 4)

    pipes = r.get("e2e_pipelines") or {}
    for pipe_key, lat_key, fps_key in (
        ("pinned31", "core3_ms", "FPS_3-1"),
        ("plan31", "core3_ms", "FPS_3-1"),
        ("pinned22", "core2_ms", "FPS_2-2"),
        ("plan22", "core2_ms", "FPS_2-2"),
    ):
        entries = pipes.get(pipe_key) or []
        p50s = [
            float(e["forward_plus_post"]["p50_ms"])
            for e in entries
            if isinstance(e.get("forward_plus_post"), dict) and e["forward_plus_post"].get("p50_ms") is not None
        ]
        fpss = [float(e["throughput_fps"]) for e in entries if e.get("throughput_fps") is not None]
        if p50s:
            metrics[lat_key] = round(statistics.median(p50s), 4)
        if fpss:
            metrics[fps_key] = round(statistics.median(fpss), 4)

    total_params = r.get("total_params") if r.get("total_params") is not None else info.get("total_params")
    enc_params = r.get("encoder_params") if r.get("encoder_params") is not None else info.get("encoder_params")
    if total_params is not None:
        metrics["total_params_M"] = round(float(total_params) / 1e6, 4)
    if enc_params is not None:
        metrics["enc_params_M"] = round(float(enc_params) / 1e6, 4)
    if r.get("model_size_bytes"):
        metrics["size_MB"] = round(float(r["model_size_bytes"]) / 1e6, 4)
    if r.get("peak_rss_kb"):
        metrics["rss_MB"] = round(float(r["peak_rss_kb"]) / 1024.0, 4)

    return {
        "params": {
            "model": str(info.get("model") or name),
            "model_family": family,
            "resolution": resolution,
            "precision": precision,
            "datasets": datasets,
            "device": "rpi5",
            "decoder_layers": decoder_layers,
        },
        "metrics": metrics,
    }


def _finish(results, out_dir, models_by_name=None):
    for r in results:
        if isinstance(r, dict) and "name" in r:
            r["edge_record"] = _build_edge_record(r, (models_by_name or {}).get(r["name"]))
    (out_dir / "bench_summary.json").write_text(json.dumps(results, indent=2))
    (out_dir / "bench_summary.md").write_text(_markdown(results))
    sc_md, sc_csv = _scorecard_outputs(results, models_by_name)
    (out_dir / "edge_scorecard.md").write_text(sc_md)
    (out_dir / "edge_scorecard.csv").write_text(sc_csv)
    (out_dir / "runtime_info.json").write_text(
        json.dumps(edge_runtime.runtime_info(), indent=2))
    print(f"[bench] summary written to {out_dir / 'bench_summary.json'}", flush=True)
    print(f"[bench] scorecard written to {out_dir / 'edge_scorecard.md'}", flush=True)
    print(_markdown(results), flush=True)


if __name__ == "__main__":
    main()
