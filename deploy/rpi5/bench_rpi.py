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
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import numpy as np

import edge_runtime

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


def _soc_status():
    def _cmd(argv):
        try:
            return subprocess.check_output(argv, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    temp_raw = _cmd(["vcgencmd", "measure_temp"])
    temp = None
    if temp_raw and "=" in temp_raw:
        try:
            temp = float(temp_raw.split("=", 1)[1].split("'")[0])
        except ValueError:
            temp = None
    freq = None
    try:
        freq = int(Path(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text().strip())
    except (OSError, ValueError):
        pass
    return {
        "temp_c": temp,
        "throttled": _cmd(["vcgencmd", "get_throttled"]),
        "cpu0_freq_khz": freq,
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
    total_matched = total_checked = 0
    for i in range(inputs.shape[0]):
        ref_labels, ref_xyxy, ref_scores = _top_dets(
            ref_boxes[i:i + 1], ref_logits[i:i + 1], 100)
        ort_labels, ort_xyxy, _ = _top_dets(
            ort_boxes[i:i + 1], ort_logits[i:i + 1], 100)
        keep = ref_scores > SCORE_THRESHOLD
        checked = int(keep.sum())
        matched = sum(
            1 for label, box in zip(ref_labels[keep], ref_xyxy[keep])
            if (ort_labels == label).any()
            and _iou_xyxy(box, ort_xyxy[ort_labels == label]).max() > IOU_THRESHOLD)
        total_matched += matched
        total_checked += checked
    return {
        "boxes_max_abs_diff": float(np.abs(ref_boxes - ort_boxes).max()),
        "logits_max_abs_diff": float(np.abs(ref_logits - ort_logits).max()),
        "match_rate_overall": (total_matched / total_checked) if total_checked else 1.0,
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
    warmup = int(job["warmup"])
    iters = int(job["iters"])
    tag = f"[{job['index']}/{job['total']}] {name}"

    def progress(msg):
        print(f"{tag} {msg}", flush=True)

    result = {"name": name, "precision": model.get("precision", "fp32"),
              "threads": threads, "spinning": spinning, "worker_cores": worker_cores,
              "soc_before": _soc_status()}
    started = time.perf_counter()

    sweep = job.get("sweep_threads")
    if sweep:
        refs = np.load(model["refs"]) if model.get("refs") else None
        image_u8 = (refs["inputs"][:1] if refs is not None
                    else np.random.randint(0, 256, (1, res, res, 3), dtype=np.uint8))
        result["sweep"] = {}
        for t in sweep:
            session = edge_runtime.make_session(
                onnx_path, threads=t, spinning=spinning, worker_cores=worker_cores)
            progress(f"forward sweep t={t} spinning={spinning} cores={worker_cores} start")
            result["sweep"][str(t)] = _forward_bench(
                session, image_u8, max(5, warmup // 2), iters,
                progress=lambda j, m, t=t: progress(f"forward t={t} iter {j}/{m}"))
            del session
            gc.collect()
    else:
        t0 = time.perf_counter()
        session = edge_runtime.make_session(
            onnx_path, threads=threads, spinning=spinning, worker_cores=worker_cores)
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


# ------------------------------- parent side -------------------------------

def _cool_down(cool_temp, max_wait_s, idle_sleep_s):
    status = _soc_status()
    if status["temp_c"] is None:
        print(f"[bench] no vcgencmd; sleeping {idle_sleep_s}s between models", flush=True)
        time.sleep(idle_sleep_s)
        return
    waited = 0.0
    while status["temp_c"] is not None and status["temp_c"] >= cool_temp and waited < max_wait_s:
        print(f"[bench] temp {status['temp_c']:.1f}C >= {cool_temp}C; cooling...", flush=True)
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
        "pre share | peak RSS MB | match rate |",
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
            f"| {cons.get('match_rate_overall', float('nan')):.4f} |")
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
    parser.add_argument("--pipeline-modes", type=str, default=None,
                        help="comma-separated subset of shared4,shared4_nospin,pinned31")
    parser.add_argument("--reader-core", type=int, default=0)
    parser.add_argument("--cool-temp", type=float, default=60.0)
    parser.add_argument("--cool-max-wait", type=float, default=120.0)
    parser.add_argument("--cool-sleep", type=float, default=30.0)
    parser.add_argument("--thread-sweep", type=str, default=None,
                        help="e.g. 1,2,3,4; runs forward only")
    parser.add_argument("--sweep-models", type=str, default=None)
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

    if args.command == "__worker__":
        worker(args.job, args.result)
        return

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

    # optional thread sweep (forward only) on a subset of models
    if args.thread_sweep:
        sweep = [int(t) for t in args.thread_sweep.split(",")]
        wanted = set(args.sweep_models.split(",")) if args.sweep_models else {
            m["name"] for m in models}
        for i, m in enumerate([m for m in models if m["name"] in wanted]):
            _cool_down(args.cool_temp, args.cool_max_wait, args.cool_sleep)
            job = {"model": m, "index": i + 1, "total": len(models),
                   "threads": args.threads, "spinning": args.spinning,
                   "worker_cores": worker_cores, "warmup": args.warmup,
                   "iters": args.iters, "sweep_threads": sweep,
                   "reader_core": args.reader_core}
            results.append(_run_worker(job, out_dir, m["name"]))
        _finish(results, out_dir)
        return

    total = len(models)
    for i, m in enumerate(models):
        _cool_down(args.cool_temp, args.cool_max_wait, args.cool_sleep)
        job = {"model": m, "index": i + 1, "total": total,
               "threads": args.threads, "spinning": args.spinning,
               "worker_cores": worker_cores, "pipeline_modes": pipeline_modes,
               "warmup": args.warmup, "iters": args.iters,
               "reader_core": args.reader_core,
               "e2e_rounds": args.e2e_rounds,
               "images": str(args.images) if args.images else None}
        results.append(_run_worker(job, out_dir, m["name"]))
    _finish(results, out_dir)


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


def _finish(results, out_dir):
    (out_dir / "bench_summary.json").write_text(json.dumps(results, indent=2))
    (out_dir / "bench_summary.md").write_text(_markdown(results))
    print(f"[bench] summary written to {out_dir / 'bench_summary.json'}", flush=True)
    print(_markdown(results), flush=True)


if __name__ == "__main__":
    main()
