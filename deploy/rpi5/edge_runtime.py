"""Minimal RF-DETR edge runtime: numpy + cv2 + onnxruntime only.

Shared by the Raspberry Pi 5 bench harness and the server-side evaluation /
quantization scripts. Must never import torch or rfdetr.

I/O contract (see edge_export.py):
  input  ``images``: uint8 NHWC RGB, shape [1, res, res, 3]
  output ``boxes``:  float32 [1, Q, 4] normalized cxcywh
  output ``logits``: float32 [1, Q, C] raw logits (sigmoid applied here)
"""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def preprocess(source, res: int, decoder: str = "cv2"):
    """Decode + resize to ``uint8 [1, res, res, 3]`` RGB; returns (input, (orig_h, orig_w)).

    ``source`` is an image path or an already-decoded BGR ndarray (cv2
    convention). ``decoder="pil"`` decodes with PIL (used only on the server to
    align with the PIL-based training/eval pipeline); resizing is always
    cv2 INTER_LINEAR on uint8, matching Albumentations Resize.
    """
    if decoder not in {"cv2", "pil"}:
        raise ValueError(f"decoder must be 'cv2' or 'pil', got {decoder!r}")
    if isinstance(source, (str, Path)):
        if decoder == "pil":
            from PIL import Image

            rgb = np.asarray(Image.open(str(source)).convert("RGB"))
        else:
            bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"cv2 failed to decode image: {source}")
            rgb = bgr[:, :, ::-1]
    else:
        bgr = np.asarray(source)
        rgb = bgr[:, :, ::-1] if decoder == "cv2" else bgr
    orig_h, orig_w = rgb.shape[:2]
    resized = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.uint8)[None], (orig_h, orig_w)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x, dtype=np.float64)).astype(np.float32)


def _topk_desc(values: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest values, sorted by descending value."""
    k = min(k, values.shape[-1])
    part = np.argpartition(-values, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(values, part, axis=-1), axis=-1)
    return np.take_along_axis(part, order, axis=-1)


def postprocess(boxes: np.ndarray, logits: np.ndarray, orig_hw, num_select: int):
    """Replicates lwdetr.PostProcess for batch size 1.

    sigmoid -> top-``num_select`` over flatten(queries x classes) ->
    label = idx % C, query = idx // C -> cxcywh -> xyxy scaled to orig size.
    Returns dict with ``scores``, ``labels`` (COCO category ids), ``boxes`` (abs xyxy).
    """
    prob = _sigmoid(logits[0])
    flat = prob.reshape(-1)
    num_classes = logits.shape[-1]
    k = min(int(num_select), flat.shape[0])
    top = _topk_desc(flat, k)
    scores = flat[top]
    query_idx = top // num_classes
    labels = top % num_classes
    cx, cy, w, h = boxes[0, query_idx].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)
    orig_h, orig_w = orig_hw
    xyxy = xyxy * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
    return {"scores": scores, "labels": labels.astype(np.int64), "boxes": xyxy}


def coco_ap_dataset(image_count, full_val2017: bool) -> str:
    if image_count == 5000 and full_val2017 is True:
        return "coco_val2017"
    return f"coco_val{image_count}" if type(image_count) is int and image_count > 0 else "coco_val_unknown"


def read_affinity() -> list[int] | None:
    """Return the effective core mask of the calling thread."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def _task_ids() -> list[int]:
    task_dir = Path("/proc/self/task")
    return [int(path.name) for path in task_dir.iterdir() if path.name.isdigit()] if task_dir.is_dir() else []


def process_affinities() -> list[list[int]]:
    """Read active thread masks after creating the ORT session."""
    if not hasattr(os, "sched_getaffinity"):
        return []
    masks = set()
    for tid in (0, *_task_ids()):
        try:
            masks.add(tuple(sorted(os.sched_getaffinity(tid))))
        except ProcessLookupError:
            continue  # A helper thread exited between enumeration and the read.
    return [list(mask) for mask in sorted(masks)]


def _pin(cores, tids, strict: bool) -> bool:
    mask = {int(core) for core in cores}
    try:
        for tid in tids:
            try:
                os.sched_setaffinity(tid, mask)
                actual = os.sched_getaffinity(tid)
                if actual != mask:
                    raise RuntimeError(f"requested cores {sorted(mask)}, effective cores {sorted(actual)} for thread {tid}")
            except ProcessLookupError:
                if tid == 0:
                    raise
        return True
    except (AttributeError, OSError, ValueError, RuntimeError) as error:
        if strict:
            raise RuntimeError(f"cannot pin to CPU cores {sorted(mask)}: {error}") from error
        return False


def pin_process(cores, strict: bool = True) -> bool:
    """Pin and verify all live threads of the calling process on Linux."""
    return _pin(cores, (0, *_task_ids()), strict)


def runtime_info() -> dict:
    """Return ORT version, available EPs, and build info (best-effort)."""
    build_info = None
    if hasattr(ort, "get_build_info"):
        try:
            build_info = ort.get_build_info()
        except Exception:
            build_info = None
    return {
        "onnxruntime_version": getattr(ort, "__version__", None),
        "available_providers": list(ort.get_available_providers()),
        "build_info": build_info,
    }


def make_session(path, threads: int = 3, spinning: bool = False,
                 opt_level: str = "all", optimized_cache=None,
                 worker_cores=None, profile_prefix=None,
                 extra_config: dict | None = None, provider: str = "cpu",
                 strict_affinity: bool = True):
    """CPUExecutionProvider session tuned for Raspberry Pi 5 core isolation.

    Defaults to ``threads=3`` and ``spinning=False`` so ORT yields immediately
    between barriers instead of busy-waiting against video capture/Qt/IO tasks.
    When ``worker_cores`` is set on Linux, pins the process before constructing
    the ORT thread pool so intra-op workers strictly inherit that core mask.
    """
    if worker_cores is not None:
        pin_process(worker_cores, strict=strict_affinity)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = {
        "disable_all": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[opt_level]
    opts.add_session_config_entry(
        "session.intra_op.allow_spinning", "1" if spinning else "0"
    )
    if extra_config:
        for key, value in extra_config.items():
            opts.add_session_config_entry(str(key), str(value))
    if optimized_cache:
        opts.optimized_model_filepath = str(optimized_cache)
    if profile_prefix:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile_prefix)
    if provider == "cpu":
        providers = ["CPUExecutionProvider"]
    elif provider == "xnnpack":
        providers = [("XnnpackExecutionProvider", {"intra_op_num_threads": str(int(threads))}),
                     "CPUExecutionProvider"]
    else:
        raise ValueError(f"unknown provider {provider!r}; expected 'cpu' or 'xnnpack'")
    return ort.InferenceSession(str(path), sess_options=opts,
                                providers=providers)


def run_ortvalue(session, image_u8: np.ndarray):
    """Wrap a contiguous CPU uint8 input in OrtValue for the ORT CPU path.

    Making a non-contiguous input contiguous may copy. Other device/provider
    paths may also require transfers.
    """
    name = session.get_inputs()[0].name
    value = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(image_u8))
    return session.run(None, {name: value})


def select_tier(logits: np.ndarray, complexity_score,
                margin_threshold: float, bypass_threshold) -> dict:
    """Mirror TierPairController deterministic tier selection (batch size 1).

    ``logits`` is [4] or [1,4]; ``complexity_score`` the CCM scalar (NaN/None
    disables the bypass). Bypass forces tier 0; a confidence margin below the
    threshold promotes the executed tier by one step, clamped to tier 3.
    """
    flat = np.asarray(logits, dtype=np.float64).reshape(-1)
    if flat.shape[0] != 4:
        raise ValueError(f"router logits must contain 4 tiers, got {flat.shape}")
    requested = int(np.argmax(flat))
    order = np.sort(flat)
    margin = float(order[-1] - order[-2])
    bypassed = False
    if bypass_threshold is not None and complexity_score is not None:
        score = float(np.asarray(complexity_score, dtype=np.float64).reshape(-1)[0])
        bypassed = np.isfinite(score) and score < float(bypass_threshold)
        if bypassed:
            requested = 0
    fallback = bool(margin < float(margin_threshold)) and not bypassed
    executed = min(requested + int(fallback), 3)
    return {"requested_tier": requested, "executed_tier": executed,
            "fallback_used": fallback, "bypassed": bool(bypassed),
            "confidence_margin": margin}


class SplitEdgeRuntime:
    """Shared-encoder + router + per-pair decoder runtime for split_edge manifests."""

    def __init__(self, manifest_path, route: str, threads: int = 3,
                 spinning: bool = False, opt_level: str = "all",
                 worker_cores=None):
        import json

        manifest_path = Path(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("kind") != "split_edge":
            raise ValueError("manifest is not a split_edge export")
        if route not in self.manifest["routes"]:
            raise ValueError(f"route {route!r} not in manifest routes")
        self.route = route
        self._pair_keys = list(self.manifest["routes"][route])
        base = manifest_path.parent
        self.encoder = make_session(base / self.manifest["encoder"]["file"],
                                    threads, spinning, opt_level,
                                    worker_cores=worker_cores)
        self.router = make_session(base / self.manifest["router"]["file"],
                                   threads, spinning, opt_level,
                                   worker_cores=worker_cores)
        self.decoders = {
            key: make_session(base / self.manifest["decoders"][key]["file"],
                              threads, spinning, opt_level,
                              worker_cores=worker_cores)
            for key in self._pair_keys
        }
        self.margin_threshold = float(self.manifest["router"]["margin_threshold"])
        self.bypass_threshold = self.manifest["router"]["complexity_bypass_threshold"]
        self.resolution = int(self.manifest["resolution"])

    def run(self, image_u8: np.ndarray) -> dict:
        """uint8 [1, res, res, 3] -> routed decoder outputs + tier metadata."""
        feats = run_ortvalue(self.encoder, np.ascontiguousarray(image_u8))
        feed = {}
        for value, inp in zip(feats, self.encoder.get_outputs()):
            feed[inp.name] = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(value))
        rlogits, score = self.router.run(
            None, {self.router.get_inputs()[0].name: feed[self.router.get_inputs()[0].name]})
        decision = select_tier(rlogits, score, self.margin_threshold,
                               self.bypass_threshold)
        key = self._pair_keys[decision["executed_tier"]]
        session = self.decoders[key]
        boxes, logits = session.run(
            None, {inp.name: feed[inp.name] for inp in session.get_inputs()})
        spec = self.manifest["decoders"][key]
        return {"boxes": boxes, "logits": logits, "pair": key,
                "depth": spec["depth"], "query": spec["query"],
                "router_logits": np.asarray(rlogits)[0],
                "complexity_score": float(np.asarray(score).reshape(-1)[0]),
                **decision}


def pin_thread(cores, strict: bool = True) -> bool:
    """Pin and verify the calling thread on Linux."""
    return _pin(cores, (0,), strict)


class Prefetcher:
    """Background reader thread feeding preprocessed uint8 inputs through a
    bounded queue. Assigned reader cores are isolated from ORT workers so the main
    thread / ORT workers can own the remaining cores without a spinning reader
    competing with them."""

    SENTINEL = object()

    def __init__(self, paths, res: int, maxsize: int = 4,
                 reader_core=None, decoder: str = "cv2", strict_affinity: bool = True):
        self._paths = [str(p) for p in paths]
        self._res = int(res)
        self._decoder = decoder
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(maxsize)))
        self._reader_cores = [reader_core] if isinstance(reader_core, int) else reader_core
        self._strict_affinity = strict_affinity
        self.reader_cores_actual = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.error = None

    def _run(self):
        try:
            cv2.setNumThreads(1)
            if self._reader_cores is not None:
                pin_thread(self._reader_cores, strict=self._strict_affinity)
            self.reader_cores_actual = read_affinity()
            for path in self._paths:
                image_u8, orig_hw = preprocess(path, self._res, decoder=self._decoder)
                self._queue.put((path, image_u8, orig_hw))
        except Exception as exc:  # surfaced to the consumer
            self.error = exc
        finally:
            self._queue.put(self.SENTINEL)

    def start(self):
        self._thread.start()
        return self

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is self.SENTINEL:
                if self.error is not None:
                    raise self.error
                return
            yield item

    def join(self):
        self._thread.join()
