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


def make_session(path, threads: int = 4, spinning: bool = True,
                 opt_level: str = "all", optimized_cache=None):
    """CPUExecutionProvider session tuned for a small edge CPU."""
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
    if optimized_cache:
        opts.optimized_model_filepath = str(optimized_cache)
    return ort.InferenceSession(str(path), sess_options=opts,
                                providers=["CPUExecutionProvider"])


def run_ortvalue(session, image_u8: np.ndarray):
    """Run the session feeding ``images`` via OrtValue (zero extra copy)."""
    name = session.get_inputs()[0].name
    value = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(image_u8))
    return session.run(None, {name: value})


def pin_thread(cores) -> bool:
    """Pin the calling thread to ``cores`` on Linux; no-op elsewhere."""
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(threading.get_native_id(), set(cores))
            return True
        except (AttributeError, OSError):
            return False
    return False


class Prefetcher:
    """Background reader thread feeding preprocessed uint8 inputs through a
    bounded queue. The reader is pinned to ``reader_core`` (Linux) so the main
    thread / ORT workers can own the remaining cores without a spinning reader
    competing with them."""

    SENTINEL = object()

    def __init__(self, paths, res: int, maxsize: int = 4,
                 reader_core=None, decoder: str = "cv2"):
        self._paths = [str(p) for p in paths]
        self._res = int(res)
        self._decoder = decoder
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(maxsize)))
        self._reader_core = reader_core if reader_core is None else int(reader_core)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.error = None

    def _run(self):
        cv2.setNumThreads(1)
        if self._reader_core is not None:
            pin_thread({self._reader_core})
        try:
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
