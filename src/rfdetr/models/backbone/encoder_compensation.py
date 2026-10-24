"""Closed-form (ridge) compensation after structured pruning, pipeline v2.

Both refits are local and sequential over blocks: block ``l`` is solved on the
pruned model whose earlier blocks are already compensated. The regression
target is the reference (unpruned-at-this-stage) module evaluated on the pruned
model's own input, so the refit only replaces the function lost by pruning.

* MLP: target ``source.mlp(x)``, regressors ``act(student.fc1(x))`` + 1 -> fc2.
* Attention output: target ``reference.attention(x)``, regressors the pruned
  context (input of ``attention.output.dense``) + 1 -> output.dense.

A candidate is written back only if it lowers the holdout NRMSE.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import torch
from torch import nn

ImageBatches = Callable[[], Iterable[torch.Tensor]]


class _Normal:
    """float64 normal equations of ``[X, 1] theta = Y``."""

    def __init__(self) -> None:
        self.gram: torch.Tensor | None = None
        self.cross: torch.Tensor | None = None

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.detach().to(torch.float64).reshape(-1, x.shape[-1])
        y = y.detach().to(torch.float64).reshape(-1, y.shape[-1])
        design = torch.cat([x, torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)], dim=1)
        if self.gram is None:
            self.gram = torch.zeros((design.shape[1], design.shape[1]), dtype=torch.float64, device=x.device)
            self.cross = torch.zeros((design.shape[1], y.shape[1]), dtype=torch.float64, device=x.device)
        self.gram += design.T @ design
        self.cross += design.T @ y

    def solve(self, lam_rel: float) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gram is None:
            raise RuntimeError("No calibration statistics were accumulated")
        k = self.gram.shape[0] - 1
        lam = float(lam_rel) * float(self.gram[:k, :k].diagonal().mean())
        penalty = torch.eye(k + 1, dtype=torch.float64, device=self.gram.device)
        penalty[k, k] = 0.0
        theta = torch.linalg.solve(self.gram + lam * penalty, self.cross)
        return theta[:k].T.float(), theta[k].float()


def _pre_hook(module: nn.Module, store: dict, key: str):
    def capture(_module, inputs):
        store[key] = inputs[0].detach()
    return module.register_forward_pre_hook(capture)


@torch.no_grad()
def _collect(backbone: nn.Module, module: nn.Module, batches: ImageBatches, device: torch.device,
             visit: Callable[[torch.Tensor], None]) -> None:
    store: dict[str, torch.Tensor] = {}
    handle = _pre_hook(module, store, "x")
    try:
        for images in batches():
            store.clear()
            backbone(images.to(device))
            visit(store["x"])
    finally:
        handle.remove()


def _choose(normal: _Normal, lam_grid: Sequence[float],
            holdout_eval: Callable[[list[tuple[str, torch.Tensor, torch.Tensor]]], dict[str, float]]):
    candidates = [(f"{float(lam):g}", *normal.solve(float(lam))) for lam in lam_grid]
    scores = holdout_eval(candidates)
    name = min((n for n, _w, _b in candidates), key=lambda n: scores[n])
    weight, bias = next((w, b) for n, w, b in candidates if n == name)
    return name, weight, bias, scores


@torch.no_grad()
def refit_mlp_fc2_sequential(student_bb: nn.Module, source_bb: nn.Module, calib: ImageBatches,
                             holdout: ImageBatches, lam_grid: Sequence[float], device: torch.device,
                             log: Callable[[str], None] = print) -> list[dict[str, object]]:
    """Per block: refit the student's dense fc2 to the source MLP output on student inputs."""
    rows = []
    layers = student_bb.encoder.layer
    for index, (layer, source_layer) in enumerate(zip(layers, source_bb.encoder.layer)):
        mlp, source_mlp = layer.mlp, source_layer.mlp
        normal = _Normal()

        def features(x):
            return mlp.activation(nn.functional.linear(x.double(), mlp.fc1.weight.double(),
                                                       mlp.fc1.bias.double()))

        def target(x):
            return source_mlp(x.to(source_mlp.fc1.weight.dtype)).double()

        _collect(student_bb, mlp, calib, device, lambda x: normal.add(features(x), target(x)))

        def holdout_eval(candidates):
            sse = {name: 0.0 for name, _w, _b in candidates}
            sse["before"], sst = 0.0, 0.0
            pairs = list(candidates) + [("before", mlp.fc2.weight, mlp.fc2.bias)]

            def visit(x):
                nonlocal sst
                h, y = features(x), target(x)
                for name, w, b in pairs:
                    sse[name] += float((nn.functional.linear(h, w.double(), b.double()) - y).square().sum())
                sst += float(y.square().sum())
            _collect(student_bb, mlp, holdout, device, visit)
            return {name: math.sqrt(value / max(sst, 1e-12)) for name, value in sse.items()}

        name, weight, bias, scores = _choose(normal, lam_grid, holdout_eval)
        applied = scores[name] < scores["before"]
        if applied:
            mlp.fc2.weight.copy_(weight.to(mlp.fc2.weight))
            mlp.fc2.bias.copy_(bias.to(mlp.fc2.bias))
        row = {"block": index, "kind": "mlp_fc2", "lam_rel": float(name), "applied": bool(applied),
               "holdout_nrmse_before": scores["before"], "holdout_nrmse_after": scores[name]}
        rows.append(row)
        log(f"[compensation/mlp] block {index + 1}/{len(layers)} nrmse "
            f"{scores['before']:.4f} -> {scores[name]:.4f} lam={name} applied={applied}")
    return rows


@torch.no_grad()
def refit_attention_output_sequential(dense_bb: nn.Module, reference_bb: nn.Module,
                                      blocks: Sequence[int], calib: ImageBatches,
                                      holdout: ImageBatches, lam_grid: Sequence[float],
                                      device: torch.device,
                                      log: Callable[[str], None] = print) -> list[dict[str, object]]:
    """Per changed block: refit output.dense to the reference attention on the pruned input."""
    rows = []
    for position, block in enumerate(sorted(int(b) for b in blocks), 1):
        layer = dense_bb.encoder.layer[block]
        reference_attention = reference_bb.encoder.layer[block].attention
        dense_out = layer.attention.output.dense
        normal = _Normal()
        store: dict[str, torch.Tensor] = {}

        def run(batches: ImageBatches, visit) -> None:
            handles = [_pre_hook(layer.attention, store, "x"), _pre_hook(dense_out, store, "ctx")]
            try:
                for images in batches():
                    store.clear()
                    dense_bb(images.to(device))
                    y = reference_attention(store["x"])[0]
                    visit(store["ctx"].double(), y.double())
            finally:
                for handle in handles:
                    handle.remove()

        run(calib, normal.add)

        def holdout_eval(candidates):
            sse = {name: 0.0 for name, _w, _b in candidates}
            sse["before"], totals = 0.0, {"sst": 0.0}
            pairs = list(candidates) + [("before", dense_out.weight, dense_out.bias)]

            def visit(ctx, y):
                for name, w, b in pairs:
                    sse[name] += float((nn.functional.linear(ctx, w.double(), b.double()) - y).square().sum())
                totals["sst"] += float(y.square().sum())
            run(holdout, visit)
            return {name: math.sqrt(value / max(totals["sst"], 1e-12)) for name, value in sse.items()}

        name, weight, bias, scores = _choose(normal, lam_grid, holdout_eval)
        applied = scores[name] < scores["before"]
        if applied:
            dense_out.weight.copy_(weight.to(dense_out.weight))
            dense_out.bias.copy_(bias.to(dense_out.bias))
        rows.append({"block": block, "kind": "attention_output", "lam_rel": float(name),
                     "applied": bool(applied), "holdout_nrmse_before": scores["before"],
                     "holdout_nrmse_after": scores[name]})
        log(f"[compensation/o_proj] block {block} ({position}/{len(blocks)}) nrmse "
            f"{scores['before']:.4f} -> {scores[name]:.4f} lam={name} applied={applied}")
    return rows
