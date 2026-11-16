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


def _chol_factor(cov: torch.Tensor, eps_rel: float = 1e-6) -> torch.Tensor:
    """Lower-triangular Cholesky factor ``L`` of regularized second-moment matrix ``cov``."""
    d = cov.shape[-1]
    diag_mean = float(cov.diagonal().mean().clamp_min(1e-12))
    reg = cov + (eps_rel * diag_mean) * torch.eye(d, dtype=torch.float64, device=cov.device)
    try:
        return torch.linalg.cholesky(reg)
    except RuntimeError:
        eigvals, eigvecs = torch.linalg.eigh(reg)
        eigvals = eigvals.clamp_min(eps_rel * diag_mean)
        return torch.linalg.qr((eigvecs * eigvals.sqrt().unsqueeze(0)).T)[1].T


@torch.no_grad()
def _build_svd_qkv_weights(
    ref_attn: nn.Module,
    ref_out: nn.Linear,
    stu_attn: nn.Module,
    q_cov: torch.Tensor,
    k_cov: torch.Tensor,
    v_cov: torch.Tensor,
    use_qk_svd: bool,
    use_vo_svd: bool,
) -> dict[str, torch.Tensor | None]:
    """Compute whitened SVD principal-component weights for pruned Q/K and/or V heads."""
    heads = int(ref_attn.num_attention_heads)
    d_q0, d_v0 = int(ref_attn.qk_head_size), int(ref_attn.value_head_size)
    r_q, r_v = int(stu_attn.qk_head_size), int(stu_attn.value_head_size)
    hidden = int(ref_attn.query.in_features)
    scale_fold = math.sqrt(r_q / d_q0)

    wq_ref = ref_attn.query.weight.detach().double().reshape(heads, d_q0, hidden)
    bq_ref = (ref_attn.query.bias.detach().double().reshape(heads, d_q0)
              if ref_attn.query.bias is not None else None)
    wk_ref = ref_attn.key.weight.detach().double().reshape(heads, d_q0, hidden)
    bk_ref = (ref_attn.key.bias.detach().double().reshape(heads, d_q0)
              if ref_attn.key.bias is not None else None)
    wv_ref = ref_attn.value.weight.detach().double().reshape(heads, d_v0, hidden)
    bv_ref = (ref_attn.value.bias.detach().double().reshape(heads, d_v0)
              if ref_attn.value.bias is not None else None)
    wo_ref = ref_out.weight.detach().double().reshape(hidden, heads, d_v0)

    wq_new = stu_attn.query.weight.detach().clone()
    bq_new = stu_attn.query.bias.detach().clone() if stu_attn.query.bias is not None else None
    wk_new = stu_attn.key.weight.detach().clone()
    bk_new = stu_attn.key.bias.detach().clone() if stu_attn.key.bias is not None else None
    wv_new = stu_attn.value.weight.detach().clone()
    bv_new = stu_attn.value.bias.detach().clone() if stu_attn.value.bias is not None else None

    if use_qk_svd and r_q < d_q0:
        wq_heads, bq_heads, wk_heads, bk_heads = [], [], [], []
        for h in range(heads):
            lq = _chol_factor(q_cov[h])
            lk = _chol_factor(k_cov[h])
            u, s, vh = torch.linalg.svd(lq.T @ lk, full_matrices=False)
            u_r = u[:, :r_q]
            v_r = vh[:r_q, :].T
            s_sqrt = torch.sqrt(s[:r_q].clamp_min(0.0))
            xq = torch.linalg.solve_triangular(lq.T, u_r, upper=True)
            xk = torch.linalg.solve_triangular(lk.T, v_r, upper=True)
            a_h = (s_sqrt.unsqueeze(1) * xq.T) * math.sqrt(scale_fold)
            b_h = (s_sqrt.unsqueeze(1) * xk.T) * math.sqrt(scale_fold)
            wq_heads.append(a_h @ wq_ref[h])
            wk_heads.append(b_h @ wk_ref[h])
            if bq_ref is not None:
                bq_heads.append(a_h @ bq_ref[h])
            if bk_ref is not None:
                bk_heads.append(b_h @ bk_ref[h])
        wq_new = torch.cat(wq_heads, dim=0).to(stu_attn.query.weight.dtype)
        wk_new = torch.cat(wk_heads, dim=0).to(stu_attn.key.weight.dtype)
        if bq_new is not None and bq_heads:
            bq_new = torch.cat(bq_heads, dim=0).to(stu_attn.query.bias.dtype)
        if bk_new is not None and bk_heads:
            bk_new = torch.cat(bk_heads, dim=0).to(stu_attn.key.bias.dtype)

    if use_vo_svd and r_v < d_v0:
        wv_heads, bv_heads = [], []
        for h in range(heads):
            lv = _chol_factor(v_cov[h])
            u_v, _s_v, _vh_v = torch.linalg.svd(lv.T @ wo_ref[:, h, :].T, full_matrices=False)
            u_vr = u_v[:, :r_v]
            xv = torch.linalg.solve_triangular(lv.T, u_vr, upper=True)
            c_h = xv.T
            wv_heads.append(c_h @ wv_ref[h])
            if bv_ref is not None:
                bv_heads.append(c_h @ bv_ref[h])
        wv_new = torch.cat(wv_heads, dim=0).to(stu_attn.value.weight.dtype)
        if bv_new is not None and bv_heads:
            bv_new = torch.cat(bv_heads, dim=0).to(stu_attn.value.bias.dtype)

    return {
        "wq": wq_new, "bq": bq_new,
        "wk": wk_new, "bk": bk_new,
        "wv": wv_new, "bv": bv_new,
    }


def _load_qkv_weights(stu_attn: nn.Module, qkv: dict[str, torch.Tensor | None]) -> None:
    stu_attn.query.weight.copy_(qkv["wq"])
    if stu_attn.query.bias is not None and qkv["bq"] is not None:
        stu_attn.query.bias.copy_(qkv["bq"])
    stu_attn.key.weight.copy_(qkv["wk"])
    if stu_attn.key.bias is not None and qkv["bk"] is not None:
        stu_attn.key.bias.copy_(qkv["bk"])
    stu_attn.value.weight.copy_(qkv["wv"])
    if stu_attn.value.bias is not None and qkv["bv"] is not None:
        stu_attn.value.bias.copy_(qkv["bv"])


@torch.no_grad()
def refit_attention_output_sequential(dense_bb: nn.Module, reference_bb: nn.Module,
                                      blocks: Sequence[int], calib: ImageBatches,
                                      holdout: ImageBatches, lam_grid: Sequence[float],
                                      device: torch.device,
                                      log: Callable[[str], None] = print) -> list[dict[str, object]]:
    """Per changed block: evaluate o_proj_ls, qk_svd_o_proj_ls, and qkv_svd_o_proj_ls,
    and keep the candidate that achieves the strictly lowest holdout NRMSE."""
    rows = []
    for position, block in enumerate(sorted(int(b) for b in blocks), 1):
        layer = dense_bb.encoder.layer[block]
        reference_attention = reference_bb.encoder.layer[block].attention
        dense_out = layer.attention.output.dense
        stu_attn = getattr(layer.attention, "attention", None)
        ref_attn = getattr(reference_attention, "attention", None)
        ref_out = getattr(getattr(reference_attention, "output", None), "dense", None)

        can_svd = (
            stu_attn is not None and ref_attn is not None and ref_out is not None
            and hasattr(stu_attn, "qk_head_size") and hasattr(ref_attn, "qk_head_size")
            and (int(stu_attn.qk_head_size) < int(ref_attn.qk_head_size)
                 or int(stu_attn.value_head_size) < int(ref_attn.value_head_size))
        )

        if not can_svd:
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
            rows.append({"block": block, "kind": "attention_output", "variant": "o_proj_ls",
                         "lam_rel": float(name), "applied": bool(applied),
                         "holdout_nrmse_before": scores["before"], "holdout_nrmse_after": scores[name]})
            log(f"[compensation/o_proj] block {block} ({position}/{len(blocks)}) nrmse "
                f"{scores['before']:.4f} -> {scores[name]:.4f} lam={name} applied={applied}")
            continue

        heads = int(ref_attn.num_attention_heads)
        d_q0, d_v0 = int(ref_attn.qk_head_size), int(ref_attn.value_head_size)
        r_q, r_v = int(stu_attn.qk_head_size), int(stu_attn.value_head_size)
        q_cov = torch.zeros((heads, d_q0, d_q0), dtype=torch.float64, device=device)
        k_cov = torch.zeros((heads, d_q0, d_q0), dtype=torch.float64, device=device)
        v_cov = torch.zeros((heads, d_v0, d_v0), dtype=torch.float64, device=device)
        n_tokens = 0

        calib_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        holdout_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        normal_base = _Normal()

        wq_r = ref_attn.query.weight.double()
        bq_r = ref_attn.query.bias.double() if ref_attn.query.bias is not None else None
        wk_r = ref_attn.key.weight.double()
        bk_r = ref_attn.key.bias.double() if ref_attn.key.bias is not None else None
        wv_r = ref_attn.value.weight.double()
        bv_r = ref_attn.value.bias.double() if ref_attn.value.bias is not None else None

        def collect_calib(x: torch.Tensor) -> None:
            nonlocal n_tokens
            y = reference_attention(x)[0]
            ctx = stu_attn(x)[0]
            normal_base.add(ctx.double(), y.double())
            x_d = x.detach().to(torch.float64).reshape(-1, x.shape[-1])
            q_all = nn.functional.linear(x_d, wq_r, bq_r).reshape(-1, heads, d_q0)
            k_all = nn.functional.linear(x_d, wk_r, bk_r).reshape(-1, heads, d_q0)
            v_all = nn.functional.linear(x_d, wv_r, bv_r).reshape(-1, heads, d_v0)
            q_cov.add_(torch.einsum("nhd,nhe->hde", q_all, q_all))
            k_cov.add_(torch.einsum("nhd,nhe->hde", k_all, k_all))
            v_cov.add_(torch.einsum("nhd,nhe->hde", v_all, v_all))
            n_tokens += int(x_d.shape[0])
            calib_pairs.append((x.detach().cpu(), y.detach().cpu()))

        def collect_holdout(x: torch.Tensor) -> None:
            y = reference_attention(x)[0]
            holdout_pairs.append((x.detach().cpu(), y.detach().cpu()))

        _collect(dense_bb, layer.attention, calib, device, collect_calib)
        _collect(dense_bb, layer.attention, holdout, device, collect_holdout)
        q_cov.div_(max(n_tokens, 1))
        k_cov.div_(max(n_tokens, 1))
        v_cov.div_(max(n_tokens, 1))

        orig_qkv = {
            "wq": stu_attn.query.weight.detach().clone(),
            "bq": stu_attn.query.bias.detach().clone() if stu_attn.query.bias is not None else None,
            "wk": stu_attn.key.weight.detach().clone(),
            "bk": stu_attn.key.bias.detach().clone() if stu_attn.key.bias is not None else None,
            "wv": stu_attn.value.weight.detach().clone(),
            "bv": stu_attn.value.bias.detach().clone() if stu_attn.value.bias is not None else None,
        }
        orig_out_w = dense_out.weight.detach().clone()
        orig_out_b = dense_out.bias.detach().clone()

        def eval_cached_holdout(candidates, include_before: bool = False):
            sse = {name: 0.0 for name, _w, _b in candidates}
            pairs = list(candidates)
            if include_before:
                sse["before"] = 0.0
                pairs.append(("before", orig_out_w, orig_out_b))
            sst = 0.0
            for x_cpu, y_cpu in holdout_pairs:
                x_dev = x_cpu.to(device)
                y_dev = y_cpu.to(device, dtype=torch.float64)
                ctx = stu_attn(x_dev)[0].double()
                for name, w, b in pairs:
                    sse[name] += float((nn.functional.linear(ctx, w.double(), b.double()) - y_dev).square().sum())
                sst += float(y_dev.square().sum())
            return {name: math.sqrt(value / max(sst, 1e-12)) for name, value in sse.items()}

        name_base, w_base, b_base, scores_base = _choose(
            normal_base, lam_grid, lambda cands: eval_cached_holdout(cands, include_before=True)
        )
        score_before = scores_base["before"]
        best_variant = "o_proj_ls"
        best_lam = name_base
        best_score = scores_base[name_base]
        best_qkv = orig_qkv
        best_w, best_b = w_base, b_base

        svd_modes: list[tuple[str, bool, bool]] = []
        if r_q < d_q0:
            svd_modes.append(("qk_svd_o_proj_ls", True, False))
        if r_v < d_v0:
            svd_modes.append(("qkv_svd_o_proj_ls", r_q < d_q0, True))

        for variant_name, use_qk, use_vo in svd_modes:
            _load_qkv_weights(stu_attn, orig_qkv)
            cand_qkv = _build_svd_qkv_weights(
                ref_attn, ref_out, stu_attn, q_cov, k_cov, v_cov, use_qk_svd=use_qk, use_vo_svd=use_vo
            )
            _load_qkv_weights(stu_attn, cand_qkv)
            normal_svd = _Normal()
            for x_cpu, y_cpu in calib_pairs:
                ctx = stu_attn(x_cpu.to(device))[0].double()
                normal_svd.add(ctx, y_cpu.to(device, dtype=torch.float64))
            lam_name, w_cand, b_cand, scores_cand = _choose(
                normal_svd, lam_grid, lambda cands: eval_cached_holdout(cands, include_before=False)
            )
            if scores_cand[lam_name] < best_score:
                best_variant = variant_name
                best_lam = lam_name
                best_score = scores_cand[lam_name]
                best_qkv = cand_qkv
                best_w, best_b = w_cand, b_cand

        applied = best_score < score_before
        if applied:
            _load_qkv_weights(stu_attn, best_qkv)
            dense_out.weight.copy_(best_w.to(dense_out.weight))
            dense_out.bias.copy_(best_b.to(dense_out.bias))
        else:
            _load_qkv_weights(stu_attn, orig_qkv)
            dense_out.weight.copy_(orig_out_w)
            dense_out.bias.copy_(orig_out_b)

        del calib_pairs, holdout_pairs
        rows.append({
            "block": block,
            "kind": "attention_output",
            "variant": best_variant if applied else "before",
            "lam_rel": float(best_lam),
            "applied": bool(applied),
            "holdout_nrmse_before": score_before,
            "holdout_nrmse_after": best_score if applied else score_before,
            "holdout_nrmse_o_proj_ls": scores_base[name_base],
        })
        log(f"[compensation/{best_variant}] block {block} ({position}/{len(blocks)}) nrmse "
            f"{score_before:.4f} -> {best_score:.4f} (o_proj_ls={scores_base[name_base]:.4f}) "
            f"lam={best_lam} applied={applied}")
    return rows
