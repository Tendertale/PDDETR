"""Candidate importance signals for windowed DINOv2 Encoder pruning.

These are scoring primitives, not a trained pruning policy. Detection gradients
and Q/K activations must be supplied by a later calibration workflow. Scores
must be recalculated after structural cuts and never treated as final quality.
"""

import math

import torch
from torch import nn


def _weighted_gradient(parameter: nn.Parameter) -> torch.Tensor:
    if parameter.grad is None:
        raise ValueError("NViT-style scoring requires detection-loss gradients for every scored parameter")
    return parameter.detach() * parameter.grad.detach()


def nvit_mlp_channel_scores(layer: nn.Module) -> torch.Tensor:
    """Return the NViT-style squared weight-gradient score for each MLP channel."""
    mlp = layer.mlp
    if not (hasattr(mlp, "fc1") and hasattr(mlp, "fc2")):
        raise ValueError(f"MLP scoring requires fc1/fc2, found {type(mlp).__name__}")
    score = _weighted_gradient(mlp.fc1.weight).sum(dim=1)
    if mlp.fc1.bias is not None:
        score = score + _weighted_gradient(mlp.fc1.bias)
    return score.square().detach()


def nvit_style_group_scores(layer: nn.Module) -> dict[str, torch.Tensor]:
    """Squared gate-gradient surrogate for heads, QK pairs, V and MLP units.

    Call after one detection-loss backward pass, then average *squared* scores
    over the fixed calibration batches. This implements NViT's simplified
    group criterion, not a full Hessian and not a direct AP-loss estimate.
    """
    attention = layer.attention.attention
    heads = attention.num_attention_heads
    qk = attention.qk_head_size
    value = attention.value_head_size

    def rows(linear: nn.Linear, width: int) -> torch.Tensor:
        score = _weighted_gradient(linear.weight).sum(dim=1)
        if linear.bias is not None:
            score = score + _weighted_gradient(linear.bias)
        return score.reshape(heads, width)

    q_g = rows(attention.query, qk)
    k_g = rows(attention.key, qk)
    # NViT method 23: Q scores the Q/K action; K is a dependent cut.
    # Its Q and V criteria divide the channel signal by 2 before squaring.
    qk_g = q_g / 2
    v_g = rows(attention.value, value)
    head_g = q_g.sum(dim=1) + k_g.sum(dim=1) + v_g.sum(dim=1)
    result = {"head": head_g.square(), "qk": qk_g.square(), "v": (v_g / 2).square()}

    mlp = layer.mlp
    if hasattr(mlp, "fc1") and hasattr(mlp, "fc2"):
        result["mlp"] = nvit_mlp_channel_scores(layer)
    return {name: score.detach() for name, score in result.items()}


def snp_qk_scores(query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SNP attention-score correlation for paired Q/K channels.

    ``query`` and ``key`` have shape [sequences, heads, tokens, qk_width].
    The paper's full-rank SVD is used; a caller handling long Global attention
    sequences must explicitly arrange sufficient server memory or document an
    approximation separately. Returns mean retention score [heads, qk_width]
    and the numerical effective rank for each [sequences, heads] matrix.
    """
    if query.shape != key.shape or query.ndim != 4 or any(size == 0 for size in query.shape):
        raise ValueError("Q/K activations must have the same [sequences, heads, tokens, width] shape")
    if not torch.isfinite(query).all() or not torch.isfinite(key).all():
        raise ValueError("Q/K activations contain non-finite values")
    q = query.detach().float()
    k = key.detach().float()
    attention_scores = q @ k.transpose(-1, -2)
    u, singular, vh = torch.linalg.svd(attention_scores, full_matrices=False)
    left = u.transpose(-1, -2) @ q
    right = vh @ k
    term = (left * right).abs()
    rank_tolerance = torch.finfo(singular.dtype).eps * singular.shape[-1] * singular[..., :1]
    stable = singular > rank_tolerance
    term = torch.where(stable.unsqueeze(-1), term, torch.zeros_like(term))
    per_channel = term.sum(dim=-2) / (
        q.norm(dim=-2) * k.norm(dim=-2)
    ).clamp_min(1e-12)
    return per_channel.mean(dim=0), stable.sum(dim=-1)


def _evb_sigma2_objective(sigma2: torch.Tensor, s: torch.Tensor, L: int, M: int,
                          xubar: float, alpha: float) -> torch.Tensor:
    """EVB free-energy term from Nakajima et al. (2013), batched over leading dims.

    ``s`` holds the H largest singular values; the matrix is assumed to have no
    residual energy beyond them (rank <= H), matching the attention-score use case.
    """
    tiny = torch.finfo(s.dtype).tiny
    x = s.square() / (M * sigma2.unsqueeze(-1)).clamp_min(tiny)
    safe = x.clamp_min(tiny)
    tau = 0.5 * (safe - (1 + alpha) + ((safe - (1 + alpha)).square() - 4 * alpha).clamp_min(0).sqrt())
    below = safe - safe.log()
    above = (safe - tau) + ((tau + 1) / safe).log() + alpha * (tau / alpha + 1).log()
    return torch.where(x > xubar, above, below).sum(dim=-1) + (L - s.shape[-1]) * sigma2.log()


def _minimize_bounded(func, lower: torch.Tensor, upper: torch.Tensor,
                      iterations: int = 64) -> torch.Tensor:
    """Batched golden-section minimization on per-element [lower, upper] intervals."""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lower, upper
    for _ in range(iterations):
        c = b - ratio * (b - a)
        d = a + ratio * (b - a)
        take_left = func(c) <= func(d)
        a = torch.where(take_left, a, c)
        b = torch.where(take_left, d, b)
    return (a + b) / 2


def vbmf_rank(singular: torch.Tensor, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Empirical-VBMF effective rank of each matrix from its singular values.

    Nakajima et al. 2013 (JMLR 14) analytic EVBMF: the noise variance is estimated by
    minimizing the EVB objective over the paper's candidate interval, then the rank is the
    count of singular values above ``sqrt(M*sigma2*(1+tau_bar)*(1+alpha/tau_bar))`` with
    ``alpha = L/M``, ``L = min(rows, cols)``, ``M = max(rows, cols)``. ``singular`` holds the
    H largest singular values (H <= L) and must carry all nonzero spectral energy. Returns
    the rank clamped to >= 1 and the unclamped raw rank so callers can count fallbacks.
    """
    if singular.ndim < 1 or singular.shape[-1] < 1 or rows < 1 or cols < 1:
        raise ValueError("vbmf_rank needs a nonempty singular-value spectrum and positive dimensions")
    s = singular.detach().float()
    if not torch.isfinite(s).all() or bool((s < 0).any()):
        raise ValueError("Singular values must be finite and nonnegative")
    L, M = min(rows, cols), max(rows, cols)
    H = s.shape[-1]
    if H > L:
        raise ValueError("Singular spectrum longer than the smaller matrix dimension")
    s, _ = torch.sort(s, dim=-1, descending=True)
    alpha = L / M
    tauubar = 2.5129 * math.sqrt(alpha)
    xubar = (1 + tauubar) * (1 + alpha / tauubar)
    eH_ub = int(min(math.ceil(L / (1 + alpha)) - 1, H)) - 1
    upper = s.square().sum(dim=-1) / (L * M)
    if eH_ub + 1 < H:
        lower = torch.maximum(
            s[..., eH_ub + 1].square() / (M * xubar),
            s[..., eH_ub + 1:].square().mean(dim=-1) / M)
    else:
        lower = s[..., -1].square() / (M * xubar)
    tiny = torch.finfo(s.dtype).tiny
    lower = lower.clamp_min(tiny)
    upper = torch.maximum(upper, lower + tiny)
    sigma2 = _minimize_bounded(
        lambda value: _evb_sigma2_objective(value, s, L, M, xubar, alpha), lower, upper)
    threshold = (M * sigma2 * (1 + tauubar) * (1 + alpha / tauubar)).clamp_min(0).sqrt()
    raw = (s > threshold.unsqueeze(-1)).sum(dim=-1)
    return raw.clamp_min(1), raw


def _snp_retention_fast(
    q: torch.Tensor, k: torch.Tensor, rank_policy: str = "full"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SNP retention for ``[batch, tokens, width]`` Q/K without the tokens x tokens SVD.

    ``A = q k^T`` has rank at most ``width``, so ``A = (Qq Ub) S (Qk Vb)^T`` holds exactly with
    the thin QR factors of ``q``/``k`` and the SVD of the ``width x width`` matrix ``Rq Rk^T``.
    Directions beyond ``width`` are null and are masked by the same rank tolerance that the full
    SVD path uses (``eps * tokens * s_max``), so the returned retention and rank counts match
    ``snp_qk_scores`` while replacing a tokens x tokens SVD with a width x width one.
    ``rank_policy="vbmf"`` instead applies the empirical VBMF rank to the width x width core
    ``Rq Rk^T`` whose spectrum equals A's nonzero spectrum; the tokens x tokens matrix is
    rank-limited, so the paper's full-matrix noise model is undefined on it and the core is
    the meaningful input. Returns ``(per_channel, rank, raw_rank)`` where ``raw_rank`` is the
    unclamped VBMF rank (``rank`` after clamping to >= 1) so callers can count fallbacks;
    under ``"full"`` both are the numerical-tolerance count.
    """
    tokens = q.shape[-2]
    q_orth, q_upper = torch.linalg.qr(q)
    k_orth, k_upper = torch.linalg.qr(k)
    core = q_upper @ k_upper.transpose(-1, -2)
    u_core, singular, vh_core = torch.linalg.svd(core, full_matrices=False)
    left = u_core.transpose(-1, -2) @ (q_orth.transpose(-1, -2) @ q)
    right = vh_core @ (k_orth.transpose(-1, -2) @ k)
    term = (left * right).abs()
    if rank_policy == "vbmf":
        rank_counts, raw_counts = vbmf_rank(singular, q.shape[-1], q.shape[-1])
        stable = (torch.arange(singular.shape[-1], device=singular.device)
                  < rank_counts.unsqueeze(-1))
    else:
        rank_tolerance = torch.finfo(singular.dtype).eps * tokens * singular[..., :1]
        stable = singular > rank_tolerance
        rank_counts = stable.sum(dim=-1)
        raw_counts = rank_counts
    term = torch.where(stable.unsqueeze(-1), term, torch.zeros_like(term))
    per_channel = term.sum(dim=-2) / (q.norm(dim=-2) * k.norm(dim=-2)).clamp_min(1e-12)
    return per_channel, rank_counts, raw_counts


def snp_qk_scores_layers(
    query_layers: list[torch.Tensor], key_layers: list[torch.Tensor], mode: str = "fast",
    rank_policy: str = "full", return_raw_ranks: bool = False
) -> tuple[list[torch.Tensor], list[torch.Tensor]] | tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """SNP Q/K retention scores for every Encoder layer in one grouped call.

    ``query_layers[l]``/``key_layers[l]`` are the [sequences, heads, tokens, width] Q/K
    activations of layer ``l``. Matrices are grouped by token count (windowed and global layers
    differ) and scored in one call per group. ``mode="fast"`` uses the exactly equivalent
    ``width x width`` formulation (see ``_snp_retention_fast``); ``mode="reference"`` reproduces
    the original tokens x tokens SVD path for verification. Returns
    ``([heads, width] retention scores per layer, [sequences, heads] effective ranks per layer)``.
    ``rank_policy="full"`` keeps the numerical-tolerance mask; ``"vbmf"`` truncates each
    matrix at its empirical-VBMF rank and reports those (clamped) ranks instead. VBMF is
    applied to the width x width core ``Rq Rk^T`` whose spectrum equals the attention
    matrix's nonzero spectrum (adaptation: the tokens x tokens matrix is rank-limited, so
    the paper's full-matrix noise model is undefined there). VBMF is only implemented on
    the fast path. With ``return_raw_ranks=True`` a third list of unclamped VBMF ranks
    (before the >= 1 fallback) is returned so callers can count zero-rank fallbacks.
    """
    if mode not in {"fast", "reference"}:
        raise ValueError("mode must be 'fast' or 'reference'")
    if rank_policy not in {"full", "vbmf"}:
        raise ValueError("rank_policy must be 'full' or 'vbmf'")
    if rank_policy != "full" and mode != "fast":
        raise ValueError("rank_policy is supported only on the fast SNP path")
    if not query_layers or len(query_layers) != len(key_layers):
        raise ValueError("Q/K layer lists must be nonempty and aligned")
    flattened_q, flattened_k, shapes = [], [], []
    groups: dict[int, list[int]] = {}
    for index, (query, key) in enumerate(zip(query_layers, key_layers)):
        if query.shape != key.shape or query.ndim != 4 or any(size == 0 for size in query.shape):
            raise ValueError("Q/K activations must have the same [sequences, heads, tokens, width] shape")
        if not torch.isfinite(query).all() or not torch.isfinite(key).all():
            raise ValueError("Q/K activations contain non-finite values")
        sequences, heads, tokens, width = query.shape
        shapes.append((sequences, heads, width))
        flattened_q.append(query.detach().float().reshape(sequences * heads, tokens, width))
        flattened_k.append(key.detach().float().reshape(sequences * heads, tokens, width))
        # Windowed and global layers have different token counts, so matrices can only be
        # stacked inside a group that shares the token count.
        groups.setdefault(tokens, []).append(index)
    scores: list[torch.Tensor | None] = [None] * len(query_layers)
    ranks: list[torch.Tensor | None] = [None] * len(query_layers)
    raw_ranks: list[torch.Tensor | None] = [None] * len(query_layers)
    for indices in groups.values():
        q = torch.cat([flattened_q[index] for index in indices], dim=0)
        k = torch.cat([flattened_k[index] for index in indices], dim=0)
        if mode == "fast":
            per_channel, rank_counts, raw_counts = _snp_retention_fast(q, k, rank_policy)
        else:
            attention_scores = q @ k.transpose(-1, -2)
            u, singular, vh = torch.linalg.svd(attention_scores, full_matrices=False)
            term = ((u.transpose(-1, -2) @ q) * (vh @ k)).abs()
            rank_tolerance = torch.finfo(singular.dtype).eps * singular.shape[-1] * singular[..., :1]
            stable = singular > rank_tolerance
            term = torch.where(stable.unsqueeze(-1), term, torch.zeros_like(term))
            per_channel = term.sum(dim=-2) / (q.norm(dim=-2) * k.norm(dim=-2)).clamp_min(1e-12)
            rank_counts = stable.sum(dim=-1)
            raw_counts = rank_counts
        offset = 0
        for index in indices:
            sequences, heads, width = shapes[index]
            count = sequences * heads
            scores[index] = per_channel[offset:offset + count].reshape(sequences, heads, width).mean(dim=0)
            ranks[index] = rank_counts[offset:offset + count].reshape(sequences, heads)
            raw_ranks[index] = raw_counts[offset:offset + count].reshape(sequences, heads)
            offset += count
    if return_raw_ranks:
        return scores, ranks, raw_ranks
    return scores, ranks


def snp_value_scores(value_weight: torch.Tensor, heads: int) -> torch.Tensor:
    """SNP inter-head value-channel diversity from projection weight rows.

    Higher scores retain channels that are less redundant across all heads.
    Returns [heads, value_width] and does not allocate a cross-layer budget.
    """
    if heads <= 0 or value_weight.ndim != 2 or value_weight.shape[0] % heads:
        raise ValueError("Value weight rows must divide evenly into attention heads")
    value_width = value_weight.shape[0] // heads
    weights = value_weight.detach().float()
    weights = torch.nn.functional.normalize(weights, dim=1, eps=1e-12)
    cosine = weights @ weights.transpose(0, 1)
    return (1 - cosine.abs()).sum(dim=1).reshape(heads, value_width)


def snp_value_residual_scores(layer: nn.Module, value_rms: torch.Tensor) -> torch.Tensor:
    """SNP value-channel diversity weighted by the residual magnitude of each channel.

    ``score(h, c) = div(h, c) * ||lambda1 . O[:, i]||_2 * rms(v_i)`` where ``div`` is
    ``snp_value_scores`` on the value projection rows, ``O`` is the attention output
    projection, ``lambda1`` the first LayerScale vector, ``i = h*value_width + c``, and
    ``value_rms`` the per-channel activation RMS of the value projection output
    [heads*value_width]. Returns [heads, value_width].
    """
    attention = layer.attention
    attn = attention.attention
    heads, value_width = attn.num_attention_heads, attn.value_head_size
    output_weight = attention.output.dense.weight
    lam = layer.layer_scale1.lambda1
    rms = value_rms.detach().float().reshape(-1)
    if output_weight.ndim != 2 or output_weight.shape[1] != heads * value_width:
        raise ValueError("Output projection columns must match heads*value_width")
    if lam.ndim != 1 or lam.numel() != output_weight.shape[0]:
        raise ValueError("layer_scale1.lambda1 must match the output projection rows")
    if rms.numel() != heads * value_width or not torch.isfinite(rms).all():
        raise ValueError("value_rms must hold one finite RMS per heads*value_width channel")
    diversity = snp_value_scores(attn.value.weight, heads)
    residual = (lam.detach().float().unsqueeze(1) * output_weight.detach().float()).norm(dim=0)
    return (diversity.reshape(-1) * residual * rms).reshape(heads, value_width)


def taylor_attention_unit_scores(layer: nn.Module) -> dict[str, torch.Tensor]:
    """Unsquared first-order weight-gradient terms for QK pairs and V/O units.

    Call after a single-sample detection-loss backward. Keys: ``qk_q``/``qk_k`` are the
    per-row terms of the query/key projections (rows, plus bias), ``v_v`` the value
    projection row terms, ``v_o`` the output-projection column terms (no bias).
    Shapes [heads, qk_head_size] / [heads, value_head_size]; squaring and averaging
    over calibration samples is the caller's job.
    """
    attention = layer.attention
    attn = attention.attention
    heads, qk, value = attn.num_attention_heads, attn.qk_head_size, attn.value_head_size

    def row_terms(linear: nn.Linear) -> torch.Tensor:
        term = _weighted_gradient(linear.weight).sum(dim=1)
        if linear.bias is not None:
            term = term + _weighted_gradient(linear.bias)
        return term

    output_dense = attention.output.dense
    if output_dense.weight.shape[1] != heads * value:
        raise ValueError("Output projection columns must match heads*value_head_size")
    return {
        "qk_q": row_terms(attn.query).reshape(heads, qk).detach(),
        "qk_k": row_terms(attn.key).reshape(heads, qk).detach(),
        "v_v": row_terms(attn.value).reshape(heads, value).detach(),
        "v_o": _weighted_gradient(output_dense.weight).sum(dim=0).reshape(heads, value).detach(),
    }
