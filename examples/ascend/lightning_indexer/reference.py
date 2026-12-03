"""PyTorch FP32/FP64 reference implementations, accuracy metrics, and realistic Top-K index generators.

Implements the mathematical contract for DeepSeek-V4.1-Flash CSA2 / DSA sparse
Lightning Indexer backward propagation:

For each batch ``b``, query position ``t in [0, S_q)``, candidate slot ``m in [0, K)``,
and key index ``s = indices[b, t, m]``:

- Invalid slots (``s < 0`` or ``s >= S_k``) are masked out (no read, zero contribution).
- Forward:
    A[b, t, h, m] = scale * dot(q[b, t, h, :], k[b, s, :])
    R[b, t, h, m] = max(0, A[b, t, h, m])
    I[b, t, m]    = sum_h w[b, t, h] * R[b, t, h, m]   (0 if invalid)
- Backward:
    dA[b, t, h, m] = dI[b, t, m] * w[b, t, h] * 1(A[b, t, h, m] > 0) * 1(valid)
    dw[b, t, h]    = sum_{m valid} dI[b, t, m] * R[b, t, h, m]
    dq[b, t, h, :] = scale * sum_{m valid} dA[b, t, h, m] * k[b, s, :]
    dk[b, s, :]   += scale * sum_h dA[b, t, h, m] * q[b, t, h, :]
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# PyTorch Reference Implementations (Autograd Gold & Analytical FP32)
# ---------------------------------------------------------------------------

def ref_lightning_indexer_sparse_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Differentiable PyTorch reference for sparse Lightning Indexer forward."""
    B, S_q, H, D = q.shape
    B_k, S_k, D_k = k.shape
    assert B == B_k and D == D_k, f"Shape mismatch: q={q.shape}, k={k.shape}"
    assert w.shape == (B, S_q, H), f"Shape mismatch: w={w.shape}, expected {(B, S_q, H)}"
    assert indices.shape[:2] == (B, S_q), f"Shape mismatch: indices={indices.shape}"
    assert S_k > 0, "S_k must be positive"

    valid = (indices >= 0) & (indices < S_k)
    safe_idx = indices.clamp(0, S_k - 1).to(torch.long)

    batch_idx = torch.arange(B, device=k.device, dtype=torch.long).view(B, 1, 1)
    k_gathered = k[batch_idx, safe_idx]
    k_gathered = k_gathered * valid.unsqueeze(-1).to(k_gathered.dtype)

    A = torch.einsum("bqhd,bqkd->bqhk", q, k_gathered) * scale
    R = F.relu(A)
    I = torch.einsum("bqh,bqhk->bqk", w, R)
    I = torch.where(valid, I, torch.zeros_like(I))
    return I


def ref_lightning_indexer_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    dI: torch.Tensor,
    scale: float = 1.0,
    q_chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gold-standard FP32 backward reference via chunked ``torch.autograd.grad``."""
    B, S_q, H, D = q.shape
    _, S_k, _ = k.shape
    device = q.device

    q_fp32 = q.detach().to(torch.float32)
    k_fp32 = k.detach().to(torch.float32)
    w_fp32 = w.detach().to(torch.float32)
    dI_fp32 = dI.detach().to(torch.float32)

    dq_out = torch.empty((B, S_q, H, D), dtype=torch.float32, device=device)
    dk_out = torch.zeros((B, S_k, D), dtype=torch.float32, device=device)
    dw_out = torch.empty((B, S_q, H), dtype=torch.float32, device=device)

    with torch.enable_grad():
        for t0 in range(0, S_q, q_chunk_size):
            t1 = min(S_q, t0 + q_chunk_size)
            q_c = q_fp32[:, t0:t1].detach().requires_grad_(True)
            k_c = k_fp32.detach().requires_grad_(True)
            w_c = w_fp32[:, t0:t1].detach().requires_grad_(True)
            idx_c = indices[:, t0:t1]
            dI_c = dI_fp32[:, t0:t1]

            I_c = ref_lightning_indexer_sparse_fwd(q_c, k_c, w_c, idx_c, scale=scale)
            dq_c, dk_c, dw_c = torch.autograd.grad(
                outputs=I_c,
                inputs=(q_c, k_c, w_c),
                grad_outputs=dI_c,
            )
            dq_out[:, t0:t1] = dq_c
            dk_out += dk_c
            dw_out[:, t0:t1] = dw_c

    return dq_out, dk_out, dw_out


@torch.no_grad()
def ref_lightning_indexer_sparse_bwd_analytical(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    dI: torch.Tensor,
    scale: float = 1.0,
    q_chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent closed-form FP32 analytical backward reference for large shapes."""
    B, S_q, H, D = q.shape
    _, S_k, _ = k.shape
    device = q.device

    q_fp32 = q.to(torch.float32)
    k_fp32 = k.to(torch.float32)
    w_fp32 = w.to(torch.float32)
    dI_fp32 = dI.to(torch.float32)

    dq_out = torch.empty((B, S_q, H, D), dtype=torch.float32, device=device)
    dk_out = torch.zeros((B, S_k, D), dtype=torch.float32, device=device)
    dw_out = torch.empty((B, S_q, H), dtype=torch.float32, device=device)
    batch_idx = torch.arange(B, device=device, dtype=torch.long).view(B, 1, 1)

    for t0 in range(0, S_q, q_chunk_size):
        t1 = min(S_q, t0 + q_chunk_size)
        q_c = q_fp32[:, t0:t1]
        w_c = w_fp32[:, t0:t1]
        idx_c = indices[:, t0:t1]
        dI_c = dI_fp32[:, t0:t1]

        valid = (idx_c >= 0) & (idx_c < S_k)
        safe_idx = idx_c.clamp(0, S_k - 1).to(torch.long)
        k_g = k_fp32[batch_idx, safe_idx] * valid.unsqueeze(-1).to(torch.float32)

        A = torch.einsum("bqhd,bqkd->bqhk", q_c, k_g) * scale
        valid_pos = valid.unsqueeze(2) & (A > 0)
        R = torch.where(valid_pos, A, torch.zeros_like(A))

        dw_out[:, t0:t1] = (R * dI_c.unsqueeze(2)).sum(dim=-1)
        dA = torch.where(valid_pos, w_c.unsqueeze(-1) * dI_c.unsqueeze(2), torch.zeros_like(A))
        dq_out[:, t0:t1] = torch.einsum("bqhk,bqkd->bqhd", dA, k_g) * scale

        dk_local = torch.einsum("bqhk,bqhd->bqkd", dA, q_c) * scale
        dk_local = dk_local * valid.unsqueeze(-1).to(torch.float32)

        for b in range(B):
            valid_b = valid[b].reshape(-1)
            if valid_b.any():
                idx_b = safe_idx[b].reshape(-1)[valid_b]
                src_b = dk_local[b].reshape(-1, D)[valid_b]
                dk_out[b].index_add_(0, idx_b, src_b)

    return dq_out, dk_out, dw_out


# ---------------------------------------------------------------------------
# Realistic Top-K Index Generators (DeepSeek-V4.1-Flash / DSA Training)
# ---------------------------------------------------------------------------

def make_unique_topk_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int = 512,
    *,
    valid_counts: torch.Tensor | None = None,
    sink_tokens: int = 0,
    sorted_rows: bool = True,
    seed: int = 42,
    shuffle_invalid: bool = False,
) -> torch.Tensor:
    """Small-shape generator with exact per-row ``valid_counts`` and optional shuffled ``-1``."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    if valid_counts is None:
        v_counts = torch.full((B, S_q), min(K, S_k), dtype=torch.int32)
    else:
        v_counts = valid_counts.to("cpu", dtype=torch.int32)

    if S_k <= 0:
        return indices

    for b in range(B):
        for t in range(S_q):
            cnt = min(int(v_counts[b, t].item()), K, S_k)
            if cnt <= 0:
                continue
            if sink_tokens > 0 and S_k >= sink_tokens:
                n_sink = min(sink_tokens, cnt)
                row_vals = list(range(n_sink))
                rem = cnt - n_sink
                if rem > 0 and S_k > n_sink:
                    pool = torch.randperm(S_k - n_sink, generator=gen)[:rem] + n_sink
                    row_vals.extend(pool.tolist())
                chosen = torch.tensor(row_vals, dtype=torch.int32)
            else:
                chosen = torch.randperm(S_k, generator=gen)[:cnt].to(torch.int32)
            if sorted_rows:
                chosen = torch.sort(chosen).values
            indices[b, t, :cnt] = chosen
            if shuffle_invalid and cnt < K:
                perm = torch.randperm(K, generator=gen)
                indices[b, t] = indices[b, t, perm]

    return indices


def make_random_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int = 512,
    *,
    sorted_rows: bool = True,
    sink_tokens: int = 0,
    seed: int = 99,
) -> torch.Tensor:
    """Vectorized uniform random unique Top-K indices in ``[0, S_k)`` (trailing ``-1`` if ``S_k < K``).

    Matches FlashMLA / DSA Context-Parallelism evaluation convention.
    """
    valid_k = min(K, S_k)
    N_q = B * S_q
    indices = torch.full((N_q, K), -1, dtype=torch.int32)
    if valid_k == 0:
        return indices.view(B, S_q, K)

    n_sink = min(max(0, sink_tokens), valid_k)
    rem_k = valid_k - n_sink
    pool_sk = S_k - n_sink

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    if n_sink > 0:
        indices[:, :n_sink] = torch.arange(n_sink, dtype=torch.int32).view(1, n_sink)

    if rem_k > 0:
        if pool_sk <= 65536:
            chunk = max(1, min(N_q, 8_000_000 // max(pool_sk, 1)))
            for s0 in range(0, N_q, chunk):
                s1 = min(N_q, s0 + chunk)
                r = torch.rand((s1 - s0, pool_sk), generator=gen, dtype=torch.float32)
                picked = torch.topk(r, rem_k, dim=-1, largest=False, sorted=False).indices.to(torch.int32) + n_sink
                indices[s0:s1, n_sink:valid_k] = picked
        else:
            # Stratified uniform sampling for huge S_k (e.g. 192K..1M): O(N_q * K), 100% unique.
            bucket_w = pool_sk // rem_k
            starts = (n_sink + torch.arange(rem_k, dtype=torch.int64) * bucket_w).view(1, rem_k)
            offsets = torch.randint(0, bucket_w, (N_q, rem_k), generator=gen, dtype=torch.int64)
            picked = (starts + offsets).to(torch.int32)
            indices[:, n_sink:valid_k] = picked

    if sorted_rows:
        indices[:, :valid_k] = torch.sort(indices[:, :valid_k], dim=-1).values
    elif pool_sk > 65536 or n_sink > 0:
        # Shuffle valid prefix so unsorted order is genuinely unsorted in key-index space.
        perm = torch.rand((N_q, valid_k), generator=gen, dtype=torch.float32).argsort(dim=-1)
        indices[:, :valid_k] = torch.gather(indices[:, :valid_k], 1, perm)

    return indices.view(B, S_q, K)


def make_causal_random_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int = 512,
    *,
    sorted_rows: bool = True,
    sink_tokens: int = 0,
    seed: int = 99,
) -> torch.Tensor:
    """Realistic causal prefill Top-K indices: query ``t`` samples uniquely from ``[0, min(t+1, S_k))``.

    - For ``t < min(K, S_k)``: exact causal prefix ``[0, 1, ..., t]`` padded with trailing ``-1``.
    - For ``t >= min(K, S_k)``: ``min(K, S_k)`` unique keys sampled uniformly without replacement
      from ``[0, min(t+1, S_k))`` (retaining ``[0..sink_tokens-1]`` when ``sink_tokens > 0``),
      sorted ascending when ``sorted_rows=True``.
    """
    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    if S_k <= 0 or S_q <= 0:
        return indices

    ramp_q = min(S_q, K, S_k)
    if ramp_q > 0:
        t_pos = torch.arange(ramp_q, dtype=torch.int32).view(ramp_q, 1)
        k_pos = torch.arange(K, dtype=torch.int32).view(1, K)
        ramp = torch.where(k_pos <= t_pos, k_pos, torch.full_like(k_pos, -1))
        indices[:, :ramp_q, :] = ramp.unsqueeze(0)

    if S_q <= ramp_q:
        return indices

    # Remaining queries t in [ramp_q, S_q)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    valid_k = min(K, S_k)
    n_sink = min(max(0, sink_tokens), valid_k)
    rem_k = valid_k - n_sink

    if S_k <= valid_k:
        # Every t >= ramp_q sees the full short sequence [0..S_k-1] with trailing -1.
        full_row = torch.arange(valid_k, dtype=torch.int32).view(1, 1, valid_k)
        indices[:, ramp_q:, :valid_k] = full_row
        if not sorted_rows:
            rem_rows = B * (S_q - ramp_q)
            perm = torch.rand((rem_rows, valid_k), generator=gen, dtype=torch.float32).argsort(dim=-1)
            sub = indices[:, ramp_q:, :valid_k].reshape(rem_rows, valid_k)
            indices[:, ramp_q:, :valid_k] = torch.gather(sub, 1, perm).view(B, S_q - ramp_q, valid_k)
        return indices

    # General case: S_k > K and t >= K, so every query has K valid causal keys in [0, min(t+1, S_k)).
    t_all = torch.arange(ramp_q, S_q, dtype=torch.int64)
    end_all = torch.clamp(t_all + 1, max=S_k)  # each >= K + 1 > K
    if n_sink > 0:
        indices[:, ramp_q:, :n_sink] = torch.arange(n_sink, dtype=torch.int32).view(1, 1, n_sink)

    if S_k <= 65536:
        chunk = max(1, min(len(t_all), 8_000_000 // max(S_k, 1)))
        col = torch.arange(S_k, dtype=torch.int64).view(1, S_k)
        for b in range(B):
            for c0 in range(0, len(t_all), chunk):
                c1 = min(len(t_all), c0 + chunk)
                ends = end_all[c0:c1].view(-1, 1)
                r = torch.rand((c1 - c0, S_k), generator=gen, dtype=torch.float32)
                mask = (col < n_sink) | (col >= ends)
                r.masked_fill_(mask, 2.0)
                picked = torch.topk(r, rem_k, dim=-1, largest=False, sorted=False).indices.to(torch.int32)
                indices[b, ramp_q + c0 : ramp_q + c1, n_sink:valid_k] = picked
    else:
        # Stratified causal sampling for huge S_k (>65536): O(N_q * K), 100% unique & causal.
        pool_len = (end_all - n_sink).view(1, -1, 1)  # [1, Q_rem, 1]
        bucket_w = torch.clamp(pool_len // rem_k, min=1)
        k_idx = torch.arange(rem_k, dtype=torch.int64).view(1, 1, rem_k)
        starts = n_sink + k_idx * bucket_w
        rand_u = torch.rand((B, len(t_all), rem_k), generator=gen, dtype=torch.float32)
        offsets = (rand_u * bucket_w.to(torch.float32)).to(torch.int64)
        indices[:, ramp_q:, n_sink:valid_k] = (starts + offsets).to(torch.int32)

    if sorted_rows:
        indices[:, ramp_q:, :valid_k] = torch.sort(indices[:, ramp_q:, :valid_k], dim=-1).values
    elif S_k > 65536 or n_sink > 0:
        rem_rows = B * (S_q - ramp_q)
        perm = torch.rand((rem_rows, valid_k), generator=gen, dtype=torch.float32).argsort(dim=-1)
        sub = indices[:, ramp_q:, :valid_k].reshape(rem_rows, valid_k)
        indices[:, ramp_q:, :valid_k] = torch.gather(sub, 1, perm).view(B, S_q - ramp_q, valid_k)

    return indices


def make_topk_realistic_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int = 512,
    *,
    sink_tokens: int = 4,
    local_win: int = 64,
    span_len: int = 8,
    num_spans: int = 12,
    seed: int = 99,
) -> torch.Tensor:
    """Mid/late-training Top-K pattern: 4 sinks + 64 local window + 12x8 remote spans + 348 isolated tokens.

    Strictly unique per row via disjoint interval bijection, sorted ascending.
    Falls back to ``make_random_indices(..., sorted_rows=True)`` when ``S_k`` is too small.
    """
    isolated_total = K - sink_tokens - local_win - num_spans * span_len
    if S_k < K or isolated_total < 0 or (isolated_total % num_spans) != 0:
        return make_random_indices(B, S_q, S_k, K, sorted_rows=True, sink_tokens=sink_tokens, seed=seed)

    iso_per_seg = isolated_total // num_spans
    rem_space = S_k - sink_tokens - local_win
    seg_w = rem_space // num_spans
    if seg_w < span_len + iso_per_seg * 2:
        return make_random_indices(B, S_q, S_k, K, sorted_rows=True, sink_tokens=sink_tokens, seed=seed)

    N_q = B * S_q
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    max_loc_start = max(1, S_k - local_win - sink_tokens)
    q_pos = torch.arange(N_q, dtype=torch.int64)
    loc_start = (sink_tokens + ((q_pos // 2) % max_loc_start)).view(N_q, 1)

    iso_bucket = max(2, (seg_w - span_len) // (iso_per_seg * 2))
    iso_zone = iso_bucket * iso_per_seg
    span_zone = seg_w - iso_zone
    seg_base = (torch.arange(num_spans, dtype=torch.int64) * seg_w).view(1, num_spans)

    span_off = torch.randint(0, span_zone - span_len + 1, (N_q, num_spans), generator=gen, dtype=torch.int64)
    span_starts = (seg_base + span_off).unsqueeze(-1)
    span_idx = (span_starts + torch.arange(span_len, dtype=torch.int64).view(1, 1, span_len)).reshape(N_q, -1)

    iso_base = (seg_base + span_zone).unsqueeze(-1) + (
        torch.arange(iso_per_seg, dtype=torch.int64) * iso_bucket
    ).view(1, 1, iso_per_seg)
    iso_off = torch.randint(0, iso_bucket, (N_q, num_spans, iso_per_seg), generator=gen, dtype=torch.int64)
    iso_idx = (iso_base + iso_off).reshape(N_q, -1)

    remote = torch.cat([span_idx, iso_idx], dim=-1) + sink_tokens
    remote = torch.where(remote >= loc_start, remote + local_win, remote)

    sink_idx = torch.arange(sink_tokens, dtype=torch.int64).view(1, sink_tokens).expand(N_q, sink_tokens)
    local_idx = loc_start + torch.arange(local_win, dtype=torch.int64).view(1, local_win)
    combined = torch.cat([sink_idx, local_idx, remote], dim=-1)
    combined = torch.sort(combined, dim=-1).values.to(torch.int32)
    return combined.view(B, S_q, K)


# ---------------------------------------------------------------------------
# Accuracy Metrics & Acceptance Thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccuracyMetrics:
    """Numerical comparison summary between candidate and FP32 reference."""

    name: str
    dtype: str
    has_nan: bool
    has_inf: bool
    cosine_similarity: float
    rel_l2_error: float
    p999_abs_error: float
    max_abs_error: float
    ref_norm: float
    actual_norm: float

    def passes(self, *, min_cos: float, max_rel_l2: float, zero_atol: float = 1e-6) -> bool:
        if self.has_nan or self.has_inf:
            return False
        if self.ref_norm == 0.0:
            return self.max_abs_error <= zero_atol
        return self.cosine_similarity >= min_cos and self.rel_l2_error <= max_rel_l2


@torch.no_grad()
def compute_accuracy_metrics(name: str, actual: torch.Tensor, expected_fp32: torch.Tensor) -> AccuracyMetrics:
    """Compute Cosine Similarity, Relative L2, P99.9, and MaxAbs against FP32 reference."""
    act_f = actual.detach().to(torch.float32).reshape(-1)
    exp_f = expected_fp32.detach().to(torch.float32).reshape(-1)
    assert act_f.shape == exp_f.shape, f"{name} shape mismatch: {actual.shape} vs {expected_fp32.shape}"

    has_nan = bool(torch.isnan(act_f).any().item())
    has_inf = bool(torch.isinf(act_f).any().item())
    if has_nan or has_inf:
        return AccuracyMetrics(
            name=name,
            dtype=str(actual.dtype),
            has_nan=has_nan,
            has_inf=has_inf,
            cosine_similarity=float("nan"),
            rel_l2_error=float("inf"),
            p999_abs_error=float("inf"),
            max_abs_error=float("inf"),
            ref_norm=float(exp_f.norm().item()),
            actual_norm=float("nan"),
        )

    diff = act_f - exp_f
    abs_diff = diff.abs()
    ref_norm = float(exp_f.norm().item())
    act_norm = float(act_f.norm().item())
    diff_norm = float(diff.norm().item())
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0

    if abs_diff.numel() == 0:
        p999_abs = 0.0
    else:
        kth = max(1, min(abs_diff.numel(), int(0.999 * abs_diff.numel())))
        p999_abs = float(abs_diff.kthvalue(kth).values.item())

    if ref_norm == 0.0:
        cos_sim = 1.0 if act_norm == 0.0 else 0.0
        rel_l2 = 0.0 if act_norm == 0.0 else float("inf")
    elif act_norm == 0.0:
        cos_sim = 0.0
        rel_l2 = 1.0
    else:
        cos_sim = float((torch.dot(act_f, exp_f) / (act_norm * ref_norm)).clamp(-1.0, 1.0).item())
        rel_l2 = diff_norm / ref_norm

    return AccuracyMetrics(
        name=name,
        dtype=str(actual.dtype),
        has_nan=False,
        has_inf=False,
        cosine_similarity=cos_sim,
        rel_l2_error=rel_l2,
        p999_abs_error=p999_abs,
        max_abs_error=max_abs,
        ref_norm=ref_norm,
        actual_norm=act_norm,
    )


SPEC_THRESHOLDS = {
    "dq": {"min_cos": 0.9995, "max_rel_l2": 1.0e-2},
    "dk": {"min_cos": 0.9995, "max_rel_l2": 1.0e-2},
    "dw": {"min_cos": 0.9998, "max_rel_l2": 5.0e-3},
}
