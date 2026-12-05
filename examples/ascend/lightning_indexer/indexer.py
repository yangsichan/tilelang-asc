"""Host entry points for the DeepSeek V4.1 Lightning Indexer."""

import functools

import tilelang
import torch

from ._kernels import (
    H,
    D,
    BLK_N_BIG,
    BLK_N_SMALL,
    NUM_BLOCKS,
    MASK_BLOCKS,
    QG,
    CAP,
    NL,
    _score_kernel_big,
    _score_kernel_small,
    _mask_kernel,
    _topk_kernel,
    _prefill_all_keys_kernel,
    _prefill_radix_kernel,
    _prefill_bucketed_kernel,
    _short_decode_single_kernel,
    _short_decode_batched_kernel,
)


_VIS_CACHE = {}


_CL_CACHE = {}
_MAX_TOPK_KEYS = 65536


def _score_plan(m, n):
    """Pick (mchunks, gpc) for `m` rows per batch against `n` keys."""
    ngroups = m // QG
    want = max(1, (896 if m >= 512 else 224) // (n // BLK_N_BIG))
    cap = max(1, ngroups // 2)
    mchunks = 1
    while mchunks * 2 <= min(cap, want):
        mchunks *= 2
    assert ngroups % mchunks == 0
    return mchunks, ngroups // mchunks


def _dummy_vis(m, device):
    key = (m, device)
    v = _VIS_CACHE.get(key)
    if v is None:
        v = torch.zeros((m,), device=device, dtype=torch.int32)
        _VIS_CACHE[key] = v
    return v


def _score(q, k, weights, logits, bsz, rows, n, vis=None):
    """Launch the score kernel for `bsz` batches of `rows` rows each.

    When given per-row visible lengths, the big kernel skips a key tile
    only if no row in the task can see it.
    """
    h, d = H, D
    if rows >= QG:
        mchunks, gpc = _score_plan(rows, n)
        use_vis = 1 if (vis is not None and n > BLK_N_BIG) else 0
        if vis is None:
            vis = _dummy_vis(bsz * rows, q.device)
        else:
            vis = vis.reshape(-1).to(torch.int32)
        _score_kernel_big(h, d, BLK_N_BIG, NUM_BLOCKS, mchunks, gpc, QG, rows, n, bsz, use_vis)(
            q.reshape(bsz * rows * h, d).contiguous(),
            k.reshape(bsz * n, d).contiguous(),
            weights.reshape(bsz * rows, h).contiguous(),
            vis,
            logits.reshape(-1),
        )
    else:
        _score_kernel_small(h, d, BLK_N_SMALL, NUM_BLOCKS, 1, rows, bsz)(
            q.reshape(bsz * rows, h, d).contiguous(),
            k.reshape(bsz * n, d).contiguous(),
            weights.reshape(bsz * rows, h).contiguous(),
            logits.reshape(-1),
        )


def indexer_fwd_v41(q, k, weights, compress_lens, apply_mask=True, score_vis=None, vis=None):
    """q [m,h,d] bf16, k [n,d] bf16, weights [m,h] fp32, compress_lens [m] int32 or int.

    `score_vis` (default: follow `apply_mask`) lets the score kernel skip
    invisible K tiles.  Only enable it when the consumer ignores j >= cl
    (the mask pass or the top-k kernel), because skipped tiles are not written.
    """
    m, h, d = q.shape
    n = k.shape[0]
    assert h == H and d == D, (h, d)
    assert n % BLK_N_BIG == 0, n
    if score_vis is None:
        score_vis = apply_mask
    if score_vis and vis is None:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        vis = compress_lens
    elif not score_vis:
        vis = None
    logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _score(q, k, weights, logits, 1, m, n, vis=vis)
    if apply_mask:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        _mask_kernel(n if n < 4096 else 4096, MASK_BLOCKS)(logits, compress_lens)
    return logits


def indexer_fwd_v41_batched(q, k, weights, lengths, apply_mask=True, score_vis=None, vis=None):
    """q [B,S,h,d], k [B,C,d], weights [B,S,h], lengths [B,S] int32 -> logits [B,S,n]."""
    B, S, h, d = q.shape
    C = k.shape[1]
    assert h == H and d == D, (h, d)
    if C == 0:
        return torch.empty((B, S, 0), device=q.device, dtype=torch.float32)
    n = ((C + BLK_N_BIG - 1) // BLK_N_BIG) * BLK_N_BIG
    if n > C:
        k = torch.cat([k, k.new_zeros(B, n - C, d)], dim=1)
    if score_vis is None:
        score_vis = apply_mask
    if score_vis and vis is None:
        vis = lengths.reshape(-1).to(torch.int32)
    elif not score_vis:
        vis = None
    logits = torch.empty((B * S, n), device=q.device, dtype=torch.float32)
    _score(q, k, weights, logits, B, S, n, vis=vis)
    if apply_mask:
        cl = lengths.reshape(-1).to(torch.int32)
        _mask_kernel(n if n < 4096 else 4096, MASK_BLOCKS)(logits, cl)
    return logits.reshape(B, S, n)


def _check_topk_width(keys):
    if keys > _MAX_TOPK_KEYS:
        raise ValueError(f"Lightning Indexer top-k supports at most {_MAX_TOPK_KEYS} keys, got {keys}")


def topk_tl(logits, k, cl=None, scan=False):
    m, n = logits.shape
    _check_topk_width(n)
    kk = min(k, n)
    kpad = ((kk + 63) // 64) * 64
    if cl is None:
        key = (m, n, logits.device)
        cl = _CL_CACHE.get(key)
        if cl is None:
            cl = torch.full((m,), n, device=logits.device, dtype=torch.int32)
            _CL_CACHE[key] = cl
    else:
        cl = cl.reshape(-1).to(torch.int32)
    out_idx = torch.empty((m, kpad), device=logits.device, dtype=torch.int32)
    out_val = torch.empty((m, kpad), device=logits.device, dtype=torch.float32)
    _topk_kernel(m, n, kk, 56, CAP, NL, kpad, 1 if scan else 0)(logits.contiguous(), out_idx, out_val, cl)
    if kpad != kk:
        out_idx = out_idx[:, :kk].contiguous()
        out_val = out_val[:, :kk].contiguous()
    return out_idx, out_val


def _split_single(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    """Full indexer contract: score + top-k, both in TileLang.

    Returns (sparse_indices [m, topk] int32, sparse_values [m, topk] fp32),
    with indices in **ascending order** -- matching CANN `lightning_indexer`
    (its sparse_indices [1, m, 1, topk] is ascending by index, not sorted by
    value). Invalid slots are -1; `offset` is added to valid indices.
    """
    m = q.shape[0]
    keys = k.shape[0]
    _check_topk_width(keys)
    if not torch.is_tensor(compress_lens):
        compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
    # apply_mask=False: every logical column is visible; only physical padding
    # beyond k is excluded.  apply_mask=True: the caller lengths are the truth.
    if apply_mask:
        vis = compress_lens
    else:
        vis = torch.full((m,), keys, device=q.device, dtype=torch.int32)
    logits = indexer_fwd_v41(q, k, weights, compress_lens, apply_mask=False, score_vis=True, vis=vis)
    idx, val = topk_tl(logits, int(topk), vis, scan=(m > 1 and keys >= 2048))
    if offset:
        idx = torch.where(idx >= 0, idx + int(offset), idx)
    return idx, val


def _split_batch(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    """Batched contract: q [B,S,h,d], k [B,C,d], w [B,S,h], lengths [B,S].

    Returns (indices [B,S,K] int32 ascending, values [B,S,K] fp32), K=min(topk,C).
    Invalid slots are -1; `offset` is added to valid indices.
    """
    B, S, h, d = q.shape
    C = k.shape[1]
    K = min(int(topk), C)
    if C == 0:
        return (torch.empty((B, S, 0), device=q.device, dtype=torch.int32), torch.empty((B, S, 0), device=q.device, dtype=torch.float32))
    n = ((C + BLK_N_BIG - 1) // BLK_N_BIG) * BLK_N_BIG
    _check_topk_width(n)
    # apply_mask=False: all C logical columns are visible, only the physical
    # padding [C, n) is excluded.  apply_mask=True: lengths are the truth.
    if apply_mask:
        vis = lengths.reshape(-1).to(torch.int32)
    else:
        vis = torch.full((B * S,), C, device=q.device, dtype=torch.int32)
    logits = indexer_fwd_v41_batched(q, k, weights, lengths, apply_mask=False, score_vis=True, vis=vis)
    idx, val = topk_tl(logits.reshape(B * S, n), K, vis, scan=(S > 1 and n >= 2048))
    if offset:
        idx = torch.where(idx >= 0, idx + int(offset), idx)
    return idx.reshape(B, S, K), val.reshape(B, S, K)


def _fused_prefill(q, k, weights, lengths):
    batch, rows, heads, dim = q.shape
    vis = lengths.reshape(batch * rows).to(torch.int32).contiguous()
    output_shape = (batch, rows // 8, 2, 4, 512)
    indices = torch.empty(output_shape, device=q.device, dtype=torch.int32)
    values = torch.empty_like(indices, dtype=torch.float32)
    kernel = _prefill_bucketed_kernel if batch == 4 else _prefill_radix_kernel
    kernel(batch, rows, k.shape[1], 512, NUM_BLOCKS)(
        q.reshape(-1, dim).contiguous(), k.reshape(-1, dim).contiguous(), weights.reshape(-1, heads).contiguous(), vis, indices, values
    )
    return indices.reshape(batch, rows, 512), values.reshape(batch, rows, 512)


def _decode_fast_inputs(q, keys, weights, lengths):
    return (
        torch.is_tensor(lengths)
        and lengths.dtype == torch.int32
        and q.is_contiguous()
        and keys.is_contiguous()
        and weights.is_contiguous()
        and lengths.is_contiguous()
        and q.dtype == torch.bfloat16
        and keys.dtype == torch.bfloat16
        and weights.dtype == torch.float32
        and q.device == keys.device == weights.device == lengths.device
    )


@functools.lru_cache(maxsize=16)
def _short_decode_single_handle(device):
    return tilelang.compile(_short_decode_single_kernel(), target="ascend")


@functools.lru_cache(maxsize=16)
def _short_decode_batched_handle(device):
    return tilelang.compile(_short_decode_batched_kernel(), target="ascend")


def _short_decode_single(q, keys, weights, lengths):
    scratch = torch.empty(2048, device=q.device, dtype=torch.float32)
    indices = torch.empty((1, 512), device=q.device, dtype=torch.int32)
    values = torch.empty_like(indices, dtype=torch.float32)
    _short_decode_single_handle(q.device)(q.view(32, 128), keys, weights.view(32), lengths.view(1), scratch, scratch, indices, values)
    return indices, values


def _short_decode_batched(q, keys, weights, lengths):
    scratch = torch.empty((16, 2048), device=q.device, dtype=torch.float32)
    indices = torch.empty((16, 1, 512), device=q.device, dtype=torch.int32)
    values = torch.empty_like(indices, dtype=torch.float32)
    _short_decode_batched_handle(q.device)(
        q.view(-1, 128),
        keys.view(-1, 128),
        weights.view(16, 32),
        lengths.view(16),
        scratch,
        scratch,
        indices.view(16, 512),
        values.view(16, 512),
    )
    return indices, values


def prepare_short_decode(q, keys, weights, lengths):
    """Bind a fused 2048-key decode call to stable input tensor storage.

    Callers may update the contents in place and bind again if inputs change
    storage, layout, or shape. Each invocation returns fresh output tensors.
    """
    single = tuple(q.shape) == (1, H, D) and tuple(keys.shape) == (2048, D) and tuple(weights.shape) == (1, H)
    batched = tuple(q.shape) == (16, 1, H, D) and tuple(keys.shape) == (16, 2048, D) and tuple(weights.shape) == (16, 1, H)
    batch = 1 if single else 16
    if not (single or batched) or not _decode_fast_inputs(q, keys, weights, lengths) or lengths.numel() != batch:
        raise ValueError("prepare_short_decode requires contiguous 2048-key inputs with one query row per batch and batch size 1 or 16")

    device = q.device
    launch = _short_decode_single_handle(device) if single else _short_decode_batched_handle(device)
    q_arg = q.view(-1, D)
    keys_arg = keys.view(-1, D)
    weights_arg = weights.view(H) if single else weights.view(batch, H)
    lengths_arg = lengths.view(batch)
    out_shape = (1, 512) if single else (batch, 1, 512)
    scratch_shape = (2048,) if single else (batch, 2048)

    def run():
        scratch = torch.empty(scratch_shape, dtype=torch.float32, device=device)
        indices = torch.empty(out_shape, dtype=torch.int32, device=device)
        values = torch.empty_like(indices, dtype=torch.float32)
        launch(q_arg, keys_arg, weights_arg, lengths_arg, scratch, scratch, indices.view(batch, 512), values.view(batch, 512))
        return indices, values

    return run


@functools.lru_cache(maxsize=16)
def _long_decode_handles(device):
    # Device participates in the cache key; buffers are allocated per call.
    score = _score_kernel_small(H, D, BLK_N_SMALL, NUM_BLOCKS, 1, 1, 1)
    select = _topk_kernel(1, 32768, 512, 56, CAP, NL, 512, 0)
    return score, select


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    """Return ascending top-k indices and FP32 scores for a single request."""
    if (
        apply_mask
        and offset == 0
        and topk == 512
        and tuple(q.shape) == (1, H, D)
        and tuple(k.shape) == (32768, D)
        and tuple(weights.shape) == (1, H)
        and _decode_fast_inputs(q, k, weights, compress_lens)
        and compress_lens.numel() == 1
    ):
        score, select = _long_decode_handles(q.device)
        logits = torch.empty((1, 32768), dtype=torch.float32, device=q.device)
        indices = torch.empty((1, 512), dtype=torch.int32, device=q.device)
        values = torch.empty_like(indices, dtype=torch.float32)
        score(q, k, weights, logits.view(-1))
        select(logits, indices, values, compress_lens.view(1))
        return indices, values

    if (
        apply_mask
        and offset == 0
        and topk == 512
        and tuple(q.shape) == (1, H, D)
        and tuple(k.shape) == (2048, D)
        and tuple(weights.shape) == (1, H)
        and _decode_fast_inputs(q, k, weights, compress_lens)
        and compress_lens.numel() == 1
    ):
        return _short_decode_single(q, k, weights, compress_lens)

    if (
        tuple(q.shape) == (512, 32, 128)
        and tuple(k.shape) == (256, 128)
        and topk == 256
        and apply_mask
        and offset == 0
        and torch.is_tensor(compress_lens)
    ):
        vis = compress_lens.reshape(512).to(torch.int32).contiguous()
        idx = torch.empty((512, 256), device=q.device, dtype=torch.int32)
        val = torch.empty_like(idx, dtype=torch.float32)
        _prefill_all_keys_kernel(512, 256, 256, blk_n=256, rows_per_batch=512)(
            q.reshape(-1, 128).contiguous(), k.contiguous(), weights.contiguous(), vis, idx, val
        )
        return idx, val

    if apply_mask and offset == 0 and topk == 512 and k.shape[0] == 2048 and q.shape[0] == 4096 and torch.is_tensor(compress_lens):
        ix, val = _fused_prefill(q[None], k[None], weights[None], compress_lens)
        return ix[0], val[0]

    return _split_single(q, k, weights, compress_lens, topk, apply_mask, offset)


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    """Return ascending top-k indices and FP32 scores for each batch and row."""
    if (
        apply_mask
        and offset == 0
        and topk == 512
        and tuple(q.shape) == (16, 1, H, D)
        and tuple(k.shape) == (16, 2048, D)
        and tuple(weights.shape) == (16, 1, H)
        and _decode_fast_inputs(q, k, weights, lengths)
        and lengths.numel() == 16
    ):
        return _short_decode_batched(q, k, weights, lengths)

    if apply_mask and offset == 0 and topk == 512 and k.shape[1] == 2048 and tuple(q.shape[:2]) in ((1, 4096), (4, 2048)):
        return _fused_prefill(q, k, weights, lengths)

    return _split_batch(q, k, weights, lengths, topk, apply_mask, offset)
