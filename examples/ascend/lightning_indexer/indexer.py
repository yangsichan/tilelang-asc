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
    _score_kernel_big,
    _score_kernel_small,
    _mask_kernel,
    _pack_f32_kernel,
    _select_f32_kernel,
    _prefill_all_keys_kernel,
    _prefill_radix_kernel,
    _prefill_bucketed_kernel,
    _short_decode_single_kernel,
    _short_decode_batched_kernel,
    _long_fused_kernel,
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
    while mchunks * 2 <= min(cap, want) and ngroups % (mchunks * 2) == 0:
        mchunks *= 2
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
    mchunks, gpc = _score_plan(rows, n)
    if rows % QG == 0 and gpc % 2 == 0:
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
        _mask_kernel(min(n, 4096) if n <= 4096 or n % 4096 == 0 else BLK_N_BIG, MASK_BLOCKS)(logits, compress_lens)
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
        _mask_kernel(min(n, 4096) if n <= 4096 or n % 4096 == 0 else BLK_N_BIG, MASK_BLOCKS)(logits, cl)
    return logits.reshape(B, S, n)


def _check_topk_width(keys):
    if keys > _MAX_TOPK_KEYS:
        raise ValueError(f"Lightning Indexer top-k supports at most {_MAX_TOPK_KEYS} keys, got {keys}")


# Compiled (pack, select) launcher pairs, keyed by shape.  Both stages are
# shape-specialised prim_funcs, so a build is worth caching: the contract
# suites re-run the same handful of shapes hundreds of times.
_TOPK_LAUNCHERS = {}


def _topk_launchers(m, n_pad, kk, kpad):
    key = (m, n_pad, kk, kpad)
    got = _TOPK_LAUNCHERS.get(key)
    if got is None:
        got = (
            tilelang.compile(_pack_f32_kernel(m, n_pad, kk, kpad), target="ascend"),
            tilelang.compile(_select_f32_kernel(m, n_pad, kk, kpad), target="ascend"),
        )
        _TOPK_LAUNCHERS[key] = got
    return got


def topk_tl(logits, k, cl=None, scan=False):
    """Exact top-k over fp32 logits via the two-launch GM-plane fallback.

    Stage 1 packs each row's raw fp32 scores into sortable-u32 GM planes;
    stage 2 runs the radix select on those planes.  `scan` is accepted for
    API compatibility and ignored: the new kernel covers the full domain of
    the retired streaming scan kernel.
    """
    m, n = logits.shape
    _check_topk_width(n)
    kk = min(k, n)
    kpad = ((kk + 63) // 64) * 64
    n_pad = ((n + 255) // 256) * 256
    if cl is None:
        key = (m, n, logits.device)
        cl = _CL_CACHE.get(key)
        if cl is None:
            cl = torch.full((m,), n, device=logits.device, dtype=torch.int32)
            _CL_CACHE[key] = cl
    else:
        cl = cl.reshape(-1).to(torch.int32)
    logits = logits.contiguous()
    if n_pad != n:
        # The packer iterates whole 256-column tiles; park the logits in a
        # zero-padded buffer when the width is not already aligned.
        padded = torch.zeros((m, n_pad), device=logits.device, dtype=torch.float32)
        padded[:, :n] = logits
        logits = padded
    # Cross-launch planes: written by the pack launch and read by the select
    # launch; each launch binds write and read references to the same buffer
    # (long-fused launch precedent) to defeat alias analysis.
    khi = torch.empty((1, m * n_pad), device=logits.device, dtype=torch.uint16)
    klo = torch.empty((1, m * n_pad), device=logits.device, dtype=torch.uint16)
    out_idx = torch.empty((m, kpad), device=logits.device, dtype=torch.int32)
    out_val = torch.empty((m, kpad), device=logits.device, dtype=torch.float32)
    _pack, _select = _topk_launchers(m, n_pad, kk, kpad)
    _pack(logits, cl, khi, klo, out_idx, out_val)
    _select(khi, khi, klo, klo, cl, out_idx, out_val)
    if kpad != kk:
        out_idx = out_idx[:, :kk].contiguous()
        out_val = out_val[:, :kk].contiguous()
    return out_idx, out_val


def _split_single(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    """Full indexer contract: score + top-k, both in TileLang.

    Outputs are ordered by ascending key index. Padding indices are -1.
    The offset applies to valid indices only.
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
    logits = indexer_fwd_v41(q, k, weights, vis, apply_mask=False, score_vis=True, vis=vis)
    idx, val = topk_tl(logits, int(topk), vis)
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
    logits = indexer_fwd_v41_batched(q, k, weights, vis, apply_mask=False, score_vis=True, vis=vis)
    idx, val = topk_tl(logits.reshape(B * S, n), K, vis)
    if offset:
        idx = torch.where(idx >= 0, idx + int(offset), idx)
    return idx.reshape(B, S, K), val.reshape(B, S, K)


def _fused_prefill(q, k, weights, lengths, top):
    batch, rows, heads, dim = q.shape
    keys = k.shape[1]
    vis = lengths.reshape(-1).contiguous()
    q_arg = q.reshape(-1, dim).contiguous()
    k_arg = k.reshape(-1, dim).contiguous()
    weights_arg = weights.reshape(-1, heads).contiguous()
    if keys == top == BLK_N_SMALL:
        indices = torch.empty((batch * rows, top), device=q.device, dtype=torch.int32)
        values = torch.empty_like(indices, dtype=torch.float32)
        _prefill_all_keys_kernel(batch * rows, keys, top, blk_n=keys, rows_per_batch=rows)(q_arg, k_arg, weights_arg, vis, indices, values)
    else:
        output_shape = (batch, rows // 8, 2, 4, top)
        indices = torch.empty(output_shape, device=q.device, dtype=torch.int32)
        values = torch.empty_like(indices, dtype=torch.float32)
        kernel = _prefill_bucketed_kernel if batch > 1 else _prefill_radix_kernel
        kernel(batch, rows, keys, top, NUM_BLOCKS)(q_arg, k_arg, weights_arg, vis, indices, values)
    return indices.reshape(batch, rows, top), values.reshape(batch, rows, top)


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


def _supports_short_decode(keys, top):
    return 0 < keys <= 2048 and keys % BLK_N_SMALL == 0 and 0 < top <= min(keys, 512) and top % 64 == 0


@functools.lru_cache(maxsize=16)
def _short_decode_handle(device, batch, keys, top):
    kernel = _short_decode_single_kernel(keys, top) if batch == 1 else _short_decode_batched_kernel(batch, keys, top)
    return tilelang.compile(kernel, target="ascend")


def _bind_short_decode(q, keys, weights, lengths, top):
    batch, _, heads, dim = q.shape
    width = keys.shape[1]
    launch = _short_decode_handle(q.device, batch, width, top)
    q_arg = q.view(-1, dim)
    keys_arg = keys.view(-1, dim)
    weights_arg = weights.view(heads) if batch == 1 else weights.view(batch, heads)
    lengths_arg = lengths.view(batch)
    scratch_shape = (width,) if batch == 1 else (batch, width)

    def run():
        scratch = torch.empty(scratch_shape, dtype=torch.float32, device=q.device)
        indices = torch.empty((batch, top), dtype=torch.int32, device=q.device)
        values = torch.empty_like(indices, dtype=torch.float32)
        launch(q_arg, keys_arg, weights_arg, lengths_arg, scratch, scratch, indices, values)
        return indices.view(batch, 1, top), values.view(batch, 1, top)

    return run


def prepare_short_decode(q, keys, weights, lengths, topk=512):
    """Bind contiguous decode inputs. Each call reads current lengths and returns fresh outputs."""
    single = q.ndim == 3
    if single:
        q, keys, weights = q.unsqueeze(0), keys.unsqueeze(0), weights.unsqueeze(0)
    batch = q.shape[0]
    if not (
        batch > 0
        and _supports_short_decode(keys.shape[1], topk)
        and q.shape == (batch, 1, H, D)
        and keys.shape == (batch, keys.shape[1], D)
        and weights.shape == (batch, 1, H)
        and _decode_fast_inputs(q, keys, weights, lengths)
        and lengths.numel() == batch
    ):
        raise ValueError("Expected contiguous decode inputs with tile-aligned key and top-k counts")
    run = _bind_short_decode(q, keys, weights, lengths, topk)
    if not single:
        return run

    def run_single():
        indices, values = run()
        return indices[0], values[0]

    return run_single


@functools.lru_cache(maxsize=16)
def _long_decode_handles(device, batch, keys, top):
    return tilelang.compile(_long_fused_kernel(batch, keys, top), target="ascend")


def _bind_long_decode(q, keys, weights, lengths, top):
    batch, _, heads, dim = q.shape
    width = keys.shape[1]
    launch = _long_decode_handles(q.device, batch, width, top)
    q_arg = q.view(-1, dim)
    keys_arg = keys.view(-1, dim)
    weights_arg = weights.view(batch, heads)
    lengths_arg = lengths.view(batch)

    def run():
        khi = torch.empty((batch, width), dtype=torch.uint16, device=q.device)
        klo = torch.empty((batch, width), dtype=torch.uint16, device=q.device)
        indices = torch.empty((batch, top), dtype=torch.int32, device=q.device)
        values = torch.empty_like(indices, dtype=torch.float32)
        launch(q_arg, keys_arg, weights_arg, lengths_arg, khi, khi, klo, klo, indices, values)
        return indices.view(batch, 1, top), values.view(batch, 1, top)

    return run


def _specialized_topk(q, k, weights, lengths, top):
    batch, rows, heads, dim = q.shape
    keys = k.shape[1]
    if not (
        batch > 0
        and rows > 0
        and (heads, dim) == (H, D)
        and k.shape == (batch, keys, D)
        and weights.shape == (batch, rows, H)
        and _decode_fast_inputs(q, k, weights, lengths)
        and lengths.numel() == batch * rows
    ):
        return None
    if rows == 1:
        if _supports_short_decode(keys, top):
            return _bind_short_decode(q, k, weights, lengths, top)()
        if 2048 < keys <= 32768 and keys % BLK_N_BIG == 0 and 0 < top <= 512 and top % 64 == 0:
            return _bind_long_decode(q, k, weights, lengths, top)()
    elif rows % 8 == 0 and 0 < keys <= 2048 and keys % 128 == 0 and 0 < top <= min(keys, 512) and top % 64 == 0:
        return _fused_prefill(q, k, weights, lengths, top)
    return None


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    """Return ascending top-k indices and FP32 scores for a single request."""
    if apply_mask and offset == 0:
        result = _specialized_topk(q.unsqueeze(0), k.unsqueeze(0), weights.unsqueeze(0), compress_lens, min(topk, k.shape[0]))
        if result is not None:
            return result[0][0], result[1][0]
    if k.shape[0] == 0 or k.shape[0] % BLK_N_BIG:
        if apply_mask and not torch.is_tensor(compress_lens):
            compress_lens = torch.full((q.shape[0],), int(compress_lens), device=q.device, dtype=torch.int32)
        indices, values = _split_batch(q.unsqueeze(0), k.unsqueeze(0), weights.unsqueeze(0), compress_lens, topk, apply_mask, offset)
        return indices[0], values[0]
    return _split_single(q, k, weights, compress_lens, topk, apply_mask, offset)


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    """Return ascending top-k indices and FP32 scores for each batch and row."""
    if apply_mask and offset == 0:
        result = _specialized_topk(q, k, weights, lengths, min(topk, k.shape[1]))
        if result is not None:
            return result
    return _split_batch(q, k, weights, lengths, topk, apply_mask, offset)
