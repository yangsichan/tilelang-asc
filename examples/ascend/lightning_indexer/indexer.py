"""Public fused Lightning Indexer entry points."""

import functools

import tilelang
import torch

from ._kernels import (
    H,
    D,
    BLK_N_BIG,
    BLK_N_SMALL,
    NUM_BLOCKS,
    _prefill_all_keys_kernel,
    _prefill_radix_aligned_kernel,
    _prefill_bucketed_kernel,
    _short_decode_single_kernel,
    _short_decode_batched_kernel,
    _long_fused_kernel,
    fused_wide_kernel,
)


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
        kernel = _prefill_bucketed_kernel if batch > 1 else _prefill_radix_aligned_kernel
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


@functools.lru_cache(maxsize=16)
def _wide_handle(device, batch, rows, keys, top, apply_mask, offset, scalar_lengths=False, transposed_lengths=False, int64_lengths=False):
    padded = ((keys + 8191) // 8192) * 8192
    with torch.npu.device(device):
        return tilelang.compile(
            fused_wide_kernel(
                batch,
                rows,
                padded,
                top,
                ((top + 63) // 64) * 64,
                apply_mask,
                offset,
                keys,
                scalar_lengths,
                transposed_lengths,
                int64_lengths,
            ),
            target="ascend",
        )


def _fused_wide(q, k, weights, lengths, top, apply_mask, offset, scalar_lengths=False, transposed_lengths=False, int64_lengths=False):
    batch, rows, _, dim = q.shape
    keys = k.shape[1]
    m = batch * rows
    padded = ((keys + 8191) // 8192) * 8192
    hi = torch.empty((1, m * padded), dtype=torch.uint16, device=q.device)
    lo = torch.empty_like(hi)
    indices = torch.empty((m, top), dtype=torch.int32, device=q.device)
    values = torch.empty_like(indices, dtype=torch.float32)
    if not apply_mask:
        lengths = torch.empty((m,), dtype=torch.int32, device=q.device)
    _wide_handle(q.device, batch, rows, keys, top, apply_mask, offset, scalar_lengths, transposed_lengths, int64_lengths)(
        q.view(-1, dim),
        k.view(-1, dim),
        weights.view(m, H),
        lengths if scalar_lengths or transposed_lengths else lengths.view(m),
        hi,
        hi,
        lo,
        lo,
        indices,
        values,
    )
    return indices.view(batch, rows, top), values.view(batch, rows, top)


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    """Return ascending indices and FP32 scores with -1/-inf padding."""
    if q.ndim != 4 or k.ndim != 3:
        raise ValueError("Expected Q[B,S,H,D] and K[B,C,D]")
    batch, rows, heads, dim = q.shape
    keys = k.shape[1]
    top = min(int(topk), keys)
    if (
        (heads, dim) != (H, D)
        or k.shape != (batch, keys, D)
        or weights.shape != (batch, rows, H)
        or keys > 65536
        or not 0 <= top <= 512
        or not -(1 << 31) < offset <= (1 << 31) - keys
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or weights.dtype != torch.float32
        or q.device != k.device
        or q.device != weights.device
        or not (q.is_contiguous() and k.is_contiguous() and weights.is_contiguous())
    ):
        raise ValueError("Unsupported Lightning Indexer inputs")
    if not batch or not rows or not top:
        indices = torch.empty((batch, rows, top), device=q.device, dtype=torch.int32)
        return indices, torch.empty_like(indices, dtype=torch.float32)
    scalar = apply_mask and type(lengths) is int and -(1 << 31) <= lengths < (1 << 31)
    tensor_lengths = apply_mask and torch.is_tensor(lengths) and lengths.device == q.device
    int64_lengths = (
        tensor_lengths and lengths.dtype == torch.int64 and lengths.shape in ((batch * rows,), (batch, rows)) and lengths.is_contiguous()
    )
    transposed_lengths = (
        tensor_lengths
        and lengths.dtype == torch.int32
        and lengths.shape == (batch, rows)
        and not lengths.is_contiguous()
        and lengths.stride() == (1, batch)
    )
    if int64_lengths or transposed_lengths:
        return _fused_wide(
            q,
            k,
            weights,
            lengths,
            top,
            apply_mask,
            offset,
            transposed_lengths=transposed_lengths,
            int64_lengths=int64_lengths,
        )
    if apply_mask and not scalar:
        if not _decode_fast_inputs(q, k, weights, lengths) or lengths.numel() != batch * rows:
            raise ValueError("Expected contiguous int32 lengths on the input device")
        if offset == 0:
            if rows == 1:
                if _supports_short_decode(keys, top):
                    return _bind_short_decode(q, k, weights, lengths, top)()
                if 2048 < keys <= 32768 and keys % BLK_N_BIG == 0 and top % 64 == 0:
                    return _bind_long_decode(q, k, weights, lengths, top)()
            elif rows % 8 == 0 and keys <= 2048 and keys % 128 == 0 and top % 64 == 0:
                return _fused_prefill(q, k, weights, lengths, top)
    return _fused_wide(q, k, weights, lengths, top, apply_mask, offset, scalar)


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    """Return ascending indices and FP32 scores for one request."""
    indices, values = indexer_fwd_v41_topk_batched(
        q.unsqueeze(0), k.unsqueeze(0), weights.unsqueeze(0), compress_lens, topk, apply_mask, offset
    )
    return indices[0], values[0]
