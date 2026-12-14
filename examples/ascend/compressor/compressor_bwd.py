"""Host preparation and cached compilation for Compressor pooling backward."""

from __future__ import annotations

from functools import cache

import torch


@cache
def compile_compressor_bwd(*args):
    import tilelang

    from examples.ascend.compressor import kernel

    return tilelang.compile(kernel.compressor_backward(*args), out_idx=[11, 12, 13, 14], target="ascend")


@cache
def _compile_empty(*args):
    import tilelang

    from examples.ascend.compressor import kernel

    return tilelang.compile(kernel.compressor_backward_zero(*args), out_idx=[0, 1, 2, 3], target="ascend")


def compressor_bwd(
    x,
    wkv,
    wgate,
    d_cmp,
    softmax,
    kv,
    *,
    cmp_ratio,
    coff=1,
    seqused=None,
    start_pos=None,
    cu_seqlens=None,
    out_cu_seqlens=None,
    cube_blocks=None,
):
    """Compute ``d_x``, ``d_wkv``, ``d_wgate`` and ``d_ape``.

    ``x`` is ``[B, S, H]`` or packed ``[T, H]`` with ``cu_seqlens``. ``wkv`` and
    ``wgate`` are ``[coff * D, H]``. ``d_cmp`` is ``[groups, D]`` in FP32 or
    the same dtype as ``x``. The scatter computes in FP32 and writes projection
    gradients in the dtype of ``x``. The saved ``softmax`` and ``kv`` are
    ``[groups, coff * cmp_ratio, D]`` in segment order.
    ``H`` must be a multiple of 256. ``D`` is 128 or 512. Only complete
    windows participate. Without ``out_cu_seqlens``, each segment reserves
    ``length // cmp_ratio`` input rows, including inactive windows past
    ``seqused``. Passing the prefix packs only the active windows. Tokens
    outside active windows have zero gradients.
    The returned ``d_x``, ``d_wkv`` and ``d_wgate`` match the corresponding
    input shapes and dtype. ``d_ape`` is FP32 with shape ``[cmp_ratio, coff * D]``.

    ``cube_blocks`` defaults to the number of AICs on the input device.
    The projection gradients use the joint Cube schedule, which requires
    ``coff * D`` to be divisible by 256. ``x`` is read at its true token
    count. The token gradients and ``d_x`` are padded to a multiple of 256,
    and the weight GEMM zero-fills that K tail.
    """
    from examples.ascend.compressor import kernel

    if coff not in (1, 2):
        raise ValueError(f"coff must be 1 or 2, got {coff}")
    if cmp_ratio < 2 or cmp_ratio > 128:
        raise ValueError(f"cmp_ratio must be in [2, 128], got {cmp_ratio}")
    dtype = _dtype_name(x.dtype)
    if wkv.dtype != x.dtype or wgate.dtype != x.dtype:
        raise ValueError("x, wkv and wgate must use the same dtype")
    if d_cmp.dtype not in (x.dtype, torch.float32):
        raise ValueError("d_cmp must be float32 or use the same dtype as x")
    d_cmp_dtype = "float32" if d_cmp.dtype == torch.float32 else dtype
    use_dense_route = (
        coff == 2
        and cmp_ratio == 4
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[1] > 0
        and x.shape[1] % (kernel.DENSE_META_GROUP_TILE * cmp_ratio) == 0
        and seqused is None
        and start_pos is None
        and cu_seqlens is None
        and out_cu_seqlens is None
    )
    if use_dense_route:
        flat = x[0]
    else:
        flat, cu, used, starts = normalize_layout(x, seqused, start_pos, cu_seqlens)
    flat = flat.contiguous()
    tokens, hidden = flat.shape
    compress_dim = wkv.shape[0]
    head_dim = compress_dim // coff
    if head_dim not in (128, 512) or compress_dim != coff * head_dim:
        raise ValueError("D must be 128 or 512 and wkv/wgate must be [coff * D, H]")
    if compress_dim % 256:
        raise ValueError("joint Cube work requires compress_dim divisible by 256")
    if hidden % 256 != 0 or hidden < 256:
        raise ValueError(f"H must be a positive multiple of 256, got {hidden}")
    if wkv.shape != (compress_dim, hidden) or wgate.shape != (compress_dim, hidden):
        raise ValueError("wkv and wgate must both be [coff * D, H]")
    if use_dense_route:
        groups = tokens // cmp_ratio
    else:
        lengths = cu.diff().tolist()
        validate_segments(lengths, used, starts, cmp_ratio)
        counts = window_counts(lengths, used, cmp_ratio, out_cu_seqlens)
        groups = sum(counts)
    window = coff * cmp_ratio
    if d_cmp.shape != (groups, head_dim):
        raise ValueError(f"d_cmp must be [{groups}, {head_dim}]")
    if softmax.shape != (groups, window, head_dim) or kv.shape != softmax.shape:
        raise ValueError(f"softmax and kv must be [{groups}, {window}, {head_dim}]")
    if softmax.dtype != torch.float32 or kv.dtype != torch.float32:
        raise ValueError("softmax and kv must be float32")
    device = flat.device
    if groups == 0 and device.type == "cpu":
        d_ape = x.new_zeros((cmp_ratio, compress_dim), dtype=torch.float32)
        return torch.zeros_like(x), torch.zeros_like(wkv), torch.zeros_like(wgate), d_ape

    physical_blocks = resolve_cube_blocks(device, None)
    cube_blocks = resolve_cube_blocks(device, physical_blocks if cube_blocks is None else cube_blocks)
    if cube_blocks > physical_blocks:
        raise ValueError(f"fused Compressor needs cube_blocks <= {physical_blocks} physical AICs")
    if groups == 0:
        vector_blocks = min(kernel.NUM_CORES, 2 * cube_blocks)
        clear = _compile_empty(tokens, hidden, compress_dim, cmp_ratio, dtype, vector_blocks)
        with torch.npu.device(device):
            d_x, d_wkv, d_wgate, d_ape = clear()
        return d_x.view(x.shape), d_wkv, d_wgate, d_ape

    if use_dense_route:
        meta_rows = groups
        num_ranges = 0
        ranges_tensor = torch.empty((1, 5), dtype=torch.int32, device=device)
    else:
        ranges, meta_rows = packed_meta_ranges(lengths, used, starts, counts, cmp_ratio, groups)
        num_ranges = len(ranges)
        if num_ranges > kernel.PACKED_META_MAX_RANGES:
            raise ValueError(f"fused Compressor supports up to {kernel.PACKED_META_MAX_RANGES} routing ranges")
        ranges += [(0, 0, 0, 0, 0)] * (-num_ranges % 8)
        ranges_tensor = torch.tensor(ranges, device="cpu", dtype=torch.int32).to(device=device)

    padded_tokens = (tokens + 255) // 256 * 256
    meta_tile = kernel.DENSE_META_GROUP_TILE
    padded_meta = 1 if use_dense_route else (meta_rows + meta_tile - 1) // meta_tile * meta_tile
    workers = min(kernel.NUM_CORES, cube_blocks)
    meta = torch.empty((padded_meta, 5), dtype=torch.int32, device=device)
    d_kv = torch.empty((padded_tokens, compress_dim), dtype=x.dtype, device=device)
    d_score = torch.empty_like(d_kv)
    partial = torch.empty((workers, cmp_ratio, compress_dim), dtype=torch.float32, device=device)
    launch = compile_compressor_bwd(
        tokens,
        hidden,
        head_dim,
        cmp_ratio,
        coff,
        dtype,
        d_cmp_dtype,
        groups,
        meta_rows,
        num_ranges,
        cube_blocks,
    )
    d_x, d_wkv, d_wgate, d_ape = launch(
        flat,
        wkv.contiguous(),
        wgate.contiguous(),
        d_cmp.contiguous(),
        softmax.contiguous(),
        kv.contiguous(),
        ranges_tensor,
        meta,
        d_kv,
        d_score,
        partial,
    )
    return d_x[:tokens].view(x.shape), d_wkv, d_wgate, d_ape


def resolve_cube_blocks(device, cube_blocks):
    """Return ``cube_blocks`` or the AIC count of ``device``."""
    if cube_blocks is None:
        cube_blocks = int(torch.npu.get_device_properties(device.index).cube_core_num)
    if cube_blocks <= 0:
        raise ValueError("cube_blocks must be positive")
    return cube_blocks


def _dtype_name(dtype):
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError("x, wkv and wgate must be bfloat16 or float16")


def _as_int_list(value, batch, name):
    """Accept a length-``batch`` tensor or Python sequence of segment integers."""
    if torch.is_tensor(value):
        tensor = value.to(device="cpu", dtype=torch.int32).reshape(-1)
    else:
        tensor = torch.tensor(list(value), device="cpu", dtype=torch.int32)
    if tensor.numel() != batch:
        raise ValueError(f"{name} must have {batch} elements")
    return [int(v) for v in tensor.tolist()]


def normalize_layout(x, seqused=None, start_pos=None, cu_seqlens=None):
    """Return flat ``[T, H]`` tokens and CPU metadata for launch preparation."""
    if x.ndim == 3:
        if cu_seqlens is not None:
            raise ValueError("cu_seqlens is only used with packed [T, H] input")
        batch, seq, _ = x.shape
        flat = x.reshape(batch * seq, x.shape[-1])
        cu = torch.arange(batch + 1, device="cpu", dtype=torch.int32) * seq
    elif x.ndim == 2:
        if cu_seqlens is None:
            raise ValueError("packed [T, H] input requires cu_seqlens")
        flat = x
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must be a one-dimensional tensor with at least two entries")
        cu = cu_seqlens.to(device="cpu", dtype=torch.int32)
        batch = cu.numel() - 1
    else:
        raise ValueError(f"x must be [B, S, H] or [T, H], got ndim={x.ndim}")

    if int(cu[0]) != 0 or int(cu[-1]) != flat.shape[0]:
        raise ValueError("cu_seqlens must start at 0 and end at T")
    lengths = cu.diff().tolist()
    used = lengths if seqused is None else _as_int_list(seqused, batch, "seqused")
    starts = [0] * batch if start_pos is None else _as_int_list(start_pos, batch, "start_pos")
    return flat, cu, used, starts


def validate_segments(lengths, used, starts, cmp_ratio):
    if cmp_ratio < 2 or cmp_ratio > 128:
        raise ValueError(f"cmp_ratio must be in [2, 128], got {cmp_ratio}")
    for length, n_used, start in zip(lengths, used, starts, strict=True):
        if length <= 0:
            raise ValueError("each segment must have positive length")
        if n_used < 0 or n_used > length:
            raise ValueError(f"seqused {n_used} is outside segment length {length}")
        if start < 0:
            raise ValueError("start_pos must be non-negative")


def window_counts(lengths, used, cmp_ratio, out_cu_seqlens):
    """Use physical per-sequence capacity by default, or compact active windows."""
    if out_cu_seqlens is None:
        return [length // cmp_ratio for length in lengths]
    if out_cu_seqlens.ndim != 1 or out_cu_seqlens.dtype != torch.int32:
        raise ValueError("out_cu_seqlens must be a one-dimensional int32 tensor")
    counts = [n_used // cmp_ratio for n_used in used]
    offsets = out_cu_seqlens.tolist()
    if (
        len(offsets) != len(counts) + 1
        or offsets[0] != 0
        or any(end - begin != count for begin, end, count in zip(offsets[:-1], offsets[1:], counts, strict=True))
    ):
        raise ValueError("out_cu_seqlens must delimit each sequence's complete active windows")
    return counts


def packed_meta_ranges(lengths, used, starts, counts, cmp_ratio, groups):
    """Plan window and tail ranges using the already validated sequence lengths.

    Each range holds (first metadata row, first token, active groups,
    APE base, tail end). A negative tail end denotes a window range.
    """
    windows = []
    tails = []
    base = 0
    group_offset = 0
    tail_offset = groups
    for length, n_used, start, count in zip(lengths, used, starts, counts, strict=True):
        if count:
            windows.append((group_offset, base, n_used // cmp_ratio, start, -1))
        tail_begin = base + count * cmp_ratio
        end = base + length
        if tail_begin < end:
            tails.append((tail_offset, tail_begin, 0, 0, end))
            tail_offset += (end - tail_begin + cmp_ratio - 1) // cmp_ratio
        group_offset += count
        base = end
    return windows + tails, tail_offset
