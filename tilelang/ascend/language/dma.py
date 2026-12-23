"""Ascend MTE DMA copy primitives and their pad-value / ND->NZ helpers."""

from __future__ import annotations

from tvm import tirx


def _to_int32(v):
    return tirx.IntImm("int32", v) if isinstance(v, int) else v


_PAD_VALUE_SUPPORTED_DTYPES = frozenset(
    {
        "int8",
        "uint8",
        "int16",
        "uint16",
        "float16",
        "bfloat16",
        "int32",
        "uint32",
        "float32",
    }
)


def ascend_set_copy_pad_value(value, dtype=None) -> None:
    """Set the padding fill value for subsequent Ascend padded MTE copies.

    Generates: asc_set_copy_pad_val(value_bits);

    This call moves no data; it configures the stateful hardware pad value
    consumed by a following padded GM -> UB/L1 copy. Set it immediately
    before each padded copy rather than relying on a single set persisting
    across unrelated copies.

    Parameters
    ----------
    value : int, float, or PrimExpr
        Padding fill value.
    dtype : str, optional
        Copy element dtype (one of int8/uint8/int16/uint16/float16/bfloat16/
        int32/uint32/float32). Required when ``value`` is a Python literal;
        for a typed PrimExpr it defaults to ``value.dtype``.

    Example
    -------
    >>> T.ascend_set_copy_pad_value(0.0, dtype="float32")
    """
    if dtype is None:
        inferred = getattr(value, "dtype", None)
        if isinstance(inferred, str):
            dtype = inferred
    if dtype is None:
        raise ValueError('ascend_set_copy_pad_value requires dtype for Python literals; use dtype="float32" or pass a typed PrimExpr.')
    if dtype not in _PAD_VALUE_SUPPORTED_DTYPES:
        raise ValueError(
            f"ascend_set_copy_pad_value does not support dtype {dtype!r}; supported dtypes are {sorted(_PAD_VALUE_SUPPORTED_DTYPES)}."
        )
    value = tirx.const(value, dtype) if isinstance(value, (int, float)) else tirx.Cast(dtype, value)
    return tirx.call_intrin("void", tirx.op.Op.get("tl.ascend_set_copy_pad_value"), value)


def _packed_fp8_buffers(dst, src):
    if not isinstance(dst, tirx.BufferLoad) or not isinstance(src, tirx.BufferLoad):
        raise TypeError("Packed FP8 requires explicit UB and L1 buffer origins")
    ub, l1 = src.buffer, dst.buffer
    if ub.scope() not in ("shared", "shared.dyn") or l1.scope() != "shared.l1":
        raise ValueError("Packed FP8 requires UB to L1")
    if str(ub.dtype) not in ("uint8", "float8_e4m3fn") or str(l1.dtype) != "float8_e4m3fn":
        raise TypeError("Packed FP8 expects FP8 bytes in UB and float8_e4m3fn in L1")
    return ub, l1


def ascend_copy_gm_to_l1_nz(dst, src, *, l2_cache_ctrl: int | str = 0) -> None:
    """Copy a complete pre-packed FP8 NZ panel from GM to L1 in one burst.

    GM has trailing physical dimensions (N // 32 * M, 32) in NZ order.
    L1 has trailing logical dimensions (M, N) with M divisible by 16 and
    N divisible by 32. Leading indices select a tile in each buffer. The
    caller owns MTE2 synchronization, as for an ordinary GM-to-L1 copy.

    >>> T.ascend_copy_gm_to_l1_nz(panel[k % 2, 0, 0], weights[i, j, 0, 0], l2_cache_ctrl="NOTALLOC_KEEP")
    """
    from math import prod
    from tvm import arith
    from .annotations import _BUFFER_PLACEMENT_SCOPES
    from tilelang.language.builtin import access_ptr
    from .copy_op import _normalize_l2_cache_ctrl

    if not isinstance(dst, tirx.BufferLoad) or not isinstance(src, tirx.BufferLoad):
        raise TypeError("NZ copy requires explicit L1 and GM tile origins")
    gm, l1 = src.buffer, dst.buffer
    if gm.scope() != "global" or l1.scope() != "shared.l1":
        raise ValueError("NZ copy requires GM to L1")
    if str(gm.dtype) not in ("uint8", "float8_e4m3fn") or str(l1.dtype) != "float8_e4m3fn":
        raise TypeError("NZ copy expects packed FP8 bytes in GM and float8_e4m3fn in L1")
    cache = _normalize_l2_cache_ctrl(l2_cache_ctrl)
    if cache not in range(16) or cache == 7:
        raise ValueError("Invalid GM to L1 load cache policy")
    analyzer = arith.Analyzer()
    for origin in (dst, src):
        buf = origin.buffer
        if len(buf.shape) < 2 or any(not isinstance(d, tirx.IntImm) or int(d) <= 0 for d in buf.shape):
            raise ValueError("NZ copy requires static positive panel shapes")
        if not analyzer.can_prove(buf.elem_offset == 0) or any(
            not analyzer.can_prove(st == prod(buf.shape[i + 1 :])) for i, st in enumerate(buf.strides)
        ):
            raise ValueError("NZ copy requires contiguous buffers with zero base offset")
        if any(str(i.dtype) not in ("int32", "int64", "uint32", "uint64") for i in origin.indices):
            raise TypeError("NZ origins require scalar integer indices")
        if not all(analyzer.can_prove(i == 0) for i in origin.indices[-2:]):
            raise ValueError("NZ copy requires complete panel origins")
        for index, dim in zip(origin.indices[:-2], buf.shape[:-2]):
            if not analyzer.can_prove(index >= 0) or not analyzer.can_prove(index < dim):
                raise ValueError("Cannot prove NZ panel index is in bounds")
    if prod(map(int, l1.shape)) > _BUFFER_PLACEMENT_SCOPES["shared.l1"][1]:
        raise ValueError("NZ buffer exceeds L1 capacity")
    m, n = map(int, l1.shape[-2:])
    if m % 16 or n % 32 or tuple(map(int, gm.shape[-2:])) != (m * (n // 32), 32):
        raise ValueError("Expected matching 16x32-aligned NZ panels")
    size = m * n

    # Preserve the FP8 view when an ND-to-NZ copy also uses a byte alias.
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_gm_to_cbuf"),
        access_ptr(dst, "w", extent=size),
        access_ptr(src, "r", extent=size),
        size,
        cache,
    )


def ascend_copy_fp8_stripes(dst, src, *, stripe_bytes: int, src_pitch_bytes: int) -> None:
    """Gather packed FP8 NZ stripes from flat UB into one compact L1 matrix.

    UB stores uint8 or float8_e4m3fn bytes. The trailing 16x32-aligned
    dimensions of the float8_e4m3fn L1 buffer define the transfer size.
    Both byte counts are static multiples of 32. The pitch is the distance
    between consecutive stripe starts. Leading L1 indices select a slot.
    Slot and UB offsets must be provably in bounds, e.g. using modulo.
    The caller manages MTE3 synchronization and interleaved slot reuse.

    For a (3, 256, 256) FP8 panel and a flat 192 KiB uint8 arena, the
    upper 128 KiB hold two 64 KiB tiles in alternating 256-byte stripes:

    >>> T.ascend_copy_fp8_stripes(panel[k % 3, 0, 0], arena[65536 + (k % 2) * 256], stripe_bytes=256, src_pitch_bytes=512)
    """
    from math import prod
    from tvm import arith
    from .annotations import _BUFFER_PLACEMENT_SCOPES

    ub, l1 = _packed_fp8_buffers(dst, src)
    analyzer = arith.Analyzer()
    if len(ub.shape) != 1 or len(l1.shape) < 2:
        raise ValueError("Expected a flat UB and a matrix or stack of matrices in L1")
    for buf, scope in ((ub, "shared.dyn"), (l1, "shared.l1")):
        if any(not isinstance(dim, tirx.IntImm) or int(dim) <= 0 for dim in buf.shape):
            raise ValueError("FP8 stripes require static positive buffer shapes")
        if prod(map(int, buf.shape)) > _BUFFER_PLACEMENT_SCOPES[scope][1]:
            raise ValueError(f"FP8 buffer exceeds {scope} capacity")
        if not analyzer.can_prove(buf.elem_offset == 0) or any(
            not analyzer.can_prove(st == prod(buf.shape[i + 1 :])) for i, st in enumerate(buf.strides)
        ):
            raise ValueError("FP8 stripes require contiguous buffers with zero base offset")
    if any(str(i.dtype) not in ("int32", "int64", "uint32", "uint64") for i in (*src.indices, *dst.indices)):
        raise TypeError("FP8 stripe origins must use scalar 32-bit or 64-bit integer indices")
    rows, cols = map(int, l1.shape[-2:])
    if rows % 16 or cols % 32 or not all(analyzer.can_prove(i == 0) for i in dst.indices[-2:]):
        raise ValueError("Expected the origin of a complete 16x32-aligned L1 tile")
    slot = 0
    for dim, index in zip(l1.shape[:-2], dst.indices[:-2]):
        if not analyzer.can_prove(index >= 0) or not analyzer.can_prove(index < dim):
            raise ValueError("Cannot prove FP8 slot is inside the L1 buffer")
        slot = slot * int(dim) + index

    tile_bytes = rows * cols
    if any(isinstance(v, bool) or not isinstance(v, (int, tirx.IntImm)) for v in (stripe_bytes, src_pitch_bytes)):
        raise TypeError("FP8 stripe size and pitch must be static integers")
    stripe, pitch = int(stripe_bytes), int(src_pitch_bytes)
    if stripe <= 0 or stripe % 32 or pitch < stripe or pitch % 32 or tile_bytes % stripe:
        raise ValueError("Expected whole FP8 stripes, 32-byte alignment and pitch >= stripe size")
    bursts = tile_bytes // stripe
    gap = (pitch - stripe) // 32
    if bursts > 4095 or stripe // 32 > 65535 or gap > 65535:
        raise ValueError("FP8 stripe geometry exceeds UB-to-L1 instruction limits")
    # Cover all interleaved reads, including gaps but excluding trailing padding.
    span = (bursts - 1) * pitch + stripe
    offset = src.indices[0]
    if not analyzer.can_prove(offset % 32 == 0):
        raise ValueError("Expected a 32-byte aligned FP8 source")
    max_offset = int(ub.shape[0]) - span
    if max_offset < 0 or not analyzer.can_prove(offset >= 0) or not analyzer.can_prove(offset <= max_offset):
        raise ValueError("Cannot prove striped FP8 reads fit inside the UB buffer")
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
        l1.access_ptr("w", offset=slot * tile_bytes, extent=tile_bytes),
        ub.access_ptr("r", offset=offset, extent=span),
        0,
        bursts,
        stripe // 32,
        gap,
        0,
    )


def _copy_packed_fp8(dst, src, rows, cols, src_pitch, dst_pitch):
    """Transfer an already packed FP8 tile. Each C0 group contains 32 bytes per row."""
    from math import prod
    from tvm import arith

    dims = (rows, cols, src_pitch, dst_pitch)
    if not all(isinstance(v, (int, tirx.IntImm)) for v in dims):
        raise ValueError("Packed FP8 requires static tile dimensions")
    m, n, sp, dp = map(int, dims)
    if m <= 0 or n <= 0 or m % 16 or n % 32 or sp != m or dp != m or m * n > 192 * 1024:
        raise ValueError("Packed FP8 requires a compact 16x32-aligned tile fitting in UB")
    ub, l1 = _packed_fp8_buffers(dst, src)
    analyzer = arith.Analyzer()

    def panel_ptr(origin, access, rank):
        buf = origin.buffer
        if len(buf.shape) < rank or not all(analyzer.can_prove(i == 0) for i in (*origin.indices[-rank:], buf.elem_offset)):
            raise ValueError("Packed FP8 requires zero-based tile origins")
        if any(not analyzer.can_prove(st == prod(buf.shape[i + 1 :])) for i, st in enumerate(buf.strides)) or not analyzer.can_prove(
            prod(buf.shape[-rank:]) == m * n
        ):
            raise ValueError("Packed FP8 requires complete contiguous tiles")
        slot = 0
        for dim, index in zip(buf.shape[:-rank], origin.indices[:-rank]):
            if analyzer.can_prove(index < 0) or analyzer.can_prove(index >= dim):
                raise ValueError("Packed FP8 panel index outside buffer")
            slot = slot * dim + index
        return buf.access_ptr(access, offset=slot * m * n, extent=m * n)

    if len(l1.shape) < 2 or not analyzer.can_prove(l1.shape[-2] == m):
        raise ValueError("Packed FP8 L1 matrix shape must match rows and cols")
    if analyzer.can_prove(l1.shape[-1] > n):
        # Keep the logical column until the Cube layout pass maps it to NZ.
        # A byte offset through a narrower alias would select a different row.
        from tilelang.language.builtin import access_ptr

        col = dst.indices[-1]
        if (
            not analyzer.can_prove(dst.indices[-2] == 0)
            or not analyzer.can_prove(l1.elem_offset == 0)
            or not analyzer.can_prove(l1.shape[-1] % 32 == 0)
            or not analyzer.can_prove(col % 32 == 0)
            or analyzer.can_prove(col < 0)
            or analyzer.can_prove(col + n > l1.shape[-1])
            or any(not analyzer.can_prove(st == prod(l1.shape[i + 1 :])) for i, st in enumerate(l1.strides))
        ):
            raise ValueError("Expected a compact L1 panel starting at row zero and a 32-byte aligned column")
        for dim, index in zip(l1.shape[:-2], dst.indices[:-2]):
            if analyzer.can_prove(index < 0) or analyzer.can_prove(index >= dim):
                raise ValueError("Packed FP8 panel index outside buffer")
        dst_ptr = access_ptr(dst, "w", extent=m * n)
    else:
        dst_ptr = panel_ptr(dst, "w", 2)
    src_ptr = panel_ptr(src, "r", 1 if analyzer.can_prove(ub.shape[-1] == m * n) else min(2, len(ub.shape)))
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
        dst_ptr,
        src_ptr,
        0,
        n // 32,
        m,
        0,
        0,
    )


def ascend_nd2nz_post_copy(dst, src, rows, cols, *, src_pitch, dst_pitch, dtype: str) -> None:
    """Copy a prepacked NZ region from UB to L1 using explicit storage pitches.

    ``rows`` and ``cols`` describe this transfer. Pitches are the distance
    between C0-group starts in 32-byte blocks, independent of the region size.
    Both pointers must include the region origin and be 32-byte aligned.
    This operation does not initialize gaps or convert element types.
    For float8_e4m3fn, the UB source is a complete compact NZ tile (FP8
    or packed bytes). The L1 destination starts at row zero and a column
    aligned to 32 bytes. Leading indices select pipeline slots. Keep a
    dynamic column and the full transfer within the destination panel.
    """
    from tvm.tirx import BufferLoad
    from tilelang.language.builtin import access_ptr

    if dtype == "float8_e4m3fn":
        return _copy_packed_fp8(dst, src, rows, cols, src_pitch, dst_pitch)
    names = {"float16": "half", "bfloat16": "bfloat16_t", "float32": "float"}
    dtype = names.get(dtype, dtype)
    if dtype not in names.values():
        raise ValueError("NZ post-copy dtype must be float16, bfloat16, float32 or float8_e4m3fn")
    if isinstance(dst, BufferLoad):
        dst = access_ptr(dst, "w")
    if isinstance(src, BufferLoad):
        src = access_ptr(src, "r")
    args = [dst, src, _to_int32(rows), _to_int32(cols), _to_int32(src_pitch), _to_int32(dst_pitch), dtype]
    return tirx.call_intrin("void", tirx.op.Op.get("tl.ascend_nd2nz_post_copy"), *args)


__all__ = [
    "ascend_set_copy_pad_value",
    "ascend_nd2nz_post_copy",
    "ascend_copy_fp8_stripes",
    "ascend_copy_gm_to_l1_nz",
]
