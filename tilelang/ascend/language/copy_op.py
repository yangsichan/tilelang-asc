"""Ascend dialect of the copy operators: the common ops plus Ascend copy hints."""

from __future__ import annotations

from math import prod
from typing import Any

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import (
    copy as _common_copy,
)
from tilelang.language.utils import _normalize_annotations
from tilelang.utils.language import to_buffer_region
from tvm import arith, tirx

__all__ = ["copy"]


# Short-name → int mapping for L2 cache control.
_L2_CACHE_CTRL_MAP = {
    # ── LD_L2CacheType (Load / GM→L1) ──
    "NORMAL_FV": 0,
    "NORMAL_LV": 1,
    "NORMAL_PERS": 2,
    "NORMAL_PREF": 3,
    "NOTALLOC_KEEP": 4,
    "NOTALLOC_CLEAN": 5,
    "NOTALLOC_DROP": 6,
    "IDS_FV": 8,
    "IDS_LV": 9,
    "IDS_PERS": 10,
    "IDS_PREF": 11,
    "EXCLUSIV_FV": 12,
    "EXCLUSIV_LV": 13,
    "EXCLUSIV_PERS": 14,
    "EXCLUSIV_PREF": 15,
    "INVALID": 16,
    # ── ST_L2CacheType (Store / UB→GM) — names that differ from LD ──
    "NORMAL_RED": 3,
    "NOTALLOC_CI": 4,
    "NOTALLOC_PW": 5,
    "NOTALLOC_PI": 6,
    "NOTALLOC_RED": 7,
    "WBH_FV": 8,
    "WBH_LV": 9,
    "WBH_PERS": 10,
    "WBH_RED": 11,
    "WTS_FV": 12,
    "WTS_LV": 13,
    "WTS_PERS": 14,
    "WTS_RED": 15,
}


def _normalize_l2_cache_ctrl(value: int | str | tirx.IntImm | tirx.StringImm | None) -> int | None:
    """Convert a string l2_cache_ctrl name to its integer value.

    Matching is case-insensitive and suffix-based:
    ``"NORMAL_FV"``, ``"normal_fv"``, and ``"L2_CACHE_HINT_NORMAL_FV"``
    all map to ``0``.  Integers pass through unchanged.
    """
    if value is None:
        return None
    if isinstance(value, tirx.IntImm):
        value = int(value)
    elif isinstance(value, tirx.StringImm):
        value = value.value
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        key = value.upper()
        # Exact match
        if key in _L2_CACHE_CTRL_MAP:
            return _L2_CACHE_CTRL_MAP[key]
        # Suffix match (e.g. "L2_CACHE_HINT_NORMAL_FV" or "_NORMAL_FV")
        for map_key, map_val in _L2_CACHE_CTRL_MAP.items():
            if key.endswith(map_key):
                return map_val
        raise ValueError(f"Unknown l2_cache_ctrl string {value!r}. Valid suffixes: {sorted(_L2_CACHE_CTRL_MAP.keys())}")
    raise TypeError(f"l2_cache_ctrl must be int, str, or None, got {type(value)}")


def copy(  # noqa: A001
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    transpose: bool = False,
    l0_pitch: int | tirx.PrimExpr | None = None,
    l2_cache_ctrl: int | str | None = None,
    unit_flag_ctrl: int | tirx.PrimExpr | None = None,
    sub_blockid: int | tirx.PrimExpr | None = None,
    pad_value: int | float | tirx.PrimExpr | None = None,
    data_select: bool = False,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data between memory regions, with Ascend DMA lowering hints.

    Uses the common region handling with Ascend-specific whole-buffer checks.

    L1-to-L0A/L0B copies default to a compact tile whose pitch comes from
    the destination region. When assembling a tile with multiple copies,
    pass ``l0_pitch`` on each copy to specify the full tile's fractal pitch.
    Nonzero matrix origins require ``l0_pitch`` and complete, aligned fractals
    (including any transpose groups). The allocation and version spacing
    remain unchanged. The pitch is explicit and independent of auto-scheduling;
    the caller must match the consuming GEMM's effective M/N.
    Whole buffers must have equal element counts, but their shapes may differ
    for Ascend format conversion and transpose paths (for example, copying
    ``[K, M]`` into ``[M, K]``). The extra keywords steer how the Ascend backend
    lowers the copy (GM↔L1 L2 cache control, ND/NZ transpose, MTE pad handling,
    Cube unit-flag control for the following MAD, sub-block routing).

    A UB-to-UB copy from a dense source into a destination annotated with
    ``make_ascend_compact_nz_layout`` lowers to the ND-to-NZ scatter. The
    destination allocation includes any desired padding rows, and the copied
    region excludes them (for example, ``T.copy(src, dst[:rows, :])``).
    Partial NZ-to-L1 copies derive both pitches from the complete layouts.

    A copy whose destination is an MX scale-factor handle
    (:func:`tilelang.ascend.language.alloc_l0a_sf` /
    :func:`~tilelang.ascend.language.alloc_l0b_sf`) loads the per-block
    scales into the L0 tile's MX slot shadow instead of moving data.

    Args:
        src: Source memory region (Buffer, BufferLoad or BufferRegion).
        dst: Destination memory region.
        coalesced_width (Optional[int], keyword-only): Width for coalesced
            memory access. Defaults to None.
        transpose (bool, keyword-only): Ascend GM→L1 only. Emit dn2nz (which
            transposes the N/D mapping) instead of nd2nz. Defaults to False.
        l0_pitch (int | PrimExpr | None, keyword-only): L0 matrix pitch in
            16-element M/N fractal blocks, not bytes or an inter-block gap.
            For L1→L0A/L0B, overrides the destination pitch; for L0C→UB/GM,
            overrides the source pitch. Use ``ceildiv(M, 16)`` for A/C and
            ``ceildiv(N, 16)`` for B, including MajorMN transposed loads.
            May vary at runtime. ``None`` keeps the compact region pitch.
        l2_cache_ctrl (Optional[Union[int, str]], keyword-only): L2 cache
            control for the GM↔L1 and UB↔GM DMA paths. Accepts the raw integer
            or a cache-policy name (case-insensitive, suffix-matched), e.g.
            ``"NOTALLOC_KEEP"``.
        unit_flag_ctrl (Optional[Union[int, PrimExpr]], keyword-only): Unit flag
            control for the Cube instruction; ``None`` omits the annotation.
        sub_blockid (Optional[Union[int, PrimExpr]], keyword-only): Destination
            AIV for L0C-to-UB copies. On A6, omit this or use zero.
        pad_value (Optional[Union[int, float, PrimExpr]], keyword-only): Ascend
            GM→UB only. Round the row width up to the next 32B boundary and fill
            the pad lanes with this value. Emits a leading
            ``T.ascend_set_copy_pad_value(value)`` so AutoSchedule syncs the
            pad-register write before the copy. Mutually exclusive with
            ``data_select``.
        data_select (bool, keyword-only): Ascend GM→UB only. Same right-pad
            behavior as ``pad_value``, but reuses whatever the hardware pad
            register currently holds, which the caller must have set via
            ``T.ascend_set_copy_pad_value(...)`` beforehand.
        annotations (Optional[dict], keyword-only): Additional annotations
            dict; values in it take precedence over the individual keywords.
        loop_layout (Optional[Fragment], keyword-only): Parallel loop layout
            hint for the SIMT copy path.

    Returns:
        tirx.PrimExpr | tirx.Stmt: A handle to the copy operation.
    """
    if isinstance(src, tirx.Buffer) and isinstance(dst, tirx.Buffer):
        src_elems = prod(src.shape)
        dst_elems = prod(dst.shape)
        if not arith.Analyzer().can_prove_equal(src_elems, dst_elems):
            raise ValueError(
                f"Ascend T.copy src/dst element count mismatch: "
                f"{src.name} shape={src.shape} ({src_elems}) vs {dst.name} shape={dst.shape} ({dst_elems}). "
                "Use explicit regions for a partial copy."
            )
        # Ascend validates its whole-buffer contract here. Pass explicit regions
        # to reuse common normalization without imposing common shape equality.
        src = to_buffer_region(src, access_type="r")
        dst = to_buffer_region(dst, access_type="w")

    ann = _normalize_annotations(annotations)

    if l0_pitch is not None and "l0_pitch" not in ann:
        ann["l0_pitch"] = l0_pitch
    if "l0_pitch" in ann:
        value = ann["l0_pitch"]
        if isinstance(value, bool) or not isinstance(value, (int, tirx.PrimExpr)):
            raise TypeError("Ascend T.copy l0_pitch must be an integer or integer PrimExpr")
        if isinstance(value, tirx.PrimExpr) and not str(value.dtype).startswith(("int", "uint")):
            raise TypeError("Ascend T.copy l0_pitch must be an integer or integer PrimExpr")
        if isinstance(value, (int, tirx.IntImm)) and int(value) <= 0:
            raise ValueError("Ascend T.copy l0_pitch must be positive")
        src_buf = src if isinstance(src, tirx.Buffer) else src.buffer
        dst_buf = dst if isinstance(dst, tirx.Buffer) else dst.buffer
        if not (
            src_buf.scope() in ("shared.l1", "shared.l1.dyn")
            and dst_buf.scope() in ("shared.l0a", "shared.l0a.dyn", "shared.l0b", "shared.l0b.dyn")
            or src_buf.scope() in ("shared.l0c", "shared.l0c.dyn")
            and dst_buf.scope() in ("shared", "shared.dyn", "global")
        ):
            raise ValueError("Ascend T.copy l0_pitch is supported only for L1→L0A/L0B and L0C→UB/GM")

    # Ascend GM→L1: use dn2nz (transpose N/D mapping) instead of nd2nz
    if transpose and "transpose" not in ann:
        ann["transpose"] = tirx.IntImm("int32", 1)

    # Ascend DMA: L2 cache control for GM↔L1 and UB↔GM paths.
    if l2_cache_ctrl is not None and "l2_cache_ctrl" not in ann:
        ann["l2_cache_ctrl"] = l2_cache_ctrl
    if "l2_cache_ctrl" in ann:
        ann["l2_cache_ctrl"] = _normalize_l2_cache_ctrl(ann["l2_cache_ctrl"])
    if unit_flag_ctrl is not None and "unit_flag_ctrl" not in ann:
        ann["unit_flag_ctrl"] = unit_flag_ctrl
    if sub_blockid is not None and "sub_blockid" not in ann:
        ann["sub_blockid"] = sub_blockid

    if pad_value is not None and data_select:
        raise ValueError(
            "T.copy: pad_value and data_select are mutually exclusive. Pass "
            "pad_value to set the fill value on this copy, or data_select to "
            "reuse a pad value already set via T.ascend_set_copy_pad_value()."
        )
    if pad_value is not None:
        import tvm.script.ir_builder.tir as tb_tir
        from tilelang.ascend.language.dma import ascend_set_copy_pad_value

        # Emit SetPadValue as a leading TIR statement (not folded into the copy
        # lowering) so it exists in the IR before AutoSchedule, which then
        # inserts the PIPE_S -> PIPE_MTE2 sync between the scalar pad-register
        # write and the MTE2 copy that reads it. Folding it in at LowerTileOp
        # (which runs after AutoSchedule) would leave the two unsynchronized and
        # the copy would read a stale pad register. The copy itself then just
        # reuses the register via data_select. dst is a
        # Buffer/BufferRegion/BufferLoad; all but a raw Buffer expose .buffer.
        if not isinstance(dst, (tirx.Buffer, tirx.BufferRegion, tirx.BufferLoad)):
            raise TypeError(
                "T.copy: pad_value requires dst to be a Buffer, BufferRegion, or "
                f"BufferLoad so the pad fill dtype can be derived, got {type(dst)}."
            )
        dst_buf = dst.buffer if isinstance(dst, (tirx.BufferRegion, tirx.BufferLoad)) else dst
        tb_tir.evaluate(ascend_set_copy_pad_value(pad_value, dtype=str(dst_buf.dtype)))
        ann["data_select"] = tirx.IntImm("int32", 1)
    if data_select and "data_select" not in ann:
        ann["data_select"] = tirx.IntImm("int32", 1)

    ret = _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )
    # Respell the common tile op as the Ascend dialect op so the C++ side
    # parses it into the typed AscendCopyNode. Scalar copies come back as a
    # plain BufferStore and stay untouched.
    if isinstance(ret, tirx.Call) and ret.op.same_as(tirx.op.Op.get("tl.tileop.copy")):
        return tirx.call_intrin(
            "handle",
            tirx.op.Op.get("tl.tileop.ascend_copy"),
            *ret.args,
            annotations=ret.annotations,
        )
    return ret
