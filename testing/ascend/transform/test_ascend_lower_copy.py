"""AscendLowerTileOp maps logical copy regions to DMA instruction geometry."""

import math

import pytest
from tilelang import tvm, transform as tl_transform
from tilelang.ascend import language as T, transform
from tilelang.layout import (
    Layout,
    make_ascend_nz_layout,
    make_ascend_l0c_layout,
    make_ascend_major_k_layout,
    make_ascend_major_mn_layout,
    make_ascend_sf_layout,
)
from tvm import tirx
from testing.ascend._ir import allocated_buffer, calls, nodes, kernel


def _region(buffer, extents=None, mins=None):
    return tirx.BufferRegion(
        buffer,
        [
            tvm.ir.Range.from_min_extent(m, e)
            for m, e in zip(mins if mins is not None else [0] * len(buffer.shape), extents if extents is not None else buffer.shape)
        ],
    )


def _lower(
    src, dst, src_region=None, dst_region=None, *, layouts=None, bindings=None, wrap=None, normalize=False, target="ascend", **kwargs
):
    copy = T.copy(src_region if src_region is not None else src, dst_region if dst_region is not None else dst, **kwargs)
    buffers = [src] if src.same_as(dst) else [src, dst]
    for buffer in layouts or {}:
        if not any(buffer.same_as(b) for b in buffers):
            buffers.append(buffer)
    globals_ = [b for b in buffers if b.scope() == "global"]
    body = tirx.Evaluate(copy)
    root = tirx.SBlock(
        [],
        [],
        [],
        "root",
        wrap(body) if wrap else body,
        alloc_buffers=[b for b in buffers if b.scope() != "global"],
        annotations={"layout_map": layouts or {}, "tl.l0_sf_bindings": bindings or {}},
    )
    target = tvm.target.Target(target)
    body = tirx.SBlockRealize([], True, root)
    params = [b.data for b in globals_]
    params += tirx.analysis.undefined_vars(body, params)
    func = tirx.PrimFunc(params, body, buffer_map={b.data: b for b in globals_}).with_attr("target", target)
    with target:
        mod = tvm.IRModule({"main": func})
        if normalize:
            mod = transform.NormalizeAscendFractalStorage()(mod)
        return tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(mod))


def _equal(actual, expected):
    assert len(actual) == len(expected)
    analyzer = tvm.arith.Analyzer()
    for a, b in zip(actual, expected):
        assert analyzer.can_prove_equal(a, b), (a, b)


@pytest.mark.parametrize("scope", ["shared.l0a", "shared.l0b"])
def test_whole_buffer_transpose_preserves_ascend_copy_geometry(scope):
    src = tirx.decl_buffer((32, 16), "bfloat16", name="src", scope="shared.l1")
    dst = tirx.decl_buffer((16, 32), "bfloat16", name="dst", scope=scope)
    after = _lower(src, dst, layouts={src: make_ascend_nz_layout(src), dst: make_ascend_major_k_layout(dst)}, transpose=True)
    (load,) = calls(after, "tl.ascend_load_cbuf_to_ca" if scope.endswith("a") else "tl.ascend_load_cbuf_to_cb")
    assert int(load.args[8]) == 1


def test_whole_buffer_copy_accepts_symbolic_transposed_shapes():
    rows = tirx.Var("rows", "int32")
    src = tirx.decl_buffer((2 * rows, 16), "bfloat16", name="src", scope="shared.l1")
    dst = tirx.decl_buffer((16, rows * 2), "bfloat16", name="dst", scope="shared.l0a")
    copy = T.copy(src, dst, transpose=True)
    assert copy.op.name == "tl.tileop.ascend_copy"
    assert int(copy.annotations["transpose"]) == 1


def test_whole_buffer_copy_rejects_unequal_element_counts():
    src = tirx.decl_buffer((32, 16), "bfloat16", name="src", scope="shared.l1")
    dst = tirx.decl_buffer((16, 64), "bfloat16", name="dst", scope="shared.l0a")
    with pytest.raises(ValueError, match="Ascend T.copy src/dst element count mismatch"):
        T.copy(src, dst, transpose=True)


@pytest.mark.parametrize(
    "src_shape,dst_shape,src_extent,dst_extent,expected",
    [
        ((16,), (16,), (16,), (16,), (1, 64, 64, 64)),
        ((16,), (4, 64), (16,), (4, 4), (4, 16, 16, 256)),
        ((4, 8), (4, 16), (4, 4), (4, 4), (4, 16, 32, 64)),
        ((4, 64), (4, 1), (4, 1), (4, 1), (4, 4, 256, 4)),
    ],
    ids=["contiguous", "split-at-ub-row", "independent-pitches", "single-element-rows"],
)
@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
def test_dma_bursts_follow_both_physical_row_boundaries(src_shape, dst_shape, src_extent, dst_extent, expected, store):
    src = tirx.decl_buffer(src_shape, "int32", name="src", scope="shared.dyn" if store else "global")
    dst = tirx.decl_buffer(dst_shape, "int32", name="dst", scope="global" if store else "shared.dyn")
    after = _lower(src, dst, _region(src, src_extent), _region(dst, dst_extent))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_gm" if store else "tl.ascend_copy_gm_to_ubuf")
    # Burst count, bytes per burst, source pitch, destination pitch (bytes).
    indices = (3, 4, 7, 6) if store else (3, 4, 9, 10)
    _equal([copy.args[i] for i in indices], expected)


@pytest.mark.parametrize(
    "src_shape,dst_shape,extent,expected",
    [
        ((128, 128), (128, 128), (128, 128), (1, 1024, 0, 0)),
        ((4, 64), (4, 48), (4, 48), (4, 3, 1, 0)),
        ((4, 48), (4, 64), (4, 48), (4, 3, 0, 1)),
        ((4, 64), (4, 80), (4, 48), (4, 3, 1, 2)),
    ],
    ids=["contiguous", "src-gap", "dst-gap", "both-gaps"],
)
def test_ub_to_ub_bursts(src_shape, dst_shape, extent, expected):
    src = tirx.decl_buffer(src_shape, "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer(dst_shape, "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, extent), _region(dst, extent))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    dst_ptr, src_ptr, count, length, src_gap, dst_gap = copy.args
    assert dst_ptr.args[1].same_as(dst.data)
    assert src_ptr.args[1].same_as(src.data)
    # Burst length and both gaps are in 32-byte blocks.
    _equal([count, length, src_gap, dst_gap], expected)


@pytest.mark.parametrize("shape,blocks", [((16,), 1), ((2, 3, 128), 48)], ids=["one-block", "compact-3d"])
def test_ub_to_ub_contiguous_geometry(shape, blocks):
    src = tirx.decl_buffer(shape, "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer(shape, "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, shape), _region(dst, shape))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    dst_ptr, src_ptr, count, length, src_gap, dst_gap = copy.args
    _equal([count, length, src_gap, dst_gap], [1, blocks, 0, 0])
    for ptr, mask in ((dst_ptr, 2), (src_ptr, 1)):
        _equal([ptr.args[2], ptr.args[3], ptr.args[4]], [0, blocks * 16, mask])


@pytest.mark.parametrize(
    "dtype",
    [
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e8m0fnu",
        "float4_e2m1fn",
    ],
)
def test_ub_to_ub_dtype_geometry(dtype):
    src = tirx.decl_buffer((4, 192), dtype, name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((4, 256), dtype, name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, (4, 128), (0, 64)), _region(dst, (4, 128), (0, 64)))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    dst_ptr, src_ptr, count, length, src_gap, dst_gap = copy.args
    # 64 logical elements occupy one block for packed FP4, two for FP8, etc.
    blocks = tvm.DataType(dtype).bits // 4
    _equal([count, length, src_gap, dst_gap], [4, 2 * blocks, blocks, 2 * blocks])
    _equal([src_ptr.args[2], src_ptr.args[3]], [64, 3 * 192 + 128])
    _equal([dst_ptr.args[2], dst_ptr.args[3]], [64, 3 * 256 + 128])


def _assert_ub_to_ub_fallback(after, src, dst):
    assert not calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    assert any(load.buffer.data.same_as(src.data) for load in nodes(after, tirx.BufferLoad))
    assert any(store.buffer.data.same_as(dst.data) for store in nodes(after, tirx.BufferStore))


@pytest.mark.parametrize(
    "dtype,width,start,cols",
    [
        ("int4", 128, 0, 64),
        ("uint4", 128, 0, 64),
        ("float4_e2m1_unpacked", 128, 0, 64),
        ("float4_e2m1fn", 128, 1, 64),
        ("float4_e2m1fn", 128, 0, 65),
        ("float4_e2m1fn", 129, 0, 64),
    ],
    ids=["int4", "uint4", "unpacked", "odd-offset", "odd-length", "odd-gap"],
)
def test_ub_to_ub_dtype_fallback(dtype, width, start, cols):
    if dtype == "float4_e2m1_unpacked":
        dtype = T.float4_e2m1_unpacked
    src = tirx.decl_buffer((4, width), dtype, name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((4, 128), dtype, name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, (4, cols), (0, start)), _region(dst, (4, cols)))
    _assert_ub_to_ub_fallback(after, src, dst)


def test_ub_to_ub_same_width_cast():
    src = tirx.decl_buffer((64,), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((64,), "int16", name="dst", scope="shared.dyn")
    after = _lower(src, dst)
    _assert_ub_to_ub_fallback(after, src, dst)
    assert nodes(after, tirx.Cast)


def test_ub_to_ub_strided_offsets():
    src = tirx.decl_buffer((6, 64), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((6, 80), "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, (4, 48), (1, 16)), _region(dst, (4, 48), (2, 16)))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    dst_ptr, src_ptr, count, length, src_gap, dst_gap = copy.args
    _equal([count, length, src_gap, dst_gap], [4, 3, 1, 2])
    _equal([src_ptr.args[2], src_ptr.args[3]], [64 + 16, 3 * 64 + 48])
    _equal([dst_ptr.args[2], dst_ptr.args[3]], [2 * 80 + 16, 3 * 80 + 48])


@pytest.mark.parametrize(
    "rows,src_width,dst_width",
    [(4, 49, 48), (4, 48, 49), (4096, 64, 48)],
    ids=["src-gap", "dst-gap", "count-overflow"],
)
def test_ub_to_ub_invalid_bursts(rows, src_width, dst_width):
    src = tirx.decl_buffer((rows, src_width), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((rows, dst_width), "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, (rows, 48)), _region(dst, (rows, 48)))
    _assert_ub_to_ub_fallback(after, src, dst)


@pytest.mark.parametrize(
    "count,length,src_gap,dst_gap,valid",
    [
        (4095, 1, 1, 0, True),
        (1, 65535, 0, 0, True),
        (1, 65536, 0, 0, False),
        (2, 1, 65535, 65535, True),
        (2, 1, 65536, 0, False),
        (2, 1, 0, 65536, False),
    ],
    ids=["max-count", "max-length", "length-overflow", "max-gaps", "src-overflow", "dst-overflow"],
)
def test_ub_to_ub_field_limits(count, length, src_gap, dst_gap, valid):
    # Synthetic IR only. These field limits exceed physical UB capacity.
    src = tirx.decl_buffer((count, (length + src_gap) * 16), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((count, (length + dst_gap) * 16), "float16", name="dst", scope="shared.dyn")
    extent = (count, length * 16)
    after = _lower(src, dst, _region(src, extent), _region(dst, extent))
    copies = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    if valid:
        (copy,) = copies
        _equal(list(copy.args)[2:], [count, length, src_gap, dst_gap])
    else:
        _assert_ub_to_ub_fallback(after, src, dst)


@pytest.mark.parametrize("case", ["overlap", "strides", "layout", "out-of-bounds", "offset-overflow", "shape-overflow", "pto"])
def test_ub_to_ub_unsafe_region(case):
    shape = (65537, 65536) if case == "shape-overflow" else (4, 64)
    src = tirx.decl_buffer(
        shape,
        "float16",
        name="src",
        scope="shared.dyn",
        elem_offset=2**31 - 16 if case == "offset-overflow" else 0,
        strides=(80, 1) if case == "strides" else None,
    )
    dst = src if case == "overlap" else tirx.decl_buffer((4, 64), "float16", name="dst", scope="shared.dyn")
    layouts = {src: Layout(shape, lambda i, j: j * 4 + i)} if case == "layout" else None
    target = {"kind": "ascend", "keys": ["pto", "ascend"]} if case == "pto" else "ascend"
    start = (65536 if case == "shape-overflow" else 0, 32 if case == "out-of-bounds" else 0)
    after = _lower(src, dst, _region(src, (1, 48), start), _region(dst, (1, 48), (0, 16)), layouts=layouts, target=target)
    _assert_ub_to_ub_fallback(after, src, dst)


@pytest.mark.parametrize("case", ["aligned", "unaligned", "unbounded", "dynamic-length"])
def test_ub_to_ub_dynamic_region(case):
    src = tirx.decl_buffer((128,), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((128,), "float16", name="dst", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    length = (i + 1) * 16 if case == "dynamic-length" else 16
    start = 0 if case == "dynamic-length" else i if case == "unaligned" else i * 16
    wrap = None if case == "unbounded" else lambda body: tirx.For(i, 0, 8, tirx.ForKind.SERIAL, body)
    after = _lower(src, dst, _region(src, (length,), (start,)), _region(dst, (length,)), wrap=wrap)
    copies = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    if case in ("aligned", "dynamic-length"):
        (copy,) = copies
        _equal([copy.args[1].args[2], copy.args[3]], [start, i + 1 if case == "dynamic-length" else 1])
    else:
        _assert_ub_to_ub_fallback(after, src, dst)


def test_ub_to_ub_coalesced_rows():
    src = tirx.decl_buffer((2, 3, 64), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((2, 3, 80), "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, (2, 3, 48), (0, 0, 16)), _region(dst, (2, 3, 48), (0, 0, 16)))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    _equal(list(copy.args)[2:], [6, 3, 1, 2])


def _wrap_simt_copy(copy):
    # This prefix is the thread-domain marker emitted by the SimtVF frontend.
    tx = tirx.IterVar(tvm.ir.Range(0, 32), tirx.Var("simtvf_thread", "int32"), tirx.IterVar.ThreadIndex, "threadIdx.x")
    vf = tirx.SBlock([], [], [], "SIMT_VF", tirx.AttrStmt(tx, "thread_extent", 32, copy))
    return tirx.SeqStmt([tirx.SBlockRealize([], True, vf), copy])


def test_ub_to_ub_simt_scope():
    src = tirx.decl_buffer((128,), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((128,), "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, wrap=_wrap_simt_copy)
    (vf,) = [block for block in nodes(after, tirx.SBlock) if block.name_hint == "SIMT_VF"]
    _assert_ub_to_ub_fallback(vf, src, dst)
    assert len(calls(after, "tl.ascend_copy_ubuf_to_ubuf")) == 1


def test_ub_to_ub_simd_scope():
    @T.prim_func
    def main():
        with T.Kernel(1):
            src = T.alloc_shared((128,), "float16")
            dst = T.alloc_shared((128,), "float16")
            with T.SimdVF():
                T.copy(src, dst)

    target = tvm.target.Target("ascend")
    with target:
        mod = tvm.IRModule({"main": main.with_attr("target", target)})
        mod = transform.AscendSimdVFLowerParallel()(mod)
        after = transform.AscendLowerTileOp()(mod)
    assert calls(after, "tl.simd.vld")
    assert calls(after, "tl.simd.vsts")
    assert not calls(after, "tl.ascend_copy_ubuf_to_ubuf")


@pytest.mark.parametrize(
    "src_shape,dst_shape,extent,src_min,dst_min",
    [
        ((2, 4, 64), (2, 3, 48), (2, 3, 48), (0, 0, 0), (0, 0, 0)),
        ((64,), (64,), (33,), (0,), (0,)),
        ((64,), (64,), (32,), (1,), (0,)),
        ((64,), (64,), (32,), (0,), (1,)),
    ],
    ids=["three-modes", "unaligned-length", "unaligned-src", "unaligned-dst"],
)
def test_ub_to_ub_falls_back_to_elementwise_copy(src_shape, dst_shape, extent, src_min, dst_min):
    src = tirx.decl_buffer(src_shape, "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer(dst_shape, "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, extent, src_min), _region(dst, extent, dst_min))
    _assert_ub_to_ub_fallback(after, src, dst)


def test_ub_to_ub_incompatible_row_boundaries():
    # Both row lengths are aligned, but four rows of 32 cannot share a
    # single burst geometry with two rows of 64.
    src = tirx.decl_buffer((2, 2, 64), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((2, 3, 32), "float16", name="dst", scope="shared.dyn")
    extent = (2, 2, 32)
    after = _lower(src, dst, _region(src, extent), _region(dst, extent))
    _assert_ub_to_ub_fallback(after, src, dst)


@pytest.mark.parametrize(
    "src_offset,dst_offset,valid",
    [(8, 24, True), (9, 24, False), (8, 25, False)],
    ids=["combined-aligned", "src-misaligned", "dst-misaligned"],
)
def test_ub_to_ub_combined_offsets(src_offset, dst_offset, valid):
    src = tirx.decl_buffer((4, 64), "float16", name="src", scope="shared", elem_offset=src_offset)
    dst = tirx.decl_buffer((4, 80), "float16", name="dst", scope="shared.dyn", elem_offset=dst_offset)
    after = _lower(src, dst, _region(src, (2, 32), (1, 8)), _region(dst, (2, 32), (2, 8)))
    copies = calls(after, "tl.ascend_copy_ubuf_to_ubuf")
    if valid:
        (copy,) = copies
        dst_ptr, src_ptr, count, length, src_gap, dst_gap = copy.args
        _equal([src_ptr.args[2], dst_ptr.args[2]], [80, 192])
        _equal([count, length, src_gap, dst_gap], [2, 2, 2, 3])
    else:
        _assert_ub_to_ub_fallback(after, src, dst)


def test_ub_to_ub_preserves_copy_hint():
    src = tirx.decl_buffer((64,), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((64,), "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, coalesced_width=4)
    _assert_ub_to_ub_fallback(after, src, dst)


@pytest.mark.parametrize("case", ["length", "rows", "unit-axis", "unaligned"])
def test_ub_to_ub_possibly_empty_burst(case):
    shape = (8, 32) if case in ("rows", "unit-axis") else (128,)
    src = tirx.decl_buffer(shape, "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer(shape, "float16", name="dst", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    extent = {"length": (i * 16,), "rows": (i, 16), "unit-axis": (i, 16), "unaligned": (i,)}[case]
    limit = 2 if case == "unit-axis" else 8
    after = _lower(src, dst, _region(src, extent), _region(dst, extent), wrap=lambda body: tirx.For(i, 0, limit, tirx.ForKind.SERIAL, body))
    if case == "unaligned":
        _assert_ub_to_ub_fallback(after, src, dst)
        return
    (guard,) = nodes(after, tirx.IfThenElse)
    assert guard.else_case is None
    (copy,) = calls(guard.then_case, "tl.ascend_copy_ubuf_to_ubuf")
    _equal([copy.args[2], copy.args[3]], [i if case == "rows" else 1, i if case == "length" else 1])
    for count in range(limit):
        condition = tirx.stmt_functor.substitute(guard.condition, {i: count})
        assert bool(tvm.arith.Analyzer().simplify(condition)) == (count > 0)


@pytest.mark.parametrize("length", [0, 16])
def test_ub_to_ub_static_burst_needs_no_guard(length):
    src = tirx.decl_buffer((128,), "float16", name="src", scope="shared.dyn")
    dst = tirx.decl_buffer((128,), "float16", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, (length,)), _region(dst, (length,)))
    assert not nodes(after, tirx.IfThenElse)
    assert not nodes(after, tirx.BufferStore)
    assert len(calls(after, "tl.ascend_copy_ubuf_to_ubuf")) == int(length > 0)


@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
def test_dma_three_modes_preserves_diagnostic(store):
    src = tirx.decl_buffer((2, 4, 64), "float16", name="src", scope="shared.dyn" if store else "global")
    dst = tirx.decl_buffer((2, 3, 48), "float16", name="dst", scope="global" if store else "shared.dyn")
    diagnostic = r"PlanMTECopy: >2D strided copy not yet supported\. src has 3 modes, dst has 1 modes after coalesce\."
    with pytest.raises(tvm.error.InternalError, match=diagnostic):
        _lower(src, dst, _region(src, (2, 3, 48)))


@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
def test_dma_incompatible_row_boundaries_preserves_diagnostic(store):
    # The same logical slice coalesces to four rows of 4 and two rows of 8.
    src = tirx.decl_buffer((2, 2, 8), "float16", name="src", scope="shared.dyn" if store else "global")
    dst = tirx.decl_buffer((2, 3, 4), "float16", name="dst", scope="global" if store else "shared.dyn")
    diagnostic = r"PlanMTECopy: incompatible 2D row boundaries require outer-loop lowering, got src inner=4 and dst inner=8\."
    with pytest.raises(tvm.error.InternalError, match=diagnostic):
        _lower(src, dst, _region(src, (2, 2, 4)), _region(dst, (2, 2, 4)))


@pytest.mark.parametrize("case", ["whole-buffer", "strided-slice", "symbolic-strided-slice"])
@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
def test_dma_copy_preserves_buffer_element_offsets(case, store):
    whole_buffer = case == "whole-buffer"
    src_offset = tirx.Var("src_offset", "int64") if case == "symbolic-strided-slice" else 256
    dst_offset = tirx.Var("dst_offset", "int64") if case == "symbolic-strided-slice" else 512
    shape = (256,) if whole_buffer else (4, 64)
    dtype = "uint8" if whole_buffer else "int32"
    src = tirx.decl_buffer(
        shape,
        dtype,
        name="src",
        scope="shared.dyn" if store else "global",
        strides=None if whole_buffer else (80, 1),
        elem_offset=src_offset,
    )
    dst = tirx.decl_buffer(
        shape,
        dtype,
        name="dst",
        scope="global" if store else "shared.dyn",
        strides=None if whole_buffer else (96, 1),
        elem_offset=dst_offset,
    )
    after = _lower(
        src,
        dst,
        None if whole_buffer else _region(src, [2, 16], [1, 8]),
        None if whole_buffer else _region(dst, [2, 16], [2, 16]),
    )
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_gm" if store else "tl.ascend_copy_gm_to_ubuf")
    dst_ptr, src_ptr = copy.args[:2]
    assert src_ptr.args[1].same_as(src.data)
    assert dst_ptr.args[1].same_as(dst.data)
    _equal(
        [src_ptr.args[2], dst_ptr.args[2]],
        [src_offset, dst_offset] if whole_buffer else [src_offset + 88, dst_offset + 208],
    )
    indices = (3, 4, 7, 6) if store else (3, 4, 9, 10)
    _equal([copy.args[i] for i in indices], [1, 256, 256, 256] if whole_buffer else [2, 64, 320, 384])


@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
@pytest.mark.parametrize("cols", [3, 4], ids=["partial-byte", "whole-byte"])
def test_packed_fp4_rows_require_whole_bytes(store, cols):
    src = tirx.decl_buffer((4, 64), "float4_e2m1fn", name="src", scope="shared.dyn" if store else "global")
    dst = tirx.decl_buffer((4, 64), "float4_e2m1fn", name="dst", scope="global" if store else "shared.dyn")
    if cols % 2:
        with pytest.raises(tvm.error.InternalError, match="packed sub-byte row must be byte-aligned"):
            _lower(src, dst, _region(src, [4, cols]), _region(dst, [4, cols]))
    else:
        after = _lower(src, dst, _region(src, [4, cols]), _region(dst, [4, cols]))
        (copy,) = calls(after, "tl.ascend_copy_ubuf_to_gm" if store else "tl.ascend_copy_gm_to_ubuf")
        _equal(copy.args[3:5], [4, 2])


def test_dynamic_rows_keep_the_stride_across_a_fixed_middle_axis():
    rows = tirx.Var("rows", "int32")
    src = tirx.decl_buffer((4, 2, 32), "float32", name="src")
    dst = tirx.decl_buffer((4, 32), "float32", name="dst", scope="shared.dyn")
    after = _lower(src, dst, _region(src, [rows, 1, 32]), _region(dst, [rows, 32]))
    (copy,) = calls(after, "tl.ascend_copy_gm_to_ubuf")
    _equal([copy.args[i] for i in (3, 4, 9, 10)], [rows, 128, 256, 128])
    # The guard belongs to instruction lowering, after scheduling sees the write.
    (guard,) = nodes(after, tirx.IfThenElse)
    for count in (0, 1, 4):
        condition = tirx.stmt_functor.substitute(guard.condition, {rows: count})
        assert bool(tvm.arith.Analyzer().simplify(condition)) == (count > 0)


def test_fixed_outer_axis_affects_the_pointer_but_not_the_l1_row_pitch():
    group = tirx.Var("group", "int32")
    src = tirx.decl_buffer((4, 16, 64), "bfloat16", name="src", strides=(2000, 80, 1))
    dst = tirx.decl_buffer((16, 64), "bfloat16", name="dst", scope="shared.l1")
    after = _lower(src, dst, _region(src, [1, 16, 64], [group, 0, 0]), layouts={dst: make_ascend_nz_layout(dst)})
    (copy,) = calls(after, "tl.ascend_copy_gm_to_cbuf")
    _equal([copy.args[i] for i in (3, 5, 6)], [160, 16, 64])
    _equal([copy.args[1].args[2]], [group * 2000])


@pytest.mark.parametrize("case", ["grouped", "tail"])
def test_fix_uses_destination_extent_and_preserves_source_pitch(case):
    rows = 16 if case == "grouped" else 128
    src = tirx.decl_buffer((rows, 16), "float32", name="src", scope="shared.l0c")
    dst = tirx.decl_buffer(
        (4, 16, 16) if case == "grouped" else (200, 16), "float32", name="dst", strides=(1000, 40, 1) if case == "grouped" else None
    )
    region = _region(dst, [1, 8, 12], [2, 0, 0]) if case == "grouped" else _region(dst, [72, 16], [128, 0])
    after = _lower(src, dst, dst_region=region, layouts={src: make_ascend_l0c_layout(src)})
    (copy,) = calls(after, "tl.ascend_copy_matrix_cc_to_gm")
    _equal(copy.args[3:7], [12, 8, 40, 16] if case == "grouped" else [16, 72, 16, 128])


@pytest.mark.parametrize("dual,src_shape", [(0, (32, 64)), (1, (64, 64)), (2, (32, 128))], ids=["single", "split-m", "split-n"])
def test_fix_nz_uses_physical_panel_pitch_and_slice_origin(dual, src_shape):
    src = tirx.decl_buffer(src_shape, "float32", name="src", scope="shared.l0c")
    dst = tirx.decl_buffer((2, 64, 96), "float32", name="dst", scope="shared")
    after = _lower(
        src,
        dst,
        dst_region=_region(dst, [1, 32, 64], [1, 16, 16]),
        layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_l0c_layout(dst)},
        annotations={"dual_dst_ctl": dual},
        unit_flag_ctrl=3,
    )
    (copy,) = calls(after, "tl.ascend_copy_matrix_cc_to_ub")
    _equal(copy.args[3:8], [src_shape[1], src_shape[0], 64 * 16, src_shape[0], dual])
    _equal([copy.args[0].args[2], copy.args[10], copy.args[14]], [64 * 96 + 64 * 16 + 16 * 16, 3, 0])


@pytest.mark.parametrize("column,width", [(8, 32), (0, 24)])
def test_fix_nz_rejects_partial_column_panels(column, width):
    src = tirx.decl_buffer((32, width), "float32", name="src", scope="shared.l0c")
    dst = tirx.decl_buffer((32, 64), "float32", name="dst", scope="shared")
    with pytest.raises(ValueError, match="aligned to 16 elements"):
        _lower(
            src,
            dst,
            dst_region=_region(dst, [32, width], [0, column]),
            layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_l0c_layout(dst)},
        )


def test_fix_nz_rejects_l1_float32_panel_width():
    src = tirx.decl_buffer((32, 64), "float32", name="src", scope="shared.l0c")
    dst = tirx.decl_buffer((32, 64), "float32", name="dst", scope="shared")
    with pytest.raises(ValueError, match="use make_ascend_l0c_layout"):
        _lower(src, dst, layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_major_k_layout(dst)})


def test_fix_nz_rejects_noncompact_logical_strides():
    src = tirx.decl_buffer((32, 64), "float32", name="src", scope="shared.l0c")
    dst = tirx.decl_buffer((32, 64), "float32", name="dst", scope="shared", strides=(80, 1))
    with pytest.raises(ValueError, match="requires dense logical strides"):
        _lower(src, dst, layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_l0c_layout(dst)})


@pytest.mark.parametrize("scope", ["shared.l1", "shared.dyn"])
def test_nonrepresentable_dma_geometry_is_rejected(scope):
    src = tirx.decl_buffer((2, 3, 4), "bfloat16", name="src", strides=(20, 5, 1) if scope == "shared.l1" else (14, 4, 1))
    dst = tirx.decl_buffer((6, 4) if scope == "shared.l1" else (2, 3, 5), "bfloat16", name="dst", scope=scope)
    layout = {dst: make_ascend_nz_layout(dst)} if scope == "shared.l1" else {}
    with pytest.raises(tvm.error.InternalError, match="[Oo]uter-loop lowering"):
        _lower(src, dst, dst_region=_region(dst, [6, 4] if scope == "shared.l1" else [2, 3, 4]), layouts=layout)


@pytest.mark.parametrize("explicit", [False, True], ids=["compact-default", "explicit-l0-pitch"])
@pytest.mark.parametrize("symbolic", [False, True], ids=["static-region", "dynamic-region"])
@pytest.mark.parametrize(
    "src_scope,dst_scope",
    [
        ("shared.l1", "shared.l0a"),
        ("shared.l1", "shared.l0b"),
        ("shared.l1.dyn", "shared.l0a.dyn"),
        ("shared.l1.dyn", "shared.l0b.dyn"),
    ],
)
def test_l1_to_l0_compact_pitch_can_be_overridden(explicit, symbolic, src_scope, dst_scope):
    m, k = (T.min(T.max(tirx.Var(name, "int32"), 1), 64) for name in ("m", "k")) if symbolic else (17, 18)
    src = tirx.decl_buffer((64, 64), "bfloat16", name="src", scope=src_scope)
    dst = tirx.decl_buffer((64, 64), "bfloat16", name="dst", scope=dst_scope)
    after = _lower(
        src,
        dst,
        _region(src, [m, k]),
        _region(dst, [m, k]),
        layouts={src: make_ascend_nz_layout(src), dst: make_ascend_major_k_layout(dst)},
        l0_pitch=4 if explicit else None,
    )
    (copy,) = calls(after, "tl.ascend_load_cbuf_to_ca" if dst_scope.startswith("shared.l0a") else "tl.ascend_load_cbuf_to_cb")
    _equal(copy.args[4:8], [T.ceildiv(m, 16), T.ceildiv(k, 16), 4, 4 if explicit else T.ceildiv(m, 16)])


@pytest.mark.parametrize(
    "dtype,major_mn,transpose,leading,offset,geometry",
    [
        ("bfloat16", False, False, False, 4608, [2, 4, 2, 4, 4, 4, 0]),
        ("bfloat16", True, False, True, 5120, [2, 4, 2, 4, 4, 8, 1]),
        ("bfloat16", False, True, False, 5120, [2, 4, 2, 4, 4, 8, 1]),
        ("bfloat16", True, True, False, 4608, [2, 4, 2, 4, 4, 4, 0]),
        ("float32", True, False, False, 4608, [2, 8, 2, 8, 4, 8, 1]),
        ("float8_e4m3fn", True, False, False, 10240, [4, 2, 4, 2, 8, 8, 1]),
    ],
    ids=["ordinary", "v-leading-plane", "explicit-transpose", "transpose-cancels", "fp32", "fp8"],
)
def test_partial_l0_copy_uses_full_pitch_and_mapped_destination_origin(dtype, major_mn, transpose, leading, offset, geometry):
    rows = 128 if dtype == "float8_e4m3fn" else 64
    plane = [2, 3] if leading else []
    index = [1, 2] if leading else []
    src = tirx.decl_buffer((*plane, rows, 128), dtype, name="src", scope="shared.l1")
    dst = tirx.decl_buffer((*plane, *((128, rows) if transpose else (rows, 128))), dtype, name="dst", scope="shared.l0b")
    shape, origin = [rows // 2, 64], [rows // 2, 64]
    after = _lower(
        src,
        dst,
        _region(src, [1] * len(plane) + shape, index + origin),
        _region(dst, [1] * len(plane) + (shape[::-1] if transpose else shape), index + (origin[::-1] if transpose else origin)),
        layouts={src: make_ascend_major_k_layout(src), dst: (make_ascend_major_mn_layout if major_mn else make_ascend_major_k_layout)(dst)},
        transpose=transpose,
        l0_pitch=geometry[5],
    )
    (load,) = calls(after, "tl.ascend_load_cbuf_to_cb")
    base = 5 * rows * 128 if leading else 0
    _equal([load.args[0].args[2], load.args[1].args[2]], [base + offset, base])
    _equal(load.args[2:], geometry)


@pytest.mark.parametrize(
    "src_min,dst_min,extent,l0_pitch,diagnostic",
    [
        ([0, 0], [32, 0], [32, 32], None, "requires an explicit l0_pitch"),
        ([0, 0], [8, 0], [16, 32], 4, "destination row16 origin"),
        ([0, 0], [16, 8], [16, 32], 4, "destination C0 origin"),
        ([8, 0], [16, 0], [16, 32], 4, "source row16 origin"),
        ([0, 0], [48, 0], [32, 32], 4, "destination region exceeds"),
        ([48, 0], [16, 0], [32, 32], 4, "source region exceeds"),
        ([0, 0], [16, 0], [24, 32], 4, "source row16 extent"),
    ],
)
@pytest.mark.parametrize("normalize", [False, True], ids=["lower", "normalize-and-lower"])
def test_partial_l0_copy_rejects_misalignment_and_offset_overflow(src_min, dst_min, extent, l0_pitch, diagnostic, normalize):
    src = tirx.decl_buffer((64, 64), "bfloat16", name="src", scope="shared.l1")
    dst = tirx.decl_buffer((64, 64), "bfloat16", name="dst", scope="shared.l0a")
    with pytest.raises(ValueError, match=diagnostic):
        _lower(
            src,
            dst,
            _region(src, extent, src_min),
            _region(dst, extent, dst_min),
            layouts={src: make_ascend_major_k_layout(src), dst: make_ascend_major_k_layout(dst)},
            l0_pitch=l0_pitch,
            normalize=normalize,
        )


@pytest.mark.parametrize(
    "v_layout,oversized,full_m",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
    ids=["q-compact-m", "v-compact-n", "oversized", "full-m-partial-drain"],
)
def test_explicit_l0_pitch_controls_offsets_and_keeps_plane_capacity(v_layout, oversized, full_m):
    src = tirx.decl_buffer((2, 64, 64), "bfloat16", name="src", scope="shared.l1")
    a = tirx.decl_buffer((2, 64, 64), "bfloat16", name="a", scope="shared.l0a")
    b = tirx.decl_buffer((2, 64, 64), "bfloat16", name="b", scope="shared.l0b")
    c = tirx.decl_buffer((2, 64, 64), "float32", name="c", scope="shared.l0c")
    ub = tirx.decl_buffer((16, 64), "float32", name="ub", scope="shared")
    dst = b if v_layout else a
    m, n = (64, 24) if v_layout else (24, 64)
    if full_m:
        m = 64
    pitch = ((n if v_layout else m) + 15) // 16
    statements = []
    for part in range(2):
        origin = [1, part * 32, 0] if v_layout else [1, 0, part * 32]
        region = [1, 64 if oversized or full_m else 32, 32]
        statements.append(tirx.Evaluate(T.copy(_region(src, region, origin), _region(dst, region, origin), l0_pitch=pitch)))
    if not v_layout:
        statements.append(tirx.Evaluate(T.copy(_region(c, [1, 16, 64], [1, 0, 0]), ub, l0_pitch=pitch)))
    mod = kernel(
        tirx.SeqStmt(statements),
        buffers=[src, a, b, c, ub],
        annotations={
            "layout_map": {
                src: make_ascend_major_k_layout(src),
                a: make_ascend_major_k_layout(a),
                b: (make_ascend_major_mn_layout if v_layout else make_ascend_major_k_layout)(b),
                c: make_ascend_l0c_layout(c),
            },
        },
    )
    with tvm.target.Target("ascend"):
        if oversized:
            with pytest.raises(ValueError, match="l0_pitch"):
                transform.AscendLowerTileOp()(mod)
            return
        after = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(mod))
    loads = calls(after, "tl.ascend_load_cbuf_to_cb" if v_layout else "tl.ascend_load_cbuf_to_ca")
    _equal([load.args[7] for load in loads], [pitch, pitch])
    _equal([load.args[0].args[2] for load in loads], [4096, 4096 + 2 * pitch * 256])
    _equal([load.args[1].args[2] for load in loads], [4096, 4096])
    assert math.prod(int(x) for x in allocated_buffer(after, dst.name).shape) == 2 * 64 * 64
    if not v_layout:
        (drain,) = calls(after, "tl.ascend_copy_matrix_cc_to_ub")
        _equal([drain.args[6]], [pitch * 16])  # Only 16 rows are drained; l0_pitch describes the larger tile.


@pytest.mark.parametrize(
    "src_scope,dst_scope,pitch",
    [
        ("shared.l0c", "global", 4),
        ("shared.l0c.dyn", "global", 4),
        ("shared.l0c.dyn", "shared", 4),
        ("shared.l0c.dyn", "shared.dyn", 4),
        ("shared.l0c", "global", 1),
        ("shared.l0c", "global", 5),
        ("shared.l0c", "shared", 1),
        ("shared.l0c", "shared", 5),
    ],
)
def test_l0c_copy_explicit_pitch_covers_region_and_fits_capacity(src_scope, dst_scope, pitch):
    src = tirx.decl_buffer((64, 64), "float32", name="src", scope=src_scope)
    dst = tirx.decl_buffer((32, 64), "float32", name="dst", scope=dst_scope)

    def lower():
        return _lower(src, dst, _region(src, [32, 64]), layouts={src: make_ascend_l0c_layout(src)}, l0_pitch=pitch)

    if pitch != 4:
        with pytest.raises(ValueError, match="l0_pitch must cover the source region and fit capacity"):
            lower()
    else:
        (drain,) = calls(lower(), "tl.ascend_copy_matrix_cc_to_gm" if dst_scope == "global" else "tl.ascend_copy_matrix_cc_to_ub")
        _equal([drain.args[6]], [64])


def test_explicit_dynamic_l0_pitch_maps_each_iteration_independently():
    src = tirx.decl_buffer((64, 64), "bfloat16", name="src", scope="shared.l1")
    dst = tirx.decl_buffer((64, 64), "bfloat16", name="dst", scope="shared.l0a")
    i = tirx.Var("i", "int32")
    after = _lower(
        src,
        dst,
        _region(src, [32 + 16 * i, 32], [0, 32]),
        _region(dst, [32 + 16 * i, 32], [0, 32]),
        layouts={src: make_ascend_major_k_layout(src), dst: make_ascend_major_k_layout(dst)},
        l0_pitch=2 + i,
        wrap=lambda body: tirx.For(i, 0, 3, tirx.ForKind.SERIAL, body),
    )
    (load,) = calls(after, "tl.ascend_load_cbuf_to_ca")
    _equal([load.args[7], load.args[0].args[2]], [2 + i, 2 * (2 + i) * 256])


@pytest.mark.parametrize("l0_pitch,error", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_copy_l0_pitch_rejects_invalid_values(l0_pitch, error):
    src = tirx.decl_buffer((64, 64), "bfloat16", scope="shared.l1")
    dst = tirx.decl_buffer((64, 64), "bfloat16", scope="shared.l0a")
    with pytest.raises(error, match="l0_pitch"):
        T.copy(src, dst, l0_pitch=l0_pitch)


def test_copy_l0_pitch_is_only_supported_on_l0_paths():
    src = tirx.decl_buffer((64, 64), "bfloat16")
    dst = tirx.decl_buffer((64, 64), "bfloat16", scope="shared.l1")
    with pytest.raises(ValueError, match="l0_pitch is supported only"):
        T.copy(src, dst, l0_pitch=4)


def test_pad_value_is_set_before_the_padded_dma():
    @T.prim_func
    def before(src: T.Tensor((4, 30), "float32")):
        dst = T.alloc_shared((4, 32), "float32")
        T.copy(src, dst[:, :30], pad_value=0.0)

    target = tvm.target.Target("ascend")
    with target:
        after = transform.AscendLowerTileOp()(tvm.IRModule({"main": before.with_attr("target", target)}))
    (copy,) = calls(after, "tl.ascend_copy_gm_to_ubuf")
    _equal([copy.args[i] for i in (3, 4, 5, 6, 7, 9, 10)], [4, 120, 0, 2, 1, 120, 128])
    body = after["main"].body.block.body
    assert isinstance(body, tirx.SeqStmt)
    assert body.seq[0].value.op.name == "tl.ascend_set_copy_pad_value"
    assert float(body.seq[0].value.args[0]) == 0.0
    assert body.seq[1].value.same_as(copy)


@pytest.mark.parametrize("implicit", [False, True], ids=["explicit-transpose", "layout-transpose"])
@pytest.mark.parametrize(
    "dtype,mn,k,dst_k,error",
    [
        ("bfloat16", 24, 32, 32, None),
        ("float8_e4m3fn", 64, 64, 64, None),
        ("float8_e4m3fn", 64, 48, 48, "m_step to be divisible by 2"),
        ("float8_e4m3fn", 64, 16, 32, "m_step to be divisible by 2"),
        ("float32", 32, 24, 32, None),
        ("float32", 24, 32, 32, "k_step to be divisible by 2"),
        ("float32", 32, 24, 24, "only covers 3x2"),
    ],
)
def test_transposed_load_validates_physical_groups_and_destination_capacity(implicit, dtype, mn, k, dst_k, error):
    src = tirx.decl_buffer((64, 64), dtype, name="src", scope="shared.l1")
    dst = tirx.decl_buffer((dst_k, mn) if implicit else (mn, dst_k), dtype, name="dst", scope="shared.l0a")
    layouts = {src: make_ascend_nz_layout(src), dst: make_ascend_major_mn_layout(dst) if implicit else make_ascend_major_k_layout(dst)}

    def run():
        return _lower(src, dst, _region(src, [k, mn]), layouts=layouts, transpose=not implicit)

    if error:
        with pytest.raises(ValueError, match=error):
            run()
    else:
        (load,) = calls(run(), "tl.ascend_load_cbuf_to_ca")
        assert int(load.args[8]) == 1


@pytest.mark.parametrize("axis,diagnostic", [(0, "source row16 origin"), (1, "source C0 origin")])
@pytest.mark.parametrize("misaligned", [False, True])
def test_alignment_checks_only_nonempty_iterations_but_preserves_the_guard(axis, diagnostic, misaligned):
    i = tirx.Var("i", "int32")
    start = T.min(i * 16, 40)
    extent = T.min(16, 40 - start)
    src = tirx.decl_buffer((64, 64), "bfloat16", name="src", scope="shared.l1")
    dst = tirx.decl_buffer((16, 16), "bfloat16", name="dst", scope="shared.l0a")
    mins, extents = [0, 0], [16, 16]
    mins[axis], extents[axis] = start + (8 if misaligned else 0), extent

    def run():
        return _lower(
            src,
            dst,
            _region(src, extents, mins),
            transpose=True,
            layouts={src: make_ascend_nz_layout(src), dst: make_ascend_major_k_layout(dst)},
            wrap=lambda body: tirx.For(i, 0, 4, tirx.ForKind.SERIAL, body),
        )

    if misaligned:
        with pytest.raises(ValueError, match=diagnostic):
            run()
    else:
        after = run()
        (guard,) = nodes(after, tirx.IfThenElse)
        assert calls(guard.then_case, "tl.ascend_load_cbuf_to_ca")
        for iteration in range(4):
            condition = tirx.stmt_functor.substitute(guard.condition, {i: iteration})
            assert bool(tvm.arith.Analyzer().simplify(condition)) == (iteration < 3)


def test_simt_copy_is_lowered_per_thread_and_does_not_change_later_dma():
    src = tirx.decl_buffer((64,), "float32", name="src")
    dst = tirx.decl_buffer((64,), "float32", name="dst", scope="shared.dyn")
    after = _lower(src, dst, wrap=_wrap_simt_copy)
    (vf,) = [block for block in nodes(after, tirx.SBlock) if block.name_hint == "SIMT_VF"]
    assert not calls(vf, "tl.ascend_copy_gm_to_ubuf")
    assert any(load.buffer.data.same_as(src.data) for load in nodes(vf, tirx.BufferLoad))
    assert any(store.buffer.data.same_as(dst.data) for store in nodes(vf, tirx.BufferStore))
    assert len(calls(after, "tl.ascend_copy_gm_to_ubuf")) == 1


@pytest.mark.parametrize(
    "leading,index,scope,transposed,dtype,pack",
    [
        pytest.param((), (), "shared.l0a", False, "uint16", 1, id="compact-a"),
        pytest.param((3,), (1,), "shared.l0b", False, "uint16", 1, id="leading-b"),
        pytest.param((2, 3), (1, 2), "shared.l0a", False, "uint8", 2, id="two-leading-byte-scales"),
        pytest.param((2, 3), (1, 2), "shared.l0b", True, "uint16", 1, id="two-leading-transposed-b"),
        pytest.param((), (), "shared.l0a", True, "uint8", 2, id="transposed-a-byte-scales"),
    ],
)
def test_sf_copy_uses_bound_data_address_and_compact_pitch(leading, index, scope, transposed, dtype, pack):
    # No GEMM and no multi-buffer metadata: every leading dimension is ordinary.
    data = tirx.decl_buffer((*leading, *((128, 64) if transposed else (64, 128))), "float8_e4m3fn", name="data", scope=scope)
    sf = tirx.decl_buffer((*leading, 64, 2 * pack), dtype, name="sf", scope=scope + ".sf")
    src = tirx.decl_buffer((64, 4 * pack), dtype, name="source", scope="shared.l1")
    after = _lower(
        src,
        sf,
        _region(src, [32, pack], [16, pack]),
        _region(sf, [*([1] * len(leading)), 32, pack], [*index, 0, 0]),
        layouts={src: make_ascend_sf_layout(src), data: (make_ascend_major_mn_layout if transposed else make_ascend_major_k_layout)(data)},
        bindings={sf.data: data.data},
    )
    (load,) = calls(after, "tl.ascend_load_ca_sf" if scope.endswith("a") else "tl.ascend_load_cb_sf")
    tile = 0
    for size, position in zip(leading, index):
        tile = tile * size + position
    assert load.args[0].args[1].same_as(allocated_buffer(after, "data").data)
    _equal([load.args[0].args[2]], [tile * 64 * 128])
    _equal(load.args[2:], [1, 1, 2, 1, 4, 1])


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("row-origin", "source origin"),
        ("pair-origin", "source origin"),
        ("dst-origin", "zero-origin"),
        ("capacity", "bound data allocation"),
        ("compact-region", "compact destination region"),
        ("short-source", "compact destination region"),
    ],
)
def test_sf_copy_rejects_unrepresentable_physical_regions(case, diagnostic):
    src = tirx.decl_buffer((32, 8), "uint8", name="src", scope="shared.l1")
    data = tirx.decl_buffer((32, 128), "float8_e4m3fn", name="data", scope="shared.l0a")
    sf = tirx.decl_buffer((32, 8), "uint8", name="sf", scope="shared.l0a.sf")
    src_extents = [16, 8 if case == "capacity" else 2 if case == "short-source" else 4]
    dst_extents = [16, 8 if case == "capacity" else 2 if case == "compact-region" else 4]
    with pytest.raises(tvm.error.InternalError, match=diagnostic):
        _lower(
            src,
            sf,
            _region(src, src_extents, [1 if case == "row-origin" else 0, 1 if case == "pair-origin" else 0]),
            _region(sf, dst_extents, [1 if case == "dst-origin" else 0, 0]),
            layouts={src: make_ascend_sf_layout(src), data: make_ascend_major_k_layout(data)},
            bindings={sf.data: data.data},
        )


@pytest.mark.parametrize(
    "axis,lower_bound,upper_bound,valid",
    [
        pytest.param("mn", 0, 32, True, id="bounded-mn"),
        pytest.param("mn", 0, 64, False, id="unknown-mn"),
        pytest.param("mn", 33, 64, False, id="overflow-mn"),
        pytest.param("mn", 33, 32, True, id="unreachable-mn"),
        pytest.param("k", 0, 2, True, id="bounded-k"),
        pytest.param("k", 0, 8, False, id="unknown-k"),
        pytest.param("k", 3, 8, False, id="overflow-k"),
        pytest.param("k", 3, 2, True, id="unreachable-k"),
    ],
)
def test_dynamic_sf_copy_requires_proven_data_capacity(axis, lower_bound, upper_bound, valid):
    n = tirx.Var("n", "int32")
    src = tirx.decl_buffer((64, 8), "uint16", name="src", scope="shared.l1")
    sf = tirx.decl_buffer((64, 8), "uint16", name="sf", scope="shared.l0a.sf")
    data = tirx.decl_buffer((32, 128), "float8_e4m3fn", name="data", scope="shared.l0a")
    extents = [n, 1] if axis == "mn" else [16, n]

    def lower():
        return _lower(
            src,
            sf,
            _region(src, extents),
            _region(sf, extents),
            layouts={src: make_ascend_sf_layout(src), data: make_ascend_major_k_layout(data)},
            bindings={sf.data: data.data},
            wrap=lambda body: tirx.IfThenElse(tirx.And(n >= lower_bound, n <= upper_bound), body, None),
        )

    if not valid:
        with pytest.raises(tvm.error.InternalError, match="must fit its bound data allocation"):
            lower()
        return
    (load,) = calls(lower(), "tl.ascend_load_ca_sf")
    if lower_bound <= upper_bound:
        _equal(load.args[4:6], [tirx.floordiv(n + 15, 16), 1] if axis == "mn" else [1, n])


@pytest.mark.parametrize("major_mn,pitch,offset", [(False, 4, 8704), (True, 8, 12288)], ids=["qk", "pv"])
def test_address_backed_l0_view_remaps_partial_copy_origin(major_mn, pitch, offset):
    """A view has no alloc_buffer entry, but its DMA origin still uses NZ."""
    import re
    import tilelang

    @T.prim_func
    def main():
        with T.Kernel(1):
            src = T.alloc_l1((32, 128), "bfloat16")
            storage = T.alloc_l0b((16384,), "bfloat16")
            dst = T.make_tensor_from_addr(
                T.access_ptr(storage[0], "rw", extent=16384), (2, 64, 128), "bfloat16", storage_scope="shared.l0b"
            )
            T.annotate_layout(
                {
                    src: make_ascend_major_k_layout(src),
                    dst: make_ascend_major_mn_layout(dst) if major_mn else make_ascend_major_k_layout(dst),
                }
            )
            with T.Cube():
                T.copy(src, dst[1, 32:, :], l0_pitch=pitch)

    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        lowered = tilelang.lower(main, target="ascend")
    source = lowered.kernel_source
    instruction = "asc_copy_l12l0b_transpose" if major_mn else "asc_copy_l12l0b"
    assert re.search(rf"{instruction}\(.*dst \+ {offset}\)", source), source
    # The remapped data variable must still be defined by the pointer binding.
    assert re.search(r"__cb__ bfloat16_t \*dst =", source), source


@pytest.mark.parametrize(
    "storage_dtype,view_dtype,view_cols",
    [("float32", "bfloat16", 256), ("bfloat16", "float32", 64), ("float32", "float32", 64)],
    ids=["narrow", "widen", "same-width-reshape"],
)
@pytest.mark.parametrize("prefix", [0, 64])
@pytest.mark.parametrize("row,col", [(0, 0), (1, 16)])
@pytest.mark.parametrize("annotate_view", [False, True], ids=["ordinary-view", "explicit-view"])
def test_dma_reinterpreted_view_prefix_uses_pointer_element_units(storage_dtype, view_dtype, view_cols, prefix, row, col, annotate_view):
    """Both DMA directions must agree with the view's byte address."""
    import tilelang

    storage_bytes = tvm.DataType(storage_dtype).bits // 8
    view_bytes = tvm.DataType(view_dtype).bits // 8
    view_rows = 512 * storage_bytes // (view_cols * view_bytes)

    @T.prim_func
    def main(A: T.Tensor((2, 32), view_dtype), O: T.Tensor((2, 32), view_dtype)):
        with T.Kernel(1):
            storage = T.alloc_shared((4, 128), storage_dtype)
            view = T.view(storage, shape=(view_rows, view_cols), dtype=view_dtype)
            T.annotate_layout({storage: tilelang.layout.Layout((4, 128), lambda r, c: r * 128 + c + prefix)})
            if annotate_view:
                T.annotate_layout(
                    {
                        view: tilelang.layout.Layout(
                            (view_rows, view_cols), lambda r, c: r * view_cols + c + prefix * storage_bytes // view_bytes
                        )
                    }
                )
            with T.Vector():
                T.copy(A, view[row : row + 2, col : col + 32])
                T.copy(view[row : row + 2, col : col + 32], O)

    captured = []

    @tvm.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AscendLowerTileOp":
                captured.append(mod)

    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}, instruments=[Capture()]):
        tilelang.lower(main, target="ascend")

    assert len(captured) == 1
    lowered = tl_transform.LowerAccessPtr()(captured[0])
    (load,) = calls(lowered, "tl.ascend_copy_gm_to_ubuf")
    (store,) = calls(lowered, "tl.ascend_copy_ubuf_to_gm")
    # Only the view's own annotation selects the prefix. The owner's layout
    # changes its allocation size, but never the view's addressing.
    expected_bytes = (prefix * storage_bytes if annotate_view else 0) + (row * view_cols + col) * view_bytes
    for ptr in (load.args[0], store.args[1]):
        assert ptr.op.name == "tirx.tvm_access_ptr"
        assert ptr.args[0].dtype == view_dtype
        _equal([ptr.args[2] * view_bytes], [expected_bytes])


@pytest.mark.parametrize("normalize", [False, True])
def test_sf_tail_source_fits_its_fractal_allocation(normalize):
    src = tirx.decl_buffer((24, 4), "uint8", name="src", scope="shared.l1")
    data = tirx.decl_buffer((32, 128), "float8_e4m3fn", name="data", scope="shared.l0a")
    sf = tirx.decl_buffer((24, 4), "uint8", name="sf", scope="shared.l0a.sf")
    after = _lower(
        src,
        sf,
        layouts={src: make_ascend_sf_layout(src), data: make_ascend_major_k_layout(data)},
        bindings={sf.data: data.data},
        normalize=normalize,
    )
    (load,) = calls(after, "tl.ascend_load_ca_sf")
    _equal(load.args[4:8], [2, 2, 2, 2])
