"""Numerical checks for strided DMA and packed sub-byte storage."""

import re

import pytest
import torch
import tilelang
import tilelang.testing
from tilelang import tvm
from tilelang.ascend import language as T


def test_ub_to_ub_copy_roundtrip():
    @T.prim_func
    def copy(src: T.Tensor((128, 128), "float16"), dst: T.Tensor((128, 128), "float16")):
        with T.Kernel(1):
            ub_src = T.alloc_shared((128, 128), "float16")
            ub_dst = T.alloc_shared((128, 128), "float16")
            T.copy(src, ub_src)
            T.copy(ub_src, ub_dst)
            T.copy(ub_dst, dst)

    kernel = tilelang.compile(copy, out_idx=-1, target="ascend")
    source = kernel.get_kernel_source()
    assert source.count("asc_copy_ub2ub(") == 1, source
    load = source.index("asc_copy_gm2ub_align(")
    move = source.index("asc_copy_ub2ub(")
    store = source.index("asc_copy_ub2gm_align(")
    for begin, end, pipes in ((load, move, "PIPE_MTE2, PIPE_V"), (move, store, "PIPE_V, PIPE_MTE3")):
        events = re.findall(rf"asc_sync_(notify|wait)\({pipes}, static_cast<event_t>\((.*?)\)\);", source[begin:end])
        assert [op for op, _ in events] == ["notify", "wait"], source
        assert events[0][1] == events[1][1], source
    bits = torch.arange(128 * 128, dtype=torch.int16).reshape(128, 128)
    for offset in (0, 0x3000, 0, 0x3000):
        src = bits + offset
        actual = kernel(src.view(torch.float16).npu())
        torch.testing.assert_close(actual.cpu().view(torch.int16), src, rtol=0, atol=0)


@pytest.mark.parametrize("disable_reuse", [False, True], ids=["reuse", "no-reuse"])
@pytest.mark.parametrize("vector", [False, True], ids=["chain", "vector"])
def test_ub_to_ub_vector_dependencies(vector, disable_reuse):
    @T.prim_func
    def main(src: T.Tensor((64,), "float32"), dst: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            c = T.alloc_shared((64,), "float32")
            d = T.alloc_shared((64,), "float32")
            T.copy(src, a)
            if vector:
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    T.simd.vsts(b[0], T.simd.vadds(T.simd.vld(a[0]), 1.0, mask), mask)
            else:
                T.copy(a, b)
            T.copy(b, c)
            if vector:
                with T.SimdVF():
                    mask2 = T.simd.pset(32)
                    T.simd.vsts(d[0], T.simd.vadds(T.simd.vld(c[0]), 2.0, mask2), mask2)
            else:
                T.copy(c, d)
            T.copy(d, dst)

    kernel = tilelang.compile(main, out_idx=-1, target="ascend", pass_configs={"tl.disable_shared_memory_reuse": disable_reuse})
    source = kernel.get_kernel_source()
    assert source.count("asc_copy_ub2ub(") == (1 if vector else 3), source
    for run in range(8):
        src = torch.arange(64, dtype=torch.float32) + run * 128
        actual = kernel(src.npu())
        torch.testing.assert_close(actual.cpu(), src + (3 if vector else 0), rtol=0, atol=0)


@pytest.mark.parametrize("disable_reuse", [False, True], ids=["reuse", "no-reuse"])
def test_ub_to_ub_loop_reuse(disable_reuse):
    @T.prim_func
    def main(src: T.Tensor((8, 128), "float16"), dst: T.Tensor((8, 128), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((1, 128), "float16")
            b = T.alloc_shared((1, 128), "float16")
            for i in T.serial(8):
                T.copy(src[i : i + 1, :], a)
                T.copy(a, b)
                T.copy(b, dst[i : i + 1, :])

    kernel = tilelang.compile(main, out_idx=-1, target="ascend", pass_configs={"tl.disable_shared_memory_reuse": disable_reuse})
    source = kernel.get_kernel_source()
    assert "asc_copy_ub2ub(" in source, source
    for run in range(8):
        bits = torch.arange(1024, dtype=torch.int16).reshape(8, 128) + 0x3000 + run * 1024
        actual = kernel(bits.view(torch.float16).npu())
        torch.testing.assert_close(actual.cpu().view(torch.int16), bits, rtol=0, atol=0)


@pytest.mark.parametrize(
    "src_width,dst_width,src_col,dst_col",
    [(64, 48, 16, 0), (48, 64, 0, 16), (64, 80, 16, 16)],
    ids=["src-gap", "dst-gap", "both-gaps"],
)
def test_ub_to_ub_strided_roundtrip(src_width, dst_width, src_col, dst_col):
    _check_ub_to_ub_region("float16", (6, src_width), (6, dst_width), (1, src_col), (2, dst_col), (4, 48))


_UB_COPY_DTYPES = [
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "bfloat16",
    "float32",
    "float64",
    "float8_e4m3fn",
    "float8_e8m0fnu",
    "float4_e2m1fn",
]


@pytest.mark.parametrize("dtype", _UB_COPY_DTYPES)
def test_ub_to_ub_dtype_roundtrip(dtype):
    _check_ub_to_ub_region(dtype, (4, 192), (4, 256), (0, 64), (0, 64), (4, 128))


@pytest.mark.parametrize("dtype", ["float16", *_UB_COPY_DTYPES])
@pytest.mark.parametrize(
    "rows,blocks,src_gap,dst_gap",
    [(1, 1, 0, 0), (8, 8, 0, 0), (3, 2, 2, 0), (7, 3, 0, 3), (5, 4, 3, 5)],
    ids=["one-block", "contiguous", "src-gap", "dst-gap", "both-gaps"],
)
def test_ub_to_ub_region_roundtrip(dtype, rows, blocks, src_gap, dst_gap):
    # Express geometry in 32-byte blocks so every dtype moves the same bytes.
    block = 256 // tvm.DataType(dtype).bits
    src_shape = (rows + 3, (blocks + src_gap) * block)
    dst_shape = (rows + 3, (blocks + dst_gap) * block)
    src_start = (1, block if src_gap else 0)
    dst_start = (2, 2 * block if dst_gap else 0)
    _check_ub_to_ub_region(dtype, src_shape, dst_shape, src_start, dst_start, (rows, blocks * block))


def _check_ub_to_ub_region(dtype, src_shape, dst_shape, src_start, dst_start, extent):
    packed = dtype == "float4_e2m1fn"
    torch_name = "float4_e2m1fn_x2" if packed else dtype
    if not hasattr(torch, torch_name):
        pytest.skip(f"PyTorch {torch_name} dtype is unavailable")
    torch_dtype = getattr(torch, torch_name)
    sr, sc = src_start
    dr, dc = dst_start
    rows, cols = extent

    @T.prim_func
    def copy(src: T.Tensor(src_shape, dtype), initial: T.Tensor(dst_shape, dtype), dst: T.Tensor(dst_shape, dtype)):
        with T.Kernel(1):
            ub_src = T.alloc_shared(src_shape, dtype)
            ub_dst = T.alloc_shared(dst_shape, dtype)
            T.copy(src, ub_src)
            T.copy(initial, ub_dst)
            T.copy(ub_src[sr : sr + rows, sc : sc + cols], ub_dst[dr : dr + rows, dc : dc + cols])
            T.copy(ub_dst, dst)

    kernel = tilelang.compile(copy, out_idx=-1, target="ascend")
    source = kernel.get_kernel_source()
    assert source.count("asc_copy_ub2ub(") == 1, source

    # Compare raw storage, including NaN payloads and both nibbles of packed FP4.
    bits = 4 if packed else 8 * torch.empty((), dtype=torch_dtype).element_size()
    src_bytes, dst_bytes, left, right, width = [n * bits // 8 for n in (src_shape[1], dst_shape[1], sc, dc, cols)]
    rng = torch.Generator().manual_seed(123)
    data = torch.randint(0, 256, (src_shape[0], src_bytes), dtype=torch.uint8, generator=rng)
    if dtype in ("float16", "bfloat16", "float32", "float64"):
        special = torch.tensor([-0.0, float("inf"), -float("inf"), float("nan")], dtype=torch_dtype).view(torch.uint8)
        data[sr, left : left + special.numel()] = special
    elif bits <= 8:
        data[sr, left : left + 8] = torch.tensor([0, 1, 0x7F, 0x80, 0xFF, 0xF0, 0x0F, 0xA5], dtype=torch.uint8)

    for mask in (0, 0xFF, 0, 0xFF):
        src = data ^ mask
        initial = torch.full((dst_shape[0], dst_bytes), 0xA5 ^ mask, dtype=torch.uint8)
        expected = initial.clone()
        expected[dr : dr + rows, right : right + width] = src[sr : sr + rows, left : left + width]
        actual = kernel(src.npu().view(torch_dtype), initial.npu().view(torch_dtype))
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected, rtol=0, atol=0)


def test_ub_to_ub_possibly_empty_prefix():
    @T.prim_func
    def copy(src: T.Tensor((8, 128), "float16"), initial: T.Tensor((8, 128), "float16"), dst: T.Tensor((8, 128), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((8, 128), "float16")
            b = T.alloc_shared((8, 128), "float16")
            T.copy(src, a)
            T.copy(initial, b)
            for i in T.serial(8):
                T.copy(a[i, : i * 16], b[i, : i * 16])
            T.copy(b, dst)

    kernel = tilelang.compile(copy, out_idx=-1, target="ascend")
    assert "asc_copy_ub2ub(" in kernel.get_kernel_source()
    src = torch.arange(1024, dtype=torch.float16).reshape(8, 128)
    initial = torch.full_like(src, -1)
    expected = initial.clone()
    for i in range(8):
        expected[i, : i * 16] = src[i, : i * 16]
    torch.testing.assert_close(kernel(src.npu(), initial.npu()).cpu(), expected, rtol=0, atol=0)


def test_ub_to_ub_coalesced_roundtrip():
    @T.prim_func
    def copy(src: T.Tensor((2, 3, 64), "float16"), initial: T.Tensor((2, 3, 80), "float16"), dst: T.Tensor((2, 3, 80), "float16")):
        with T.Kernel(1):
            ub_src = T.alloc_shared((2, 3, 64), "float16")
            ub_dst = T.alloc_shared((2, 3, 80), "float16")
            T.copy(src, ub_src)
            T.copy(initial, ub_dst)
            T.copy(ub_src[:, :, 16:64], ub_dst[:, :, 16:64])
            T.copy(ub_dst, dst)

    kernel = tilelang.compile(copy, out_idx=-1, target="ascend")
    source = kernel.get_kernel_source()
    assert source.count("asc_copy_ub2ub(") == 1, source
    bits = torch.arange(2 * 3 * 64, dtype=torch.int16).reshape(2, 3, 64) + 0x3000
    for offset in (0, 0x1000, 0, 0x1000):
        data = bits + offset
        initial = torch.full((2, 3, 80), 0x5000 + offset, dtype=torch.int16)
        expected = initial.clone()
        expected[:, :, 16:64] = data[:, :, 16:64]
        actual = kernel(data.view(torch.float16).npu(), initial.view(torch.float16).npu())
        torch.testing.assert_close(actual.cpu().view(torch.int16), expected, rtol=0, atol=0)


@pytest.mark.parametrize("src_width,ub_width,cols", [(4, 64, 4), (8, 16, 4), (64, 1, 1)])
def test_strided_dma_roundtrip(src_width, ub_width, cols):
    @T.prim_func
    def copy(src: T.Tensor((4, src_width), "int32"), dst: T.Tensor((4, cols), "int32")):
        with T.Kernel(1):
            ub = T.alloc_shared((4, ub_width), "int32")
            T.copy(src[:, :cols], ub[:, :cols])
            T.copy(ub[:, :cols], dst)

    kernel = tilelang.compile(copy, out_idx=-1, target="ascend")
    src = torch.arange(4 * src_width, dtype=torch.int32, device="npu").reshape(4, src_width)
    torch.testing.assert_close(kernel(src), src[:, :cols])


@pytest.mark.parametrize("rows", [0, 1, 4])
def test_dynamic_rows_with_fixed_middle_axis(rows):
    @T.prim_func
    def copy(src: T.Tensor((4, 2, 32), "float32"), dst: T.Tensor((4, 32), "float32"), n: T.int32):
        with T.Kernel(1):
            ub = T.alloc_shared((4, 32), "float32")
            if n > 0:
                T.copy(src[:n, 0, :], ub[:n, :])
                T.copy(ub[:n, :], dst[:n, :])

    kernel = tilelang.compile(copy, target="ascend")
    src = torch.arange(256, dtype=torch.float32, device="npu").reshape(4, 2, 32)
    dst = torch.full((4, 32), -1.0, device="npu")
    kernel(src, dst, rows)
    expected = torch.full_like(dst, -1.0)
    expected[:rows] = src[:rows, 0, :]
    torch.testing.assert_close(dst, expected)


def l0c_to_strided_gm_copy():
    ldd = T.dynamic("ldd", dtype="int64")
    m, n, k = 16, 16, 64

    @T.prim_func
    def kernel(
        a: T.Tensor((m, k), "bfloat16"),
        b: T.Tensor((n, k), "bfloat16"),
        out: T.StridedTensor((m, n), (ldd, 1), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, k), "bfloat16")
            b_l1 = T.alloc_l1((n, k), "bfloat16")
            acc = T.alloc_l0c((m, n), "float32")
            T.copy(a, a_l1)
            T.copy(b, b_l1)
            T.gemm(
                a_l1,
                b_l1,
                acc,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=3,
            )
            T.copy(acc, out[0, 0], unit_flag_ctrl=3)

    return kernel


def test_l0c_to_strided_gm_uses_runtime_row_stride():
    kernel = tilelang.compile(l0c_to_strided_gm_copy(), target="ascend")
    device = torch.device("npu")
    a = torch.randn((16, 64), dtype=torch.bfloat16, device=device)
    b = torch.randn((16, 64), dtype=torch.bfloat16, device=device)
    storage = torch.empty((16, 32), dtype=torch.float32, device=device)
    out = storage[:, :16]
    kernel(a, b, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float() @ b.float().T)


FP4_N = 64


def fp4_copy():
    @T.prim_func
    def kernel(
        src: T.Tensor((FP4_N,), T.float4_e2m1fn),
        dst: T.Tensor((FP4_N,), T.float4_e2m1fn),
    ):
        with T.Kernel(1) as _:
            buf = T.alloc_shared((FP4_N,), T.float4_e2m1fn)
            T.copy(src, buf)
            T.copy(buf, dst)

    return kernel


@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="PyTorch float4_e2m1fn_x2 dtype is unavailable",
)
def test_gm2ub2gm_fp4_copy():
    kernel = tilelang.compile(
        fp4_copy(),
        out_idx=-1,
        target="ascend",
    )

    device = torch.device("npu")
    nbytes = FP4_N // 2
    src_bytes = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="cpu").to(device)
    src_fp4 = src_bytes.view(torch.float4_e2m1fn_x2)
    out = kernel(src_fp4)
    torch.npu.synchronize()

    assert out.shape == (nbytes,)
    assert out.dtype == torch.float4_e2m1fn_x2
    out_bytes = out.view(torch.uint8)
    torch.testing.assert_close(out_bytes.cpu(), src_bytes.cpu())


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("reuse_pad_register", [False, True], ids=["pad-value", "data-select"])
def test_gm_to_ub_pad_value(reuse_pad_register):
    @T.prim_func
    def copy(A: T.Tensor((2, 30), "float32"), O: T.Tensor((2, 32), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((2, 32), "float32")
            if reuse_pad_register:
                T.ascend_set_copy_pad_value(-1.0, dtype="float32")
                T.copy(A, ub[:, :30], data_select=True)
            else:
                T.copy(A, ub[:, :30], pad_value=-1.0)
            T.copy(ub, O)

    a = torch.arange(60, dtype=torch.float32).reshape(2, 30)
    result = tilelang.compile(copy, target="ascend", out_idx=-1)(a.npu())
    expected = torch.full((2, 32), -1.0)
    expected[:, :30] = a
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
