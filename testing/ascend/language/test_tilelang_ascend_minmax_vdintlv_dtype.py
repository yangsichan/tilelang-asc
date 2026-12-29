import pytest
import torch

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def _min_max_kernel(dtype, vectorized):
    n = 64

    if vectorized:
        @T.prim_func
        def kernel(
            A: T.Tensor((n,), dtype),
            B: T.Tensor((n,), dtype),
            O: T.Tensor((2 * n,), dtype),
        ):
            with T.Kernel(1):
                a = T.alloc_shared((n,), dtype)
                b = T.alloc_shared((n,), dtype)
                o = T.alloc_shared((2 * n,), dtype)
                T.copy(A, a)
                T.copy(B, b)
                with T.SimtVF(threads=32):
                    lane = T.get_thread_binding()
                    for i in T.vectorized(2):
                        index = 2 * lane + i
                        o[index] = T.min(a[index], b[index])
                        o[n + index] = T.max(a[index], b[index])
                T.copy(o, O)
        return kernel

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        B: T.Tensor((n,), dtype),
        O: T.Tensor((2 * n,), dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((n,), dtype)
            b = T.alloc_shared((n,), dtype)
            o = T.alloc_shared((2 * n,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            with T.SimtVF(threads=n):
                lane = T.get_thread_binding()
                o[lane] = T.min(a[lane], b[lane])
                o[n + lane] = T.max(a[lane], b[lane])
            T.copy(o, O)
    return kernel


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "dtype,torch_dtype",
    [
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("float32", torch.float32),
        ("float8_e4m3fn", torch.float8_e4m3fn),
        ("float8_e5m2", torch.float8_e5m2),
    ],
)
@pytest.mark.parametrize("vectorized", [False, True], ids=["scalar", "vec2"])
def test_simtvf_min_max_dtype(dtype, torch_dtype, vectorized):
    n = 64
    kernel = tilelang.compile(_min_max_kernel(dtype, vectorized), target="ascend")
    a = torch.tensor([(i % 16) - 8 for i in range(n)], dtype=torch.float32).to(torch_dtype)
    b = torch.tensor([((i * 3) % 16) - 8 for i in range(n)], dtype=torch.float32).to(torch_dtype)
    out = torch.empty(2 * n, dtype=torch_dtype, device="npu")
    kernel(a.npu(), b.npu(), out)
    torch.npu.synchronize()

    got = out.cpu().float()
    expected = torch.cat((torch.minimum(a.float(), b.float()), torch.maximum(a.float(), b.float())))
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["uint64", "int64", "float32"])
def test_simdvf_vdintlv_dtype(dtype):
    bits = 64 if dtype in ("uint64", "int64") else 32
    lanes = 2048 // bits

    @T.prim_func
    def kernel(
        A: T.Tensor((lanes,), dtype),
        B: T.Tensor((lanes,), dtype),
        O: T.Tensor((2 * lanes,), dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((lanes,), dtype)
            b = T.alloc_shared((lanes,), dtype)
            o = T.alloc_shared((2 * lanes,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF():
                x = T.simd.vld(a[0])
                y = T.simd.vld(b[0])
                even, odd = T.simd.vdintlv(x, y)
                T.simd.vsts(o[0], even)
                T.simd.vsts(o[lanes], odd)
            T.copy(o, O)

    if dtype == "uint64":
        base = torch.arange(lanes, dtype=torch.int64)
        a = base.to(torch.uint64)
        b = (base + 1000).to(torch.uint64)
    elif dtype == "int64":
        a = torch.arange(lanes, dtype=torch.int64) - 16
        b = torch.arange(lanes, dtype=torch.int64) + 1000
    else:
        a = torch.arange(lanes, dtype=torch.float32)
        b = torch.arange(lanes, dtype=torch.float32) + 1000

    out = torch.empty(2 * lanes, dtype=a.dtype, device="npu")
    tilelang.compile(kernel, target="ascend")(a.npu(), b.npu(), out)
    torch.npu.synchronize()

    joined = torch.cat((a, b))
    expected = torch.cat((joined[::2], joined[1::2]))
    got = out.cpu()
    if dtype == "float32":
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    else:
        assert torch.equal(got.to(torch.int64), expected.to(torch.int64))
