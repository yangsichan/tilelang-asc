"""SIMD lane ordering and broadcasts."""

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.ascend.language as T
from tilelang.contrib import bisheng


def vdupv_e8m0_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((256,), "uint8"), O: T.Tensor((2, 256), "uint8")):
        with T.Kernel(1):
            src = T.alloc_shared((256,), "uint8")
            dst = T.alloc_shared((2, 256), "uint8")
            T.copy(A, src)
            with T.SimdVF():
                # Keep the E8M0 bit patterns intact across the PyTorch boundary.
                x = T.reinterpret(T.simd.vld(src[0]), "float8_e8m0fnux256")
                mask = T.simd.pset(8, "PAT_VL32")
                low = T.simd.vdupv(x, mask, pos="POS_LOWEST")
                high = T.simd.vdupv(x, mask, pos="POS_HIGHEST")
                T.simd.vsts(dst[0, 0], T.reinterpret(low, "uint8x256"))
                T.simd.vsts(dst[1, 0], T.reinterpret(high, "uint8x256"))
            T.copy(dst, O)

    return kernel


@tilelang.testing.requires_ascend(support_required="compile-only")
def test_vdupv_e8m0_compiles():
    # Only device compilation instantiates the POS_HIGHEST path in simd_inst.h.
    try:
        bisheng.find_bisheng_path()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    tilelang.lower(vdupv_e8m0_kernel(), target="ascend", enable_device_compile=True)


@tilelang.testing.requires_ascend
def test_vdupv_e8m0_masked_broadcast():
    # The mask limits destination writes. POS_HIGHEST still reads lane 255.
    values = torch.full((256,), 127, dtype=torch.uint8)
    values[0], values[-1] = 126, 129
    expected = torch.zeros((2, 256), dtype=torch.uint8)
    expected[0, :32] = values[0]
    expected[1, :32] = values[-1]
    result = tilelang.compile(vdupv_e8m0_kernel(), target="ascend", out_idx=-1)(values.npu())
    assert torch.equal(result.cpu(), expected)


@tilelang.testing.requires_ascend
def test_interleave_and_deinterleave():
    @T.prim_func
    def kernel(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), O: T.Tensor((4, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            out = T.alloc_shared((4, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF():
                x = T.simd.vld(a[0])
                y = T.simd.vld(b[0])
                low, high = T.simd.vintlv(x, y)
                even, odd = T.simd.vdintlv(x, y)
                T.simd.vsts(out[0, 0], low)
                T.simd.vsts(out[1, 0], high)
                T.simd.vsts(out[2, 0], even)
                T.simd.vsts(out[3, 0], odd)
            T.copy(out, O)

    a = torch.arange(64, dtype=torch.float32)
    b = a + 128
    interleaved = torch.stack((a, b), dim=1).flatten().reshape(2, 64)
    joined = torch.cat((a, b))
    expected = torch.cat((interleaved, torch.stack((joined[::2], joined[1::2]))))
    result = tilelang.compile(kernel, target="ascend", out_idx=-1)(a.npu(), b.npu())
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32", "bfloat16"])
def test_dual_source_store_lane_order(dtype):
    torch_dtype = getattr(torch, dtype)
    lanes = 256 // torch.tensor([], dtype=torch_dtype).element_size()

    @T.prim_func
    def kernel(A: T.Tensor((2, lanes), dtype), O: T.Tensor((2 * lanes,), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((2, lanes), dtype)
            dst = T.alloc_shared((2 * lanes,), dtype)
            T.copy(A, src)
            with T.SimdVF():
                first = T.simd.vld(src[0, 0])
                second = T.simd.vld(src[1, 0])
                T.simd.vst2(dst[0], first, second)
            T.copy(dst, O)

    values = (torch.arange(lanes * 2).reshape(2, lanes) % 251).to(torch_dtype)
    result = tilelang.compile(kernel, out_idx=-1)(values.npu())
    assert torch.equal(result.cpu(), values.T.contiguous().flatten())
