"""A minimal scalar broadcast (T.simd.vdup) for FP8 versus int8.

T.fill lowers to a scalar broadcast (vdup) followed by a vector store (vsts).
This file drives the broadcast directly so the two 8-bit element types can be
compared in isolation. An 8-bit element fills one 2048-bit vector register with
256 lanes, so int8 and fp8 share the lane count and the store shape; only the
register type differs.

int8 broadcasts its own value type (``vdup<int8_t>``). fp8 broadcasts its raw
storage byte through a uint8 register (``vdup<uint8_t>``) because the CCE
compiler rejects an fp8 scalar operand for vdup.
"""

import re

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
import tilelang.testing

N = 256  # one 2048-bit vector register of 8-bit elements


def broadcast_kernel(out_dtype, scalar, broadcast_dtype):
    @T.prim_func
    def kernel(O: T.Buffer((N,), out_dtype)):
        with T.Kernel(1):
            temp = T.alloc_shared((N,), out_dtype)
            with T.SimdVF():
                T.simd.vsts(temp[0], T.simd.vdup(scalar, broadcast_dtype))
            T.copy(temp, O)

    return kernel


def int8_broadcast_kernel(value):
    return broadcast_kernel("int8", T.int8(value), "int8")


def fp8_byte_broadcast_kernel(dtype, byte):
    """Broadcast the raw fp8 storage byte through a uint8 register."""
    return broadcast_kernel(dtype, T.uint8(byte), "uint8")


def test_int8_broadcast_uses_an_int8_register():
    """int8 broadcasts its own value type: a plain ``vdup<int8_t>``."""
    source = tilelang.lower(int8_broadcast_kernel(7), target="ascend").kernel_source
    assert "simd_inst::vdup<int8_t>(" in source
    assert "(__ubuf__ int8_t*)" in source
    assert "simd_inst::vdup<uint8_t>(" not in source


@pytest.mark.parametrize("dtype, byte", [("float8_e4m3fn", 0x38), ("float8_e5m2", 0x3C)])
def test_fp8_broadcast_uses_a_uint8_register(dtype, byte):
    """An fp8 broadcast carries its raw byte in a uint8 register."""
    source = tilelang.lower(fp8_byte_broadcast_kernel(dtype, byte), target="ascend").kernel_source
    vdup_line = next(line for line in source.splitlines() if "simd_inst::vdup<uint8_t>(" in line)
    assert re.search(rf"\b({byte}|0x{byte:02x})\b", vdup_line)
    assert "simd_inst::vdup<fp8_" not in source
    assert "(__ubuf__ uint8_t*)" in source


def test_int8_broadcast_npu():
    value = -5
    compiled = tilelang.compile(int8_broadcast_kernel(value), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), torch.full((N,), value, dtype=torch.int8))


@pytest.mark.parametrize("dtype, value, byte", [("float8_e4m3fn", 1.0, 0x38), ("float8_e5m2", 1.0, 0x3C)])
def test_fp8_byte_broadcast_npu(dtype, value, byte):
    compiled = tilelang.compile(fp8_byte_broadcast_kernel(dtype, byte), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    expected = torch.full((N,), value, dtype=torch.float32).to(getattr(torch, dtype))
    assert torch.equal(out.cpu().view(torch.uint8), expected.view(torch.uint8))


if __name__ == "__main__":
    tilelang.testing.main()
