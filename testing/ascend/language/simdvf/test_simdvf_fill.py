"""On-device T.fill inside SimdVF, including multi-buffered pipeline slots."""

import pytest
import tilelang
import tilelang.ascend.language as T
import tilelang.testing
import torch


def test_simdvf_fill_full_unversioned_ub_npu():
    @T.prim_func
    def kernel(O: T.Buffer((64,), "float32")):
        with T.Kernel(1):
            temp = T.alloc_shared((64,), "float32")
            with T.SimdVF():
                T.fill(temp, 1.0)
            T.copy(temp, O)

    compiled = tilelang.compile(kernel, target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((64,), 1.0, dtype=torch.float32), rtol=0, atol=0)


def test_simdvf_fill_2d_ub_npu():
    @T.prim_func
    def kernel(O: T.Buffer((32, 64), "float32")):
        with T.Kernel(1):
            temp = T.alloc_shared((32, 64), "float32")
            with T.SimdVF():
                T.fill(temp, 0.0)
            T.copy(temp, O)

    compiled = tilelang.compile(kernel, target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.zeros((32, 64), dtype=torch.float32), rtol=0, atol=0)


def test_simdvf_fill_multibuffered_ub_inside_pipeline_npu():
    tile = 64

    @T.prim_func
    def kernel(A: T.Buffer((8 * tile,), "float32"), C: T.Buffer((8 * tile,), "float32")):
        with T.Kernel(1):
            acc = T.alloc_shared((tile,), "float32")
            tmp = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({acc: 2, tmp: 2})
            for w in T.Pipelined(8, num_stages=2):
                T.copy(A[w * tile : (w + 1) * tile], tmp)
                with T.SimdVF():
                    T.fill(acc, 1.0)
                    for i in T.Parallel(tile):
                        tmp[i] = tmp[i] + acc[i]
                T.copy(tmp, C[w * tile : (w + 1) * tile])

    compiled = tilelang.compile(kernel, target="ascend", out_idx=-1)
    device = torch.device("npu")
    torch.manual_seed(0)
    a = torch.randn(8 * tile, dtype=torch.float32, device=device)
    c = compiled(a)
    torch.npu.synchronize()
    torch.testing.assert_close(c, a + 1.0, rtol=0, atol=1e-5)


def test_simdvf_fill_aligned_subregion_ub_npu():
    @T.prim_func
    def kernel(O: T.Buffer((64,), "float32")):
        with T.Kernel(1):
            temp = T.alloc_shared((128,), "float32")
            with T.SimdVF():
                T.fill(temp[8:72], 1.0)
            T.copy(temp[8:72], O)

    compiled = tilelang.compile(kernel, target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((64,), 1.0, dtype=torch.float32), rtol=0, atol=0)


def bool_fill_kernel(value):
    @T.prim_func
    def kernel(O: T.Buffer((256,), "bool")):
        with T.Kernel(1):
            temp = T.alloc_shared((256,), "bool")
            with T.SimdVF():
                T.fill(temp, value)
            T.copy(temp, O)

    return kernel


def fp8_fill_kernel(dtype, value):
    @T.prim_func
    def kernel(O: T.Buffer((256,), dtype)):
        with T.Kernel(1):
            temp = T.alloc_shared((256,), dtype)
            with T.SimdVF():
                T.fill(temp, value)
            T.copy(temp, O)

    return kernel


def fp8_dynamic_fill_kernel(dtype):
    @T.prim_func
    def kernel(value: T.float32, O: T.Buffer((256,), dtype)):
        with T.Kernel(1):
            temp = T.alloc_shared((256,), dtype)
            with T.SimdVF():
                T.fill(temp, value)
            T.copy(temp, O)

    return kernel


def test_simdvf_fill_bool_ub_broadcasts_bytes():
    """A bool fill uses a uint8 data register, not the boolx256 predicate type.

    bool storage is one byte per element and the CCE has no ``vec_t<bool>``, so
    the broadcast and the store must both go through uint8.
    """
    source = tilelang.lower(bool_fill_kernel(True), target="ascend").kernel_source
    assert "simd_inst::vdup<uint8_t>(" in source
    assert "simd_inst::vdup<bool>(" not in source
    assert "(__ubuf__ uint8_t*)" in source


@pytest.mark.parametrize(
    "dtype, fp8_fn",
    [("float8_e4m3fn", "fp8_e4m3_byte"), ("float8_e5m2", "fp8_e5m2_byte")],
)
def test_simdvf_fill_fp8_zero_broadcasts_bytes(dtype, fp8_fn):
    """An FP8 fill converts the fill value to its storage byte and broadcasts it."""
    source = tilelang.lower(fp8_fill_kernel(dtype, 0.0), target="ascend").kernel_source
    assert "simd_inst::vdup<uint8_t>(" in source
    assert f"simd_inst::{fp8_fn}(" in source
    assert "simd_inst::vdup<fp8_" not in source
    assert "(__ubuf__ uint8_t*)" in source


@pytest.mark.parametrize(
    "dtype, fp8_fn",
    [("float8_e4m3fn", "fp8_e4m3_byte"), ("float8_e5m2", "fp8_e5m2_byte")],
)
def test_simdvf_fill_fp8_value_broadcasts_bytes(dtype, fp8_fn):
    """An FP8 fill converts on device and broadcasts the byte via uint8.

    The CCE compiler crashes on an FP8 scalar type inside ``__simd_vf__``, so a
    scalar helper converts the float32 fill value to its FP8 storage byte on
    device and the byte is broadcast through a uint8 register.
    """
    source = tilelang.lower(fp8_fill_kernel(dtype, 1.0), target="ascend").kernel_source
    assert "simd_inst::vdup<uint8_t>(" in source
    assert f"simd_inst::{fp8_fn}(" in source
    assert "simd_inst::vdup<fp8_" not in source
    assert "(__ubuf__ uint8_t*)" in source


@pytest.mark.parametrize(
    "dtype, fp8_fn",
    [("float8_e4m3fn", "fp8_e4m3_byte"), ("float8_e5m2", "fp8_e5m2_byte")],
)
def test_simdvf_fill_fp8_runtime_value_shares_kernel(dtype, fp8_fn):
    """The FP8 fill path is selected by dtype, not by a constant fill value."""
    source = tilelang.lower(fp8_dynamic_fill_kernel(dtype), target="ascend").kernel_source
    assert "simd_inst::vdup<uint8_t>(" in source
    assert f"simd_inst::{fp8_fn}(value)" in source
    assert "simd_inst::vdup<fp8_" not in source
    assert "(__ubuf__ uint8_t*)" in source


def test_simdvf_fill_bool_ub_npu():
    compiled = tilelang.compile(bool_fill_kernel(True), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), torch.ones((256,), dtype=torch.bool))


def test_simdvf_fill_bool_ub_false_npu():
    compiled = tilelang.compile(bool_fill_kernel(False), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), torch.zeros((256,), dtype=torch.bool))


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_simdvf_fill_fp8_zero_npu(dtype):
    compiled = tilelang.compile(fp8_fill_kernel(dtype, 0.0), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    assert torch.equal(out.cpu().view(torch.uint8), torch.zeros((256,), dtype=torch.uint8))


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("value", [1.0, 2.0, 0.5, -1.0])
def test_simdvf_fill_fp8_nonzero_npu(dtype, value):
    compiled = tilelang.compile(fp8_fill_kernel(dtype, value), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    expected = torch.full((256,), value, dtype=torch.float32).to(getattr(torch, dtype))
    assert torch.equal(out.cpu().view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_simdvf_fill_fp8_runtime_value_npu(dtype):
    """One compiled FP8 fill kernel handles every runtime fill value."""
    compiled = tilelang.compile(fp8_dynamic_fill_kernel(dtype), target="ascend", out_idx=-1)
    for value in (0.0, -0.0, 1.0, 2.0, 0.5, -1.0):
        out = compiled(value)
        torch.npu.synchronize()
        expected = torch.full((256,), value, dtype=torch.float32).to(getattr(torch, dtype))
        assert torch.equal(out.cpu().view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("start", [1, 4])
def test_simdvf_fill_misaligned_subregion_rejected(start):
    @T.prim_func
    def kernel(O: T.Buffer((64,), "float32")):
        with T.Kernel(1):
            temp = T.alloc_shared((128,), "float32")
            with T.SimdVF():
                T.fill(temp[start : start + 64], 1.0)
            T.copy(temp[start : start + 64], O)

    with pytest.raises(ValueError, match="32-byte-aligned"):
        tilelang.compile(kernel, target="ascend", out_idx=-1)


if __name__ == "__main__":
    tilelang.testing.main()
