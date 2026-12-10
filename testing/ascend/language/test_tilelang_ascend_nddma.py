"""Device correctness for GM-to-UB NDDMA copies."""

import math

import pytest
import torch

import tilelang
import tilelang.ascend.language as T


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32"])
def test_nddma_five_dimensional_slice(dtype):
    shape = (4, 4, 4, 4, 32)
    tile = (2, 2, 2, 2, 16)

    @T.prim_func
    def main(src: T.Tensor(shape, dtype), out: T.Tensor(tile, dtype)):
        with T.Kernel(1):
            ub = T.alloc_shared(tile, dtype)
            T.copy(src[1:3, 1:3, 1:3, 1:3, 8:24], ub)
            T.copy(ub, out)

    values = torch.arange(math.prod(shape), dtype=torch.int32)
    if dtype == "uint8":
        # Make outer-axis changes observable after conversion to eight bits.
        values = (values + values // 256) % 251
    src = values.reshape(shape).to(dtype=getattr(torch, dtype), device="npu")
    kernel = tilelang.compile(main, out_idx=-1, target="ascend")
    assert kernel.get_kernel_source().count("asc_ndim_copy_gm2ub(") == 1
    torch.testing.assert_close(kernel(src), src[1:3, 1:3, 1:3, 1:3, 8:24], rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_nddma_static_tail_preserves_ub_neighbors():
    shape = (5, 4, 32)
    tile = (4, 2, 16)

    @T.prim_func
    def main(src: T.Tensor(shape, "float32"), initial: T.Tensor(tile, "float32"), out: T.Tensor(tile, "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared(tile, "float32")
            T.copy(initial, ub)
            T.copy(src[3:7, 1:3, 8:24], ub)
            T.copy(ub, out)

    src = torch.arange(math.prod(shape), dtype=torch.float32, device="npu").reshape(shape)
    initial = torch.full(tile, -123, dtype=torch.float32, device="npu")
    expected = initial.clone()
    expected[:2].copy_(src[3:5, 1:3, 8:24])
    kernel = tilelang.compile(main, out_idx=-1, target="ascend")
    assert kernel.get_kernel_source().count("asc_ndim_copy_gm2ub(") == 1
    torch.testing.assert_close(kernel(src, initial), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_nddma_loop_reconfigures_with_dynamic_origins():
    tile = (2, 2, 16)
    output_shape = (2, 2, *tile)

    @T.prim_func
    def main(
        a: T.Tensor((4, 4, 32), "float32"),
        b: T.Tensor((4, 5, 48), "float32"),
        out: T.Tensor(output_shape, "float32"),
    ):
        with T.Kernel(1):
            ub = T.alloc_shared(tile, "float32")
            for i in T.serial(2):
                T.copy(a[i * 2 : i * 2 + 2, 1:3, 8:24], ub)
                T.copy(ub, out[i, 0, :, :, :])
                T.copy(b[i * 2 : i * 2 + 2, 2:4, 16:32], ub)
                T.copy(ub, out[i, 1, :, :, :])

    a = torch.arange(4 * 4 * 32, dtype=torch.float32, device="npu").reshape(4, 4, 32)
    b = torch.arange(4 * 5 * 48, dtype=torch.float32, device="npu").reshape(4, 5, 48) + 1000
    expected = torch.stack((a[:, 1:3, 8:24].reshape(2, *tile), b[:, 2:4, 16:32].reshape(2, *tile)), dim=1)
    kernel = tilelang.compile(main, out_idx=-1, target="ascend")
    assert kernel.get_kernel_source().count("asc_ndim_copy_gm2ub(") >= 2
    torch.testing.assert_close(kernel(a, b), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("depth", [2, 3])
def test_nddma_pipelined_reuses_ub_slots(depth):
    shape = (12, 4, 32)
    tile = (2, 2, 16)
    output_shape = (6, *tile)

    @T.prim_func
    def main(src: T.Tensor(shape, "float32"), out: T.Tensor(output_shape, "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared(tile, "float32")
            for i in T.Pipelined(6, num_stages=depth, annotations={"enable_offset": True}):
                T.copy(src[i * 2 : i * 2 + 2, 1:3, 8:24], ub)
                T.copy(ub, out[i, :, :, :])

    src = torch.arange(math.prod(shape), dtype=torch.float32, device="npu").reshape(shape)
    expected = src[:, 1:3, 8:24].reshape(output_shape)
    kernel = tilelang.compile(main, out_idx=-1, target="ascend")
    source = kernel.get_kernel_source()
    assert "asc_ndim_copy_gm2ub(" in source
    assert "asc_sync();" not in source
    assert "asc_sync_wait(PIPE_MTE2, PIPE_MTE3" in source
    assert "asc_sync_wait(PIPE_MTE3, PIPE_MTE2" in source
    torch.testing.assert_close(kernel(src), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_nddma_scheduled_copies_use_independent_configurations():
    a_shape, b_shape = (4, 4, 32), (4, 5, 48)
    tile = (2, 2, 16)

    @T.prim_func
    def main(a: T.Tensor(a_shape, "float32"), b: T.Tensor(b_shape, "float32"), out: T.Tensor((2, *tile), "float32")):
        with T.Kernel(1):
            left = T.alloc_shared(tile, "float32")
            right = T.alloc_shared(tile, "float32")
            T.copy(a[1:3, 1:3, 8:24], left)
            T.copy(b[1:3, 2:4, 16:32], right)
            T.copy(left, out[0, :, :, :])
            T.copy(right, out[1, :, :, :])

    a = torch.arange(math.prod(a_shape), dtype=torch.float32, device="npu").reshape(a_shape)
    b = torch.arange(math.prod(b_shape), dtype=torch.float32, device="npu").reshape(b_shape) + 1000
    expected = torch.stack((a[1:3, 1:3, 8:24], b[1:3, 2:4, 16:32]))
    kernel = tilelang.compile(main, out_idx=-1, target="ascend")
    source = kernel.get_kernel_source()
    # Issue both differently configured copies before the first writeback.
    # Interleaving each copy with its writeback would lose that coverage.
    before_first_drain, _, _ = source.partition("asc_copy_ub2gm_align(")
    assert source.count("asc_ndim_copy_gm2ub(") == before_first_drain.count("asc_ndim_copy_gm2ub(") == 2
    assert "asc_copy_ub2gm_align(" in source
    assert "asc_sync();" not in source
    torch.testing.assert_close(kernel(a, b), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_nddma_scheduled_empty_slice_preserves_initialized_ub():
    shape = (1, 4, 4, 32)
    tile = (2, 2, 16)
    output_shape = (2, *tile)

    @T.prim_func
    def main(src: T.Tensor(shape, "float32"), initial: T.Tensor(output_shape, "float32"), out: T.Tensor(output_shape, "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared(tile, "float32")
            for i in T.serial(2):
                T.copy(initial[i, :, :, :], ub)
                T.copy(src[i : i + 1, 1:3, 1:3, 8:24], ub)
                T.copy(ub, out[i, :, :, :])

    src = torch.arange(math.prod(shape), dtype=torch.float32, device="npu").reshape(shape)
    initial = torch.stack([torch.full(tile, fill, dtype=torch.float32, device="npu") for fill in (-123, -456)])
    expected = initial.clone()
    expected[0].copy_(src[0, 1:3, 1:3, 8:24])
    kernel = tilelang.compile(main, out_idx=-1, target="ascend")
    source = kernel.get_kernel_source()
    assert "asc_ndim_copy_gm2ub(" in source
    assert "asc_sync_wait(PIPE_MTE2, PIPE_MTE3" in source
    assert "asc_sync();" not in source
    torch.testing.assert_close(kernel(src, initial), expected, rtol=0, atol=0)
