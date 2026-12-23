"""Validate mesh launches and the ordinary grid-only ABI."""

import pytest
from tvm.error import InternalError

import tilelang
from tilelang.ascend import language as T
from tilelang.contrib import bisheng
from tilelang.testing import without_kernel_cache


@pytest.mark.parametrize("shape", [(0,), (-1, 4), (), [4], (2, 2, 2), (True,), (2.0,)])
def test_rejects_invalid_mesh(shape):
    with pytest.raises(ValueError, match="static extents"), T.Kernel(32, mesh=shape):
        pytest.fail("invalid mesh accepted")


@T.prim_func
def pull(A: T.Tensor((32, 8), "int32"), Y: T.Tensor((32, 8), "int32")):
    with T.Kernel(32, mesh=(2, 2)) as (row, col, bx):
        tmp = T.alloc_shared((8,), "int32")
        T.copy(T.remote(A[bx, :], peer=row * 2 + 1 - col), tmp)
        T.ascend_set_flag("MTE2_MTE3", 0)
        T.ascend_wait_flag("MTE2_MTE3", 0)
        T.copy(tmp, Y[bx, :])


def test_mesh_launch_metadata_and_copy_offsets():
    a = tilelang.lower(pull, target="ascend").communication
    assert a.mesh_shape == (2, 2) and a.blocks == 32
    assert not a.mixed and a.plan == ("pull",)
    assert a.window_params == a.remote_params
    assert tuple(a.device_params[i] for i in a.remote_params) == ("A",)
    assert "distributed_aiv.h" in a.source
    assert "tl_dist_context(tl_dist_launch, 4)" in a.source
    assert ".Rank()" in a.source


@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_real_mesh_jit(backend, monkeypatch, tmp_path):
    if not bisheng.get_cann_version(bisheng.get_cann_home()).startswith(("9.1.0", "9.2.1", "9.3.0-beta.1")):
        pytest.skip("Requires a supported UB_MEM compiler")
    from tilelang.cache import _resolve_cache_dispatch
    from tilelang.jit.kernel import JITKernel

    monkeypatch.setattr(tilelang.env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tilelang.env, "is_cache_enabled", lambda: True)
    cache, _, _ = _resolve_cache_dispatch("ascend", None, backend, False)
    monkeypatch.setattr(cache, "_memory_cache", {})
    kernel = tilelang.compile(pull, target="ascend", execution_backend=backend)
    assert tilelang.compile(pull, target="ascend", execution_backend=backend) is kernel
    assert kernel.execution_backend == backend
    assert "tl_dist_record" in kernel.adapter.get_host_source()
    assert len(kernel.params) == 2
    dist_source = kernel.artifact.communication
    assert dist_source.mesh_shape == (2, 2) and dist_source.lanes == 1
    assert kernel.get_kernel_source() == dist_source.source

    cache._memory_cache.clear()
    monkeypatch.setattr(JITKernel, "_compile_artifact", lambda *_: pytest.fail("unexpected recompile"))
    restored = tilelang.compile(pull, target="ascend", execution_backend=backend)
    if backend == "cython":
        assert kernel.adapter.buffer_device_map == restored.adapter.buffer_device_map == {}
    assert restored.artifact.communication == dist_source
    assert type(restored.adapter) is type(kernel.adapter)
    assert len(restored.params) == 2


def test_mesh_rejects_oversized_local_grid():
    @T.prim_func
    def too_many_blocks(A: T.Tensor((33, 8), "int32"), B: T.Tensor((33, 8), "int32")):
        with T.Kernel(33, mesh=(2,)) as (rank, bx):
            tmp = T.alloc_shared((8,), "int32")
            T.copy(T.remote(A[bx, :], peer=1 - rank), tmp)
            T.copy(tmp, B[bx, :])

    with pytest.raises(InternalError, match="1 to 32 local blocks"):
        tilelang.lower(too_many_blocks, target="ascend")


def test_large_mesh_pull():
    @T.prim_func
    def pull_32(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
        with T.Kernel(1, mesh=(4, 8)) as (row, col, bx):
            tmp = T.alloc_shared((8,), "int32")
            T.copy(T.remote(A, peer=(3 - row) * 8 + col), tmp)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(tmp, B)

    source = tilelang.lower(pull_32, target="ascend").communication
    assert source.mesh_shape == (4, 8) and source.blocks == 1
    assert "tl_dist_context(tl_dist_launch, 32)" in source.source


def test_mesh_size_is_checked_before_codegen():
    @T.prim_func
    def too_small(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
        with T.Kernel(1, mesh=(1,)) as (rank, bx):
            tmp = T.alloc_shared((8,), "int32")
            T.copy(T.remote(A, peer=rank), tmp)
            T.copy(tmp, B)

    with pytest.raises(ValueError, match="at least 2 ranks"):
        tilelang.lower(too_small, target="ascend")


@pytest.mark.parametrize("launch", [T.Kernel, T.MixedKernel])
def test_mesh_is_the_only_new_launch_keyword(launch):
    with pytest.raises(TypeError, match="blocks"):
        launch(blocks=2, mesh=(2,))
    with pytest.raises(TypeError, match="mixed"):
        launch(2, mesh=(2,), mixed=True)
    for grid in [(), (0,), (-1,), (True,), (2, 3)]:
        with pytest.raises(ValueError, match="positive static grid"), launch(*grid, mesh=(2,)):
            pytest.fail("invalid local grid accepted")


@without_kernel_cache()
def test_grid_only_launch_keeps_local_bindings_and_abi():
    @T.prim_func
    def local(Y: T.Tensor((4,), "int32")):
        with T.Kernel(4) as bx:
            Y[bx] = bx

    @T.prim_func
    def local_mixed(Y: T.Tensor((4,), "int32")):
        with T.MixedKernel(2) as (bx, sid):
            Y[bx * 2 + sid] = sid

    for func in (local, local_mixed):
        assert func.attrs.get("tl.distributed.mesh_shape") is None
        code = tilelang.lower(func, target="ascend", runtime_only=True).kernel_source
        assert "tl_dist_launch" not in code


@without_kernel_cache()
def test_window_pull_requires_explicit_mesh():
    @T.prim_func
    def missing_mesh(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((128,), "float32")
            T.copy(T.remote(X[:], peer=1), ub)
            T.copy(ub, Y[:])

    with pytest.raises(ValueError, match="explicit mesh="):
        tilelang.lower(missing_mesh, target="ascend", runtime_only=True)
    with pytest.raises(ValueError, match="explicit mesh="):
        tilelang.compile(missing_mesh, target="ascend")


def test_mixed_mesh_prefixes_both_coordinates_and_preserves_default_sid():
    @T.prim_func
    def paired(X: T.Tensor((4, 128), "float32"), Y: T.Tensor((4, 128), "float32")):
        with T.MixedKernel(2, mesh=(2, 2)) as (row, col, bx, sid), T.Vector(2):
            ub = T.alloc_shared((128,), "float32")
            i = bx * 2 + sid
            T.copy(T.remote(X[i, :], peer=row * 2 + (1 - col)), ub)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(ub, Y[i, :])

    output = tilelang.lower(paired, target="ascend").communication
    assert output.mesh_shape == (2, 2) and output.blocks == 2 and output.mixed
    assert output.plan == ("pull",)
    assert "asc_get_sub_block_id()" in output.source
    assert "if (asc_get_sub_block_id() == 0)" not in output.source


def test_mixed_mesh_rejects_competing_commrw_issuers():
    @T.prim_func
    def conflict(X: T.Tensor((2, 128), "float32"), Y: T.Tensor((2, 128), "float32")):
        with T.MixedKernel(1, mesh=(2,)) as (rank, bx, sid), T.Vector(2):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.write(ch, X[sid, :], T.remote(Y[sid, :], peer=1 - rank))
            T.drain(ch)

    with pytest.raises(InternalError, match="sids=1"):
        tilelang.lower(conflict, target="ascend")
