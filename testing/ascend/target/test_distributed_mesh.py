"""Validate V3 mesh launches and the ordinary grid-only ABI."""

import json

import pytest
from tvm.error import InternalError

from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source
from tilelang.contrib import bisheng

BACKEND = "aiv_ub_mem_mesh"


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
    a = export_source(pull)
    assert a.mesh_shape == (2, 2) and a.blocks == 32
    assert not a.mixed and a.plan == ("pull",)
    assert a.window_params == a.remote_params
    assert tuple(a.device_params[i] for i in a.remote_params) == ("A",)
    assert "distributed_v3.h" in a.source
    assert "tl_dist_context(tl_dist_launch, 4)" in a.source
    assert ".Rank()" in a.source


def test_real_mesh_bundle(tmp_path):
    if not bisheng.get_cann_version(bisheng.get_cann_home()).startswith(("9.1.0", "9.2.1")):
        pytest.skip("Requires a mesh compiler from CANN 9.1.0 or 9.2.1")
    path = tmp_path / "pull.aibin"
    kernel = dist.compile_mesh(pull, output=path)
    loaded = dist.load_mesh(path)
    assert kernel.dump_plan() == loaded.dump_plan()
    assert loaded.mesh_shape == (2, 2)
    assert loaded._binary == kernel._binary
    meta = path.with_suffix(".aibin.json")
    manifest = json.loads(meta.read_text())
    assert manifest["version"] == 3
    manifest.pop("lanes", None)
    meta.write_text(json.dumps(manifest))
    assert dist.load_mesh(path).lanes == 1


def test_mesh_rejects_oversized_local_grid():
    @T.prim_func
    def too_many_blocks(A: T.Tensor((33, 8), "int32"), B: T.Tensor((33, 8), "int32")):
        with T.Kernel(33, mesh=(2,)) as (rank, bx):
            tmp = T.alloc_shared((8,), "int32")
            T.copy(T.remote(A[bx, :], peer=1 - rank), tmp)
            T.copy(tmp, B[bx, :])

    with pytest.raises(InternalError, match="1 to 32 local blocks"):
        export_source(too_many_blocks)


def test_mesh_size_is_checked_before_codegen():
    @T.prim_func
    def too_small(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
        with T.Kernel(1, mesh=(1,)) as (rank, bx):
            tmp = T.alloc_shared((8,), "int32")
            T.copy(T.remote(A, peer=rank), tmp)
            T.copy(tmp, B)

    with pytest.raises(ValueError, match="2 to 16 ranks"):
        export_source(too_small)


@pytest.mark.parametrize("launch", [T.Kernel, T.MixedKernel])
def test_mesh_is_the_only_new_launch_keyword(launch):
    with pytest.raises(TypeError, match="blocks"):
        launch(blocks=2, mesh=(2,))
    with pytest.raises(TypeError, match="mixed"):
        launch(2, mesh=(2,), mixed=True)
    for grid in [(), (0,), (-1,), (True,), (2, 3)]:
        with pytest.raises(ValueError, match="positive static grid"), launch(*grid, mesh=(2,)):
            pytest.fail("invalid local grid accepted")


def test_grid_only_launch_keeps_local_bindings_and_abi():
    import tilelang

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
        with pytest.raises(ValueError, match="explicit mesh="):
            dist.compile_mesh(func)


def test_window_pull_requires_explicit_mesh():
    import tilelang

    @T.prim_func
    def missing_mesh(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((128,), "float32")
            T.copy(T.remote(X[:], peer=1), ub)
            T.copy(ub, Y[:])

    with pytest.raises(ValueError, match="explicit mesh="):
        tilelang.lower(missing_mesh, target="ascend", runtime_only=True)
    with pytest.raises(ValueError, match="explicit mesh="):
        dist.compile_mesh(missing_mesh)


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

    output = export_source(paired, backend=BACKEND)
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
        export_source(conflict, backend=BACKEND)
