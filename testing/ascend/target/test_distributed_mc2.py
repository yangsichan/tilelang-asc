import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


@T.prim_func
def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32"), result: T.Tensor((1,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_gather(src, dst)
        T.mc2_commit(work)
        T.mc2_wait(work)
        result[0] = dst[0] + dst[64]


@pytest.mark.parametrize("backend", ["mc2_aicpu_ts", "mc2_ccu"])
def test_mc2_all_gather_prepare_commit_wait(backend):
    source = export_source(gather, backend=backend).source
    assert "distributed_mc2.h" in source
    assert ("#define TL_MC2_CCU 1" in source) == (backend == "mc2_ccu")
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    order = [source.index(mark) for mark in (".AllGather(", ".Commit(", ".Wait(", ".Finish(")]
    assert order == sorted(set(order))


def test_no_default_aiv_export_for_mc2():
    with pytest.raises(ValueError, match="explicit MC2 backend"):
        export_source(gather)


def test_reject_wait_before_commit():
    @T.prim_func
    def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_gather(src, dst)
            T.mc2_wait(work)
            T.mc2_commit(work)

    with pytest.raises(ValueError, match="Prepare -> Commit -> Wait"):
        export_source(bad, backend="mc2_aicpu_ts")


def test_mc2_requires_explicit_mesh():
    @T.prim_func
    def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst)
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="explicit mesh="):
        export_source(bad, backend="mc2_ccu")


def collective(kind, *, repeat=2, commits=2, length=4, table=2):
    @T.prim_func
    def kernel(
        x: T.Tensor((length,), "float16"),
        y: T.Tensor((length,), "float16"),
        sc: T.Tensor((table,), "uint64"),
        sd: T.Tensor((table,), "uint64"),
        rc: T.Tensor((table,), "uint64"),
        rd: T.Tensor((table,), "uint64"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            if kind == "AllGather":
                work = T.mc2_all_gather(x[:2], y, repeat=repeat)
            elif kind == "AllReduce":
                work = T.mc2_all_reduce(x, y, op="sum", repeat=repeat)
            elif kind == "ReduceScatter":
                work = T.mc2_reduce_scatter(x, y[:2], op="max", repeat=repeat)
            elif kind == "AllToAll":
                work = T.mc2_all_to_all(x, y, count=1, repeat=repeat)
            elif kind == "AllToAllV":
                work = T.mc2_all_to_all_varlen(x, y, send_counts=sc, send_displs=sd, recv_counts=rc, recv_displs=rd, repeat=repeat)
            else:
                work = T.mc2_all_to_all_v_write(x, send_offsets=sd, send_sizes=sc, remote_win_offset=rank * 8, local_data_size=0)
            T.mc2_commit(work)
            T.mc2_wait(work)
            if commits == 2:
                T.mc2_commit(work)
                T.mc2_wait(work)

    return kernel


@pytest.mark.parametrize("kind", ["AllGather", "AllReduce", "ReduceScatter", "AllToAll", "AllToAllV", "AllToAllVWrite"])
def test_mesh_collectives(kind):
    k = 1 if kind == "AllToAllVWrite" else 2
    a = export_source(collective(kind, repeat=k, commits=k), backend="mc2_ccu")
    assert a.mesh_shape == (2,) and len(a.plan) == 1
    assert f".{kind}(" in a.source
    assert a.source.count(".Commit(") == a.source.count(".Wait(") == k


def test_mc2_layout_and_repetition_errors():
    with pytest.raises(ValueError, match="repeat commits"):
        export_source(collective("AllGather", commits=1), backend="mc2_ccu")
    with pytest.raises(ValueError, match="layout"):
        export_source(collective("AllToAll", length=8), backend="mc2_ccu")
    with pytest.raises(ValueError, match="per rank"):
        export_source(collective("AllToAllV", table=3), backend="mc2_ccu")

    with pytest.raises(NotImplementedError, match="CCU"):
        export_source(collective("AllToAllVWrite", commits=1), backend="mc2_aicpu_ts")
