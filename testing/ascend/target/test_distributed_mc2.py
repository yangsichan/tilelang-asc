import pytest

import tilelang
from tilelang.ascend import language as T


def _lower(func, engine="ccu"):
    with tilelang.tvm.transform.PassContext(config={"tl.ascend.mc2_engine": engine}):
        return tilelang.lower(func, target="ascend").communication


@T.prim_func
def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32"), result: T.Tensor((1,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_gather(src, dst)
        T.mc2_commit(work)
        T.mc2_wait(work)
        result[0] = dst[0] + dst[64]


@pytest.mark.parametrize("engine", ["aicpu_ts", "ccu"])
def test_mc2_all_gather_prepare_commit_wait(engine):
    source = _lower(gather, engine).source
    assert "distributed_mc2.h" in source
    assert ("#define TL_MC2_CCU 1" in source) == (engine == "ccu")
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    order = [source.index(mark) for mark in (".AllGather(", ".Commit(", ".Wait(", ".Finish(")]
    assert order == sorted(set(order))


def test_mc2_requires_explicit_engine():
    with pytest.raises(ValueError, match="MC2 operations require an explicit MC2 engine"):
        tilelang.lower(gather, target="ascend")


def test_mc2_engine_is_scoped_to_one_lowering():
    with pytest.raises(ValueError, match="ccu or aicpu_ts"):
        _lower(gather, "unknown")
    assert _lower(gather, "ccu").backend == "mc2_ccu"
    with pytest.raises(ValueError, match="explicit MC2 engine"):
        tilelang.lower(gather, target="ascend")


def test_reject_wait_before_commit():
    @T.prim_func
    def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_gather(src, dst)
            T.mc2_wait(work)
            T.mc2_commit(work)

    with pytest.raises(ValueError, match="Prepare -> Commit -> Wait"):
        _lower(bad, "aicpu_ts")


def test_mc2_requires_explicit_mesh():
    @T.prim_func
    def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst)
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="explicit mesh="):
        tilelang.lower(bad, target="ascend")
    with pytest.raises(ValueError, match="requires a distributed kernel with a mesh"):
        tilelang.compile(bad, target="ascend", pass_configs={"tl.ascend.mc2_engine": "ccu"})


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
    a = _lower(collective(kind, repeat=k, commits=k))
    assert a.mesh_shape == (2,) and len(a.plan) == 1
    assert f".{kind}(" in a.source
    assert a.source.count(".Commit(") == a.source.count(".Wait(") == k


def test_mc2_layout_and_repetition_errors():
    with pytest.raises(ValueError, match="repeat commits"):
        _lower(collective("AllGather", commits=1))
    with pytest.raises(ValueError, match="layout"):
        _lower(collective("AllToAll", length=8))
    with pytest.raises(ValueError, match="per rank"):
        _lower(collective("AllToAllV", table=3))

    with pytest.raises(NotImplementedError, match="CCU"):
        _lower(collective("AllToAllVWrite", commits=1), "aicpu_ts")


@pytest.mark.parametrize("write", [False, True])
def test_mc2_reject_dynamic_table_offsets(write):
    @T.prim_func
    def kernel(x: T.Tensor((8,), "float32"), y: T.Tensor((8,), "float32"), tables: T.Tensor((8,), "uint64"), base: T.int32):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            if write:
                work = T.mc2_all_to_all_v_write(
                    x, send_offsets=tables[rank * 2 : rank * 2 + 2], send_sizes=tables[4:6], remote_win_offset=0, local_data_size=0
                )
            else:
                work = T.mc2_all_to_all_varlen(
                    x, y, send_counts=tables[base : base + 2], send_displs=tables[2:4], recv_counts=tables[4:6], recv_displs=tables[6:]
                )
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="static element offset"):
        _lower(kernel)


def test_mc2_dynamic_payload_with_static_tables():
    @T.prim_func
    def kernel(x: T.Tensor((8,), "float32"), tables: T.Tensor((4,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_to_all_v_write(
                x[rank * 4 : rank * 4 + 4],
                send_offsets=tables[:2],
                send_sizes=tables[2:],
                remote_win_offset=rank * 16,
                local_data_size=16,
                commit=True,
            )
            T.mc2_wait(work)

    a = _lower(kernel)
    (task,) = a.mc2_tasks
    index = a.device_params.index("tables")
    assert task.tables == ((index, 0), (index, 2))
    assert task.resolve_layout(1, 2) == (None, 0, 1)
    assert task.write_layout(1, 2) == (16, 16)


@pytest.mark.parametrize("op", ["all_gather", "all_reduce", "reduce_scatter", "all_to_all"])
def test_round_layout(op):
    @T.prim_func
    def kernel(x: T.Tensor((320,), "float32"), y: T.Tensor((320,), "float32"), count: T.int32, rounds: T.int32):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            if op == "all_gather":
                work = T.mc2_all_gather(x, y, send_count=count, stride_count=160, repeat=rounds, commit=True)
            elif op == "all_reduce":
                work = T.mc2_all_reduce(x, y, op="sum", count=count, repeat=rounds, commit=True)
            elif op == "reduce_scatter":
                work = T.mc2_reduce_scatter(x, y, op="sum", recv_count=count, stride_count=160, repeat=rounds, commit=True)
            else:
                work = T.mc2_all_to_all(x, y, count=count, stride_count=160, repeat=rounds, commit=True)
            for _ in T.serial(rounds):
                T.mc2_wait(work)

    (task,) = _lower(kernel).mc2_tasks
    assert task.resolve_layout(0, 2, dict(count=64, rounds=2)) == (64, 0 if op == "all_reduce" else 160, 2)
    for count, rounds in [(161, 2), (64, 0), (1, 256)]:
        with pytest.raises(ValueError):
            task.resolve_layout(0, 2, dict(count=count, rounds=rounds))


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
def test_mc2_with_both_aiv_protocols(engine):
    @T.prim_func
    def kernel(x: T.Tensor((2, 64), "float32"), inbox: T.Tensor((2, 128), "float32"), y: T.Tensor((2, 128), "float32")):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            ub = T.alloc_shared((64,), "float32")
            T.copy(T.remote(x[bx, :], peer=1 - rank), ub)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(ub, inbox[bx, :64])
            ch = T.channel(1 - rank, protocol="ub_ctp", lane=bx)
            T.read(ch, T.remote(x[bx, :], peer=1 - rank), inbox[bx, 64:])
            T.drain(ch)
            work = T.mc2_all_reduce(inbox, y, op="sum", commit=True)
            T.mc2_wait(work)

    a = _lower(kernel, engine)
    assert a.protocols == ("ub_mem", "ub_ctp") and a.lanes == 2
    assert a.aiv_plan == ("pull", "read", "drain") and a.plan == ("mc2_all_reduce",)
    assert {a.device_params[i] for i in a.window_params} == {"x", "inbox"}
    assert set(a.device_params) == {"x", "inbox", "y"}
    preamble = a.source.split("#include <tl_templates/ascend/distributed_mc2.h>")[0]
    assert "#define TL_CTP_LANES 2" in preamble
    assert "#define TL_MC2_TASKS 1" in preamble
    assert "#define TL_MC2_BLOCKS 2" in preamble


def test_static_block_slices_and_order():
    @T.prim_func
    def kernel(x: T.Tensor((4, 64), "float32"), y: T.Tensor((4, 64), "float32")):
        with T.Kernel(4, mesh=(2,)) as (rank, bx):
            if bx == 1:
                first = T.mc2_all_reduce(x[bx, :], y[bx, :], op="sum", count=bx * 8, commit=True)
                T.mc2_wait(first)
            if bx == 3:
                second = T.mc2_all_reduce(x[bx, :], y[bx, :], op="max", count=bx * 8)
                T.mc2_commit(second)
                T.mc2_wait(second)

    a = _lower(kernel)
    assert [task.count for task in a.mc2_tasks] == [8, 24]
    assert a.source.count(".Wait(") == 2


@pytest.mark.parametrize("rounds", [2, 3])
def test_serial_tiling_limit(rounds):
    @T.prim_func
    def kernel(x: T.Tensor((3, 64), "float32"), y: T.Tensor((3, 64), "float32")):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            for i in T.serial(rounds):
                work = T.mc2_all_reduce(x[i, :], y[i, :], op="sum", commit=True)
                T.mc2_wait(work)

    if rounds == 3:
        with pytest.raises(ValueError, match="tiling"):
            _lower(kernel, "aicpu_ts")
    else:
        assert _lower(kernel, "aicpu_ts").plan == ("mc2_all_reduce",) * rounds
