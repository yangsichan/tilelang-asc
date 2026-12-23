"""Collective engine and multi-peer channel contracts independent of example programs."""

import pytest

import tilelang
from tilelang.ascend import language as T


def _collective(name):
    @T.prim_func
    def collective(x: T.Tensor((2, 64), "float32"), y: T.Tensor((2, 2, 64), "float32"), tables: T.Tensor((8,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            if name == "all_gather":
                work = T.mc2_all_gather(x, y, repeat=2)
            elif name == "all_reduce":
                work = T.mc2_all_reduce(x[0, :], y[0, 0, :], op="sum")
            elif name == "reduce_scatter":
                work = T.mc2_reduce_scatter(x, y[0, 0, :], op="sum")
            elif name == "all_to_all":
                work = T.mc2_all_to_all(x, y[0, :, :], count=64)
            elif name == "all_to_all_varlen":
                work = T.mc2_all_to_all_varlen(
                    x, y[0, :, :], send_counts=tables[:2], send_displs=tables[2:4], recv_counts=tables[4:6], recv_displs=tables[6:]
                )
            else:
                work = T.mc2_all_to_all_v_write(
                    x, send_offsets=tables[:2], send_sizes=tables[2:4], remote_win_offset=rank * 256, local_data_size=256
                )
            T.mc2_commit(work)
            T.mc2_wait(work)
            if name == "all_gather":
                T.mc2_commit(work)
                T.mc2_wait(work)

    return collective


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
@pytest.mark.parametrize("name", ["all_gather", "all_reduce", "reduce_scatter", "all_to_all", "all_to_all_varlen", "all_to_all_v_write"])
def test_mc2_rounds_per_engine(name, engine):
    func = _collective(name)
    with tilelang.tvm.transform.PassContext(config={"tl.ascend.mc2_engine": engine}):
        if engine == "aicpu_ts" and name == "all_to_all_v_write":
            with pytest.raises(NotImplementedError, match="CCU"):
                tilelang.lower(func, target="ascend")
            return

        a = tilelang.lower(func, target="ascend").communication
    assert a.mesh_shape == (2,)
    assert a.backend == "mc2_" + engine
    assert a.plan == ("mc2_" + name,)
    (task,) = a.mc2_tasks
    rounds = 2 if name == "all_gather" else 1
    assert a.source.count(".Commit(") == a.source.count(".Wait(") == task.repeat == rounds
    if name == "all_to_all_v_write":
        assert [task.write_layout(rank, 2) for rank in range(2)] == [(0, 256), (256, 256)]
    elif name == "all_to_all_varlen":
        assert task.tables == tuple((a.device_params.index("tables"), i) for i in range(0, 8, 2))
    else:
        assert task.count == 64


@pytest.mark.parametrize(("broadcast", "words"), [(True, 21504), (False, 40960)], ids=["broadcast", "per_peer"])
def test_striped_exchange_with_local_copy(broadcast, words):
    # Four stripes per destination. Self transfers use local DMA, so only
    # the seven remote peers consume queue resources on each rank.
    @T.prim_func
    def striped_exchange(
        Tx: T.Tensor((1 if broadcast else 8, 4, words), "int32"),
        Rx: T.Tensor((8, 4, words), "int32"),
        Step: T.Tensor((8,), "uint64"),
        Done: T.Tensor((8, 4, 8), "uint64"),
    ):
        with T.Kernel(32, mesh=(8,)) as (rank, bx):
            peer = bx // 4
            part = bx % 4
            if peer == rank:
                scratch = T.alloc_shared((words,), "int32")
                T.copy(Tx[0 if broadcast else peer, part, :], scratch)
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                T.copy(scratch, Rx[rank, part, :])
            else:
                epoch = T.atomic_load(Step[0], memory_order="relaxed", scope="window")
                ch = T.channel(peer, protocol="ub_ctp", lane=bx)
                T.write(
                    ch,
                    Tx[0 if broadcast else peer, part, :],
                    T.remote(Rx[rank, part, :], peer=peer),
                    notify=(T.remote(Done[rank, part, 0], peer=peer), epoch),
                )
                T.drain(ch)
                T.wait_until(Done[peer, part, 0], epoch, cond="eq", scope="window")

    a = tilelang.lower(striped_exchange, target="ascend").communication
    assert a.mesh_shape == (8,)
    assert a.blocks == a.lanes == 32
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("atomic_load", "write", "drain", "wait_until")
    assert {a.device_params[i] for i in a.signal_params} == {"Step", "Done"}
    assert {a.device_params[i] for i in a.remote_params} == {"Rx", "Done"}
    assert "PIPE_MTE2, PIPE_MTE3" in a.source
