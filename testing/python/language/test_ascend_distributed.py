"""Distributed communication frontend and region checks."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm

ir, tirx = tvm.ir, tvm.tirx


def calls(func):
    result = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) and node.op.name.startswith("tl.distributed."):
            result.append(node)

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return result


def test_channel_ir_round_trip():
    @T.prim_func
    def transfer(X: T.Tensor((64,), "int32"), Y: T.Tensor((64,), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            peer = (T.rank() + 1) % T.world_size()
            ch = T.channel(peer, protocol="ub_ctp")
            T.write(ch, X[8:16], T.remote(Y[16:24], peer=peer))
            T.drain(ch)

    names = [op.op.name for op in calls(transfer)]
    assert "tl.distributed.world_size" in names
    assert "tl.distributed.rank" in names
    assert names.index("tl.distributed.aiv_write") < names.index("tl.distributed.aiv_drain")
    restored = ir.load_json(ir.save_json(transfer))
    assert [op.op.name for op in calls(restored)] == names


def test_remote_requires_a_valid_peer_and_region():
    buf = tirx.decl_buffer((4, 16), "float32")
    with pytest.raises(ValueError, match="peer"):
        T.remote(buf, peer=-1)
    with pytest.raises(ValueError, match="bounds"):
        T.remote(buf[4, 0], peer=1)
    with pytest.raises(ValueError, match="contiguous"):
        T.remote(buf[:, :8], peer=1)
    signal = tirx.decl_buffer((2,), "uint64")
    with pytest.raises(ValueError, match="exactly one"):
        T.remote(signal, peer=1)


def test_channel_surface():
    from tilelang.ascend.language import communication

    assert set(communication.__all__) == {
        "rank",
        "world_size",
        "remote",
        "channel",
        "read",
        "write",
        "commit",
        "drain",
        "atomic_load",
        "atomic_add",
        "atomic_store",
        "wait_until",
    }
    assert all(hasattr(T, op) for op in communication.__all__)
