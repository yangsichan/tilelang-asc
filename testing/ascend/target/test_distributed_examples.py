"""Check communication plans, data layouts and synchronization without an NPU."""

import numpy as np

import tilelang
from examples.ascend.distributed import allgather_gemm, alltoallv_routing, exchange_rows, megamoe, peer_add, reduce_scatter, sharded_linear


def test_pull_add():
    a = tilelang.lower(peer_add.pull_add, target="ascend").communication
    assert a.blocks == peer_add.ROWS
    assert a.protocols == ("ub_mem",)
    assert a.plan == ("pull",)
    assert "simd_inst::vadd" in a.source
    assert a.source.index(".Pull(") < a.source.index("PIPE_MTE2, PIPE_V") < a.source.index("PIPE_V, PIPE_MTE3")


def test_batched_reduce_scatter():
    a = tilelang.lower(reduce_scatter.reduce_scatter, target="ascend").communication
    assert a.blocks == 1
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("read", "read", "commit", "drain")
    assert "simd_inst::vadd" in a.source
    assert a.source.index(".Drain(") < a.source.index("Inbox[0]") < a.source.index("PIPE_MTE2, PIPE_V")


def test_sharded_linear():
    a = tilelang.lower(sharded_linear.sharded_linear, target="ascend").communication
    assert a.mixed and a.blocks == 1
    assert a.protocols == ("ub_mem", "ub_ctp")
    assert a.plan == ("pull", "write", "drain", "wait_until")
    assert a.source.count("GemmConservative<") == 2
    assert a.source.index(".WriteNotify(") < a.source.index(".Drain(") < a.source.index(".Poll(")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)
    assert {a.device_params[i] for i in a.window_params} == {"X", "Send", "Y", "Ready"}


def test_independent_commrw_lanes():
    a = tilelang.lower(exchange_rows.exchange_rows, target="ascend").communication
    assert a.blocks == a.lanes == 32
    assert a.protocols == ("ub_ctp",)
    assert "#define TL_CTP_LANES 32" in a.source
    assert a.plan == ("atomic_load", "write", "drain", "wait_until")
    assert {a.device_params[i] for i in a.signal_params} == {"Ready", "Step"}


def test_allgather_gemm_handoff():
    func = allgather_gemm.allgather_gemm.get_tir()
    with tilelang.tvm.transform.PassContext(config={"tl.ascend.mc2_engine": allgather_gemm.ENGINE}):
        a = tilelang.lower(func, target="ascend").communication
    assert a.backend == "mc2_ccu" and a.mixed
    assert a.plan == ("mc2_all_gather",)
    (task,) = a.mc2_tasks
    shard = allgather_gemm.ROWS * allgather_gemm.K
    assert task.count == shard and task.capacities == (shard, allgather_gemm.RANKS * shard)
    # The AIV publishes completion. Cube must wait before loading the gathered rows.
    src = a.source
    assert src.index(".Commit(") < src.index(".Wait(") < src.index("asc_sync_intra_arrive(PIPE_S, 2)")
    cube_wait = src.index("asc_sync_intra_wait(PIPE_MTE2, 2)")
    assert "Gathered" in src[cube_wait : src.index("GemmConservative<")]


def test_alltoallv_routing_tables():
    func = alltoallv_routing.alltoallv_routing.get_tir()
    with tilelang.tvm.transform.PassContext(config={"tl.ascend.mc2_engine": alltoallv_routing.ENGINE}):
        a = tilelang.lower(func, target="ascend").communication
    assert a.backend == "mc2_aicpu_ts"
    assert a.plan == ("mc2_all_to_all_varlen",)
    (task,) = a.mc2_tasks
    assert task.capacities == (4 * 16, 8 * 16)
    names = ("SendCounts", "SendDispls", "RecvCounts", "RecvDispls")
    assert task.tables == tuple((a.device_params.index(name), 0) for name in names)
    assert a.source.index(".AllToAllV<true>(") < a.source.index(".Wait(")
    assert ".Commit(" not in a.source

    # The receiver indexes sources, so displacements are computed after transposing counts.
    send = np.array([[3, 1], [2, 2]], dtype=np.uint64) * alltoallv_routing.WIDTH
    np.testing.assert_array_equal(alltoallv_routing.displacements(send), [[0, 48], [0, 32]])
    np.testing.assert_array_equal(alltoallv_routing.displacements(send.T), [[0, 48], [0, 16]])


def test_megamoe_dispatch_and_combine():
    experts = tilelang.lower(megamoe.megamoe.get_tir(), target="ascend").communication
    combine = tilelang.lower(megamoe.combine.get_tir(), target="ascend").communication
    assert experts.mesh_shape == combine.mesh_shape == (2,)
    assert experts.protocols == combine.protocols == ("ub_mem",)
    assert experts.mixed and experts.blocks == megamoe.LOCAL_EXPERTS
    assert experts.plan == ("pull", "pull")
    assert {experts.device_params[i] for i in experts.remote_params} == {"Ids", "X"}
    assert experts.source.count("GemmConservative<") == 2
    assert "simd_inst::vexpdif" in experts.source
    assert not combine.mixed and combine.blocks == megamoe.TOKENS
    assert combine.plan == ("pull",)
    assert tuple(combine.device_params[i] for i in combine.remote_params) == ("Reply",)
    assert combine.source.count("simd_inst::vmul(") == 2 and "simd_inst::vadd(" in combine.source


def test_megamoe_top_two_weights():
    # The first token selects one expert on each rank. The second selects both on rank 1.
    x = np.array([[[3, 1, 0, 2]], [[0, 1, 3, 5]]], dtype=np.float32)
    identity = np.eye(4, dtype=np.float32)
    ids, weights = megamoe.route(x, identity)
    np.testing.assert_array_equal(ids, [[[0, 3]], [[3, 2]]])
    first = 1 / (1 + np.exp(-np.array([1, 2])))
    np.testing.assert_allclose(weights[:, 0], np.stack([first, 1 - first], axis=1), rtol=1e-6)

    # Identity gate and up projections make the hidden row x * SiLU(x).
    # Different down projections expose an incorrect expert index or weighting.
    w1 = np.tile(np.vstack([identity, identity]), (4, 1, 1))
    w2 = np.arange(1, 5, dtype=np.float32)[:, None, None] * identity
    scales = np.array([first[0] + 4 * (1 - first[0]), 4 * first[1] + 3 * (1 - first[1])])
    expected = x * x / (1 + np.exp(-x)) * scales[:, None, None]
    np.testing.assert_allclose(megamoe.reference(x, ids, weights, w1, w2), expected, rtol=1e-6)
