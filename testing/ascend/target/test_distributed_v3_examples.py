"""Export the actual V3 examples without initializing a communication group."""

import pytest

from examples.ascend.distributed_v3 import hybrid_gemm, mc2_collectives, ub_ctp_reduce_scatter, ub_mem_add
from tilelang.ascend.distributed.codegen import export_source


def test_pull_add():
    a = export_source(ub_mem_add.pull_add, backend="aiv_ub_mem_mesh")
    assert a.blocks == ub_mem_add.ROWS
    assert a.protocols == ("ub_mem",)
    assert a.plan == ("pull",)
    assert "simd_inst::vadd" in a.source
    assert a.source.index(".Pull(") < a.source.index("PIPE_MTE2, PIPE_V") < a.source.index("PIPE_V, PIPE_MTE3")


def test_batched_reduce_scatter():
    a = export_source(ub_ctp_reduce_scatter.reduce_scatter, backend="aiv_ub_mem_mesh")
    assert a.blocks == 1
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("read", "read", "commit", "drain")
    assert "simd_inst::vadd" in a.source
    assert a.source.index(".Drain(") < a.source.index("Inbox[0]") < a.source.index("PIPE_MTE2, PIPE_V")


def test_sharded_linear():
    a = export_source(hybrid_gemm.sharded_linear, backend="aiv_ub_mem_mesh")
    assert a.mixed and a.blocks == 1
    assert a.protocols == ("ub_mem", "ub_ctp")
    assert a.plan == ("pull", "write", "drain", "wait_until")
    assert a.source.count("GemmConservative<") == 2
    assert a.source.index(".WriteNotify(") < a.source.index(".Drain(") < a.source.index(".Poll(")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)
    assert {a.device_params[i] for i in a.window_params} == {"X", "Send", "Y", "Ready"}


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
@pytest.mark.parametrize("name", ["all_gather", "all_reduce", "reduce_scatter", "all_to_all", "all_to_all_varlen", "all_to_all_v_write"])
def test_mc2_examples(name, engine):
    func = mc2_collectives.CASES[name]
    if engine == "aicpu_ts" and name == "all_to_all_v_write":
        with pytest.raises(NotImplementedError, match="CCU"):
            export_source(func, backend="mc2_aicpu_ts")
        return
    a = export_source(func, backend="mc2_" + engine)
    assert a.mesh_shape == (2,)
    assert a.plan == ("mc2_" + name,)
    rounds = 2 if name == "all_gather" else 1
    assert a.source.count(".Commit(") == a.source.count(".Wait(") == rounds


def test_independent_commrw_lanes():
    from examples.ascend.distributed_v3.ub_ctp_lanes import exchange_rows

    a = export_source(exchange_rows, backend="aiv_ub_mem_mesh")
    assert a.blocks == a.lanes == 32
    assert a.protocols == ("ub_ctp",)
    assert "#define TL_V3_CTP_LANES 32" in a.source
    assert a.plan == ("write", "drain", "wait_until")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)


@pytest.mark.parametrize("broadcast", [True, False])
def test_ep8_deepep_exchange(broadcast):
    from examples.ascend.distributed_v3 import ep8_transport as wire

    words = wire.PACK if broadcast else wire.PARTIAL
    a = export_source(wire.exchange(words, broadcast), backend="aiv_ub_mem_mesh")
    assert a.mesh_shape == (8,)
    assert a.blocks == a.lanes == 32
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("atomic_load", "write", "drain", "wait_until", "write", "drain", "wait_until")
    assert {a.device_params[i] for i in a.signal_params} == {"Step", "Ready", "Done"}
