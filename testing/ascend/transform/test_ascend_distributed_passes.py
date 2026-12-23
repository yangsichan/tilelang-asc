"""End-to-end pass-pipeline tests; stop immediately before device CodeGen."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir

ir, tirx = tvm.ir, tvm.tirx
DIST = "tl.distributed."


def _calls(body):
    out = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op):
            out.append(node)

    tirx.stmt_functor.post_order_visit(body, visit)
    return out


def _lower(func, *, auto=True):
    with tvm.transform.PassContext(config={"tl.enable_auto_schedule": auto}):
        context = create_backend_context("ascend", None, "auto")
        host, device, _, _, _ = lower_to_host_device_ir(func, context)
        for f in host.functions.values():
            assert not any(c.op.name.startswith(DIST) for c in _calls(f.body))
        return _prepare_device_codegen_mod(device)


@pytest.mark.parametrize("auto", [True, False])
def test_preserve_transfer_regions_and_order(auto):
    @T.prim_func
    def send(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.write(ch, X[8:16], T.remote(Y[24:32], peer=1 - rank), commit=False)
            T.commit(ch)
            T.drain(ch)

    device = _lower(send, auto=auto)["send_kernel"]
    calls = _calls(device.body)
    transfers = [op.op.name for op in calls if op.op.name.startswith(DIST + "aiv_")]
    assert transfers == [DIST + n for n in ("aiv_write", "aiv_commit", "aiv_drain")]
    regions = [op for op in calls if op.op.name == DIST + "region"]
    assert sorted((int(r.args[1]), int(r.args[2])) for r in regions) == [(8, 8), (24, 8)]


def test_plain_sibling_still_uses_same_automatic_pipeline():
    @T.prim_func
    def local_copy(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            tmp = T.alloc_shared((64,), "float32")
            T.copy(X, tmp)
            T.copy(tmp, Y)

    @T.prim_func
    def publish(S: T.Tensor((1,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.write(ch, 1, T.remote(S[0], peer=1 - rank))
            T.drain(ch)

    alone = _lower(local_copy)["local_copy_kernel"]
    pair = _lower(tvm.IRModule({"local_copy": local_copy, "publish": publish}))
    ir.assert_structural_equal(alone, pair["local_copy_kernel"], map_free_vars=True)
    assert any(c.op.name == DIST + "aiv_write_value" for c in _calls(pair["publish_kernel"].body))
