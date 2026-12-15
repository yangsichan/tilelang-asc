"""Exercise host MC2 bindings without loading an NPU runtime."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T
from tilelang.ascend.distributed import codegen


@T.prim_func
def gather(Z: T.Tensor((4,), "float32"), A: T.Tensor((8,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_gather(Z, A)
        T.mc2_commit(work)
        T.mc2_wait(work)


def tensor(size, ptr):
    return SimpleNamespace(
        shape=(size,),
        device=SimpleNamespace(type="npu", index=2),
        dtype="float32",
        data_ptr=lambda: ptr,
        is_contiguous=lambda: True,
        element_size=lambda: 4,
    )


def test_mc2_borrowed_group(monkeypatch):
    group = Mock()
    group.size.return_value, group.rank.return_value = 2, 1
    session = group.bind_tilelang_mc2.return_value
    session.device = 2
    monkeypatch.setattr(codegen, "compile_device", lambda a: b"binary")
    ctx = dist.init(mc2=dist.Mc2Config(engine="ccu", group=group))
    x, y = tensor(4, 1024), tensor(8, 2048)
    try:
        kernel = dist.compile_kernel(gather, ctx=ctx)
        group.bind_tilelang_mc2.assert_called_once_with(engine="ccu")
        session.validate.assert_called_once_with(kernel.artifact)
        with pytest.raises(ValueError, match="disjoint"):
            dist.launch(kernel, x, tensor(8, 1024), ctx=ctx)
        run = dist.launch(kernel, x, y, ctx=ctx)
        session.launch.assert_called_once_with(kernel.artifact, b"binary", (y, x), sequence=0)
        dist.wait(run)
        dist.wait(run)
        session.launch.return_value.wait.assert_called_once()
        dist.launch(kernel, x, y, ctx=ctx)
    finally:
        dist.finalize(ctx=ctx)
    assert session.launch.return_value.wait.call_count == 2
    session.close.assert_called_once()
    group.destroy.assert_not_called()
    with pytest.raises(RuntimeError, match="closed"):
        dist.launch(kernel, x, y, ctx=ctx)


def test_mc2_requires_engine_and_binding():
    with pytest.raises(ValueError, match="engine"):
        dist.Mc2Config(engine="ub_ctp", group=object())
    with pytest.raises(NotImplementedError, match="adapter"):
        dist.init(mc2=dist.Mc2Config(engine="ccu", group=object()))
