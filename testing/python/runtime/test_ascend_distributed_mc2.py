"""Exercise host MC2 bindings without loading an NPU runtime."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T
from tilelang.ascend.distributed import codegen
from tilelang.testing import without_kernel_cache


@T.prim_func
def gather(Z: T.Tensor((4,), "float32"), A: T.Tensor((8,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_gather(Z, A)
        T.mc2_commit(work)
        T.mc2_wait(work)


@without_kernel_cache()
def compile_gather():
    return tilelang.compile(gather, target="ascend", execution_backend="distributed", pass_configs={"tl.ascend.mc2_engine": "ccu"})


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
        kernel = compile_gather()
        group.bind_tilelang_mc2.assert_called_once_with(engine="ccu")
        session.validate.assert_not_called()
        with pytest.raises(ValueError, match="disjoint"):
            dist.launch(kernel, x, tensor(8, 1024), ctx=ctx)
        work = dist.launch(kernel, x, y, ctx=ctx)
        session.validate.assert_called_once_with(kernel.artifact.communication)
        session.launch.assert_called_once_with(kernel.artifact.communication, b"binary", (y, x), sequence=0)
        dist.wait(work)
        dist.wait(work)
        session.launch.return_value.wait.assert_called_once()
        dist.launch(kernel, x, y, ctx=ctx)
    finally:
        dist.finalize(ctx=ctx)
    assert session.launch.return_value.wait.call_count == 2
    session.close.assert_called_once()
    group.destroy.assert_not_called()
    with pytest.raises(RuntimeError, match="closed"):
        dist.launch(kernel, x, y, ctx=ctx)


def test_mc2_rebind(monkeypatch):
    compile_device = Mock(return_value=b"binary")
    monkeypatch.setattr(codegen, "compile_device", compile_device)

    def init(size=2, engine="ccu"):
        group = Mock()
        group.size.return_value, group.rank.return_value = size, 0
        group.bind_tilelang_mc2.return_value.device = 2
        return dist.init(mc2=dist.Mc2Config(engine=engine, group=group))

    kernel = compile_gather()
    x, y = tensor(4, 1024), tensor(8, 2048)
    for _ in range(2):
        ctx = init()
        try:
            for _ in range(2):
                dist.wait(dist.launch(kernel, x, y, ctx=ctx))
            ctx.session.validate.assert_called_once_with(kernel.artifact.communication)
            ctx.session.launch.assert_called_with(kernel.artifact.communication, b"binary", (y, x), sequence=1)
        finally:
            dist.finalize(ctx=ctx)
    compile_device.assert_called_once()

    for ctx_args, error in (({"size": 4}, "group size"), ({"engine": "aicpu_ts"}, "engine")):
        ctx = init(**ctx_args)
        try:
            with pytest.raises(ValueError, match=error):
                dist.launch(kernel, x, y, ctx=ctx)
            ctx.session.launch.assert_not_called()
        finally:
            dist.finalize(ctx=ctx)


def test_mc2_requires_engine_and_binding():
    with pytest.raises(ValueError, match="engine"):
        dist.Mc2Config(engine="ub_ctp", group=object())
    with pytest.raises(NotImplementedError, match="adapter"):
        dist.init(mc2=dist.Mc2Config(engine="ccu", group=object()))
