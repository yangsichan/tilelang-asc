import pytest

from examples.ascend.p0_communication.jetty_explicit_protocol import jetty_protocol
from testing.ascend.fixtures.distributed.jetty_protocol import make_jetty_protocol
from tilelang.ascend.language import legacy as T
from tilelang.ascend.distributed.codegen import compile_device, export_source


def test_explicit_protocol_reuses_abi_and_effects():
    explicit = export_source(jetty_protocol, backend="jetty")
    auto = export_source(make_jetty_protocol(), backend="jetty")
    assert explicit.symbol == auto.symbol
    assert explicit.device_params == auto.device_params
    assert explicit.remote_params == auto.remote_params
    src = explicit.source
    for method, count in {
        "EnqueueWrite": 2, "EnqueueRead": 2, "EnqueueSignal": 3,
        "PublishBatch": 5, "WaitTransport": 4, "PollGeneration": 3,
        "Acquire": 4, "WaitCompletion": 0,
    }.items():
        assert src.count(f".{method}(") == count
    release = src.index(".Release(")
    order = [src.index(".EnqueueWrite("), release, src.index(".EnqueueSignal(", release),
             src.index(".PollGeneration(", release), src.index(".Acquire("),
             src.index(".EnqueueRead("), src.rindex(".PublishBatch("),
             src.rindex(".WaitTransport("), src.rindex(".Acquire(")]
    assert order == sorted(set(order))
    with pytest.raises(RuntimeError, match="hardware-validation only"):
        compile_device(explicit)
    with pytest.raises(ValueError, match="require backend='jetty'"):
        export_source(jetty_protocol, backend="ain")


def test_wait_on_explicit_read_requires_separate_acquire():
    @T.prim_func
    def mixed(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            q = T.queue(0, owner=0)
            ch = T.channel(1, queue=q)
            r = T.enqueue_read(ch, T.remote(Src, peer=1), Dst)
            T.commit(q)
            T.wait(r)

    src = export_source(mixed, backend="jetty").source
    assert src.index(".EnqueueRead(") < src.index(".PublishBatch(") < src.index(".WaitTransport(")
    assert ".WaitCompletion(" not in src and ".Acquire(" not in src


def test_independent_read_and_signal_can_share_a_batch():
    @T.prim_func
    def independent(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32"), F: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            q = T.queue(0, owner=0)
            ch = T.channel(1, queue=q)
            _r = T.enqueue_read(ch, T.remote(Src, peer=1), Dst)
            s = T.enqueue_signal(ch, T.remote(F[0], peer=1), 1)
            T.commit(q)
            T.wait(s)
            T.acquire(Dst)

    src = export_source(independent, backend="jetty").source
    assert src.index(".EnqueueRead(") < src.index(".EnqueueSignal(") < src.index(".PublishBatch(")
    assert src.index(".PublishBatch(") < src.index(".WaitTransport(") < src.index(".Acquire(")


def test_release_rejects_read():
    with pytest.raises(Exception, match="requires at least one write Work"):

        @T.prim_func
        def bad(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                q = T.queue(0, owner=0)
                ch = T.channel(1, queue=q)
                r = T.enqueue_read(ch, T.remote(Src, peer=1), Dst)
                T.commit(q)
                T.release(after=r)


def test_poll_requires_uint64_slot():
    with pytest.raises(Exception, match="slot must be uint64"):

        @T.prim_func
        def bad(F: T.Tensor((1,), "int32")):
            with T.Kernel(1):
                T.poll(F[0], 1)


def test_cannot_wait_before_commit():
    @T.prim_func
    def bad(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            q = T.queue(0, owner=0)
            ch = T.channel(1, queue=q)
            r = T.enqueue_read(ch, T.remote(Src, peer=1), Dst)
            T.wait(r)
            T.commit(q)
            T.acquire(Dst)

    with pytest.raises(ValueError, match="contiguous enqueue/commit"):
        export_source(bad, backend="jetty")
