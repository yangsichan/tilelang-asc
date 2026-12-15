import pytest

from tilelang.ascend.language import legacy as T
from tilelang.ascend.distributed.codegen import export_source


def test_ascend_mesh_keeps_legacy_grid_and_export_metadata():
    @T.prim_func
    def local(x: T.Tensor((4,), "int32")):
        with T.Kernel(4) as bx:
            x[bx] = 0

    assert local.attrs.get("tl.distributed.mesh_shape") is None

    @T.prim_func
    def mesh(src: T.Tensor((128,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(2, mesh=(2, 2)) as (row, col, bx):
            peer = row * 2 + (1 - col)
            work = T.get(T.remote(src[bx * 64 : bx * 64 + 64], peer=peer), dst[bx * 64 : bx * 64 + 64])
            T.wait(work)

    artifact = export_source(mesh, backend="aiv_ub_mem_mesh")
    assert artifact.mesh_shape == (2, 2)
    assert artifact.blocks == 2
    assert ".Get(" in artifact.source
    assert ".Wait(" in artifact.source


def test_window_get_and_channel_read_have_different_visibility():
    @T.prim_func
    def read_both(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            target = T.remote(src, peer=1)
            w = T.get(target, dst)
            T.wait(w)
            ch = T.channel(1)
            r = T.read(ch, target, dst)
            T.wait(r)
            T.acquire(dst)

    source = export_source(read_both, backend="jetty").source
    assert source.count(".EnqueueRead(") == 2
    assert source.count(".WaitCompletion(") == 1
    assert source.count(".WaitTransport(") == 1
    assert source.index(".WaitCompletion(") < source.index(".WaitTransport(") < source.index(".Acquire(")


def test_channel_release_does_not_publish():
    @T.prim_func
    def publish(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32"), flag: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            ch = T.channel(1)
            w = T.write(ch, src, T.remote(dst, peer=1))
            T.release(after=w)
            n = T.notify(ch, T.remote(flag[0], peer=1), 1)
            T.wait(n)

    source = export_source(publish, backend="jetty").source
    assert source.count(".EnqueueSignal(") == 1
    assert source.index(".EnqueueWrite(") < source.index(".Release(") < source.index(".EnqueueSignal(")


def test_channel_mismatch_is_rejected():
    with pytest.raises(Exception, match="channel peer must match"):

        @T.prim_func
        def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32")):
            with T.Kernel(1):
                w = T.read(T.channel(1), T.remote(src, peer=0), dst)
                T.wait(w)


def test_explicit_queue_commits_one_batch_and_wait_does_not_acquire():
    @T.prim_func
    def both(src: T.Tensor((128,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            q = T.queue(0, owner=0)
            ch = T.channel(1, queue=q)
            r = T.enqueue_read(ch, T.remote(src[:64], peer=1), dst[:64])
            s = T.enqueue_read(ch, T.remote(src[64:], peer=1), dst[64:])
            T.commit(q)
            T.wait(r)
            T.wait(s)
            T.acquire(dst)

    source = export_source(both, backend="jetty").source
    assert source.count(".EnqueueRead(") == 2
    assert source.count(".PublishBatch(") == 1
    assert ".WaitCompletion(" not in source
    assert source.index(".PublishBatch(") < source.index(".WaitTransport(") < source.index(".Acquire(")


def test_queue_batch_cannot_be_published_by_an_automatic_submit():
    @T.prim_func
    def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            q = T.queue(0, owner=0)
            ch = T.channel(1, queue=q)
            r = T.enqueue_read(ch, T.remote(src, peer=1), dst)
            w = T.get(T.remote(src, peer=1), dst)
            T.commit(q)
            T.wait(r)
            T.wait(w)

    with pytest.raises(ValueError, match="contiguous enqueue/commit"):
        export_source(bad, backend="jetty")


def test_rejects_unbound_queue_and_unsupported_owner():
    with pytest.raises(NotImplementedError, match="AIV 0"):
        T.queue(0, owner=1)
    with pytest.raises(Exception, match="bound to a T.queue"):

        @T.prim_func
        def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32")):
            with T.Kernel(1):
                T.enqueue_read(T.channel(1), T.remote(src, peer=1), dst)


def test_v2_ep2_litmus_reuses_existing_host_abi():
    from examples.ascend.p0_communication.jetty_v2_protocol import jetty_protocol

    art = export_source(jetty_protocol, backend="jetty")
    assert art.device_params == ("Flag", "Inbox", "Out", "Pull", "Src")
    assert art.source.count(".PublishBatch(") == 2
    assert art.source.count(".WaitCompletion(") == 1
    assert art.source.count(".WaitTransport(") == 4


def test_signal_sample_and_quiet_do_not_acquire_payload():
    @T.prim_func
    def observe(flag: T.Tensor((1,), "uint64"), out: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            T.quiet()
            out[0] = T.read_signal(flag[0])

    src = export_source(observe, backend="jetty").source
    assert ".Quiet(-1)" in src
    assert src.count(".ReadSignal(") == 1
    assert ".Acquire(" not in src
    assert ".PollGeneration(" not in src
    assert ".Publish(" not in src


def test_commit_rejects_old_work_argument_form():
    with pytest.raises(TypeError, match="expects a T.queue handle"):
        T.commit(object())
