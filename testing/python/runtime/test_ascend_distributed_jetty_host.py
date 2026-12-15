import pytest

import tilelang

from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed import _jetty


class FakeNative:
    def __init__(self, library):
        self.calls = []
        self.memory = bytearray(65536)
        self.last_layout = None
        self.open_status = 0

    check = staticmethod(_jetty._Native.check)

    def record(self, call):
        self.calls.append(call)
        return 0

    def open_world(self, rank, world, root, length, size, out):
        assert 0 <= rank < world
        out._obj.value = 7
        self.record("open")
        return self.open_status

    def prepare_channels(self, handle, outgoing, incoming):
        self.routes = (outgoing, incoming)
        return self.record("prepare")

    def connect_channels(self, handle):
        return self.record("connect")

    def close(self, handle):
        return self.record("close")

    def sync(self, handle, timeout_ms):
        return self.record("sync")

    def load(self, handle, elf, size, symbol):
        return self.record("load")

    def launch(self, handle, offsets, sizes, count):
        self.last_layout = tuple(zip(offsets, sizes, strict=True))
        return self.record("launch")

    def copy(self, handle, offset, host, size, upload):
        if upload:
            self.memory[offset : offset + size] = host.raw
        else:
            host.raw = bytes(self.memory[offset : offset + size])
        return self.record("copy")


@pytest.fixture
def configure(monkeypatch):
    monkeypatch.setattr(dist, "_world", None)
    monkeypatch.setattr(dist, "_launch", None)
    native = FakeNative(None)
    monkeypatch.setattr(_jetty, "_Native", lambda path: native)
    dist.configure_hccl(rank=0, world_size=2, root_info=bytes(dist.ROOT_INFO_BYTES))
    return native


def config(agree=lambda tag, value: (value, value), **kwargs):
    return dist.InitConfig("ubc_ctp", "hccl_comm", "per_peer", "test.so", agree, **kwargs)


def test_public_ctp_lifecycle(configure, tmp_path):
    dist.init(config=config(workspace_bytes=256))
    signal = dist.alloc_signal((1,))
    data = dist.alloc_window((3,), "float32")
    assert (signal.offset, data.offset) == (0, 64)
    with pytest.raises(MemoryError):
        dist.alloc_window((64,), "int32")
    signal.copy_from(b"\0" * 8)
    assert signal.to_bytes() == b"\0" * 8
    elf = tmp_path / "fixture.aibin"
    elf.write_bytes(b"fake")
    kernel = dist.JettyKernel(elf, (((1,), "uint64"), ((3,), "float32")))
    with pytest.raises(ValueError, match="ABI"):
        dist.launch(kernel, data, signal)
    first = dist.launch(kernel, signal, data)
    with pytest.raises(RuntimeError, match="pending"):
        dist.launch(kernel, signal, data)
    assert configure.last_layout == ((0, 8), (64, 12))
    dist.wait(first)
    dist.wait(first)
    dist.launch(kernel, signal, data)
    dist.finalize()  # Drains before native context teardown.
    assert configure.calls == ["open", "copy", "copy", "prepare", "connect", "load", "launch", "sync", "launch", "sync", "close"]
    with pytest.raises(ValueError, match="another"):
        dist.wait(first)
    with pytest.raises(RuntimeError, match="closed"):
        data.to_bytes()


def test_config_fails_without_fallback(configure):
    with pytest.raises(NotImplementedError, match="per_aiv_shared"):
        dist.init(config=dist.InitConfig("ubc_ctp", "hcomm_endpoint", "per_aiv_shared"))
    assert configure.calls == []
    assert dist._world is None


def test_remote_config_disagreement_before_create(configure):
    with pytest.raises(RuntimeError, match="disagree at config"):
        dist.init(config=config(lambda tag, value: (value, "not the same")))
    assert configure.calls == []


def test_init_unwinds_registered_native_state(configure):
    configure.open_status = 19
    with pytest.raises(RuntimeError, match="native status 19"):
        dist.init(config=config())
    assert configure.calls == ["open", "close"]
    assert dist._world is None


def test_launch_layout_disagreement_never_enqueues(configure, tmp_path):
    def allgather(tag, value):
        return (value, ()) if tag == "launch" else (value, value)

    dist.init(config=config(allgather))
    data = dist.alloc_window((16,), "int32")
    elf = tmp_path / "fixture.aibin"
    elf.write_bytes(b"fake")
    kernel = dist.JettyKernel(elf, (((16,), "int32"),))
    with pytest.raises(RuntimeError, match="disagree at launch"):
        dist.launch(kernel, data)
    dist.close(data)
    with pytest.raises(ValueError, match="live window"):
        dist.launch(kernel, data)
    dist.finalize()
    assert configure.calls == ["open", "close"]


def test_explicit_context(configure, tmp_path):
    ctx = dist.init(config=config())
    signal = dist.alloc_signal((1,), ctx=ctx)
    data = dist.alloc_window((16,), "int32", ctx=ctx)
    elf = tmp_path / "fixture.aibin"
    elf.write_bytes(b"fake")
    kernel = dist.JettyKernel(elf, (((1,), "uint64"), ((16,), "int32")))
    dist.wait(dist.launch(kernel, signal, data, ctx=ctx))
    dist.finalize(ctx=ctx)
    assert configure.calls == ["open", "prepare", "connect", "load", "launch", "sync", "close"]


def test_local_failure_blocks_both_ranks_before_binary_load(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace

    natives = [FakeNative(None) for _ in range(2)]
    barrier = Barrier(2, timeout=4)
    values = [None, None]

    def allgather(rank, tag, value):
        values[rank] = (tag, value)
        barrier.wait()
        assert all(k == tag for k, _ in values)
        snapshot = [v for _, v in values]
        barrier.wait()
        return snapshot

    adapters = iter(natives)
    monkeypatch.setattr(_jetty, "_Native", lambda _: next(adapters))
    elf = tmp_path / "test.aibin"
    elf.write_bytes(b"fixture")
    kernel = dist.JettyKernel(elf, (((16,), "int32"),))

    def run(rank):
        local = SimpleNamespace(rank=rank, size=2, root_info=bytes(dist.ROOT_INFO_BYTES))
        w = _jetty._JettyWorld(local, config(lambda tag, value: allgather(rank, tag, value)), None)
        data = w.allocate((16 if rank == 0 else 8,), "int32")
        with pytest.raises(RuntimeError, match="disagree at preflight"):
            w.launch(kernel, (data,))
        w.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, (0, 1))) == [None, None]
    assert [n.calls for n in natives] == [["open", "close"], ["open", "close"]]


def test_default_adapter_and_in_memory_launch(configure):
    ctx = dist.init(config=dist.InitConfig("ubc_ctp", "hccl_comm", "per_peer", rendezvous=lambda tag, value: (value, value)))
    assert ctx.config.library is None
    buf = dist.alloc_window((16,), "int32", ctx=ctx)
    kernel = dist.JettyKernel(b"image", (((16,), "int32"),))
    try:
        with pytest.raises(ValueError, match="does not match context size"):
            dist.launch(dist.JettyKernel(b"fixed", kernel.windows, world_size=4), buf, ctx=ctx)
        dist.wait(dist.launch(kernel, buf, ctx=ctx))
    finally:
        dist.finalize(ctx=ctx)
    assert configure.calls == ["open", "prepare", "connect", "load", "launch", "sync", "close"]


@pytest.mark.parametrize("drain_status", [0, 9])
def test_jetty_pair_keeps_pending_work_after_partial_submit(configure, drain_status):
    def bind(*args):
        return configure.record("bind-pair")

    def submit(*args):
        configure.record("comm-submitted")
        return 17  # The second launch failed after communication was queued.

    def sync(*args):
        configure.record("sync")
        return drain_status

    configure.bind_pair = bind
    configure.launch_pair = submit
    configure.sync = sync
    ctx = dist.init(config=config())
    win = dist.alloc_window((8,), "int32", ctx=ctx)
    image = dist.JettyKernel(b"fake", (((8,), "int32"),))
    issue = ctx.prepare_pair(image, (win,), image, (win,), blocks=8)

    with pytest.raises(RuntimeError, match="launch pair"):
        issue()
    assert ctx.failed and ctx.work is not None and not ctx.work.done
    with pytest.raises(RuntimeError, match="closed or failed"):
        dist.close(win)
    if drain_status:
        with pytest.raises(RuntimeError, match="drain before close"):
            dist.finalize(ctx=ctx)
        assert "close" not in configure.calls and ctx.work is not None
        configure.sync = lambda *args: configure.record("retry-sync")
    dist.finalize(ctx=ctx)
    expected = ["open", "prepare", "connect", "load", "bind-pair", "comm-submitted", "sync"]
    if drain_status:
        expected.append("retry-sync")
    assert configure.calls == [*expected, "close"]


def test_legacy_queue_policy_opens_without_channels(configure):
    dist.configure_hccl(rank=7, world_size=8, root_info=bytes(dist.ROOT_INFO_BYTES))

    def gather(tag, value):
        return (value,) * 8

    ctx = dist.init(config=dist.InitConfig("ubc_ctp", "hccl_comm", "ring_next", "test.so", gather))
    assert (ctx.rank, ctx.size) == (7, 8)
    dist.finalize(ctx=ctx)
    assert configure.calls == ["open", "close"]


def test_jetty_kernel_reuse_across_domains(configure, monkeypatch):
    from tilelang.ascend import language as T
    from tilelang.ascend.distributed import codegen

    sources = []

    def compile_image(artifact, *, experimental_jetty):
        assert artifact.backend == "jetty" and experimental_jetty
        assert artifact.device_params == ("Dst", "Src")
        sources.append(artifact.source)
        return b"test-image"

    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-3510")

    @tilelang.jit(target="ascend", execution_backend="jetty", pass_configs={"tl.ascend.experimental_jetty": True})
    def make_kernel():
        @T.prim_func
        def read_next(Src: T.Tensor((8,), "int32"), Dst: T.Tensor((8,), "int32")):
            with T.Kernel(1):
                T.wait(T.get(T.remote(Src[:], peer=(T.rank() + 1) % T.world_size()), Dst[:]))

        return read_next

    monkeypatch.setattr(codegen, "compile_device", compile_image)
    kernel = make_kernel()
    assert isinstance(kernel, tilelang.JITKernel)
    assert configure.calls == []
    for size, outgoing in ((2, 0), (4, 2)):
        dist.configure_hccl(rank=1, world_size=size, root_info=bytes(dist.ROOT_INFO_BYTES))
        ctx = dist.init(config=config(lambda _, value, size=size: (value,) * size))
        try:
            src = dist.alloc_window((8,), "int32", ctx=ctx)
            dst = dist.alloc_window((8,), "int32", ctx=ctx)
            assert configure.calls[-1] == "open"
            dist.wait(dist.launch(kernel, src, dst, ctx=ctx))
            assert configure.routes == (outgoing, 0)
            assert configure.last_layout == ((dst.offset, dst.nbytes), (src.offset, src.nbytes))
        finally:
            dist.finalize(ctx=ctx)
    assert len(sources) == 1 and "tl_p0_context.WorldSize()" in sources[0]
    assert configure.calls.count("launch") == 2


def test_pair_and_reverse_peer_routes():
    from tilelang.ascend import language as T
    from tilelang.ascend.transform.distributed_jetty import collect_jetty_peers, resolve_jetty_peers

    def peers(destination):
        @T.prim_func
        def read_peer(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
            with T.Kernel(1):
                T.wait(T.get(T.remote(A[:], peer=destination(T.rank(), T.world_size())), B[:]))

        return collect_jetty_peers(read_peer)

    pair = peers(lambda rank, size: rank ^ 1)
    reverse = peers(lambda rank, size: (rank + size - 1) % size)
    assert resolve_jetty_peers(pair, 4) == (1, 0, 3, 2)
    assert resolve_jetty_peers(reverse, 4) == (3, 0, 1, 2)
    with pytest.raises(ValueError, match="one outgoing"):
        resolve_jetty_peers(pair + reverse, 4)


def test_channel_preflight_failure_prevents_acquire(configure):
    def gather(tag, value):
        return (value, "missing link") if tag == "prepare-channels" else (value, value)

    ctx = dist.init(config=config(gather))
    try:
        win = dist.alloc_window((8,), "int32", ctx=ctx)
        image = dist.JettyKernel(b"fake", (((8,), "int32"),))
        with pytest.raises(RuntimeError, match="missing link"):
            dist.launch(image, win, ctx=ctx)
        assert configure.calls == ["open", "prepare"]
    finally:
        dist.finalize(ctx=ctx)
