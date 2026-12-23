import ctypes as C
from dataclasses import replace

import numpy as np
import pytest

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed import _mesh as m
from tilelang.testing import without_kernel_cache


class Fake:
    def record_size(self, size):
        return 264 + 16 * size * 8

    def __init__(self):
        self.calls = []
        self.dev = None
        self.ptr = 9000
        self.fail_sync = False
        self.fail_device = None

    def init(self, _):
        self.calls.append("init")

    def finalize(self):
        self.calls.append("finalize")

    def physical(self, dev, out):
        out._obj.value = dev + 100

    def device(self, dev):
        self.dev = dev

    def comm_init(self, size, devices, comms):
        for i in range(size):
            comms[i] = i + 1

    def rank(self, comm, out):
        out._obj.value = comm - 1

    def size(self, comm, out):
        out._obj.value = 2

    def capacity(self, dev, kind, out):
        out._obj.value = {102: 28, 201: 56}[kind]

    def _allocate(self, out):
        self.ptr += 32
        out._obj.value = self.ptr

    def stream(self, out):
        self._allocate(out)

    def alloc(self, out, nbytes, mode):
        self._allocate(out)

    def windows(self, comm, rank, size):
        return (1024 if rank == 0 else 2048), 128, ((0, 2048) if rank == 0 else (1024, 0))

    def write_record(self, record, rank, size, count, addresses, sizes, peers):
        self.calls.append(("record", rank, tuple(addresses), tuple(sizes), tuple(peers)))

    def invoke(self, device, stream, pointers, record):
        assert self.dev == device
        if device == self.fail_device:
            raise RuntimeError("device launch failed")
        self.calls.append(("submit", device, (*pointers, record)))

    def sync(self, stream, timeout):
        self.calls.append(("sync", self.dev))
        if self.fail_sync:
            raise RuntimeError("stream timeout")

    def copy(self, dst, maxbytes, src, nbytes, mode):
        assert maxbytes == nbytes

    def free(self, ptr):
        self.calls.append(("free", self.dev, ptr))

    def destroy_stream(self, ptr):
        self.calls.append(("destroy", self.dev, ptr))

    def comm_destroy(self, ptr):
        self.calls.append(("comm_destroy", self.dev, ptr))


@pytest.fixture
def live(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(m, "_Native", lambda _: fake)
    mesh = dist.init_mesh([2, 0], (2,), library="fake")
    try:
        yield mesh, fake
    finally:
        fake.fail_sync = False
        dist.finalize(mesh=mesh)


def kernel(fake):
    return m.AivCommKernel(
        (2,),
        28,
        ("out", "source"),
        (0, 1),
        fake.invoke,
        (("source", (8,), "int32"), ("out", (8,), "int32")),
        frozenset({"source"}),
        True,
    )


@without_kernel_cache()
def test_jit_checks_mesh_at_launch(live, monkeypatch):
    from tilelang.ascend import language as T
    from tilelang.ascend import backend
    from tilelang.ascend.distributed import codegen
    from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

    mesh, fake = live
    image = b"\x7fELF\x02\x01" + bytes(10) + b"\x02\x00" + bytes(46)
    monkeypatch.setattr(codegen, "compile_options", lambda *_: [])
    monkeypatch.setattr(backend, "_compile_aibin_with_cache", lambda *_args, **_kwargs: bytearray(image))
    monkeypatch.setattr(TVMFFIKernelAdapter, "_get_executable", lambda self: lambda *args: fake.calls.append(("submit", fake.dev)))

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def make(shape, blocks):
        @T.prim_func
        def copy(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
            with T.Kernel(blocks, mesh=shape) as (rank, bx):
                tile = T.alloc_shared((8,), "int32")
                T.copy(T.remote(A[:], peer=1 - rank), tile)
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                T.copy(tile, B[:])

        return copy

    src = dist.alloc_window((8,), "int32", ctx=mesh)
    dst = dist.alloc_local((8,), "int32", mesh=mesh)
    wrong_mesh = make((4,), 1)
    with pytest.raises(ValueError, match="does not match runtime mesh"):
        wrong_mesh(src, dst, ctx=mesh)
    monkeypatch.setattr(mesh, "_limits", ((1, 1), (1, 1)))
    too_many_blocks = make(mesh.shape, 2)
    with pytest.raises(ValueError, match="capacity"):
        too_many_blocks(src, dst, ctx=mesh)
    assert not any(c[0] == "submit" for c in fake.calls)
    k = make(mesh.shape, 1)
    for _ in range(2):
        dist.wait(k(src, dst, ctx=mesh))
    assert [c for c in fake.calls if c[0] == "submit"] == [("submit", 2), ("submit", 0)] * 2


def test_window_address_and_real_device_parameter_order(live):
    mesh, fake = live
    pad = dist.alloc_window((8,), "int32", mesh=mesh)
    data = dist.alloc_window((8,), "int32", mesh=mesh)
    out = dist.alloc_local((8,), "int32", mesh=mesh)
    for rank in range(2):
        data.copy_from(rank, np.zeros(8, np.int32))
    k = kernel(fake)
    request = k(data, out, ctx=mesh)
    records = [c for c in fake.calls if isinstance(c, tuple) and c[0] == "record"]
    assert records == [
        ("record", 0, (out._pointers[0], 1056), (32, 32), (0, 0, 0, 2080)),
        ("record", 1, (out._pointers[1], 2080), (32, 32), (0, 0, 1056, 0)),
    ]
    submit = [c for c in fake.calls if isinstance(c, tuple) and c[0] == "submit"]
    assert [(c[1], c[2][:2]) for c in submit] == [(2, (1056, out._pointers[0])), (0, (2080, out._pointers[1]))]
    assert not any(isinstance(c, tuple) and c[0] == "sync" for c in fake.calls)
    with pytest.raises(RuntimeError, match="Wait"):
        data.copy_from(0, np.zeros(8, np.int32))
    with pytest.raises(RuntimeError, match="Wait"):
        dist.close(data)
    dist.wait(request)
    dist.wait(request)
    assert fake.calls[-2:] == [("sync", 2), ("sync", 0)]
    dist.close(pad)
    assert dist.alloc_window((8,), "int32", mesh=mesh)._offset == 0


def test_preflight_refusals(live):
    mesh, fake = live
    with pytest.raises(TypeError, match="dtype"):
        dist.alloc_window((1,), ctx=mesh)
    with pytest.raises(NotImplementedError, match="UB_CTP"):
        dist.alloc_window((1,), ctx=mesh, signal=True)
    a = dist.alloc_window((8,), "int32", mesh=mesh)
    local = dist.alloc_local((8,), "int32", mesh=mesh)
    k = kernel(fake)
    with pytest.raises(ValueError, match="remote input"):
        k(local, a, ctx=mesh)
    with pytest.raises(ValueError, match="Aliased"):
        k(a, a, ctx=mesh)
    too_many_blocks = replace(k, blocks=32)
    with pytest.raises(ValueError, match="capacity"):
        too_many_blocks(a, local, ctx=mesh)
    wrong_mesh = replace(k, mesh_shape=(1, 2))
    with pytest.raises(ValueError, match="shape"):
        wrong_mesh(a, local, ctx=mesh)
    with pytest.raises(MemoryError):
        dist.alloc_window((128,), "int32", mesh=mesh)
    dist.close(a)
    with pytest.raises(ValueError, match="live allocation"):
        k(a, local, ctx=mesh)
    assert not any(isinstance(c, tuple) and c[0] == "submit" for c in fake.calls)


@pytest.mark.parametrize("partial_launch", [False, True])
def test_timeout_does_not_release_live_windows(live, partial_launch):
    mesh, fake = live
    a = dist.alloc_window((8,), "int32", mesh=mesh)
    out = dist.alloc_local((8,), "int32", mesh=mesh)
    k = kernel(fake)
    fake.fail_sync = True
    if partial_launch:
        fake.fail_device = mesh.devices[1]
        with pytest.raises(RuntimeError, match="device launch failed"):
            k(a, out, ctx=mesh)
        assert [c[1] for c in fake.calls if c[0] == "submit"] == [mesh.devices[0]]
        with pytest.raises(RuntimeError, match="only finalize"):
            k(a, out, ctx=mesh)
    else:
        work = k(a, out, ctx=mesh)
        with pytest.raises(RuntimeError, match="stream timeout"):
            dist.wait(work)
    with pytest.raises(RuntimeError, match="stream timeout"):
        dist.finalize(mesh=mesh)
    assert not any(isinstance(c, tuple) and c[0] in {"free", "destroy", "comm_destroy"} for c in fake.calls)
    fake.fail_sync = False
    dist.finalize(mesh=mesh)
    assert any(c[0] == "free" for c in fake.calls)
    assert fake.calls[-1] == "finalize"


def test_mesh_default_uses_built_adapter(monkeypatch):
    calls = []
    fake = Fake()

    def native(library):
        calls.append(library)
        return fake

    monkeypatch.setattr(m, "_Native", native)
    mesh = dist.init_mesh([2, 0], (2,))
    try:
        assert calls == [None]
    finally:
        dist.finalize(mesh=mesh)


def test_host_library_lookup_and_missing_build(monkeypatch):
    from tilelang.ascend.distributed import _host_library as host

    monkeypatch.setattr(host, "find_lib_path", lambda name: "/build/lib/lib" + name + ".so")
    assert host.host_library_path() == "/build/lib/libtilelang_ascend_distributed_host.so"

    def missing(_):
        raise RuntimeError("not built")

    monkeypatch.setattr(host, "find_lib_path", missing)
    with pytest.raises(RuntimeError, match="TILELANG_ASCEND_DISTRIBUTED_HOST=ON"):
        host.host_library_path()


def test_v3_arena_budget(monkeypatch):
    monkeypatch.setattr(m, "_Native", lambda _: Fake())
    cfg = dist.InitConfig(protocols=("ub_mem",), arena_bytes=64)
    mesh = dist.init_mesh([2, 0], (2,), config=cfg)
    try:
        x = dist.alloc_window((32,), "float16", ctx=mesh, protocols=("ub_mem",))
        assert x.nbytes == 64
        with pytest.raises(MemoryError):
            dist.alloc_window((1,), "float32", ctx=mesh)
        with pytest.raises(ValueError, match="protocol"):
            dist.alloc_window((1,), "float32", ctx=mesh, protocols=("ub_ctp",))
        dist.close(x)
        dist.alloc_window((16,), "float32", ctx=mesh)
    finally:
        dist.finalize(ctx=mesh)


def test_v3_unsupported_resources():
    with pytest.raises(ValueError, match="lane"):
        dist.init_mesh([2, 0], (2,), config=dist.InitConfig(protocols=("ub_ctp",), lanes=33))
    with pytest.raises(ValueError, match="protocols"):
        dist.init_mesh([2, 0], (2,), config=dist.InitConfig(protocols=("unknown",)))


@pytest.fixture
def ctp_mesh(monkeypatch):
    fake = Fake()
    tables = []

    def ctp_windows(comm, rank, size, lanes):
        assert lanes == 32
        local, _, peers = fake.windows(comm, rank, size)
        handles = tuple(0 if i % size == rank else 100 + i for i in range(size * lanes))
        return local, 1024, peers, handles

    fake.ctp_windows = ctp_windows
    fake.ctp_queue_ids = lambda handle: (handle * 64, handle * 128)
    fake.copy = lambda dst, count, table, nbytes, kind: tables.append(tuple(table))
    monkeypatch.setattr(m, "_Native", lambda _: fake)
    ctx = dist.init_mesh([2, 0], (2,), config=dist.InitConfig(protocols=("ub_ctp",), lanes=32))
    try:
        yield ctx, fake, tables
    finally:
        dist.finalize(ctx=ctx)


def test_signal_window(ctp_mesh):
    ctx, fake, _ = ctp_mesh
    copies = []
    fake.copy = lambda dst, count, src, nbytes, kind: copies.append((fake.dev, C.string_at(src, nbytes)))
    control = dist.alloc_window((1,), "uint64", ctx=ctx)
    assert not control._signal and not copies
    with pytest.raises(TypeError, match="uint64"):
        dist.alloc_window((1,), "int32", ctx=ctx, signal=True)
    ready = dist.alloc_window((1,), ctx=ctx, signal=True)
    assert ready._signal and ready.dtype == "uint64"
    assert copies == [(dev, bytes(8)) for dev in ctx.devices]


def test_standalone_ctp_lanes(ctp_mesh):
    ctx, fake, tables = ctp_mesh
    assert len(tables) == 2
    assert tables[0][4::2] == tuple(range(101, 164, 2))
    assert tables[1][3::2] == tuple(range(100, 164, 2))
    x = dist.alloc_window((8,), "int32", ctx=ctx)
    y = dist.alloc_window((8,), "int32", ctx=ctx)
    spec = replace(kernel(fake), blocks=32, lanes=32, protocols=("ub_ctp",), _mixed=False)
    dist.wait(spec(x, y, ctx=ctx))
    assert sum(call[0] == "submit" for call in fake.calls) == 2
