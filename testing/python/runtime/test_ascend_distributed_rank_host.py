"""Rank-local host contracts, with no HCCL initialization or accelerator use."""

import sys
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed._kernel import AivCommKernel
from tilelang.ascend.distributed import _runtime as runtime


class Native:
    """Only implement calls permitted for a borrowed rank."""

    device_id = 5
    stream = 11
    next_ptr = 2**30
    ready = False
    fail_record = False

    def __init__(self):
        self.records, self.submits, self.suffixes = [], [], []
        self.live, self.events, self.waits, self.syncs = {}, {}, [], []

    def ctp_queue_ids(self, handle):
        return (handle * 64, handle * 128)

    def record_size(self, size):
        return 264 + 16 * size * 8

    def get_device(self, out):
        out._obj.value = self.device_id

    def capacity(self, dev, kind, out):
        assert dev == 5
        out._obj.value = 32

    def alloc(self, out, size, mode):
        self.next_ptr += 4096
        out._obj.value = self.next_ptr
        self.live[self.next_ptr] = size

    def free(self, ptr):
        del self.live[ptr]

    def write_record(self, ptr, rank, size, count, local, lengths, peers):
        assert ptr in self.live
        self.records.append((rank, size, tuple(local), tuple(lengths), tuple(peers)))

    def copy(self, ptr, size, table, length, kind):
        offset = self.record_size(self.records[-1][1])
        assert self.live[ptr - offset] == offset + size
        self.suffixes.append(tuple(table))

    def invoke(self, device, stream, pointers, record):
        assert device == self.device_id and record in self.live
        self.submits.append((stream, (*pointers, record)))

    def event(self, out):
        self.alloc(out, 0, None)
        self.events[out._obj.value] = None

    def record_event(self, event, stream):
        if self.fail_record:
            raise RuntimeError("event record failed")
        self.events[event] = stream

    def query_event(self, event, out):
        assert event in self.events
        out._obj.value = int(self.ready)

    def wait_event(self, event):
        self.waits.append(self.events[event])

    def destroy_event(self, event):
        del self.events[event]
        self.free(event)

    def sync(self, stream, timeout):
        self.syncs.append(stream)


class Tensor:
    def __init__(self, ptr, dtype="float32", shape=(8,)):
        self.ptr, self.dtype, self.shape = ptr, dtype, shape
        self.device = SimpleNamespace(type="npu", index=5)

    def is_contiguous(self):
        return True

    def element_size(self):
        return {"float32": 4, "uint64": 8, "uint8": 1}[self.dtype]

    def data_ptr(self):
        return self.ptr


def group(rank=1):
    return SimpleNamespace(rank=lambda: rank, size=lambda: 2)


def kernel(native):
    return AivCommKernel(
        (2,), 2, ("Y", "X"), (1,), native.invoke, (("X", (8,), "float32"), ("Y", (8,), "float32")), frozenset({"X"}), False
    )


@pytest.fixture
def native(monkeypatch):
    fake = Native()
    monkeypatch.setattr(runtime, "_Native", lambda _: fake)
    yield fake
    fake.device_id = 5
    for context in tuple(dist._bindings):
        dist.finalize(ctx=context)
    assert not fake.live and not fake.events


def test_async_rank_reuses_mapping_and_borrows_current_stream(native):
    ctx = dist.bind(group=group(), mesh_shape=(2,), current_stream=lambda: native.stream)
    owner = Tensor(2048)
    retained = weakref.ref(owner)
    x = dist.bind_window(ctx, Tensor(1024), peer_ptrs=(4096, 1024), owner=owner)
    del owner
    k = kernel(native)
    y = Tensor(8192)
    output = weakref.ref(y)
    first = k(x, y, ctx=ctx)
    del y
    native.stream = 12
    k(x, Tensor(16384), ctx=ctx)
    k(x, Tensor(32768), ctx=ctx, stream=13)
    assert retained() is not None and output() is not None
    assert not native.waits and not native.syncs
    assert [s for s, _ in native.submits] == [11, 12, 13]
    assert native.records == [(1, 2, (0, 1024), (0, 32), (0, 0, 4096, 0))]
    assert native.submits[0][1][:-1] == (1024, 8192)
    with pytest.raises(RuntimeError, match="still in use"):
        dist.close(x)
    dist.wait(first)
    dist.wait(first)
    assert native.waits == [11] and output() is None
    dist.finalize(ctx=ctx)
    dist.finalize(ctx=ctx)
    assert native.waits == [11, 12, 13] and retained() is None
    with pytest.raises(RuntimeError, match="closed"):
        k(x, Tensor(8192), ctx=ctx)


def test_large_group_tables(native):
    rank, size = 17, 32
    group = SimpleNamespace(rank=lambda: rank, size=lambda: size)
    bases = tuple(4096 * (p + 1) for p in range(size))
    rows = tuple(tuple(0 if p == rank else 1 + lane * size + p for p in range(size)) for lane in range(2))
    arena = Tensor(bases[rank], "uint8", (1024,))
    comm = dist.CommRW(arena=arena, peer_ptrs=bases, handles=rows)
    ctx = dist.bind(group=group, mesh_shape=(size,), commrw=comm)
    peers = tuple(base + 64 for base in bases)
    x = dist.bind_window(ctx, Tensor(peers[rank]), peer_ptrs=peers)
    k = replace(kernel(native), mesh_shape=(size,), protocols=("ub_mem", "ub_ctp"), lanes=2)
    dist.wait(k(x, Tensor(262144), ctx=ctx, stream=11))
    (record,) = native.records
    assert record[:2] == (rank, size)
    assert record[-1][size:] == peers[:rank] + (0,) + peers[rank + 1 :]
    assert native.suffixes == [(bases[rank], *bases, *rows[0], *rows[1])]


def test_context_and_address_validation(native):
    ctx = dist.bind(group=group(), mesh_shape=(2,))
    other = dist.bind(group=group(0), mesh_shape=(2,))
    with pytest.raises(RuntimeError, match="bound ranks"):
        dist.init_mesh((0, 1), (2,))
    with pytest.raises(ValueError, match="group rank"):
        dist.bind_window(ctx, Tensor(1024), peer_ptrs=(1024, 2048))
    with pytest.raises(ValueError, match="aligned"):
        dist.bind_window(ctx, Tensor(1024), peer_ptrs=(123, 1024))
    with pytest.raises(ValueError, match="peer_ptrs"):
        dist.bind_window(ctx, Tensor(1024))
    t = Tensor(1024)
    x = dist.bind_window(ctx, t, peer_ptrs=(2048, 1024))
    k, y = kernel(native), Tensor(4096)
    with pytest.raises(ValueError, match="foreign"):
        k(x, y, ctx=other, stream=1)
    with pytest.raises(ValueError, match="bound window"):
        k(t, y, ctx=ctx, stream=1)
    with pytest.raises(ValueError, match="Overlapping"):
        k(x, t, ctx=ctx, stream=1)
    with pytest.raises(ValueError, match="another device"):
        k(x, y, ctx=ctx, stream=SimpleNamespace(device=SimpleNamespace(type="npu", index=4)))
    t.ptr += 32
    with pytest.raises(ValueError, match="address"):
        k(x, y, ctx=ctx, stream=1)
    native.device_id = 4
    with pytest.raises(RuntimeError, match="bound NPU"):
        k(x, y, ctx=ctx, stream=1)
    assert not native.submits


def test_hybrid_addresses_and_channel_ownership(native):
    commrw = dist.CommRW(arena=Tensor(1024, "uint8", (1024,)), peer_ptrs=(8192, 1024), handles=(44, 0))
    ctx = dist.bind(group=group(), mesh_shape=(2,), commrw=commrw)
    with pytest.raises(ValueError, match="already bound"):
        dist.bind(group=group(), mesh_shape=(2,), commrw=commrw)
    x = dist.bind_window(ctx, Tensor(1152), peer_ptrs=(4224, 1152))
    with pytest.raises(ValueError, match="uint64"):
        dist.bind_window(ctx, Tensor(1024), signal=True)
    signal = dist.bind_window(ctx, Tensor(1024, "uint64"), peer_ptrs=(4096, 1024), signal=True)
    k = replace(
        kernel(native),
        blocks=1,
        protocols=("ub_mem", "ub_ctp"),
        window_params=(0, 1),
        _signals=(0,),
        _remote=frozenset({"X", "Y"}),
        _parameters=(("X", (8,), "float32"), ("Y", (8,), "uint64")),
    )
    with pytest.raises(ValueError, match="registered arena"):
        k(x, Tensor(8192, "uint64"), ctx=ctx, stream=3)
    with pytest.raises(ValueError, match="signal binding"):
        k(x, dist.bind_window(ctx, Tensor(1024, "uint64")), ctx=ctx, stream=3)
    k(x, signal, ctx=ctx, stream=3)
    k(x, signal, ctx=ctx, stream=3)
    assert native.records == [(1, 2, (1024, 1152), (64, 32), (4096, 1, 4224, 0))]
    (suffix,) = native.suffixes
    assert suffix == (1024, 8192, 1024, 44, 0)
    with pytest.raises(RuntimeError, match="CommRW queue"):
        k(x, signal, ctx=ctx, stream=4)
    native.ready = True
    k(x, signal, ctx=ctx, stream=4)
    assert len(native.events) == 1 and not native.waits
    dist.close(signal)
    with pytest.raises(ValueError, match="closed"):
        k(x, signal, ctx=ctx, stream=4)


def test_failure_keeps_buffers_until_drain(native):
    ctx = dist.bind(group=group(), mesh_shape=(2,))
    x = dist.bind_window(ctx, Tensor(1024), peer_ptrs=(4096, 1024))
    k = kernel(native)
    native.fail_record = True
    with pytest.raises(RuntimeError, match="event record failed"):
        k(x, Tensor(2048), ctx=ctx, stream=17)
    assert native.live and native.events
    dist.finalize(ctx=ctx)
    assert native.syncs == [17] and not native.live


@pytest.fixture
def compiler(monkeypatch, native):
    from tvm_ffi import get_raw_stream
    from tilelang.ascend import backend
    from tilelang.ascend.distributed import codegen
    from tilelang.ascend.kernel_cache import AscendTVMFFIKernelCache
    from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

    def execute(*args):
        stream = get_raw_stream(tilelang.tvm.runtime.device("ext_dev", native.device_id))
        native.invoke(native.device_id, stream, tuple(arg.value for arg in args[:-1]), args[-1])

    # Keep the fake module in this test's memory cache only.
    cache = AscendTVMFFIKernelCache()
    monkeypatch.setattr(cache, "_memory_cache", {})
    monkeypatch.setattr(cache, "supports_disk_cache", False)
    monkeypatch.setattr(codegen.bisheng, "get_bisheng_version", lambda: "mock")
    monkeypatch.setattr(tilelang.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(codegen, "compile_options", lambda *_: [])
    monkeypatch.setattr(backend, "_compile_aibin_with_cache", lambda *_args, **_kwargs: bytearray(64))
    monkeypatch.setattr(TVMFFIKernelAdapter, "_get_executable", lambda self: execute)


def test_peer_add_binds_framework_window(native, compiler):
    from examples.ascend.distributed.peer_add import pull_add

    k = tilelang.compile(pull_add, target="ascend", execution_backend="tvm_ffi")
    ctx = dist.bind(group=group(0), mesh_shape=(2,))
    dist_source = k.artifact.communication
    assert dist_source.protocols == ("ub_mem",) and dist_source.blocks == 4
    x = dist.bind_window(ctx, Tensor(4096, shape=(4, 64)), peer_ptrs=(4096, 8192))
    y = Tensor(16384, shape=(4, 64))
    for _ in range(2):
        dist.wait(k(x, y, ctx=ctx, stream=9))
    assert native.records[0][:2] == (0, 2)
    assert [(stream, args[:2]) for stream, args in native.submits] == [(9, (4096, 16384))] * 2


def test_ctp_uses_registered_arena_and_current_torch_stream(native, compiler, monkeypatch):
    from examples.ascend.distributed.reduce_scatter import reduce_scatter

    stream = SimpleNamespace(device=SimpleNamespace(type="npu", index=5), npu_stream=31)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: stream)))
    comm = dist.CommRW(arena=Tensor(1024, "uint8", (2048,)), peer_ptrs=(8192, 1024), handles=(44, 0))
    ctx = dist.bind(group=group(), mesh_shape=(2,), commrw=comm)
    k = tilelang.compile(reduce_scatter, target="ascend", execution_backend="tvm_ffi")
    assert k.artifact.communication.protocols == ("ub_ctp",)
    x = dist.bind_window(ctx, Tensor(1088, shape=(4, 64)))
    inbox = dist.bind_window(ctx, Tensor(2112, shape=(2, 64)))
    y = Tensor(4096, shape=(2, 64))
    dist.wait(k(x, inbox, y, ctx=ctx))
    stream.npu_stream = 32
    k(x, inbox, y, ctx=ctx)
    assert [s for s, _ in native.submits] == [31, 32]
    assert len(native.records) == 1 and native.suffixes[0][0] == 1024
    comm.arena.ptr += 32
    with pytest.raises(ValueError, match="arena changed"):
        k(x, inbox, y, ctx=ctx)


def test_jit_rebinds_commrw(native, compiler):
    from examples.ascend.distributed.reduce_scatter import reduce_scatter

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def exchange():
        return reduce_scatter

    kernel = exchange()
    assert tilelang.compile(reduce_scatter, target="ascend", execution_backend="tvm_ffi") is kernel
    dist_source = kernel.artifact.communication
    assert dist_source.protocols == ("ub_ctp",) and dist_source.lanes == 1
    assert kernel.get_kernel_source() == dist_source.source
    for base, handle in ((1024, 44), (4096, 55)):
        comm = dist.CommRW(arena=Tensor(base, "uint8", (2048,)), peer_ptrs=(8192, base), handles=(handle, 0))
        ctx = dist.bind(group=group(), mesh_shape=dist_source.mesh_shape, commrw=comm)
        x = dist.bind_window(ctx, Tensor(base + 64, shape=(4, 64)))
        inbox = dist.bind_window(ctx, Tensor(base + 1088, shape=(2, 64)))
        dist.wait(kernel(x, inbox, Tensor(16384, shape=(2, 64)), ctx=ctx, stream=11))
        assert native.suffixes[-1][3] == handle and native.suffixes[-1][0] == base
        dist.finalize(ctx=ctx)
    assert exchange() is kernel


def test_changed_mapping_is_not_reused_while_in_flight(native):
    ctx = dist.bind(group=group(), mesh_shape=(2,))
    k = kernel(native)
    for i in range(40):
        x = dist.bind_window(ctx, Tensor(1024 + 32 * i), peer_ptrs=(4096 + 32 * i, 1024 + 32 * i))
        k(x, Tensor(8192 + 32 * i), ctx=ctx, stream=2)
    assert len({args[-1] for _, args in native.submits}) == 40
    assert all(args[-1] in native.live for _, args in native.submits)
    native.ready = True
    dist.close(x)
    assert len(ctx._records) <= 32 and not native.events


def test_rank_lane_table(native, compiler):
    from examples.ascend.distributed.exchange_rows import exchange_rows

    kernel = tilelang.compile(exchange_rows, target="ascend", execution_backend="tvm_ffi")
    assert kernel.artifact.communication.lanes == 32

    def bind(count):
        comm = dist.CommRW(
            arena=Tensor(1024, "uint8", (65536,)), peer_ptrs=(81920, 1024), handles=tuple((100 + i, 0) for i in range(count))
        )
        return dist.bind(group=group(), mesh_shape=(2,), commrw=comm)

    few = bind(8)
    with pytest.raises(ValueError, match="32 independent"):
        kernel(ctx=few, stream=1)
    assert not native.submits
    dist.finalize(ctx=few)
    ctx = bind(32)
    x = dist.bind_window(ctx, Tensor(1024, shape=(32, 128)))
    y = dist.bind_window(ctx, Tensor(17408, shape=(32, 128)))
    ready = dist.bind_window(ctx, Tensor(33792, "uint64", (32, 8)), signal=True)
    step = dist.bind_window(ctx, Tensor(35840, "uint64", (8,)), signal=True)
    dist.wait(kernel(x, y, ready, step, ctx=ctx, stream=1))
    (table,) = native.suffixes
    assert table[:3] == (1024, 81920, 1024)
    assert table[3::2] == tuple(range(100, 132))
    assert table[4::2] == (0,) * 32
    assert len(native.submits) == 1


@pytest.mark.parametrize("conflict", ["handle", "SQ", "CQ"])
def test_reject_shared_physical_resources(native, conflict):
    if conflict == "SQ":
        native.ctp_queue_ids = lambda h: (111, h)
    if conflict == "CQ":
        native.ctp_queue_ids = lambda h: (h, 222)
    comm = dist.CommRW(
        arena=Tensor(1024, "uint8", (2048,)), peer_ptrs=(8192, 1024), handles=((44, 0), (44 if conflict == "handle" else 45, 0))
    )
    with pytest.raises(ValueError, match=conflict):
        dist.bind(group=group(), mesh_shape=(2,), commrw=comm)
    assert not native.submits
