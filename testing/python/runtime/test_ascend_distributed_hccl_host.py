"""Host facade tests: deterministic native-call double, not an NPU test."""

from types import SimpleNamespace

import pytest

from tilelang.ascend import distributed as dist


class Tensor:
    def __init__(self, address, shape, dtype, device):
        self.address = address
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type="npu", index=device)

    def data_ptr(self):
        return self.address

    def is_contiguous(self):
        return True


class Native:
    def __init__(self):
        self.log = []
        self.rank = 1
        self.fail_event = False

    def device(self):
        return 3

    def init(self, rank, size, root):
        self.log.append(("init", rank, size, len(root)))
        return 55

    def identity(self, comm):
        return self.rank, 2

    def destroy(self, comm):
        self.log.append(("destroy", comm))

    def allocate(self, comm, nbytes, signal, stream):
        self.log.append(("alloc", comm, nbytes, signal, stream))
        return SimpleNamespace(pointer=1000 + len(self.log) * 8)

    def close(self, mem):
        self.log.append(("close", mem.pointer))

    def sync_stream(self, stream):
        self.log.append(("sync", stream))

    def barrier(self, comm, stream):
        self.log.append(("barrier", comm, stream))
        return len(self.log)

    def complete_event(self, event):
        self.log.append(("event", event))
        if self.fail_event:
            raise RuntimeError("async failure")


@pytest.fixture
def native(monkeypatch):
    native = Native()
    monkeypatch.setattr(dist, "_hccl_config", None)
    monkeypatch.setattr(dist, "_world", None)
    monkeypatch.setattr(dist, "Hccl", lambda: native)
    return native


def configure(**kwargs):
    dist.configure_hccl(rank=1, world_size=2, current_stream=lambda: 111, tensor_from_address=Tensor, **kwargs)


def test_owned_order_and_generation(native):
    root = bytes(dist.ROOT_INFO_BYTES)
    configure(root_info=root)
    dist.init()
    with pytest.raises(RuntimeError, match="already active"):
        dist.init()
    window = dist.alloc_window((2, 4), "float32")
    ready = dist.alloc_signal((2,))
    dist.alloc_window((0,), "int32")
    first = dist.host.barrier()
    other = dist.host.barrier(stream=222)
    dist.wait(first)
    before = list(native.log)
    dist.wait(first)
    assert native.log == before
    dist.wait(other)
    dist.close(ready)
    with pytest.raises(ValueError, match="base allocation"):
        dist.close(ready)
    dist.finalize()
    assert native.log[:6] == [
        ("init", 1, 2, len(root)),
        ("alloc", 55, 32, False, 111),
        ("alloc", 55, 16, True, 111),
        ("alloc", 55, 0, False, 111),
        ("barrier", 55, 111),
        ("barrier", 55, 222),
    ]
    assert native.log[-2:] == [("close", window.data_ptr()), ("destroy", 55)]
    dist.init(stream=333)
    with pytest.raises(ValueError, match="initialization generation"):
        dist.wait(first)
    dist.finalize()


def test_borrowed_lifetime_and_binding_mismatch(native):
    configure(communicator=99)
    native.rank = 0
    with pytest.raises(RuntimeError, match="does not match"):
        dist.init()
    assert not native.log
    native.rank = 1
    dist.init(stream=321)
    work = dist.host.barrier()
    dist.finalize()
    assert native.log == [("barrier", 99, 321), ("sync", 321), ("event", work.event)]


def test_wait_caches_asynchronous_error(native):
    configure(communicator=99)
    dist.init()
    work = dist.host.barrier()
    native.fail_event = True
    for _ in range(2):
        with pytest.raises(RuntimeError, match="async failure"):
            dist.wait(work)
    assert native.log.count(("event", work.event)) == 1
    dist.finalize()


def test_attach_checks_device_and_shape(native):
    configure(communicator=99)
    dist.init()
    with pytest.raises(ValueError, match="another device"):
        dist.host.barrier(stream=SimpleNamespace(device=SimpleNamespace(index=4), npu_stream=10))
    with pytest.raises(ValueError, match="nonnegative"):
        dist.alloc_window((-1,), "int32")
    with pytest.raises(TypeError, match="int32 or float32"):
        dist.alloc_window((2,), "uint64")
    dist.finalize()


def test_native_allocation_and_barrier_argument_order():
    from tilelang.ascend.distributed._hccl import Hccl, WINDOW_GRANULARITY

    log = []
    names = {
        "_sync_stream": "sync",
        "_memset": "zero",
        "_unregister": "deregister",
        "_free": "free",
        "_barrier": "barrier",
        "_record_event": "record",
        "_sync_event": "wait",
        "_destroy_event": "delete",
    }
    backend = Hccl.__new__(Hccl)

    def put_output(pointer, value):
        pointer._obj.value = value

    def alloc(out, size):
        log.append(("alloc", size))
        put_output(out, 0x400000)

    def register(comm, ptr, size, out, flag):
        log.append(("register", comm, ptr.value, size, flag))
        put_output(out, 77)

    def create_event(out):
        log.append(("create",))
        put_output(out, 88)

    def record(op):
        def wrapped(*args):
            log.append((op, *(getattr(v, "value", v) for v in args)))

        return wrapped

    for attr, op in names.items():
        setattr(backend, attr, record(op))
    backend._alloc = alloc
    backend._register = register
    backend._create_event = create_event
    mem = backend.allocate(42, 16, True, 121)
    assert backend.barrier(42, 121) == 88
    backend.complete_event(88)
    backend.close(mem)
    assert log == [
        ("alloc", WINDOW_GRANULARITY),
        ("zero", 0x400000, WINDOW_GRANULARITY, 0, 16, 121),
        ("sync", 121),
        ("register", 42, 0x400000, WINDOW_GRANULARITY, 1),
        ("create",),
        ("barrier", 42, 121),
        ("record", 88, 121),
        ("wait", 88),
        ("delete", 88),
        ("deregister", 77),
        ("free", 0x400000),
    ]
