"""HCCL Host state, CANN bindings and synchronization."""

from __future__ import annotations

import ctypes as C
from collections.abc import Callable
from dataclasses import dataclass, field

ROOT_INFO_BYTES = 4108
WINDOW_GRANULARITY = 2 * 1024 * 1024

_P = C.c_void_p
_OUT = C.POINTER(_P)
_U32 = C.c_uint32
_U64 = C.c_uint64
_SIZE = C.c_size_t
_I32 = C.c_int32


@dataclass
class Allocation:
    pointer: int
    window: int | None
    capacity: int


class Hccl:
    def __init__(self, loader=C.CDLL):
        try:
            hcomm = loader("libhcomm.so")
            acl = loader("libascendcl.so")
            # These are exported by HCOMM in the installed CANN 9.2 SDK.
            self._init = self._bind(hcomm, "HcclCommInitRootInfo", _U32, _P, _U32, _OUT)
            self._destroy = self._bind(hcomm, "HcclCommDestroy", _P)
            self._alloc = self._bind(hcomm, "HcommMemAlloc", _OUT, _SIZE)
            self._free = self._bind(hcomm, "HcommMemFree", _P)
            self._register = self._bind(hcomm, "HcclCommSymWinRegister", _P, _P, _U64, _OUT, _U32)
            self._unregister = self._bind(hcomm, "HcclCommSymWinDeregister", _P)
            self._barrier = self._bind(hcomm, "HcclBarrier", _P, _P)
            self._rank = self._bind(hcomm, "HcclGetRankId", _P, C.POINTER(_U32))
            self._size = self._bind(hcomm, "HcclGetRankSize", _P, C.POINTER(_U32))
            self._current_device = self._bind(acl, "aclrtGetDevice", C.POINTER(_I32))
            self._memset = self._bind(acl, "aclrtMemsetAsync", _P, _SIZE, _I32, _SIZE, _P)
            self._sync_stream = self._bind(acl, "aclrtSynchronizeStream", _P)
            self._create_event = self._bind(acl, "aclrtCreateEvent", _OUT)
            self._record_event = self._bind(acl, "aclrtRecordEvent", _P, _P)
            self._sync_event = self._bind(acl, "aclrtSynchronizeEvent", _P)
            self._destroy_event = self._bind(acl, "aclrtDestroyEvent", _P)
        except (AttributeError, OSError) as exc:
            raise RuntimeError(f"Installed CANN does not expose the required HCCL/HCOMM/ACL Host ABI: {exc}") from exc

    @staticmethod
    def _bind(lib, name, *args):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = C.c_int

        def checked(*values):
            error = fn(*values)
            if error:
                raise RuntimeError(f"{name} failed (status {error})")

        return checked

    def device(self):
        device = _I32()
        self._current_device(C.byref(device))
        return device.value

    def init(self, rank, size, root):
        info = C.create_string_buffer(root, ROOT_INFO_BYTES)
        comm = _P()
        self._init(size, info, rank, C.byref(comm))
        return comm.value

    def identity(self, comm):
        rank, size = _U32(), _U32()
        self._rank(comm, C.byref(rank))
        self._size(comm, C.byref(size))
        return rank.value, size.value

    def destroy(self, comm):
        self._destroy(comm)

    def allocate(self, comm, logical_size, signal, stream):
        # Even a logically empty region participates in the symmetric sequence.
        capacity = max(1, (logical_size + WINDOW_GRANULARITY - 1) // WINDOW_GRANULARITY) * WINDOW_GRANULARITY
        if capacity > 2**64 - 1:
            raise OverflowError("Rounded HCOMM allocation exceeds uint64")
        pointer, window = _P(), _P()
        self._alloc(C.byref(pointer), capacity)
        try:
            if signal and logical_size:
                self._memset(pointer, capacity, 0, logical_size, stream)
                self._sync_stream(stream)
            self._register(comm, pointer, capacity, C.byref(window), 1)
        except Exception:
            self._free(pointer)
            raise
        return Allocation(pointer.value, window.value, capacity)

    def close(self, allocation):
        if allocation.window is not None:
            self._unregister(allocation.window)
            allocation.window = None
        self._free(allocation.pointer)

    def sync_stream(self, stream):
        self._sync_stream(stream)

    def barrier(self, comm, stream):
        event = _P()
        self._create_event(C.byref(event))
        try:
            self._barrier(comm, stream)
            try:
                self._record_event(event, stream)
            except Exception:
                self._sync_stream(stream)
                raise
        except Exception:
            self._destroy_event(event)
            raise
        return event.value

    def complete_event(self, event):
        try:
            self._sync_event(event)
        finally:
            self._destroy_event(event)


@dataclass(frozen=True)
class _HcclConfig:
    rank: int
    size: int
    root_info: bytes | None
    communicator: int | None
    tensor_from_address: Callable | None
    current_stream: Callable | None


@dataclass(eq=False)
class HostWork:
    generation: int
    event: int
    stream: object
    error: Exception | None = None
    done: bool = False


@dataclass
class _World:
    generation: int
    comm: int
    owned: bool
    native: Hccl
    stream: object
    device: int
    resources: dict = field(default_factory=dict)
    pending: set[HostWork] = field(default_factory=set)


def _stream_handle(stream):
    handle = getattr(stream, "npu_stream", stream)
    if type(handle) is not int or handle < 0:
        raise TypeError("Expected an ACL stream handle or an NPU Stream")
    return handle


def _stream_on_device(stream, device):
    bound = getattr(getattr(stream, "device", None), "index", None)
    if bound is not None and bound != device:
        raise ValueError("The stream belongs to another device")
    return _stream_handle(stream)


def _complete(world, work):
    if not work.done:
        if work not in world.pending:
            raise ValueError("HostWork was not created by this world")
        try:
            world.native.complete_event(work.event)
        except Exception as exc:
            work.error = exc
        finally:
            world.pending.remove(work)
            work.done = True
    if work.error is not None:
        raise work.error


def _drain(world):
    world.native.sync_stream(_stream_handle(world.stream))
    for work in tuple(world.pending):
        _complete(world, work)
