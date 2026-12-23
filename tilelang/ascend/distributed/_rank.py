"""Rank-local JIT launches with borrowed framework resources."""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from math import prod
from threading import RLock

from . import _aiv_runtime as aiv_runtime
from . import _mc2_runtime as mc2_runtime
from . import _runtime as runtime
from ._kernel import AivCommKernel, Mc2Kernel
from ._mc2_agreement import check_rank_layout

_WIDTH = {"float16": 2, "bfloat16": 2, "int32": 4, "float32": 4, "uint64": 8}


@dataclass(frozen=True, kw_only=True)
class CommRW:
    """One registered symmetric arena and its exclusive CommRW channels.

    Supply handles[lane][peer] in group rank order with zero in the local
    rank's slot. A single lane also accepts a flat handles[peer] sequence.
    """

    arena: object
    peer_ptrs: tuple[int, ...]
    handles: tuple[int, ...] | tuple[tuple[int, ...], ...]


@dataclass(frozen=True, eq=False)
class BoundWindow:
    """A view of an existing allocation. Only its binding belongs to TileLang."""

    _ctx: RankContext
    _view: tuple
    _peers: tuple
    _signal: bool


@dataclass(eq=False)
class RankWork:
    _ctx: RankContext
    _stream: int
    _event: int
    _record: int
    _keepalive: tuple
    _ctp: bool
    _owns_record: bool = False
    _recorded: bool = False
    _done: bool = False
    _error: Exception | None = None


def _address(ptr, nbytes, align=runtime._ALIGN):
    if type(ptr) is not int or ptr <= 0 or ptr % align or ptr + nbytes > 2**64:
        raise ValueError(f"Expected a valid {align}-byte aligned device address")


def _view(tensor, device, *, arena=False):
    dev = getattr(tensor, "device", None)
    if getattr(dev, "type", None) not in {"npu", "privateuseone"} or dev.index != device or not tensor.is_contiguous():
        raise ValueError("Expected a contiguous tensor on the bound NPU")
    dtype = str(tensor.dtype).removeprefix("torch.")
    shape, ptr, width = tuple(tensor.shape), tensor.data_ptr(), tensor.element_size()
    if not shape or min(shape) <= 0 or width <= 0 or (not arena and _WIDTH.get(dtype) != width):
        raise ValueError("Expected a non-empty tensor with a supported mesh dtype")
    nbytes = prod(shape) * width
    _address(ptr, nbytes)
    return shape, dtype, ptr, nbytes


def _mapping(ptrs, rank, size, local, nbytes):
    ptrs = tuple(ptrs)
    if len(ptrs) != size or ptrs[rank] != local:
        raise ValueError("Expected one mapped pointer per group rank, including the local tensor address")
    for ptr in ptrs:
        _address(ptr, nbytes)
    return ptrs


class RankContext:
    """Borrow one rank on the caller's current device, without initializing ACL or HCCL."""

    def __init__(self, group, mesh_shape, current_stream, commrw, library):
        self.group = group
        self.rank, self.size = group.rank(), group.size()
        if type(self.size) is not int or not 2 <= self.size < 2**31 or type(self.rank) is not int or not 0 <= self.rank < self.size:
            raise ValueError("Invalid group rank or size")
        self.shape = runtime._mesh_shape(mesh_shape, self.size)
        if current_stream is not None and not callable(current_stream):
            raise TypeError("current_stream must be a callable")
        self._current_stream = current_stream
        self._lock = RLock()
        self._closed = self._failed = False
        self._windows = {}
        self._functions = {}
        self._loaded = []
        self._records = {}
        self._pending = {}  # stream handle -> ordered outstanding work
        self._ctp_pending = 0
        self._ctp_stream = None
        self._mc2 = self._mc2_engine = None
        self._mc2_sequence = 0
        self._n = runtime._Native(library)
        self.device = self._device()
        cube, vec = C.c_int64(), C.c_int64()
        self._n.capacity(self.device, runtime._CUBE_CORES, C.byref(cube))
        self._n.capacity(self.device, runtime._VECTOR_CORES, C.byref(vec))
        self._limits = ((cube.value, vec.value),)
        self.protocols = ("ub_mem",)
        self._commrw = commrw
        self._channels = ()
        self._queues = set()
        self.lanes = 1
        if commrw is not None:
            if not isinstance(commrw, CommRW):
                raise TypeError("Expected dist.CommRW")
            self._arena = _view(commrw.arena, self.device, arena=True)
            self._bases = _mapping(commrw.peer_ptrs, self.rank, self.size, *self._arena[2:])
            handles = tuple(commrw.handles)
            # Keep the original one-dimensional (peer,) binding for one lane.
            rows = (handles,) if handles and type(handles[0]) is int else handles
            if not 1 <= len(rows) <= 32 or any(not isinstance(row, (tuple, list)) or len(row) != self.size for row in rows):
                raise ValueError("CommRW handles must have shape (peers,) or (1..32 lanes, peers)")
            self.lanes = len(rows)
            self._channels = tuple(h for row in rows for h in row)
            self._queues = aiv_runtime._validate_channels(self._n, self._channels, self.rank, self.size, self.lanes)
            self.protocols = ("ub_mem", "ub_ctp")

    def _device(self):
        device = runtime._I()
        self._n.get_device(C.byref(device))
        return device.value

    def _check_device(self):
        if self._device() != self.device:
            raise RuntimeError("Select the bound NPU before using this context")

    def _require(self):
        if self._closed or self._failed:
            raise RuntimeError("Rank context is closed or failed")
        self._check_device()

    def _stream(self, stream):
        if stream is None:
            if self._current_stream is None:
                import torch_npu

                stream = torch_npu.npu.current_stream()
            else:
                stream = self._current_stream()
        dev = getattr(stream, "device", None)
        if dev is not None and (getattr(dev, "type", None) not in {"npu", "privateuseone"} or dev.index != self.device):
            raise ValueError("Stream belongs to another device")
        handle = getattr(stream, "npu_stream", stream)
        if type(handle) is not int or not 0 <= handle < 2**64:
            raise TypeError("Expected an NPU stream or ACL stream handle")
        return stream, handle

    def _in_arena(self, ptr, nbytes):
        if self._commrw is None:
            return False
        base, capacity = self._arena[2:]
        return base <= ptr and ptr + nbytes <= base + capacity

    def _bind_window(self, tensor, peer_ptrs, owner, *, signal):
        with self._lock:
            self._require()
            view = _view(tensor, self.device)
            _, dtype, ptr, nbytes = view
            if signal and (dtype != "uint64" or ptr % 64 or not self._in_arena(ptr, nbytes)):
                raise ValueError("Signals require a 64-byte aligned uint64 view in the registered CommRW arena")
            if peer_ptrs is None:
                if not self._in_arena(ptr, nbytes):
                    raise ValueError("Provide peer_ptrs for UB_MEM or a view in the registered CommRW arena")
                peers = ()
            else:
                peers = _mapping(peer_ptrs, self.rank, self.size, ptr, nbytes)
            window = BoundWindow(self, view, peers, signal)
            self._windows[window] = tensor, owner
            return window

    def _arguments(self, kernel, args):
        if not isinstance(kernel, AivCommKernel) or kernel.mesh_shape != self.shape:
            raise ValueError("Expected a kernel matching the bound mesh")
        if not set(kernel.protocols).issubset(self.protocols):
            raise ValueError("Missing required CommRW binding")
        aiv_runtime._check_lanes(kernel, self)
        runtime._check_blocks(kernel.blocks, kernel._mixed, self._limits)
        if len(args) != len(kernel._parameters):
            raise ValueError("Wrong kernel argument count")
        ctp = "ub_ctp" in kernel.protocols
        if ctp and _view(self._commrw.arena, self.device, arena=True) != self._arena:
            raise ValueError("CommRW arena changed after binding")
        bindings, spans = {}, []
        for (name, shape, dtype), arg in zip(kernel._parameters, args):
            if not shape:
                bindings[name] = mc2_runtime._scalar(arg, dtype), 0, None, arg
                continue
            window = arg if isinstance(arg, BoundWindow) else None
            if window is not None and window not in self._windows:
                raise ValueError(f"{name}: closed or foreign window")
            tensor = self._windows[window][0] if window else arg
            view = _view(tensor, self.device)
            if view[:2] != (shape, dtype) or window and window._view != view:
                raise ValueError(f"{name}: tensor layout or address does not match the binding")
            ptr, nbytes = view[2:]
            # A poll can invalidate a full cache line, including adjacent payload bytes.
            span = (nbytes + 63) // 64 * 64 if window and window._signal else nbytes
            if any(ptr < hi and lo < ptr + span for lo, hi in spans):
                raise ValueError("Overlapping kernel arguments or signal cache lines")
            spans.append((ptr, ptr + span))
            bindings[name] = ptr, nbytes, window, tensor
        regions = []
        for i, name in enumerate(kernel.device_params):
            ptr, nbytes, window, _ = bindings[name]
            if i not in kernel.window_params:
                continue
            if ctp and (window is None or not self._in_arena(ptr, nbytes)):
                raise ValueError(f"{name}: CommRW requires a bound view in its registered arena")
            signal = window is not None and window._signal
            if (i in kernel._signals and not signal) or (i in kernel._zeros and signal):
                raise ValueError(f"{name}: incorrect signal binding")
            peers = ()
            if name in kernel._remote:
                if window is None or ("ub_mem" in kernel.protocols and not window._peers):
                    raise ValueError(f"{name}: remote access requires a bound window with peer_ptrs")
                # CTP uses its own base table plus the local view offset.
                peers = window._peers or self._bases
            regions.append((i, ptr, nbytes, peers, signal))
        # Only the generated AIV host wrapper expects arguments in DSL order.
        if isinstance(kernel, Mc2Kernel):
            ordered = [bindings[name] for name in kernel.device_params]
            return tuple(v[0] for v in ordered), tuple(regions), tuple(v[3] for v in ordered)
        return tuple(v[0] for v in bindings.values()), tuple(regions), ()

    def _mc2_session(self, kernel):
        engine = kernel.source.backend.removeprefix("mc2_")
        if self._mc2 is None:
            bind = getattr(self.group, "bind_tilelang_mc2", None)
            if not callable(bind):
                raise NotImplementedError("The group needs a bind_tilelang_mc2 adapter")
            session = bind(engine=engine)
            if not all(callable(getattr(session, name, None)) for name in ("validate", "prepare", "start", "close")):
                if callable(getattr(session, "close", None)):
                    session.close()
                raise NotImplementedError("dist.bind requires an MC2 session with validate, prepare, start and close")
            self._mc2, self._mc2_engine = session, engine
        if engine != self._mc2_engine:
            raise ValueError("MC2 kernel and group require the same engine")
        if self._mc2.device != self.device:
            raise ValueError("MC2 session must use the bound NPU")
        if kernel not in self._functions:
            self._mc2.validate(kernel.source)
        return self._mc2

    def _prepare(self, kernel, regions, mc2):
        n = self._n
        if mc2 and kernel not in self._functions:
            binary, fn = runtime._P(), runtime._P()
            n.load(C.create_string_buffer(kernel.binary), len(kernel.binary), None, C.byref(binary))
            self._loaded.append(binary.value)
            n.function(binary, kernel.source.symbol.encode(), C.byref(fn))
            self._functions[kernel] = fn.value
        # MC2 records carry per-call pointers and writable completion counters.
        # Plain AIV records remain immutable and can be shared across streams.
        key = kernel, regions
        if not mc2 and key in self._records:
            return None, self._records[key], 0
        ctp = "ub_ctp" in kernel.protocols
        suffix = aiv_runtime._ctp_bytes(self.size, self.lanes) if ctp else 0
        record_bytes = n.record_size(self.size) + suffix
        ptr = runtime._P()
        extra = mc2_runtime._mc2_extra(kernel.blocks, self.size, kernel.write_tasks) if mc2 else 0
        n.alloc(C.byref(ptr), record_bytes + extra, runtime._NORMAL_ONLY)
        mesh_ptr = ptr.value + (mc2_runtime._MC2_PREFIX if mc2 else 0)
        try:
            aiv_runtime._write_rank_record(n, mesh_ptr, kernel, self.rank, self.size, regions)
            if ctp:
                aiv_runtime._write_ctp(n, mesh_ptr, self._channels, self._bases, self._arena[2])
        except Exception:
            n.free(ptr.value)
            raise
        if not mc2:
            self._records[key] = ptr.value
        return self._functions.get(kernel), ptr.value, record_bytes

    def _complete(self, work, *, poll=False):
        if work._done:
            return True
        n = self._n
        try:
            if not work._recorded:
                # Failure after a possible submission. Retain storage until the stream drains.
                n.sync(work._stream, 15000)
            elif poll:
                status = runtime._I()
                n.query_event(work._event, C.byref(status))
                if status.value != 1:  # ACL_EVENT_RECORDED_STATUS_COMPLETE
                    return False
            else:
                n.wait_event(work._event)
            if work._owns_record:
                n.free(work._record)
                work._owns_record = False
            n.destroy_event(work._event)
        except Exception as exc:
            self._failed = True
            work._error = exc
            raise
        work._done = True
        work._keepalive = ()
        del self._pending[work._stream][work]
        if not self._pending[work._stream]:
            del self._pending[work._stream]
        if work._ctp:
            self._ctp_pending -= 1
        return True

    def _outstanding(self):
        for queue in self._pending.values():
            yield from queue

    def _reap(self):
        # Per-stream FIFO. Avoid polling every queued event on a busy stream.
        for queue in tuple(self._pending.values()):
            while queue:
                if not self._complete(next(iter(queue)), poll=True):
                    break
        if len(self._records) > 32:
            live = {w._record for w in self._outstanding()}
            for key, ptr in tuple(self._records.items()):
                if ptr not in live:
                    self._n.free(ptr)
                    del self._records[key]
                    if len(self._records) <= 32:
                        break

    def launch(self, kernel, args, stream):
        with self._lock:
            self._require()
            pointers, regions, ordered = self._arguments(kernel, args)
            stream, handle = self._stream(stream)
            self._reap()
            ctp = "ub_ctp" in kernel.protocols
            if ctp and self._ctp_pending and self._ctp_stream != handle:
                raise RuntimeError("Wait before sharing a CommRW queue across streams")
            mc2 = isinstance(kernel, Mc2Kernel)
            if mc2:
                check_rank_layout(kernel.source, ordered, self.rank, self.size)
                session = self._mc2_session(kernel)
            fn, record, record_bytes = self._prepare(kernel, regions, mc2)
            event = runtime._P()
            try:
                self._n.event(C.byref(event))
            except Exception:
                if mc2:
                    self._n.free(record)
                raise
            work = RankWork(self, handle, event.value, record, (args, stream), ctp, _owns_record=mc2)
            self._pending.setdefault(handle, {})[work] = None
            if ctp:
                self._ctp_stream = handle
                self._ctp_pending += 1
            try:
                if mc2:
                    context, tiling = session.prepare(kernel.source, ordered, sequence=self._mc2_sequence, stream=handle)
                    if any(type(p) is not int or not 0 < p < 2**64 for p in (context, tiling)):
                        raise ValueError("Expected valid MC2 context and tiling pointers")
                    mc2_runtime._write_mc2_record(self._n, record, record_bytes, kernel, pointers, context, tiling)
                    session.start(context)
                    mc2_runtime._submit_rank(self._n, fn, kernel.blocks, handle, pointers, record, scalar_types=kernel.scalar_types)
                else:
                    kernel.invoke(self.device, handle, pointers, record)
                self._n.record_event(work._event, handle)
                work._recorded = True
                if mc2:
                    self._mc2_sequence += 1
            except Exception:
                self._failed = True
                raise
            return work

    def wait(self, work):
        with self._lock:
            if work._error is not None:
                raise work._error
            if not work._done:
                self._check_device()
                self._complete(work)

    def close_window(self, window):
        with self._lock:
            self._require()
            if window not in self._windows:
                raise ValueError("Window already closed")
            self._reap()
            if any(window is arg for work in self._outstanding() for arg in work._keepalive[0]):
                raise RuntimeError("Window still in use by this rank")
            del self._windows[window]

    def finalize(self):
        with self._lock:
            if self._closed:
                return
            self._check_device()
            self._failed = True
            for work in tuple(self._outstanding()):
                self._complete(work)
            if self._mc2 is not None:
                self._mc2.close()
                self._mc2 = None
            while self._records:
                key = next(iter(self._records))
                self._n.free(self._records[key])
                del self._records[key]
            while self._loaded:
                self._n.unload(self._loaded[-1])
                self._loaded.pop()
            self._functions.clear()
            self._windows.clear()
            self.group = self._commrw = self._current_stream = None
            self._closed = True
