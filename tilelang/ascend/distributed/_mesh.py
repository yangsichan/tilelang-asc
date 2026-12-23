"""Standalone, single-process CANN Host runtime for distributed JIT kernels."""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from math import prod
from pathlib import Path
from threading import RLock
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np

from ._aiv_runtime import _check_lanes, _ctp_bytes, _validate_channels, _write_ctp, _write_rank_record
from ._kernel import _DTYPES, AivCommKernel, Mc2Kernel
from ._mc2_agreement import check_agreement
from ._mc2_runtime import _MC2_PREFIX, _mc2_extra, _scalar, _submit_rank, _write_mc2_record
from ._mc2_service import ENGINES, Mc2Service
from ._runtime import (
    _ALIGN,
    _CUBE_CORES,
    _DEVICE_TO_HOST,
    _HOST_TO_DEVICE,
    _I,
    _NORMAL_ONLY,
    _P,
    _U,
    _VECTOR_CORES,
    _Native,
    _check_blocks,
    _geometry,
)


@dataclass(frozen=True, kw_only=True)
class InitConfig:
    """Protocols and resources allocated by a standalone mesh."""

    protocols: tuple[str, ...]
    lanes: int = 1
    comm_ub_bytes: int = 512
    arena_bytes: int | None = None
    timeout_ms: int = 15000
    library: str | Path | None = None
    mc2_engine: str | None = None

    def validate_mesh(self):
        if self.mc2_engine is not None and self.mc2_engine not in ENGINES:
            raise ValueError("Expected mc2_engine='ccu' or 'aicpu_ts'")
        if self.protocols not in (("ub_mem",), ("ub_ctp",), ("ub_mem", "ub_ctp")):
            raise ValueError("Expected protocols containing ub_mem, ub_ctp or both")
        if type(self.lanes) is not int or not 1 <= self.lanes <= 32 or (self.lanes > 1 and "ub_ctp" not in self.protocols):
            raise ValueError("Expected 1..32 lanes per UB_CTP peer, or 1 for UB_MEM alone")
        if self.comm_ub_bytes != 512:
            raise NotImplementedError("CommRW requires a 512-byte workspace per issuer")
        if self.arena_bytes is not None and (type(self.arena_bytes) is not int or self.arena_bytes <= 0 or self.arena_bytes % 64):
            raise ValueError("arena_bytes must be a positive multiple of 64")
        if type(self.timeout_ms) is not int or not 0 < self.timeout_ms <= 2**31 - 1:
            raise ValueError("Invalid stream timeout")


@dataclass(frozen=True, eq=False)
class MeshBuffer:
    """Rank-ordered device allocations. No borrowed tensor outlives the mesh."""

    _mesh: MeshContext
    shape: tuple[int, ...]
    dtype: str
    _pointers: tuple[int, ...]
    _offset: int | None
    _signal: bool = False

    @property
    def nbytes(self):
        return prod(self.shape) * np.dtype(self.dtype).itemsize

    def copy_from(self, rank, array):
        """Synchronously publish one rank's contiguous CPU NumPy array."""
        self._mesh._transfer(self, rank, array, to_device=True)

    def numpy(self, rank):
        """Read back one rank to CPU after waiting for pending launches."""
        array = np.empty(self.shape, dtype=self.dtype)
        self._mesh._transfer(self, rank, array, to_device=False)
        return array


@dataclass(eq=False)
class MeshWork:
    _mesh: MeshContext
    _done: bool = False
    _error: Exception | None = None


class MeshContext:
    """One standalone ACL process, ordered devices and one private stream per rank."""

    def __init__(self, devices, mesh_shape, native):
        self.devices, self.shape = _geometry(devices, mesh_shape)
        self._n = native
        self._lock = RLock()
        self._resources = set()
        self._arena = {}
        self._allocations = []
        self._kernels = {}
        self._loaded = []
        self._streams, self._comms = [], []
        self._workers = ()
        self._mc2_comms = []
        self._services = {}
        self._initialized = self._closed = self._poisoned = False
        self._work = None

    def _per_rank(self, fn):
        # CANN caches the current HCCL device per thread. Reusing a worker
        # across devices can select another rank's registered CCU program.
        if not self._workers:
            self._workers = tuple(ThreadPoolExecutor(1, initializer=self._n.device, initargs=(dev,)) for dev in self.devices)
        futures = [worker.submit(fn, rank) for rank, worker in enumerate(self._workers)]
        wait(futures)  # Account for every partially initialized rank on error.
        return tuple(f.result() for f in futures)

    def _init_group(self, handles, engine):
        n, size = self._n, len(self.devices)
        n.device(self.devices[0])
        comms = (_P * size)()
        try:
            if engine is None:
                n.comm_init(size, (_I * size)(*self.devices), comms)
            else:
                init = n.configured_group(ENGINES[engine])

                def init_rank(rank):
                    out = _P()
                    try:
                        init(size, rank, C.byref(out))
                    finally:
                        comms[rank] = out.value

                self._per_rank(init_rank)
        finally:
            handles.extend((d, c) for d, c in zip(self.devices, comms) if c)
        if len(handles) != size:
            raise RuntimeError("HCCL did not return a communicator for every device")
        for rank, (dev, comm) in enumerate(handles):
            n.device(dev)
            got_rank, got_size = _U(), _U()
            n.rank(comm, C.byref(got_rank))
            n.size(comm, C.byref(got_size))
            if (got_rank.value, got_size.value) != (rank, size):
                raise RuntimeError("HCCL rank order does not match mesh order")

    def _start(self):
        n, size = self._n, len(self.devices)
        n.init(None)
        self._initialized = True
        physical = set()
        for dev in self.devices:
            out = _I()
            n.physical(dev, C.byref(out))
            if out.value in physical:
                raise ValueError("Duplicate physical device")
            physical.add(out.value)
        # AllToAllVWrite addresses this group's registered window directly.
        self._ccu_window = self.mc2_engine == "ccu"
        self._init_group(self._comms, "ccu" if self._ccu_window else None)
        limits = []
        for dev in self.devices:
            n.device(dev)
            cube, vec, stream = C.c_int64(), C.c_int64(), _P()
            n.capacity(dev, _CUBE_CORES, C.byref(cube))
            n.capacity(dev, _VECTOR_CORES, C.byref(vec))
            limits.append((cube.value, vec.value))
            n.stream(C.byref(stream))
            self._streams.append((dev, stream.value))
        self._limits = tuple(limits)

        def connect(rank):
            dev, comm = self._comms[rank]
            n.device(dev)
            if "ub_mem" in self.protocols:
                mem = n.windows(comm, rank, size)
            if "ub_ctp" not in self.protocols:
                return mem
            ctp = n.ctp_windows(comm, rank, size, self.lanes)
            _validate_channels(n, ctp[3], rank, size, self.lanes)
            if "ub_mem" not in self.protocols:
                return ctp
            if mem[0] != ctp[0]:
                raise RuntimeError("CTP and MEM did not map the same local HCCL buffer")
            return mem[0], min(mem[1], ctp[1]), mem[2], ctp[3], ctp[2]

        if self._workers:
            self._windows = self._per_rank(connect)
        else:
            with ThreadPoolExecutor(max_workers=size) as pool:
                self._windows = tuple(pool.map(connect, range(size)))
        for rank, (local, cap, peers, *_) in enumerate(self._windows):
            if "ub_ctp" in self.protocols:
                handles = self._windows[rank][3]
                bases = self._windows[rank][-1] if len(self._windows[rank]) == 5 else peers
                if any(not handles[i] or not bases[i] or bases[i] % _ALIGN for i in range(size) if i != rank):
                    raise RuntimeError(f"rank {rank}: invalid CTP handle or address")
            if cap < _ALIGN or not local or local % _ALIGN or any(p == 0 or p % _ALIGN for i, p in enumerate(peers) if i != rank):
                raise RuntimeError(f"rank {rank}: invalid mesh window address or capacity")
        capacity = min(w[1] for w in self._windows)
        if self._arena_bytes is None:
            self._arena_bytes = capacity
        elif self._arena_bytes > capacity:
            raise MemoryError("Requested arena exceeds HCCL window capacity")
        suffix = _ctp_bytes(size, self.lanes) if "ub_ctp" in self.protocols else 0
        self._record_bytes = n.record_size(size) + suffix
        self._records = self._allocate_records(mc2=self.mc2_engine is not None)

    def _allocate_records(self, *, mc2):
        # A mesh has one outstanding launch. The same mesh table can serve
        # both ABIs with an optional MC2 header and per-block counters.
        extra = _mc2_extra(32, len(self.devices), 8 if self._ccu_window else 0) if mc2 else 0
        records = tuple(self._allocate(dev, self._record_bytes + extra) for dev in self.devices)
        if mc2:
            records = tuple(p + _MC2_PREFIX for p in records)
        if "ub_ctp" in self.protocols:
            for dev, ptr, window in zip(self.devices, records, self._windows):
                self._n.device(dev)
                _write_ctp(self._n, ptr, window[3], window[-1] if len(window) == 5 else window[2], window[0])
        return records

    def _collective(self, kernel):
        if self.mc2_engine is None:
            self.mc2_engine = kernel.source.backend.removeprefix("mc2_")
            self._records = self._allocate_records(mc2=True)
        window = bool(kernel.write_tasks)
        if not window and not self._mc2_comms:
            # Both CCU and AICPU_TS can use HCCL's registered buffer for
            # scratch. Ordinary collectives must preserve all live AIV windows.
            self._init_group(self._mc2_comms, self.mc2_engine)

        def prepare(rank):
            key = (rank, window)
            if key not in self._services:
                _, comm = (self._comms if window else self._mc2_comms)[rank]
                self._services[key] = Mc2Service(self._n, comm, self.mc2_engine, self._streams[rank][1])
            return self._services[key].prepare(kernel.source)

        # HcclAllocComResourceByTiling can rendezvous with the other ranks.
        return self._per_rank(prepare)

    def _require(self, *, idle=False):
        if self._closed or self._poisoned:
            raise RuntimeError("Mesh is closed or failed; only finalize is allowed after failure")
        if idle and self._work is not None:
            raise RuntimeError("Wait for the current mesh launch before accessing its buffers")

    def _allocate(self, dev, nbytes):
        self._n.device(dev)
        out = _P()
        self._n.alloc(C.byref(out), nbytes, _NORMAL_ONLY)
        self._allocations.append((dev, out.value))
        return out.value

    def _buffer(self, shape, dtype, *, shared, signal=False):
        with self._lock:
            self._require(idle=True)
            shape = tuple(shape)
            if not shape or any(type(i) is not int or i < 1 for i in shape):
                raise ValueError("Expected a positive static buffer shape")
            if str(dtype) == "bfloat16":
                try:
                    import ml_dtypes
                except ImportError as exc:
                    raise RuntimeError("Mesh bfloat16 buffers require ml_dtypes") from exc
                dtype = ml_dtypes.bfloat16
            dtype = np.dtype(dtype).name
            if dtype not in _DTYPES:
                raise TypeError("Unsupported mesh dtype")
            nbytes = prod(shape) * np.dtype(dtype).itemsize
            if nbytes > 2**63 - 1:
                raise OverflowError("Mesh buffer too large")
            if shared:
                # Do not let a small signal share a cache line with a payload.
                align = 64 if "ub_ctp" in self.protocols else _ALIGN
                aligned = (nbytes + align - 1) // align * align
                # Deterministic first-fit arena; same offset in every rank's window.
                cursor = 0
                for off, occupied in sorted(self._arena.values()):
                    if cursor + aligned <= off:
                        break
                    cursor = off + occupied
                if cursor + aligned > self._arena_bytes:
                    raise MemoryError("Insufficient HCCL buffer capacity for this mesh window")
                pointers = tuple(w[0] + cursor for w in self._windows)
                buf = MeshBuffer(self, shape, dtype, pointers, cursor, signal)
                self._arena[buf] = (cursor, aligned)
            else:
                start = len(self._allocations)
                try:
                    pointers = tuple(self._allocate(dev, nbytes) for dev in self.devices)
                except Exception:
                    try:
                        self._free_until(start)
                    except Exception:
                        self._poisoned = True
                        raise
                    raise
                buf = MeshBuffer(self, shape, dtype, pointers, None)
            self._resources.add(buf)
            return buf

    def _transfer(self, buf, rank, array, *, to_device):
        with self._lock:
            self._require(idle=True)
            if buf not in self._resources:
                raise ValueError("Buffer is closed or belongs to another mesh")
            if type(rank) is not int or not 0 <= rank < len(self.devices):
                raise ValueError("Invalid logical rank")
            if (
                not isinstance(array, np.ndarray)
                or array.shape != buf.shape
                or array.dtype != np.dtype(buf.dtype)
                or not array.flags.c_contiguous
            ):
                raise TypeError("Expected a matching contiguous CPU NumPy array")
            self._n.device(self.devices[rank])
            cpu, dev = array.ctypes.data, buf._pointers[rank]
            dst, src, kind = (dev, cpu, _HOST_TO_DEVICE) if to_device else (cpu, dev, _DEVICE_TO_HOST)
            self._n.copy(dst, buf.nbytes, src, buf.nbytes, kind)

    def _prepare(self, kernel):
        if kernel in self._kernels:
            return self._kernels[kernel]
        if not isinstance(kernel, Mc2Kernel):
            # Keep the generated host callable alive while its work is in flight.
            self._kernels[kernel] = None
            return None
        handles = []
        blob = C.create_string_buffer(kernel.binary)
        for dev in self.devices:
            self._n.device(dev)
            bin_handle, fn = _P(), _P()
            self._n.load(blob, len(kernel.binary), None, C.byref(bin_handle))
            # Keep partial loads visible to finalize if function lookup fails.
            self._loaded.append((dev, bin_handle.value))
            self._n.function(bin_handle, kernel.source.symbol.encode(), C.byref(fn))
            handles.append(fn.value)
        self._kernels[kernel] = tuple(handles)
        return self._kernels[kernel]

    def _launch(self, kernel, args):
        with self._lock:
            self._require(idle=True)
            if not isinstance(kernel, AivCommKernel):
                raise TypeError("Expected an AivCommKernel")
            mc2 = isinstance(kernel, Mc2Kernel)
            if mc2 and self.mc2_engine is not None and kernel.source.backend != "mc2_" + self.mc2_engine:
                raise ValueError("MC2 kernel and mesh require the same engine")
            if not set(kernel.protocols).issubset(self.protocols):
                raise ValueError("Mesh missing required protocols")
            if kernel.mesh_shape != self.shape:
                raise ValueError("Compiled mesh shape does not match runtime mesh")
            _check_lanes(kernel, self)
            _check_blocks(kernel.blocks, kernel._mixed, self._limits)
            if len(args) != len(kernel._parameters):
                raise ValueError("Wrong number of kernel arguments")
            bindings = {}
            for (name, shape, dtype), buf in zip(kernel._parameters, args):
                if not shape:
                    bindings[name] = _scalar(buf, dtype)
                    continue
                if not isinstance(buf, MeshBuffer) or buf not in self._resources:
                    raise ValueError(f"{name}: expected a live allocation from this mesh")
                if buf.shape != shape or buf.dtype != dtype:
                    raise ValueError(f"{name}: expected shape {shape} and dtype {dtype}")
                if name in kernel._remote and buf._offset is None:
                    raise ValueError(f"{name}: remote input requires dist.alloc_window")
                bindings[name] = buf
            buffers = [b for b in args if isinstance(b, MeshBuffer)]
            if len(set(buffers)) != len(buffers):
                raise ValueError("Aliased arguments are not supported by the mesh launcher")
            size = len(self.devices)
            order = tuple(bindings[name] for name in kernel.device_params)
            if "ub_ctp" in kernel.protocols and any(order[i]._offset is None for i in kernel.window_params):
                raise ValueError("CTP communication regions require registered windows")
            if any(not order[i]._signal for i in kernel._signals):
                raise ValueError("Window waits, samples and notifications require dist.alloc_window(..., signal=True)")
            if any(order[i]._signal for i in kernel._zeros):
                raise ValueError("Signal epochs must be nonzero. Use signal=False for ordinary control values")
            if mc2:
                if kernel.write_tasks and not self._ccu_window:
                    raise ValueError("Configure InitConfig(mc2_engine='ccu') before allocating the MC2 receive window")
                if kernel.write_tasks and kernel.write_tasks != len(kernel.source.plan):
                    raise ValueError("Launch MC2 window writes separately from collectives that use the receive window for scratch")
                check_agreement(self, kernel.source, order)
            work = MeshWork(self)
            try:
                fns = self._prepare(kernel)
                plans = self._collective(kernel) if mc2 else None
                # The AIV host wrapper reorders DSL arguments. MC2 submits the device ABI directly.
                launch_args = order if mc2 else args
                arguments = []
                for rank, (dev, _) in enumerate(self._streams):
                    self._n.device(dev)
                    regions = []
                    for i in kernel.window_params:
                        buf = order[i]
                        mapped = ()
                        if kernel.device_params[i] in kernel._remote:
                            mapped = tuple(base + buf._offset for base in self._windows[rank][2])
                        regions.append((i, buf._pointers[rank], buf.nbytes, mapped, buf._signal))
                    _write_rank_record(self._n, self._records[rank], kernel, rank, size, regions)
                    pointers = tuple(b._pointers[rank] if isinstance(b, MeshBuffer) else b for b in launch_args)
                    record = self._records[rank]
                    if mc2:
                        record -= _MC2_PREFIX
                        _write_mc2_record(self._n, record, self._record_bytes, kernel, pointers, *plans[rank])
                    arguments.append((pointers, record))
                self._work = work
                for rank, (dev, stream) in enumerate(self._streams):
                    self._n.device(dev)
                    if mc2:
                        service = self._services[rank, bool(kernel.write_tasks)]
                        self._workers[rank].submit(service.start, plans[rank][0]).result()
                        _submit_rank(self._n, fns[rank], kernel.blocks, stream, *arguments[rank], kernel.scalar_types)
                    else:
                        kernel.invoke(dev, stream, *arguments[rank])
            except Exception as exc:
                self._poisoned = True
                work._error = exc
                raise
            return work

    def _sync(self):
        failures = []
        for rank, (dev, stream) in enumerate(self._streams):
            try:
                self._n.device(dev)
                self._n.sync(stream, self._timeout_ms)
                for window in (False, True):
                    service = self._services.get((rank, window))
                    if service is not None:
                        service.sync(self._timeout_ms)
            except Exception as exc:
                failures.append(exc)
        if failures:
            self._poisoned = True
            raise failures[0]

    def _wait(self, work):
        with self._lock:
            if work._error is not None:
                raise work._error
            if work._done:
                return
            if self._work is not work:
                raise ValueError("Request is not owned by this mesh")
            try:
                self._sync()
            except Exception as exc:
                work._error = exc
                raise
            work._done = True
            self._work = None

    def _close_buffer(self, buf):
        with self._lock:
            self._require(idle=True)
            if buf not in self._resources:
                raise ValueError("Buffer is closed or belongs to another mesh")
            if buf._offset is not None:
                del self._arena[buf]
            else:
                try:
                    for entry in zip(self.devices, buf._pointers):
                        self._n.device(entry[0])
                        self._n.free(entry[1])
                        self._allocations.remove(entry)
                except Exception:
                    self._poisoned = True
                    raise
            self._resources.remove(buf)

    def _free_until(self, start):
        while len(self._allocations) > start:
            dev, p = self._allocations[-1]
            self._n.device(dev)
            self._n.free(p)
            self._allocations.pop()

    def _finalize(self):
        with self._lock:
            if self._closed:
                return
            self._poisoned = True
            self._sync()  # Never release addresses while a submitted rank might still be reading.
            if self._work is not None:
                self._work._done = True
                self._work = None
            for (rank, _), service in self._services.items():
                self._n.device(self.devices[rank])
                service.close()
            self._services.clear()
            for worker in self._workers:
                worker.shutdown()
            self._workers = ()
            while self._loaded:
                dev, handle = self._loaded[-1]
                self._n.device(dev)
                self._n.unload(handle)
                self._loaded.pop()
            for bucket, release in (
                (self._allocations, self._n.free),
                (self._streams, self._n.destroy_stream),
                (self._mc2_comms, self._n.comm_destroy),
                (self._comms, self._n.comm_destroy),
            ):
                while bucket:
                    dev, handle = bucket[-1]
                    self._n.device(dev)
                    release(handle)
                    bucket.pop()
            if self._initialized:
                self._n.finalize()
                self._initialized = False
            self._resources.clear()
            self._arena.clear()
            self._kernels.clear()
            self._closed = True


_owner = None
_owner_lock = RLock()


def require_no_standalone_mesh():
    with _owner_lock:
        if _owner is not None:
            raise RuntimeError("Finalize the standalone mesh before initializing a HCCL world")


def init_mesh(devices, mesh_shape, *, library=None, protocols=("ub_mem",), lanes=1, arena_bytes=None, timeout_ms=10000, mc2_engine=None):
    """Start one experimental standalone mesh. Do not mix with another ACL owner."""
    global _owner
    with _owner_lock:
        if _owner is not None:
            raise RuntimeError("A standalone mesh is already active in this process")
        devices, shape = _geometry(devices, mesh_shape)
        protocols = tuple(protocols)
        if not protocols or not set(protocols) <= {"ub_mem", "ub_ctp"}:
            raise ValueError("Expected ub_mem and/or ub_ctp")
        ctx = MeshContext(devices, shape, _Native(library))
        ctx.protocols = protocols
        ctx.mc2_engine = mc2_engine
        ctx.lanes = lanes
        ctx._arena_bytes = arena_bytes
        ctx._timeout_ms = timeout_ms
        _owner = ctx
        try:
            ctx._start()
        except Exception:
            try:
                ctx._finalize()
            except Exception as cleanup:
                raise RuntimeError("Mesh initialization and cleanup failed; restart this process") from cleanup
            _owner = None
            raise
        return ctx


def finalize_mesh(ctx):
    global _owner
    with _owner_lock:
        if not isinstance(ctx, MeshContext):
            raise TypeError("Expected a MeshContext from dist.init_mesh")
        if ctx is not _owner and not ctx._closed:
            raise ValueError("Mesh is not owned by this runtime")
        ctx._finalize()
        if ctx is _owner:
            _owner = None
