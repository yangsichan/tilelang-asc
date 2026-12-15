"""Standalone, single-process CANN Host runtime for AOT mesh kernels."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
from dataclasses import dataclass, field, replace
from math import prod
from pathlib import Path
from threading import RLock
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._host_library import host_library_path

_P, _I, _U, _Q, _S = C.c_void_p, C.c_int32, C.c_uint32, C.c_uint64, C.c_size_t
_OUT = C.POINTER(_P)
_MAX = 16
_ALIGN = 32
_DTYPES = {"float32", "int32", "float16", "bfloat16", "uint64"}
# Checked against the CANN 9.1 acl_rt.h ABI.
_CUBE_CORES, _VECTOR_CORES = 102, 201
_NORMAL_ONLY, _HOST_TO_DEVICE, _DEVICE_TO_HOST = 2, 1, 2


@dataclass(frozen=True, kw_only=True)
class InitConfig:
    """Protocols and resources allocated by a standalone mesh."""

    protocols: tuple[str, ...]
    lanes: int = 1
    comm_ub_bytes: int = 512
    arena_bytes: int | None = None
    timeout_ms: int = 15000
    library: str | Path | None = None

    def validate_mesh(self):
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


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = _I

    def call(*args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{name} failed (status {status})")

    return call


class _Native:
    def __init__(self, library):
        shim = C.CDLL(host_library_path(library))
        acl, hccl = C.CDLL("libascendcl.so"), C.CDLL("libhccl.so")
        for short, name, types in (
            ("init", "aclInit", (_P,)),
            ("finalize", "aclFinalize", ()),
            ("device", "aclrtSetDevice", (_I,)),
            ("get_device", "aclrtGetDevice", (C.POINTER(_I),)),
            ("event", "aclrtCreateEvent", (_OUT,)),
            ("record_event", "aclrtRecordEvent", (_P, _P)),
            ("query_event", "aclrtQueryEventStatus", (_P, C.POINTER(_I))),
            ("wait_event", "aclrtSynchronizeEvent", (_P,)),
            ("destroy_event", "aclrtDestroyEvent", (_P,)),
            ("physical", "aclrtGetPhyDevIdByUserDevId", (_I, C.POINTER(_I))),
            ("capacity", "aclrtGetDeviceInfo", (_I, _I, C.POINTER(C.c_int64))),
            ("stream", "aclrtCreateStream", (_OUT,)),
            ("destroy_stream", "aclrtDestroyStream", (_P,)),
            ("sync", "aclrtSynchronizeStreamWithTimeout", (_P, _I)),
            ("alloc", "aclrtMalloc", (_OUT, _S, _I)),
            ("free", "aclrtFree", (_P,)),
            ("copy", "aclrtMemcpy", (_P, _S, _P, _S, _I)),
            ("load", "aclrtBinaryLoadFromData", (_P, _S, _P, _OUT)),
            ("unload", "aclrtBinaryUnLoad", (_P,)),
            ("function", "aclrtBinaryGetFunction", (_P, C.c_char_p, _OUT)),
            ("submit", "aclrtLaunchKernelWithHostArgs", (_P, _U, _P, _P, _P, _S, _P, _S)),
        ):
            setattr(self, short, _bind(acl, name, *types))
        self.comm_init = _bind(hccl, "HcclCommInitAll", _U, C.POINTER(_I), _OUT)
        self.comm_destroy = _bind(hccl, "HcclCommDestroy", _P)
        self.rank = _bind(hccl, "HcclGetRankId", _P, C.POINTER(_U))
        self.size = _bind(hccl, "HcclGetRankSize", _P, C.POINTER(_U))
        self._shim = shim
        self._windows = shim.tl_mesh_windows
        self._windows.argtypes = (_P, _I, _I, C.POINTER(_Q), C.POINTER(_Q), C.POINTER(_Q), _P, _S)
        self._windows.restype = _I
        self.write_record = _bind(shim, "tl_mesh_write_record", _P, _I, _I, _S, C.POINTER(_Q), C.POINTER(_Q), C.POINTER(_Q))
        shim.tl_mesh_record_size.argtypes = ()
        shim.tl_mesh_record_size.restype = _S
        self.record_size = shim.tl_mesh_record_size()

    def ctp_queue_ids(self, handle):
        if not hasattr(self._shim, "tl_mesh_ctp_queue_ids"):
            return None
        query = _bind(self._shim, "tl_mesh_ctp_queue_ids", _Q, C.POINTER(_Q), C.POINTER(_Q))
        sq, cq = _Q(), _Q()
        query(handle, C.byref(sq), C.byref(cq))
        return sq.value, cq.value

    def ctp_windows(self, comm, rank, size, lanes):
        name = "tl_mesh_ctp_lanes" if lanes > 1 else "tl_mesh_ctp_windows"
        if not hasattr(self._shim, name):
            raise RuntimeError("Rebuild the Ascend mesh host library with CANN CommRW support")
        fn = getattr(self._shim, name)
        extra = (lanes,) if lanes > 1 else ()
        fn.argtypes = (*self._windows.argtypes, C.POINTER(_Q), *([_I] if extra else []))
        fn.restype = _I
        local, capacity = _Q(), _Q()
        peers, handles = (_Q * size)(), (_Q * (size * lanes))()
        error = C.create_string_buffer(512)
        if fn(comm, rank, size, C.byref(local), C.byref(capacity), peers, error, len(error), handles, *extra):
            raise RuntimeError(f"rank {rank} CTP: {error.value.decode(errors='replace')}")
        return local.value, capacity.value, tuple(peers), tuple(handles)

    def windows(self, comm, rank, size):
        local, capacity, peers = _Q(), _Q(), (_Q * size)()
        error = C.create_string_buffer(512)
        if self._windows(comm, rank, size, C.byref(local), C.byref(capacity), peers, error, len(error)):
            raise RuntimeError(f"rank {rank}: {error.value.decode(errors='replace')}")
        return local.value, capacity.value, tuple(peers)


@dataclass(frozen=True, eq=False)
class MeshBuffer:
    """Rank-ordered device allocations. No borrowed tensor outlives the mesh."""

    _mesh: Mesh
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


@dataclass(frozen=True, eq=False)
class MeshKernel:
    symbol: str
    mesh_shape: tuple[int, ...]
    blocks: int
    device_params: tuple[str, ...]
    region_params: tuple[int, ...]
    _binary: bytes = field(repr=False)
    # (name, shape, dtype) triples in original DSL parameter order.
    _parameters: tuple
    _remote: frozenset[str]
    _mixed: bool
    protocols: tuple[str, ...] = ("ub_mem",)
    _plan: tuple = ()
    _signals: tuple = ()
    _zeros: tuple = ()
    lanes: int = 1

    def dump_plan(self):
        """Static sites before control flow expansion, not dynamic invocation counts."""
        return dict(
            protocols=self.protocols,
            blocks=self.blocks,
            mixed=self._mixed,
            operations=self._plan,
            lanes=self.lanes if "ub_ctp" in self.protocols else 0,
            comm_workspace_bytes=512 if "ub_ctp" in self.protocols else 0,
            waits=tuple(op for op in self._plan if op in {"drain", "wait_until"}),
            explicit_commits=sum(op == "commit" for op in self._plan),
        )


@dataclass(eq=False)
class MeshWork:
    _mesh: Mesh
    _done: bool = False
    _error: Exception | None = None


def _geometry(devices, mesh_shape):
    devices, shape = tuple(devices), tuple(mesh_shape)
    if not 2 <= len(devices) <= _MAX or any(type(d) is not int or not 0 <= d < 2**31 for d in devices):
        raise ValueError("Expected 2 to 16 nonnegative device IDs")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate device ID")
    if not 1 <= len(shape) <= 2 or any(type(d) is not int or d < 1 for d in shape) or prod(shape) != len(devices):
        raise ValueError("Mesh shape must match the device list")
    return devices, shape


def _validate_channels(native, handles, rank, size, lanes):
    """A different ChannelHandle need not imply a different physical queue."""
    if len(handles) != lanes * size:
        raise ValueError("Expected one CommRW channel row per lane")
    resources = set()
    for index, handle in enumerate(handles):
        if type(handle) is not int or not 0 <= handle < 2**64 or (index % size == rank) != (handle == 0):
            raise ValueError("Expected nonzero CommRW handles and zero for self in every lane")
        if not handle:
            continue
        if ("handle", handle) in resources:
            raise ValueError("Duplicate CommRW handle across lanes or peers")
        resources.add(("handle", handle))
        ids = native.ctp_queue_ids(handle)
        if ids is None:
            if lanes > 1:
                raise RuntimeError("Multi-lane CommRW needs the SDK channel entity headers and a rebuilt Host adapter")
            continue
        for kind, address in zip(("SQ", "CQ"), ids):
            if not address or (kind, address) in resources:
                raise ValueError(f"Missing or shared physical {kind} across CommRW lanes or peers")
            resources.add((kind, address))
    return resources


def _ctp_bytes(lanes):
    return ((lanes + 1) * _MAX + 1) * 8


def _write_ctp(native, ptr, handles, bases, local):
    """Retain lane 0, peer bases and local base at the V3 offsets, then append extra rows."""
    size = len(bases)
    lanes = len(handles) // size
    table = (_Q * (_ctp_bytes(lanes) // 8))()
    table[:size] = handles[:size]
    table[_MAX : _MAX + size] = bases
    table[2 * _MAX] = local
    for lane in range(1, lanes):
        start = (lane + 1) * _MAX + 1
        table[start : start + size] = handles[lane * size : (lane + 1) * size]
    native.copy(ptr + native.record_size, C.sizeof(table), table, C.sizeof(table), _HOST_TO_DEVICE)


def _check_lanes(kernel, context):
    if "ub_ctp" in kernel.protocols and kernel.lanes > context.lanes:
        raise ValueError(f"Kernel needs {kernel.lanes} independent CommRW lanes per peer, context provides {context.lanes}")


def _write_rank_record(native, ptr, kernel, rank, size, regions):
    """Pack regions by device ABI index. The self peer entry carries the V3 signal tag."""
    count = len(kernel.device_params)
    locals_, bytes_, peers = (_Q * count)(), (_Q * count)(), (_Q * (count * size))()
    for i, local, nbytes, mapped, signal in regions:
        locals_[i], bytes_[i] = local, nbytes
        if kernel._plan and signal:
            peers[i * size + rank] = 1
        if kernel.device_params[i] in kernel._remote:
            for peer, base in enumerate(mapped):
                if peer != rank:
                    peers[i * size + peer] = base
    native.write_record(ptr, rank, size, count, locals_, bytes_, peers)


def _submit_rank(native, fn, blocks, stream, pointers, record):
    values = (_P * (len(pointers) + 1))(*pointers, record)
    native.submit(fn, blocks, stream, None, values, C.sizeof(values), None, 0)


class Mesh:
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
        self._initialized = self._closed = self._poisoned = False
        self._work = None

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
        n.device(self.devices[0])
        comms = (_P * size)()
        try:
            n.comm_init(size, (_I * size)(*self.devices), comms)
        finally:
            self._comms = [(d, c) for d, c in zip(self.devices, comms) if c]
        if len(self._comms) != size:
            raise RuntimeError("HCCL did not return a communicator for every device")
        limits = []
        for rank, (dev, comm) in enumerate(self._comms):
            n.device(dev)
            got_rank, got_size = _U(), _U()
            n.rank(comm, C.byref(got_rank))
            n.size(comm, C.byref(got_size))
            if (got_rank.value, got_size.value) != (rank, size):
                raise RuntimeError("HCCL rank order does not match mesh order")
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
        # The optional V3 suffix contains handles, CTP peer bases and local arena base.
        suffix = _ctp_bytes(self.lanes) if "ub_ctp" in self.protocols else 0
        self._records = tuple(self._allocate(dev, n.record_size + suffix) for dev in self.devices)
        if suffix:
            for dev, ptr, window in zip(self.devices, self._records, self._windows):
                n.device(dev)
                _write_ctp(n, ptr, window[3], window[-1] if len(window) == 5 else window[2], window[0])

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
        handles = []
        blob = C.create_string_buffer(kernel._binary)
        for dev in self.devices:
            self._n.device(dev)
            bin_handle, fn = _P(), _P()
            self._n.load(blob, len(kernel._binary), None, C.byref(bin_handle))
            # Keep partial loads visible to finalize if function lookup fails.
            self._loaded.append((dev, bin_handle.value))
            self._n.function(bin_handle, kernel.symbol.encode(), C.byref(fn))
            handles.append(fn.value)
        self._kernels[kernel] = tuple(handles)
        return self._kernels[kernel]

    def _launch(self, kernel, args):
        with self._lock:
            self._require(idle=True)
            if not isinstance(kernel, MeshKernel):
                raise TypeError("Expected a kernel from dist.compile_mesh")
            spec = kernel
            if not set(kernel.protocols).issubset(self.protocols):
                raise ValueError("Mesh missing required protocols")
            if spec.mesh_shape != self.shape:
                raise ValueError("Compiled mesh shape does not match runtime mesh")
            _check_lanes(kernel, self)
            _check_blocks(spec.blocks, kernel._mixed, self._limits)
            if len(args) != len(kernel._parameters):
                raise ValueError("Wrong number of kernel arguments")
            bindings = {}
            for (name, shape, dtype), buf in zip(kernel._parameters, args):
                if not isinstance(buf, MeshBuffer) or buf not in self._resources:
                    raise ValueError(f"{name}: expected a live allocation from this mesh")
                if buf.shape != shape or buf.dtype != dtype:
                    raise ValueError(f"{name}: expected shape {shape} and dtype {dtype}")
                if name in kernel._remote and buf._offset is None:
                    raise ValueError(f"{name}: remote input requires dist.alloc_window")
                bindings[name] = buf
            if len(set(args)) != len(args):
                raise ValueError("Aliased arguments are not supported by the mesh launcher")
            size = len(self.devices)
            order = tuple(bindings[name] for name in spec.device_params)
            if "ub_ctp" in kernel.protocols and any(order[i]._offset is None for i in spec.region_params):
                raise ValueError("CTP communication regions require registered windows")
            if any(not order[i]._signal for i in spec._signals):
                raise ValueError("Window waits, samples and notifications require dist.alloc_signal")
            if any(order[i]._signal for i in spec._zeros):
                raise ValueError("Zero is reserved for signal initialization. Use dist.alloc_window for control values")
            work = MeshWork(self)
            try:
                fns = self._prepare(kernel)
                for rank, (dev, _) in enumerate(self._streams):
                    self._n.device(dev)
                    regions = []
                    for i in spec.region_params:
                        buf = order[i]
                        mapped = ()
                        if spec.device_params[i] in kernel._remote:
                            mapped = tuple(base + buf._offset for base in self._windows[rank][2])
                        regions.append((i, buf._pointers[rank], buf.nbytes, mapped, buf._signal))
                    _write_rank_record(self._n, self._records[rank], spec, rank, size, regions)
                self._work = work
                for rank, (dev, stream) in enumerate(self._streams):
                    self._n.device(dev)
                    pointers = tuple(b._pointers[rank] for b in order)
                    _submit_rank(self._n, fns[rank], spec.blocks, stream, pointers, self._records[rank])
            except Exception as exc:
                self._poisoned = True
                work._error = exc
                raise
            return work

    def _sync(self):
        failures = []
        for dev, stream in self._streams:
            try:
                self._n.device(dev)
                self._n.sync(stream, self._timeout_ms)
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
            for bucket, release in (
                (self._loaded, self._n.unload),
                (self._allocations, self._n.free),
                (self._streams, self._n.destroy_stream),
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


def init_mesh(devices, mesh_shape, *, library=None, protocols=("ub_mem",), lanes=1, arena_bytes=None, timeout_ms=10000):
    """Start one experimental standalone mesh. Do not mix with another ACL owner."""
    global _owner
    with _owner_lock:
        if _owner is not None:
            raise RuntimeError("A standalone mesh is already active in this process")
        devices, shape = _geometry(devices, mesh_shape)
        protocols = tuple(protocols)
        if not protocols or not set(protocols) <= {"ub_mem", "ub_ctp"}:
            raise ValueError("Expected ub_mem and/or ub_ctp")
        mesh = Mesh(devices, shape, _Native(library))
        mesh.protocols = protocols
        mesh.lanes = lanes
        mesh._arena_bytes = arena_bytes
        mesh._timeout_ms = timeout_ms
        _owner = mesh
        try:
            mesh._start()
        except Exception:
            try:
                mesh._finalize()
            except Exception as cleanup:
                raise RuntimeError("Mesh initialization and cleanup failed; restart this process") from cleanup
            _owner = None
            raise
        return mesh


def finalize_mesh(mesh):
    global _owner
    with _owner_lock:
        if not isinstance(mesh, Mesh):
            raise TypeError("Expected a mesh from dist.init_mesh")
        if mesh is not _owner and not mesh._closed:
            raise ValueError("Mesh is not owned by this runtime")
        mesh._finalize()
        if mesh is _owner:
            _owner = None


def compile_mesh(func, *, output=None):
    """Compile a static mesh kernel and retain its original Python argument ABI."""
    return _compile_mesh(func, output=output)


def _check_blocks(blocks, mixed, limits):
    if any(blocks > (min(cube, vec // 2) if mixed else vec) for cube, vec in limits):
        raise ValueError("Compiled local block count exceeds mesh device capacity")


def _compile_mesh(func, *, output=None, mesh=None):
    from .codegen import compile_device, export_source

    if mesh is not None:
        with _owner_lock, mesh._lock:
            if isinstance(mesh, Mesh) and mesh is not _owner:
                raise ValueError("Expected the active standalone mesh")
            mesh._require()
            shape, limits = mesh.shape, mesh._limits

    artifact = export_source(func, backend="aiv_ub_mem_mesh")
    if mesh is not None:
        if not set(artifact.protocols).issubset(mesh.protocols):
            raise ValueError("Compiled kernel needs unavailable mesh protocols")
        # Mesh coordinates and buffer extents are already static in the PrimFunc.
        if artifact.mesh_shape != shape:
            raise ValueError(f"Kernel mesh {artifact.mesh_shape} does not match context mesh {shape}")
        _check_lanes(artifact, mesh)
        _check_blocks(artifact.blocks, artifact.mixed, limits)
    specs = []
    for p in func.params:
        if p not in func.buffer_map:
            raise ValueError("Only static buffer parameters are supported by mesh kernels")
        buf = func.buffer_map[p]
        name, dtype = buf.name, str(buf.dtype)
        try:
            shape = tuple(int(d) for d in buf.shape)
            strides = tuple(int(d) for d in buf.strides)
            offset = int(buf.elem_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("Mesh compilation requires static shapes and strides") from exc
        if offset or (strides and strides != tuple(prod(shape[i + 1 :]) for i in range(len(shape)))):
            raise ValueError("Mesh compilation requires zero-offset compact row-major buffers")
        if not shape or min(shape) < 1 or dtype not in _DTYPES:
            raise ValueError("Expected a supported mesh dtype with positive static dimensions")
        specs.append((name, shape, dtype))
    if len(specs) > _MAX or len(set(artifact.device_params)) != len(specs) or set(artifact.device_params) != {p[0] for p in specs}:
        raise ValueError("Mesh compilation cannot map the original buffers to the device ABI")
    remote = frozenset(artifact.device_params[i] for i in artifact.remote_params)
    if not remote:
        raise ValueError("Expected at least one compiler-identified remote buffer")
    binary = bytes(compile_device(artifact))
    kernel = _validate_kernel(
        artifact.symbol,
        artifact.mesh_shape,
        artifact.blocks,
        artifact.device_params,
        artifact.window_params,
        binary,
        tuple(specs),
        remote,
        artifact.mixed,
    )
    kernel = replace(
        kernel,
        protocols=artifact.protocols,
        _plan=artifact.plan,
        _signals=artifact.signal_params,
        _zeros=artifact.zero_params,
        lanes=artifact.lanes,
    )
    if output is not None:
        path = Path(output)
        path.write_bytes(binary)
        path.with_suffix(path.suffix + ".json").write_text(
            json.dumps(
                {
                    "version": 4 if "ub_ctp" in kernel.protocols and kernel.blocks > 1 else 3,
                    "lanes": kernel.lanes,
                    "protocols": kernel.protocols,
                    "plan": kernel._plan,
                    "signals": kernel._signals,
                    "zeros": kernel._zeros,
                    "backend": "aiv_ub_mem_mesh",
                    "binary_sha256": hashlib.sha256(binary).hexdigest(),
                    "symbol": kernel.symbol,
                    "mesh_shape": kernel.mesh_shape,
                    "blocks": kernel.blocks,
                    "device_params": kernel.device_params,
                    "region_params": kernel.region_params,
                    "parameters": kernel._parameters,
                    "remote": sorted(kernel._remote),
                    "mixed": kernel._mixed,
                },
                indent=2,
            )
            + "\n"
        )
    return kernel


def _validate_kernel(symbol, shape, blocks, order, regions, binary, params, remote, mixed):
    if not isinstance(symbol, str) or not symbol.isidentifier():
        raise ValueError("Invalid mesh kernel symbol")
    size = prod(shape)
    if type(size) is not int or not 2 <= size <= _MAX:
        raise ValueError("Invalid mesh world size")
    _geometry(range(size), shape)
    if type(blocks) is not int or not 1 <= blocks <= 32 or type(mixed) is not bool:
        raise ValueError("Invalid mesh launch geometry")
    if not 1 <= len(params) <= _MAX:
        raise ValueError("Invalid mesh parameter count")
    names = set()
    for name, dims, dtype in params:
        if not isinstance(name, str) or name in names or dtype not in _DTYPES or not dims or any(type(d) is not int or d < 1 for d in dims):
            raise ValueError("Invalid mesh parameter specification")
        names.add(name)
    if len(order) != len(params) or set(order) != names:
        raise ValueError("Invalid mesh device parameter order")
    if len(set(regions)) != len(regions) or any(type(i) is not int or not 0 <= i < len(order) for i in regions):
        raise ValueError("Invalid mesh region index")
    if not remote or not remote.issubset({order[i] for i in regions}):
        raise ValueError("Invalid mesh remote parameter set")
    if len(binary) < 64 or binary[:6] != b"\x7fELF\x02\x01" or binary[16:18] != b"\x02\x00":
        raise ValueError("Expected an executable little-endian AIBIN")
    return MeshKernel(symbol, shape, blocks, order, regions, binary, params, remote, mixed)


def load_mesh(path):
    """Load trusted output of compile_mesh; the digest checks pair consistency, not provenance."""
    path = Path(path)
    binary = path.read_bytes()
    manifest = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    if not isinstance(manifest, dict) or manifest.get("version") not in (3, 4) or manifest.get("backend") != "aiv_ub_mem_mesh":
        raise ValueError("Unsupported mesh artifact version or backend")
    if hashlib.sha256(binary).hexdigest() != manifest.get("binary_sha256"):
        raise ValueError("AIBIN and mesh manifest digest mismatch")
    try:
        kernel = _validate_kernel(
            manifest["symbol"],
            tuple(manifest["mesh_shape"]),
            manifest["blocks"],
            tuple(manifest["device_params"]),
            tuple(manifest["region_params"]),
            binary,
            tuple((name, tuple(dims), dtype) for name, dims, dtype in manifest["parameters"]),
            frozenset(manifest["remote"]),
            manifest["mixed"],
        )
        paths, plan = tuple(manifest["protocols"]), tuple(manifest["plan"])
        required = set()
        if "pull" in plan:
            required.add("ub_mem")
        signals, zeros = tuple(manifest["signals"]), tuple(manifest["zeros"])
        types = {name: dtype for name, _, dtype in kernel._parameters}
        if set(signals) & set(zeros) or any(
            type(i) is not int or i not in kernel.region_params or types[kernel.device_params[i]] != "uint64" for i in signals + zeros
        ):
            raise ValueError("Invalid signal window metadata")
        if set(plan) - {"pull", "write", "read", "commit", "drain", "wait_until", "atomic_load"}:
            raise ValueError("Unknown V3 operation in mesh plan")
        if set(plan) - {"pull"}:
            required.add("ub_ctp")
        if not paths or set(paths) != required:
            raise ValueError("Invalid mesh protocol metadata")
        if "ub_ctp" in paths and kernel.blocks > 1 and manifest["version"] != 4:
            raise ValueError("Multi-block CommRW requires a lane-aware manifest")
        lanes = manifest["lanes"] if manifest["version"] == 4 else 1
        if type(lanes) is not int or not 1 <= lanes <= kernel.blocks or (lanes > 1 and "ub_ctp" not in paths):
            raise ValueError("Invalid CommRW lane count")
        kernel = replace(kernel, protocols=paths, _plan=plan, _signals=signals, _zeros=zeros, lanes=lanes)
        return kernel
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed mesh manifest") from exc
