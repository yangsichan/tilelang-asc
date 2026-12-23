"""Shared ACL and HCCL bindings, mesh geometry and device limits."""

from __future__ import annotations

import ctypes as C
from math import prod

from ._host_library import host_library_path

_P, _I, _U, _Q, _S = C.c_void_p, C.c_int32, C.c_uint32, C.c_uint64, C.c_size_t
_OUT = C.POINTER(_P)
_ALIGN = 32
_MAX_LOCAL_DEVICES = 16
# Checked against the CANN 9.1 acl_rt.h ABI.
_CUBE_CORES, _VECTOR_CORES = 102, 201
_NORMAL_ONLY, _HOST_TO_DEVICE, _DEVICE_TO_HOST = 2, 1, 2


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
        self._hccl = hccl
        self.comm_destroy = _bind(hccl, "HcclCommDestroy", _P)
        self.rank = _bind(hccl, "HcclGetRankId", _P, C.POINTER(_U))
        self.size = _bind(hccl, "HcclGetRankSize", _P, C.POINTER(_U))
        self._shim = shim
        self._windows = shim.tl_mesh_windows
        self._windows.argtypes = (_P, _I, _I, C.POINTER(_Q), C.POINTER(_Q), C.POINTER(_Q), _P, _S)
        self._windows.restype = _I
        self.write_record = _bind(shim, "tl_mesh_write_record", _P, _I, _I, _S, C.POINTER(_Q), C.POINTER(_Q), C.POINTER(_Q))
        if not hasattr(shim, "tl_mesh_record_bytes"):
            raise RuntimeError("Rebuild the Ascend distributed Host adapter for variable-size rank tables")
        self.record_size = shim.tl_mesh_record_bytes
        self.record_size.argtypes = (_I,)
        self.record_size.restype = _S

    def configured_group(self, mode):
        size = self._shim.tl_mesh_root_bytes
        size.restype = _S
        root = C.create_string_buffer(size())
        _bind(self._hccl, "HcclGetRootInfo", _P)(root)
        init = _bind(self._shim, "tl_mesh_init_rank", _U, _P, _U, _U, _OUT)
        return lambda world, rank, out: init(world, root, rank, mode, out)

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


def _mesh_shape(mesh_shape, size):
    shape = tuple(mesh_shape)
    if not 1 <= len(shape) <= 2 or any(type(d) is not int or d < 1 for d in shape) or prod(shape) != size:
        raise ValueError("Mesh shape must match the number of ranks")
    return shape


def _geometry(devices, mesh_shape):
    devices = tuple(devices)
    if not 2 <= len(devices) <= _MAX_LOCAL_DEVICES or any(type(d) is not int or not 0 <= d < 2**31 for d in devices):
        raise ValueError(f"Expected 2 to {_MAX_LOCAL_DEVICES} nonnegative device IDs")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate device ID")
    return devices, _mesh_shape(mesh_shape, len(devices))


def _check_blocks(blocks, mixed, limits):
    if any(blocks > (min(cube, vec // 2) if mixed else vec) for cube, vec in limits):
        raise ValueError("Compiled local block count exceeds mesh device capacity")
