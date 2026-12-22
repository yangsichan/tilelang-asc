"""MC2 tiling and server support for one borrowed HCCL communicator and stream."""

import ctypes as C
import struct
from contextlib import ExitStack

from ._aiv_runtime import _HOST_TO_DEVICE, _NORMAL_ONLY, _OUT, _P, _Q, _U, _bind

# MC2 OpExecuteConfig, HcclCMDType and HcclDataType.
ENGINES = {"aicpu_ts": 2, "ccu": 6}
COMMANDS = {
    "mc2_all_reduce": (2, "AllReduce"),
    "mc2_all_gather": (6, "AllGather"),
    "mc2_reduce_scatter": (7, "ReduceScatter"),
    "mc2_all_to_all_varlen": (8, "AlltoAllV"),
    "mc2_all_to_all": (10, "AlltoAll"),
    "mc2_all_to_all_v_write": (20, "HalfAlltoAllV"),
}
_DATA_TYPES = {"int32": 2, "float16": 3, "float32": 4, "bfloat16": 11}
_INIT_BYTES, _CC_BYTES = 64, 512


def _tiling(engine, group, tasks):
    """Pack Mc2InitTilingInner and one Mc2CcTilingInner per prepare in device order."""
    if not 1 <= len(tasks) <= 8:
        raise ValueError("MC2 requires one to eight preparations per launch")
    if len(group) >= 128:
        raise ValueError("HCCL group name exceeds the MC2 tiling buffer")
    ccu = engine == "ccu"
    data = bytearray(_INIT_BYTES + _CC_BYTES * len(tasks))
    # libhcomm uses HcclCombineOpParam (version 100) for CCU. Version 101
    # selects a different context layout in the device's InitV2.
    struct.pack_into("<II", data, 0, 100, len(tasks))
    data[46] = 0xFF  # Mc2CcTilingConfig default devType.
    for i, (name, dtype, reduction) in enumerate(tasks):
        offset = _INIT_BYTES + i * _CC_BYTES
        struct.pack_into("<I", data, 8 + i * 4, offset)
        command, op = COMMANDS[name]
        if name == "mc2_all_to_all_v_write":
            if not ccu:
                raise NotImplementedError("MC2 window writes require CCU")
            dtype = "float32"  # The byte API uses a fixed FP32 tiling descriptor.
        cc = memoryview(data)[offset : offset + _CC_BYTES]
        cc[3] = 1
        cc[13] = ENGINES[engine]
        cc[14] = cc[15] = _DATA_TYPES[dtype]
        cc[16 : 16 + len(group)] = group
        alg = b"sole[mesh]" if ccu else f"{op}=level0:fullmesh".encode()
        cc[144 : 144 + len(alg)] = alg
        struct.pack_into("<II", cc, 272, command, 0 if reduction == 255 else reduction)
    return bytes(data)


class _Engine:
    """Resolve only the SDK entry points needed by the selected server."""

    def __init__(self, native, engine):
        try:
            comm = C.CDLL("libhcomm.so")
            self.comm_name = _bind(comm, "HcclGetCommName", _P, _P)
            if engine == "ccu":
                # libmc2_client has a different CCU allocator which rejects
                # multiple tilings and HalfAlltoAllV on CANN 9.2.1.
                self.alloc_resource = _bind(comm, "HcclAllocComResourceByTiling", _P, _P, _P, _OUT)
                self.ccu_launch = _bind(native._shim, "tl_mc2_launch_ccu", _P, _P, _OUT, _U)
                return
            mc2 = C.CDLL("libmc2_client.so")
            self.alloc_resource = _bind(mc2, "HcclAllocComResourceByTiling", _P, _P, _P, _OUT)
            if hasattr(mc2, "Mc2CcKernelLaunch"):
                launch = _bind(mc2, "Mc2CcKernelLaunch", _P, _P, _U)
                self.server_launch = lambda stream, ctx: launch(stream, ctx, 408)  # sizeof(OpResCtx)
            else:
                try:
                    self.server_launch = _bind(native._shim, "tl_mc2_launch_server", _P, _P)
                except (AttributeError, OSError, RuntimeError) as exc:
                    raise RuntimeError("MC2 aicpu_ts needs Mc2CcKernelLaunch or the KFC Host adapter") from exc
            self.thread_acquire_config = _bind(comm, "HcclThreadAcquireWithConfig", _P, _U, _U, _U, _P, C.POINTER(_Q))
            self.thread_res_get_info = _bind(comm, "HcclThreadResGetInfo", _P, _Q, _U, _U, _OUT)
            self.thread_acquire_stream = _bind(comm, "HcclThreadAcquireWithStream", _P, _U, _P, _U, C.POINTER(_Q))
            self.thread_notify_wait = _bind(comm, "HcommThreadNotifyWaitOnThread", _Q, _U, _U)
            self.thread_notify_record = _bind(comm, "HcommThreadNotifyRecordOnThread", _Q, _Q, _U)
        except (AttributeError, OSError) as exc:
            raise RuntimeError(f"the installed CANN does not expose the MC2 {engine} host ABI: {exc}") from exc


class Mc2Service:
    """Per-rank MC2 resources. The caller owns the device, group and compute stream."""

    def __init__(self, native, comm, engine, stream):
        if engine not in ENGINES:
            raise ValueError(f"unknown MC2 engine: {engine}")
        self.native, self.comm, self.engine, self.stream = native, comm, engine, stream
        self._api = _Engine(native, engine)
        self._cache = {}
        self._active = None
        self._ccu_streams = (_P * 8)()
        self._resources = ExitStack()
        name = C.create_string_buffer(128)
        self._api.comm_name(comm, name)
        self._name = name.value
        self.server = None
        if engine == "aicpu_ts":
            # ThreadConfig v1 with two notifications. HCCL owns the thread and stream.
            config = C.create_string_buffer(struct.pack("<IIIIH14x", 1, 0x0F0F0F2F, 32, 0, 2), 32)
            unfold, server = _Q(), _P()
            self._api.thread_acquire_config(comm, 0, 1, 0, config, C.byref(unfold))
            self._api.thread_res_get_info(comm, unfold.value, 0, C.sizeof(server), C.byref(server))
            self._unfold, self.server = unfold.value, server.value

    def prepare(self, source):
        """Collectively allocate a context on the first use of each tiling."""
        if self.comm is None:
            raise RuntimeError("MC2 service is closed")
        key = tuple((task.name, task.dtype, task.reduction) for task in source.mc2_tasks)
        if key not in self._cache:
            payload = _tiling(self.engine, self._name, key)
            size = len(payload)
            host = C.create_string_buffer(payload, size)
            device = _P()
            self.native.alloc(C.byref(device), size, _NORMAL_ONLY)
            try:
                self.native.copy(device, size, host, size, _HOST_TO_DEVICE)
            except BaseException:
                self.native.free(device)
                raise
            self._resources.callback(self.native.free, device)
            self._cache[key] = (device.value, host)
        device, host = self._cache[key]
        # HCCL updates a communicator-owned context and its current task group
        # in place. Re-select the plan on A -> B -> A, even on a tiling hit.
        if self._active is not host:
            context = _P()
            self._api.alloc_resource(self.comm, self.stream, host, C.byref(context))
            if not context.value:
                raise RuntimeError("HcclAllocComResourceByTiling returned a null communication context")
            self._context, self._active = context.value, host
        return self._context, device

    def start(self, context):
        """Enqueue the server before the caller submits its device kernel."""
        if self.comm is None:
            raise RuntimeError("MC2 service is closed")
        if self.engine == "ccu":
            self._api.ccu_launch(self.comm, self._active, self._ccu_streams, len(self._ccu_streams))
        else:
            main = _Q()
            self._api.thread_acquire_stream(self.comm, 1, self.stream, 61, C.byref(main))
            self._api.thread_notify_wait(self._unfold, 0, 0xFFFFFFFF)
            self._api.thread_notify_record(main.value, self._unfold, 0)
            self._api.server_launch(self.server, context)

    def sync(self, timeout_ms):
        for stream in self._ccu_streams:
            if stream:
                self.native.sync(stream, timeout_ms)
        if self.server is not None:
            self.native.sync(self.server, timeout_ms)

    def close(self):
        """Release owned tilings after the caller has synchronized both streams."""
        for index, stream in enumerate(self._ccu_streams):
            if stream:
                self.native.destroy_stream(stream)
                self._ccu_streams[index] = None
        self.comm = self.server = self._active = None
        self._resources.close()
        self._cache.clear()
