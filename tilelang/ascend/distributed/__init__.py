"""Ascend distributed Host API.

Use bind for a framework-owned rank and init_mesh for a standalone
multi-device process. Both consume the same compiled mesh artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from threading import RLock
from collections.abc import Callable

from ._hccl import ROOT_INFO_BYTES, Hccl
from ._jetty import InitConfig, JettyKernel, JettyWindow, JettyWork, _JettyWorld, compile_jetty, jetty_root_info
from ._mc2 import Mc2Config, Mc2Context, Mc2Run
from ._mesh import Mesh as MeshContext
from ._mesh import MeshBuffer, MeshWork, compile_mesh, finalize_mesh, init_mesh as _init_mesh, load_mesh, require_no_standalone_mesh
from ._rank import BoundWindow, CommRW, RankContext, RankWork

__all__ = [
    "bind",
    "bind_window",
    "CommRW",
    "InitConfig",
    "Mc2Config",
    "JettyKernel",
    "configure_hccl",
    "init",
    "alloc_window",
    "alloc_signal",
    "close",
    "finalize",
    "host",
    "wait",
    "init_mesh",
    "compile_mesh",
    "compile_kernel",
    "compile_jetty",
    "jetty_root_info",
    "load_mesh",
    "alloc_local",
    "launch",
]

_lock = RLock()
_launch = None
_world = None
_generation = 0
_bindings = set()


def bind(*, group, mesh_shape, current_stream=None, commrw=None, library=None):
    """Borrow the current NPU and one group rank. No process creation or collective.

    group.rank() and group.size() are group-relative. current_stream() is
    called on each launch without an explicit stream and defaults to Torch NPU.
    Supply exclusive CommRW resources for kernels that use UB_CTP.
    """
    with _lock:
        require_no_standalone_mesh()
        if _world is not None and not isinstance(_world, Mc2Context):
            raise RuntimeError("Finalize the legacy world before binding a rank")
        ctx = RankContext(group, mesh_shape, current_stream, commrw, library)
        for active in _bindings:
            if ctx.device == active.device and ctx._queues & active._queues:
                raise ValueError("CommRW channels already bound on this device")
        _bindings.add(ctx)
        return ctx


def bind_window(ctx, tensor, *, peer_ptrs=None, signal=False, owner=None):
    """Borrow a contiguous tensor view without copying, registering or clearing it.

    peer_ptrs are the addresses of that exact view mapped into this rank,
    in group order. CTP-only views can derive addresses from the bound arena.
    Pass owner to retain a framework allocation whose views do not own storage.
    """
    if not isinstance(ctx, RankContext):
        raise TypeError("Expected a framework context from dist.bind")
    return ctx.bind_window(tensor, peer_ptrs, signal, owner)


@dataclass(frozen=True)
class _Launch:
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


def configure_hccl(*, rank, world_size, tensor_from_address=None, root_info=None, communicator=None, current_stream=None):
    """Provide launcher bindings before dist.init.

    Provide either HCCL root-info bytes or a borrowed communicator handle.
    tensor_from_address(address, shape, dtype, device) returns a contiguous,
    non-owning NPU tensor of exactly that view; it must never free the pointer.
    All tensor aliases become invalid on close/finalize. An explicit stream
    must refer to the current device (as must current_stream's result).
    """
    global _launch
    with _lock:
        if _world is not None:
            raise RuntimeError("Cannot reconfigure an active world")
        if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size <= 2**31 - 1:
            raise ValueError("Invalid logical rank or world size")
        if (root_info is None) == (communicator is None):
            raise ValueError("Provide exactly one of root_info and communicator")
        if root_info is not None and (not isinstance(root_info, bytes) or len(root_info) != ROOT_INFO_BYTES):
            raise ValueError(f"Expected {ROOT_INFO_BYTES} HcclRootInfo bytes")
        if communicator is not None and (type(communicator) is not int or communicator <= 0):
            raise ValueError("Expected a non-null HcclComm address")
        if (tensor_from_address is not None and not callable(tensor_from_address)) or (
            current_stream is not None and not callable(current_stream)
        ):
            raise TypeError("Launcher stream provider and tensor importer must be callable")
        _launch = _Launch(rank, world_size, root_info, communicator, tensor_from_address, current_stream)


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


def init_mesh(devices, mesh_shape, *, library=None, protocols=None, config=None):
    """Initialize a standalone rank mesh on the selected CANN runtime."""
    with _lock:
        if _bindings:
            raise RuntimeError("Finalize bound ranks before initializing a standalone mesh")
        if _world is not None:
            raise RuntimeError("Finalize the active legacy world before initializing a standalone mesh")
        if config is not None:
            if not isinstance(config, InitConfig) or library is not None or protocols is not None:
                raise TypeError("Pass a single dist.InitConfig or explicit mesh keyword arguments")
            config.validate_mesh()
            return _init_mesh(
                devices,
                mesh_shape,
                library=config.library,
                protocols=config.protocols,
                lanes=config.lanes,
                arena_bytes=config.arena_bytes,
                timeout_ms=config.timeout_ms,
            )
        return _init_mesh(devices, mesh_shape, library=library, protocols=("ub_mem",) if protocols is None else protocols)


def compile_kernel(func, *, ctx, experimental=False, specialize_world_size=False, strict=True):
    """Compile locally. Jetty reads the domain size at launch unless explicitly specialized."""
    from ._jetty import _compile_jetty
    from ._mesh import _compile_mesh

    if strict is not True:
        raise NotImplementedError("Distributed compilation has no implicit protocol fallback")
    if isinstance(ctx, Mc2Context):
        if specialize_world_size or experimental:
            raise ValueError("MC2 takes the rank count and engine from its context")
        with _lock:
            return ctx.compile(func)
    if isinstance(ctx, (MeshContext, RankContext)):
        if specialize_world_size:
            raise ValueError("Mesh geometry is already static in the PrimFunc")
        if experimental:
            raise ValueError("experimental is only supported for Jetty")
        return _compile_mesh(func, mesh=ctx)

    with _lock:
        if not isinstance(ctx, _JettyWorld) or ctx is not _world:
            raise ValueError("Expected an active Jetty or standalone mesh context")
        ctx.require()
        world_size = ctx.size if specialize_world_size else None
    return _compile_jetty(func, experimental=experimental, world_size=world_size)


def init(*, stream=None, config=None, mc2=None):
    """Bind a single logical world and an actual current-device stream."""
    global _world, _generation
    with _lock:
        require_no_standalone_mesh()
        if _world is not None:
            raise RuntimeError("A distributed world is already active")
        if mc2 is not None:
            if not isinstance(mc2, Mc2Config) or stream is not None or config is not None:
                raise TypeError("Pass mc2=dist.Mc2Config(...) alone")
            _world = Mc2Context(mc2)
            return _world
        if _bindings:
            raise RuntimeError("Finalize bound ranks before initializing a legacy world")
        if _launch is None:
            raise RuntimeError("The launcher must call dist.configure_hccl before dist.init")
        if config is not None:
            if not isinstance(config, InitConfig):
                raise TypeError("Expected a dist.InitConfig")
            _world = _JettyWorld(_launch, config, stream)
            return _world
        if _launch.tensor_from_address is None:
            raise ValueError("Legacy initialization requires a tensor importer")
        native = Hccl()
        device = native.device()
        if stream is None:
            if _launch.current_stream is None:
                import torch_npu

                stream = torch_npu.npu.current_stream()
            else:
                stream = _launch.current_stream()
        _stream_on_device(stream, device)
        owned = _launch.communicator is None
        comm = native.init(_launch.rank, _launch.size, _launch.root_info) if owned else _launch.communicator
        try:
            if native.identity(comm) != (_launch.rank, _launch.size):
                raise RuntimeError("HCCL communicator does not match the launcher's logical world")
        except Exception:
            if owned:
                native.destroy(comm)
            raise
        _generation += 1
        _world = _World(_generation, comm, owned, native, stream, device)


def _active():
    if _world is None:
        raise RuntimeError("No active distributed world")
    if isinstance(_world, Mc2Context):
        raise TypeError("MC2 uses framework-owned tensors and communication resources")
    if _world.native.device() != _world.device:
        raise RuntimeError("The current ACL device does not match the active world")
    return _world


def _allocate(shape, dtype, *, signal, ctx=None):
    with _lock:
        if ctx is not None and ctx is not _world:
            raise ValueError("Expected the active dist.init context")
        if isinstance(_world, _JettyWorld):
            return _world.allocate(shape, "uint64" if signal else dtype)
        world = _active()
        shape = tuple(shape)
        if any(type(d) is not int or d < 0 or d >= 2**63 for d in shape):
            raise ValueError("Window shape must contain nonnegative integer dimensions")
        dtype = str(dtype).removeprefix("torch.")
        if not signal and dtype not in {"int32", "float32"}:
            raise TypeError("P0 data windows must be int32 or float32")
        nbytes = prod(shape) * (8 if signal else 4)
        if nbytes >= 2**64:
            raise OverflowError("Logical window exceeds uint64 bytes")
        mem = world.native.allocate(world.comm, nbytes, signal, _stream_handle(world.stream))
        try:
            tensor = _launch.tensor_from_address(mem.pointer, shape, dtype, world.device)
            if (
                tuple(tensor.shape) != shape
                or str(tensor.dtype).removeprefix("torch.") != dtype
                or not tensor.is_contiguous()
                or getattr(tensor.device, "type", None) not in {"npu", "privateuseone"}
                or tensor.device.index != world.device
                or (nbytes and tensor.data_ptr() != mem.pointer)
            ):
                raise ValueError("Launcher importer did not return the requested contiguous NPU view")
        except Exception:
            world.native.close(mem)
            raise
        world.resources[id(tensor)] = (tensor, mem)
        return tensor


def alloc_window(shape, dtype, *, ctx=None, mesh=None, protocols=None):
    """Allocate a peer-visible window. Legacy callers allocate in matching rank order."""
    if ctx is not None and mesh is not None:
        raise TypeError("Specify ctx or mesh, not both")
    if isinstance(ctx, MeshContext):
        mesh, ctx = ctx, None
    if protocols is not None and (mesh is None or set(protocols) != set(mesh.protocols)):
        raise ValueError("Mesh windows use the complete protocol set of their registered arena")
    if mesh is not None:
        return mesh._buffer(shape, dtype, shared=True)
    return _allocate(shape, dtype, signal=False, ctx=ctx)


def alloc_local(shape, dtype, *, mesh):
    """Allocate rank-local buffers on all devices in a standalone mesh."""
    return mesh._buffer(shape, dtype, shared=False)


def launch(kernel, *args, ctx=None, stream=None, mesh=None):
    """Enqueue an AOT kernel on the selected Host backend."""
    if ctx is not None and mesh is not None:
        raise TypeError("Specify ctx or mesh, not both")
    if isinstance(ctx, RankContext):
        return ctx.launch(kernel, args, stream)
    if isinstance(ctx, Mc2Context):
        if stream is not None:
            raise ValueError("The framework MC2 session owns the stream")
        with _lock:
            return ctx.launch(kernel, args)
    if isinstance(ctx, MeshContext):
        mesh, ctx = ctx, None
    if mesh is not None:
        if stream is not None:
            raise ValueError("The mesh backend uses owned streams")
        return mesh._launch(kernel, args)
    with _lock:
        if not isinstance(_world, _JettyWorld):
            raise ValueError("Provide mesh= or initialize the opt-in CTP backend")
        error = None
        if ctx is not None and ctx is not _world:
            error = "Expected the active dist.init context"
        elif stream is not None:
            error = "The EP2 CTP backend uses an owned ACL stream"
        return _world.launch(kernel, args, launch_error=error)


def alloc_signal(shape, *, ctx=None):
    """Allocate a symmetric uint64 window with zero-initialized counters."""
    if isinstance(ctx, MeshContext):
        if "ub_ctp" not in ctx.protocols:
            raise NotImplementedError("signal is not supported by the UB_MEM Pull-only mesh backend")
        import numpy as np

        buf = ctx._buffer(shape, "uint64", shared=True, signal=True)
        try:
            zeros = np.zeros(buf.shape, dtype=np.uint64)
            for rank in range(len(ctx.devices)):
                buf.copy_from(rank, zeros)
        except Exception:
            ctx._close_buffer(buf)
            raise
        return buf
    return _allocate(shape, "uint64", signal=True, ctx=ctx)


class _Host:
    @staticmethod
    def barrier(*, stream=None, mesh=None):
        """Enqueue a legacy HCCL barrier or drain all private streams of a standalone mesh."""
        if mesh is not None:
            if stream is not None:
                raise ValueError("Standalone mesh uses its own streams")
            with mesh._lock:
                mesh._require()
                work = mesh._work
                if work is not None:
                    mesh._wait(work)
                else:
                    mesh._sync()
                return MeshWork(mesh, _done=True)
        with _lock:
            if isinstance(_world, _JettyWorld):
                raise NotImplementedError("Use the configured Host rendezvous for CTP control barriers")
            world = _active()
            stream = world.stream if stream is None else stream
            handle = _stream_on_device(stream, world.device)
            work = HostWork(world.generation, world.native.barrier(world.comm, handle), stream)
            world.pending.add(work)
            return work


host = _Host()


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


def wait(work):
    """Observe this generation's exact saved completion (or failure)."""
    if isinstance(work, RankWork):
        return work._ctx.wait(work)
    if isinstance(work, Mc2Run):
        with _lock:
            return work.wait()
    if isinstance(work, JettyWork):
        with _lock:
            if _world is not work._world:
                raise ValueError("Jetty work belongs to another initialization")
            return work._world.wait(work)
    if isinstance(work, MeshWork):
        return work._mesh._wait(work)
    if not isinstance(work, HostWork):
        raise TypeError("Expected a work token from dist.host.barrier or dist.launch")
    with _lock:
        world = _active()
        if work.generation != world.generation:
            raise ValueError("HostWork belongs to another initialization generation")
        _complete(world, work)


def _drain(world):
    world.native.sync_stream(_stream_handle(world.stream))
    for work in tuple(world.pending):
        _complete(world, work)


def close(resource):
    """Release a borrowed binding or free a base tensor allocated by this world.

    The caller must already have fenced other streams and remote consumers.
    A slice is not a closeable resource, and all of its aliases become invalid.
    """
    if isinstance(resource, BoundWindow):
        return resource._ctx.close_window(resource)
    if isinstance(resource, JettyWindow):
        with _lock:
            return resource._world.close_window(resource)
    if isinstance(resource, MeshBuffer):
        return resource._mesh._close_buffer(resource)
    with _lock:
        world = _active()
        entry = world.resources.get(id(resource))
        if entry is None or entry[0] is not resource:
            raise ValueError("Expected a base allocation owned by this world")
        _drain(world)
        world.native.close(entry[1])
        del world.resources[id(resource)]


def finalize(*, ctx=None, mesh=None):
    """Drain local work, free owned windows, and destroy an owned communicator."""
    global _world
    if ctx is not None and mesh is not None:
        raise TypeError("Specify ctx or mesh, not both")
    if isinstance(ctx, MeshContext):
        mesh, ctx = ctx, None
    if isinstance(ctx, RankContext):
        with _lock:
            ctx.finalize()
            _bindings.discard(ctx)
        return
    if mesh is not None:
        return finalize_mesh(mesh)
    with _lock:
        if ctx is not None and ctx is not _world:
            raise ValueError("Expected the active dist.init context")
        if isinstance(_world, Mc2Context):
            try:
                _world.close()
            finally:
                _world = None
            return
        if isinstance(_world, _JettyWorld):
            _world.close()
            _world = None
            return
        world = _active()
        _drain(world)
        for key in reversed(tuple(world.resources)):
            world.native.close(world.resources[key][1])
            del world.resources[key]
        if world.owned:
            world.native.destroy(world.comm)
        _world = None
