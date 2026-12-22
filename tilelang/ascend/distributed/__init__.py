"""Ascend distributed Host API.

Use bind for a framework-owned rank and init_mesh for a standalone
multi-device process. Both run the same kernels with explicit AIV communication.
"""

from __future__ import annotations

from threading import RLock

from tilelang.jit.kernel import JITKernel

from ._mc2 import Mc2Config, Mc2Context, Mc2Work
from ._mesh import (
    InitConfig,
    MeshBuffer,
    MeshContext,
    MeshWork,
    finalize_mesh,
    init_mesh as _init_mesh,
    require_no_standalone_mesh,
)
from ._rank import BoundWindow, CommRW, RankContext, RankWork

__all__ = [
    "bind",
    "bind_window",
    "bind_signal",
    "CommRW",
    "InitConfig",
    "Mc2Config",
    "init",
    "alloc_window",
    "alloc_signal",
    "close",
    "finalize",
    "host",
    "wait",
    "init_mesh",
    "alloc_local",
    "launch",
]

_lock = RLock()
_mc2_context = None
_bindings = set()


def bind(*, group, mesh_shape, current_stream=None, commrw=None, library=None):
    """Borrow the current NPU and one group rank. No process creation or collective.

    group.rank() and group.size() are group-relative. current_stream() is
    called on each launch without an explicit stream and defaults to Torch NPU.
    Supply exclusive CommRW resources for kernels that use UB_CTP.
    """
    with _lock:
        require_no_standalone_mesh()
        ctx = RankContext(group, mesh_shape, current_stream, commrw, library)
        for active in _bindings:
            if ctx.device == active.device and ctx._queues & active._queues:
                raise ValueError("CommRW channels already bound on this device")
        _bindings.add(ctx)
        return ctx


def bind_window(ctx, tensor, *, peer_ptrs=None, owner=None):
    """Borrow a contiguous data view without copying, registering or clearing it.

    peer_ptrs are the addresses of that exact view mapped into this rank,
    in group order. CTP-only views can derive addresses from the bound arena.
    Pass owner to retain a framework allocation whose views do not own storage.
    """
    if not isinstance(ctx, RankContext):
        raise TypeError("Expected a framework context from dist.bind")
    return ctx._bind_window(tensor, peer_ptrs, owner, signal=False)


def bind_signal(ctx, tensor, *, peer_ptrs=None, owner=None):
    """Bind a 64-byte aligned uint64 signal view in the registered CommRW arena.

    The caller initializes the counters. Binding preserves their current values.
    For hybrid kernels, pass the mapped addresses of the view as in bind_window.
    """
    if not isinstance(ctx, RankContext):
        raise TypeError("Expected a framework context from dist.bind")
    return ctx._bind_window(tensor, peer_ptrs, owner, signal=True)


def init_mesh(devices, mesh_shape, *, library=None, protocols=None, config=None):
    """Initialize a standalone rank mesh on the selected CANN runtime."""
    with _lock:
        if _bindings:
            raise RuntimeError("Finalize bound ranks before initializing a standalone mesh")
        if _mc2_context is not None:
            raise RuntimeError("Finalize the active MC2 context before initializing a standalone mesh")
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


def init(*, mc2):
    """Bind an MC2 session to a framework-owned HCCL group."""
    global _mc2_context
    with _lock:
        require_no_standalone_mesh()
        if _mc2_context is not None:
            raise RuntimeError("An MC2 context is already active")
        if not isinstance(mc2, Mc2Config):
            raise TypeError("Expected dist.Mc2Config")
        _mc2_context = Mc2Context(mc2)
        return _mc2_context


def alloc_window(shape, dtype, *, ctx=None, mesh=None, protocols=None):
    """Allocate a peer-visible window on every device in a standalone mesh."""
    if ctx is not None and mesh is not None:
        raise TypeError("Specify ctx or mesh, not both")
    if ctx is not None:
        mesh = ctx
    if not isinstance(mesh, MeshContext):
        raise TypeError("Expected a standalone mesh from dist.init_mesh")
    if protocols is not None and set(protocols) != set(mesh.protocols):
        raise ValueError("Mesh windows use the complete protocol set of their registered arena")
    return mesh._buffer(shape, dtype, shared=True)


def alloc_local(shape, dtype, *, mesh):
    """Allocate rank-local buffers on all devices in a standalone mesh."""
    return mesh._buffer(shape, dtype, shared=False)


def launch(kernel, *args, ctx=None, stream=None, mesh=None):
    """Submit an AIV communication or MC2 kernel with this launch's communication resources."""
    if isinstance(kernel, JITKernel):
        if kernel.execution_backend != "distributed":
            raise TypeError("dist.launch requires a distributed JIT kernel")
        kernel = kernel.adapter.kernel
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
    raise ValueError("Provide a bound rank, standalone mesh or MC2 context")


def alloc_signal(shape, *, ctx):
    """Allocate a symmetric uint64 window with zero-initialized counters."""
    if not isinstance(ctx, MeshContext):
        raise TypeError("Expected a standalone mesh from dist.init_mesh")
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


class _Host:
    @staticmethod
    def barrier(*, mesh):
        """Drain all private streams of a standalone mesh."""
        if not isinstance(mesh, MeshContext):
            raise TypeError("Expected a standalone mesh from dist.init_mesh")
        with mesh._lock:
            mesh._require()
            work = mesh._work
            if work is not None:
                mesh._wait(work)
            else:
                mesh._sync()
            return MeshWork(mesh, _done=True)


host = _Host()


def wait(work):
    """Wait for the submitted work and propagate any error."""
    if isinstance(work, RankWork):
        return work._ctx.wait(work)
    if isinstance(work, Mc2Work):
        with _lock:
            return work.wait()
    if isinstance(work, MeshWork):
        return work._mesh._wait(work)
    raise TypeError("Expected a work token from dist.host.barrier or dist.launch")


def close(resource):
    """Release a bound window or mesh buffer after all local and remote accesses finish."""
    if isinstance(resource, BoundWindow):
        return resource._ctx.close_window(resource)
    if isinstance(resource, MeshBuffer):
        return resource._mesh._close_buffer(resource)
    raise TypeError("Expected a bound window or mesh buffer")


def finalize(*, ctx=None, mesh=None):
    """Drain outstanding work and release resources owned by the context."""
    global _mc2_context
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
        if ctx is not None and ctx is not _mc2_context:
            raise ValueError("Expected the active MC2 context")
        if _mc2_context is None:
            raise RuntimeError("No active MC2 context")
        try:
            _mc2_context.close()
        finally:
            _mc2_context = None
