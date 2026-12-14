"""AIN-style peer operations, Hcomm transfer controls and Jetty scheduling.

All lengths and indices are in elements. HCCL handles, physical addresses,
memory ordering implementation and request lowering do not belong in this IR.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod

from tvm import arith, ir, tirx
from tvm.script import tirx as _T

from tilelang.language.kernel import kernel_launch_factory

from .kernel import Kernel as LocalKernel, MixedKernel

from tilelang.utils.language import to_buffer_region, to_tile_region

_DATA_DTYPES = {"int32", "float32", "float16", "bfloat16"}


@dataclass(frozen=True)
class _Remote:
    region: tirx.BufferRegion
    peer: tirx.PrimExpr
    is_signal: bool


@dataclass(frozen=True)
class _Channel:
    peer: tirx.PrimExpr


@dataclass(frozen=True)
class _Work:
    token: tirx.Var
    kind: str
    peer: tirx.PrimExpr | None
    destination: _Remote | None = None


def _unwrap(value):
    return value.value if isinstance(value, _T.meta_var) else value


def _call(name, dtype, *args):
    return tirx.Call(dtype, ir.Op.get("tl.distributed." + name), list(args))


def rank():
    """Logical rank in the active world."""
    return _call("rank", "int32")


def world_size():
    """Number of ranks in the active world."""
    return _call("world_size", "int32")


@kernel_launch_factory
@contextmanager
def _mesh_kernel(*, mesh, blocks: int, mixed: bool = False, prelude: str | None = None):
    """Bind logical mesh coordinates followed by the local block ID.

    Mesh is a static shape (1 or 2 dimensions). The host establishes
    communicator rank order in row-major mesh order; it may place those
    ranks on arbitrary devices. This does not infer physical topology or
    add any synchronization. mixed=True reuses the one-active-AIV launch.
    """
    if not isinstance(mesh, tuple) or not 1 <= len(mesh) <= 2 or any(type(n) is not int or n <= 0 for n in mesh):
        raise ValueError("mesh must be a tuple of one or two positive static extents")
    if prod(mesh) > 2**31 - 1:
        raise ValueError("mesh size exceeds int32 rank range")
    if type(blocks) is not int or blocks <= 0:
        raise ValueError("blocks must be a positive static integer")
    if type(mixed) is not bool:
        raise TypeError("mixed must be a bool")
    _T.func_attr({"tl.distributed.mesh_shape": list(mesh)})
    frame = MixedKernel(blocks, sids=1, prelude=prelude) if mixed else LocalKernel(blocks, prelude=prelude)
    with frame as binding:
        bx = binding[0] if mixed else binding
        r = rank()
        coords = (r,) if len(mesh) == 1 else (r // mesh[1], r % mesh[1])
        yield (*coords, bx)


def _integer(value, dtype, name, lo, hi):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a scalar integer")
    if isinstance(value, int):
        if not lo <= value <= hi:
            raise ValueError(f"{name} is outside [{lo}, {hi}]")
        if dtype == "uint64" and value >= 2**63:
            return tirx.Cast("uint64", tirx.const(value - 2**64, "int64"))
        return tirx.const(value, dtype)
    if not isinstance(value, tirx.PrimExpr) or not str(value.dtype).startswith(("int", "uint")) or "x" in str(value.dtype):
        raise TypeError(f"{name} must be a scalar integer")
    value = arith.Analyzer().simplify(value)
    if isinstance(value, tirx.IntImm) and not lo <= value.value <= hi:
        raise ValueError(f"{name} is outside [{lo}, {hi}]")
    if dtype == "int32" and value.dtype != "int32":
        raise TypeError(f"{name} must be int32")
    return value if value.dtype == dtype else tirx.Cast(dtype, value)


def _region(value, *, signal):
    r = to_buffer_region(value)
    if r.buffer.scope() != "global":
        raise ValueError("P0 communication requires a GM buffer")
    dtype = str(r.buffer.dtype)
    if signal and dtype != "uint64":
        raise TypeError("A signal slot must be uint64")
    if not signal and dtype not in _DATA_DTYPES:
        raise TypeError("Unsupported communication data type")
    analyzer = arith.Analyzer()
    for bound, dim in zip(r.region, r.buffer.shape):
        if any(analyzer.can_prove(c) for c in (bound.min < 0, bound.extent < 0, bound.min + bound.extent > dim)):
            raise ValueError("Communication slice is out of bounds")
    stride = 1
    for dim, actual in reversed(list(zip(r.buffer.shape, r.buffer.strides))):
        if not analyzer.can_prove(actual == stride):
            raise ValueError("P0 requires compact row-major GM storage")
        stride *= dim
    if signal:
        if not all(analyzer.can_prove(b.extent == 1) for b in r.region):
            raise ValueError("Expected exactly one uint64 signal slot")
    else:
        nonempty = not any(analyzer.can_prove(b.extent == 0) for b in r.region)
        if nonempty:
            outer_multi = False
            for b, dim in zip(r.region, r.buffer.shape):
                if outer_multi and not (analyzer.can_prove(b.min == 0) and analyzer.can_prove(b.extent == dim)):
                    raise ValueError("P0 requires a contiguous GM tile")
                outer_multi |= not analyzer.can_prove(b.extent <= 1)
    return r


def remote(region, *, peer, peer_offsets=None):
    """Describe a peer region.

    With peer_offsets, borrow an existing UB_MEM mapping (e.g. DeepGEMM).
    The caller supplies a 1-D UB table of signed byte deltas from local GM
    to each peer's corresponding GM base. The self entry must be zero.
    The table and mapping must remain valid until all copies complete. The
    caller owns the dynamic index bounds, 32-byte alignment, inter-rank
    ordering and visibility. No mesh registration or signals are emitted.
    Use compact 1-D uint8 slices for T.copy between GM and UB. T.publish
    accepts an aligned 8-byte control slot in the same mapping. Both
    operations require a manually synchronized AIV schedule.
    """
    if peer_offsets is not None:
        from .comm_rw import mapped_region

        return mapped_region(region, peer, peer_offsets)
    p = _integer(peer, "int32", "peer", 0, 2**31 - 1)
    is_signal = str(to_buffer_region(region).buffer.dtype) == "uint64"
    return _T.meta_var(_Remote(_region(region, signal=is_signal), p, is_signal))


def _remote(value, *, signal):
    value = _unwrap(value)
    if not isinstance(value, _Remote) or value.is_signal != signal:
        kind = "signal slot" if signal else "data region"
        raise TypeError(f"Expected T.remote(...) describing a {kind}")
    return value


def _operand(ref, access):
    return _call("remote", "handle", to_tile_region(ref.region, access), ref.peer)


def _match(a, b):
    if a.buffer.dtype != b.buffer.dtype:
        raise TypeError("Transfer source and destination must have matching dtypes")
    analyzer = arith.Analyzer()

    def shape(r):
        return [x.extent for x in r.region if not analyzer.can_prove(x.extent == 1)]

    lhs, rhs = shape(a), shape(b)
    if len(lhs) != len(rhs) or any(not analyzer.can_prove(x == y) for x, y in zip(lhs, rhs)):
        raise ValueError("Transfer source and destination must have matching tile shapes")


def _submit(name, *args, peer=None, destination=None):
    # Emit once at submission, not on T.wait or each reuse of a Work.
    return _T.meta_var(_Work(_T.bind(_call(name, "handle", *args)), name, peer, destination))


def _write(name, src, remote_dst):
    src = _region(src, signal=False)
    ref = _remote(remote_dst, signal=False)
    _match(src, ref.region)
    return _submit(name, to_tile_region(src, "r"), _operand(ref, "w"), peer=ref.peer, destination=ref)


def put(src, remote_dst):
    """Submit a write; wait on the returned Work before reusing src."""
    return _write("put", src, remote_dst)


_JETTY_STAGED = {"jetty_write", "jetty_read", "jetty_signal"}


def _read(name, remote_src, dst):
    ref = _remote(remote_src, signal=False)
    dst = _region(dst, signal=False)
    _match(ref.region, dst)
    return _submit(name, _operand(ref, "r"), to_tile_region(dst, "w"), peer=ref.peer)


def get(remote_src, dst):
    """Submit a read; wait on the returned Work before consuming dst."""
    return _read("get", remote_src, dst)


def _write_dependencies(ref, after, *, operation="T.signal(after=...)"):
    after = _unwrap(after)
    works = tuple(_unwrap(w) for w in after) if isinstance(after, tuple) else (_unwrap(after),)
    analyzer = arith.Analyzer()
    for work in works:
        if not isinstance(work, _Work) or work.kind not in {"put", "hcomm_write", "jetty_write"}:
            raise TypeError(f"{operation} expects T.put, T.write or T.enqueue_write requests")
        if not analyzer.can_prove(work.peer == ref.peer):
            raise ValueError(f"{operation}: write dependencies must target the same rank")
    if len({w.token for w in works}) != len(works):
        raise ValueError(f"Duplicate {operation} dependency")
    return works


def signal(remote_signal, epoch, *, after=()):
    """Publish a generation without moving payload.

    ``after`` is one write Work or a static tuple of write Work to the same
    peer. Explicit Jetty writes must have been committed first.
    All writes must be remotely ordered before this notification. Slot reuse
    requires a separate consumer acknowledgement and is not implied here.
    """
    ref = _remote(remote_signal, signal=True)
    works = _write_dependencies(ref, after)
    epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    return _submit("signal_epoch", _operand(ref, "w"), epoch, *(w.token for w in works), peer=ref.peer)


def wait_signal(local_signal, epoch, *, acquire=()):
    """Wait for an exact generation, then acquire the listed local GM regions.

    An empty tuple waits for the control signal only. The caller must not let
    the producer skip this generation or overwrite data before consumption.
    """
    slot = _region(local_signal, signal=True)
    acquire = _unwrap(acquire)
    payloads = acquire if isinstance(acquire, tuple) else (acquire,)
    regions = [to_tile_region(_region(_unwrap(value), signal=False), "r") for value in payloads]
    epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    _T.evaluate(_call("wait_signal", "void", to_tile_region(slot, "r"), epoch, *regions))
