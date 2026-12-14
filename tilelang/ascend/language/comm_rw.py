"""Ascend 950 CommRW. Explicit channels use domain completion, unlike V2 Work."""

from dataclasses import dataclass
from math import prod

from tvm import arith, tirx
from tvm.script import tirx as _T

from tilelang.language.builtin import access_ptr
from tilelang.utils.language import is_shared, to_buffer_region, to_tile_region
from . import _communication as impl


@dataclass(frozen=True)
class Channel:
    peer: tirx.PrimExpr
    workspace: tirx.Buffer
    batch: bool = False


@dataclass(frozen=True)
class Batch:
    member: Channel

    def __getitem__(self, peer):
        if not arith.Analyzer().can_prove(self.member.peer == peer):
            raise ValueError("Unknown peer for this CommRW batch")
        return self.member


def comm_batch(channels, *, workspace):
    """Use one SDK batch handle on a dedicated channel and a 512-byte UB buffer."""
    channels = impl._unwrap(channels)
    if len(channels) != 1:
        raise NotImplementedError("Native batch currently requires one channel")
    ch = impl._unwrap(channels[0])
    if not isinstance(ch, Channel) or ch.batch:
        raise TypeError("Expected a single ordinary CommRW channel")
    return _T.meta_var(Batch(Channel(ch.peer, _workspace(workspace), True)))


def _workspace(workspace):
    ws = impl._unwrap(workspace)
    if not isinstance(ws, tirx.Buffer) or not is_shared(ws) or str(ws.dtype) != "uint8" or int(prod(ws.shape)) != 512:
        raise ValueError("CommRW requires an exclusive 512-byte uint8 UB workspace")
    return ws


def channel(peer, workspace):
    if workspace is None:
        from .allocate import alloc_shared

        workspace = alloc_shared((512,), "uint8")
    return _T.meta_var(Channel(impl._integer(peer, "int32", "peer", 0, 2**31 - 1), _workspace(workspace)))


def emit(name, *args):
    _T.evaluate(impl._call("v3_" + name, "void", *args))


def control(name, ch):
    ch = impl._unwrap(ch)
    if isinstance(ch, Batch):
        ch, name = ch.member, "batch_" + name
    elif not isinstance(ch, Channel) or ch.batch:
        raise TypeError("Commit and drain require an ordinary channel or the whole batch")
    emit(name, access_ptr(ch.workspace, "rw"), ch.peer)


def _peer(ch, value, signal=False):
    ref = impl._remote(value, signal=signal)
    if not arith.Analyzer().can_prove(ch.peer == ref.peer):
        raise ValueError("Remote region and CommRW channel must agree on peer")
    return ref


def transfer(op, ch, remote, local, commit, signal=None, epoch=None):
    if commit is not None and type(commit) is not bool:
        raise TypeError("commit must be static")
    ch = impl._unwrap(ch)
    if not isinstance(ch, Channel):
        raise TypeError("Expected a CommRW channel")
    ref = _peer(ch, remote)
    region = impl._region(local, signal=False)
    impl._match(ref.region, region)
    if arith.Analyzer().can_prove(prod(b.extent for b in region.region) <= 0):
        raise ValueError("CommRW transfers must be nonempty")
    reading = op == "read"
    args = (access_ptr(ch.workspace, "rw"), impl._operand(ref, "r" if reading else "w"), to_tile_region(region, "w" if reading else "r"))
    if ch.batch:
        if commit is not None or op not in ("read", "write"):
            raise ValueError("Batch members only support staged reads and writes")
        emit("batch_" + op, *args)
    elif op == "write_notify":
        flag = _peer(ch, signal, signal=True)
        emit(op, *args, impl._operand(flag, "w"), impl._integer(epoch, "uint64", "epoch", 1, 2**64 - 1))
    else:
        emit(op, *args, tirx.const(int(commit is not False), "int32"))


def remote_copy(ref, dst):
    """Issue one MTE2 load into a caller-owned UB tile. Synchronize explicitly."""
    ref = impl._remote(ref, signal=False)
    local = to_buffer_region(dst)
    if not is_shared(local.buffer):
        raise TypeError("Remote T.copy requires a UB destination")
    impl._match(ref.region, local)
    analyzer = arith.Analyzer()
    multi = False
    for bound, size in zip(local.region, local.buffer.shape):
        if any(analyzer.can_prove(c) for c in (bound.min < 0, bound.extent <= 0, bound.min + bound.extent > size)):
            raise ValueError("Remote T.copy destination exceeds its UB allocation")
        if multi and not (analyzer.can_prove(bound.min == 0) and analyzer.can_prove(bound.extent == size)):
            raise ValueError("Remote T.copy requires a contiguous UB tile")
        multi |= not analyzer.can_prove(bound.extent <= 1)
    if local.buffer.strides:
        raise ValueError("Remote T.copy requires compact UB storage")
    width = 2 if str(local.buffer.dtype) in {"float16", "bfloat16"} else 4
    for region in (ref.region, local):
        start = region.buffer.elem_offset
        for i, b in enumerate(region.region):
            start = start + b.min * prod(region.buffer.shape[i + 1 :])
        n = prod(b.extent for b in region.region)
        if analyzer.can_prove(n <= 0) or any(analyzer.can_prove((v * width) % 32 != 0) for v in (start, n)):
            raise ValueError("Remote T.copy offsets and size must be 32-byte aligned and nonempty")
    emit("pull", impl._operand(ref, "r"), access_ptr(local, "w"))


@dataclass(frozen=True)
class MappedRegion:
    """Borrowed single-rank byte view backed by an external UB_MEM arena."""

    region: tirx.BufferRegion
    peer: tirx.PrimExpr
    offsets: tirx.Buffer


def _compact_span(value, dtype):
    region = to_buffer_region(impl._unwrap(value))
    buf = region.buffer
    analyzer = arith.Analyzer()
    if buf.dtype != dtype or len(buf.shape) != 1 or (buf.strides and not analyzer.can_prove(buf.strides[0] == 1)):
        raise TypeError(f"Mapped UB_MEM expects a compact 1-D {dtype} region")
    span = region.region[0]
    if any(analyzer.can_prove(c) for c in (span.min < 0, span.extent <= 0, span.min + span.extent > buf.shape[0])):
        raise ValueError("Mapped UB_MEM slice outside its buffer or empty")
    return region


def mapped_region(region, peer, offsets):
    region = _compact_span(region, "uint8")
    if region.buffer.scope() != "global":
        raise ValueError("Mapped UB_MEM expects a GM byte region")
    table = impl._unwrap(offsets)
    if not isinstance(table, tirx.Buffer) or not is_shared(table):
        raise TypeError("Mapped UB_MEM needs a UB table of int64 byte offsets")
    _compact_span(table, "int64")
    world = int(table.shape[0])
    if not 1 <= world <= 256:
        raise ValueError("Mapped UB_MEM requires 1..256 peer offsets")
    p = impl._integer(peer, "int32", "peer", 0, world - 1)
    return _T.meta_var(MappedRegion(region, p, table))


def mapped_copy(ref, local, *, read, l2_cache_ctrl):
    """Lower a borrowed symmetric mapping through the normal MTE copy path."""
    from .copy_op import copy

    local = _compact_span(local, "uint8")
    if not is_shared(local.buffer):
        raise ValueError("Mapped UB_MEM requires a UB endpoint")
    analyzer = arith.Analyzer()
    start = ref.region.buffer.elem_offset + ref.region.region[0].min
    count = analyzer.simplify(ref.region.region[0].extent)
    ub_start = local.buffer.elem_offset + local.region[0].min
    if not analyzer.can_prove(count == local.region[0].extent):
        raise ValueError("Mapped UB_MEM requires equal byte counts")
    if not isinstance(count, tirx.IntImm) or int(count) <= 0 or int(count) > 2**32 - 1:
        raise ValueError("Mapped UB_MEM requires a static positive uint32 byte count")
    if any(analyzer.can_prove(v % 32 != 0) for v in (start, ub_start, count)):
        raise ValueError("Mapped UB_MEM needs 32-byte aligned addresses and size")
    # Model the remote allocation as its own fixed-size tile. The signed
    # displacement selects a rank, and is not an index into the local tile.
    delta = ref.offsets[ref.peer]
    gm = tirx.decl_buffer((count,), "uint8", data=ref.region.buffer.data, elem_offset=tirx.Cast("int64", start) + delta)
    ub = tirx.decl_buffer((count,), "uint8", data=local.buffer.data, elem_offset=ub_start)
    if read:
        return copy(gm, ub, l2_cache_ctrl=l2_cache_ctrl)
    return copy(ub, gm, l2_cache_ctrl=l2_cache_ctrl)
