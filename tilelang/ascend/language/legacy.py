"""Explicit opt-in for V2 Jetty programs. Import this module as T."""

from dataclasses import dataclass

from tvm import arith, tirx
from tvm.script import tirx as _T

from tilelang.ascend import language as _language
from . import _communication as _impl

__tilelang_dialect__ = "ascend"


def __getattr__(name):
    return getattr(_language, name)


@dataclass(frozen=True)
class _Queue:
    slot: int
    owner: int


@dataclass(frozen=True)
class _BoundChannel:
    peer: tirx.PrimExpr
    queue: _Queue


def queue(slot, *, owner, exclusive=True):
    """Declare a logical exclusive queue; EP2 v1 supports only AIV 0 / slot 0."""
    if type(slot) is not int or type(owner) is not int or type(exclusive) is not bool:
        raise TypeError("T.queue requires static integer slot and owner, and bool exclusive")
    if (slot, owner, exclusive) != (0, 0, True):
        raise NotImplementedError("EP2 Jetty ABI supports only exclusive slot 0 on AIV 0")
    return _T.meta_var(_Queue(slot, owner))


def channel(peer, *, queue=None):
    """Select a legacy Jetty peer and an optional explicit queue."""
    ch = _impl._Channel(_impl._integer(peer, "int32", "peer", 0, 2**31 - 1))
    if queue is None:
        return _T.meta_var(ch)
    q = _impl._unwrap(queue)
    if not isinstance(q, _Queue):
        raise TypeError("queue must be a T.queue handle")
    return _T.meta_var(_BoundChannel(ch.peer, q))


def _channel_region(ch, region, *, signal=False, explicit=False):
    ch = _impl._unwrap(ch)
    if not isinstance(ch, (_impl._Channel, _BoundChannel)):
        raise TypeError("expected a T.channel handle")
    if explicit and not isinstance(ch, _BoundChannel):
        raise TypeError("enqueue requires a T.channel bound to a T.queue")
    if not explicit and isinstance(ch, _BoundChannel):
        raise NotImplementedError("a bound T.channel currently supports explicit enqueue only")
    ref = _impl._remote(region, signal=signal)
    if not arith.Analyzer().can_prove(ch.peer == ref.peer):
        raise ValueError("channel peer must match the remote region peer")
    return region


def enqueue_read(ch, remote_src, dst):
    """Stage a read on the channel's queue; issue it with T.commit(q)."""
    return _impl._read("jetty_read", _channel_region(ch, remote_src, explicit=True), dst)


def enqueue_write(ch, src, remote_dst):
    """Stage a write on the channel's queue."""
    return _impl._write("jetty_write", src, _channel_region(ch, remote_dst, explicit=True))


def enqueue_signal(ch, remote_flag, epoch):
    """Stage a notification without implying any payload ordering."""
    return _notify("jetty_signal", _channel_region(ch, remote_flag, signal=True, explicit=True), epoch)


def commit(q):
    """Publish the staged prefix of the single supported logical queue."""
    q = _impl._unwrap(q)
    if not isinstance(q, _Queue):
        raise TypeError("T.commit expects a T.queue handle")
    # The verifier replaces the static slot with the exact SSA Work sequence
    # before lowering to target TIR.
    _T.evaluate(_impl._call("jetty_commit_batch", "void", tirx.const(q.slot, "int32")))


def read(ch, remote_src, dst):
    return _impl._read("hcomm_read", _channel_region(ch, remote_src), dst)


def write(ch, src, remote_dst):
    return _impl._write("hcomm_write", src, _channel_region(ch, remote_dst))


def notify(ch, remote_flag, epoch):
    """Legacy Jetty notification."""
    return _notify("hcomm_notify", _channel_region(ch, remote_flag, signal=True), epoch)


def _notify(name, remote_flag, epoch):
    flag = _impl._remote(remote_flag, signal=True)
    epoch = _impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    return _impl._submit(name, _impl._operand(flag, "w"), epoch, peer=flag.peer)


def release(*, after):
    """Order legacy Jetty write Work handles."""
    after = _impl._unwrap(after)
    writes = after if isinstance(after, tuple) else (after,)
    first = _impl._unwrap(writes[0]) if writes else None
    if not isinstance(first, _impl._Work) or first.destination is None:
        raise TypeError("T.release requires at least one write Work")
    writes = _impl._write_dependencies(first.destination, writes, operation="T.release(after=...)")
    # The release effect uses its first operand only for the target peer;
    # the original TIR takes a remote descriptor, not necessarily a flag.
    _T.evaluate(_impl._call("hcomm_release", "void", _impl._operand(first.destination, "w"), *(w.token for w in writes)))


def poll(flag, epoch):
    """Wait for a legacy Jetty signal."""
    slot = _impl._region(flag, signal=True)
    epoch = _impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    _T.evaluate(_impl._call("hcomm_poll", "void", _impl.to_tile_region(slot, "r"), epoch))


def acquire(*regions):
    """Invalidate whole cache lines on the legacy Jetty path."""
    if not regions:
        raise ValueError("T.acquire requires at least one local data region")
    for value in regions:
        region = _impl._region(_impl._unwrap(value), signal=False)
        _T.evaluate(_impl._call("hcomm_acquire", "void", _impl.to_tile_region(region, "r")))


def read_signal(flag):
    """Sample a legacy Jetty signal."""
    slot = _impl._region(flag, signal=True)
    return _impl._call("hcomm_read_signal", "uint64", _impl.to_tile_region(slot, "r"))


def quiet(*, peer=None):
    """Drain already-published work on the current submitter's queue."""
    if peer is None:
        peer = tirx.const(-1, "int32")
    else:
        peer = _impl._integer(peer, "int32", "peer", 0, 2**31 - 1)
    _T.evaluate(_impl._call("hcomm_quiet", "void", peer))
