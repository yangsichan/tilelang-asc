"""Public Ascend communication DSL. Semantic levels share the same TIR."""

from dataclasses import dataclass

from tvm import arith, tirx
from tvm.script import tirx as _T

from . import _communication as _impl, comm_rw as _rw
from .comm_rw import comm_batch
from . import progress as _progress
from .progress import atomic_load, publish, progress_add, wait_until
from ._communication import get, put, rank, remote, signal, wait_signal, world_size

__all__ = (
    "atomic_load",
    "publish",
    "progress_add",
    "wait_until",
    "write_value",
    "comm_batch",
    "drain",
    "write_notify",
    "rank",
    "world_size",
    "remote",
    "get",
    "put",
    "wait",
    "signal",
    "wait_signal",
    "read_signal",
    "quiet",
    "channel",
    "read",
    "write",
    "release",
    "notify",
    "poll",
    "acquire",
    "queue",
    "enqueue_read",
    "enqueue_write",
    "enqueue_signal",
    "commit",
)


def wait(work):
    """Wait for a Work's completion; only window Get also acquires payload."""
    work = _impl._unwrap(work)
    if not isinstance(work, _impl._Work):
        raise TypeError("T.wait expects an AIV communication Work")
    if work.kind in {"get", "put"}:
        op = "wait"
    elif work.kind in _impl._JETTY_STAGED:
        op = "jetty_wait_transport"
    elif work.kind in {"hcomm_read", "hcomm_write", "hcomm_notify", "signal_epoch"}:
        op = "hcomm_wait_transport"
    else:
        raise TypeError("T.wait does not accept this communication Work kind")
    _T.evaluate(_impl._call(op, "void", work.token))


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


def channel(peer, *, queue=None, protocol=None, workspace=None, owner=None, lane=0):
    """Select a logical peer channel; this does not reserve a physical SQ."""
    if owner is not None or lane != 0:
        raise NotImplementedError("Only the default exclusive owner on lane 0 is available")
    if protocol is not None or workspace is not None:
        if protocol != "ub_ctp" or queue is not None:
            raise ValueError("CommRW requires ub_ctp and cannot bind a Jetty queue")
        return _rw.channel(peer, workspace)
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
    if isinstance(q, (_rw.Channel, _rw.Batch)):
        return _rw.control("commit", q)
    if not isinstance(q, _Queue):
        raise TypeError("T.commit expects a T.queue handle")
    # The verifier replaces the static slot with the exact SSA Work sequence
    # before lowering to target TIR.
    _T.evaluate(_impl._call("jetty_commit_batch", "void", tirx.const(q.slot, "int32")))


def read(ch, remote_src, dst, *, commit=None):
    """Submit a channel read. Wait and acquire before consuming dst."""
    if isinstance(_impl._unwrap(ch), _rw.Channel):
        return _rw.transfer("read", ch, remote_src, dst, commit)
    if commit is not None:
        raise TypeError("commit requires an explicit CommRW channel")
    return _impl._read("hcomm_read", _channel_region(ch, remote_src), dst)


def write(ch, src, remote_dst, *, commit=None):
    """Submit a channel write."""
    if isinstance(_impl._unwrap(ch), _rw.Channel):
        return _rw.transfer("write", ch, remote_dst, src, commit)
    if commit is not None:
        raise TypeError("commit requires an explicit CommRW channel")
    return _impl._write("hcomm_write", src, _channel_region(ch, remote_dst))


def write_value(ch, target, value, *, commit=True):
    """Immediately submit one uint64 write. No payload ordering is implied."""
    ch = _impl._unwrap(ch)
    if not isinstance(ch, _rw.Channel) or ch.batch or commit is not True:
        raise ValueError("write_value requires an ordinary committed CommRW channel")
    dest = _rw._peer(ch, target, signal=True)
    _rw.emit(
        "write_value", _rw.access_ptr(ch.workspace, "rw"), _impl._operand(dest, "w"), _impl._integer(value, "uint64", "value", 0, 2**64 - 1)
    )


def notify(ch, remote_flag, epoch):
    """Submit a channel notification with no implicit write dependency."""
    channel_ref = _impl._unwrap(ch)
    if isinstance(channel_ref, _rw.Channel):
        if channel_ref.batch:
            raise ValueError("notify requires an ordinary channel")
        flag = _rw._peer(channel_ref, remote_flag, signal=True)
        return _rw.emit(
            "notify",
            _rw.access_ptr(channel_ref.workspace, "rw"),
            _impl._operand(flag, "w"),
            _impl._integer(epoch, "uint64", "epoch", 1, 2**64 - 1),
        )
    return _notify("hcomm_notify", _channel_region(ch, remote_flag, signal=True), epoch)


def _notify(name, remote_flag, epoch):
    flag = _impl._remote(remote_flag, signal=True)
    epoch = _impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    return _impl._submit(name, _impl._operand(flag, "w"), epoch, peer=flag.peer)


def release(ch=None, *, after=None):
    """Order a write or tuple of writes to one peer, without publishing a signal."""
    if ch is not None:
        channel_ref = _impl._unwrap(ch)
        if after is not None or not isinstance(channel_ref, _rw.Channel) or channel_ref.batch:
            raise TypeError("V3 release requires one ordinary CommRW channel")
        # 9.2.1 has no weaker primitive proving publication for this channel.
        return drain(ch)
    after = _impl._unwrap(after)
    writes = after if isinstance(after, tuple) else (after,)
    first = _impl._unwrap(writes[0]) if writes else None
    if not isinstance(first, _impl._Work) or first.destination is None:
        raise TypeError("T.release requires at least one write Work")
    writes = _impl._write_dependencies(first.destination, writes, operation="T.release(after=...)")
    # The release effect uses its first operand only for the target peer;
    # the original TIR takes a remote descriptor, not necessarily a flag.
    _T.evaluate(_impl._call("hcomm_release", "void", _impl._operand(first.destination, "w"), *(w.token for w in writes)))


def poll(flag, epoch, *, scope="window"):
    """Wait for an exact epoch. Use scope="device" for a local JIT uint64 word."""
    if scope == "device":
        return _progress.poll_epoch(flag, epoch)
    if scope != "window":
        raise ValueError("Expected window or device scope")
    slot = _impl._region(flag, signal=True)
    epoch = _impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    _T.evaluate(_impl._call("hcomm_poll", "void", _impl.to_tile_region(slot, "r"), epoch))


def acquire(*regions, consumer="scalar", after=None):
    """Acquire local data for a consumer.

    With after=(control, target), the JIT path waits for a uint64 epoch
    (equal) or a uint32 counter or shard sum (at least target), then
    establishes scalar or MTE2 visibility. Without after, the mesh path
    requires prior completion and exclusively owned clean cache lines.
    """
    if after is not None:
        return _progress.acquire(regions, consumer, after)
    if consumer != "scalar":
        raise NotImplementedError("Only scalar cache acquisition is supported")
    if not regions:
        raise ValueError("T.acquire requires at least one local data region")
    for value in regions:
        region = _impl._region(_impl._unwrap(value), signal=False)
        _T.evaluate(_impl._call("hcomm_acquire", "void", _impl.to_tile_region(region, "r")))


def read_signal(flag, *, scope="window"):
    """Sample a window or local device signal once, without acquiring data."""
    if scope == "device":
        return _progress.read_epoch(flag)
    if scope != "window":
        raise ValueError("Expected window or device scope")
    slot = _impl._region(flag, signal=True)
    return _impl._call("hcomm_read_signal", "uint64", _impl.to_tile_region(slot, "r"))


def quiet(*, peer=None):
    """Drain already-published work on the current submitter's queue."""
    if peer is None:
        peer = tirx.const(-1, "int32")
    else:
        peer = _impl._integer(peer, "int32", "peer", 0, 2**31 - 1)
    _T.evaluate(_impl._call("hcomm_quiet", "void", peer))


def drain(ch):
    """Wait for already committed CommRW transfers, without publishing a staged tail."""
    _rw.control("drain", ch)


def write_notify(ch, src, remote_dst, *, signal, epoch, commit=None):
    """Issue one committed CommRW write with a same-peer notification."""
    if commit is not None and commit is not True:
        raise NotImplementedError("Write-with-notify requires immediate commit")
    _rw.transfer("write_notify", ch, remote_dst, src, True, signal, epoch)
