"""Public Ascend communication DSL. Semantic levels share the same TIR."""

from tvm import tirx
from tvm.script import tirx as _T

from . import _communication as _impl, comm_rw as _rw
from .progress import atomic_add, atomic_load, atomic_store, wait_until
from ._communication import get, put, rank, remote, signal, wait_signal, world_size

__all__ = (
    "atomic_load",
    "atomic_add",
    "atomic_store",
    "wait_until",
    "drain",
    "rank",
    "world_size",
    "remote",
    "get",
    "put",
    "wait",
    "signal",
    "wait_signal",
    "channel",
    "read",
    "write",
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


def channel(peer, *, protocol, workspace=None, owner=None, lane=0):
    """Select an exclusive CommRW channel for this peer.

    Use lane=bx for a multi-block kernel. The default lane 0 may only
    be used by block 0. Commit and drain are local to this peer and lane.
    """
    if protocol != "ub_ctp":
        raise ValueError("T.channel requires protocol='ub_ctp'")
    if owner is not None:
        raise NotImplementedError("CommRW uses the issuing block as the exclusive lane owner")
    return _rw.channel(peer, workspace, lane)


def commit(ch):
    """Submit the contiguous group of staged reads and writes on this channel."""
    _rw.control("commit", ch)


def read(ch, remote_src, dst, *, commit=None):
    """Read into local GM. Drain the channel before consuming dst."""
    _rw.transfer("read", ch, remote_src, dst, commit)


def write(ch, src, remote_dst, *, commit=None, notify=None):
    """Write a region, a uint64 value, or a region with a same-peer notification."""
    handle = _impl._unwrap(ch)
    if not isinstance(handle, _rw.Channel):
        raise TypeError("Expected a CommRW channel")
    src = _impl._unwrap(src)
    if isinstance(src, (int, tirx.PrimExpr)):
        if notify is not None or (commit is not None and commit is not True):
            raise ValueError("Scalar writes require immediate submission without notify")
        dest = _rw._peer(handle, remote_dst, signal=True)
        return _rw.emit(
            "write_value",
            _rw.access_ptr(handle.workspace, "rw"),
            handle.lane,
            _impl._operand(dest, "w"),
            _impl._integer(src, "uint64", "value", 0, 2**64 - 1),
        )
    if notify is not None:
        notify = _impl._unwrap(notify)
        if not isinstance(notify, tuple) or len(notify) != 2:
            raise TypeError("notify must be a (signal, epoch) tuple")
        if commit is not None and commit is not True:
            raise ValueError("Writes with notify require immediate submission")
        return _rw.transfer("write_notify", handle, remote_dst, src, True, *notify)
    return _rw.transfer("write", handle, remote_dst, src, commit)


def drain(ch):
    """Wait for already committed CommRW transfers, without publishing a staged tail."""
    _rw.control("drain", ch)
