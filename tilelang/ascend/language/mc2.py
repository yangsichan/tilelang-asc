"""MC2 collective tasks have independent preparation, submission and completion."""

from dataclasses import dataclass

from tvm import tirx
from tvm.script import tirx as _T

from ._communication import _call, _integer, _region, _unwrap
from tilelang.utils.language import to_tile_region

__all__ = (
    "mc2_all_gather",
    "mc2_all_reduce",
    "mc2_reduce_scatter",
    "mc2_all_to_all",
    "mc2_all_to_all_varlen",
    "mc2_all_to_all_v_write",
    "mc2_commit",
    "mc2_wait",
)


@dataclass(frozen=True)
class _Mc2Work:
    token: tirx.Var


def _prepare(name, x, y, repeat, *args):
    if type(repeat) is not int or not 1 <= repeat <= 255:
        raise ValueError("MC2 repeat must be a static integer in 1..255")
    src, dst = _region(x, signal=False), _region(y, signal=False)
    if src.buffer.data.same_as(dst.buffer.data):
        raise ValueError("MC2 requires disjoint input and output buffers")
    if src.buffer.dtype != dst.buffer.dtype:
        raise TypeError("MC2 requires matching dtypes")
    call = _call(name, "int32", to_tile_region(src, "r"), to_tile_region(dst, "w"), *args, tirx.const(repeat, "int32"))
    return _T.meta_var(_Mc2Work(_T.bind(call)))


def _reduce(op):
    ops = ("sum", "prod", "max", "min")
    if op not in ops:
        raise ValueError("MC2 reduction must be sum, prod, max or min")
    return tirx.const(ops.index(op), "int32")


def _table(value):
    region = _region(value, signal=False, table=True)
    if len(region.region) != 1:
        raise ValueError("Expected a one-dimensional uint64 table")
    return to_tile_region(region, "r")


def mc2_all_gather(x, y, *, repeat=1):
    """Collect each rank's contiguous contributions in rank-major order."""
    return _prepare("mc2_all_gather", x, y, repeat)


def mc2_all_reduce(x, y, *, op, repeat=1):
    """Reduce equally sized inputs and return the full result on each rank."""
    return _prepare("mc2_all_reduce", x, y, repeat, _reduce(op))


def mc2_reduce_scatter(x, y, *, op, repeat=1):
    """Reduce rank-major shards and return the local shard."""
    return _prepare("mc2_reduce_scatter", x, y, repeat, _reduce(op))


def mc2_all_to_all(x, y, *, count, repeat=1):
    """Exchange count elements with every peer, including self, per repetition."""
    if type(count) is not int or not 1 <= count < 2**63:
        raise ValueError("MC2 count must be a positive static integer")
    return _prepare("mc2_all_to_all", x, y, repeat, tirx.const(count, "int64"))


def mc2_all_to_all_varlen(x, y, *, send_counts, send_displs, recv_counts, recv_displs, repeat=1):
    """Exchange variable-sized slices. Counts and displacements are in elements."""
    tables = tuple(_table(t) for t in (send_counts, send_displs, recv_counts, recv_displs))
    return _prepare("mc2_all_to_all_varlen", x, y, repeat, *tables)


def mc2_all_to_all_v_write(x, *, send_offsets, send_sizes, remote_win_offset, local_data_size):
    """Write byte slices into the MC2 group's bound receive window."""
    call = _call(
        "mc2_all_to_all_v_write",
        "int32",
        to_tile_region(_region(x, signal=False), "r"),
        _table(send_offsets),
        _table(send_sizes),
        _integer(remote_win_offset, "uint64", "remote_win_offset", 0, 2**64 - 1),
        _integer(local_data_size, "uint64", "local_data_size", 0, 2**64 - 1),
    )
    return _T.meta_var(_Mc2Work(_T.bind(call)))


def _request(work, op):
    work = _unwrap(work)
    if not isinstance(work, _Mc2Work):
        raise TypeError(f"T.{op} expects an MC2 Work")
    _T.evaluate(_call(op, "void", work.token))


def mc2_commit(work):
    """Notify the selected MC2 engine to run the prepared task."""
    _request(work, "mc2_commit")


def mc2_wait(work):
    """Wait for the selected MC2 engine, not a Jetty SQ or CQ."""
    _request(work, "mc2_wait")
