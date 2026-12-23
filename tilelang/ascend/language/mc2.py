"""MC2 collective tasks have independent preparation, submission and completion."""

from dataclasses import dataclass
from math import prod

from tvm import arith, tirx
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
    auto_commit: bool


def _regions(x, y):
    src, dst = _region(x, signal=False), _region(y, signal=False)
    if src.buffer.data.same_as(dst.buffer.data):
        raise ValueError("MC2 requires disjoint input and output buffers")
    if src.buffer.dtype != dst.buffer.dtype:
        raise TypeError("MC2 requires matching dtypes")
    return src, dst


def _ranks(world_size):
    if world_size is not None and (type(world_size) is not int or not 2 <= world_size <= 0xFFFFFFFF):
        raise ValueError("MC2 requires a static world_size >= 2")
    # PrepareDistributed resolves zero from the enclosing kernel's mesh.
    return tirx.const(world_size or 0, "uint32")


def _prepare(name, commit, *args):
    if type(commit) is not bool:
        raise TypeError("MC2 commit must be a compile-time bool")
    call = _call(name, "int32", *args, tirx.const(commit, "bool"))
    return _T.meta_var(_Mc2Work(_T.bind(call), commit))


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


def _element_count(region):
    size = arith.Analyzer().simplify(prod(tirx.Cast("int64", axis.extent) for axis in region.region))
    if not isinstance(size, tirx.IntImm) or size.value <= 0:
        raise ValueError("MC2 requires a positive static element count")
    return size.value


def _check_fixed_layout(name, nx, ny, ranks, count, stride, repeat):
    """Check known element counts now and recheck after mesh resolution."""
    if (count is not None and count < 1) or (repeat is not None and not 1 <= repeat <= 255):
        raise ValueError(f"Invalid {name} layout count or repeat")
    if (stride is not None and stride < 0) or (name == "mc2_all_reduce" and stride != 0):
        raise ValueError(f"Invalid {name} layout stride")
    # A runtime value must be at least one. The template checks the actual values.
    total = (count or 1) * (repeat or 1)
    pitch = stride or total
    if pitch < total:
        raise ValueError(f"Invalid {name} layout: stride_count would overlap adjacent ranks")
    sharded = (ranks - 1) * pitch + total
    if nx < (sharded if name in {"mc2_reduce_scatter", "mc2_all_to_all"} else total):
        raise ValueError(f"Invalid {name} layout: input is too small")
    if ny < (sharded if name in {"mc2_all_gather", "mc2_all_to_all"} else total):
        raise ValueError(f"Invalid {name} layout: output is too small")


def _fixed(name, x, y, world_size, count, stride_count, repeat, commit, *args):
    ranks = _ranks(world_size)
    src, dst = _regions(x, y)
    nx, ny = _element_count(src), _element_count(dst)
    rounds = _integer(repeat, "uint64", "repeat", 1, 255)
    stride = _integer(stride_count, "uint64", "stride_count", 0, 2**64 - 1)
    count_name = {"mc2_all_gather": "send_count", "mc2_reduce_scatter": "recv_count"}.get(name, "count")
    if count is None:
        capacity = ny if name == "mc2_reduce_scatter" else nx
        if name == "mc2_all_to_all" or not isinstance(rounds, tirx.IntImm) or capacity % rounds.value:
            raise ValueError(f"Specify {count_name} for this MC2 layout")
        count = capacity // rounds.value
    elements = _integer(count, "uint64", count_name, 1, 2**64 - 1)
    static = [v.value if isinstance(v, tirx.IntImm) else None for v in (elements, stride, rounds)]
    _check_fixed_layout(name, nx, ny, world_size or 2, *static)
    return _prepare(name, commit, to_tile_region(src, "r"), to_tile_region(dst, "w"), *args, ranks, elements, stride, rounds)


def mc2_all_gather(x, y, *, world_size=None, send_count=None, stride_count=0, repeat=1, commit=False):
    """Gather send_count elements per round into rank-major slots of y.

    The mesh determines the rank count. An explicit world_size must agree.
    A zero stride selects packed slots of send_count * repeat elements.
    With commit=True all rounds are submitted at preparation. Otherwise call
    mc2_commit once per round. Always call mc2_wait once per round in order.
    """
    return _fixed("mc2_all_gather", x, y, world_size, send_count, stride_count, repeat, commit)


def mc2_all_reduce(x, y, *, op, world_size=None, count=None, repeat=1, commit=False):
    """Reduce count contiguous elements per round. By default the rounds cover x."""
    return _fixed("mc2_all_reduce", x, y, world_size, count, 0, repeat, commit, _reduce(op))


def mc2_reduce_scatter(x, y, *, op, world_size=None, recv_count=None, stride_count=0, repeat=1, commit=False):
    """Reduce rank-major slots of x and receive recv_count contiguous elements per round.

    stride_count is the pitch between input ranks in elements. Zero packs
    recv_count * repeat elements per rank. By default the rounds cover y.
    """
    return _fixed("mc2_reduce_scatter", x, y, world_size, recv_count, stride_count, repeat, commit, _reduce(op))


def mc2_all_to_all(x, y, *, count, world_size=None, stride_count=0, repeat=1, commit=False):
    """Exchange count elements per peer per round, including self.

    stride_count applies to both input and output rank slots. Zero selects
    the packed pitch count * repeat.
    """
    return _fixed("mc2_all_to_all", x, y, world_size, count, stride_count, repeat, commit)


def mc2_all_to_all_varlen(x, y, *, send_counts, send_displs, recv_counts, recv_displs, world_size=None, repeat=1, commit=False):
    """Exchange per-peer slices in elements. Each round advances by each peer's count."""
    src, dst = _regions(x, y)
    tables = tuple(_table(t) for t in (send_counts, send_displs, recv_counts, recv_displs))
    rounds = _integer(repeat, "uint64", "repeat", 1, 255)
    return _prepare(
        "mc2_all_to_all_varlen", commit, to_tile_region(src, "r"), to_tile_region(dst, "w"), *tables, _ranks(world_size), rounds
    )


def mc2_all_to_all_v_write(x, *, send_offsets, send_sizes, remote_win_offset, local_data_size, world_size=None, commit=False):
    """Write byte slices into the MC2 group's receive window in one CCU round."""
    return _prepare(
        "mc2_all_to_all_v_write",
        commit,
        to_tile_region(_region(x, signal=False), "r"),
        _table(send_offsets),
        _table(send_sizes),
        _integer(remote_win_offset, "uint64", "remote_win_offset", 0, 2**64 - 1),
        _integer(local_data_size, "uint64", "local_data_size", 0, 2**64 - 1),
        _ranks(world_size),
    )


def _request(work, op):
    work = _unwrap(work)
    if not isinstance(work, _Mc2Work):
        raise TypeError(f"T.{op} expects an MC2 Work")
    if op == "mc2_commit" and work.auto_commit:
        raise ValueError("MC2 request was already committed during preparation")
    _T.evaluate(_call(op, "void", work.token))


def mc2_commit(work):
    """Release one round of a request prepared with commit=False."""
    _request(work, "mc2_commit")


def mc2_wait(work):
    """Wait for one committed round in request order."""
    _request(work, "mc2_wait")
