"""MC2 scalar arguments, launch records and device submission."""

from __future__ import annotations

import ctypes as C
import struct

from ._runtime import _HOST_TO_DEVICE, _P, _Q

_SCALARS = {"int32": "i", "uint32": "I", "int64": "q", "uint64": "Q"}
_MC2_PREFIX = 152  # offsetof(tl::distributed::Launch, mesh)


def _scalar(value, dtype):
    if type(value) is not int:
        raise TypeError(f"Expected an integer for MC2 scalar {dtype}")
    try:
        struct.pack(_SCALARS[dtype], value)
    except struct.error as exc:
        raise ValueError(f"MC2 scalar is outside the range of {dtype}") from exc
    return value


def _mc2_extra(blocks, world, writes):
    # One completion counter, per-block arrivals, then a 64-byte-aligned
    # four-row CCU table per outstanding window write.
    counters = 8 * (blocks + 1) if blocks > 1 or writes else 0
    tables = 63 + writes * ((32 * world + 63) // 64 * 64) if writes else 0
    return _MC2_PREFIX + counters + tables


def _write_mc2_record(native, ptr, record_bytes, kernel, pointers, context, tiling):
    blocks = kernel.blocks
    flag = ptr + _MC2_PREFIX + record_bytes if blocks > 1 or kernel.write_tasks else 0
    if flag:
        zeros = (_Q * (blocks + 1))()
        native.copy(flag, C.sizeof(zeros), zeros, C.sizeof(zeros), _HOST_TO_DEVICE)
    header = (_Q * 19)(context, tiling, *pointers, *([0] * (16 - len(pointers))), flag)
    native.copy(ptr, _MC2_PREFIX, header, _MC2_PREFIX, _HOST_TO_DEVICE)


def _submit_rank(native, fn, blocks, stream, pointers, record, scalar_types=()):
    if scalar_types:
        # The AICore argument struct uses native alignment, including padding
        # between an odd number of int32 arguments and the final GM pointer.
        fmt = "@" + "".join(_SCALARS[t] if t else "P" for t in scalar_types) + "P"
        args = struct.pack(fmt, *pointers, record)
        values = C.create_string_buffer(args, len(args))
    else:
        values = (_P * (len(pointers) + 1))(*pointers, record)
    native.submit(fn, blocks, stream, None, values, C.sizeof(values), None, 0)
