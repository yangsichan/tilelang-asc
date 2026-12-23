"""AIV window records and CommRW channel helpers."""

from __future__ import annotations

import ctypes as C

from ._kernel import AivCommKernel as AivCommKernel
from ._runtime import _HOST_TO_DEVICE, _Q


def _validate_channels(native, handles, rank, size, lanes):
    """A different ChannelHandle need not imply a different physical queue."""
    if len(handles) != lanes * size:
        raise ValueError("Expected one CommRW channel row per lane")
    resources = set()
    for index, handle in enumerate(handles):
        if type(handle) is not int or not 0 <= handle < 2**64 or (index % size == rank) != (handle == 0):
            raise ValueError("Expected nonzero CommRW handles and zero for self in every lane")
        if not handle:
            continue
        if ("handle", handle) in resources:
            raise ValueError("Duplicate CommRW handle across lanes or peers")
        resources.add(("handle", handle))
        ids = native.ctp_queue_ids(handle)
        if ids is None:
            if lanes > 1:
                raise RuntimeError("Multi-lane CommRW needs the SDK channel entity headers and a rebuilt Host adapter")
            continue
        for kind, address in zip(("SQ", "CQ"), ids):
            if not address or (kind, address) in resources:
                raise ValueError(f"Missing or shared physical {kind} across CommRW lanes or peers")
            resources.add((kind, address))
    return resources


def _ctp_bytes(size, lanes):
    return (1 + size + lanes * size) * C.sizeof(_Q)


def _write_ctp(native, ptr, handles, bases, local):
    """Append the local base, peer bases and lane-major channel handles."""
    size = len(bases)
    table = (_Q * (1 + size + len(handles)))(local, *bases, *handles)
    native.copy(ptr + native.record_size(size), C.sizeof(table), table, C.sizeof(table), _HOST_TO_DEVICE)


def _check_lanes(kernel, context):
    if "ub_ctp" in kernel.protocols and kernel.lanes > context.lanes:
        raise ValueError(f"Kernel needs {kernel.lanes} independent CommRW lanes per peer, context provides {context.lanes}")


def _write_rank_record(native, ptr, kernel, rank, size, regions):
    """Pack regions by device ABI index. The self peer entry carries the V3 signal tag."""
    count = len(kernel.device_params)
    locals_, bytes_, peers = (_Q * count)(), (_Q * count)(), (_Q * (count * size))()
    for i, local, nbytes, mapped, signal in regions:
        locals_[i], bytes_[i] = local, nbytes
        if signal:
            peers[i * size + rank] = 1
        if kernel.device_params[i] in kernel._remote:
            for peer, base in enumerate(mapped):
                if peer != rank:
                    peers[i * size + peer] = base
    native.write_record(ptr, rank, size, count, locals_, bytes_, peers)
