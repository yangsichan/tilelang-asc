"""Check collective layouts before starting HCCL."""

import ctypes as C

from ._aiv_runtime import _DEVICE_TO_HOST, _Q


def _table(mesh, order, rank, binding):
    """Copy only the selected uint64 table, in device argument order."""
    index, offset = binding
    world = len(mesh.devices)
    buffer = order[index]
    if offset is None or offset < 0 or (offset + world) * 8 > buffer.nbytes:
        raise ValueError("Expected a static, in-bounds MC2 table slice")
    mesh._n.device(mesh.devices[rank])
    host = (_Q * world)()
    mesh._n.copy(host, C.sizeof(host), buffer._pointers[rank] + offset * 8, C.sizeof(host), _DEVICE_TO_HOST)
    return list(host)


def _check_regions(counts, displs, capacity, repeat, *, receive):
    spans = []
    for count, start in zip(counts, displs, strict=True):
        end = start + count * repeat
        if end > capacity:
            raise ValueError("AllToAllV slice exceeds the communication region")
        if receive and count:
            spans.append((start, end))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Overlapping AllToAllV receive slices")


def check_rank_layout(source, order, rank, world):
    """Reject invalid scalar layouts before a framework allocates or submits work."""
    scalars = {name: v for name, v in zip(source.device_params, order, strict=True) if type(v) is int}
    for task in source.mc2_tasks:
        task.resolve_layout(rank, world, scalars)


def check_agreement(mesh, source, order):
    """All ranks share the image and scalar arguments. Tables may differ."""
    world = len(mesh.devices)
    scalars = {name: v for name, v in zip(source.device_params, order, strict=True) if type(v) is int}
    for task in source.mc2_tasks:
        layout = task.resolve_layout(0, world, scalars)
        if (task.layout_args or task.region_bounds) and any(task.resolve_layout(i, world, scalars) != layout for i in range(1, world)):
            raise ValueError("MC2 collective layout mismatch between ranks")
        if not task.tables:
            continue
        repeat = layout[2]
        sends, receives, offsets = [], [], []
        for rank in range(world):
            tables = [_table(mesh, order, rank, binding) for binding in task.tables]
            if task.name == "mc2_all_to_all_varlen":
                counts, src, recvs, dst = tables
                _check_regions(recvs, dst, task.capacities[1], repeat, receive=True)
                receives.append(recvs)
            else:
                src, counts = tables
                remote, local = task.write_layout(rank, world, scalars)
                counts[rank] = local  # HCCL ignores sendSizes[localRank].
                offsets.append(remote)
            _check_regions(counts, src, task.capacities[0], repeat, receive=False)
            sends.append(counts)
        for dst, counts in enumerate(zip(*sends, strict=True)):
            if offsets:
                _check_regions(counts, offsets, mesh._arena_bytes, 1, receive=True)
            else:
                for src, count in enumerate(counts):
                    if count != receives[dst][src]:
                        raise ValueError(f"AllToAllV count mismatch from rank {src} to {dst}")
