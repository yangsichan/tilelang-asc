"""Device progress for manually scheduled Ascend JIT kernels.

Control words use bypass loads, independent of alias/write inference. The
schedule owns the lifetime and uniqueness of each slot and reserves event 7
for these short, balanced producer/consumer handoffs.
"""

from tvm import arith, tirx
from tvm.script import tirx as _T
from tvm.script.ir_builder import tirx as ib

from . import _communication as impl, comm_rw
from .mode import set_atomic, set_atomic_none
from .sync import ascend_pipe_barrier, ascend_set_flag, ascend_wait_flag


def _op(name, dtype, *args):
    return tirx.call_intrin(dtype, tirx.op.Op.get("tl.ascend_" + name), *args)


def _word(x, dtype):
    x = impl._unwrap(x)
    if not isinstance(x, tirx.BufferLoad) or x.buffer.scope() != "global" or x.dtype != dtype:
        raise TypeError(f"Expected a single local GM {dtype} word")
    analyzer = arith.Analyzer()
    for index, extent in zip(x.indices, x.buffer.shape):
        if analyzer.can_prove(index < 0) or analyzer.can_prove(index >= extent):
            raise ValueError("Control word outside its GM buffer")
    return tirx.address_of(x)


def _handoff(event):
    _T.evaluate(ascend_set_flag(event, 7))
    _T.evaluate(ascend_wait_flag(event, 7))


def _dsb(ub=False):
    _T.evaluate(_op("data_barrier", "void", int(ub)))


def _release(pipes, scalar):
    if not isinstance(pipes, (tuple, list)) or not pipes or set(pipes) - {"S", "MTE3"}:
        raise ValueError("Expected a nonempty subset of ('S', 'MTE3')")
    if "MTE3" in pipes:
        if scalar:
            _handoff("MTE3_S")
        else:
            _T.evaluate(ascend_pipe_barrier("PIPE_MTE3"))
    if "S" in pipes:
        _dsb()


def atomic_load(src, memory_order="seq_cst"):
    """Sample a local progress shard without acquiring the payload."""
    if memory_order != "relaxed":
        raise ValueError("Ascend progress reads require explicit memory_order='relaxed'")
    return _op("control_load", "uint32", _word(src, "uint32"))


def read_epoch(flag):
    return _op("control_load", "uint64", _word(flag, "uint64"))


def poll_epoch(flag, epoch):
    epoch = impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    _T.evaluate(_op("wait_control", "void", 0, epoch, _word(flag, "uint64")))


def wait_until(shards, threshold, cond="ge"):
    """Wait for a monotonic sum. Shards may not wrap or reset while observed."""
    if cond != "ge":
        raise ValueError("Only monotonic progress (ge) is supported")
    if not isinstance(shards, (tuple, list)):
        shards = (shards,)
    if not shards:
        raise ValueError("Expected one or more progress shards")
    target = impl._integer(threshold, "uint64", "threshold", 0, 2**64 - 1)
    _T.evaluate(_op("wait_control", "void", 1, target, *(_word(x, "uint32") for x in shards)))


def acquire(regions, consumer, after):
    """Recheck the predicate at acquisition so no dominance proof is needed."""
    if consumer not in ("scalar", "mte2") or not regions or not isinstance(after, tuple) or len(after) != 2:
        raise ValueError("Expected GM regions, scalar or mte2 and after=(control, target)")
    payloads = []
    for r in regions:
        r = impl._unwrap(r)
        if isinstance(r, comm_rw.MappedRegion):
            raise ValueError("Acquire expects a local GM payload, not a mapped peer")
        buf = comm_rw.to_buffer_region(r).buffer
        if buf.scope() != "global":
            raise ValueError("Only GM payloads can be acquired")
        if consumer == "scalar":
            payloads.append(buf.access_ptr("r"))
    ctrl, target = after
    ctrl = impl._unwrap(ctrl)
    if isinstance(ctrl, tirx.BufferLoad) and ctrl.dtype == "uint64":
        poll_epoch(ctrl, target)
    else:
        wait_until(ctrl, target)
    _T.evaluate(_op("data_barrier", "void", 0, *payloads))
    if consumer == "mte2":
        _handoff("S_MTE2")


def _scratch(scratch, dtype, count):
    scratch = impl._unwrap(scratch)
    if not isinstance(scratch, tirx.Buffer) or not comm_rw.is_shared(scratch):
        raise TypeError("Expected a dedicated 32-byte UB scratch buffer")
    comm_rw._compact_span(scratch, dtype)
    if int(scratch.shape[0]) != count or not arith.Analyzer().can_prove(scratch.elem_offset % count == 0):
        raise ValueError("Scratch must be exactly 32 bytes and 32-byte aligned")
    return scratch


def _send(scratch, gm, atomic):
    from .copy_op import copy

    _dsb(ub=True)
    _handoff("S_MTE3")
    if atomic:
        _T.evaluate(set_atomic("add", "int32"))
    span = tirx.decl_buffer((8,), "uint8", data=scratch.data, elem_offset=scratch.elem_offset * (8 if not atomic else 4))
    _T.evaluate(copy(span, gm, l2_cache_ctrl="NORMAL_LV" if atomic else "NOTALLOC_CI"))
    if atomic:
        _T.evaluate(set_atomic_none())
    _handoff("MTE3_S")


def publish(dst, epoch, *, pipes, covers, scratch=None):
    """Publish an exact uint64 epoch after the listed local producer pipes.

    One writer owns the slot. For a mapped slot, reserve 32 bytes of
    uint64 UB scratch. Each covered payload must use this mapping and
    peer. Join other producers explicitly before publishing.
    """
    dst = impl._unwrap(dst)
    epoch = impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    if not isinstance(covers, (tuple, list)):
        raise TypeError("covers must be a tuple of payload regions")
    mapped = isinstance(dst, comm_rw.MappedRegion)
    a = arith.Analyzer()
    for r in covers:
        r = impl._unwrap(r)
        if mapped:
            if not (
                isinstance(r, comm_rw.MappedRegion)
                and r.offsets.same_as(dst.offsets)
                and r.region.buffer.data.same_as(dst.region.buffer.data)
                and a.can_prove(r.peer == dst.peer)
            ):
                raise ValueError("Mapped publication must cover the same peer and mapping")
            slot = dst.region.buffer.elem_offset + dst.region.region[0].min
            start = r.region.buffer.elem_offset + r.region.region[0].min
            if a.can_prove(start < slot + 8) and a.can_prove(slot < start + r.region.region[0].extent):
                raise ValueError("Mapped signal slot overlaps its payload")
        elif comm_rw.to_buffer_region(r).buffer.scope() != "global":
            raise ValueError("Expected local GM payloads")
    if not mapped:
        ptr = _word(dst, "uint64")
        if scratch is not None:
            raise ValueError("Local publication requires no scratch")
        _release(pipes, True)
        _T.evaluate(_op("write_gm_bypass_dcache", "void", ptr, epoch))
        return
    scratch = _scratch(scratch, "uint64", 4)
    span = dst.region.region[0]
    start = dst.region.buffer.elem_offset + span.min
    if not a.can_prove(span.extent == 8) or not a.can_prove(start % 8 == 0):
        raise ValueError("Mapped control word must be 8-byte aligned and 8 bytes wide")
    gm = tirx.decl_buffer((8,), "uint8", data=dst.region.buffer.data, elem_offset=tirx.Cast("int64", start) + dst.offsets[dst.peer])
    _release(pipes, False)
    ib.buffer_store(scratch, epoch, [0])
    _send(scratch, gm, False)


def progress_add(counter, delta=1, *, pipes, engine, scratch=None):
    """Accumulate a positive delta in a local uint32 progress counter.

    Select engine="scalar" for one word. With engine="mte3", reserve
    an aligned pair with a zero neighbour and 32 bytes of int32 UB
    scratch. The schedule owns overflow prevention and reset ordering.
    """
    from tilelang.language.atomic import atomic_add

    counter = impl._unwrap(counter)
    _word(counter, "uint32")
    if not isinstance(delta, (int, tirx.IntImm)) or isinstance(delta, bool) or not 0 < int(delta) < 2**31:
        raise ValueError("Expected a positive static int32 delta")
    if engine == "scalar":
        if scratch is not None:
            raise ValueError("Scalar progress requires no scratch")
        _release(pipes, True)
        _T.evaluate(atomic_add(counter, tirx.const(int(delta), "uint32")))
        return
    if engine != "mte3":
        raise ValueError("Expected scalar or mte3")
    scratch = _scratch(scratch, "int32", 8)
    buf = counter.buffer
    if len(buf.shape) != 1 or (buf.strides and not arith.Analyzer().can_prove(buf.strides[0] == 1)):
        raise ValueError("MTE3 progress requires a compact padded uint32 array")
    i = counter.indices[0]
    a = arith.Analyzer()
    if not a.can_prove((buf.elem_offset + i) % 2 == 0) or a.can_prove(i + 1 >= buf.shape[0]):
        raise ValueError("MTE3 progress requires an aligned uint32 pair")
    gm = tirx.decl_buffer((8,), "uint8", data=buf.data, elem_offset=(buf.elem_offset + i) * 4)
    _release(pipes, False)
    for j in range(8):
        ib.buffer_store(scratch, tirx.const(int(delta) if j == 0 else 0, "int32"), [j])
    _send(scratch, gm, True)
