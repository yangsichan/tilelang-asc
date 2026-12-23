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
from .sync import ascend_set_flag, ascend_wait_flag
from .allocate import alloc_shared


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


def _control(src, scope):
    src = impl._unwrap(src)
    if scope == "window":
        return "uint64", impl.to_tile_region(impl._region(src, signal=True), "r")
    if scope != "device":
        raise ValueError("Expected device or window scope")
    if not isinstance(src, tirx.BufferLoad) or str(src.dtype) not in {"uint32", "uint64"}:
        raise TypeError("Expected one local uint32 counter or uint64 epoch")
    return str(src.dtype), _word(src, src.dtype)


def atomic_load(src, memory_order="seq_cst", *, scope="device"):
    """Sample one control word. Only wait_until orders subsequent payload loads."""
    if memory_order != "relaxed":
        raise ValueError("Ascend control reads require explicit memory_order='relaxed'")
    dtype, ptr = _control(src, scope)
    if scope == "window":
        return impl._call("aiv_read_signal", dtype, ptr)
    return _op("control_load", dtype, ptr)


def wait_until(src, target, cond="ge", *, scope="device"):
    """Wait for one exact epoch or a monotonic progress counter, then order payload reads."""
    dtype, ptr = _control(src, scope)
    exact = dtype == "uint64"
    if cond != ("eq" if exact else "ge"):
        raise ValueError("uint64 epochs require eq and uint32 counters require ge")
    target = impl._integer(target, "uint64", "target", int(exact), 2 ** (64 if exact else 32) - 1)
    if scope == "window":
        _T.evaluate(impl._call("aiv_poll", "void", ptr, target))
    else:
        _T.evaluate(_op("wait_control", "void", int(not exact), target, ptr))
    _dsb()
    _handoff("S_MTE2")


def _send_delta(scratch, gm):
    from .copy_op import copy

    _dsb(ub=True)
    _handoff("S_MTE3")
    _T.evaluate(set_atomic("add", "int32"))
    span = tirx.decl_buffer((8,), "uint8", data=scratch.data, elem_offset=scratch.elem_offset * 4)
    _T.evaluate(copy(span, gm, l2_cache_ctrl="NORMAL_LV"))
    _T.evaluate(set_atomic_none())
    _handoff("MTE3_S")


def atomic_store(dst, src, memory_order="seq_cst"):
    """Publish a nonzero epoch after explicitly joining asynchronous producers."""
    dst = impl._unwrap(dst)
    if memory_order != "release":
        raise ValueError("Ascend epoch stores require explicit memory_order='release'")
    epoch = impl._integer(src, "uint64", "epoch", 1, 2**64 - 1)
    if not isinstance(dst, comm_rw.MappedRegion):
        ptr = _word(dst, "uint64")
        _dsb()
        _T.evaluate(_op("control_store", "void", ptr, epoch))
        return
    a = arith.Analyzer()
    span = dst.region.region[0]
    start = dst.region.buffer.elem_offset + span.min
    if not a.can_prove(span.extent == 8) or not a.can_prove(start % 8 == 0):
        raise ValueError("Mapped control word must be 8-byte aligned and 8 bytes wide")
    # A mapped store also runs on S. Join this core's MTE3 before issuing
    # the 64-bit exchange. An 8-byte DMA alone would not prove atomicity.
    _handoff("MTE3_S")
    _dsb()
    # Keep the displacement as a load in the expression tree. Putting a
    # nested load in a synthetic buffer's elem_offset loses the UB view's
    # own nonzero element offset when the address is flattened.
    index = tirx.Cast("int64", span.min) + dst.offsets[dst.peer]
    _T.evaluate(_op("control_store", "void", tirx.address_of(dst.region.buffer[index]), epoch))


def atomic_add(dst, value, memory_order=None, return_prev=False, annotations=None):
    """Release mode contributes a positive constant to a local progress counter."""
    from tilelang.language.atomic import atomic_add as ordinary_add

    if memory_order != "release":
        if annotations and "engine" in annotations:
            raise ValueError("Progress engine selection requires release ordering")
        return ordinary_add(dst, value, memory_order, return_prev, annotations)
    if return_prev is not False:
        raise ValueError("Release progress does not return the previous value")
    counter = impl._unwrap(dst)
    _word(counter, "uint32")
    if isinstance(value, bool) or not isinstance(value, (int, tirx.IntImm)) or not 0 < int(value) < 2**31:
        raise ValueError("Expected a positive static int32 delta")
    if annotations is None or annotations == {}:
        _dsb()
        _T.evaluate(ordinary_add(counter, tirx.const(int(value), "uint32")))
        return
    if annotations != {"engine": "mte3"}:
        raise ValueError("Expected annotations={'engine': 'mte3'} for MTE3 progress")
    buf = counter.buffer
    if len(buf.shape) != 1 or (buf.strides and not arith.Analyzer().can_prove(buf.strides[0] == 1)):
        raise ValueError("MTE3 progress requires a compact padded uint32 array")
    i = counter.indices[0]
    a = arith.Analyzer()
    if not a.can_prove((buf.elem_offset + i) % 2 == 0) or a.can_prove(i + 1 >= buf.shape[0]):
        raise ValueError("MTE3 progress requires an aligned uint32 pair")
    gm = tirx.decl_buffer((8,), "uint8", data=buf.data, elem_offset=(buf.elem_offset + i) * 4)
    _dsb()
    scratch = alloc_shared((8,), "int32")
    for j in range(8):
        ib.buffer_store(scratch, tirx.const(int(value) if j == 0 else 0, "int32"), [j])
    _send_delta(scratch, gm)
