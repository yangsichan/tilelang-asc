"""Conservative AscendC P0 compatibility; no device protocol or schedule lowering."""

from tvm import ir, tirx

PRESERVE_ORDER = "tl.distributed.preserve_order"
_PREFIX = "tl.distributed."


def preserves_order(func):
    return bool(func.attrs and func.attrs.get(PRESERVE_ORDER, False))


def _op_name(node):
    return node.op.name if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) else ""


def specialize_world_size(func: tirx.PrimFunc, world_size: int) -> tirx.PrimFunc:
    """Resolve the domain size before lowering, keeping rank dynamic."""
    if not isinstance(func, tirx.PrimFunc):
        raise TypeError("Expected a distributed PrimFunc")

    def fold(node):
        if _op_name(node) == _PREFIX + "world_size":
            return tirx.const(world_size, node.dtype)

    body = tirx.stmt_functor.ir_transform(func.body, None, fold, ["tirx.Call"])
    return func.with_body(body)


def _lower_region(arg, *, remotely_mutable=False):
    """Turn an element region into an address descriptor, not a scalar load."""
    if _op_name(arg) != "tl.region":
        return arg
    base, access, *extents = arg.args
    if not isinstance(base, tirx.BufferLoad) or not isinstance(access, tirx.IntImm):
        raise ValueError("Expected a P0 communication buffer region")
    buf = base.buffer
    # P0 frontend only accepts compact contiguous GM. Reconstruct row-major
    # offset and element count without multiplying in int32 first.
    offset, count = tirx.const(0, "int64"), tirx.const(1, "int64")
    for index, size in zip(base.indices, buf.shape):
        offset = offset * tirx.Cast("int64", size) + tirx.Cast("int64", index)
    for extent in extents:
        count *= tirx.Cast("int64", extent)
    # A local wait reads a slot that a peer writes. Mark its backing storage
    # mutable for parameter annotation; this does not imply a local store.
    mask = tirx.const(3, "int32") if remotely_mutable else access
    args = [buf.data, tirx.Cast("int64", buf.elem_offset) + offset, count, mask]
    # Unlike generic tvm_access_ptr, this descriptor is not lowered into an
    # address_of that drops the count and the registered allocation base.
    return tirx.Call("handle", ir.Op.get(_PREFIX + "region"), args, span=arg.span)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.PrepareDistributedP0")
def prepare_distributed_p0(func, _mod, _ctx):
    """Mark distributed functions and preserve buffer identity, offsets and zero extent."""
    mesh = func.attrs is not None and "tl.distributed.mesh_shape" in func.attrs
    detected = False
    dual_copy = False

    def rewrite(node):
        nonlocal detected, dual_copy
        name = _op_name(node)
        if name == "tl.tileop.ascend_copy" and "dual_dst_ctl" in node.annotations:
            dual_copy = True
        if not name.startswith(_PREFIX):
            return None
        if name.startswith("tl.distributed.v3_") and not mesh:
            raise ValueError("V3 window communication requires explicit mesh= on T.Kernel or T.MixedKernel")
        detected = True
        # Rank/world/Work are scalars or opaque tokens. Only operands encoded
        # as tl.region are replaced. Remote wrappers and all effects survive.
        mutates_remotely = name.removeprefix(_PREFIX) in {
            "wait_until",
            "wait_signal",
            "v3_poll",
            "v3_read_signal",
            "hcomm_poll",
            "hcomm_read_signal",
            "jetty_read_signal",
            "hcomm_acquire",
            "jetty_poll",
            "jetty_acquire",
        }
        args = [_lower_region(arg, remotely_mutable=mutates_remotely) for arg in node.args]
        if all(a.same_as(b) for a, b in zip(args, node.args)):
            return None
        return tirx.Call(node.dtype, node.op, args, node.annotations, node.span)

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.Call"])
    if not detected:
        return func
    if dual_copy:
        raise ValueError("Ascend distributed P0 does not support combining distributed communication with T.dual_copy in the same kernel")
    return func.with_body(body).with_attr(PRESERVE_ORDER, True)


def has_distributed_calls(func):
    """See through host/device splitting, which does not copy the marker."""
    found = False

    def visit(node):
        nonlocal found
        found |= _op_name(node).startswith(_PREFIX)
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found
