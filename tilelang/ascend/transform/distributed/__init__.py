"""Preserve mesh regions and communication order through Ascend lowering."""

from math import prod

from tvm import ir, tirx

PRESERVE_ORDER = "tl.distributed.preserve_order"
_PREFIX = "tl.distributed."


def preserves_order(func):
    return bool(func.attrs and func.attrs.get(PRESERVE_ORDER, False))


def _op_name(node):
    return node.op.name if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) else ""


def _name(node):
    return _op_name(node).removeprefix(_PREFIX)


def _mc2_world_arg(name):
    # Fixed layouts end with ranks/count/stride/repeat/commit. Variable
    # layouts supply tables instead and window writes have one round.
    return {"mc2_all_to_all_varlen": -3, "mc2_all_to_all_v_write": -2}.get(name, -5)


def _lower_region(arg, *, remotely_mutable=False):
    """Turn an element region into an address descriptor, not a scalar load."""
    if _op_name(arg) != "tl.region":
        return arg
    base, access, *extents = arg.args
    if not isinstance(base, tirx.BufferLoad) or not isinstance(access, tirx.IntImm):
        raise ValueError("Expected a distributed buffer region")
    buf = base.buffer
    # The frontend only accepts compact contiguous GM. Reconstruct row-major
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


@tirx.transform.prim_func_pass(opt_level=0, name="tl.PrepareDistributed")
def prepare_distributed(func, _mod, _ctx):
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
        if not mesh:
            raise ValueError("Distributed operations require explicit mesh= on T.Kernel or T.MixedKernel")
        detected = True
        mutates_remotely = name in {"tl.distributed.aiv_poll", "tl.distributed.aiv_read_signal"}
        args = [_lower_region(arg, remotely_mutable=mutates_remotely) for arg in node.args]
        if name.startswith("tl.distributed.mc2_") and name not in {"tl.distributed.mc2_commit", "tl.distributed.mc2_wait"}:
            index = _mc2_world_arg(name.removeprefix(_PREFIX))
            if isinstance(args[index], tirx.IntImm) and args[index].value == 0:
                world = prod(int(n) for n in func.attrs["tl.distributed.mesh_shape"])
                args[index] = tirx.const(world, "uint32")
        if all(a.same_as(b) for a, b in zip(args, node.args)):
            return None
        return tirx.Call(node.dtype, node.op, args, node.annotations, node.span)

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.Call"])
    if not detected:
        return func
    if dual_copy:
        raise ValueError("Distributed compilation does not support combining distributed communication with T.dual_copy in the same kernel")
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


def add_launch_record(mod):
    """Expose the rank-local GM record to both host wrappers before ABI lowering.

    The runtime supplies checked device addresses and MC2 scalar values.
    Keep DSL order on the host and let the split call carry the permutation
    to device order.
    """
    devices = {gv for gv, func in mod.functions.items() if isinstance(func, tirx.PrimFunc) and has_distributed_calls(func)}
    for gv, func in list(mod.functions.items()):
        if not isinstance(func, tirx.PrimFunc):
            continue
        record = tirx.Var("tl_dist_record", "int64")
        if gv in devices:
            mod.update_func(gv, tirx.PrimFunc([*func.params, record], func.body, func.ret_type, func.buffer_map, func.attrs, func.span))
        elif preserves_order(func):

            def append_record(call, record=record):
                if isinstance(call.op, ir.GlobalVar) and call.op in devices:
                    return tirx.Call(call.dtype, call.op, [*call.args, record], call.annotations, span=call.span)

            body = tirx.stmt_functor.ir_transform(func.body, None, append_record, ["tirx.Call"])
            args = [func.buffer_map[p].data if p in func.buffer_map else p for p in func.params]
            mod.update_func(gv, tirx.PrimFunc([*args, record], body, func.ret_type, {}, func.attrs, func.span))
    return mod
