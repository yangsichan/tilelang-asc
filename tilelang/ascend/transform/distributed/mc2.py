"""Validate collective layouts and a statically ordered MC2 schedule."""

from dataclasses import dataclass
from math import prod

import tvm
from tvm import arith, tirx

from ...language.mc2 import _check_fixed_layout
from . import _mc2_world_arg, _name

_COMMIT = "mc2_commit"
_WAIT = "mc2_wait"
_CONTROL = {_COMMIT, _WAIT}
_WRITE = "mc2_all_to_all_v_write"
_VARLEN = "mc2_all_to_all_varlen"
_CHECKED = "tl.ascend_checked_uint64"
# Each prepare needs its own entry in Mc2InitTilingInner.offset.
_MAX_TILINGS = 8
# CCU_MAX_MSG_NUM and CCU_MAX_COMM_DATA in the Ascend 950 HCCL device API.
_CCU_QUEUE_SIZE = 64
_CCU_MAX_BYTES = 256 * 1024 * 1024


def _check_ccu_size(nbytes):
    if nbytes > _CCU_MAX_BYTES:
        raise ValueError("MC2 CCU count exceeds 256 MiB in one round")


@dataclass(frozen=True)
class Mc2Task:
    """Collective metadata in device parameter order, independent of the C++ printer."""

    name: str
    dtype: str
    reduction: int = 255
    repeat: int | None = 1
    count: int | None = None
    stride: int | None = 0
    # (device parameter index, static element offset) for each uint64 table.
    tables: tuple[tuple[int, int], ...] = ()
    capacities: tuple[int, ...] = ()
    # The destination byte offset and self transfer size may depend on rank.
    write_args: tuple[tirx.PrimExpr, ...] = ()

    # Fixed layouts retain count/stride/repeat together if any one is dynamic.
    # AllToAllV needs only repeat, since its per-peer layout lives in tables.
    layout_args: tuple[tirx.PrimExpr, ...] = ()
    # (dynamic element offset, last valid start in the enclosing GM tensor).
    region_bounds: tuple[tuple[tirx.PrimExpr, int], ...] = ()
    ccu: bool = False

    def write_layout(self, rank, world, scalars=None):
        """Resolve the byte offset and local size of an AllToAllVWrite."""
        remote, local = _resolve_scalars(self.write_args, rank, world, scalars)
        # HCCL passes local_data_size as an INT8 count, regardless of x.dtype.
        if self.ccu:
            _check_ccu_size(local)
        if local > self.capacities[0]:
            raise ValueError("MC2 local_data_size exceeds the input region")
        return remote, local

    def resolve_layout(self, rank, world, scalars=None):
        """Return checked per-round (count, stride, repeat) for one launch.

        scalars maps device parameter names to integer arguments. The two
        table-based operations use None for count and zero for stride.
        """
        if self.region_bounds:
            offsets, limits = zip(*self.region_bounds, strict=True)
            starts = _resolve_scalars(offsets, rank, world, scalars)
            if any(offset > limit for offset, limit in zip(starts, limits, strict=True)):
                raise ValueError(f"{self.name} region exceeds the GM tensor on rank {rank}")
        count, stride, repeat = self.count, self.stride, self.repeat
        if self.layout_args:
            values = _resolve_scalars(self.layout_args, rank, world, scalars)
            if self.name == _VARLEN:
                (repeat,) = values
            else:
                count, stride, repeat = values
        if repeat is None or not 1 <= repeat <= 255:
            raise ValueError("Invalid MC2 repeat")
        if self.name == _WRITE:
            self.write_layout(rank, world, scalars)
        elif self.name != _VARLEN:
            if count is None or stride is None:
                raise ValueError("Missing MC2 count or stride")
            if self.ccu:
                _check_ccu_size(count * (tvm.DataType(self.dtype).bits // 8))
            _check_fixed_layout(self.name, *self.capacities, world, count, stride, repeat)
        return count, stride, repeat


def _resolve_scalars(args, rank, world, scalars):
    analyzer = arith.Analyzer()

    def resolve(node):
        if isinstance(node, tirx.Var) and scalars is not None and node.name in scalars:
            value = scalars[node.name]
            dtype = tvm.DataType(node.dtype)
            signed = str(dtype).startswith("int")
            limit = 1 << (dtype.bits - int(signed))
            if type(value) is not int or not (-limit if signed else 0) <= value < limit:
                raise ValueError(f"MC2 scalar {node.name} must fit {dtype}")
            return tirx.const(value, node.dtype)
        if _name(node) == "rank":
            return tirx.const(rank, node.dtype)
        if _name(node) == "world_size":
            return tirx.const(world, node.dtype)
        if _name(node) == _CHECKED:
            return node.args[0]
        return None

    values = []
    for expr in args:
        stmt = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), None, resolve, ["tirx.Var", "tirx.Call"])
        value = _constant(stmt.value, analyzer)
        if value is None or value < 0:
            raise ValueError("The MC2 driver requires nonnegative layout values known for each rank")
        values.append(value)
    return tuple(values)


def _constant(expr, analyzer):
    # Specializing a logical block owner can leave a constant expression
    # inside the frontend's runtime nonnegative check.
    if _name(expr) == _CHECKED:
        expr = expr.args[0]
    value = analyzer.simplify(expr)
    return int(value.value) if isinstance(value, tirx.IntImm) else None


def describe_mc2_tasks(calls, indices, func, *, world, engine, cann_version):
    """Resolve device operands and check layouts in verified preparation order."""
    analyzer = arith.Analyzer()
    ccu = engine == "ccu"
    # Host/device splitting drops the original buffer map. Match by name as
    # the launcher does, retaining the device ABI index for each table.
    shapes = {buf.name: buf.shape for buf in func.buffer_map.values()}

    def scalar(expr):
        return _constant(expr, analyzer)

    def describe(call):
        name, args = _name(call), call.args
        dtype = str(args[0].args[0].type_annotation.element_type.dtype)
        width = tvm.DataType(dtype).bits // 8
        capacities, bounds, tables = [], [], []
        # Writes use one byte-addressed payload. Other operations have two
        # element-addressed payloads. Any remaining regions are peer tables.
        payloads = 1 if name == _WRITE else 2
        table_count = {_WRITE: 2, _VARLEN: 4}.get(name, 0)
        for i, region in enumerate(args[: payloads + table_count]):
            if _name(region) != "region":
                raise ValueError("Expected an MC2 GM region")
            base, offset, count = region.args[:3]
            shape = shapes.get(base.name)
            size, start = scalar(count), scalar(offset)
            if shape is None or size is None or size <= 0 or any(not isinstance(d, tirx.IntImm) for d in shape):
                raise ValueError("MC2 requires static GM tensor shapes and positive static region sizes")
            limit = prod(int(d) for d in shape) - size
            if limit < 0 or (start is not None and not 0 <= start <= limit):
                raise ValueError(f"MC2 region exceeds the GM tensor {base.name}")
            if i < payloads:
                if start is None:
                    bounds.append((offset, limit))
                capacities.append(size * width if name == _WRITE else size)
            else:
                if base not in indices:
                    raise ValueError("MC2 tables must be GM kernel parameters")
                if start is None:
                    raise ValueError("MC2 tables require a static element offset for host agreement checks")
                if size != world:
                    table = "byte" if name == _WRITE else "count and displacement"
                    raise ValueError(f"MC2 {table} tables require one entry per rank")
                tables.append((indices[base], start))

        metadata = dict(capacities=tuple(capacities), region_bounds=tuple(bounds), tables=tuple(tables), ccu=ccu)
        if name == _WRITE:
            local = scalar(args[4])
            if ccu and local is not None:
                _check_ccu_size(local)
                if not 0 <= local <= capacities[0]:
                    raise ValueError("MC2 local_data_size exceeds the input region")
            return Mc2Task(name, dtype, write_args=tuple(args[3:5]), **metadata)

        repeat = scalar(args[-2])
        if name == _VARLEN:
            # AlltoAllVParamCcu has 32 slots in 9.1 and 64 in 9.2.
            # AICPU uses HCCL_MAX_RANK_NUM_V2 instead.
            limit = 256
            if ccu:
                limit = 32 if not cann_version or cann_version.split(".")[:2] == ["9", "1"] else 64
            if world > limit:
                raise ValueError(f"MC2 {engine} AllToAllV supports at most {limit} ranks")
            return Mc2Task(name, dtype, repeat=repeat, layout_args=(args[-2],) if repeat is None else (), **metadata)

        count, stride = scalar(args[-4]), scalar(args[-3])
        if ccu and count is not None:
            _check_ccu_size(count * width)
        _check_fixed_layout(name, *capacities, world, count, stride, repeat)
        packed = name == "mc2_all_to_all" and stride == 0
        if packed and count is not None and repeat is not None and any(size != world * count * repeat for size in capacities):
            raise ValueError(f"Invalid packed {name} layout for {world} ranks")
        return Mc2Task(
            name,
            dtype,
            repeat=repeat,
            count=count,
            stride=stride,
            reduction=scalar(args[2]) if name in {"mc2_all_reduce", "mc2_reduce_scatter"} else 255,
            layout_args=tuple(args[-4:-1]) if None in (count, stride, repeat) else (),
            **metadata,
        )

    return tuple(describe(call) for call in calls)


@dataclass
class _Request:
    repeat: tirx.PrimExpr
    committed: tirx.PrimExpr
    waited: tirx.PrimExpr
    auto_commit: bool
    backlog_at: int | None = None


def _check_ccu_submission(live, work, wait_step):
    # A CCU Wait refills the 64-slot queue only from its own handle and
    # the next. A third handle can stay queued while later slots open up.
    # Submitting fresh work into those slots would reorder completions.
    outstanding = 0
    for index, (token, request) in enumerate(live.items()):
        outstanding += int(request.committed) if isinstance(request.committed, tirx.IntImm) else 255
        outstanding -= int(request.waited) if isinstance(request.waited, tirx.IntImm) else 0
        if token.same_as(work):
            if index >= 2 and outstanding > _CCU_QUEUE_SIZE and request.backlog_at is None:
                request.backlog_at = wait_step
            return
        if request.backlog_at is not None and request.backlog_at < wait_step:
            raise ValueError("MC2 may overtake queued CCU rounds. Finish waiting for the earlier work before committing another task")


def _same_rounds(a, b):
    # The arithmetic analyzer can ignore integer overflow and incorrectly
    # prove n == uint8(n). Peel only 64-bit promotions and our range check.
    def bare(expr):
        while isinstance(expr, tirx.Cast) and expr.dtype in ("int64", "uint64"):
            expr = expr.value
        return expr.args[0] if _name(expr) == _CHECKED else expr

    return tvm.ir.structural_equal(bare(a), bare(b))


def _statements(body):
    return body.seq if isinstance(body, tirx.SeqStmt) else (body,)


def _step_kind(stmt):
    return _name(stmt.value) if isinstance(stmt, (tirx.Bind, tirx.Evaluate)) else ""


def _mc2_calls(stmt, local_vars=None):
    """Include nested calls so the verifier can detect any skipped steps."""
    calls = set()

    def visit(node):
        if _name(node).startswith("mc2_"):
            calls.add(node)
        if local_vars is not None:
            if isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent":
                local_vars.add(node.node.var)
            elif isinstance(node, tirx.For):
                local_vars.add(node.loop_var)
            elif isinstance(node, tirx.Bind):
                local_vars.add(node.var)

    tirx.stmt_functor.post_order_visit(stmt, visit)
    return calls


def _loop_calls(loop, *, expanding=False):
    """Only unconditional MC2 steps in a serial loop have a known multiplicity."""
    if loop.kind != tirx.ForKind.SERIAL or (loop.step is not None and _constant(loop.step, arith.Analyzer()) != 1):
        return []
    calls = [stmt for stmt in _statements(loop.body) if _step_kind(stmt).startswith("mc2_")]
    if not calls:
        return []

    direct = {stmt.value for stmt in calls}
    eligible = True

    def check_control(node):
        nonlocal eligible
        name = _name(node)
        if name in {"tirx.break_loop", "tirx.continue_loop", "tirx.ret", "tirx.thread_return", "tl.loop_break"}:
            raise ValueError("MC2 loops cannot exit early or skip rounds")
        if (name.startswith("mc2_") and node not in direct) or (expanding and name.startswith("aiv_")):
            eligible = False

    tirx.stmt_functor.post_order_visit(loop.body, check_control)
    # CommRW tracks pending operations across loop backedges. Keep such
    # loops intact, even when they also submit rounds of a live request.
    return calls if eligible else []


def expand_mc2_loops(kernel):
    """Expand small serial loops that allocate new MC2 handles each iteration."""
    expanded = set()

    def expand(node):
        if isinstance(node, tirx.SeqStmt):
            if any(child in expanded for child in node.seq):
                return tirx.SeqStmt([stmt for child in node.seq for stmt in (child.seq if child in expanded else (child,))])
            return None

        if node.annotations or not isinstance(node.min, tirx.IntImm) or not isinstance(node.extent, tirx.IntImm):
            return None
        handles = set()
        for stmt in _loop_calls(node, expanding=True):
            if isinstance(stmt, tirx.Bind) and _step_kind(stmt).startswith("mc2_"):
                handles.add(stmt.var)
            elif _step_kind(stmt) not in _CONTROL or stmt.value.args[0] not in handles:
                return None
        if not handles or node.extent.value <= 0:
            return None
        if node.extent.value * len(handles) > _MAX_TILINGS:
            raise ValueError(f"MC2 supports up to {_MAX_TILINGS} tiling records in one launch")
        stmts = []
        for i in range(node.min.value, node.min.value + node.extent.value):
            index = tirx.const(i, node.loop_var.dtype)
            body = tirx.stmt_functor.substitute(node.body, {node.loop_var: index})
            stmts.extend(_statements(body))
        result = tirx.SeqStmt(stmts)
        expanded.add(result)
        return result

    body = tirx.stmt_functor.ir_transform(kernel.body, None, expand, ["tirx.For", "tirx.SeqStmt"])
    if not expanded:
        return kernel
    # Rebind per-iteration Work tokens and ordinary local definitions.
    return tirx.transform.ConvertSSA()(tvm.IRModule({"main": kernel.with_body(body)}))["main"]


def _block_steps(block):
    """Collect direct steps and counted serial loops over one existing Work."""
    steps = []
    for stmt in block.seq:
        kind = _step_kind(stmt)
        if kind in _CONTROL or (kind.startswith("mc2_") and isinstance(stmt, tirx.Bind)):
            steps.append((stmt, 1))
        elif _mc2_calls(stmt):
            if not isinstance(stmt, tirx.For):
                return None
            calls = _loop_calls(stmt)
            if not calls or any(_step_kind(step) not in _CONTROL for step in calls):
                return None
            token = calls[0].value.args[0]
            if any(not step.value.args[0].same_as(token) for step in calls):
                return None
            steps.extend((step, stmt.extent) for step in calls)
    return steps


def _schedule(body, *, owners_only=False):
    """Find straight-line schedules and the static block guards around them."""
    schedules, owners, guards = [], set(), {}

    def visit(node, binding=None, owner=None):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent" and node.node.thread_tag == "blockIdx.x":
            visit(node.body, (node.node.var, int(node.value)), owner)
        elif isinstance(node, tirx.SeqStmt):
            if not owners_only:
                steps = _block_steps(node)
                if steps:
                    schedules.append(steps)
            for child in node.seq:
                visit(child, binding, owner)
        elif isinstance(node, tirx.Bind) and _name(node.value).startswith("mc2_"):
            owners.add(owner)
        elif isinstance(node, tirx.IfThenElse):
            if not _mc2_calls(node):
                return
            # Runtime, rank-dependent and nested conditions can strand peers.
            cond = node.condition
            single_branch = node.else_case is None or not _mc2_calls(node.else_case)
            if single_branch and owner is None and binding is not None and isinstance(cond, tirx.EQ):
                var, blocks = binding
                for lhs, rhs in ((cond.a, cond.b), (cond.b, cond.a)):
                    if lhs.same_as(var) and isinstance(rhs, tirx.IntImm) and 0 <= rhs.value < blocks:
                        guards[node] = (var, rhs)
                        visit(node.then_case, binding, rhs.value)
                        return
            raise ValueError("MC2 calls must be unconditional or guarded by a single static block owner")
        elif isinstance(node, tirx.For):
            if node.kind == tirx.ForKind.THREAD_BINDING:
                visit(node.body, binding, owner)
        elif isinstance(node, tirx.While):
            return
        elif hasattr(node, "block"):
            visit(node.block, binding, owner)
        elif hasattr(node, "body"):
            visit(node.body, binding, owner)

    visit(body)
    return schedules, owners, guards


def prepare_mc2_owner(kernel):
    """Resolve guarded block indices before extracting counts and table offsets."""
    kernel = expand_mc2_loops(kernel)
    _, owners, guards = _schedule(kernel.body, owners_only=True)
    if not guards:
        return kernel, None
    # A physical issuer can represent one logical block for the entire
    # kernel. If the owners differ, lift pure collective regions to grid
    # operations in program order, specializing each slice to its own bx.
    lift = len(owners) > 1

    def specialize(node):
        if node in guards:
            var, value = guards[node]
            body = tirx.stmt_functor.substitute(node.then_case, {var: value})
            if lift:
                if node.else_case is not None or any(not _step_kind(stmt).startswith("mc2_") for stmt in _statements(body)):
                    raise ValueError("Different MC2 block owners require collective-only guards without else branches")
                return body
            return tirx.IfThenElse(node.condition, body, node.else_case)

    def flatten(node):
        if lift and isinstance(node, tirx.SeqStmt) and any(isinstance(child, tirx.SeqStmt) for child in node.seq):
            return tirx.SeqStmt([stmt for child in node.seq for stmt in _statements(child)])

    body = tirx.stmt_functor.ir_transform(kernel.body, specialize, flatten, ["tirx.IfThenElse", "tirx.SeqStmt"])
    return kernel.with_body(body), None if lift else next(iter(owners), None)


def _require_uniform(expr, local_vars, *, per_rank=False):
    """All AIVs share one HCCL request. Only addresses and byte ranges may vary by rank."""
    if isinstance(expr, (int, tirx.IntImm)):
        return
    allowed = {_CHECKED, "world_size"}
    if per_rank:
        allowed.add("rank")

    def visit(node):
        if (
            isinstance(node, tirx.BufferLoad)
            or (isinstance(node, tirx.Var) and node in local_vars)
            or (isinstance(node, tirx.Call) and _name(node) not in allowed)
        ):
            if per_rank:
                raise ValueError("MC2 region offsets and window byte ranges must be uniform within each rank")
            raise ValueError("MC2 counts, strides and repeat must be uniform launch scalars")

    tirx.stmt_functor.post_order_visit(expr, visit)


def _prepare_request(call, world, local_vars, analyzer):
    """Check the launch-wide inputs shared by the HCCL issuing block."""
    name, args = _name(call), call.args
    if not isinstance(args[-1], tirx.IntImm) or str(args[-1].dtype) != "bool":
        raise ValueError("MC2 commit must be constant")
    if _constant(args[_mc2_world_arg(name)], analyzer) != world or world < 2:
        raise ValueError(f"Invalid {name} layout for {world} ranks")

    # Only the issuer's addresses reach HCCL. Dropping other blocks' slices
    # would lose contributions, so offsets may vary by rank but not block.
    for arg in args:
        if _name(arg) == "region":
            _require_uniform(arg.args[1], local_vars, per_rank=True)
    if name == _WRITE:
        for arg in args[3:5]:
            _require_uniform(arg, local_vars, per_rank=True)
        repeat = 1
    else:
        repeat = _constant(args[-2], analyzer)
        if repeat is None:
            repeat = args[-2]
        elif not 1 <= repeat <= 255:
            raise ValueError("Invalid MC2 repeat")
        _require_uniform(repeat, local_vars)
        if name != _VARLEN:
            for arg in args[-4:-2]:
                _require_uniform(arg, local_vars)
    return repeat, bool(args[-1].value)


def _verify_steps(steps, world, local_vars):
    # Dictionary insertion order is HCCL's wait order. Only deferred work
    # that still has unsubmitted rounds belongs in the commit queue.
    live, pending = {}, []
    wait_step = 0
    analyzer = arith.Analyzer()
    zero = tirx.const(0, "int64")

    def rounds(value):
        # Compare signed loop extents and unsigned API counts at equal width.
        if isinstance(value, int):
            return tirx.const(value, "int64")
        return analyzer.simplify(tirx.Cast("int64", value))

    def fits(count, limit):
        return analyzer.can_prove(count <= limit) or _same_rounds(count, limit)

    for stmt, amount in steps:
        call = stmt.value
        kind = _name(call)
        if kind not in _CONTROL:
            repeat, auto = _prepare_request(call, world, local_vars, analyzer)
            if auto and pending:
                raise ValueError("MC2 must commit all rounds in preparation order")
            repeat = rounds(repeat)
            live[stmt.var] = _Request(repeat, repeat if auto else zero, zero, auto)
            if auto:
                _check_ccu_submission(live, stmt.var, wait_step)
            else:
                pending.append(stmt.var)
            yield call
            continue

        work = call.args[0]
        if work not in live:
            raise ValueError("MC2 Prepare -> Commit -> Wait must use the same live Work in one block")
        request = live[work]
        _require_uniform(amount, local_vars)
        amount = rounds(amount)
        if kind == _COMMIT:
            request.committed = analyzer.simplify(request.committed + amount)
            if request.auto_commit or not fits(request.committed, request.repeat):
                raise ValueError("MC2 Work needs exactly repeat commits and waits in the same block for every round")
            if not pending or not pending[0].same_as(work):
                raise ValueError("MC2 must commit all rounds in preparation order")
            _check_ccu_submission(live, work, wait_step)
            if _same_rounds(request.committed, request.repeat):
                pending.pop(0)
        else:
            if not next(iter(live)).same_as(work):
                raise ValueError("MC2 Prepare -> Commit -> Wait must wait in request order")
            request.waited = analyzer.simplify(request.waited + amount)
            if not fits(request.waited, request.committed):
                raise ValueError("MC2 Prepare -> Commit -> Wait round count must match repeat and cannot wait before commit")
            wait_step += 1
            if _same_rounds(request.waited, request.repeat):
                del live[work]

    if live:
        raise ValueError("MC2 Work needs exactly repeat commits and waits in the same block for every round")


def verify_mc2_protocol(body, world):
    """Return the verified prepare calls in device order for host-side tiling."""
    schedules, _, _ = _schedule(body)
    local_vars = set()
    calls = _mc2_calls(body, local_vars)
    # TIR shares loop-invariant calls across unrolled iterations. Use object
    # identity for coverage only, keeping every scheduled occurrence below.
    if calls != {stmt.value for steps in schedules for stmt, _ in steps}:
        raise ValueError("MC2 calls must be unconditional and statically unrolled")
    prepares = []
    for steps in schedules:
        for call in _verify_steps(steps, world, local_vars):
            prepares.append(call)
            if len(prepares) > _MAX_TILINGS:
                raise ValueError(f"MC2 supports up to {_MAX_TILINGS} tiling records in one launch")
    if not prepares:
        raise ValueError("MC2 requires Prepare -> Commit -> Wait in one block")
    return tuple(prepares)
