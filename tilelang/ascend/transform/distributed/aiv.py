"""Check CommRW completion domains in straight-line TIR before device export."""

from tvm import arith, ir, tirx

from . import _name

_DATA = {"aiv_read", "aiv_write", "aiv_write_notify", "aiv_write_value"}
_CONTROL = {"aiv_commit", "aiv_drain"}
_CTP = _DATA | _CONTROL
_PUBLIC = {"aiv_write_notify": "write", "aiv_write_value": "write", "aiv_poll": "wait_until", "aiv_read_signal": "atomic_load"}


def _lane_count(kernel, analyzer):
    """Prove one issuer per SQ. Only 32 static bx values are possible.

    Specialize block predicates (including bx == 0 and bx < N). When
    a predicate depends on runtime data, check both paths conservatively.
    """
    blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
    if not 1 <= blocks <= 32:
        raise ValueError("CommRW supports 1 to 32 blocks")
    bindings = []

    def find_block(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent" and node.node.thread_tag == "blockIdx.x":
            bindings.append(node.node.var)

    tirx.stmt_functor.post_order_visit(kernel.body, find_block)
    if blocks > 1 and len(bindings) != 1:
        raise ValueError("Expected one CommRW block binding")
    lanes = 1

    def specialize(expr, bx):
        if bindings:
            expr = tirx.stmt_functor.substitute(expr, {bindings[0]: tirx.const(bx, "int32")})
        return analyzer.simplify(expr)

    def check(stmt, active):
        if not active:
            return

        def visit(node):
            nonlocal lanes
            if isinstance(node, tirx.IfThenElse):
                yes, no = [], []
                for bx in active:
                    cond = specialize(node.condition, bx)
                    if not isinstance(cond, tirx.IntImm) or int(cond):
                        yes.append(bx)
                    if not isinstance(cond, tirx.IntImm) or not int(cond):
                        no.append(bx)
                check(node.then_case, yes)
                if node.else_case is not None:
                    check(node.else_case, no)
                return node
            if isinstance(node, tirx.Call) and _name(node) in _CTP:
                for bx in active:
                    lane = specialize(node.args[1], bx)
                    if not isinstance(lane, tirx.IntImm) or int(lane) != bx:
                        raise ValueError("CommRW requires a single SQ owner per lane: use lane=bx or guard lane 0 with bx == 0")
                lanes = max(lanes, max(active) + 1)

        tirx.stmt_functor.ir_transform(stmt, visit, None, ["tirx.IfThenElse", "tirx.Call"])

    check(kernel.body, range(blocks))
    return lanes


def prepare_aiv_comm(kernel):
    required, verified, tails = set(), set(), set()
    write_only_drains = set()
    operations = []
    analyzer = arith.Analyzer()
    protocols = set()

    def same_domain(a, b):
        def peer(op):
            return op.args[2] if _name(op) in _CONTROL else op.args[2].args[1]

        return (
            ir.structural_equal(a.args[0], b.args[0])
            and analyzer.can_prove(a.args[1] == b.args[1])
            and analyzer.can_prove(peer(a) == peer(b))
        )

    def verify(seq):
        pending, submitted = [], []
        for stmt in seq:
            op = stmt.value if isinstance(stmt, tirx.Evaluate) else None
            name = _name(op)
            if name in _DATA:
                for item in submitted:
                    if ir.structural_equal(item.args[0], op.args[0]) and not same_domain(item, op):
                        raise ValueError("Drain the channel before reusing its workspace for different peers or lanes")
            if name in {"aiv_read", "aiv_write"} and int(op.args[-1]) == 0:
                pending.append(op)
                continue
            if name == "aiv_commit":
                if not 1 <= len(pending) <= 8:
                    raise ValueError("CommRW commit requires 1..8 contiguous staged transfers")
                if not all(same_domain(item, op) for item in pending):
                    raise ValueError("CommRW commit cannot span different peers or workspaces or lanes")
                submitted.extend(pending)
                tails.add(pending[-1])
                verified.update(pending)
                pending.clear()
            elif pending:
                raise ValueError("CommRW staged transfers must be followed by commit in the same block")

            if name == "aiv_drain":
                completed = [item for item in submitted if same_domain(item, op)]
                if not completed:
                    raise ValueError("CommRW drain requires a matching submission in the same block")
                if all(_name(item) != "aiv_read" for item in completed):
                    write_only_drains.add(op)
                submitted = [item for item in submitted if not same_domain(item, op)]
            elif name in _DATA:
                submitted.append(op)
            elif submitted and not isinstance(stmt, (tirx.Evaluate, tirx.Bind, tirx.BufferStore)):
                raise ValueError("Drain CommRW submissions before leaving straight-line control flow")
            if name in _CTP:
                verified.add(op)
        if submitted:
            raise ValueError("Missing CommRW drain before leaving this block")

    def visit(node):
        if isinstance(node, tirx.SeqStmt):
            verify(node.seq)
        elif isinstance(node, tirx.Call):
            name = _name(node)
            if name in _CTP:
                required.add(node)
                protocols.add("ub_ctp")
            if name == "aiv_pull":
                protocols.add("ub_mem")
            if name in {"aiv_poll", "aiv_read_signal"}:
                protocols.add("ub_ctp")
            if name.startswith("aiv_"):
                operations.append(_PUBLIC.get(name, name.removeprefix("aiv_")))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    if required != verified:
        raise ValueError("Unclosed CommRW batch, unmatched commit or missing drain")

    def rewrite(node):
        if node in write_only_drains:
            return tirx.Call(node.dtype, node.op, [*node.args[:-1], tirx.const(0, "int32")], node.annotations, node.span)
        if node in tails:
            return tirx.Call(node.dtype, node.op, [*node.args[:-1], tirx.const(2, "int32")], node.annotations, node.span)

    body = tirx.stmt_functor.ir_transform(kernel.body, None, rewrite, ["tirx.Call"])
    paths = tuple(path for path in ("ub_mem", "ub_ctp") if path in protocols)
    lanes = _lane_count(kernel, analyzer) if required else 1
    return kernel.with_body(body).with_attr("tl.distributed.aiv", 1), paths, tuple(operations), lanes
