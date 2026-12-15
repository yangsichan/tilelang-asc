"""Check CommRW completion domains in straight-line TIR before device export."""

from tvm import arith, ir, tirx

from .distributed_jetty import _name, _call

_DATA = {"v3_read", "v3_write", "v3_write_notify", "v3_write_value"}
_CONTROL = {"v3_commit", "v3_drain"}
_CTP = _DATA | _CONTROL
_PUBLIC = {"v3_write_notify": "write", "v3_write_value": "write", "v3_poll": "wait_until", "v3_read_signal": "atomic_load"}


def prepare_v3(kernel):
    required, verified, tails = set(), set(), set()
    write_only_drains = set()
    operations = []
    analyzer = arith.Analyzer()
    protocols = set()

    def same_domain(a, b):
        def peer(op):
            return op.args[1] if _name(op) in _CONTROL else op.args[1].args[1]

        return ir.structural_equal(a.args[0], b.args[0]) and analyzer.can_prove(peer(a) == peer(b))

    def verify(seq):
        pending, submitted = [], []
        for stmt in seq:
            op = stmt.value if isinstance(stmt, tirx.Evaluate) else None
            name = _name(op)
            if name in _DATA:
                for item in submitted:
                    if ir.structural_equal(item.args[0], op.args[0]) and not same_domain(item, op):
                        raise ValueError("Drain the channel before reusing its workspace for different peers")
            if name in {"v3_read", "v3_write"} and int(op.args[-1]) == 0:
                pending.append(op)
                continue
            if name == "v3_commit":
                if not 1 <= len(pending) <= 8:
                    raise ValueError("CommRW commit requires 1..8 contiguous staged transfers")
                if not all(same_domain(item, op) for item in pending):
                    raise ValueError("CommRW commit cannot span different peers or workspaces")
                submitted.extend(pending)
                tails.add(pending[-1])
                verified.update(pending)
                pending.clear()
            elif pending:
                raise ValueError("CommRW staged transfers must be followed by commit in the same block")

            if name == "v3_drain":
                completed = [item for item in submitted if same_domain(item, op)]
                if not completed:
                    raise ValueError("CommRW drain requires a matching submission in the same block")
                if all(_name(item) != "v3_read" for item in completed):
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
            if name == "v3_pull":
                protocols.add("ub_mem")
            if name in {"v3_poll", "v3_read_signal"}:
                protocols.add("ub_ctp")
            if name.startswith("v3_"):
                operations.append(_PUBLIC.get(name, name[3:]))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    if required != verified:
        raise ValueError("Unclosed CommRW batch, unmatched commit or missing drain")

    def rewrite(node):
        if node in write_only_drains:
            return _call(_name(node), node.dtype, [*node.args[:-1], tirx.const(0, "int32")], node.span)
        if node in tails:
            return _call(_name(node), node.dtype, [*node.args[:-1], tirx.const(2, "int32")], node.span)

    body = tirx.stmt_functor.ir_transform(kernel.body, None, rewrite, ["tirx.Call"])
    paths = tuple(path for path in ("ub_mem", "ub_ctp") if path in protocols)
    return kernel.with_body(body).with_attr("tl.distributed.v3", 1), paths, tuple(operations)
