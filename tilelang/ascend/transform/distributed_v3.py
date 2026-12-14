"""Check CommRW completion domains in straight-line TIR before device export."""

from tvm import arith, ir, tirx

from .distributed_jetty import _name, _call

_LOCAL = {"hcomm_poll", "hcomm_acquire", "hcomm_read_signal"}
_DATA = {"v3_read", "v3_write", "v3_notify", "v3_write_notify", "v3_write_value"}
_BATCH = {"v3_batch_read", "v3_batch_write"}
_CONTROL = {"v3_commit", "v3_drain", "v3_batch_commit", "v3_batch_drain"}
_CTP = _DATA | _BATCH | _CONTROL


def prepare_v3(kernel):
    required, verified, tails = set(), set(), set()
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
            batch = name.startswith("v3_batch_")
            if name in _BATCH or (name in {"v3_read", "v3_write"} and int(op.args[-1]) == 0):
                pending.append(op)
                continue
            if name in ("v3_commit", "v3_batch_commit"):
                # Fixed one-SGE transfers only. Reserve up to 2 x 64-byte
                # WQEBBs per request in the 512-byte native batch workspace.
                limit = 4 if batch else 8
                if not 1 <= len(pending) <= limit:
                    raise ValueError(f"CommRW commit requires 1..{limit} contiguous staged transfers")
                if not all(same_domain(item, op) and (_name(item) in _BATCH) == batch for item in pending):
                    raise ValueError("CommRW batch cannot span different peers, workspaces or domains")
                if not batch:
                    tails.add(pending[-1])
                verified.update(pending)
                pending.clear()
            elif pending:
                raise ValueError("CommRW staged transfers must be followed by commit in the same block")

            if name in ("v3_drain", "v3_batch_drain"):
                if not any(same_domain(item, op) for item in submitted):
                    raise ValueError("CommRW drain requires a matching submission in the same block")
                submitted = [item for item in submitted if not same_domain(item, op)]
            elif name in _DATA or name in ("v3_commit", "v3_batch_commit"):
                if batch and submitted:
                    raise ValueError("Drain the previous batch before reusing its handle")
                submitted.append(op)
            elif submitted and not isinstance(stmt, tirx.Evaluate):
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
            if name.startswith("v3_") or name in _LOCAL:
                operations.append(name.split("_", 1)[1])

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    if required != verified:
        raise ValueError("Unclosed CommRW batch, unmatched commit or missing drain")
    if any(_name(n) in _BATCH for n in required) and any(_name(n) in _DATA for n in required):
        raise ValueError("Native batch and ordinary CommRW may not share a kernel")

    def rewrite(node):
        if node in tails:
            return _call(_name(node), node.dtype, [*node.args[:-1], tirx.const(2, "int32")], node.span)
        if _name(node) in _LOCAL:
            return _call(_name(node).replace("hcomm_", "v3_"), node.dtype, node.args, node.span)

    body = tirx.stmt_functor.ir_transform(kernel.body, None, rewrite, ["tirx.Call"])
    paths = tuple(path for path in ("ub_mem", "ub_ctp") if path in protocols)
    return kernel.with_body(body).with_attr("tl.distributed.v3", 1), paths, tuple(operations)
