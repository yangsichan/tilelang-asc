"""Validate collective layouts and a statically ordered MC2 schedule."""

from tvm import arith, tirx

from .distributed_p0 import _op_name, _PREFIX


def _name(node):
    return _op_name(node).removeprefix(_PREFIX)


def _layout(op, world):
    name = _name(op)
    analyzer = arith.Analyzer()

    def count(region):
        n = analyzer.simplify(region.args[2])
        if not isinstance(n, tirx.IntImm) or n.value <= 0:
            raise ValueError("MC2 requires positive static region sizes")
        return n.value

    args = op.args
    nx = count(args[0])
    if name == "mc2_all_to_all_v_write":
        if any(count(t) != world for t in args[1:3]):
            raise ValueError("MC2 byte tables require one entry per rank")
        return 1
    ny, k = count(args[1]), int(args[-1])
    if not 1 <= k <= 255:
        raise ValueError("Invalid MC2 repeat")
    if name == "mc2_all_to_all_varlen":
        if any(count(t) != world for t in args[2:6]):
            raise ValueError("MC2 count and displacement tables require one entry per rank")
    else:
        src = world if name in {"mc2_reduce_scatter", "mc2_all_to_all"} else 1
        dst = world if name in {"mc2_all_gather", "mc2_all_to_all"} else 1
        if nx % (src * k) or nx * dst != ny * src or (name == "mc2_all_to_all" and nx != world * k * int(args[2])):
            raise ValueError(f"Invalid {name} layout for {world} ranks and repeat={k}")
    return k


def verify_mc2_protocol(body, world):
    """Return the ordered prepare list for host-side tiling and group agreement."""
    plan, verified, calls = [], set(), set()

    def visit(node):
        name = _name(node)
        if name.startswith("mc2_"):
            calls.add(node)
        if isinstance(node, (tirx.IfThenElse, tirx.For, tirx.While)):

            def reject(child):
                if _name(child).startswith("mc2_"):
                    raise ValueError("MC2 calls must be unconditional and statically unrolled")

            tirx.stmt_functor.post_order_visit(node, reject)
        if not isinstance(node, tirx.SeqStmt):
            return
        live = {}
        for stmt in node.seq:
            if not isinstance(stmt, (tirx.Bind, tirx.Evaluate)):
                continue
            call = stmt.value
            kind = _name(call)
            if not kind.startswith("mc2_"):
                continue
            verified.add(call)
            if kind not in {"mc2_commit", "mc2_wait"}:
                if not isinstance(stmt, tirx.Bind):
                    raise ValueError("MC2 preparation requires a Work binding")
                repeat = _layout(call, world)
                live[stmt.var] = [repeat, 0]
                plan.append(kind)
                continue
            work = call.args[0]
            if work not in live:
                raise ValueError("MC2 Prepare -> Commit -> Wait must use the same live Work in one block")
            remaining, pending = live[work]
            if kind == "mc2_commit" and remaining:
                live[work] = [remaining - 1, pending + 1]
            elif kind == "mc2_wait" and pending:
                live[work] = [remaining, pending - 1]
            else:
                raise ValueError("MC2 Prepare -> Commit -> Wait must follow repeat and cannot wait before commit")
        if any(remaining or pending for remaining, pending in live.values()):
            raise ValueError("MC2 Work needs exactly repeat commits and waits in the same block")

    tirx.stmt_functor.post_order_visit(body, visit)
    if not plan or calls != verified:
        raise ValueError("MC2 requires Prepare -> Commit -> Wait in one block")
    return tuple(plan)
