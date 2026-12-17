"""Validate the MC2 request sequence before emitting an Ascend P0 kernel."""

from dataclasses import dataclass

from tvm import arith, tirx

from .distributed_p0 import _op_name, _PREFIX

_MC2_OPS = {"mc2_all_gather", "mc2_commit", "mc2_wait"}


def _name(call):
    return _op_name(call).removeprefix(_PREFIX)


@dataclass
class _Rounds:
    repeat: tirx.PrimExpr
    committed: int
    waited: int = 0

    @property
    def total(self):
        # A runtime repeat is checked as one whole loop, never partially.
        return self.repeat.value if isinstance(self.repeat, tirx.IntImm) else 1

    def count(self, extent):
        if extent is None:
            if not isinstance(self.repeat, tirx.IntImm):
                raise ValueError("Use a serial loop over repeat for every round of a dynamic MC2 request")
            return 1
        if not arith.Analyzer().can_prove_equal(tirx.Cast("uint64", extent), self.repeat):
            raise ValueError("MC2 loop extent must match repeat for every round")
        return self.total


def _verify_requests(steps):
    """A wait consumes committed rounds of the oldest outstanding Work."""
    pending = {}
    for stmt, extent in steps:
        call = stmt.value
        name = _name(call)
        if name == "mc2_all_gather":
            if not isinstance(stmt, tirx.Bind):
                raise ValueError("P0 export needs a bound MC2 Work")
            repeat, commit = call.args[-2:]
            request = _Rounds(repeat, 0)
            if commit.value:
                request.committed = request.total
            pending[stmt.var] = request
            continue

        token = call.args[0]
        request = pending.get(token)
        if request is None:
            raise ValueError("MC2 operation needs a pending Work in the same block")
        count = request.count(extent)
        if name == "mc2_commit" and request.committed + count <= request.total:
            request.committed += count
        elif name == "mc2_wait" and token.same_as(next(iter(pending))) and request.waited + count <= request.committed:
            request.waited += count
            if request.waited == request.total:
                del pending[token]
        else:
            raise ValueError("MC2 requires Prepare -> Commit -> Wait in request order")
    if pending:
        raise ValueError("MC2 requires Prepare -> Commit -> Wait for every round")


def _is_step(stmt):
    return isinstance(stmt, (tirx.Bind, tirx.Evaluate)) and _name(stmt.value) in _MC2_OPS


def _loop_steps(loop):
    """Accept only a serial loop that commits and/or waits once per round."""
    body = loop.body.seq if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
    if loop.kind != tirx.ForKind.SERIAL or len(body) == 0 or not all(_is_step(stmt) for stmt in body):
        return []
    if any(_name(stmt.value) == "mc2_all_gather" for stmt in body):
        return []
    # Grouping the loop by operation preserves FIFO order only for one Work.
    token = body[0].value.args[0]
    if any(not stmt.value.args[0].same_as(token) for stmt in body):
        return []
    return [(stmt, loop.extent) for stmt in body]


def verify_mc2_protocol(body):
    protocol = []
    blocks = []

    def collect(node):
        if _name(node) in _MC2_OPS:
            protocol.append(node)
        if isinstance(node, tirx.SeqStmt):
            blocks.append(node)
        if isinstance(node, (tirx.IfThenElse, tirx.While, tirx.For)):
            if isinstance(node, tirx.For) and _loop_steps(node):
                return
            nested = []
            tirx.stmt_functor.post_order_visit(node, lambda n: nested.append(n) if _name(n) in _MC2_OPS else None)
            if nested:
                raise ValueError("P0 export requires unconditional MC2 calls")

    tirx.stmt_functor.post_order_visit(body, collect)
    if not protocol:
        raise ValueError("MC2 requires Prepare -> Commit -> Wait")
    if sum(_name(op) == "mc2_all_gather" for op in protocol) > 63:
        raise ValueError("MC2 supports up to 63 requests per launch")

    for block in blocks:
        steps = []
        for stmt in block.seq:
            if _is_step(stmt):
                steps.append((stmt, None))
            elif isinstance(stmt, tirx.For):
                steps.extend(_loop_steps(stmt))
        if len(steps) == len(protocol):
            _verify_requests(steps)
            return
    raise ValueError("P0 export requires unconditional MC2 calls in one block")
