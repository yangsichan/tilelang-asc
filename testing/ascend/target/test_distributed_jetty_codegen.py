"""Test the actual Ascend pass pipeline and source exporter."""

import pytest

from tilelang.ascend.language import legacy as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.transform.distributed_jetty import lower_distributed_hcomm_to_jetty, lower_distributed_to_hcomm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir
from tvm import ir, tirx


@T.prim_func
def jetty_roundtrip(
    Src: T.Tensor((256,), "int32"),
    Inbox: T.Tensor((256,), "int32"),
    Flag: T.Tensor((1,), "uint64"),
    Out: T.Tensor((256,), "int32"),
):
    with T.Kernel(1):
        peer = 1 - T.rank()
        r0 = T.put(Src[0:128], T.remote(Inbox[0:128], peer=peer))
        r1 = T.put(Src[128:256], T.remote(Inbox[128:256], peer=peer))
        ready = T.signal(T.remote(Flag[0], peer=peer), 2**32 + 1, after=(r0, r1))
        T.wait(ready)
        T.wait_signal(Flag[0], 2**32 + 1, acquire=(Inbox[0:128], Inbox[128:256]))
        for i in T.serial(256):
            Out[i] = Inbox[i] + 1
        r2 = T.get(T.remote(Src, peer=peer), Inbox)
        T.wait(r2)


def _calls(mod):
    calls = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) and node.op.name.startswith("tl.distributed."):
            calls.append(node)

    (func,) = mod.functions.values()
    tirx.stmt_functor.post_order_visit(func.body, visit)
    return [(c.op.name.split(".")[-1], c) for c in calls]


def test_three_tir_stages_and_codegen():
    ctx = create_backend_context("ascend", None, "auto")
    with ctx.target:
        _, device, _, _, _ = lower_to_host_device_ir(jetty_roundtrip, ctx)
        semantic = _prepare_device_codegen_mod(device)
        channel = lower_distributed_to_hcomm(semantic)
        jetty = lower_distributed_hcomm_to_jetty(channel)

    def effects(mod):
        return [name for name, _ in _calls(mod) if name not in {"remote", "region", "rank"}]

    assert effects(semantic) == ["put", "put", "signal_epoch", "hcomm_wait_transport", "wait_signal", "get", "wait"]
    assert effects(channel) == [
        "hcomm_write",
        "hcomm_write",
        "hcomm_release",
        "hcomm_notify",
        "hcomm_wait_transport",
        "hcomm_poll",
        "hcomm_acquire",
        "hcomm_acquire",
        "hcomm_read",
        "hcomm_wait_visible",
    ]
    assert effects(jetty) == [
        "jetty_write",
        "jetty_commit",
        "jetty_write",
        "jetty_commit",
        "jetty_release",
        "jetty_signal",
        "jetty_commit",
        "jetty_wait_transport",
        "jetty_poll",
        "jetty_acquire",
        "jetty_acquire",
        "jetty_read",
        "jetty_commit",
        "jetty_wait",
    ]
    (rel,) = [call for name, call in _calls(jetty) if name == "jetty_release"]
    assert len(rel.args) == 3 and isinstance(rel.args[1], tirx.Var) and isinstance(rel.args[2], tirx.Var)
    assert not rel.args[1].same_as(rel.args[2])
    src = export_source(jetty_roundtrip, backend="jetty")
    assert not src.relaxed_polling and src.jetty_requires_validation
    assert "distributed_jetty.h" in src.source
    assert "distributed_p0.h" not in src.source
    assert src.source.count(".EnqueueWrite(") == 2
    assert src.source.count(".Acquire(") == 2
    assert "4294967297" in src.source
    release, signal, poll, acquire, consume = [
        src.source.index(s) for s in (".Release(", ".EnqueueSignal(", ".PollGeneration(", ".Acquire(", " + 1")
    ]
    assert release < signal < poll < acquire < consume
    assert ".EnqueueRead(" in src.source and ".WaitCompletion(" in src.source


def test_export_does_not_enable_unverified_execution():
    src = export_source(jetty_roundtrip, backend="jetty")
    with pytest.raises(RuntimeError, match="hardware-validation only"):
        compile_device(src)
    with pytest.raises(ValueError, match="RELAX"):
        export_source(jetty_roundtrip, backend="jetty", allow_relaxed_polling=True)


def test_signal_rejects_other_rank():
    with pytest.raises(Exception, match="same rank"):

        @T.prim_func
        def bad(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                p = T.put(X, T.remote(X, peer=1))
                T.signal(T.remote(F[0], peer=0), 1, after=p)


def test_signal_rejects_get_request():
    with pytest.raises(Exception, match="expects T.put"):

        @T.prim_func
        def bad(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                p = T.get(T.remote(X, peer=1), X)
                T.signal(T.remote(F[0], peer=1), 1, after=p)


def test_single_dependency_and_control_only_wait():
    @T.prim_func
    def single(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            p = T.put(X, T.remote(X, peer=1))
            s = T.signal(T.remote(F[0], peer=1), 9, after=p)
            T.wait(s)
            T.wait_signal(F[0], 9)

    src = export_source(single, backend="jetty")
    assert src.source.count(".Release(") == 1
    assert src.source.count(".PollGeneration(") == 1
    assert ".Acquire(" not in src.source


def test_duplicate_dependency_is_rejected():
    with pytest.raises(Exception, match=r"Duplicate T\.signal"):

        @T.prim_func
        def bad(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                p = T.put(X, T.remote(X, peer=1))
                T.signal(T.remote(F[0], peer=1), 1, after=(p, p))


def test_explicit_jetty_batch_shares_protocol_and_codegen():
    # Run the exact same payload/ready/ACK/Get protocol with two schedules.
    from testing.ascend.fixtures.distributed.jetty_protocol import make_jetty_protocol

    func = make_jetty_protocol(batch_writes=True)
    ctx = create_backend_context("ascend", None, "auto")
    with ctx.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, ctx)
        semantic = _prepare_device_codegen_mod(device)
        channel = lower_distributed_to_hcomm(semantic)
        lowered = lower_distributed_hcomm_to_jetty(channel)

    def effects(mod, prefix):
        return [name for name, _ in _calls(mod) if name.startswith(prefix)]

    explicit_batch = ["jetty_write", "jetty_write", "jetty_commit_batch"]
    assert effects(semantic, "jetty_") == explicit_batch
    assert effects(channel, "jetty_") == explicit_batch
    ops = effects(lowered, "jetty_")
    at = ops.index("jetty_write")
    assert ops[at : at + 5] == [
        "jetty_write",
        "jetty_write",
        "jetty_commit_batch",
        "jetty_release",
        "jetty_signal",
    ]
    explicit = export_source(func, backend="jetty")
    automatic = export_source(make_jetty_protocol(), backend="jetty")
    assert explicit.symbol == automatic.symbol
    assert explicit.device_params == automatic.device_params
    assert explicit.remote_params == automatic.remote_params
    assert explicit.source.count(".PublishBatch(") == 1
    assert explicit.source.count(".Publish(") == automatic.source.count(".Publish(") - 2
    for op in ("EnqueueWrite", "Release", "EnqueueSignal", "PollGeneration", "Acquire", "EnqueueRead"):
        assert explicit.source.count(f".{op}(") == automatic.source.count(f".{op}(")
    with pytest.raises(RuntimeError, match="hardware-validation only"):
        compile_device(explicit)
    for backend in ("ain", "aiv_ub_mem"):
        with pytest.raises(ValueError, match="require backend='jetty'"):
            export_source(func, backend=backend)


@pytest.mark.parametrize("case", ["missing", "wait_before_commit", "branch", "auto_submit", "channel_submit", "empty"])
def test_rejects_unclosed_explicit_jetty_batch(case):
    @T.prim_func
    def invalid(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            q = T.queue(0, owner=0)
            queued = T.channel(1, queue=q)
            if case == "empty":
                T.commit(q)
            a = T.enqueue_write(queued, X[:64], T.remote(Y[:64], peer=1))
            if case == "wait_before_commit":
                T.wait(a)
                T.commit(q)
            elif case == "branch":
                if T.rank() == 0:
                    T.commit(q)
            elif case == "auto_submit":
                T.wait(T.get(T.remote(X[64:], peer=1), Y[64:]))
                T.commit(q)
            elif case == "channel_submit":
                ch = T.channel(1)
                T.wait(T.read(ch, T.remote(X[64:], peer=1), Y[64:]))
                T.commit(q)

    with pytest.raises(ValueError, match="Jetty (commit|staged)"):
        export_source(invalid, backend="jetty")


def _three_layers(func):
    ctx = create_backend_context("ascend", None, "auto")
    with ctx.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, ctx)
        semantic = _prepare_device_codegen_mod(device)
        channel = lower_distributed_to_hcomm(semantic)
        return semantic, channel, lower_distributed_hcomm_to_jetty(channel)


def test_channel_read_and_write_share_the_same_tir():
    def make_func(use_channel):
        @T.prim_func
        def read_write(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
            with T.Kernel(1):
                peer = 1 - T.rank()
                ch = T.channel(peer)
                if use_channel:
                    w = T.write(ch, X, T.remote(Y, peer=peer))
                    T.wait(w)
                    r = T.read(ch, T.remote(X, peer=peer), Y)
                    T.wait(r)
                    T.acquire(Y)
                else:
                    w = T.put(X, T.remote(Y, peer=peer))
                    T.wait(w)
                    r = T.get(T.remote(X, peer=peer), Y)
                    T.wait(r)

        return read_write

    high, mid = make_func(False), make_func(True)
    front_hi, channel_hi, target_hi = _three_layers(high)
    front_mid, channel_mid, target_mid = _three_layers(mid)

    def effects(mod):
        return [name for name, _ in _calls(mod) if name not in {"rank", "region", "remote"}]

    assert effects(front_hi) == ["put", "wait", "get", "wait"]
    assert effects(front_mid) == ["hcomm_write", "hcomm_wait_transport", "hcomm_read", "hcomm_wait_transport", "hcomm_acquire"]
    # The submissions and doorbells share lowering, the Work completion does not.
    for hi, mi in ((channel_hi, channel_mid), (target_hi, target_mid)):
        names = {"hcomm_write", "hcomm_read", "jetty_write", "jetty_read", "jetty_commit"}
        assert [op for op in effects(hi) if op in names] == [op for op in effects(mi) if op in names]
    assert effects(target_hi)[-1] == "jetty_wait"
    assert effects(target_mid)[-2:] == ["jetty_wait_transport", "jetty_acquire"]


def test_mixed_protocol_preserves_work_join_and_jetty_commit():
    from testing.ascend.fixtures.distributed.jetty_protocol import make_jetty_protocol

    funcs = [make_jetty_protocol(), make_jetty_protocol(mixed_layers=True)]
    _, automatic, _ = _three_layers(funcs[0])
    frontend, channel, target = _three_layers(funcs[1])
    before = [n for n, _ in _calls(frontend)]
    assert "put" in before and "hcomm_write" in before and "jetty_read" in before
    requests = []

    def visit(node):
        if (
            isinstance(node, tirx.Bind)
            and isinstance(node.value, tirx.Call)
            and isinstance(node.value.op, ir.Op)
            and node.value.op.name == "tl.distributed.hcomm_write"
        ):
            requests.append(node.var)

    for mod in (channel, automatic):
        requests.clear()
        (func,) = mod.functions.values()
        tirx.stmt_functor.post_order_visit(func.body, visit)
        (release,) = [c for n, c in _calls(mod) if n == "hcomm_release"]
        assert len(requests) == 2
        assert len(release.args) == 3 and all(a.same_as(b) for a, b in zip(release.args[1:], requests))

    ops = [name for name, _ in _calls(target) if name.startswith("jetty_")]
    at = ops.index("jetty_read")
    assert ops[at : at + 4] == ["jetty_read", "jetty_commit_batch", "jetty_wait_transport", "jetty_acquire"]
    generated = export_source(funcs[1], backend="jetty").source
    assert generated.count(".PublishBatch(") == 1
    assert generated.index(".Release(") < generated.index(".EnqueueRead(")
    assert generated.index(".EnqueueRead(") < generated.index(".PublishBatch(") < generated.rindex(".WaitTransport(")
    assert generated.rindex(".WaitTransport(") < generated.rindex(".Acquire(")


def test_explicit_hcomm_signal_and_visibility_use_the_same_jetty_runtime():
    @T.prim_func
    def channel_protocol(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            peer = 1 - T.rank()
            ch = T.channel(peer)
            w = T.write(ch, X, T.remote(Y, peer=peer))
            dst = T.remote(F[0], peer=peer)
            T.release(after=w)
            notify = T.notify(ch, dst, 2**32 + 9)
            T.wait(notify)
            T.poll(F[0], 2**32 + 9)
            T.acquire(Y)

    art = export_source(channel_protocol, backend="jetty")
    markers = (".EnqueueWrite(", ".Release(", ".EnqueueSignal(", ".WaitTransport(", ".PollGeneration(", ".Acquire(")
    assert art.jetty_requires_validation
    assert [art.source.index(k) for k in markers] == sorted(art.source.index(k) for k in markers)
    for backend in ("ain", "aiv_ub_mem"):
        with pytest.raises(ValueError, match="Hcomm channel operations require backend='jetty'"):
            export_source(channel_protocol, backend=backend)
