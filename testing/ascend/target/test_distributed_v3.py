import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


@T.prim_func
def pull(X: T.Tensor((2, 128), "float32"), Y: T.Tensor((2, 128), "float32")):
    with T.Kernel(2, mesh=(2,)) as (rank, bx):
        ub = T.alloc_shared((128,), "float32")
        T.copy(T.remote(X[bx, :], peer=1 - rank), ub)
        T.ascend_set_flag("MTE2_MTE3", 0)
        T.ascend_wait_flag("MTE2_MTE3", 0)
        T.copy(ub, Y[bx, :])


@T.prim_func
def exchange(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), Z: T.Tensor((256,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        ws = T.alloc_shared((512,), "uint8")
        p = 1 - rank
        ch = T.channel(p, protocol="ub_ctp", workspace=ws)
        T.write(ch, X[:128], T.remote(Y[:128], peer=p), commit=False)
        T.write(ch, X[128:], T.remote(Y[128:], peer=p), commit=False)
        T.commit(ch)
        T.drain(ch)
        T.read(ch, T.remote(X[:], peer=p), Z[:])
        T.drain(ch)


def test_remote_copy():
    artifact = export_source(pull, backend="aiv_ub_mem_mesh")
    assert artifact.plan == ("pull",)
    assert ".Pull(" in artifact.source and ".Get(" not in artifact.source


def test_commrw():
    artifact = export_source(exchange, backend="aiv_ub_mem_mesh")
    assert artifact.plan == ("write", "write", "commit", "drain", "read", "drain")
    assert artifact.protocols == ("ub_ctp",)
    assert artifact.source.count(".Commit(") == 1
    drains = [line for line in artifact.source.splitlines() if ".Drain(" in line]
    assert len(drains) == 2 and ", 0)" in drains[0] and ", 1)" in drains[1]


def test_reject_empty_commit():
    @T.prim_func
    def bad(X: T.Tensor((128,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ws = T.alloc_shared((512,), "uint8")
            ch = T.channel(1 - rank, protocol="ub_ctp", workspace=ws)
            T.commit(ch)

    with pytest.raises(ValueError, match="commit"):
        export_source(bad, backend="aiv_ub_mem_mesh")


@T.prim_func
def hybrid(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), Z: T.Tensor((256,), "float32"), Flag: T.Tensor((8,), "uint64")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        ws = T.alloc_shared((512,), "uint8")
        ub = T.alloc_shared((256,), "float32")
        p = 1 - rank
        ch = T.channel(p, protocol="ub_ctp", workspace=ws)
        T.copy(T.remote(X[:], peer=p), ub)
        T.ascend_set_flag("MTE2_MTE3", 0)
        T.ascend_wait_flag("MTE2_MTE3", 0)
        T.copy(ub, Y[:])
        T.ascend_pipe_barrier("PIPE_ALL")
        T.write(ch, Y[:], T.remote(Z[:], peer=p), notify=(T.remote(Flag[0], peer=p), 7))
        T.drain(ch)
        T.wait_until(Flag[0], 7, cond="eq", scope="window")


def test_hybrid():
    artifact = export_source(hybrid, backend="aiv_ub_mem_mesh")
    assert artifact.protocols == ("ub_mem", "ub_ctp")
    assert ".WriteNotify(" in artifact.source and ".Poll(" in artifact.source


@T.prim_func
def batch(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), Z: T.Tensor((256,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        ws = T.alloc_shared((512,), "uint8")
        p = 1 - rank
        ch = T.channel(p, protocol="ub_ctp", workspace=ws)
        T.write(ch, X[:], T.remote(Y[:], peer=p), commit=False)
        T.read(ch, T.remote(X[:], peer=p), Z[:], commit=False)
        T.commit(ch)
        T.drain(ch)


def test_mixed_commit():
    a = export_source(batch, backend="aiv_ub_mem_mesh")
    assert a.plan == ("write", "read", "commit", "drain")
    assert ", 1)" in next(line for line in a.source.splitlines() if ".Drain(" in line)


def test_independent_work_after_commit():
    @T.prim_func
    def kernel(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32"), z: T.Tensor((1,), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            T.write(ch, x[:], T.remote(y[:], peer=p), commit=False)
            T.commit(ch)
            z[0] = rank + 3
            T.drain(ch)

    assert export_source(kernel, backend="aiv_ub_mem_mesh").plan == ("write", "commit", "drain")


def test_retired_v3_forms():
    for name in (
        "comm_batch",
        "write_notify",
        "write_value",
        "publish",
        "progress_add",
        "acquire",
        "release",
        "poll",
        "read_signal",
        "notify",
        "queue",
    ):
        assert not hasattr(T, name)


def test_undrained():
    @T.prim_func
    def bad(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ws = T.alloc_shared((512,), "uint8")
            ch = T.channel(1 - rank, protocol="ub_ctp", workspace=ws)
            T.write(ch, X[:], T.remote(Y[:], peer=1 - rank))

    with pytest.raises(ValueError, match="drain"):
        export_source(bad, backend="aiv_ub_mem_mesh")


@T.prim_func
def all_peers(
    X: T.Tensor((128,), "bfloat16"), Y: T.Tensor((4, 128), "bfloat16"), F: T.Tensor((4, 8), "uint64"), Seen: T.Tensor((4,), "uint64")
):
    with T.Kernel(1, mesh=(4,)) as (rank, bx):
        ws = T.alloc_shared((512,), "uint8")
        for i in T.serial(3):
            p = (rank + i + 1) % 4
            ch = T.channel(p, protocol="ub_ctp", workspace=ws)
            T.write(ch, X[:], T.remote(Y[rank, :], peer=p))
            T.drain(ch)
            T.write(ch, 17, T.remote(F[rank, 1], peer=p))
            T.drain(ch)
            T.write(ch, rank + 1, T.remote(F[rank, 0], peer=p))
            T.drain(ch)
        for i in T.serial(3):
            p = (rank + i + 1) % 4
            T.wait_until(F[p, 0], p + 1, cond="eq", scope="window")
            Seen[p] = T.atomic_load(F[p, 1], "relaxed", scope="window")


def test_multi_peer():
    a = export_source(all_peers, backend="aiv_ub_mem_mesh")
    assert a.plan.count("drain") == 3
    assert ".ReadSignal(" in a.source


def test_default_workspace():
    @T.prim_func
    def simple(X: T.Tensor((128,), "float16"), Y: T.Tensor((128,), "float16")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            T.read(ch, T.remote(X[:], peer=p), Y[:])
            T.drain(ch)

    a = export_source(simple, backend="aiv_ub_mem_mesh")
    assert a.plan == ("read", "drain")
    assert "Region{0, 2," in a.source


def test_reject_competing_submitters():
    @T.prim_func
    def conflict(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.read(ch, T.remote(X[:], peer=1 - rank), Y[:])
            T.drain(ch)

    with pytest.raises(ValueError, match="single SQ owner"):
        export_source(conflict, backend="aiv_ub_mem_mesh")


def test_different_peers_cannot_share_batch():
    @T.prim_func
    def wrong(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        with T.Kernel(1, mesh=(3,)) as (rank, bx):
            ws = T.alloc_shared((512,), "uint8")
            a = T.channel((rank + 1) % 3, protocol="ub_ctp", workspace=ws)
            b = T.channel((rank + 2) % 3, protocol="ub_ctp", workspace=ws)
            T.write(a, X[:], T.remote(Y[:], peer=(rank + 1) % 3), commit=False)
            T.commit(b)
            T.drain(b)

    with pytest.raises(ValueError, match="different peers"):
        export_source(wrong, backend="aiv_ub_mem_mesh")


def test_manifest(tmp_path, monkeypatch):
    from tilelang.ascend import distributed as dist
    from tilelang.ascend.distributed import codegen
    import json

    # The binary loader checks the ELF class and file type before loading.
    image = b"\x7fELF\x02\x01" + bytes(10) + b"\x02\x00" + bytes(46)
    monkeypatch.setattr(codegen, "compile_device", lambda a: image)
    path = tmp_path / "hybrid.aibin"
    compiled = dist.compile_mesh(hybrid, output=path)
    loaded = dist.load_mesh(path)
    assert loaded.dump_plan() == compiled.dump_plan()
    assert loaded._signals == (loaded.device_params.index("Flag"),)
    meta = path.with_suffix(".aibin.json")
    manifest = json.loads(meta.read_text())
    manifest["protocols"] = ["ub_mem"]
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protocol metadata"):
        dist.load_mesh(path)


def test_write_value_and_region_are_distinct():
    @T.prim_func
    def kernel(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32"), control: T.Tensor((1,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            T.write(ch, x[0:1], T.remote(y[0:1], peer=p))
            T.drain(ch)
            T.write(ch, x[0], T.remote(control[0], peer=p))
            T.drain(ch)
            T.write(ch, 0, T.remote(control[0], peer=p))
            T.drain(ch)

    a = export_source(kernel, backend="aiv_ub_mem_mesh")
    assert a.source.count(".Write(") == 1 and a.source.count(".WriteValue(") == 2
    assert "checked_control_value" in a.source
    assert a.zero_params == (a.device_params.index("control"),)
    assert a.plan == ("write", "drain") * 3


@pytest.mark.parametrize("case", ["scalar", "notify", "epoch", "peer", "combined"])
def test_invalid_immediate_writes(case):
    with pytest.raises((ValueError, TypeError), match="immediate|epoch|peer|without notify"):

        @T.prim_func
        def kernel(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32"), f: T.Tensor((1,), "uint64")):
            with T.Kernel(1, mesh=(2,)) as (rank, bx):
                p = 1 - rank
                ch = T.channel(p, protocol="ub_ctp")
                if case == "scalar":
                    T.write(ch, 1, T.remote(f[0], peer=p), commit=False)
                elif case == "combined":
                    T.write(ch, 1, T.remote(f[0], peer=p), notify=(T.remote(f[0], peer=p), 1))
                else:
                    T.write(
                        ch,
                        x[:],
                        T.remote(y[:], peer=p),
                        commit=case != "notify",
                        notify=(T.remote(f[0], peer=rank if case == "peer" else p), 0 if case == "epoch" else 1),
                    )


def test_partial_commrw_blocks():
    @T.prim_func
    def partial(X: T.Tensor((32, 64), "float32"), Y: T.Tensor((32, 64), "float32")):
        with T.Kernel(32, mesh=(2,)) as (rank, bx):
            if bx < 8:
                ch = T.channel(1 - rank, protocol="ub_ctp", lane=bx)
                T.read(ch, T.remote(X[bx, :], peer=1 - rank), Y[bx, :], commit=False)
                T.commit(ch)
                T.drain(ch)

    a = export_source(partial, backend="aiv_ub_mem_mesh")
    assert (a.blocks, a.lanes, a.plan) == (32, 8, ("read", "commit", "drain"))


def test_one_guarded_issuer_among_many_blocks():
    @T.prim_func
    def single(X: T.Tensor((8,), "uint64")):
        with T.Kernel(32, mesh=(2,)) as (rank, bx):
            if bx == 0:
                ch = T.channel(1 - rank, protocol="ub_ctp")
                T.write(ch, 17, T.remote(X[0], peer=1 - rank))
                T.drain(ch)

    a = export_source(single, backend="aiv_ub_mem_mesh")
    assert (a.blocks, a.lanes) == (32, 1)


def test_mixed_blocks_one_issuer_per_lane():
    @T.prim_func
    def mixed(X: T.Tensor((32, 64), "float32"), Y: T.Tensor((32, 64), "float32")):
        with T.MixedKernel(32, sids=1, mesh=(2,)) as (rank, bx, sid):  # noqa: SIM117
            with T.Vector(1):
                ch = T.channel(1 - rank, protocol="ub_ctp", lane=bx)
                T.write(ch, X[bx, :], T.remote(Y[bx, :], peer=1 - rank))
                T.drain(ch)

    a = export_source(mixed, backend="aiv_ub_mem_mesh")
    assert a.mixed and a.blocks == a.lanes == 32


def test_reject_aliasing_lanes():
    @T.prim_func
    def conflict(X: T.Tensor((32, 64), "float32"), Y: T.Tensor((32, 64), "float32")):
        with T.Kernel(32, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp", lane=bx % 8)
            T.write(ch, X[bx, :], T.remote(Y[bx, :], peer=1 - rank))
            T.drain(ch)

    with pytest.raises(ValueError, match="lane=bx"):
        export_source(conflict, backend="aiv_ub_mem_mesh")


def test_reject_cross_lane_commit():
    @T.prim_func
    def bad(X: T.Tensor((4, 64), "float32"), Y: T.Tensor((4, 64), "float32")):
        with T.Kernel(4, mesh=(2,)) as (rank, bx):
            ws = T.alloc_shared((512,), "uint8")
            a = T.channel(1 - rank, protocol="ub_ctp", workspace=ws, lane=bx)
            b = T.channel(1 - rank, protocol="ub_ctp", workspace=ws, lane=0)
            T.write(a, X[bx, :], T.remote(Y[bx, :], peer=1 - rank), commit=False)
            T.commit(b)
            T.drain(b)

    with pytest.raises(ValueError, match="commit cannot span"):
        export_source(bad, backend="aiv_ub_mem_mesh")


def _test_peers(devices):
    import ml_dtypes
    import numpy as np
    from tilelang.ascend import distributed as dist

    kernel = dist.compile_mesh(all_peers)
    print(kernel.dump_plan(), flush=True)
    ctx = dist.init_mesh(devices, (4,), protocols=kernel.protocols)
    try:
        x = dist.alloc_window((128,), "bfloat16", ctx=ctx)
        y = dist.alloc_window((4, 128), "bfloat16", ctx=ctx)
        flag = dist.alloc_signal((4, 8), ctx=ctx)
        seen = dist.alloc_signal((4,), ctx=ctx)
        data = np.arange(512, dtype=np.float32).reshape(4, 128).astype(ml_dtypes.bfloat16)
        for r in range(4):
            x.copy_from(r, data[r])
            y.copy_from(r, np.zeros_like(data))
        dist.wait(dist.launch(kernel, x, y, flag, seen, ctx=ctx))
        for r in range(4):
            expected = data.copy()
            expected[r] = 0
            np.testing.assert_array_equal(y.numpy(r), expected)
            np.testing.assert_array_equal(seen.numpy(r), [17 if p != r else 0 for p in range(4)])
    finally:
        dist.finalize(ctx=ctx)
    print("PASS", flush=True)


def _device_test(func, devices):
    import numpy as np
    from tilelang.ascend import distributed as dist

    kernel = dist.compile_mesh(func)
    print(kernel.dump_plan(), flush=True)
    ctx = dist.init_mesh(devices, (2,), protocols=kernel.protocols)
    try:
        args = [
            (dist.alloc_signal(shape, ctx=ctx) if dtype == "uint64" else dist.alloc_window(shape, dtype, ctx=ctx))
            for _, shape, dtype in kernel._parameters
        ]
        for i in range(4):
            x = np.arange(512, dtype=np.float32).reshape(2, *args[0].shape) + i * 2000
            for rank in range(2):
                args[0].copy_from(rank, x[rank])
                for y in args[1:]:
                    y.copy_from(rank, np.zeros(y.shape, dtype=y.dtype))
            dist.wait(dist.launch(kernel, *args, ctx=ctx))
            for rank in range(2):
                np.testing.assert_array_equal(args[1].numpy(rank), x[1 - rank])
                if func is exchange or func is batch:
                    np.testing.assert_array_equal(args[2].numpy(rank), x[1 - rank])
                if func is hybrid:
                    np.testing.assert_array_equal(args[2].numpy(rank), x[rank])
                    np.testing.assert_array_equal(args[3].numpy(rank), [7, 0, 0, 0, 0, 0, 0, 0])
    finally:
        dist.finalize(ctx=ctx)
    print("PASS", flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "peers":
        _test_peers(list(map(int, sys.argv[2:])))
        sys.exit()
    _device_test(dict(pull=pull, exchange=exchange, hybrid=hybrid, batch=batch)[sys.argv[1]], list(map(int, sys.argv[2:])))
