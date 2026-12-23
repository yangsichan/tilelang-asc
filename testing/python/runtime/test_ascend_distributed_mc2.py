"""Exercise host MC2 bindings without loading an NPU runtime."""

import ctypes as C
import struct
from itertools import count
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T
from tilelang.ascend.distributed import _mc2_service, _mesh, _runtime, codegen
from tilelang.testing import without_kernel_cache


@T.prim_func
def gather(Z: T.Tensor((4,), "float32"), A: T.Tensor((8,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_gather(Z, A)
        T.mc2_commit(work)
        T.mc2_wait(work)


@without_kernel_cache()
def compile_gather(backend="tvm_ffi"):
    return tilelang.compile(gather, target="ascend", execution_backend=backend, pass_configs={"tl.ascend.mc2_engine": "ccu"})


@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_mc2_device_flags_and_binary_cache(monkeypatch, tmp_path, backend):
    from tilelang.ascend.kernel_cache import AscendMc2KernelCache
    from tilelang.env import env

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(env, "is_cache_enabled", lambda: True)
    cache = AscendMc2KernelCache()
    monkeypatch.setattr(cache, "_memory_cache", {})
    monkeypatch.setattr(codegen, "compile_options", lambda *_: ["-Imc2"])
    monkeypatch.setattr(codegen.bisheng, "get_bisheng_version", lambda: "test compiler")
    compile_image = Mock(return_value=bytearray(b"binary"))
    monkeypatch.setattr(codegen.bisheng, "compile_ascend", compile_image)

    for value in (1, 1, 2):
        cache._memory_cache.clear()  # Force the adapter to look up the AIBIN.
        tilelang.compile(
            gather,
            target="ascend",
            execution_backend=backend,
            pass_configs={"tl.ascend.mc2_engine": "ccu", "tl.device_compile_flags": ["-DA -DB"]},
            compile_flags=f"-DVALUE={value}",
        )
    assert [call.kwargs["options"][1:] for call in compile_image.call_args_list] == [
        ["-Imc2", "-DA", "-DB", "-DVALUE=1"],
        ["-Imc2", "-DA", "-DB", "-DVALUE=2"],
    ]


def tensor(size, ptr):
    return SimpleNamespace(
        shape=(size,),
        device=SimpleNamespace(type="npu", index=2),
        dtype="float32",
        data_ptr=lambda: ptr,
        is_contiguous=lambda: True,
        element_size=lambda: 4,
    )


@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_mc2_borrowed_group(monkeypatch, backend):
    group = Mock()
    group.size.return_value, group.rank.return_value = 2, 1
    session = group.bind_tilelang_mc2.return_value
    session.device = 2
    monkeypatch.setattr(codegen, "compile_device", Mock(return_value=b"binary"))
    ctx = dist.init(mc2=dist.Mc2Config(engine="ccu", group=group))
    x, y = tensor(4, 1024), tensor(8, 2048)
    try:
        kernel = compile_gather(backend)
        host_source = kernel.get_host_source()
        assert host_source == str(kernel.artifact.host_mod)
        assert "tl_dist_record" in host_source
        group.bind_tilelang_mc2.assert_called_once_with(engine="ccu")
        session.validate.assert_not_called()
        with pytest.raises(ValueError, match="disjoint"):
            kernel(x, tensor(8, 1024), ctx=ctx)
        work = kernel(x, y, ctx=ctx)
        session.validate.assert_called_once_with(kernel.artifact.communication)
        session.launch.assert_called_once_with(kernel.artifact.communication, b"binary", (y, x), sequence=0)
        dist.wait(work)
        dist.wait(work)
        session.launch.return_value.wait.assert_called_once()
        kernel(x, y, ctx=ctx)
    finally:
        dist.finalize(ctx=ctx)
    assert session.launch.return_value.wait.call_count == 2
    session.close.assert_called_once()
    group.destroy.assert_not_called()
    with pytest.raises(RuntimeError, match="closed"):
        kernel(x, y, ctx=ctx)


def test_mc2_rebind(monkeypatch):
    compile_device = Mock(return_value=b"binary")
    monkeypatch.setattr(codegen, "compile_device", compile_device)

    def init(size=2, engine="ccu"):
        group = Mock()
        group.size.return_value, group.rank.return_value = size, 0
        group.bind_tilelang_mc2.return_value.device = 2
        return dist.init(mc2=dist.Mc2Config(engine=engine, group=group))

    kernel = compile_gather()
    x, y = tensor(4, 1024), tensor(8, 2048)
    for _ in range(2):
        ctx = init()
        try:
            for _ in range(2):
                dist.wait(kernel(x, y, ctx=ctx))
            ctx.session.validate.assert_called_once_with(kernel.artifact.communication)
            ctx.session.launch.assert_called_with(kernel.artifact.communication, b"binary", (y, x), sequence=1)
        finally:
            dist.finalize(ctx=ctx)
    compile_device.assert_called_once()

    for ctx_args, error in (({"size": 4}, "group size"), ({"engine": "aicpu_ts"}, "engine")):
        ctx = init(**ctx_args)
        try:
            with pytest.raises(ValueError, match=error):
                kernel(x, y, ctx=ctx)
            ctx.session.launch.assert_not_called()
        finally:
            dist.finalize(ctx=ctx)


def test_mc2_requires_engine_and_binding():
    with pytest.raises(ValueError, match="engine"):
        dist.Mc2Config(engine="ub_ctp", group=object())
    with pytest.raises(NotImplementedError, match="adapter"):
        dist.init(mc2=dist.Mc2Config(engine="ccu", group=object()))


@T.prim_func
def exchange(x: T.Tensor((16,), "float32"), y: T.Tensor((16,), "float32"), tables: T.Tensor((8,), "uint64")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_to_all_varlen(
            x, y, send_counts=tables[:2], send_displs=tables[2:4], recv_counts=tables[4:6], recv_displs=tables[6:], commit=True
        )
        T.mc2_wait(work)


@T.prim_func
def write(x: T.Tensor((16,), "float32"), tables: T.Tensor((8,), "uint64")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_to_all_v_write(
            x, send_offsets=tables[:2], send_sizes=tables[2:4], remote_win_offset=rank * 16, local_data_size=16, commit=True
        )
        T.mc2_wait(work)


def _mock_mc2_binary(native):
    """Emulate the ACL binary operations used by the mesh and bound-rank MC2 paths."""
    native.load = lambda blob, size, config, out: native.alloc(out, size, None)
    native.function = lambda binary, name, out: setattr(out._obj, "value", binary.value + 1)
    native.unload = native.free
    native.submit = Mock()


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
@without_kernel_cache()
def test_mc2_mesh_tables_and_workspace(monkeypatch, engine):
    from testing.python.runtime.test_ascend_distributed_mesh_host import Fake

    native, api = Fake(), Mock()
    workers, images, starts, commands = {}, {}, [], {}
    groups, addresses = count(11, 10), count(0x10000, 4096)

    def group(mode):
        assert mode == (6 if engine == "ccu" else 2)
        base = next(groups)

        def init(size, rank, out):
            out._obj.value = base + rank
            workers[base + rank] = current_thread()

        return init

    def copy(dst, capacity, src, size, mode):
        if mode == _mesh._DEVICE_TO_HOST:
            base = src & ~4095
            C.memmove(dst, images[base][src - base :], size)
        else:
            images[dst.value if isinstance(dst, C.c_void_p) else dst] = C.string_at(src, size)

    def prepare(comm, stream, image, out):
        assert current_thread() is workers[comm]
        assert struct.unpack_from("<III", image) == (100, 1, 64)
        commands.setdefault(comm, []).append(struct.unpack_from("<I", image, 64 + 272)[0])
        out._obj.value = comm + 300

    def start(handle, context, *ccu):
        comm = handle if ccu else context - 300
        assert current_thread() is workers[comm]
        if ccu:
            streams, capacity = ccu
            assert capacity == 8 and streams[0] in (None, 500 + comm)
            streams[0] = 500 + comm
        starts.append(comm)

    api.alloc_resource.side_effect = prepare
    api.ccu_launch.side_effect = api.server_launch.side_effect = start
    api.thread_res_get_info.side_effect = lambda comm, *args: setattr(args[-1]._obj, "value", 400 + comm)
    native.configured_group, native.copy = group, copy
    native.alloc = lambda out, *_: setattr(out._obj, "value", next(addresses))
    _mock_mc2_binary(native)
    native.rank = lambda comm, out: setattr(out._obj, "value", comm % 10 - 1)
    native.windows = Mock(wraps=native.windows)
    native.sync = Mock(wraps=native.sync)
    monkeypatch.setattr(_mesh, "_Native", lambda _: native)
    monkeypatch.setattr(_mc2_service, "_Engine", lambda *_: api)
    monkeypatch.setattr(codegen, "compile_device", Mock(return_value=b"binary"))

    def compile_kernel(func):
        return tilelang.compile(func, target="ascend", pass_configs={"tl.ascend.mc2_engine": engine})

    mesh = dist.init_mesh([2, 0], (2,), config=dist.InitConfig(protocols=("ub_mem",), mc2_engine=engine))
    try:
        x = dist.alloc_local((16,), "float32", mesh=mesh)
        y = dist.alloc_local((16,), "float32", mesh=mesh)
        tables = dist.alloc_local((8,), "uint64", mesh=mesh)
        k = compile_kernel(exchange)
        tables.copy_from(0, np.array([3, 7, 0, 3, 3, 5, 0, 3], np.uint64))
        row = np.array([5, 2, 0, 5, 7, 2, 0, 7], np.uint64)
        for index, value, error in [(4, 6, "count mismatch"), (7, 6, "Overlapping"), (7, 15, "exceeds")]:
            invalid = row.copy()
            invalid[index] = value
            tables.copy_from(1, invalid)
            with pytest.raises(ValueError, match=error):
                k(x, y, tables, ctx=mesh)
        api.alloc_resource.assert_not_called()
        tables.copy_from(1, row)
        dist.wait(k(x, y, tables, ctx=mesh))
        windows = {c.args[0] for c in native.windows.call_args_list}
        assert len(set(starts)) == 2 and windows.isdisjoint(starts)  # Ordinary collectives use HCCL scratch.
        assert len(set(workers.values())) == 2
        # A tiling cache hit after a different operation must reselect its tasks.
        src = dist.alloc_local((4,), "float32", mesh=mesh)
        dst = dist.alloc_local((8,), "float32", mesh=mesh)
        gather_kernel = compile_kernel(gather)
        dist.wait(gather_kernel(src, dst, ctx=mesh))
        dist.wait(k(x, y, tables, ctx=mesh))
        assert all(commands[comm] == [8, 6, 8] for comm in starts)
        if engine == "ccu":
            dist.alloc_window((8,), "float32", mesh=mesh)
            window_write = compile_kernel(write)
            # Self sizes are ignored in favor of local_data_size.
            tables.copy_from(1, np.array([0, 16, 16, 999, 0, 0, 0, 0], np.uint64))
            tables.copy_from(0, np.array([0, 16, 999, 17, 0, 0, 0, 0], np.uint64))
            with pytest.raises(ValueError, match="Overlapping"):
                window_write(x, tables, ctx=mesh)
            tables.copy_from(0, np.array([0, 16, 999, 16, 0, 0, 0, 0], np.uint64))
            dist.wait(window_write(x, tables, ctx=mesh))
            assert set(starts[-2:]) == windows
    finally:
        dist.finalize(mesh=mesh)
    assert native.submit.call_count == len(starts)
    assert all(call.args[5] == len(call.args[4]) * C.sizeof(C.c_void_p) for call in native.submit.call_args_list)
    assert {c.args[0] for c in native.sync.call_args_list} >= {(500 if engine == "ccu" else 400) + comm for comm in starts}
    assert sum(c[0] == "destroy" for c in native.calls) == (6 if engine == "ccu" else 2)
    assert {c[-1] for c in native.calls if c[0] == "comm_destroy"} == windows | set(starts)


@without_kernel_cache()
def test_mc2_rank_scalar_abi_and_inflight_records(monkeypatch):
    from testing.python.runtime.test_ascend_distributed_rank_host import Native, Tensor, group

    @T.prim_func
    def reduce(Z: T.Tensor((8,), "float32"), A: T.Tensor((8,), "float32"), n: T.int32):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_reduce(Z, A, op="sum", count=n, commit=True)
            T.mc2_wait(work)

    native, g = Native(), group()
    _mock_mc2_binary(native)
    native.write_record, native.copy = Mock(), Mock()
    monkeypatch.setattr(_runtime, "_Native", lambda _: native)
    monkeypatch.setattr(codegen, "compile_device", Mock(return_value=b"binary"))
    g.bind_tilelang_mc2 = Mock()
    session = g.bind_tilelang_mc2.return_value
    session.device, session.prepare.return_value = 5, (111, 222)
    k = tilelang.compile(reduce, target="ascend", pass_configs={"tl.ascend.mc2_engine": "ccu"})
    ctx = dist.bind(group=g, mesh_shape=(2,))
    try:
        x, y = Tensor(1024), Tensor(2048)
        first, second = (k(x, y, n, ctx=ctx, stream=42) for n in (8, 4))
        session.prepare.assert_called_with(k.artifact.communication, (y, x, 4), sequence=1, stream=42)
        record = second._record
        assert bytes(native.submit.call_args.args[4]) == struct.pack("@PPiP", 2048, 1024, 4, record)
        flag = record + 152 + native.record_size(2)
        assert tuple(native.copy.call_args.args[2]) == (111, 222, 2048, 1024, 4, *([0] * 13), flag)
        assert native.copy.call_args_list[-2].args[:2] == (flag, 24)
        dist.wait(first)
        assert first._record not in native.live and record in native.live
    finally:
        dist.finalize(ctx=ctx)
    assert not native.live
    session.close.assert_called_once()
