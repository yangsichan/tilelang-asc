"""Two-rank MC2 kernels. Compile offline or check and time both ranks on a local mesh."""

import argparse
import os
from time import perf_counter_ns

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

N = int(os.getenv("MC2_COUNT", "64"))  # FP32 elements per fixed-size shard
if N < 1:
    raise ValueError("MC2_COUNT must be positive")


@T.prim_func
def all_gather(x: T.Tensor((2, N), "float32"), y: T.Tensor((2, 2, N), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        # One handle, two rounds. Output axes are [source rank, round, element].
        work = T.mc2_all_gather(x, y, repeat=2)
        T.mc2_commit(work)
        T.mc2_wait(work)  # y[:, 0, :] is ready
        T.mc2_commit(work)
        T.mc2_wait(work)  # y[:, 1, :] is ready


@T.prim_func
def all_reduce(x: T.Tensor((N,), "float32"), y: T.Tensor((N,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        # Both ranks receive the complete sum.
        work = T.mc2_all_reduce(x, y, op="sum")
        T.mc2_commit(work)
        T.mc2_wait(work)


@T.prim_func
def reduce_scatter(x: T.Tensor((2, N), "float32"), y: T.Tensor((N,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        # Rank r receives only row r of the sum.
        work = T.mc2_reduce_scatter(x, y, op="sum")
        T.mc2_commit(work)
        T.mc2_wait(work)


@T.prim_func
def all_to_all(x: T.Tensor((2, N), "float32"), y: T.Tensor((2, N), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        # Send x[dst] to rank dst. Receive y[src] from rank src.
        work = T.mc2_all_to_all(x, y, count=N)
        T.mc2_commit(work)
        T.mc2_wait(work)


@T.prim_func
def all_to_all_varlen(
    x: T.Tensor((2 * N,), "float32"),
    y: T.Tensor((2 * N,), "float32"),
    send_counts: T.Tensor((2,), "uint64"),
    send_displs: T.Tensor((2,), "uint64"),
    recv_counts: T.Tensor((2,), "uint64"),
    recv_displs: T.Tensor((2,), "uint64"),
):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        # Each count and displacement is in elements, indexed by peer rank.
        work = T.mc2_all_to_all_varlen(
            x,
            y,
            send_counts=send_counts,
            send_displs=send_displs,
            recv_counts=recv_counts,
            recv_displs=recv_displs,
        )
        T.mc2_commit(work)
        T.mc2_wait(work)


@T.prim_func
def all_to_all_v_write(
    x: T.Tensor((2, N), "float32"),
    send_offsets: T.Tensor((2,), "uint64"),
    send_sizes: T.Tensor((2,), "uint64"),
):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        # CCU only. Each sender owns one N * 4 byte slot in each receive window.
        # The self size comes from local_data_size.
        work = T.mc2_all_to_all_v_write(
            x,
            send_offsets=send_offsets,
            send_sizes=send_sizes,
            remote_win_offset=rank * N * 4,
            local_data_size=N * 4,
        )
        T.mc2_commit(work)
        T.mc2_wait(work)


CASES = {
    "all_gather": all_gather,
    "all_reduce": all_reduce,
    "reduce_scatter": reduce_scatter,
    "all_to_all": all_to_all,
    "all_to_all_varlen": all_to_all_varlen,
    "all_to_all_v_write": all_to_all_v_write,
}


def _jit_for_engine(engine):
    @tilelang.jit(target="ascend", execution_backend="distributed", pass_configs={"tl.ascend.mc2_engine": engine})
    def collective(func):
        return func

    return collective


_JIT_BY_ENGINE = {engine: _jit_for_engine(engine) for engine in ("ccu", "aicpu_ts")}


def run(group, name, *tensors, engine="ccu"):
    """Call on both ranks using the framework's MC2 adapter and local NPU tensors."""
    func = CASES[name]
    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = _JIT_BY_ENGINE[engine](func)
        request = dist.launch(kernel, *tensors, ctx=ctx)
        dist.wait(request)
    finally:
        dist.finalize(ctx=ctx)


def inputs_and_reference(name):
    """Axis zero always indexes the local rank, including in the expected output."""
    x = np.arange(1, 4 * N + 1, dtype=np.float32).reshape(2, 2, N)
    if name == "all_gather":
        return x, (), np.stack((x, x))
    if name == "all_reduce":
        x = x[:, 0]
        return x, (), np.stack((x.sum(axis=0),) * 2)
    if name == "reduce_scatter":
        return x, (), x.sum(axis=0)
    if name == "all_to_all":
        return x, (), x.swapaxes(0, 1)
    if name == "all_to_all_varlen":
        # Keep one quarter locally and exchange the remaining three quarters.
        x = x.reshape(2, 2 * N)
        small, large = N // 2, 2 * N - N // 2
        counts = np.array([[small, large], [large, small]], dtype=np.uint64)
        displs = np.array([[0, small], [0, large]], dtype=np.uint64)
        y0 = np.concatenate((x[0, :small], x[1, :large]))
        y1 = np.concatenate((x[0, small:], x[1, large:]))
        return x, (counts, displs, counts, displs), np.stack((y0, y1))
    if name == "all_to_all_v_write":
        # These offsets and sizes are in bytes. Each sender owns one row.
        row_bytes = N * x.itemsize
        offsets = np.array([[0, row_bytes]] * 2, dtype=np.uint64)
        sizes = np.full((2, 2), row_bytes, dtype=np.uint64)
        return x, (offsets, sizes), x.swapaxes(0, 1)
    raise ValueError(f"Unknown collective {name}")


def check(mesh, name, kernel, *, warmup=0, iterations=0):
    def upload(values):
        buf = dist.alloc_local(values.shape[1:], values.dtype, mesh=mesh)
        for rank in range(2):
            buf.copy_from(rank, values[rank])
        return buf

    x, tables, expected = inputs_and_reference(name)
    window_write = name == "all_to_all_v_write"
    if window_write:
        # HCCL writes directly to the fixed byte offsets in the kernel.
        output = dist.alloc_window(expected.shape[1:], expected.dtype, mesh=mesh)
        if output._offset != 0:
            dist.close(output)
            raise ValueError("The AllToAllVWrite example requires a free mesh window at byte offset zero")
    else:
        output = dist.alloc_local(expected.shape[1:], expected.dtype, mesh=mesh)
    args = [upload(x)]
    if not window_write:
        args.append(output)
    for rank in range(2):
        output.copy_from(rank, np.full(output.shape, np.nan, dtype=np.float32))
    args.extend(upload(table) for table in tables)

    def launch():
        dist.wait(dist.launch(kernel, *args, mesh=mesh))

    launch()
    for rank in range(2):
        np.testing.assert_array_equal(output.numpy(rank), expected[rank], err_msg=f"{name}, rank {rank}")
    if iterations:
        for _ in range(warmup):
            launch()
        samples = []
        for _ in range(iterations):
            start = perf_counter_ns()
            launch()
            samples.append(perf_counter_ns() - start)
        print(f"{name}  count={N}  launches={iterations}  median_launch_wait_us={np.median(samples) / 1000:.2f}", flush=True)
    else:
        print(f"{name} passed on both ranks", flush=True)
    for buf in {output, *args}:
        dist.close(buf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=["all", *CASES], default="all")
    parser.add_argument("--engine", choices=list(_JIT_BY_ENGINE), default="ccu")
    parser.add_argument("--devices", type=int, nargs=2, metavar=("RANK0", "RANK1"), help="Check and time on two idle NPUs")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20, help="Timed launches per case, zero for correctness only")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 0:
        parser.error("warmup and iterations must be nonnegative")
    if args.engine == "aicpu_ts" and args.case == "all_to_all_v_write":
        parser.error("all_to_all_v_write requires --engine ccu")
    cases = CASES if args.case == "all" else {args.case: CASES[args.case]}
    kernels = {
        name: _JIT_BY_ENGINE[args.engine](func) for name, func in cases.items() if args.engine == "ccu" or name != "all_to_all_v_write"
    }
    if not args.devices:
        for name, kernel in kernels.items():
            print(f"Compiled {name} on {args.engine} ({len(kernel.adapter.kernel.binary)} bytes)", flush=True)
        return

    config = dist.InitConfig(protocols=("ub_mem",), mc2_engine=args.engine)
    mesh = dist.init_mesh(args.devices, (2,), config=config)
    try:
        for name, kernel in kernels.items():
            check(mesh, name, kernel, warmup=args.warmup, iterations=args.iterations)
    finally:
        dist.finalize(mesh=mesh)


if __name__ == "__main__":
    main()
