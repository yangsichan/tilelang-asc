"""Two-rank MC2 kernels. Run this file to compile without initializing devices."""

import argparse

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

N = 64  # FP32 elements per fixed-size shard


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
        # CCU only. Each sender owns one 256-byte slot in each receive window.
        # Use offsets [0, 256] and sizes [256, 256]. The self size comes from local_data_size.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=["all", *CASES], default="all")
    parser.add_argument("--engine", choices=list(_JIT_BY_ENGINE), default="ccu")
    args = parser.parse_args()
    if args.engine == "aicpu_ts" and args.case == "all_to_all_v_write":
        parser.error("all_to_all_v_write requires --engine ccu")
    for name, func in CASES.items():
        if args.case not in ("all", name):
            continue
        if args.engine == "aicpu_ts" and name == "all_to_all_v_write":
            print(f"Skipping {name} (CCU only)")
            continue
        kernel = _JIT_BY_ENGINE[args.engine](func)
        binary = kernel.adapter.kernel.binary
        print(f"Compiled {name} on {args.engine} ({len(binary)} bytes)", flush=True)


if __name__ == "__main__":
    main()
