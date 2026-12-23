"""Exchange 32 independent rows with one exclusive CommRW lane per block."""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

BLOCKS, WIDTH = 32, 128


@T.prim_func
def exchange_rows(
    X: T.Tensor((BLOCKS, WIDTH), "float32"),
    Y: T.Tensor((BLOCKS, WIDTH), "float32"),
    Ready: T.Tensor((BLOCKS, 8), "uint64"),
    Step: T.Tensor((8,), "uint64"),
):
    with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
        p = (rank + 1) % T.world_size()
        epoch = T.atomic_load(Step[0], memory_order="relaxed", scope="window")
        ch = T.channel(p, protocol="ub_ctp", lane=bx)
        T.write(ch, X[bx, :], T.remote(Y[bx, :], peer=p), notify=(T.remote(Ready[bx, 0], peer=p), epoch))
        T.drain(ch)
        # Each block observes its own incoming row and owns a full signal cache line.
        T.wait_until(Ready[bx, 0], epoch, cond="eq", scope="window")


def check(ctx, kernel):
    inputs = np.arange(2 * BLOCKS * WIDTH, dtype=np.float32).reshape(2, BLOCKS, WIDTH)
    x = dist.alloc_window((BLOCKS, WIDTH), "float32", ctx=ctx)
    y = dist.alloc_window((BLOCKS, WIDTH), "float32", ctx=ctx)
    ready = dist.alloc_window((BLOCKS, 8), ctx=ctx, signal=True)
    step = dist.alloc_window((8,), ctx=ctx, signal=True)
    # Reuse Ready without clearing it. Only the current round can unblock a receiver.
    for epoch in (1, 2):
        rows = inputs * epoch
        for rank in range(2):
            x.copy_from(rank, rows[rank])
            step.copy_from(rank, np.full(8, epoch, dtype=np.uint64))
        dist.wait(kernel(x, y, ready, step, ctx=ctx))
        for rank in range(2):
            np.testing.assert_array_equal(y.numpy(rank), rows[1 - rank])
            np.testing.assert_array_equal(ready.numpy(rank)[:, 0], epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    if args.devices is None:
        plan = tilelang.lower(exchange_rows, target="ascend").communication
        print(f"{plan.symbol}  protocols={plan.protocols}  lanes={plan.lanes}  tasks={plan.plan}")
        return

    kernel = tilelang.compile(exchange_rows, target="ascend")
    plan = kernel.artifact.communication
    config = dist.InitConfig(protocols=plan.protocols, lanes=plan.lanes)
    ctx = dist.init_mesh(args.devices, plan.mesh_shape, config=config)
    try:
        check(ctx, kernel)
        print("Both ranks match NumPy")
    finally:
        dist.finalize(ctx=ctx)


if __name__ == "__main__":
    main()
