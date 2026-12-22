"""Exchange 32 independent rows with one exclusive CommRW lane per block."""

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

BLOCKS, WIDTH = 32, 128


@tilelang.jit(target="ascend", execution_backend="distributed")
def ub_ctp_lanes():
    @T.prim_func
    def exchange_rows(
        X: T.Tensor((BLOCKS, WIDTH), "float32"),
        Y: T.Tensor((BLOCKS, WIDTH), "float32"),
        Ready: T.Tensor((BLOCKS, 8), "uint64"),
    ):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp", lane=bx)
            T.write(ch, X[bx, :], T.remote(Y[bx, :], peer=p), notify=(T.remote(Ready[bx, 0], peer=p), 1))
            T.drain(ch)
            # Each block observes its own incoming row and owns a full signal cache line.
            T.wait_until(Ready[bx, 0], 1, cond="eq", scope="window")

    return exchange_rows


# Keep the PrimFunc available to callers that inspect the generated code.
exchange_rows = ub_ctp_lanes.get_tir()


def check(ctx, kernel):
    inputs = np.arange(2 * BLOCKS * WIDTH, dtype=np.float32).reshape(2, BLOCKS, WIDTH)
    x = dist.alloc_window((BLOCKS, WIDTH), "float32", ctx=ctx)
    y = dist.alloc_window((BLOCKS, WIDTH), "float32", ctx=ctx)
    ready = dist.alloc_window((BLOCKS, 8), ctx=ctx, signal=True)
    for rank in range(2):
        x.copy_from(rank, inputs[rank])
    dist.wait(dist.launch(kernel, x, y, ready, ctx=ctx))
    for rank in range(2):
        np.testing.assert_array_equal(y.numpy(rank), inputs[1 - rank])
        np.testing.assert_array_equal(ready.numpy(rank)[:, 0], np.ones(BLOCKS, dtype=np.uint64))


if __name__ == "__main__":
    from _mesh_example import run_example

    run_example(ub_ctp_lanes, check)
