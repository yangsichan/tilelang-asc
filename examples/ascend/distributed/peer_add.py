"""Pull a peer row into UB and add it to the local row on each rank."""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

ROWS, WIDTH = 4, 64  # One block per row and one FP32 SIMD vector per block.


@T.prim_func
def pull_add(X: T.Tensor((ROWS, WIDTH), "float32"), Y: T.Tensor((ROWS, WIDTH), "float32")):
    with T.Kernel(ROWS, mesh=(2,)) as (rank, row):
        local = T.alloc_shared((WIDTH,), "float32")
        remote = T.alloc_shared((WIDTH,), "float32")
        total = T.alloc_shared((WIDTH,), "float32")

        T.copy(X[row, :], local)
        T.copy(T.remote(X[row, :], peer=1 - rank), remote)
        # The local and remote loads both run on MTE2.
        T.ascend_set_flag("MTE2_V", 0)
        T.ascend_wait_flag("MTE2_V", 0)
        with T.SimdVF():
            value = T.simd.vadd(T.simd.vld(local[0]), T.simd.vld(remote[0]))
            T.simd.vsts(total[0], value)
        T.ascend_set_flag("V_MTE3", 0)
        T.ascend_wait_flag("V_MTE3", 0)
        T.copy(total, Y[row, :])


def check(ctx, kernel):
    inputs = np.random.default_rng(0).standard_normal((2, ROWS, WIDTH), dtype=np.float32)
    x = dist.alloc_window((ROWS, WIDTH), "float32", ctx=ctx)
    y = dist.alloc_local((ROWS, WIDTH), "float32", mesh=ctx)
    for rank in range(2):
        x.copy_from(rank, inputs[rank])

    dist.wait(kernel(x, y, ctx=ctx))
    for rank in range(2):
        np.testing.assert_allclose(y.numpy(rank), inputs[0] + inputs[1], rtol=1e-6, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    kernel = tilelang.compile(pull_add, target="ascend")
    plan = kernel.artifact.communication
    print(f"{plan.symbol}  protocols={plan.protocols}  lanes={plan.lanes}  tasks={plan.plan}")
    if args.devices is None:
        return

    config = dist.InitConfig(protocols=plan.protocols, lanes=plan.lanes)
    ctx = dist.init_mesh(args.devices, plan.mesh_shape, config=config)
    try:
        check(ctx, kernel)
        print("Both ranks match NumPy")
    finally:
        dist.finalize(ctx=ctx)


if __name__ == "__main__":
    main()
