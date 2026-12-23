"""Read two nonadjacent rows with one commit and reduce the local shard."""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

WIDTH = 64


@T.prim_func
def reduce_scatter(
    X: T.Tensor((4, WIDTH), "float32"),
    Inbox: T.Tensor((2, WIDTH), "float32"),
    Y: T.Tensor((2, WIDTH), "float32"),
):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        local = T.alloc_shared((2, WIDTH), "float32")
        received = T.alloc_shared((2, WIDTH), "float32")
        total = T.alloc_shared((2, WIDTH), "float32")
        peer = 1 - rank
        ch = T.channel(peer, protocol="ub_ctp")

        # Start both local MTE2 loads before submitting the peer reads.
        T.copy(X[rank, :], local[0, :])
        T.copy(X[rank + 2, :], local[1, :])

        # Rank 0 reduces rows 0 and 2. Rank 1 reduces rows 1 and 3.
        T.read(ch, T.remote(X[rank, :], peer=peer), Inbox[0, :], commit=False)
        T.read(ch, T.remote(X[rank + 2, :], peer=peer), Inbox[1, :], commit=False)
        T.commit(ch)
        T.drain(ch)
        T.copy(Inbox, received)

        T.ascend_set_flag("MTE2_V", 0)
        T.ascend_wait_flag("MTE2_V", 0)
        with T.SimdVF():
            for i in T.serial(2):
                value = T.simd.vadd(T.simd.vld(local[i, 0]), T.simd.vld(received[i, 0]))
                T.simd.vsts(total[i, 0], value)
        T.ascend_set_flag("V_MTE3", 0)
        T.ascend_wait_flag("V_MTE3", 0)
        T.copy(total, Y)


def check(ctx, kernel):
    inputs = np.random.default_rng(1).standard_normal((2, 4, WIDTH), dtype=np.float32)
    x = dist.alloc_window((4, WIDTH), "float32", ctx=ctx)
    # Both ends of a CommRW read must be registered, including the local destination.
    inbox = dist.alloc_window((2, WIDTH), "float32", ctx=ctx)
    y = dist.alloc_local((2, WIDTH), "float32", mesh=ctx)
    for rank in range(2):
        x.copy_from(rank, inputs[rank])

    dist.wait(kernel(x, inbox, y, ctx=ctx))
    summed = inputs[0] + inputs[1]
    for rank in range(2):
        np.testing.assert_allclose(y.numpy(rank), summed[rank::2], rtol=1e-6, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    if args.devices is None:
        plan = tilelang.lower(reduce_scatter, target="ascend").communication
        print(f"{plan.symbol}  protocols={plan.protocols}  lanes={plan.lanes}  tasks={plan.plan}")
        return

    kernel = tilelang.compile(reduce_scatter, target="ascend")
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
