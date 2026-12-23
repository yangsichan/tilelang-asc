"""Apply two weight shards to each rank's input. Pull activations and push results."""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

M, K, N = 32, 64, 64


@T.prim_func
def sharded_linear(
    X: T.Tensor((M, K), "float32"),
    W: T.Tensor((N, K), "float32"),
    PeerX: T.Tensor((M, K), "float32"),
    Send: T.Tensor((M, N), "float32"),
    Y: T.Tensor((2 * M, N), "float32"),
    Ready: T.Tensor((1,), "uint64"),
):
    with T.MixedKernel(1, sids=1, mesh=(2,)) as (rank, bx, sid):
        with T.Cube():
            x = T.alloc_l1((M, K), "float32")
            w = T.alloc_l1((N, K), "float32")
            acc = T.alloc_l0c((M, N), "float32")
            T.set_hf32_mode(None)

            # Compute our own block while the vector core fetches the other input.
            T.copy(W, w)
            T.copy(X, x)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(acc, Y[rank * M, 0])
            T.ascend_pipe_barrier("PIPE_ALL")

            # Flag 2 transfers ownership of PeerX from the vector core.
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 2)
            T.copy(PeerX, x)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(acc, Send)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 3)

        with T.Vector(1):
            peer = 1 - rank
            tile = T.alloc_shared((M, K), "float32")
            ch = T.channel(peer, protocol="ub_ctp")

            # UB_MEM takes the peer tile into UB. The cube reads it via local GM.
            T.copy(T.remote(X[:, :], peer=peer), tile)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(tile, PeerX)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)

            # Flag 3 makes the second GEMM result available to the sender.
            T.ascend_cross_core_wait_flag(4, "PIPE_S", 3)
            T.write(
                ch,
                Send[:, :],
                T.remote(Y[rank * M : rank * M + M, :], peer=peer),
                notify=(T.remote(Ready[0], peer=peer), 1),
            )
            T.drain(ch)  # The outbound write has completed.
            T.wait_until(Ready[0], 1, cond="eq", scope="window")  # The inbound block is ready.


def check(ctx, kernel):
    rng = np.random.default_rng(2)
    inputs = rng.standard_normal((2, M, K), dtype=np.float32)
    weights = rng.standard_normal((2, N, K), dtype=np.float32)
    x = dist.alloc_window((M, K), "float32", ctx=ctx)
    w = dist.alloc_local((N, K), "float32", mesh=ctx)
    peer_x = dist.alloc_local((M, K), "float32", mesh=ctx)
    send = dist.alloc_window((M, N), "float32", ctx=ctx)
    y = dist.alloc_window((2 * M, N), "float32", ctx=ctx)
    ready = dist.alloc_window((1,), ctx=ctx, signal=True)  # A fresh, zeroed slot for this single launch.
    for rank in range(2):
        x.copy_from(rank, inputs[rank])
        w.copy_from(rank, weights[rank])

    dist.wait(kernel(x, w, peer_x, send, y, ready, ctx=ctx))
    for rank in range(2):
        # The first M rows use W[0]. The last M rows use W[1].
        expected = np.vstack([inputs[rank] @ shard.T for shard in weights])
        np.testing.assert_allclose(y.numpy(rank), expected, rtol=1e-4, atol=2e-5)
        np.testing.assert_array_equal(ready.numpy(rank), [1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    if args.devices is None:
        plan = tilelang.lower(sharded_linear, target="ascend").communication
        print(f"{plan.symbol}  protocols={plan.protocols}  lanes={plan.lanes}  tasks={plan.plan}")
        return

    kernel = tilelang.compile(sharded_linear, target="ascend")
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
