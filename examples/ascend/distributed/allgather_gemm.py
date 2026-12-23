"""Gather token rows and apply a rank-local projection in one Ascend kernel.

Compile with python allgather_gemm.py. Add --devices 0 1 to check both ranks.
"""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

ENGINE = "ccu"
RANKS, ROWS, K, N = 2, 16, 64, 64
M = RANKS * ROWS


@tilelang.jit(target="ascend", pass_configs={"tl.ascend.mc2_engine": ENGINE})
def allgather_gemm():
    @T.prim_func
    def project(
        X: T.Tensor((ROWS, K), "float32"),
        W: T.Tensor((N, K), "float32"),
        Gathered: T.Tensor((M, K), "float32"),
        Y: T.Tensor((M, N), "float32"),
    ):
        with T.MixedKernel(1, sids=1, mesh=(RANKS,)) as (rank, bx, sid):
            with T.Vector(1):
                work = T.mc2_all_gather(X, Gathered)
                T.mc2_commit(work)
                T.mc2_wait(work)
                # Hand the completed GM buffer to this block's Cube core.
                T.ascend_cross_core_set_flag(4, "PIPE_S", 2)

            with T.Cube():
                x = T.alloc_l1((M, K), "float32")
                w = T.alloc_l1((N, K), "float32")
                acc = T.alloc_l0c((M, N), "float32")
                T.set_hf32_mode(None)

                # The weight load is independent. Only the token load needs the flag.
                T.copy(W, w)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 2)
                T.copy(Gathered, x)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(acc, Y)
                T.ascend_pipe_barrier("PIPE_ALL")

    return project


def check(mesh, kernel):
    rng = np.random.default_rng(0)
    inputs = rng.standard_normal((RANKS, ROWS, K), dtype=np.float32)
    weights = rng.standard_normal((RANKS, N, K), dtype=np.float32)
    x = dist.alloc_local((ROWS, K), "float32", mesh=mesh)
    w = dist.alloc_local((N, K), "float32", mesh=mesh)
    gathered = dist.alloc_local((M, K), "float32", mesh=mesh)
    y = dist.alloc_local((M, N), "float32", mesh=mesh)
    for rank in range(RANKS):
        x.copy_from(rank, inputs[rank])
        w.copy_from(rank, weights[rank])

    dist.wait(kernel(x, w, gathered, y, ctx=mesh))
    # Both ranks gather the same rows, but each owns a different weight shard.
    rows = np.concatenate(inputs, axis=0)
    for rank in range(RANKS):
        np.testing.assert_array_equal(gathered.numpy(rank), rows)
        np.testing.assert_allclose(y.numpy(rank), rows @ weights[rank].T, rtol=1e-4, atol=2e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=RANKS, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    kernel = allgather_gemm()
    plan = kernel.artifact.communication
    print(f"{plan.symbol}  engine={ENGINE}  mesh={plan.mesh_shape}  tasks={plan.plan}")
    if args.devices is None:
        return

    config = dist.InitConfig(protocols=("ub_mem",), mc2_engine=ENGINE)
    mesh = dist.init_mesh(args.devices, plan.mesh_shape, config=config)
    try:
        check(mesh, kernel)
        print("AllGather and GEMM match NumPy on both ranks.")
    finally:
        dist.finalize(mesh=mesh)


if __name__ == "__main__":
    main()
