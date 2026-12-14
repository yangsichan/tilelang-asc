"""Compile, launch and validate a two- or four-card AllGather + GEMM from Python."""

import argparse
import time

import numpy as np

from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

from ag_gemm_mesh import K, M, N, make_ag_gemm_mesh


def make_peer_copy(ranks):
    @T.prim_func
    def peer_copy(A: T.Tensor((32, 8), "int32"), Out: T.Tensor((32, 8), "int32")):
        with T.Kernel(32, mesh=(ranks,)) as (rank, block):
            peer = (rank + 1) % ranks
            remote = T.remote(A[block : block + 1, :], peer=peer)
            T.wait(T.get(remote, Out[block : block + 1, :]))

    return peer_copy


def check_link(mesh, kernel):
    ranks = len(mesh.devices)
    src = dist.alloc_window((32, 8), "int32", mesh=mesh)
    dst = dist.alloc_local((32, 8), "int32", mesh=mesh)
    inputs = [np.arange(256, dtype=np.int32).reshape(32, 8) + r * 10000 for r in range(ranks)]
    for rank, data in enumerate(inputs):
        src.copy_from(rank, data)
        dst.copy_from(rank, np.full((32, 8), -1, dtype=np.int32))
    dist.wait(dist.launch(kernel, src, dst, mesh=mesh))
    for rank in range(ranks):
        np.testing.assert_array_equal(dst.numpy(rank), inputs[(rank + 1) % ranks])
        print(f"rank={rank} peer copy PASS (256 exact int32 elements)", flush=True)
    dist.close(src)
    dist.close(dst)


def reference(inputs, weight):
    return np.concatenate(inputs, axis=0) @ weight.T


def check_gemm(mesh, kernel):
    ranks = len(mesh.devices)
    # Small integer-valued FP32 inputs give an exact reference and differ by rank.
    rng = np.random.default_rng(0)
    inputs = [rng.integers(-8, 9, (M, K)).astype(np.float32) for _ in range(ranks)]
    weights = [rng.integers(-5, 6, (N, K)).astype(np.float32) for _ in range(ranks)]

    a = dist.alloc_window((M, K), "float32", mesh=mesh)
    w = dist.alloc_local((N, K), "float32", mesh=mesh)
    inbox = dist.alloc_local(((ranks - 1) * M, K), "float32", mesh=mesh)
    out = dist.alloc_local((ranks * M, N), "float32", mesh=mesh)
    for rank, (a_rank, w_rank) in enumerate(zip(inputs, weights, strict=True)):
        a.copy_from(rank, a_rank)
        w.copy_from(rank, w_rank)
        out.copy_from(rank, np.full((ranks * M, N), np.nan, dtype=np.float32))

    dist.wait(dist.launch(kernel, a, w, inbox, out, mesh=mesh))
    for rank, weight in enumerate(weights):
        expected = reference(inputs, weight)
        np.testing.assert_array_equal(out.numpy(rank), expected)
        print(f"rank={rank} AllGather + GEMM PASS ({expected.size} exact FP32 elements)", flush=True)
    for resource in (a, w, inbox, out):
        dist.close(resource)


def run(devices, blocks=28):
    start = time.monotonic()
    mesh = dist.init_mesh(devices, (len(devices),))
    try:
        (ranks,) = mesh.shape
        copy = dist.compile_kernel(make_peer_copy(ranks), ctx=mesh)
        gemm = dist.compile_kernel(make_ag_gemm_mesh(ranks=ranks, blocks=blocks), ctx=mesh)
        print(f"Mesh and kernels ready after {time.monotonic() - start:.1f} s", flush=True)
        check_link(mesh, copy)
        check_gemm(mesh, gemm)
    finally:
        dist.finalize(mesh=mesh)


def main(expected_ranks=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True, metavar="DEV")
    parser.add_argument("--blocks", type=int, default=28, choices=(28, 32))
    args = parser.parse_args()
    allowed_ranks = (2, 4) if expected_ranks is None else (expected_ranks,)
    if len(args.devices) not in allowed_ranks:
        parser.error(f"select a supported number of logical devices: {allowed_ranks}")
    if any(dev < 0 for dev in args.devices) or len(set(args.devices)) != len(args.devices):
        parser.error("select distinct nonnegative logical device IDs")
    run(args.devices, args.blocks)


if __name__ == "__main__":
    main()
