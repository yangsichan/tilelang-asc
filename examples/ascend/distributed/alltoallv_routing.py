"""Route four tokens per rank to two experts with unequal receive counts.

Compile with python alltoallv_routing.py. Add --devices 0 1 to check both ranks.
"""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

ENGINE = "aicpu_ts"
RANKS, TOKENS, WIDTH = 2, 4, 16
CAPACITY = RANKS * TOKENS  # All tokens could select the same expert.


@tilelang.jit(target="ascend", pass_configs={"tl.ascend.mc2_engine": ENGINE})
def alltoallv_routing():
    @T.prim_func
    def route(
        Packed: T.Tensor((TOKENS, WIDTH), "float32"),
        Received: T.Tensor((CAPACITY, WIDTH), "float32"),
        SendCounts: T.Tensor((RANKS,), "uint64"),
        SendDispls: T.Tensor((RANKS,), "uint64"),
        RecvCounts: T.Tensor((RANKS,), "uint64"),
        RecvDispls: T.Tensor((RANKS,), "uint64"),
    ):
        with T.Kernel(1, mesh=(RANKS,)) as (rank, bx):
            # Send tables index destinations. Receive tables index sources.
            work = T.mc2_all_to_all_varlen(
                Packed,
                Received,
                send_counts=SendCounts,
                send_displs=SendDispls,
                recv_counts=RecvCounts,
                recv_displs=RecvDispls,
                commit=True,
            )
            T.mc2_wait(work)

    return route


def displacements(counts):
    """Start each peer's slice immediately after the preceding slice."""
    return np.cumsum(counts, axis=1) - counts


def check(mesh, kernel):
    # One expert per rank. Rank 0 receives 3 + 2 rows and rank 1 receives 1 + 2.
    destinations = np.array([[0, 1, 0, 0], [1, 0, 1, 0]])
    tokens = np.arange(CAPACITY * WIDTH, dtype=np.float32).reshape(RANKS, TOKENS, WIDTH)
    counts = np.array([np.bincount(row, minlength=RANKS) for row in destinations], dtype=np.uint64)
    # MC2 measures both counts and displacements in elements, not token rows.
    send = counts * WIDTH
    recv = send.T.copy()

    def upload(values):
        buf = dist.alloc_local(values.shape[1:], values.dtype, mesh=mesh)
        for rank in range(RANKS):
            buf.copy_from(rank, values[rank])
        return buf

    order = np.argsort(destinations, axis=1, kind="stable")
    packed = upload(np.take_along_axis(tokens, order[:, :, None], axis=1))
    received = upload(np.full((RANKS, CAPACITY, WIDTH), -1, dtype=np.float32))
    tables = [upload(table) for table in (send, displacements(send), recv, displacements(recv))]
    dist.wait(kernel(packed, received, *tables, ctx=mesh))

    for rank in range(RANKS):
        # Filtering the original rows preserves source rank and token order.
        expected = tokens[destinations == rank]
        result = received.numpy(rank)
        np.testing.assert_array_equal(result[: len(expected)], expected)
        np.testing.assert_array_equal(result[len(expected) :], -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=RANKS, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    kernel = alltoallv_routing()
    plan = kernel.artifact.communication
    print(f"{plan.symbol}  engine={ENGINE}  mesh={plan.mesh_shape}  tasks={plan.plan}")
    if args.devices is None:
        return

    config = dist.InitConfig(protocols=("ub_mem",), mc2_engine=ENGINE)
    mesh = dist.init_mesh(args.devices, plan.mesh_shape, config=config)
    try:
        check(mesh, kernel)
        print("Both ranks match NumPy. Unused rows are unchanged.")
    finally:
        dist.finalize(mesh=mesh)


if __name__ == "__main__":
    main()
