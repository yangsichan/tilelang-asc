"""Two-rank MegaMoE teaching example for Ascend 950 (dav-3510).

Run 'python megamoe.py' to compile offline. Add '--devices 0 1' to run
on two connected NPUs and check both outputs against NumPy.

Each rank owns 16 input tokens and two of the four FP32 experts. NumPy
computes top-2 routes and normalized weights. Each expert pulls only the
tokens routed to it, runs a SwiGLU MLP, and publishes the results. The
token owner then gathers and mixes its two answers. Fixed slots for every
(source rank, token) make routing easy to inspect at the cost of computing
on zero padding. There is no token dropping or host staging between kernels.
"""

import argparse

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T


RANKS, LOCAL_EXPERTS, TOP_K = 2, 2, 2
TOKENS, WIDTH = 16, 64  # One FP32 SIMD vector per token.
ROWS = RANKS * TOKENS  # Fixed capacity of one expert.


@tilelang.jit(target="ascend")
def megamoe():
    @T.prim_func
    def dispatch_experts(
        X: T.Tensor((TOKENS, WIDTH), "float32"),
        Ids: T.Tensor((TOP_K, TOKENS), "int32"),
        W1: T.Tensor((LOCAL_EXPERTS * 2 * WIDTH, WIDTH), "float32"),
        W2: T.Tensor((LOCAL_EXPERTS * WIDTH, WIDTH), "float32"),
        Routed: T.Tensor((LOCAL_EXPERTS * ROWS, WIDTH), "float32"),
        Projection: T.Tensor((LOCAL_EXPERTS * ROWS, 2 * WIDTH), "float32"),
        Hidden: T.Tensor((LOCAL_EXPERTS * ROWS, WIDTH), "float32"),
        Reply: T.Tensor((LOCAL_EXPERTS * ROWS, WIDTH), "float32"),
    ):
        # One Cube and one active vector core per local expert.
        with T.MixedKernel(LOCAL_EXPERTS, sids=1, mesh=(RANKS,)) as (rank, expert, sid):
            # The slot of a token is base + source_rank * TOKENS + token.
            base = expert * ROWS
            with T.Cube():
                x = T.alloc_l1((ROWS, WIDTH), "float32")
                w1 = T.alloc_l1((2 * WIDTH, WIDTH), "float32")
                w2 = T.alloc_l1((WIDTH, WIDTH), "float32")
                proj = T.alloc_l0c((ROWS, 2 * WIDTH), "float32")
                out = T.alloc_l0c((ROWS, WIDTH), "float32")
                T.set_hf32_mode(None)

                # Fetch the expert weights while the vector core dispatches.
                T.copy(W1[expert * 2 * WIDTH, 0], w1)
                T.copy(W2[expert * WIDTH, 0], w2)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 2)
                T.copy(Routed[base, 0], x)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.gemm(x, w1, proj, transpose_B=True, clear_accum=True)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(proj, Projection[base, 0])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 3)

                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 4)
                T.copy(Hidden[base, 0], x)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.gemm(x, w2, out, transpose_B=True, clear_accum=True)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(out, Reply[base, 0])

            with T.Vector(1):
                peer = 1 - rank
                target = rank * LOCAL_EXPERTS + expert
                local_ids = T.alloc_shared((TOP_K, TOKENS), "int32")
                peer_ids = T.alloc_shared((TOP_K, TOKENS), "int32")
                rows = T.alloc_shared((ROWS, WIDTH), "float32")
                gate_up = T.alloc_shared((ROWS, 2 * WIDTH), "float32")

                T.copy(Ids, local_ids)
                T.copy(T.remote(Ids[:, :], peer=peer), peer_ids)
                with T.SimdVF():
                    zero = T.simd.vdup(0.0, "float32")
                    for i in T.serial(ROWS):
                        T.simd.vsts(rows[i, 0], zero)
                # Finish both the ID loads and the zero fill before dispatch.
                T.ascend_pipe_barrier("PIPE_ALL")
                for i in T.serial(TOKENS):
                    if (local_ids[0, i] == target) | (local_ids[1, i] == target):
                        T.copy(X[i, :], rows[rank * TOKENS + i, :])
                    if (peer_ids[0, i] == target) | (peer_ids[1, i] == target):
                        T.copy(T.remote(X[i, :], peer=peer), rows[peer * TOKENS + i, :])
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                T.copy(rows, Routed[base, 0])
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)

                # SwiGLU: SiLU(gate) * up. The two projections share one GEMM.
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 3)
                T.copy(Projection[base, 0], gate_up)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    zero = T.simd.vdup(0.0, "float32")
                    for i in T.serial(ROWS):
                        gate = T.simd.vld(gate_up[i, 0])
                        up = T.simd.vld(gate_up[i, WIDTH])
                        denom = T.simd.vadds(T.simd.vexpdif(zero, gate), 1.0)
                        T.simd.vsts(rows[i, 0], T.simd.vmul(T.simd.vdiv(gate, denom), up))
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(rows, Hidden[base, 0])
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)

    return dispatch_experts


@tilelang.jit(target="ascend")
def combine():
    @T.prim_func
    def combine_tokens(
        Ids: T.Tensor((TOP_K, TOKENS), "int32"),
        Scores: T.Tensor((TOKENS, 8), "float32"),
        Reply: T.Tensor((LOCAL_EXPERTS * ROWS, WIDTH), "float32"),
        Y: T.Tensor((TOKENS, WIDTH), "float32"),
    ):
        with T.Kernel(TOKENS, mesh=(RANKS,)) as (rank, token):
            parts = T.alloc_shared((TOP_K, WIDTH), "float32")
            weights = T.alloc_shared((8,), "float32")
            result = T.alloc_shared((WIDTH,), "float32")
            T.copy(Scores[token, :], weights)
            for k in T.serial(TOP_K):
                expert = Ids[k, token]
                row = (expert % LOCAL_EXPERTS) * ROWS + rank * TOKENS + token
                if expert // LOCAL_EXPERTS == rank:
                    T.copy(Reply[row, :], parts[k, :])
                else:
                    T.copy(T.remote(Reply[row, :], peer=1 - rank), parts[k, :])
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                first = T.simd.vmul(T.simd.vld(parts[0, 0]), T.simd.vld(weights[0], dist="BRC_B32"))
                second = T.simd.vmul(T.simd.vld(parts[1, 0]), T.simd.vld(weights[1], dist="BRC_B32"))
                T.simd.vsts(result[0], T.simd.vadd(first, second))
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(result, Y[token, :])

    return combine_tokens


def route(x, router):
    """Select the two highest logits per token and renormalize over them."""
    logits = x @ router.T
    ids = np.argsort(-logits, axis=-1)[..., :TOP_K].astype(np.int32)
    selected = np.take_along_axis(logits, ids, axis=-1)
    weights = np.exp(selected - selected.max(axis=-1, keepdims=True))
    return ids, weights / weights.sum(axis=-1, keepdims=True)


def reference(x, ids, scores, w1, w2):
    """Direct token-wise evaluation, independent of the device slot layout."""
    y = np.zeros_like(x)
    for rank, token, k in np.ndindex(ids.shape):
        expert = ids[rank, token, k]
        gate, up = np.split(w1[expert] @ x[rank, token], 2)
        hidden = gate / (1 + np.exp(-gate)) * up
        y[rank, token] += scores[rank, token, k] * (w2[expert] @ hidden)
    return y


def check(mesh, experts, gather):
    rng = np.random.default_rng(42)
    count = RANKS * LOCAL_EXPERTS
    x = rng.standard_normal((RANKS, TOKENS, WIDTH), dtype=np.float32)
    scale = np.float32(WIDTH**-0.5)
    router = rng.standard_normal((count, WIDTH), dtype=np.float32) * scale
    w1 = rng.standard_normal((count, 2 * WIDTH, WIDTH), dtype=np.float32) * scale
    w2 = rng.standard_normal((count, WIDTH, WIDTH), dtype=np.float32) * scale
    ids, scores = route(x, router)
    print("Tokens per expert:", np.bincount(ids.ravel(), minlength=count))

    def local(shape):
        return dist.alloc_local(shape, "float32", mesh=mesh)

    # Only the inputs read by peers and the expert replies require windows.
    inputs = dist.alloc_window((TOKENS, WIDTH), "float32", ctx=mesh)
    routes = dist.alloc_window((TOP_K, TOKENS), "int32", ctx=mesh)
    weights = local((TOKENS, 8))  # Pad each score pair to a 32-byte row.
    first = local((LOCAL_EXPERTS * 2 * WIDTH, WIDTH))
    second = local((LOCAL_EXPERTS * WIDTH, WIDTH))
    routed = local((LOCAL_EXPERTS * ROWS, WIDTH))
    projection = local((LOCAL_EXPERTS * ROWS, 2 * WIDTH))
    hidden = local((LOCAL_EXPERTS * ROWS, WIDTH))
    replies = dist.alloc_window((LOCAL_EXPERTS * ROWS, WIDTH), "float32", ctx=mesh)
    output = local((TOKENS, WIDTH))
    for rank in range(RANKS):
        inputs.copy_from(rank, x[rank])
        routes.copy_from(rank, np.ascontiguousarray(ids[rank].T))
        weights.copy_from(rank, np.pad(scores[rank], ((0, 0), (0, 8 - TOP_K))))
        first.copy_from(rank, w1.reshape(RANKS, -1, WIDTH)[rank])
        second.copy_from(rank, w2.reshape(RANKS, -1, WIDTH)[rank])

    # UB_MEM pulls require a readable source. Wait for both ranks to finish
    # all down projections before either starts fetching peer replies.
    dist.wait(experts(inputs, routes, first, second, routed, projection, hidden, replies, ctx=mesh))
    dist.wait(gather(routes, weights, replies, output, ctx=mesh))
    expected = reference(x, ids, scores, w1, w2)
    for rank in range(RANKS):
        np.testing.assert_allclose(output.numpy(rank), expected[rank], rtol=2e-4, atol=3e-5)
    print("Both ranks match NumPy")


def main():
    parser = argparse.ArgumentParser(description="Compile MegaMoE offline or validate on two Ascend NPUs.")
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    experts, gather = megamoe(), combine()
    for kernel in (experts, gather):
        plan = kernel.artifact.communication
        print(f"Compiled {plan.symbol}: mesh={plan.mesh_shape}, blocks={plan.blocks}, protocols={plan.protocols}, ops={plan.plan}")
    if args.devices is None:
        return

    source = experts.artifact.communication
    mesh = dist.init_mesh(args.devices, source.mesh_shape, protocols=source.protocols)
    try:
        check(mesh, experts, gather)
    finally:
        dist.finalize(ctx=mesh)


if __name__ == "__main__":
    main()
