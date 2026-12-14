"""Single-node 4-rank × 32-block Get/Wait AllGather + GEMM (CANN 9.1)."""

from tilelang.ascend import language as T

RANKS = 4
BLOCKS = 32
ROWS, K, N = 64, 128, 128
M = BLOCKS * ROWS


def make_ag_gemm_mesh(*, blocks=BLOCKS, ranks=RANKS):
    if ranks not in (2, 4):
        raise ValueError("This example supports two or four ranks")
    waves = (BLOCKS + blocks - 1) // blocks

    @T.prim_func
    def ag_gemm_mesh(
        A: T.Tensor((M, K), "float32"),
        W: T.Tensor((N, K), "float32"),
        Inbox: T.Tensor(((ranks - 1) * M, K), "float32"),
        Out: T.Tensor((ranks * M, N), "float32"),
    ):
        with T.MixedKernel(blocks, sids=1, mesh=(ranks,)) as (rank, bx, _sid):
            with T.Cube():
                a_l1 = T.alloc_l1((ROWS, K), "float32")
                w_l1 = T.alloc_l1((N, K), "float32")
                acc = T.alloc_l0c((ROWS, N), "float32")
                T.set_hf32_mode(None)
                T.copy(W, w_l1)
                for wave in T.serial(waves):
                    tile = wave * blocks + bx
                    if tile < BLOCKS:
                        row = tile * ROWS
                        T.copy(A[row : row + ROWS, :], a_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc, Out[rank * M + row, 0])
                        T.ascend_pipe_barrier("PIPE_ALL")

                        for i in T.serial(ranks - 1):
                            peer = (rank + i + 1) % ranks
                            slot = i * M + row
                            # Flags are local to this AIC/AIV group; one generation
                            # per flag. No block reads another block's Inbox slots.
                            T.ascend_cross_core_wait_flag(4, "PIPE_S", wave * (ranks - 1) + i + 2)
                            T.copy(Inbox[slot : slot + ROWS, :], a_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc, Out[peer * M + row, 0])
                            T.ascend_pipe_barrier("PIPE_ALL")

            with T.Vector(1):
                for wave in T.serial(waves):
                    tile = wave * blocks + bx
                    if tile < BLOCKS:
                        row = tile * ROWS
                        for i in T.serial(ranks - 1):
                            peer = (rank + i + 1) % ranks
                            slot = i * M + row
                            req = T.get(T.remote(A[row : row + ROWS, :], peer=peer), Inbox[slot : slot + ROWS, :])
                            T.wait(req)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", wave * (ranks - 1) + i + 2)

    if ranks == 2:
        return ag_gemm_mesh.with_attr("global_symbol", f"ag_gemm_mesh_ep2_{blocks}")
    return ag_gemm_mesh if blocks == BLOCKS else ag_gemm_mesh.with_attr("global_symbol", f"ag_gemm_mesh_{blocks}")


@T.prim_func
def mesh_copy(A: T.Tensor((BLOCKS, 8), "int32"), Out: T.Tensor((BLOCKS, 8), "int32")):
    # Synthetic 2×2 logical mesh on the four cards, not a physical link claim.
    with T.Kernel(BLOCKS, mesh=(2, 2)) as (group, dev, bx):
        peer = (dev * 2 + group + 2) % RANKS
        T.wait(T.get(T.remote(A[bx : bx + 1, :], peer=peer), Out[bx : bx + 1, :]))
