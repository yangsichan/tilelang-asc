"""EP2, four experts, external Top-2 route map, single-launch FP32 MoE on 950DT."""

from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

M, H = 16, 64
CAP = 2 * M
ROWS = 2 * CAP


def mega_moe(path="hybrid"):
    if path not in ("hybrid", "ub_ctp", "ub_mem"):
        raise ValueError(path)
    ctp_input = path == "ub_ctp"
    ctp_output = path != "ub_mem"
    flag_dtype = "uint64" if ctp_output else "int32"

    @T.prim_func
    def moe(
        X: T.Tensor((M, H), "float32"),
        Gather: T.Tensor((ROWS,), "int32"),
        Pack: T.Tensor((ROWS, H), "float32"),
        W1: T.Tensor((4 * H, H), "float32"),
        W2: T.Tensor((2 * H, H), "float32"),
        GateUp: T.Tensor((ROWS, 2 * H), "float32"),
        Act: T.Tensor((ROWS, H), "float32"),
        Expert: T.Tensor((2 * ROWS, H), "float32"),
        Flag: T.Tensor((8,), flag_dtype),
        Slots: T.Tensor((M, 2), "int32"),
        Weight: T.Tensor((M, 2), "float32"),
        Out: T.Tensor((M, H), "float32"),
    ):
        with T.MixedKernel(1, sids=1, mesh=(2,)) as (rank, bx, _sid):
            with T.Cube():
                a = T.alloc_l1((CAP, H), "float32")
                w1 = T.alloc_l1((2 * H, H), "float32")
                w2 = T.alloc_l1((H, H), "float32")
                first = T.alloc_l0c((CAP, 2 * H), "float32")
                second = T.alloc_l0c((CAP, H), "float32")
                T.set_hf32_mode(None)
                for e in T.serial(2):
                    row = e * CAP
                    T.copy(W1[e * 2 * H : e * 2 * H + 2 * H, :], w1)
                    T.copy(W2[e * H : e * H + H, :], w2)
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", 2)
                    T.copy(Pack[row : row + CAP, :], a)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.gemm(a, w1, first, transpose_B=True, clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(first, GateUp[row, 0])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 3)
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", 4)
                    T.copy(Act[row : row + CAP, :], a)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.gemm(a, w2, second, transpose_B=True, clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(second, Expert[rank * ROWS + row, 0])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 5)

            with T.Vector(1):
                peer = 1 - rank
                ws = T.alloc_shared((512,), "uint8")
                x = T.alloc_shared((CAP, H), "float32")
                gu = T.alloc_shared((CAP, 2 * H), "float32")
                act = T.alloc_shared((CAP, H), "float32")
                values = T.alloc_shared((2 * ROWS, H), "float32")
                weights = T.alloc_shared((M, 2), "float32")
                out = T.alloc_shared((M, H), "float32")
                ch = T.channel(peer, protocol="ub_ctp", workspace=ws)
                if ctp_input:
                    T.read(ch, T.remote(X[:, :], peer=peer), Pack[:M, :])
                    T.drain(ch)
                    T.acquire(Pack[:M, :])
                    T.copy(Pack[:M, :], x[peer * M : peer * M + M, :])
                else:
                    T.copy(T.remote(X[:, :], peer=peer), x[peer * M : peer * M + M, :])
                T.copy(X, x[rank * M : rank * M + M, :])
                T.ascend_pipe_barrier("PIPE_ALL")
                for e in T.serial(2):
                    row = e * CAP
                    for i in T.serial(CAP):
                        T.copy(x[Gather[row + i], :], Pack[row + i, :])
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", 3)
                    T.copy(GateUp[row : row + CAP, :], gu)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimdVF():
                        for j in T.serial(CAP):
                            gate = S.vld(gu[j, 0])
                            up = S.vld(gu[j, H])
                            den = S.vadds(S.vexp(S.vmuls(gate, T.float32(-1))), T.float32(1))
                            S.vsts(act[j, 0], S.vmul(S.vdiv(gate, den), up))
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(act, Act[row : row + CAP, :])
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", 5)
                if ctp_output:
                    T.write_notify(
                        ch,
                        Expert[rank * ROWS : rank * ROWS + ROWS, :],
                        T.remote(Expert[rank * ROWS : rank * ROWS + ROWS, :], peer=peer),
                        signal=T.remote(Flag[0], peer=peer),
                        epoch=1,
                    )
                    T.drain(ch)
                    T.poll(Flag[0], 1)
                    T.acquire(Expert[peer * ROWS : peer * ROWS + ROWS, :])
                    T.copy(Expert, values)
                else:
                    # Both launches start with zero flags. Publish after both FC2 stores.
                    ready = T.alloc_shared((8,), "int32")
                    for j in T.unroll(8):
                        ready[j] = 1
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(ready, Flag)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(T.remote(Flag[:], peer=peer), ready)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    budget = T.alloc_var("int32", init=100000)
                    while (ready[0] == 0) & (budget > 0):
                        budget = budget - 1
                        T.copy(T.remote(Flag[:], peer=peer), ready)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    if ready[0] != 1:
                        T.evaluate(T.call_extern("void", "trap"))
                    T.copy(Expert[rank * ROWS : rank * ROWS + ROWS, :], values[rank * ROWS : rank * ROWS + ROWS, :])
                    T.copy(T.remote(Expert[peer * ROWS : peer * ROWS + ROWS, :], peer=peer), values[peer * ROWS : peer * ROWS + ROWS, :])
                T.copy(Weight, weights)
                T.ascend_pipe_barrier("PIPE_ALL")
                for i in T.serial(M):
                    lo = Slots[i, 0]
                    hi = Slots[i, 1]
                    with T.SimdVF():
                        left = S.vmul(S.vld(values[lo, 0]), S.vld(weights[i, 0], "BRC_B32"))
                        right = S.vmul(S.vld(values[hi, 0]), S.vld(weights[i, 1], "BRC_B32"))
                        S.vsts(out[i, 0], S.vadd(left, right))
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(out, Out)

    return moe.with_attr("global_symbol", "moe_" + path)
