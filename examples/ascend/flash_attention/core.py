"""Shared FlashAttention forward kernel builder for Ascend NPU (Cube + Vector).

Both MHA and GQA reduce to the same per-tile computation::

    Q:   [q_len, D]
    K/V: [kv_len, D]
    O:   [q_len, D]

MHA uses ``q_len == kv_len``; GQA flattens the query groups into
``q_len = S1 * G`` while K/V stay ``[S2, D]``. Group structure only affects how
the caller reshapes Q/O — the row-wise online-softmax attention is identical.

The score GEMM runs in the DN orientation: K is the L0A operand, Q stays
resident in L0B, and each L0C tile is ``[key, query]``. The two AIVs therefore
own a ``[BC, ROWS]`` score panel where lanes index queries, so the online
softmax maxima and sums become elementwise vertical accumulations instead of
horizontal lane reductions. Probabilities are packed transposed into compact
NZ, joined across both AIVs into an L1 ``[key, query]`` tile, and transposed
again by the L1->L0A load of the PV GEMM, which restores the query-major
output.

The softmax writes probabilities directly in NZ layout so the second GEMM can
consume them without an intermediate ND-to-NZ conversion. That packing path is
hardwired to a 64-query lane group (dense BF16 ``vsstb`` rows), so the builder
pins ``head_dim`` and ``block_q`` to 128 until the path is generalized.
"""

import math
from dataclasses import dataclass

import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout
from tilelang.ascend.language import simd as S


@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 3


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    manual_schedule=False,
    return_lse=False,
):
    """Keep Q resident in L0B and stream K through L0A for the KV loop.

    The QK GEMM produces ``[key, query]`` scores, so each AIV owns all keys of
    its query half and the softmax reductions are per-lane vertical chains.
    Probabilities are packed key-major and the PV GEMM consumes them through a
    transposed L1->L0A load. Tile sizes, launch geometry, the three-stage
    pipeline, paired UnitFlag control 3 and FP32 output accumulation match the
    previous kernel.
    """
    tiling = tiling or FwdTiling()

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    SCALE_AFTER_MAX = math.isfinite(scale) and scale > 0

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR % 2 == 0
    assert ROWS == VL, "The DN softmax maps one SIMD lane to one query; block_q must be 128."
    assert BC == 2 * VL
    assert BC % 4 == 0, "The DN softmax uses four independent accumulation chains."
    assert q_len % BR == 0
    assert kv_len % BC == 0

    NUM_M_TILES = q_len // BR
    NUM_KV_BLOCKS = kv_len // BC
    NUM_BLOCKS = NUM_M_TILES if num_blocks is None else num_blocks
    assert NUM_BLOCKS > 0
    assert NUM_KV_BLOCKS > 0
    assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
    M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    @T.macro
    def qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
        # K x Q^T: K streams through L0A, Q stays resident in L0B, and the
        # accumulator is [key, query]. Each AIV keeps all keys of its query half.
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        T.copy(K_shared[0:BC, 0:D], qk_a_l0)
        T.gemm(
            qk_a_l0,
            qk_b_l0,
            qk_acc_l0c,
            transpose_B=True,
            clear_accum=True,
            unit_flag_ctrl=3,
        )
        T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)

    @T.macro
    def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, row_sum_ub):
        with T.SimdVF(latency=735):
            softmax_full = S.pset(32, "PAT_ALL")
            softmax_b16 = S.pset(16, "PAT_VL64")
            dst_nz_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS),
                dtype,
            )

            old_m_reg = S.vld(m_ub[0], "NORM")

            # Pass 1: row maxima over the key axis. Lanes index queries, so the
            # reduction is a vertical max with four independent chains instead
            # of a horizontal lane reduction per key row.
            max0 = S.alloc_var(accum_dtype)
            max1 = S.alloc_var(accum_dtype)
            max2 = S.alloc_var(accum_dtype)
            max3 = S.alloc_var(accum_dtype)
            max0 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            max1 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            max2 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            max3 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            for k in range(0, BC, 4):
                s0 = S.vld(S_ub[k, 0], "NORM")
                s1 = S.vld(S_ub[k + 1, 0], "NORM")
                s2 = S.vld(S_ub[k + 2, 0], "NORM")
                s3 = S.vld(S_ub[k + 3, 0], "NORM")
                if not SCALE_AFTER_MAX:
                    s0 = S.vmuls(s0, T.float32(scale), softmax_full)
                    s1 = S.vmuls(s1, T.float32(scale), softmax_full)
                    s2 = S.vmuls(s2, T.float32(scale), softmax_full)
                    s3 = S.vmuls(s3, T.float32(scale), softmax_full)
                max0 = S.vmax(max0, s0, softmax_full)
                max1 = S.vmax(max1, s1, softmax_full)
                max2 = S.vmax(max2, s2, softmax_full)
                max3 = S.vmax(max3, s3, softmax_full)

            block_max = S.vmax(
                S.vmax(max0, max1, softmax_full),
                S.vmax(max2, max3, softmax_full),
                softmax_full,
            )
            # A positive scale preserves ordering; scale the block max once.
            if SCALE_AFTER_MAX:
                block_max = S.vmuls(block_max, T.float32(scale), softmax_full)
            merged_max = S.vmax(block_max, old_m_reg, softmax_full)
            S.vsts(m_ub[0], merged_max, softmax_full, "NORM_B32")

            # Pass 2: exp, denominator accumulation and key-major BF16 packing.
            # Each row is one dense 64-query BF16 block set, written straight
            # into compact NZ so the panel join is a plain block copy.
            sum0 = S.alloc_var(accum_dtype)
            sum1 = S.alloc_var(accum_dtype)
            sum2 = S.alloc_var(accum_dtype)
            sum3 = S.alloc_var(accum_dtype)
            sum0 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            sum1 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            sum2 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            sum3 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            for k in range(0, BC, 4):
                e0 = S.vexpdif(S.vmuls(S.vld(S_ub[k, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                e1 = S.vexpdif(S.vmuls(S.vld(S_ub[k + 1, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                e2 = S.vexpdif(S.vmuls(S.vld(S_ub[k + 2, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                e3 = S.vexpdif(S.vmuls(S.vld(S_ub[k + 3, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                sum0 = S.vadd(sum0, e0, softmax_full)
                sum1 = S.vadd(sum1, e1, softmax_full)
                sum2 = S.vadd(sum2, e2, softmax_full)
                sum3 = S.vadd(sum3, e3, softmax_full)

                even_bf16_0 = S.vcvt(e0, dtype, softmax_full, sat=False, part=0)
                packed0 = S.vpack(T.reinterpret(even_bf16_0, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed0, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                even_bf16_1 = S.vcvt(e1, dtype, softmax_full, sat=False, part=0)
                packed1 = S.vpack(T.reinterpret(even_bf16_1, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed1, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                even_bf16_2 = S.vcvt(e2, dtype, softmax_full, sat=False, part=0)
                packed2 = S.vpack(T.reinterpret(even_bf16_2, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed2, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                even_bf16_3 = S.vcvt(e3, dtype, softmax_full, sat=False, part=0)
                packed3 = S.vpack(T.reinterpret(even_bf16_3, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed3, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )

            row_sum = S.vadd(
                S.vadd(sum0, sum1, softmax_full),
                S.vadd(sum2, sum3, softmax_full),
                softmax_full,
            )
            alpha_reg = S.vexpdif(old_m_reg, merged_max, softmax_full)
            S.vsts(alpha_ub[0], alpha_reg, softmax_full, "NORM_B32")
            # Keep the online denominator update in one FP32 fused multiply-add.
            l_updated = S.alloc_var(accum_dtype)
            l_updated = S.vld(l_ub[0], "NORM")
            S.vmadd(l_updated, alpha_reg, row_sum, softmax_full)
            S.vsts(l_ub[0], l_updated, softmax_full, "NORM_B32")

    @T.macro
    def pack_p(P_nz_ub, P_shared):
        # N-split join: each AIV contributes its query panel, contiguous in the
        # destination NZ C0 groups, so this stays a block copy.
        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared[0:BC, 0:BR])

    @T.macro
    def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
        # Transpose P back to query-major on the L1->L0A load; the Cube's
        # transposed read removes the need for a SIMD transpose.
        T.copy(P_shared[0:BC, 0:BR], pv_a_l0, transpose=True)
        T.copy(V_shared[0:D, 0:BC], pv_b_l0)
        T.gemm(
            pv_a_l0,
            pv_b_l0,
            pv_acc_l0c,
            transpose_B=True,
            clear_accum=True,
            unit_flag_ctrl=3,
        )
        T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    updated = S.alloc_var(accum_dtype)
                    updated = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    S.vmadd(updated, alpha, cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_auto(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        qk_a_l0,
        qk_b_l0,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
        row_sum_ub,
    ):
        qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
        softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, row_sum_ub)
        pack_p(P_nz_ub, P_shared)
        pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def kv_manual(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        qk_a_l0,
        qk_b_l0,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
        row_sum_ub,
    ):
        # Fixed-stage solution under manual per-pipe source ordering. The
        # stage vector in source task order is:
        # [0,1,1,3,5,6,3,6,6,6,7,7].
        with T.Stage(0):
            T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        with T.Stage(1):
            T.copy(K_shared[0:BC, 0:D], qk_a_l0)
            T.gemm(
                qk_a_l0,
                qk_b_l0,
                qk_acc_l0c,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=3,
            )
        with T.Stage(3):
            T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)
        with T.Stage(5):
            softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, row_sum_ub)
        with T.Stage(6):
            pack_p(P_nz_ub, P_shared)
        with T.Stage(3):
            T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
        with T.Stage(6):
            T.copy(P_shared[0:BC, 0:BR], pv_a_l0, transpose=True)
            T.copy(V_shared[0:D, 0:BC], pv_b_l0)
            T.gemm(
                pv_a_l0,
                pv_b_l0,
                pv_acc_l0c,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=3,
            )
        with T.Stage(7):
            T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)
            accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    kv_step = kv_manual if manual_schedule else kv_auto

    if not return_lse:

        @T.prim_func
        def main(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((q_len, D), out_dtype),
        ):
            with T.Kernel(NUM_BLOCKS) as bx:
                Q_shared = T.alloc_l1((BR, D), dtype)
                K_shared = T.alloc_l1((BC, D), dtype)
                V_shared = T.alloc_l1((D, BC), dtype)
                P_shared = T.alloc_l1((BC, BR), dtype)

                qk_a_l0 = T.alloc_l0a((BC, D), dtype)
                qk_b_l0 = T.alloc_l0b((BR, D), dtype)
                pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
                pv_b_l0 = T.alloc_l0b((D, BC), dtype)
                qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
                pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

                S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
                P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
                T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
                O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
                O_ub = T.alloc_shared((ROWS, D), accum_dtype)
                m_ub = T.alloc_shared((ROWS,), accum_dtype)
                l_ub = T.alloc_shared((ROWS,), accum_dtype)
                alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
                row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
                T.annotate_buffer_versions(
                    {
                        # One Q slot stays live across all KV iterations.
                        qk_b_l0: 1,
                        K_shared: 3,
                        V_shared: 3,
                        qk_acc_l0c: 2,
                        pv_acc_l0c: 2,
                        S_ub: 3,
                        P_nz_ub: 2,
                        alpha_ub: 3,
                        O_tmp_ub: 2,
                    }
                )

                for local_mt in T.serial(M_TILES_PER_BLOCK):
                    mt = bx * M_TILES_PER_BLOCK + local_mt
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                    # Load Q into L0B once; qk() only streams K through L0A.
                    T.copy(Q_shared[0:BR, 0:D], qk_b_l0)

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    for kv in T.Pipelined(
                        NUM_KV_BLOCKS,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_step(
                            kv,
                            K,
                            V,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                            row_sum_ub,
                        )

                    if is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)

        return main

    @T.prim_func
    def main_with_lse(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
        LSE: T.Buffer((q_len,), accum_dtype),
    ):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((D, BC), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
            pv_b_l0 = T.alloc_l0b((D, BC), dtype)
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

            S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((ROWS,), accum_dtype)
            l_ub = T.alloc_shared((ROWS,), accum_dtype)
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
            row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions(
                {
                    # One Q slot stays live across all KV iterations.
                    qk_b_l0: 1,
                    K_shared: 3,
                    V_shared: 3,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 3,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )

            for local_mt in T.serial(M_TILES_PER_BLOCK):
                mt = bx * M_TILES_PER_BLOCK + local_mt
                T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                # Load Q into L0B once; qk() only streams K through L0A.
                T.copy(Q_shared[0:BR, 0:D], qk_b_l0)

                init_m_l(m_ub, l_ub)
                clear_O_ub(O_ub)

                for kv in T.Pipelined(
                    NUM_KV_BLOCKS,
                    num_stages=PIPELINE_STAGES,
                    annotations={"enable_offset": True},
                ):
                    kv_step(
                        kv,
                        K,
                        V,
                        K_shared,
                        V_shared,
                        P_shared,
                        qk_a_l0,
                        qk_b_l0,
                        pv_a_l0,
                        pv_b_l0,
                        qk_acc_l0c,
                        pv_acc_l0c,
                        S_ub,
                        P_nz_ub,
                        O_tmp_ub,
                        O_ub,
                        m_ub,
                        l_ub,
                        alpha_ub,
                        row_sum_ub,
                    )

                store_lse(mt, LSE, m_ub, l_ub, row_sum_ub)
                if is_cast_out:
                    O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                    finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                else:
                    finalize_fp32(mt, O, O_ub, l_ub)

    return main_with_lse
