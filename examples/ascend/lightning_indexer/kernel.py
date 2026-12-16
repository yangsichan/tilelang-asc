"""DeepSeek-V4.1-Flash Lightning Indexer Sparse Backward on Ascend 950 (dav-3510).

Implements the sparse Lightning Indexer backward kernel with a 3-way cooperative
gather schedule (``32 AIC + 48 AIV0 + 48 AIV1`` per ``BK=128`` tile) and a
5-stage flattened cross-query pipeline:

- Static dimensions: ``H=32, D=128, K=512, BK=128`` (``4`` K-tiles per query).
- Dynamic dimensions: ``B, S_q, S_k`` (flattened ``N_q = B * S_q``, ``N_k = B * S_k``)
  and runtime ``scale`` — compiled once per ``num_cores`` SKU (``28 / 32 / 36``) and
  reused across arbitrary shapes without recompilation.
- Pipeline stages (``num_stages=5, enable_offset=True``):
  - Stage 0: AIC (``Q`` prefetch + ``2x asc_datacache_preload`` on ``Indices_u64``) ||
             AIV (``W`` + ``Indices`` + ``dI`` + fused 256B SIMD pair-sort,
             contiguity classification ``meta_ub[0..11]``, and ``uint64`` pair packing).
  - Stage 1: AIC direct GM->L1 ND2NZ gather ``K_l1[0:32]`` ||
             pure-MTE2 AIV 48-row gather ``K_ub[0:48]``.
  - Stage 2: AIV ``K_ub -> K_l1[32:128]`` + AIC (``Q_l1 -> a1_l0`` + GEMM 1 ``A = Q @ K^T``).
  - Stage 3: ``Q_l1 -> b3_l0`` + 256B SIMD ReLU/``dW``/``dA`` (compact-NZ BF16) +
             GEMM 3 (``dK = dA^T @ Q``) + GEMM 2 (``dQ += dA @ K``) + FixPipe ``dQ``.
  - Stage 4: MTE3 FP32 atomic-add scatter of ``dK`` + ``dW`` store.
- Pure-SIMD auxiliary kernels (``zero_fp32`` with L2 pre-warming ``NORMAL_FV``,
  ``cast_fp32_to_bf16`` with streaming L2 policies) avoid external OPP dependencies.
"""

from functools import lru_cache
from typing import Optional, Tuple

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

# ---------------------------------------------------------------------------
# Constants & Shared 256B SIMD / Strided-DMA Macros
# ---------------------------------------------------------------------------

SUPPORTED_NUM_CORES = (28, 32, 36)

STATIC_H = 32
STATIC_D = 128
STATIC_K = 512
BK = 128
NUM_K_TILES = STATIC_K // BK  # 4
TK_SHIFT = 2
TK_MASK = NUM_K_TILES - 1  # 3
ROWS = STATIC_H // 2  # 16 query heads per AIV
HALF_BK = BK // 2  # 64 K-rows per AIV for Stage 4 dK scatter
SLICE_STEP = HALF_BK // 4  # 16 rows per mixed-span contiguity slice
R_AIC = 32  # K-rows gathered directly by AIC GM->L1
R_AIV = (BK - R_AIC) // 2  # 48 K-rows gathered by each AIV
DTYPE = "bfloat16"
ACCUM_DTYPE = "float32"


@T.macro
def _init_query_state(w_ub, w_scaled_ub, dw_ub, scale):
    """Pre-scale W[sid*16 : +16] by scale and zero per-query dW accumulator."""
    with T.SimdVF():
        m16 = S.pset(32, "PAT_VL16")
        full32 = S.pset(32, "PAT_ALL")
        S.vsts(w_scaled_ub[0], S.vmuls(S.vld(w_ub[0], "NORM"), scale, m16), m16, "NORM_B32")
        S.vsts(dw_ub[0], S.vdup(T.float32(0.0), "float32", full32), full32, "NORM_B32")


@T.macro
def _pair_sort_chunk(idx_ub, dI_ub, off, S_k_val):
    """In-place 256B SIMD pair-sort of 64 (idx, dI) slots at ``off`` (no-op on ascending inputs).

    Swaps an even-odd pair only when both entries are valid in ``[0, S_k_val)`` and ``even > odd``.
    Returns ``(sorted_idx, lo_pairs, hi_pairs)`` in registers to avoid any UB reload.
    """
    full32 = S.pset(32, "PAT_ALL")
    v_x = S.vld(idx_ub[off], "NORM")
    v_d = S.vld(dI_ub[off], "NORM")
    e_x, o_x = S.vdintlv(v_x, v_x)
    e_d, o_d = S.vdintlv(v_d, v_d)
    ve = S.pand(S.vcmps(e_x, T.int32(0), full32, op="ge"), S.vcmps(e_x, S_k_val, full32, op="lt"), full32)
    vo = S.pand(S.vcmps(o_x, T.int32(0), full32, op="ge"), S.vcmps(o_x, S_k_val, full32, op="lt"), full32)
    sw = S.pand(S.pand(ve, vo, full32), S.vcmp(e_x, o_x, full32, op="gt"), full32)
    lo_x = S.vsel(o_x, e_x, sw)
    hi_x = S.vsel(e_x, o_x, sw)
    sx, _ = S.vintlv(lo_x, hi_x)
    sd, _ = S.vintlv(S.vsel(o_d, e_d, sw), S.vsel(e_d, o_d, sw))
    S.vsts(idx_ub[off], sx, full32, "NORM_B32")
    S.vsts(dI_ub[off], sd, full32, "NORM_B32")
    return sx, lo_x, hi_x


@T.macro
def _write_scatter_meta(v_idx, lo_self, hi_self, v_b4, v_b1, v_b2, v_b3, meta_ub, S_k_val):
    """Write 64-row contiguity/validity summary flags into ``meta_ub[0..8]`` inside a SimdVF.

    Flag layout:
      - ``meta_ub[0] == 0.0``: all 64 rows valid and strictly contiguous (1-burst fast path).
      - ``meta_ub[1..4] == 0.0``: 16-row slice ``s`` valid and contiguous.
      - ``meta_ub[5]``: count of contiguous even-odd pairs (``< 4.0`` => pure scatter fast path).
      - ``meta_ub[6]``: count of invalid rows (``64.0`` => O(1) skip).
      - ``meta_ub[7] == 0.0``: ``[0..4)`` and ``[4..64)`` each valid and contiguous (sink4 + window).
      - ``meta_ub[8] == 0.0``: all 64 rows valid with no duplicate pairs (safe for 2-row strided DMA).
    """
    full32 = S.pset(32, "PAT_ALL")
    one32 = S.pset(32, "PAT_VL1")
    pair_m = S.pset(32, "PAT_VL32")
    zero_f = S.vdup(T.float32(0.0), "float32", full32)
    one_f = S.vdup(T.float32(1.0), "float32", full32)

    v_iota = S.vci(T.int32(0), "int32", "INC_ORDER")
    v_diff = S.vsub(v_idx, v_iota, full32)
    m0 = S.vcmps(v_iota, T.int32(16), full32, op="lt")
    m_lt32 = S.vcmps(v_iota, T.int32(32), full32, op="lt")
    m1 = S.pxor(m_lt32, m0, full32)
    m_lt48 = S.vcmps(v_iota, T.int32(48), full32, op="lt")
    m2 = S.pxor(m_lt48, m_lt32, full32)
    m3 = S.pnot(m_lt48, full32)

    valid_m = S.pand(S.vcmps(v_idx, T.int32(0), full32, op="ge"), S.vcmps(v_idx, S_k_val, full32, op="lt"), full32)
    bad_valid = S.vcadd(S.vsel(zero_f, one_f, valid_m), full32)
    S.vsts(meta_ub[6], bad_valid, one32, "ONEPT_B32")

    v_b0 = S.vdupv(v_diff, full32, "POS_LOWEST")
    eq_all = S.vcmp(v_diff, v_b0, full32, op="eq")
    bad_all = S.vcadd(S.vsel(zero_f, one_f, eq_all), full32)
    S.vsts(meta_ub[0], S.vadd(bad_all, bad_valid, one32), one32, "ONEPT_B32")

    m_head4 = S.vcmps(v_iota, T.int32(4), full32, op="lt")
    m_tail4 = S.pxor(full32, m_head4, full32)
    bad_h4 = S.vcadd(S.vsel(zero_f, one_f, S.pand(eq_all, valid_m, m_head4)), m_head4)
    bad_t4 = S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b4, m_tail4, op="eq"), valid_m, m_tail4)), m_tail4)
    S.vsts(meta_ub[7], S.vadd(bad_h4, bad_t4, one32), one32, "ONEPT_B32")

    S.vsts(meta_ub[1], S.vcadd(S.vsel(zero_f, one_f, S.pand(eq_all, valid_m, m0)), m0), one32, "ONEPT_B32")
    S.vsts(meta_ub[2], S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b1, m1, op="eq"), valid_m, m1)), m1), one32, "ONEPT_B32")
    S.vsts(meta_ub[3], S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b2, m2, op="eq"), valid_m, m2)), m2), one32, "ONEPT_B32")
    S.vsts(meta_ub[4], S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b3, m3, op="eq"), valid_m, m3)), m3), one32, "ONEPT_B32")

    e_diff, o_diff = S.vdintlv(v_diff, v_diff)
    S.vsts(meta_ub[5], S.vcadd(S.vsel(one_f, zero_f, S.vcmp(e_diff, o_diff, pair_m, op="eq")), pair_m), one32, "ONEPT_B32")

    bad_dup = S.vcadd(S.vsel(one_f, zero_f, S.vcmp(lo_self, hi_self, pair_m, op="eq")), pair_m)
    S.vsts(meta_ub[8], S.vadd(bad_valid, bad_dup, one32), one32, "ONEPT_B32")
    return v_iota, m0, m_lt32, m1


@T.macro
def _copy_strided_pairs(gm_buf, ub_buf, pair_u64, pb_start, rb_start, n_pairs, N_k, elem_dtype, is_scatter):
    """Trace-time unrolled burst of ``n_pairs`` 2-row strided DMAs via SSA-bind ``uint64`` unpack.

    Uses ``tuple(range(n_pairs))`` (expanded at IR construction time) in two phases:
      1. Burst-load all ``n_pairs`` packed ``uint64`` descriptors from UB to hide UB load-to-use
         latency that ``ccec`` cannot hoist past opaque ``asc_copy_*`` intrinsics.
      2. Emit ``n_pairs`` strided ``T.copy`` ops with inline shift/mask (keeps stride bound to ``u``
         under AutoSchedule), ``T.assume(row < N_k)`` (elides runtime bounds checks), and a single
         ``T.assume_no_conflict(gm_buf)`` on the enclosing loop for atomic scatter.
    """
    if is_scatter:
        T.assume_no_conflict(gm_buf)
    us = []
    for i in tuple(range(n_pairs)):
        u_i = pair_u64[pb_start + i]
        us.append(u_i)
    for i in tuple(range(n_pairs)):
        u = us[i]
        view = T.StridedTensor(
            (N_k, 2, STATIC_D),
            (STATIC_D, T.Cast("int64", u >> T.uint64(32)) * STATIC_D, 1),
            elem_dtype,
            data=gm_buf.data,
        )
        T.assume(T.Cast("int64", u & T.uint64(0xFFFFFFFF)) < N_k)
        if is_scatter:
            T.copy(
                ub_buf[rb_start + i * 2 : rb_start + i * 2 + 2, 0:STATIC_D],
                view[T.Cast("int64", u & T.uint64(0xFFFFFFFF)), 0:2, 0:STATIC_D],
                l2_cache_ctrl="NORMAL_FV",
            )
        else:
            T.copy(
                view[T.Cast("int64", u & T.uint64(0xFFFFFFFF)), 0:2, 0:STATIC_D],
                ub_buf[rb_start + i * 2 : rb_start + i * 2 + 2, 0:STATIC_D],
                l2_cache_ctrl="NORMAL_FV",
            )


@T.macro
def _scatter_dk_tile(dK_fp32, dK_ub, k_base, idx_ub, meta_ub, pair_u64, pair_u64_offset, sid, S_k_val, N_k):
    """SIMD-guided 64-row FP32 atomic-add scatter from UB to L2-resident ``dK_fp32``."""
    if meta_ub[0] == T.float32(0.0):
        i0 = idx_ub[sid * HALF_BK]
        T.assume_no_conflict(dK_fp32)
        T.copy(dK_ub[0:HALF_BK, 0:STATIC_D], dK_fp32[k_base + i0 : k_base + i0 + HALF_BK, 0:STATIC_D], l2_cache_ctrl="NORMAL_FV")
    elif meta_ub[7] == T.float32(0.0):
        i0 = idx_ub[sid * HALF_BK]
        i4 = idx_ub[sid * HALF_BK + 4]
        T.assume_no_conflict(dK_fp32)
        T.copy(dK_ub[0:4, 0:STATIC_D], dK_fp32[k_base + i0 : k_base + i0 + 4, 0:STATIC_D], l2_cache_ctrl="NORMAL_FV")
        T.copy(dK_ub[4:HALF_BK, 0:STATIC_D], dK_fp32[k_base + i4 : k_base + i4 + (HALF_BK - 4), 0:STATIC_D], l2_cache_ctrl="NORMAL_FV")
    elif meta_ub[5] < T.float32(4.0):
        if meta_ub[8] == T.float32(0.0):
            for r16 in T.serial(HALF_BK // 16):
                _copy_strided_pairs(dK_fp32, dK_ub, pair_u64, pair_u64_offset + r16 * 8, r16 * 16, 8, N_k, ACCUM_DTYPE, True)
        elif meta_ub[6] < T.float32(HALF_BK):
            for r in T.serial(HALF_BK):
                idx_r = idx_ub[sid * HALF_BK + r]
                if idx_r >= 0 and idx_r < S_k_val:
                    T.assume_no_conflict(dK_fp32)
                    T.copy(dK_ub[r, 0:STATIC_D], dK_fp32[k_base + idx_r, 0:STATIC_D], l2_cache_ctrl="NORMAL_FV")
    else:
        for s in T.serial(4):
            r_start = s * SLICE_STEP
            base_idx = sid * HALF_BK + r_start
            if meta_ub[1 + s] == T.float32(0.0):
                is0 = idx_ub[base_idx]
                T.assume_no_conflict(dK_fp32)
                T.copy(
                    dK_ub[r_start : r_start + SLICE_STEP, 0:STATIC_D],
                    dK_fp32[k_base + is0 : k_base + is0 + SLICE_STEP, 0:STATIC_D],
                    l2_cache_ctrl="NORMAL_FV",
                )
            elif meta_ub[8] == T.float32(0.0):
                for sub8 in T.serial(SLICE_STEP // 8):
                    _copy_strided_pairs(
                        dK_fp32, dK_ub, pair_u64, pair_u64_offset + (r_start // 2) + sub8 * 4, r_start + sub8 * 8, 4, N_k, ACCUM_DTYPE, True
                    )
            else:
                for j in T.serial(SLICE_STEP):
                    idx_j = idx_ub[base_idx + j]
                    if idx_j >= 0 and idx_j < S_k_val:
                        T.assume_no_conflict(dK_fp32)
                        T.copy(dK_ub[r_start + j, 0:STATIC_D], dK_fp32[k_base + idx_j, 0:STATIC_D], l2_cache_ctrl="NORMAL_FV")


@T.macro
def _vector_relu_dw_da(A_ub, idx_ub, dI_ub, w_scaled_ub, dw_ub, dA_nz_ub, S_k_val, scale):
    """Fused 256B SIMD stage: scale, ReLU mask, dW reduction, and compact-NZ BF16 dA packing."""
    with T.SimdVF():
        full32 = S.pset(32, "PAT_ALL")
        one32 = S.pset(32, "PAT_VL1")
        b16 = S.pset(16, "PAT_VL128")
        zero_f = S.vdup(T.float32(0.0), "float32", full32)

        idx_e, idx_o = S.vld2(idx_ub[0], "DINTLV_B32")
        valid_e = S.pand(S.vcmps(idx_e, T.int32(0), full32, op="ge"), S.vcmps(idx_e, S_k_val, full32, op="lt"), full32)
        valid_o = S.pand(S.vcmps(idx_o, T.int32(0), full32, op="ge"), S.vcmps(idx_o, S_k_val, full32, op="lt"), full32)

        di_e_raw, di_o_raw = S.vld2(dI_ub[0], "DINTLV_B32")
        di_e = S.vsel(di_e_raw, zero_f, valid_e)
        di_o = S.vsel(di_o_raw, zero_f, valid_o)

        da_ptr = S.make_ubuf_ptr(T.access_ptr(dA_nz_ub[0, 0], "w", ROWS + 1, BK), DTYPE)
        for r in T.unroll(ROWS):
            a_e_raw, a_o_raw = S.vld2(A_ub[r, 0], "DINTLV_B32")
            a_e = S.vmuls(a_e_raw, scale, full32)
            a_o = S.vmuls(a_o_raw, scale, full32)

            vp_e = S.pand(S.vcmps(a_e, T.float32(0.0), full32, op="gt"), valid_e, full32)
            vp_o = S.pand(S.vcmps(a_o, T.float32(0.0), full32, op="gt"), valid_o, full32)

            dw_inc = S.vadd(
                S.vcadd(S.vmul(a_e, di_e, vp_e, mode="MODE_ZEROING"), full32),
                S.vcadd(S.vmul(a_o, di_o, vp_o, mode="MODE_ZEROING"), full32),
                one32,
            )
            S.vsts(dw_ub[r], S.vadd(S.vld(dw_ub[r], "BRC_B32"), dw_inc, one32), one32, "ONEPT_B32")

            ws = S.vld(w_scaled_ub[r], "BRC_B32")
            da_e_bf16 = S.vcvt(S.vmul(ws, di_e, vp_e, mode="MODE_ZEROING"), DTYPE, full32, sat=False, part=0)
            da_o_bf16 = S.vcvt(S.vmul(ws, di_o, vp_o, mode="MODE_ZEROING"), DTYPE, full32, sat=False, part=1)
            da_merged = S.vor(T.reinterpret(da_e_bf16, "uint16x128"), T.reinterpret(da_o_bf16, "uint16x128"), b16)
            da_ptr = S.vsstb(T.reinterpret(da_merged, "bfloat16x128"), da_ptr, T.int32(((ROWS + 1) << 16) | 1), b16, update=True)


# ---------------------------------------------------------------------------
# Core Cooperative-Gather Lightning Indexer Sparse Backward Kernel
# ---------------------------------------------------------------------------

def build_lightning_indexer_sparse_bwd_kernel(
    H: int = STATIC_H,
    D: int = STATIC_D,
    K: int = STATIC_K,
    *,
    num_cores: int = 32,
):
    """Build the Ascend 950 TileLang PrimFunc for Lightning Indexer Sparse Backward.

    Parameters
    ----------
    H, D, K : int
        Static DeepSeek-V4.1-Flash dimensions (``H=32, D=128, K=512``).
    num_cores : int
        Persistent AI Core grid size (``28``, ``32`` [default], or ``36``).
    """
    if H != STATIC_H:
        raise ValueError(f"v1 kernel locks H={STATIC_H} (DeepSeek-V4.1-Flash), got H={H}")
    if D != STATIC_D:
        raise ValueError(f"v1 kernel locks D={STATIC_D} (DeepSeek-V4.1-Flash), got D={D}")
    if K != STATIC_K:
        raise ValueError(f"v1 kernel locks K={STATIC_K} (DeepSeek-V4.1-Flash), got K={K}")
    if num_cores <= 0:
        raise ValueError(f"num_cores must be positive, got {num_cores}")

    N_q = T.dynamic("N_q")
    N_k = T.dynamic("N_k")

    @T.macro
    def analyze_idx_contiguity_coop(idx_ub, dI_ub, meta_ub, pair_ub, sid, S_k_val, k_base):
        """Fused 256B SimdVF: pair-sort 128 slots, pack all 64 pairs, write meta_ub[0..11]."""
        with T.SimdVF():
            full32 = S.pset(32, "PAT_ALL")
            one32 = S.pset(32, "PAT_VL1")
            pair_m = S.pset(32, "PAT_VL32")
            zero_f = S.vdup(T.float32(0.0), "float32", full32)
            one_f = S.vdup(T.float32(1.0), "float32", full32)

            # Broadcast slice bases BEFORE in-place pair-sort stores (zero UB RAW hazard).
            v_b4 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 4], "BRC_B32"), T.int32(-4), full32)
            v_b1 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 16], "BRC_B32"), T.int32(-16), full32)
            v_b2 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 32], "BRC_B32"), T.int32(-32), full32)
            v_b3 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 48], "BRC_B32"), T.int32(-48), full32)
            v_g0_base = S.vadds(S.vld(idx_ub[32], "BRC_B32"), T.int32(-32), full32)
            v_g1_base = S.vadds(S.vld(idx_ub[80], "BRC_B32"), T.int32(-16), full32)

            sx0, lo_x0, hi_x0 = _pair_sort_chunk(idx_ub, dI_ub, 0, S_k_val)
            sx1, lo_x1, hi_x1 = _pair_sort_chunk(idx_ub, dI_ub, 64, S_k_val)

            # Pack all 64 (k_base + lo, hi - lo) pairs into pair_ub[0:128].
            pk0, _ = S.vintlv(S.vadds(lo_x0, k_base, full32), S.vsub(hi_x0, lo_x0, full32))
            pk1, _ = S.vintlv(S.vadds(lo_x1, k_base, full32), S.vsub(hi_x1, lo_x1, full32))
            S.vsts(pair_ub[0], pk0, full32, "NORM_B32")
            S.vsts(pair_ub[64], pk1, full32, "NORM_B32")

            # Scatter metadata meta_ub[0..8] for [sid*64 : +64].
            is_sid0 = S.vcmps(S.vdup(sid, "int32", full32), T.int32(0), full32, op="eq")
            v_iota, m0, m_lt32, m1 = _write_scatter_meta(
                S.vsel(sx0, sx1, is_sid0),
                S.vsel(lo_x0, lo_x1, is_sid0),
                S.vsel(hi_x0, hi_x1, is_sid0),
                v_b4, v_b1, v_b2, v_b3, meta_ub, S_k_val,
            )

            # Cooperative AIV gather metadata meta_ub[9..11] for [32+sid*48 : +48] from registers.
            val_s0 = S.pand(S.vcmps(sx0, T.int32(0), full32, op="ge"), S.vcmps(sx0, S_k_val, full32, op="lt"), full32)
            val_s1 = S.pand(S.vcmps(sx1, T.int32(0), full32, op="ge"), S.vcmps(sx1, S_k_val, full32, op="lt"), full32)
            diff0, diff1 = S.vsub(sx0, v_iota, full32), S.vsub(sx1, v_iota, full32)
            m_ge32, m_ge16 = S.pnot(m_lt32, full32), S.pnot(m0, full32)
            m_lt8 = S.vcmps(v_iota, T.int32(8), full32, op="lt")
            m_p8_31 = S.pxor(pair_m, m_lt8, full32)

            bval_g0 = S.vadd(S.vcadd(S.vsel(zero_f, one_f, val_s0), m_ge32), S.vcadd(S.vsel(zero_f, one_f, val_s1), m0), one32)
            bctg_g0 = S.vadd(
                S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(diff0, v_g0_base, m_ge32, op="eq"), val_s0, m_ge32)), m_ge32),
                S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(diff1, S.vadds(v_g0_base, T.int32(64), full32), m0, op="eq"), val_s1, m0)), m0),
                one32,
            )
            bdup_g0 = S.vadd(
                S.vcadd(S.vsel(one_f, zero_f, S.vcmp(lo_x0, hi_x0, m1, op="eq")), m1),
                S.vcadd(S.vsel(one_f, zero_f, S.vcmp(lo_x1, hi_x1, m_lt8, op="eq")), m_lt8),
                one32,
            )
            bval_g1 = S.vcadd(S.vsel(zero_f, one_f, val_s1), m_ge16)
            bctg_g1 = S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(diff1, v_g1_base, m_ge16, op="eq"), val_s1, m_ge16)), m_ge16)
            bdup_g1 = S.vcadd(S.vsel(one_f, zero_f, S.vcmp(lo_x1, hi_x1, m_p8_31, op="eq")), m_p8_31)

            bval_g = S.vsel(bval_g0, bval_g1, is_sid0)
            S.vsts(meta_ub[9], S.vsel(bctg_g0, bctg_g1, is_sid0), one32, "ONEPT_B32")
            S.vsts(meta_ub[10], S.vadd(bval_g, S.vsel(bdup_g0, bdup_g1, is_sid0), one32), one32, "ONEPT_B32")
            S.vsts(meta_ub[11], bval_g, one32, "ONEPT_B32")

    @T.macro
    def gather_tile_coop(K_gm, k_base, idx_ub, meta_ub, pair_u64, K_ub, sid, S_k_val):
        """Pure-MTE2 AIV gather of 48 rows [32+sid*48 : +48] into K_ub[0:48] (zero PIPE_V sync)."""
        row_off = R_AIC + sid * R_AIV
        pair_off = row_off >> 1
        if meta_ub[9] == T.float32(0.0):
            i0 = idx_ub[row_off]
            T.copy(K_gm[k_base + i0 : k_base + i0 + R_AIV, 0:D], K_ub[0:R_AIV, 0:D], l2_cache_ctrl="NORMAL_FV")
        elif meta_ub[10] == T.float32(0.0):
            for r16 in T.serial(R_AIV // 16):
                _copy_strided_pairs(K_gm, K_ub, pair_u64, pair_off + r16 * 8, r16 * 16, 8, N_k, DTYPE, False)
        elif meta_ub[11] >= T.float32(R_AIV) and S_k_val >= R_AIV:
            # All-invalid slice: fill K_ub with finite rows in 1 burst (masked out by dA=0).
            T.assume(k_base + R_AIV <= N_k)
            T.copy(K_gm[k_base : k_base + R_AIV, 0:D], K_ub[0:R_AIV, 0:D], l2_cache_ctrl="NORMAL_FV")
        else:
            for r in T.serial(R_AIV):
                idx_r = idx_ub[row_off + r]
                s_r = T.if_then_else(idx_r >= 0 and idx_r < S_k_val, idx_r, 0)
                T.assume(k_base + s_r < N_k)
                T.copy(K_gm[k_base + s_r, 0:D], K_ub[r, 0:D], l2_cache_ctrl="NORMAL_FV")

    @T.macro
    def copy_k_to_l1(K_gm, K_l1, gm_row, l1_row, n_rows):
        """Bounds-proved GM->L1 ND2NZ copy (T.assume required for non-zero L1 row slices)."""
        T.assume(gm_row >= 0)
        T.assume(gm_row + n_rows <= N_k)
        T.copy(K_gm[gm_row : gm_row + n_rows, 0:D], K_l1[l1_row : l1_row + n_rows, 0:D], l2_cache_ctrl="NORMAL_FV")

    @T.macro
    def aic_gather_k_to_l1(K_gm, Indices, Indices_u64, K_l1, q_idx, k_off, k_base, S_k_val):
        """Direct AIC GM->L1 ND2NZ gather of rows [0:32] from preloaded DCache."""
        T.assume(q_idx >= 0)
        T.assume(q_idx < N_q)
        pb0 = k_off >> 1
        f0 = T.alloc_var("int32", init=Indices[q_idx, k_off + 0])
        f4 = T.alloc_var("int32", init=Indices[q_idx, k_off + 4])
        mode = T.alloc_var("int32", init=0)  # 0=strided, 1=32-row burst, 2=4+28 burst, 3=all_neg1
        if (
            f0 >= 0 and f0 + 4 <= S_k_val and f4 >= 0 and f4 + (R_AIC - 4) <= S_k_val
            and Indices[q_idx, k_off + 1] == f0 + 1
            and Indices[q_idx, k_off + 2] == f0 + 2
            and Indices[q_idx, k_off + 3] == f0 + 3
        ):
            mode = T.if_then_else(f4 == f0 + 4, 1, 2)
            for c2 in T.serial((R_AIC - 4) // 2):
                ev = T.Cast("uint64", T.Cast("uint32", f4 + c2 * 2))
                od = T.Cast("uint64", T.Cast("uint32", f4 + c2 * 2 + 1))
                if Indices_u64[q_idx, pb0 + 2 + c2] != (ev | (od << T.uint64(32))):
                    mode = 0
        elif f0 < 0 and f4 < 0 and S_k_val >= R_AIC:
            mode = 3
            for c2 in T.serial(R_AIC // 2):
                if Indices_u64[q_idx, pb0 + c2] != T.uint64(0xFFFFFFFFFFFFFFFF):
                    mode = 0

        if mode == 1:
            copy_k_to_l1(K_gm, K_l1, k_base + f0, 0, R_AIC)
        elif mode == 2:
            copy_k_to_l1(K_gm, K_l1, k_base + f0, 0, 4)
            copy_k_to_l1(K_gm, K_l1, k_base + f4, 4, R_AIC - 4)
        elif mode == 3:
            copy_k_to_l1(K_gm, K_l1, k_base, 0, R_AIC)
        else:
            for p in T.serial(R_AIC // 2):
                r = p * 2
                u64 = Indices_u64[q_idx, pb0 + p]
                # Store into int32 vars so arithmetic bounds analysis cannot mis-fold
                # Cast(int32, uint64) >= 0 to True when a slot holds -1 (0xFFFFFFFF).
                a0 = T.alloc_var("int32", init=T.Cast("int32", u64 & T.uint64(0xFFFFFFFF)))
                a1 = T.alloc_var("int32", init=T.Cast("int32", u64 >> T.uint64(32)))
                lo = T.alloc_var("int32", init=T.min(a0, a1))
                hi = T.alloc_var("int32", init=T.max(a0, a1))
                if lo >= 0 and hi < S_k_val and hi > lo:
                    # Inline (hi - lo) * D keeps stride bound to lo/hi under AutoSchedule.
                    kp = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", hi - lo) * D, 1), DTYPE, data=K_gm.data)
                    T.assume(k_base + lo >= 0)
                    T.assume(k_base + lo < N_k)
                    T.copy(kp[k_base + lo, 0:2, 0:D], K_l1[r : r + 2, 0:D], l2_cache_ctrl="NORMAL_FV")
                else:
                    s0 = T.alloc_var("int32", init=T.if_then_else(a0 >= 0 and a0 < S_k_val, a0, 0))
                    s1 = T.alloc_var("int32", init=T.if_then_else(a1 >= 0 and a1 < S_k_val, a1, 0))
                    copy_k_to_l1(K_gm, K_l1, k_base + s0, r + 0, 1)
                    copy_k_to_l1(K_gm, K_l1, k_base + s1, r + 1, 1)

    @T.prim_func
    def main_lightning_indexer_bwd(
        Q: T.Tensor((N_q, H, D), DTYPE),
        K_gm: T.Tensor((N_k, D), DTYPE),
        W: T.Tensor((N_q, H), ACCUM_DTYPE),
        Indices: T.Tensor((N_q, K), "int32"),
        dI: T.Tensor((N_q, K), ACCUM_DTYPE),
        dQ: T.Tensor((N_q, H, D), DTYPE),
        dK_fp32: T.Tensor((N_k, D), ACCUM_DTYPE),
        dW: T.Tensor((N_q, H), ACCUM_DTYPE),
        S_q_val: T.int32,
        S_k_val: T.int32,
        scale: T.float32,
    ):
        Indices_u64 = T.view(Indices, shape=(N_q, K // 2), dtype="uint64")
        with T.MixedKernel(num_cores, sids=2) as (bx, sid):
            # L1 / L0 buffers
            Q_l1 = T.alloc_l1((H, D), DTYPE)
            K_l1 = T.alloc_l1((BK, D), DTYPE)
            dA_l1 = T.alloc_l1((H, BK), DTYPE)
            a1_l0 = T.alloc_l0a((H, D), DTYPE)
            a2_l0 = T.alloc_l0a((H, BK), DTYPE)
            a3_l0 = T.alloc_l0a((BK, H), DTYPE)
            b1_l0 = T.alloc_l0b((BK, D), DTYPE)
            b2_l0 = T.view(b1_l0, shape=(D, BK))
            b3_l0 = T.alloc_l0b((D, H), DTYPE)
            A_l0c = T.alloc_l0c((H, BK), ACCUM_DTYPE)
            dQ_l0c = T.alloc_l0c((H, D), ACCUM_DTYPE)
            dK_l0c = T.alloc_l0c((BK, D), ACCUM_DTYPE)

            # UB buffers per AIV
            K_ub = T.alloc_shared((R_AIV, D), DTYPE)
            A_ub = T.alloc_shared((ROWS, BK), ACCUM_DTYPE)
            dK_ub = T.alloc_shared((HALF_BK, D), ACCUM_DTYPE)
            idx_ub = T.alloc_shared((128,), "int32")
            meta_ub = T.alloc_shared((64,), ACCUM_DTYPE)
            pair_ub = T.alloc_shared((128,), "int32")
            pair_u64 = T.view(pair_ub, shape=(64,), dtype="uint64")
            dI_ub = T.alloc_shared((BK,), ACCUM_DTYPE)
            w_ub = T.alloc_shared((64,), ACCUM_DTYPE)
            w_scaled_ub = T.alloc_shared((64,), ACCUM_DTYPE)
            dw_ub = T.alloc_shared((64,), ACCUM_DTYPE)
            dw_out_ub = T.alloc_shared((64,), ACCUM_DTYPE)
            dA_store_ub = T.alloc_shared((ROWS + 1, BK), DTYPE)
            T.annotate_layout({dA_store_ub: make_ascend_compact_nz_layout(dA_store_ub)})

            T.annotate_buffer_versions(
                {
                    Q_l1: 4, K_l1: 4, a1_l0: 1, b3_l0: 1, dQ_l0c: 1,
                    w_ub: 4, w_scaled_ub: 1, dw_ub: 1, dw_out_ub: 2,
                    b1_l0: (1, "auto"), dA_l1: 2,
                    a2_l0: 2, a3_l0: 2, A_l0c: 2, dK_l0c: 2,
                    K_ub: 2, A_ub: 2, dK_ub: 2, dA_store_ub: 2,
                    idx_ub: 8, meta_ub: 8, pair_ub: 8, dI_ub: 8,
                }
            )

            q_per_core = T.alloc_var("int32", init=N_q // num_cores)
            q_rem = T.alloc_var("int32", init=N_q % num_cores)
            q_start = T.alloc_var("int32", init=bx * q_per_core + T.min(bx, q_rem))
            q_count = T.alloc_var("int32", init=q_per_core + T.if_then_else(bx < q_rem, 1, 0))
            total_tiles = T.alloc_var("int32", init=q_count * NUM_K_TILES)
            is_single_batch = T.alloc_var("int32", init=T.if_then_else(N_q == S_q_val, 1, 0))

            for step in T.Pipelined(total_tiles, num_stages=5, annotations={"enable_offset": True}):
                qi = step >> TK_SHIFT
                tk = step & TK_MASK
                q_idx = q_start + qi
                k_off = tk * BK
                k_base = T.if_then_else(is_single_batch == 1, 0, (q_idx // S_q_val) * S_k_val)

                with T.Stage(0):
                    if tk == 0:
                        T.copy(Q[q_idx, 0:H, 0:D], Q_l1, l2_cache_ctrl="NOTALLOC_DROP")
                        T.copy(W[q_idx, sid * ROWS : (sid + 1) * ROWS], w_ub[0:ROWS], l2_cache_ctrl="NOTALLOC_DROP")
                    for cl in T.unroll(R_AIC // 16):
                        T.call_extern("handle", "asc_datacache_preload", T.address_of(Indices_u64[q_idx, k_off >> 1]), T.int64(cl * 64))
                    T.copy(Indices[q_idx, k_off : k_off + BK], idx_ub[0:BK], l2_cache_ctrl="NORMAL_FV")
                    T.copy(dI[q_idx, k_off : k_off + BK], dI_ub[0:BK], l2_cache_ctrl="NOTALLOC_DROP")
                    analyze_idx_contiguity_coop(idx_ub, dI_ub, meta_ub, pair_ub, sid, S_k_val, k_base)

                with T.Stage(1):
                    # Single-iter loops keep multi-branch AIC/AIV gathers atomic under AutoSchedule.
                    for _once_aic in T.serial(T.min(1, S_k_val)):
                        aic_gather_k_to_l1(K_gm, Indices, Indices_u64, K_l1, q_idx, k_off, k_base, S_k_val)
                    for _once_aiv in T.serial(T.min(1, S_k_val)):
                        gather_tile_coop(K_gm, k_base, idx_ub, meta_ub, pair_u64, K_ub, sid, S_k_val)

                with T.Stage(2):
                    if tk == 0:
                        T.copy(Q_l1, a1_l0)
                    T.dual_copy(K_ub, K_l1[R_AIC:BK, 0:D])
                    # Single-iter scope groups unit_flag_ctrl=3 Load+GEMM+FixPipe for AutoSchedule.
                    for _ in range(1):
                        T.copy(K_l1, b1_l0)
                        T.gemm(a1_l0, b1_l0, A_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(A_l0c, A_ub, unit_flag_ctrl=3)

                with T.Stage(3):
                    if tk == 0:
                        T.copy(Q_l1, b3_l0, transpose=True)
                        _init_query_state(w_ub, w_scaled_ub, dw_ub, scale)

                    _vector_relu_dw_da(A_ub, idx_ub, dI_ub, w_scaled_ub, dw_ub, dA_store_ub, S_k_val, scale)
                    T.dual_copy(dA_store_ub[0:ROWS, 0:BK], dA_l1)

                    for _ in range(1):
                        T.copy(dA_l1, a3_l0, transpose=True)
                        T.gemm(a3_l0, b3_l0, dK_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(dK_l0c, dK_ub, unit_flag_ctrl=3)

                    for _ in range(1):
                        T.copy(dA_l1, a2_l0)
                        T.copy(K_l1, b2_l0, transpose=True)
                        T.gemm(a2_l0, b2_l0, dQ_l0c, transpose_B=True, clear_accum=(tk == 0))

                    if tk == NUM_K_TILES - 1:
                        T.copy(dQ_l0c, dQ[q_idx, 0:H, 0:D], l2_cache_ctrl="NOTALLOC_CI")
                        with T.SimdVF():
                            m16 = S.pset(32, "PAT_VL16")
                            S.vsts(dw_out_ub[0], S.vld(dw_ub[0], "NORM"), m16, "NORM_B32")

                with T.Stage(4):
                    T.set_atomic("add", ACCUM_DTYPE)
                    for _once in T.serial(T.min(1, S_k_val)):
                        _scatter_dk_tile(dK_fp32, dK_ub, k_base, idx_ub, meta_ub, pair_u64, sid * (HALF_BK // 2), sid, S_k_val, N_k)
                    T.set_atomic_none()
                    if tk == NUM_K_TILES - 1:
                        T.copy(dw_out_ub[0:ROWS], dW[q_idx, sid * ROWS : (sid + 1) * ROWS], l2_cache_ctrl="NOTALLOC_CI")

    return main_lightning_indexer_bwd


# ---------------------------------------------------------------------------
# Pure-SIMD Auxiliary Kernels (Zero & FP32->BF16 Cast)
# ---------------------------------------------------------------------------

def build_zero_fp32_kernel(D: int = STATIC_D, *, num_cores: int = 32, tile_rows: int = 64):
    """Pure-SIMD TileLang zeroing kernel for ``dk_fp32 [N_k, D]`` with L2 pre-warming."""
    N_k = T.dynamic("N_k")
    num_aiv = num_cores * 2
    assert D == STATIC_D

    @T.prim_func
    def zero_fp32(buf: T.Tensor((N_k, D), "float32")):
        with T.Kernel(num_aiv) as bx:
            ub = T.alloc_shared((tile_rows, D), "float32")
            with T.SimdVF():
                full32 = S.pset(32, "PAT_ALL")
                z = S.vdup(T.float32(0.0), "float32", full32)
                for r in range(tile_rows):
                    S.vsts(ub[r, 0], z, full32, "NORM_B32")
                    S.vsts(ub[r, 64], z, full32, "NORM_B32")

            rows_per_core = N_k // num_aiv
            rem = N_k % num_aiv
            r_start = bx * rows_per_core + T.min(bx, rem)
            r_count = rows_per_core + T.if_then_else(bx < rem, 1, 0)
            n_chunks = T.ceildiv(r_count, tile_rows)
            for c in T.serial(n_chunks):
                off = r_start + c * tile_rows
                valid = T.min(tile_rows, r_start + r_count - off)
                # NORMAL_FV pre-allocates dk_fp32 into the 128 MB L2 cache before atomic scatter.
                T.copy(ub[0:valid, 0:D], buf[off : off + valid, 0:D], l2_cache_ctrl="NORMAL_FV")

    return zero_fp32


def build_cast_fp32_to_bf16_kernel(D: int = STATIC_D, *, num_cores: int = 32, tile_rows: int = 64):
    """Pure-SIMD TileLang FP32->BF16 cast kernel for ``dk_fp32 -> dk_bf16``."""
    N_k = T.dynamic("N_k")
    num_aiv = num_cores * 2
    assert D == STATIC_D

    @T.prim_func
    def cast_fp32_to_bf16(
        src: T.Tensor((N_k, D), "float32"),
        dst: T.Tensor((N_k, D), "bfloat16"),
    ):
        with T.Kernel(num_aiv) as bx:
            src_ub = T.alloc_shared((tile_rows, D), "float32")
            dst_ub = T.alloc_shared((tile_rows, D), "bfloat16")

            rows_per_core = N_k // num_aiv
            rem = N_k % num_aiv
            r_start = bx * rows_per_core + T.min(bx, rem)
            r_count = rows_per_core + T.if_then_else(bx < rem, 1, 0)
            n_chunks = T.ceildiv(r_count, tile_rows)

            for c in T.Pipelined(n_chunks, num_stages=2):
                off = r_start + c * tile_rows
                valid = T.min(tile_rows, r_start + r_count - off)
                T.copy(src[off : off + valid, 0:D], src_ub[0:valid, 0:D], l2_cache_ctrl="NOTALLOC_DROP")
                with T.SimdVF():
                    full32 = S.pset(32, "PAT_ALL")
                    full16 = S.pset(16, "PAT_ALL")
                    for r in range(tile_rows):
                        e, o = S.vld2(src_ub[r, 0], "DINTLV_B32")
                        bf_e = S.vcvt(e, "bfloat16", full32, sat=False, part=0)
                        bf_o = S.vcvt(o, "bfloat16", full32, sat=False, part=1)
                        merged = S.vor(
                            T.reinterpret(bf_e, "uint16x128"),
                            T.reinterpret(bf_o, "uint16x128"),
                            full16,
                        )
                        S.vsts(dst_ub[r, 0], T.reinterpret(merged, "bfloat16x128"), full16, "NORM_B16")
                T.copy(dst_ub[0:valid, 0:D], dst[off : off + valid, 0:D], l2_cache_ctrl="NOTALLOC_CI")

    return cast_fp32_to_bf16


# ---------------------------------------------------------------------------
# Compilation Cache & Public Python API
# ---------------------------------------------------------------------------

_COMPILE_COUNT = 0


def get_compile_count() -> int:
    """Return how many times the cached main kernel builder has compiled a kernel."""
    return _COMPILE_COUNT


def reset_compile_cache() -> None:
    """Clear all compiled kernel caches and reset the compile counter."""
    global _COMPILE_COUNT
    _get_compiled_kernel.cache_clear()
    _get_compiled_zero_kernel.cache_clear()
    _get_compiled_cast_kernel.cache_clear()
    _COMPILE_COUNT = 0


@lru_cache(maxsize=8)
def _get_compiled_kernel(H: int, D: int, K: int, num_cores: int):
    global _COMPILE_COUNT
    _COMPILE_COUNT += 1
    prim_func = build_lightning_indexer_sparse_bwd_kernel(H=H, D=D, K=K, num_cores=num_cores)
    return tilelang.compile(prim_func, target="ascend", out_idx=[])


@lru_cache(maxsize=8)
def _get_compiled_zero_kernel(D: int, num_cores: int):
    return tilelang.compile(build_zero_fp32_kernel(D=D, num_cores=num_cores), target="ascend", out_idx=[])


@lru_cache(maxsize=8)
def _get_compiled_cast_kernel(D: int, num_cores: int):
    return tilelang.compile(build_cast_fp32_to_bf16_kernel(D=D, num_cores=num_cores), target="ascend", out_idx=[])


def lightning_indexer_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    dI: torch.Tensor,
    scale: float = 1.0,
    dk_workspace: Optional[torch.Tensor] = None,
    *,
    accumulate_dk: bool = False,
    num_cores: int = 32,
    use_tilelang_aux: bool = True,
    dq_out: Optional[torch.Tensor] = None,
    dk_out: Optional[torch.Tensor] = None,
    dw_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1-Flash Sparse Lightning Indexer Backward on Ascend 950.

    Args:
        q: ``[B, S_q, H, D]``, ``bfloat16``, contiguous (static ``H=32, D=128``).
        k: ``[B, S_k, D]``, ``bfloat16``, contiguous.
        w: ``[B, S_q, H]``, ``float32``, contiguous.
        indices: ``[B, S_q, K]``, ``int32``, contiguous (static ``K=512``, values in ``[0, S_k)`` or ``-1``).
        dI: ``[B, S_q, K]``, ``float32``, contiguous (static ``K=512``).
        scale: Optional dot-product scale ``alpha`` (default ``1.0``).
        dk_workspace: Optional ``[B, S_k, D]`` ``float32`` workspace buffer for atomic ``dK`` accumulation.
        accumulate_dk: If ``True`` and ``dk_workspace`` is provided, accumulate into ``dk_workspace``
            without zeroing it first (supports cross-layer ``dK`` accumulation).
        num_cores: Persistent AI Core count (``28``, ``32`` [default], or ``36``).
        use_tilelang_aux: Use pure-SIMD TileLang kernels to zero ``dk_workspace`` and cast ``dk_fp32 -> bf16``.
        dq_out / dk_out / dw_out: Optional pre-allocated output tensors.

    Returns:
        ``(dq, dk, dw)`` with shapes ``[B, S_q, H, D]`` (``bf16``), ``[B, S_k, D]`` (``bf16``),
        and ``[B, S_q, H]`` (``fp32``).
    """
    if q.ndim != 4:
        raise ValueError(f"Expected q to be 4D [B, S_q, H, D], got {tuple(q.shape)}")
    B, S_q, H, D = q.shape
    if k.ndim != 3 or k.shape[0] != B or k.shape[2] != D:
        raise ValueError(f"Expected k shape [B={B}, S_k, D={D}], got {tuple(k.shape)}")
    S_k = k.shape[1]
    if w.shape != (B, S_q, H):
        raise ValueError(f"Expected w shape {(B, S_q, H)}, got {tuple(w.shape)}")
    if indices.ndim != 3 or indices.shape[:2] != (B, S_q):
        raise ValueError(f"Expected indices shape [B={B}, S_q={S_q}, K], got {tuple(indices.shape)}")
    K_dim = indices.shape[2]
    if dI.shape != (B, S_q, K_dim):
        raise ValueError(f"Expected dI shape {(B, S_q, K_dim)}, got {tuple(dI.shape)}")

    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise TypeError(f"v1 requires q/k bfloat16, got q={q.dtype}, k={k.dtype}")
    if w.dtype != torch.float32 or dI.dtype != torch.float32:
        raise TypeError(f"v1 requires w/dI float32, got w={w.dtype}, dI={dI.dtype}")
    if indices.dtype != torch.int32:
        raise TypeError(f"v1 requires indices int32, got {indices.dtype}")

    q = q.contiguous()
    k = k.contiguous()
    w = w.contiguous()
    indices = indices.contiguous()
    dI = dI.contiguous()

    N_q = B * S_q
    N_k = B * S_k

    if dq_out is None:
        dq = torch.empty((B, S_q, H, D), dtype=torch.bfloat16, device=q.device)
    else:
        assert dq_out.shape == (B, S_q, H, D) and dq_out.dtype == torch.bfloat16 and dq_out.is_contiguous()
        dq = dq_out

    if dw_out is None:
        dw = torch.empty((B, S_q, H), dtype=torch.float32, device=q.device)
    else:
        assert dw_out.shape == (B, S_q, H) and dw_out.dtype == torch.float32 and dw_out.is_contiguous()
        dw = dw_out

    if dk_workspace is None:
        if accumulate_dk:
            raise ValueError("accumulate_dk=True requires an explicit dk_workspace tensor")
        dk_fp32 = torch.empty((B, S_k, D), dtype=torch.float32, device=q.device)
        need_zero = True
    else:
        if dk_workspace.shape != (B, S_k, D) or dk_workspace.dtype != torch.float32 or not dk_workspace.is_contiguous():
            raise ValueError(
                f"dk_workspace must be contiguous float32 with shape {(B, S_k, D)}, "
                f"got shape={tuple(dk_workspace.shape)}, dtype={dk_workspace.dtype}, "
                f"contiguous={dk_workspace.is_contiguous()}"
            )
        dk_fp32 = dk_workspace
        need_zero = not accumulate_dk

    if need_zero:
        if use_tilelang_aux:
            _get_compiled_zero_kernel(D, num_cores)(dk_fp32.view(N_k, D))
        else:
            dk_fp32.zero_()

    kernel = _get_compiled_kernel(H, D, K_dim, num_cores)
    kernel(
        q.view(N_q, H, D),
        k.view(N_k, D),
        w.view(N_q, H),
        indices.view(N_q, K_dim),
        dI.view(N_q, K_dim),
        dq.view(N_q, H, D),
        dk_fp32.view(N_k, D),
        dw.view(N_q, H),
        int(S_q),
        int(S_k),
        float(scale),
    )

    if use_tilelang_aux:
        if dk_out is None:
            dk = torch.empty((B, S_k, D), dtype=torch.bfloat16, device=q.device)
        else:
            assert dk_out.shape == (B, S_k, D) and dk_out.dtype == torch.bfloat16 and dk_out.is_contiguous()
            dk = dk_out
        _get_compiled_cast_kernel(D, num_cores)(dk_fp32.view(N_k, D), dk.view(N_k, D))
    else:
        dk = dk_fp32.to(torch.bfloat16)
        if dk_out is not None:
            dk_out.copy_(dk)
            dk = dk_out

    return dq, dk, dw
