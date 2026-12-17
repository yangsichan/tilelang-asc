"""Dynamic-shape paged sparse GQA kernels for Ascend 950.

Provides two TileLang Ascend kernels:
  - ``qgroup_schedule_program``: device-side compact schedule builder for long
    contexts (``columns > FUSED_MAX_COLS``), packing ``(count, mult)`` per Q-group.
  - ``attention_qtile_program``: Q-tiled sparse GQA kernel supporting BF16, FP16,
    and hybrid native FP8-QK / BF16-PV with in-kernel FP8 output packing.
"""

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

PAGE = 128
DIM = 128
KV_HEADS = 2
GROUP = 16
HEADS = KV_HEADS * GROUP
SCALE = DIM**-0.5
FUSED_MAX_COLS = 32
COMPACT_LUT_COLS = 64


def qgroup_schedule_program(topk, cores, q_tile=4):
    """Dynamic-shape NPU schedule kernel for compact mode (columns > FUSED_MAX_COLS).

    Packs ``(valid_token_count, vote_multiplicity)`` into ``GPacked = count + (mult << 8)``.
    Uses an O(1) UB lookup table for ``columns <= 64`` and falls back to linear scan above 64.
    """
    batch = T.dynamic("batch")
    total_q = T.dynamic("total_q")
    columns = T.dynamic("columns")
    cu_len = T.dynamic("cu_len")
    g_rows = T.dynamic("g_rows")
    blocks = cores * 2
    max_u_pad = ((q_tile * topk + 7) // 8) * 8

    @T.prim_func
    def main(
        Idx: T.Tensor((KV_HEADS, total_q, topk), "int32"),
        Table: T.Tensor((batch, columns), "int32"),
        Cu: T.Tensor((cu_len,), "int32"),
        Seq: T.Tensor((batch,), "int32"),
        Prefix: T.Tensor((batch,), "int32"),
        GPages: T.Tensor((g_rows, max_u_pad), "int32"),
        GPacked: T.Tensor((g_rows, max_u_pad, q_tile), "int32"),
        GLen: T.Tensor((g_rows, 8), "int32"),
        pages: T.int32,
        max_q: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            ub_idx = T.alloc_shared((q_tile, topk), "int32")
            ub_table = T.alloc_shared((COMPACT_LUT_COLS,), "int32")
            ub_packed = T.alloc_shared((max_u_pad, q_tile), "int32")
            ub_logical = T.alloc_shared((max_u_pad,), "int32")
            ub_pages = T.alloc_shared((max_u_pad,), "int32")
            ub_len = T.alloc_shared((8,), "int32")
            ub_pos = T.alloc_shared((COMPACT_LUT_COLS,), "int32")

            q_groups = T.ceildiv(max_q, q_tile)
            num_groups = batch * KV_HEADS * q_groups
            prev_req = T.alloc_var("int32", init=-1)
            req_start = T.alloc_var("int32", init=0)
            req_end = T.alloc_var("int32", init=0)
            seq_len = T.alloc_var("int32", init=0)
            pref = T.alloc_var("int32", init=0)

            for it in T.serial(T.ceildiv(T.max(0, num_groups - bx), blocks)):
                g = bx + it * blocks
                qg = g % q_groups
                kh = (g // q_groups) % KV_HEADS
                req = g // (q_groups * KV_HEADS)
                base_off = qg * q_tile

                if req != prev_req:
                    if columns <= COMPACT_LUT_COLS:
                        n_cols = T.min(columns, COMPACT_LUT_COLS)
                        T.copy(Table[req, :n_cols], ub_table[:n_cols])
                    req_start = Cu[req]
                    req_end = Cu[req + 1]
                    seq_len = Seq[req]
                    pref = Prefix[req]
                    prev_req = req

                base_tok = req_start + base_off
                u_len = T.alloc_var("int32", init=0)
                if base_tok < req_end:
                    T.fill(ub_packed, 0)
                    if base_tok + q_tile <= req_end:
                        T.copy(Idx[kh, base_tok : base_tok + q_tile, :], ub_idx)
                    else:
                        for qi in T.unroll(q_tile):
                            tok_i = T.min(base_tok + qi, req_end - 1)
                            T.copy(Idx[kh, tok_i, :], ub_idx[qi, :])

                    if columns <= COMPACT_LUT_COLS:
                        T.fill(ub_pos, -1)
                        for qi in T.serial(q_tile):
                            tok = base_tok + qi
                            if tok < req_end:
                                vis = T.max(0, T.min(seq_len, pref + base_off + qi + 1))
                                np_q = T.ceildiv(vis, PAGE)
                                ns_q = T.min(topk, np_q)
                                max_col_q = T.min(np_q, columns)
                                for s in T.serial(ns_q):
                                    lg = ub_idx[qi, s]
                                    if lg >= 0 and lg < max_col_q:
                                        pg = ub_table[lg]
                                        if pg >= 0 and pg < pages:
                                            found = ub_pos[lg]
                                            if found >= 0:
                                                old = ub_packed[found, qi]
                                                if old == 0:
                                                    ub_packed[found, qi] = T.max(0, T.min(PAGE, vis - lg * PAGE)) + 256
                                                else:
                                                    ub_packed[found, qi] = old + 256
                                            else:
                                                pos = u_len
                                                ub_pos[lg] = pos
                                                ub_pages[pos] = pg
                                                ub_packed[pos, qi] = T.max(0, T.min(PAGE, vis - lg * PAGE)) + 256
                                                u_len = u_len + 1
                    else:
                        for qi in T.serial(q_tile):
                            tok = base_tok + qi
                            if tok < req_end:
                                vis = T.max(0, T.min(seq_len, pref + base_off + qi + 1))
                                np_q = T.ceildiv(vis, PAGE)
                                ns_q = T.min(topk, np_q)
                                max_col_q = T.min(np_q, columns)
                                for s in T.serial(ns_q):
                                    lg = ub_idx[qi, s]
                                    if lg >= 0 and lg < max_col_q:
                                        pg = Table[req, lg]
                                        if pg >= 0 and pg < pages:
                                            found = T.alloc_var("int32", init=-1)
                                            for u in T.serial(u_len):
                                                if ub_logical[u] == lg:
                                                    found = u
                                            if found >= 0:
                                                old = ub_packed[found, qi]
                                                if old == 0:
                                                    ub_packed[found, qi] = T.max(0, T.min(PAGE, vis - lg * PAGE)) + 256
                                                else:
                                                    ub_packed[found, qi] = old + 256
                                            else:
                                                pos = u_len
                                                ub_logical[pos] = lg
                                                ub_pages[pos] = pg
                                                ub_packed[pos, qi] = T.max(0, T.min(PAGE, vis - lg * PAGE)) + 256
                                                u_len = u_len + 1

                ub_len[0] = u_len
                T.copy(ub_pages, GPages[g, :])
                T.copy(ub_packed, GPacked[g, :, :])
                T.copy(ub_len, GLen[g, :])

    return main


def attention_qtile_program(
    topk,
    k_strides,
    v_strides,
    cores,
    scale=SCALE,
    compute_dtype="bfloat16",
    out_dtype=None,
    q_tile=4,
    *,
    compact=False,
    qk_dtype=None,
):
    """Dynamic-shape Q-tiled sparse GQA kernel for Ascend 950.

    Supports BF16/FP16 unified KV paths as well as hybrid native FP8-QK / BF16-PV
    with in-kernel FP8 output packing.
    """
    if q_tile not in (4, 8):
        raise ValueError(f"q_tile must be 4 or 8, got {q_tile}")
    if out_dtype is None:
        out_dtype = compute_dtype
    if qk_dtype is None:
        qk_dtype = compute_dtype

    fused_sched = not compact
    hybrid_fp8 = (qk_dtype == "float8_e4m3fn") and (compute_dtype != "float8_e4m3fn")
    out_is_fp8 = out_dtype == "float8_e4m3fn"
    M = q_tile * GROUP  # 64 (q_tile=4) or 128 (q_tile=8)
    rows = M // 2  # 32 or 64 rows per AIV (= q_tile * 8 heads)
    half_group = GROUP // 2  # 8 heads per AIV
    stat_pitch = 8
    blocks = cores
    max_u_pad = ((q_tile * topk + 7) // 8) * 8 if compact else FUSED_MAX_COLS
    logm_pad = ((topk + 1 + 7) // 8) * 8
    pv_dtype = compute_dtype
    lowest = -3.4028234663852886e38

    batch = T.dynamic("batch")
    total_q = T.dynamic("total_q")
    pages = T.dynamic("pages")
    columns = T.dynamic("columns")
    cu_len = T.dynamic("cu_len")
    g_rows = T.dynamic("g_rows")
    out_jobs = T.dynamic("out_jobs")

    @T.macro
    def _update_one_q_full(score, nz, maximum, denom, alpha, qi, full, one, row_mask, nz_stride):
        """Fast softmax + NZ-pack path for unmasked full pages (cnt == PAGE, mult == 1)."""
        for h in range(half_group):
            r = qi * half_group + h
            s = r * stat_pitch
            v0, v1 = S.vld2(score[r, 0], "DINTLV_B32")
            l0 = S.vmuls(v0, scale)
            l1 = S.vmuls(v1, scale)
            prev = S.vld(maximum[s], "BRC_B32")
            peak = S.vmax(prev, S.vdupv(S.vcmax(S.vmax(l0, l1))))
            factor = S.vexpdif(prev, peak)
            p0 = S.vexpdif(l0, peak, full)
            p1 = S.vexpdif(l1, peak, full)
            page_sum = S.vdupv(S.vcadd(S.vadd(p0, p1, full), full))
            mass = S.vadd(S.vmul(factor, S.vld(denom[s], "BRC_B32")), page_sum)
            S.vsts(maximum[s], peak, one, "ONEPT_B32")
            S.vsts(denom[s], mass, one, "ONEPT_B32")
            S.vsts(alpha[s], factor, one, "ONEPT_B32")
            ev = S.vcvt(p0, pv_dtype, full, sat=False, part=0)
            od = S.vcvt(p1, pv_dtype, full, sat=False, part=1)
            merged = S.vor(T.reinterpret(ev, "uint16x128"), T.reinterpret(od, "uint16x128"), row_mask)
            S.vsstb(T.reinterpret(merged, f"{pv_dtype}x128"), nz[r, 0], nz_stride, row_mask)

    @T.macro
    def _update_one_q_masked(score, nz, maximum, denom, alpha, qi, cnt, bias, full, one, floor, zero, row_mask, nz_stride):
        """Causal-masked and/or duplicate-weighted softmax + NZ-pack path."""
        lo = S.vcmps(S.vci(0, "int32"), cnt, op="lt")
        hi = S.vcmps(S.vci(64, "int32"), cnt, op="lt")
        for h in range(half_group):
            r = qi * half_group + h
            s = r * stat_pitch
            left = S.vsel(S.vadds(S.vmuls(S.vld(score[r, 0]), scale), bias), floor, lo)
            right = S.vsel(S.vadds(S.vmuls(S.vld(score[r, 64]), scale), bias), floor, hi)
            prev = S.vld(maximum[s], "BRC_B32")
            peak = S.vmax(prev, S.vdupv(S.vcmax(S.vmax(left, right))))
            factor = S.vexpdif(prev, peak)
            p0 = S.vsel(S.vexpdif(left, peak, lo), zero, lo)
            p1 = S.vsel(S.vexpdif(right, peak, hi), zero, hi)
            page_sum = S.vdupv(S.vcadd(S.vadd(p0, p1, full), full))
            mass = S.vadd(S.vmul(factor, S.vld(denom[s], "BRC_B32")), page_sum)
            S.vsts(maximum[s], peak, one, "ONEPT_B32")
            S.vsts(denom[s], mass, one, "ONEPT_B32")
            S.vsts(alpha[s], factor, one, "ONEPT_B32")
            lo16 = S.vcvt(p0, pv_dtype, full, sat=False, part=0)
            hi16 = S.vcvt(p1, pv_dtype, full, sat=False, part=0)
            packed_row, _unused = S.vdintlv(lo16, hi16)
            S.vsstb(packed_row, nz[r, 0], nz_stride, row_mask)

    @T.macro
    def _acc_one_q(acc, cur, alpha, qi):
        for h in range(half_group):
            r = qi * half_group + h
            a = S.vld(alpha[r * stat_pitch], "BRC_B32")
            # Keep d=0 and d=64 explicitly unrolled to avoid Bisheng miscompiling
            # `#pragma unroll` loops around non-affine iteration-mode `cur` indexing.
            prev0 = S.vld(acc[r, 0])
            S.vsts(acc[r, 0], S.vadd(S.vmul(prev0, a), S.vld(cur[r, 0])))
            prev1 = S.vld(acc[r, 64])
            S.vsts(acc[r, 64], S.vadd(S.vmul(prev1, a), S.vld(cur[r, 64])))

    @T.prim_func
    def main(
        Q: T.Tensor((total_q, HEADS, DIM), qk_dtype),
        KV: T.StridedTensor((pages, KV_HEADS, PAGE, DIM if hybrid_fp8 else 2 * DIM), k_strides, qk_dtype),
        VBuf: T.StridedTensor((pages, KV_HEADS, PAGE, DIM), v_strides, pv_dtype),
        Idx: T.Tensor((KV_HEADS, total_q, topk), "int32"),
        Table: T.Tensor((batch, columns), "int32"),
        SafeTable: T.Tensor((batch, columns), "int32"),
        Cu: T.Tensor((cu_len,), "int32"),
        Seq: T.Tensor((batch,), "int32"),
        Prefix: T.Tensor((batch,), "int32"),
        LogMult: T.Tensor((logm_pad,), "float32"),
        GPages: T.Tensor((g_rows if compact else 1, max_u_pad if compact else 8), "int32"),
        GPacked: T.Tensor((g_rows if compact else 1, max_u_pad if compact else 8, q_tile), "int32"),
        GLen: T.Tensor((g_rows if compact else 1, 8), "int32"),
        Dest: T.Tensor((out_jobs, GROUP, DIM), out_dtype),
        max_q: T.int32,
    ):
        with T.MixedKernel(blocks) as (bx, sid):
            q = T.alloc_l1((M, DIM), qk_dtype)
            if hybrid_fp8:
                k_bank = T.alloc_l1((1, PAGE, DIM), qk_dtype)
                v_bank = T.alloc_l1((1, PAGE, DIM), pv_dtype)
            else:
                bank = T.alloc_l1((1, PAGE, 2 * DIM), pv_dtype)
            p = T.alloc_l1((M, PAGE), pv_dtype)
            qa = T.alloc_l0a((M, DIM), qk_dtype)
            pa = T.alloc_l0a((M, PAGE), pv_dtype)
            kb = T.alloc_l0b((PAGE, DIM), qk_dtype)
            vb = T.alloc_l0b((PAGE, DIM), pv_dtype)
            score_c = T.alloc_l0c((M, PAGE), "float32")
            pv_c = T.alloc_l0c((M, DIM), "float32")
            score = T.alloc_shared((rows, PAGE), "float32")
            nz = T.alloc_shared((rows + 1, PAGE), pv_dtype)
            T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
            cur = T.alloc_shared((rows, DIM), "float32")
            acc = T.alloc_shared((rows, DIM), "float32")
            maximum = T.alloc_shared((rows * stat_pitch,), "float32")
            denom = T.alloc_shared((rows * stat_pitch,), "float32")
            alpha = T.alloc_shared((rows * stat_pitch + 8,), "float32")
            out = T.alloc_shared((rows, DIM), out_dtype)

            ub_logm = T.alloc_shared((logm_pad,), "float32")
            ub_sched = T.alloc_shared((max_u_pad, q_tile), "int32")

            pa_ver = 2 if q_tile == 4 else 1
            kb_ver = 2 if hybrid_fp8 else 1
            score_ver = 3 if q_tile == 4 else 2
            # k_bank:3 + v_bank:4 + q:1 = 8 MTE1_MTE2 flags (fits 8-flag hardware limit).
            if hybrid_fp8 and fused_sched:
                ub_idx = T.alloc_shared((q_tile, topk), "int32")
                ub_table = T.alloc_shared((FUSED_MAX_COLS,), "int32")
                T.annotate_buffer_versions(
                    {
                        k_bank: 3,
                        v_bank: 4,
                        kb: kb_ver,
                        vb: 1,
                        score_c: 2,
                        pv_c: 2,
                        nz: 2,
                        p: 2,
                        pa: pa_ver,
                        score: score_ver,
                        cur: 2,
                        alpha: 2,
                        maximum: 1,
                        denom: 1,
                        acc: 1,
                        out: 1,
                        ub_logm: 1,
                        ub_sched: 1,
                        ub_idx: 1,
                        ub_table: 1,
                    }
                )
            elif hybrid_fp8:
                T.annotate_buffer_versions(
                    {
                        k_bank: 3,
                        v_bank: 4,
                        kb: kb_ver,
                        vb: 1,
                        score_c: 2,
                        pv_c: 2,
                        nz: 2,
                        p: 2,
                        pa: pa_ver,
                        score: score_ver,
                        cur: 2,
                        alpha: 2,
                        maximum: 1,
                        denom: 1,
                        acc: 1,
                        out: 1,
                        ub_logm: 1,
                        ub_sched: 1,
                    }
                )
            elif fused_sched:
                ub_idx = T.alloc_shared((q_tile, topk), "int32")
                ub_table = T.alloc_shared((FUSED_MAX_COLS,), "int32")
                T.annotate_buffer_versions(
                    {
                        bank: 4,
                        kb: 1,
                        vb: 1,
                        score_c: 2,
                        pv_c: 2,
                        nz: 2,
                        p: 2,
                        pa: pa_ver,
                        score: score_ver,
                        cur: 2,
                        alpha: 2,
                        maximum: 1,
                        denom: 1,
                        acc: 1,
                        out: 1,
                        ub_logm: 1,
                        ub_sched: 1,
                        ub_idx: 1,
                        ub_table: 1,
                    }
                )
            else:
                T.annotate_buffer_versions(
                    {
                        bank: 4,
                        kb: 1,
                        vb: 1,
                        score_c: 2,
                        pv_c: 2,
                        nz: 2,
                        p: 2,
                        pa: pa_ver,
                        score: score_ver,
                        cur: 2,
                        alpha: 2,
                        maximum: 1,
                        denom: 1,
                        acc: 1,
                        out: 1,
                        ub_logm: 1,
                        ub_sched: 1,
                    }
                )

            T.copy(LogMult, ub_logm)

            q_groups = T.ceildiv(max_q, q_tile)
            num_groups = batch * KV_HEADS * q_groups
            for it in T.serial(T.ceildiv(T.max(0, num_groups - bx), blocks)):
                g = bx + it * blocks
                qg = g % q_groups
                kh = (g // q_groups) % KV_HEADS
                req = g // (q_groups * KV_HEADS)
                base_off = qg * q_tile
                base_tok = Cu[req] + base_off
                req_end = Cu[req + 1]
                if base_tok < req_end:
                    head = kh * GROUP
                    for qi in T.unroll(q_tile):
                        tok_q = T.min(base_tok + qi, req_end - 1)
                        T.copy(Q[tok_q, head : head + half_group, :], q[qi * half_group : (qi + 1) * half_group, :])
                        T.copy(Q[tok_q, head + half_group : head + GROUP, :], q[rows + qi * half_group : rows + (qi + 1) * half_group, :])
                    T.copy(q, qa)

                    with T.SimdVF():
                        full = S.pset(32)
                        low_v = S.vdup(lowest, "float32")
                        zero_v = S.vdup(0.0, "float32")
                        for blk in T.unroll(rows * stat_pitch // 64):
                            S.vsts(maximum[blk * 64], low_v, full)
                            S.vsts(denom[blk * 64], zero_v, full)
                        T.fill(acc, 0)

                    if fused_sched:
                        T.fill(ub_sched, 0)
                        n_cols = T.min(columns, FUSED_MAX_COLS)
                        T.copy(Table[req, :n_cols], ub_table[:n_cols])
                        if base_tok + q_tile <= req_end:
                            T.copy(Idx[kh, base_tok : base_tok + q_tile, :], ub_idx)
                        else:
                            for qi in T.unroll(q_tile):
                                tok_i = T.min(base_tok + qi, req_end - 1)
                                T.copy(Idx[kh, tok_i, :], ub_idx[qi, :])
                        seq_len = Seq[req]
                        pref = Prefix[req]
                        for qi in T.serial(q_tile):
                            tok = base_tok + qi
                            if tok < req_end:
                                vis = T.max(0, T.min(seq_len, pref + base_off + qi + 1))
                                np_q = T.ceildiv(vis, PAGE)
                                ns_q = T.min(topk, np_q)
                                max_col_q = T.min(np_q, n_cols)
                                for s in T.serial(ns_q):
                                    lg = ub_idx[qi, s]
                                    if lg >= 0 and lg < max_col_q:
                                        pg = ub_table[lg]
                                        if pg >= 0 and pg < pages:
                                            old = ub_sched[lg, qi]
                                            if old == 0:
                                                ub_sched[lg, qi] = T.max(0, T.min(PAGE, vis - lg * PAGE)) + 256
                                            else:
                                                ub_sched[lg, qi] = old + 256
                        valid_q = T.min(q_tile, req_end - base_tok)
                        vis_max = T.max(0, T.min(seq_len, pref + base_off + valid_q))
                        glen = T.min(n_cols, T.ceildiv(vis_max, PAGE))
                    else:
                        T.copy(GPacked[g, :, :], ub_sched)
                        glen = GLen[g, 0]

                    for j in T.Pipelined(glen, num_stages=4, annotations={"enable_offset": True}):
                        page = GPages[g, j] if compact else SafeTable[req, j]
                        if hybrid_fp8:
                            T.copy(KV[page, kh, :, :], k_bank[0, :, :])
                            T.copy(k_bank[0, :, :], kb)
                        else:
                            T.copy(KV[page, kh, :, :], bank[0, :, :])
                            T.copy(bank[0, :, :DIM], kb)
                        T.gemm(qa, kb, score_c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(score_c, score, unit_flag_ctrl=3)

                        with T.SimdVF():
                            full = S.pset(32)
                            one = S.pset(32, "PAT_VL1")
                            floor = S.vdup(lowest, "float32")
                            zero = S.vdup(0.0, "float32")
                            row_mask = S.pset(16, "PAT_VL128")
                            nz_stride = T.int32((rows + 1) << 16)
                            # Unconditional padding writes guarantee write-first liveness for nz/alpha
                            # multi-buffering even when all q_tile slots skip an empty page.
                            S.vsts(alpha[rows * stat_pitch], zero, one, "ONEPT_B32")
                            S.vsstb(
                                S.vcvt(zero, pv_dtype, full, sat=False, part=0),
                                nz[rows, 0],
                                nz_stride,
                                row_mask,
                            )
                            for qi in range(q_tile):
                                pk = ub_sched[j, qi]
                                cnt = pk & 255
                                if cnt > 0:
                                    mult = pk >> 8
                                    if cnt == PAGE and mult == 1:
                                        _update_one_q_full(
                                            score,
                                            nz,
                                            maximum,
                                            denom,
                                            alpha,
                                            qi,
                                            full,
                                            one,
                                            row_mask,
                                            nz_stride,
                                        )
                                    else:
                                        bias = ub_logm[mult]
                                        _update_one_q_masked(
                                            score,
                                            nz,
                                            maximum,
                                            denom,
                                            alpha,
                                            qi,
                                            cnt,
                                            bias,
                                            full,
                                            one,
                                            floor,
                                            zero,
                                            row_mask,
                                            nz_stride,
                                        )
                            S.mem_bar("VST_VLD")

                        T.copy(nz[:rows, :], p[sid * rows : (sid + 1) * rows, :])
                        T.copy(p, pa)
                        if hybrid_fp8:
                            T.copy(VBuf[page, kh, :, :], v_bank[0, :, :])
                            T.copy(v_bank[0, :, :], vb)
                        else:
                            T.copy(bank[0, :, DIM:], vb)
                        T.gemm(pa, vb, pv_c, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(pv_c, cur, unit_flag_ctrl=3)

                        with T.SimdVF():
                            for qi in range(q_tile):
                                if (ub_sched[j, qi] & 255) > 0:
                                    _acc_one_q(acc, cur, alpha, qi)
                            S.mem_bar("VST_VLD")

                    with T.SimdVF():
                        full = S.pset(32)
                        if out_is_fp8:
                            out_bytes = T.view(out, (rows, DIM), dtype="uint8")
                            mask_fp8 = S.pset(8, "PAT_VL128")
                            for r in range(rows):
                                norm = S.vmaxs(S.vld(denom[r * stat_pitch], "BRC_B32"), 1.0)
                                val0 = S.vdiv(S.vld(acc[r, 0]), norm)
                                val1 = S.vdiv(S.vld(acc[r, 64]), norm)
                                fp8lo = S.vcvt(val0, "float8_e4m3fn", full)
                                fp8hi = S.vcvt(val1, "float8_e4m3fn", full)
                                packed_u16, _unused = S.vdintlv(
                                    T.reinterpret(fp8lo, "uint16x128"),
                                    T.reinterpret(fp8hi, "uint16x128"),
                                )
                                S.vsts(out_bytes[r, 0], S.vpack(packed_u16), mask_fp8, "NORM_B8", extent=128)
                        else:
                            for r in range(rows):
                                norm = S.vmaxs(S.vld(denom[r * stat_pitch], "BRC_B32"), 1.0)
                                val0 = S.vdiv(S.vld(acc[r, 0]), norm)
                                S.vsts(out[r, 0], S.vcvt(val0, out_dtype, full), full, "PK_B32")
                                val1 = S.vdiv(S.vld(acc[r, 64]), norm)
                                S.vsts(out[r, 64], S.vcvt(val1, out_dtype, full), full, "PK_B32")

                    for qi in T.unroll(q_tile):
                        tok_out = base_tok + qi
                        if tok_out < req_end:
                            dst = tok_out * KV_HEADS + kh
                            T.copy(
                                out[qi * half_group : (qi + 1) * half_group, :],
                                Dest[dst, sid * half_group : (sid + 1) * half_group, :],
                            )

    return main
