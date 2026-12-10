"""SIMD BF16 ordered-key packing and radix Top-K selection macros."""

import tilelang.ascend.language as T


@T.macro
def pack_ordered_keys(
    score,
    dst,
    row,
    col,
    ids_v,
    limit,
    neg_xor,
    pos_xor,
    zero16,
    is_f16,
    causal,
):
    """Round scores to BF16, map to order-preserving uint16, and store to UB."""
    m16 = T.simd.pset(16)
    m32 = T.simd.pset(32)
    mask = m16 if is_f16 else m32
    if is_f16:
        rounded = T.simd.vcvt(score, "bfloat16", mask=m16, sat=False)
    else:
        rounded = T.simd.vcvt(score, "bfloat16", sat=False)
    words = T.reinterpret(rounded, "uint16x128")
    neg = T.simd.vcmps(T.reinterpret(words, "int16x128"), T.int16(0), m16, "lt")
    ordered = T.simd.vxor(words, T.simd.vsel(neg_xor, pos_xor, neg), m16)
    if causal:
        bound = T.Cast("int16", limit) if is_f16 else limit
        vis = T.simd.vcmps(ids_v, bound, mask, "lt")
        out = T.simd.vsel(ordered, zero16, vis)
    else:
        out = ordered
    store_mode = "NORM_B16" if is_f16 else "PK_B32"
    T.simd.vsts(dst[row, col], out, mask, store_mode)


@T.macro
def _topk_1row(
    packed,
    packed_bytes,
    row,
    visible,
    top,
    out_ids16,
    out_ids32,
    out_vals,
    shard_off,
    src_ids,
    mode,
):
    """Exact 2-pass chistv2 radix Top-K for one row (direct / shard / merge)."""
    hist_len = T.ceildiv(visible, 256) * 256
    with T.SimdVF():
        m8 = T.simd.pset(8)
        mask = T.simd.pset(16)
        length = T.simd.vdup(T.Cast("uint16", hist_len), "uint16", mask)
        left = T.simd.alloc_var("uint16")
        prefix = T.simd.alloc_var("uint16")
        left = T.simd.vdup(T.uint16(top), "uint16", mask)
        prefix = T.simd.vdup(T.uint16(0), "uint16", mask)
        missing = T.simd.vdup(T.uint16(65535), "uint16", mask)
        lo_bins = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
        hi_bins = T.reinterpret(T.simd.vci(128, "int16"), "uint16x128")
        zero8 = T.simd.vdup(T.uint8(0), "uint8", m8)

        for digit in T.Unroll(2, explicit=True):
            first = T.simd.alloc_var("uint16")
            second = T.simd.alloc_var("uint16")
            first = T.simd.vdup(T.uint16(0), "uint16", mask)
            second = T.simd.vdup(T.uint16(0), "uint16", mask)
            hi_raw = T.reinterpret(T.simd.vshrs(prefix, 8, mask), "uint8x256")
            hi_byte = T.simd.vdupv(hi_raw, m8)
            for chunk in T.serial(hist_len // 256):
                low, high = T.simd.vld2(packed_bytes[row, chunk * 512], "DINTLV_B8")
                if digit == 0:
                    T.simd.chistv2(first, high, m8, bin=0)
                    T.simd.chistv2(second, high, m8, bin=1)
                else:
                    matched = T.simd.vcmp(high, hi_byte, m8, "eq")
                    data = T.simd.vsel(low, zero8, matched)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)

            rank = T.simd.vadds(T.simd.vsub(length, left, mask), T.uint16(1), mask)
            k_lo = T.simd.vcmp(first, rank, mask, "ge")
            k_hi = T.simd.vcmp(second, rank, mask, "ge")
            bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, k_hi), k_lo)
            cdf = T.simd.vsel(first, T.simd.vsel(second, missing, k_hi), k_lo)
            bucket = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
            count = T.simd.vdupv(T.simd.vcmin(cdf, mask), mask)
            prefix = T.simd.vor(prefix, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, T.simd.vsub(length, count, mask), mask)

        gpos = T.simd.alloc_var("uint16")
        epos = T.simd.alloc_var("uint16")
        gpos = T.simd.vdup(T.uint16(0), "uint16", mask)
        epos = T.simd.vsub(T.simd.vdup(T.uint16(top), "uint16", mask), left, mask)
        base_off = T.simd.vdup(T.Cast("uint16", shard_off), "uint16", mask)

        for chunk in T.serial(T.ceildiv(visible, 128)):
            key = T.simd.vld(packed[row, chunk * 128], "NORM")
            if mode == "merge":
                ids = T.simd.vld(src_ids[0, chunk * 128], "NORM")
            elif mode == "shard":
                local_ids = T.reinterpret(T.simd.vci(chunk * 128, "int16"), "uint16x128")
                ids = T.simd.vadd(local_ids, base_off, mask)
            else:
                ids = T.reinterpret(T.simd.vci(chunk * 128, "int16"), "uint16x128")

            gt = T.simd.vcmp(key, prefix, mask, "gt")
            eq = T.simd.vcmp(key, prefix, mask, "eq")
            gr = T.reinterpret(T.simd.vusqz(gt, "int16"), "uint16x128")
            er = T.reinterpret(T.simd.vusqz(eq, "int16"), "uint16x128")
            gs = T.simd.vadd(gpos, gr, mask)
            es = T.simd.vadd(epos, er, mask)
            keep = T.simd.pand(eq, T.simd.vcmps(es, T.Cast("uint16", top), mask, "lt"), mask)

            if mode == "shard":
                T.simd.vscatter(key, out_vals[0], gs, gt)
                T.simd.vscatter(key, out_vals[0], es, keep)
                T.simd.vscatter(ids, out_ids16[0, 0], gs, gt)
                T.simd.vscatter(ids, out_ids16[0, 0], es, keep)
            else:
                T.simd.vscatter(ids, out_ids16[0], gs, gt)
                T.simd.vscatter(ids, out_ids16[0], es, keep)

            gt_cnt = T.simd.vcmax(T.simd.vadds(gr, T.uint16(1), gt), mask)
            eq_cnt = T.simd.vcmax(T.simd.vadds(er, T.uint16(1), eq), mask)
            gpos = T.simd.vadd(gpos, T.simd.vdupv(gt_cnt, mask), mask)
            epos = T.simd.vadd(epos, T.simd.vdupv(eq_cnt, mask), mask)

        if mode != "shard":
            T.simd.mem_bar("VST_VLD")
            mask32 = T.simd.pset(32)
            for chunk in T.Unroll(top // 64, explicit=True):
                ids16 = T.simd.vld(out_ids16[chunk * 64], "UNPK_B16")
                ids32 = T.reinterpret(ids16, "int32x64")
                T.simd.vsts(out_ids32[chunk * 64], ids32, mask32, "NORM_B32")


@T.macro
def compact_topk_simd(packed, packed_bytes, row, result16, result, visible, top):
    _topk_1row(
        packed,
        packed_bytes,
        row,
        visible,
        top,
        result16,
        result,
        result16,
        0,
        packed,
        "direct",
    )


@T.macro
def compact_topk_shard_simd(
    packed,
    packed_bytes,
    shard_offset,
    cand_vals,
    cand_ids,
    shard_len,
    top,
):
    _topk_1row(
        packed,
        packed_bytes,
        0,
        shard_len,
        top,
        cand_ids,
        cand_vals,
        cand_vals,
        shard_offset,
        packed,
        "shard",
    )


@T.macro
def compact_topk_merge_simd(
    cand_vals,
    cand_vals_bytes,
    cand_ids,
    result16,
    result,
    total_cands,
    top,
):
    _topk_1row(
        cand_vals,
        cand_vals_bytes,
        0,
        total_cands,
        top,
        result16,
        result,
        result16,
        0,
        cand_ids,
        "merge",
    )


@T.macro
def compact_topk_pair_simd(
    packed,
    packed_bytes,
    row0,
    result16_pair,
    result_pair,
    max_vis,
    top,
):
    """Two-row interleaved radix threshold and dual-issue scatter (row0, row0 + 1)."""
    hist_len = T.ceildiv(max_vis, 256) * 256
    with T.SimdVF():
        m8 = T.simd.pset(8)
        mask = T.simd.pset(16)
        length = T.simd.vdup(T.Cast("uint16", hist_len), "uint16", mask)
        left = T.simd.alloc_local((2,), "uint16")
        prefix = T.simd.alloc_local((2,), "uint16")
        for k in T.Unroll(2, explicit=True):
            left[k] = T.simd.vdup(T.uint16(top), "uint16", mask)
            prefix[k] = T.simd.vdup(T.uint16(0), "uint16", mask)
        missing = T.simd.vdup(T.uint16(65535), "uint16", mask)
        lo_bins = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
        hi_bins = T.reinterpret(T.simd.vci(128, "int16"), "uint16x128")
        zero8 = T.simd.vdup(T.uint8(0), "uint8", m8)

        for digit in T.Unroll(2, explicit=True):
            first = T.simd.alloc_local((2,), "uint16")
            second = T.simd.alloc_local((2,), "uint16")
            hi_b = T.simd.alloc_local((2,), "uint8")
            for k in T.Unroll(2, explicit=True):
                first[k] = T.simd.vdup(T.uint16(0), "uint16", mask)
                second[k] = T.simd.vdup(T.uint16(0), "uint16", mask)
                hi_raw = T.reinterpret(T.simd.vshrs(prefix[k], 8, mask), "uint8x256")
                hi_b[k] = T.simd.vdupv(hi_raw, m8)

            for chunk in T.serial(hist_len // 256):
                lo0, hi0 = T.simd.vld2(packed_bytes[row0, chunk * 512], "DINTLV_B8")
                lo1, hi1 = T.simd.vld2(packed_bytes[row0 + 1, chunk * 512], "DINTLV_B8")
                if digit == 0:
                    T.simd.chistv2(first[0], hi0, m8, bin=0)
                    T.simd.chistv2(first[1], hi1, m8, bin=0)
                    T.simd.chistv2(second[0], hi0, m8, bin=1)
                    T.simd.chistv2(second[1], hi1, m8, bin=1)
                else:
                    d0 = T.simd.vsel(lo0, zero8, T.simd.vcmp(hi0, hi_b[0], m8, "eq"))
                    d1 = T.simd.vsel(lo1, zero8, T.simd.vcmp(hi1, hi_b[1], m8, "eq"))
                    T.simd.chistv2(first[0], d0, m8, bin=0)
                    T.simd.chistv2(first[1], d1, m8, bin=0)
                    T.simd.chistv2(second[0], d0, m8, bin=1)
                    T.simd.chistv2(second[1], d1, m8, bin=1)

            for k in T.Unroll(2, explicit=True):
                rank = T.simd.vadds(T.simd.vsub(length, left[k], mask), T.uint16(1), mask)
                k_lo = T.simd.vcmp(first[k], rank, mask, "ge")
                k_hi = T.simd.vcmp(second[k], rank, mask, "ge")
                bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, k_hi), k_lo)
                cdf = T.simd.vsel(first[k], T.simd.vsel(second[k], missing, k_hi), k_lo)
                bkt = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
                cnt = T.simd.vdupv(T.simd.vcmin(cdf, mask), mask)
                prefix[k] = T.simd.vor(prefix[k], T.simd.vshls(bkt, (1 - digit) * 8, mask), mask)
                left[k] = T.simd.vsub(left[k], T.simd.vsub(length, cnt, mask), mask)

        gpos = T.simd.alloc_local((2,), "uint16")
        epos = T.simd.alloc_local((2,), "uint16")
        for k in T.Unroll(2, explicit=True):
            gpos[k] = T.simd.vdup(T.uint16(0), "uint16", mask)
            epos[k] = T.simd.vsub(T.simd.vdup(T.uint16(top), "uint16", mask), left[k], mask)

        for chunk in T.serial(T.ceildiv(max_vis, 128)):
            ids = T.reinterpret(T.simd.vci(chunk * 128, "int16"), "uint16x128")
            k0 = T.simd.vld(packed[row0, chunk * 128], "NORM")
            k1 = T.simd.vld(packed[row0 + 1, chunk * 128], "NORM")
            gt0 = T.simd.vcmp(k0, prefix[0], mask, "gt")
            eq0 = T.simd.vcmp(k0, prefix[0], mask, "eq")
            gt1 = T.simd.vcmp(k1, prefix[1], mask, "gt")
            eq1 = T.simd.vcmp(k1, prefix[1], mask, "eq")
            gr0 = T.reinterpret(T.simd.vusqz(gt0, "int16"), "uint16x128")
            er0 = T.reinterpret(T.simd.vusqz(eq0, "int16"), "uint16x128")
            gr1 = T.reinterpret(T.simd.vusqz(gt1, "int16"), "uint16x128")
            er1 = T.reinterpret(T.simd.vusqz(eq1, "int16"), "uint16x128")
            gs0 = T.simd.vadd(gpos[0], gr0, mask)
            es0 = T.simd.vadd(epos[0], er0, mask)
            gs1 = T.simd.vadd(gpos[1], gr1, mask)
            es1 = T.simd.vadd(epos[1], er1, mask)
            kp0 = T.simd.pand(eq0, T.simd.vcmps(es0, T.Cast("uint16", top), mask, "lt"), mask)
            kp1 = T.simd.pand(eq1, T.simd.vcmps(es1, T.Cast("uint16", top), mask, "lt"), mask)
            T.simd.vscatter(ids, result16_pair[0, 0], gs0, gt0)
            T.simd.vscatter(ids, result16_pair[1, 0], gs1, gt1)
            T.simd.vscatter(ids, result16_pair[0, 0], es0, kp0)
            T.simd.vscatter(ids, result16_pair[1, 0], es1, kp1)
            gt_c0 = T.simd.vcmax(T.simd.vadds(gr0, T.uint16(1), gt0), mask)
            gt_c1 = T.simd.vcmax(T.simd.vadds(gr1, T.uint16(1), gt1), mask)
            eq_c0 = T.simd.vcmax(T.simd.vadds(er0, T.uint16(1), eq0), mask)
            eq_c1 = T.simd.vcmax(T.simd.vadds(er1, T.uint16(1), eq1), mask)
            gpos[0] = T.simd.vadd(gpos[0], T.simd.vdupv(gt_c0, mask), mask)
            gpos[1] = T.simd.vadd(gpos[1], T.simd.vdupv(gt_c1, mask), mask)
            epos[0] = T.simd.vadd(epos[0], T.simd.vdupv(eq_c0, mask), mask)
            epos[1] = T.simd.vadd(epos[1], T.simd.vdupv(eq_c1, mask), mask)

        T.simd.mem_bar("VST_VLD")
        mask32 = T.simd.pset(32)
        for chunk in T.Unroll(top // 64, explicit=True):
            for k in T.Unroll(2, explicit=True):
                ids16 = T.simd.vld(result16_pair[k, chunk * 64], "UNPK_B16")
                ids32 = T.reinterpret(ids16, "int32x64")
                T.simd.vsts(result_pair[k, chunk * 64], ids32, mask32, "NORM_B32")
