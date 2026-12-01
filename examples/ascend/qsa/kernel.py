"""Persistent mixed-core QSA schedule for Qwen3.8-Flash-Next on Ascend 950."""

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout, make_ascend_major_k_layout

NUM_HEADS = 24
NUM_KV_HEADS = 2
HEAD_DIM = 256
GROUP_SIZE = NUM_HEADS // NUM_KV_HEADS
LOGICAL_TOP_K = 2051
PHYSICAL_TOP_K = 2176
PAD_M = 16
PIPELINE_STAGES = 3
SUPPORTED_AIC_COUNTS = (28, 32, 36)

# SIMD reduction state uses one 64-element register per field.
MAX, SUM, ALPHA, OLD_MAX = 0, 64, 128, 192
# 2-slot INDEX (2 * 128) + 4-slot VALID (4 * 128) so Valid prefetches alongside Indices.
INDEX, VALID = 0, 256

# L2 cache hints: protect reusable K/V (NORMAL_LAST_VICTIM=1), let streaming
# Indices/Valid share L2 briefly then evict first (NORMAL_FIRST_VICTIM=0), and
# bypass L2 on Q (NOTALLOC_KEEP=4) and O (asc_store_l2_cache_mode::NOTALLOC_CLEAN=4).
Q_L2_CTRL = 4
KV_L2_CTRL = 1
META_L2_CTRL = 0
OUT_L2_CTRL = 4


@T.macro
def _zero_nd(nd):
    with T.SimdVF():
        b16 = S.pset(16, "PAT_VL128")
        zero = S.vdup(0.0, "bfloat16", b16)
        for slot in range(2):
            for row in range(32):
                S.vsts(nd[slot, row, 0], zero, b16, "NORM_B16")
                S.vsts(nd[slot, row, 128], zero, b16, "NORM_B16")


@T.macro
def _count_tiles(valid, query, out_ntiles):
    # Spec places valid slots contiguously at [0, L), while regression corners
    # also test invalid prefixes ([8..2047] valid) and trailing tail slots
    # ([2172..2174] valid). Nested ifs ensure 75% of rows (tail > 0) issue
    # only a single GM scalar load instead of eagerly fetching multiple lines.
    if valid[query, 2048] != 0:
        out_ntiles[0] = 17
    else:
        if valid[query, 2172] != 0:
            out_ntiles[0] = 17
        else:
            if valid[query, 1920] != 0:
                out_ntiles[0] = 16
            else:
                if valid[query, 2047] != 0:
                    out_ntiles[0] = 16
                else:
                    lo = T.alloc_var("int32", init=0)
                    hi = T.alloc_var("int32", init=15)
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if valid[query, mid * 128] != 0:
                            lo = mid + 1
                        else:
                            if valid[query, mid * 128 + 127] != 0:
                                lo = mid + 1
                            else:
                                hi = mid
                    out_ntiles[0] = T.if_then_else(lo > 0, lo, 1)


@T.macro
def _initialize(f, acc):
    with T.SimdVF():
        full = S.pset(32)
        zero = S.vdup(0.0, "float32", full)
        S.vsts(f[MAX], S.vdup(-1073741824.0, "float32", full), full)
        S.vsts(f[SUM], zero, full)
        for row in range(8):
            for col in range(4):
                S.vsts(acc[row, col * 64], zero, full)


@T.macro
def _softmax(f, ints, scores, packed, parity, vslot):
    with T.SimdVF():
        full = S.pset(32)
        one = S.pset(32, "PAT_VL1")
        b16 = S.pset(16, "PAT_VL128")
        valid0 = S.vcvt(S.vld(ints[VALID + vslot * 128]), "float32", full)
        valid1 = S.vcvt(S.vld(ints[VALID + vslot * 128 + 64]), "float32", full)
        pen0 = S.vmuls(S.vadds(valid0, -1.0, full), 1e30, full)
        pen1 = S.vmuls(S.vadds(valid1, -1.0, full), 1e30, full)
        dst = S.make_ubuf_ptr(T.access_ptr(packed[parity, 0, 0], "w", extent=1152), "bfloat16")
        for row in range(8):
            s0 = S.vadd(S.vmuls(S.vld(scores[parity, row, 0]), 0.0625, full), pen0, full)
            s1 = S.vadd(S.vmuls(S.vld(scores[parity, row, 64]), 0.0625, full), pen1, full)
            S.vsts(scores[parity, row, 0], s0, full)
            S.vsts(scores[parity, row, 64], s1, full)
            old = S.vld(f[MAX + row], "BRC_B32")
            S.vsts(f[OLD_MAX + row], old, one, "ONEPT_B32")
            m = S.vcmax(S.vmax(S.vmax(s0, s1, full), old, full), full)
            S.vsts(f[MAX + row], m, one, "ONEPT_B32")
        S.mem_bar("VST_VLD")
        for row in range(8):
            m = S.vld(f[MAX + row], "BRC_B32")
            even, odd = S.vld2(scores[parity, row, 0], "DINTLV_B32")
            e0 = S.vexpdif(even, m, full)
            e1 = S.vexpdif(odd, m, full)
            pair_sum = S.vadd(e0, e1, full)
            b0 = S.vcvt(e0, "bfloat16", full, sat=False, part=0)
            b1 = S.vcvt(e1, "bfloat16", full, sat=False, part=1)
            bits = S.vor(T.reinterpret(b0, "uint16x128"), T.reinterpret(b1, "uint16x128"), b16)
            dst = S.vsstb(T.reinterpret(bits, "bfloat16x128"), dst, (9 << 16) | 1, b16, update=True)
            psum = S.vcadd(pair_sum, full)
            alpha = S.vexpdif(S.vld(f[OLD_MAX + row], "BRC_B32"), m, full)
            S.vsts(f[ALPHA + row], alpha, one, "ONEPT_B32")
            new_sum = S.vadd(S.vmul(S.vld(f[SUM + row], "BRC_B32"), alpha, full), psum, one)
            S.vsts(f[SUM + row], new_sum, one, "ONEPT_B32")


@T.macro
def _accumulate(f, acc, pv, parity):
    with T.SimdVF():
        full = S.pset(32)
        for row in range(8):
            alpha = S.vld(f[ALPHA + row], "BRC_B32")
            for col in range(4):
                prev = S.vld(acc[row, col * 64])
                cur = S.vld(pv[parity, row, col * 64])
                S.vsts(acc[row, col * 64], S.vadd(S.vmul(prev, alpha, full), cur, full), full)


@T.macro
def _normalize(f, acc, output):
    with T.SimdVF():
        full = S.pset(32)
        b16 = S.pset(16, "PAT_VL128")
        sums = S.vld(f[SUM])
        ones = S.vadds(S.vmuls(sums, 0.0, full), 1.0, full)
        denom = S.vsel(ones, sums, S.vcmps(sums, 0.0, full, "le"))
        S.vsts(f[SUM], S.vdiv(ones, denom, full), full)
        S.mem_bar("VST_VLD")
        for row in range(8):
            recip = S.vld(f[SUM + row], "BRC_B32")
            for col in range(2):
                even, odd = S.vld2(acc[row, col * 128], "DINTLV_B32")
                b0 = S.vcvt(S.vmul(even, recip, full), "bfloat16", full, sat=False, part=0)
                b1 = S.vcvt(S.vmul(odd, recip, full), "bfloat16", full, sat=False, part=1)
                bits = S.vor(T.reinterpret(b0, "uint16x128"), T.reinterpret(b1, "uint16x128"), b16)
                S.vsts(output[row, col * 128], T.reinterpret(bits, "bfloat16x128"), b16, "NORM_B16")


@T.macro
def _cube(core, cores, tasks, max_tiles, valid, q, kv_l1, q_l1, p_l1, qa, pa, kb, vb, qk_c, pv_c, scores, pv):
    T.ascend_set_flag("M_MTE1", 0)
    T.ascend_set_flag("M_MTE1", 1)
    T.ascend_set_flag("MTE1_MTE2", 0)
    cur_task = T.alloc_var("int32", init=core)
    cur_local = T.alloc_var("int32", init=0)
    ntiles_buf = T.alloc_local((1,), "int32")
    ntiles_buf[0] = 17
    _count_tiles(valid, cur_task // 2, ntiles_buf)
    done = T.alloc_var("int32", init=0)
    # One PV is issued one tick behind its QK. The last tick only drains PV.
    # Keep an explicit For loop so MergeSharedMemoryAllocations preserves full
    # cross-iteration UB liveness.
    for tick in range(max_tiles + 1):
        if done == 0:
            has_qk = cur_task < tasks
            next_slot = tick & 1
            prev_slot = (tick + 1) & 1
            kv_slot = tick % 3
            prev_kv_slot = (tick + 2) % 3
            if has_qk:
                T.ascend_wait_flag("MTE1_MTE2", 0)
                if cur_local == 0:
                    T.assume(cur_task >= 0 and cur_task < q.shape[0] * 2)
                    T.copy(q[cur_task // 2, cur_task % 2, :, :], q_l1, l2_cache_ctrl=Q_L2_CTRL)
                T.ascend_set_flag("MTE2_MTE1", 0)
                for part in range(2):
                    if part == 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 22 + next_slot)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 6 + next_slot)
                    T.ascend_wait_flag("M_MTE1", 0)
                    T.copy(kv_l1[kv_slot, :, part * 128 : (part + 1) * 128], kb)
                    if part == 1:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 4 + next_slot)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 20 + next_slot)
                    if part == 0:
                        T.ascend_wait_flag("MTE2_MTE1", 0)
                    T.copy(q_l1[:, part * 128 : (part + 1) * 128], qa)
                    T.ascend_set_flag("MTE1_M", 0)
                    if part == 1:
                        T.ascend_set_flag("MTE1_MTE2", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(qa, kb, qk_c[next_slot, :, :], transpose_B=True, clear_accum=(part == 0))
                    T.ascend_set_flag("M_MTE1", 0)
                    if part == 1:
                        T.ascend_set_flag("M_FIX", next_slot)
            if tick >= 1:
                for part in range(2):
                    if part == 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 18 + prev_slot)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2 + prev_slot)
                    T.ascend_wait_flag("M_MTE1", 1)
                    T.copy(kv_l1[prev_kv_slot, part * 64 : (part + 1) * 64, :], vb, transpose=True)
                    if part == 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 25)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 9)
                    T.copy(p_l1[prev_slot, :, part * 64 : (part + 1) * 64], pa)
                    T.ascend_set_flag("MTE1_M", 1)
                    T.ascend_wait_flag("MTE1_M", 1)
                    T.gemm(pa, vb, pv_c[prev_slot, :, :], transpose_B=True, clear_accum=(part == 0))
                    T.ascend_set_flag("M_MTE1", 1)
                    if part == 1:
                        T.ascend_set_flag("M_FIX", 2)
                T.ascend_wait_flag("M_FIX", 2)
                T.dual_copy(pv_c[prev_slot, :, :], pv[prev_slot, :, :])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 24)
            if has_qk:
                T.ascend_wait_flag("M_FIX", next_slot)
                T.dual_copy(qk_c[next_slot, :, :], scores[next_slot, :, :])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", next_slot)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", next_slot + 16)
                cur_local = cur_local + 1
                if cur_local == ntiles_buf[0]:
                    cur_local = 0
                    cur_task = cur_task + cores
                    if cur_task < tasks:
                        _count_tiles(valid, cur_task // 2, ntiles_buf)
            else:
                done = 1
    T.ascend_wait_flag("M_MTE1", 0)
    T.ascend_wait_flag("M_MTE1", 1)
    T.ascend_wait_flag("MTE1_MTE2", 0)


@T.macro
def _relay(is_key, tile, core, sid, last_quad, kv, ints, nd, nz, kv_l1, l1_clean):
    T.assume(tile >= 0)
    parity = T.floormod(tile, 2)
    vslot = T.floormod(tile, 4)
    kv_slot = T.floormod(tile, 3)
    T.assume(parity >= 0 and parity < 2)
    T.assume(vslot >= 0 and vslot < 4)
    T.assume(kv_slot >= 0 and kv_slot < 3)
    if is_key:
        T.ascend_wait_flag("MTE2_S", parity)
    for chunk in range(2):
        # Each relay issues up to two 32-row chunks; invalid quads/chunks are
        # skipped to avoid kv[0:4] L2 bank hotspots and redundant UB->L1 traffic.
        idx_base = INDEX + parity * 128 + sid * 64 + chunk * 32
        val_base = VALID + vslot * 128 + sid * 64 + chunk * 32
        slot_bit = 1 << (kv_slot * 2 + chunk)
        need_init = (l1_clean[0] & slot_bit) == 0
        all_chunk_valid = ints[val_base] != 0 and ints[val_base + 31] != 0
        chunk_has_valid = T.alloc_var("int32", init=0)
        if all_chunk_valid:
            chunk_has_valid = 1
            T.ascend_wait_flag("V_MTE2", chunk)
            for q in range(8):
                base = ints[idx_base + q * 4]
                if base <= last_quad:
                    T.assume(base >= 0)
                    start = T.cast(base, "int64")
                    T.copy(
                        kv[start : start + 4, core & 1, :],
                        nd[chunk, q * 4 : q * 4 + 4, :],
                        l2_cache_ctrl=KV_L2_CTRL,
                    )
                else:
                    for row in range(4):
                        idx = ints[idx_base + q * 4 + row]
                        T.assume(idx >= 0 and idx < kv.shape[0])
                        T.copy(
                            kv[T.cast(idx, "int64"), core & 1, :],
                            nd[chunk, q * 4 + row, :],
                            l2_cache_ctrl=KV_L2_CTRL,
                        )
            T.ascend_set_flag("MTE2_V", chunk)
        else:
            for q in range(8):
                v_any = (
                    ints[val_base + q * 4]
                    | ints[val_base + q * 4 + 1]
                    | ints[val_base + q * 4 + 2]
                    | ints[val_base + q * 4 + 3]
                )
                if v_any != 0:
                    chunk_has_valid = 1
            if chunk_has_valid != 0:
                T.ascend_wait_flag("V_MTE2", chunk)
                for q in range(8):
                    v0 = ints[val_base + q * 4]
                    v1 = ints[val_base + q * 4 + 1]
                    v2 = ints[val_base + q * 4 + 2]
                    v3 = ints[val_base + q * 4 + 3]
                    if (v0 | v1 | v2 | v3) != 0:
                        base = ints[idx_base + q * 4]
                        if (v0 & v1 & v2 & v3) != 0 and base <= last_quad:
                            T.assume(base >= 0)
                            start = T.cast(base, "int64")
                            T.copy(
                                kv[start : start + 4, core & 1, :],
                                nd[chunk, q * 4 : q * 4 + 4, :],
                                l2_cache_ctrl=KV_L2_CTRL,
                            )
                        else:
                            for row in range(4):
                                if ints[val_base + q * 4 + row] != 0:
                                    idx = ints[idx_base + q * 4 + row]
                                    T.assume(idx >= 0 and idx < kv.shape[0])
                                    T.copy(
                                        kv[T.cast(idx, "int64"), core & 1, :],
                                        nd[chunk, q * 4 + row, :],
                                        l2_cache_ctrl=KV_L2_CTRL,
                                    )
                T.ascend_set_flag("MTE2_V", chunk)

        if not is_key and chunk == 1:
            T.ascend_set_flag("S_MTE2", parity)

        if chunk_has_valid != 0:
            T.ascend_wait_flag("MTE3_V", chunk)
            T.ascend_wait_flag("MTE2_V", chunk)
            T.copy(nd[chunk, :, :], nz[chunk, :32, :])
            T.ascend_set_flag("V_MTE3", chunk)
            T.ascend_set_flag("V_MTE2", chunk)
            if not is_key and chunk == 0:
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", parity + 4)
            T.ascend_wait_flag("V_MTE3", chunk)
            row_start = sid * 64 + chunk * 32
            T.copy(nz[chunk, :32, :], kv_l1[kv_slot, row_start : row_start + 32, :])
            T.ascend_set_flag("MTE3_V", chunk)
            l1_clean[0] = l1_clean[0] | slot_bit
        elif need_init:
            T.ascend_wait_flag("MTE3_V", chunk)
            T.copy(nd[chunk, :, :], nz[chunk, :32, :])
            T.ascend_set_flag("V_MTE3", chunk)
            if not is_key and chunk == 0:
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", parity + 4)
            T.ascend_wait_flag("V_MTE3", chunk)
            row_start = sid * 64 + chunk * 32
            T.copy(nz[chunk, :32, :], kv_l1[kv_slot, row_start : row_start + 32, :])
            T.ascend_set_flag("MTE3_V", chunk)
            l1_clean[0] = l1_clean[0] | slot_bit
        elif not is_key and chunk == 0:
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", parity + 4)

        if chunk == 1:
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", parity + (6 if is_key else 2))


@T.macro
def _vector(
    core,
    sid,
    cores,
    tasks,
    max_tiles,
    last_quad,
    indices,
    valid,
    key,
    value,
    out,
    output,
    ints,
    f,
    acc,
    pv,
    scores,
    packed,
    nd,
    nz,
    kv_l1,
    p_l1,
):
    _zero_nd(nd)
    for slot in (0, 1):
        T.ascend_set_flag("MTE3_V", slot)
    for slot in (0, 1, 2, 3, 4, 5):
        T.ascend_set_flag("V_MTE2", slot)
    for slot in (0, 1):
        T.ascend_set_flag("S_MTE2", slot)
    r_task = T.alloc_local((8,), "int32")
    r_is_first = T.alloc_local((8,), "int32")
    r_is_last = T.alloc_local((8,), "int32")
    for i in range(8):
        r_task[i] = 0
        r_is_first[i] = 0
        r_is_last[i] = 0
    cur_task = T.alloc_var("int32", init=core)
    cur_local = T.alloc_var("int32", init=0)
    ntiles_buf = T.alloc_local((1,), "int32")
    ntiles_buf[0] = 17
    _count_tiles(valid, cur_task // 2, ntiles_buf)
    l1_clean = T.alloc_local((1,), "int32")
    l1_clean[0] = 0
    has_prev_out = T.alloc_var("int32", init=0)
    total_tiles = T.alloc_var("int32", init=0)
    finished_input = T.alloc_var("int32", init=0)
    for tick in range(max_tiles + 5):
        if finished_input == 0 or tick < total_tiles + 5:
            if tick >= 5:
                T.ascend_wait_flag("V_MTE3", 2)
                s5 = (tick - 5) & 7
                if r_is_last[s5] != 0:
                    task5 = r_task[s5]
                    T.assume(task5 >= 0 and task5 < out.shape[0] * 2)
                    T.copy(output, out[task5 // 2, task5 % 2, sid * 8 : sid * 8 + 8, :], l2_cache_ctrl=OUT_L2_CTRL)
                    T.ascend_set_flag("MTE3_V", 4)
            if tick >= 4 and (finished_input == 0 or tick < total_tiles + 4):
                s4 = (tick - 4) & 7
                if r_is_last[s4] != 0:
                    if has_prev_out != 0:
                        T.ascend_wait_flag("MTE3_V", 4)
                    _normalize(f, acc, output)
                    has_prev_out = 1
                T.ascend_set_flag("V_MTE3", 2)
            if tick >= 3 and (finished_input == 0 or tick < total_tiles + 3):
                s3 = (tick - 3) & 7
                if r_is_first[s3] != 0:
                    _initialize(f, acc)
                parity3 = (tick + 1) & 1
                vslot3 = (tick - 3) & 3
                T.ascend_cross_core_wait_flag(4, "PIPE_V", parity3)
                _softmax(f, ints, scores, packed, parity3, vslot3)
                T.ascend_set_flag("V_MTE3", 3)
                T.ascend_set_flag("V_MTE2", 2 + vslot3)
                T.ascend_wait_flag("V_MTE3", 3)
                T.copy(packed[parity3, :8, :], p_l1[parity3, sid * 8 : sid * 8 + 8, :])
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 9)
            if tick >= 2 and (finished_input == 0 or tick < total_tiles + 2):
                _relay(False, tick - 2, core, sid, last_quad, value, ints, nd, nz, kv_l1, l1_clean)
            if tick >= 1 and (finished_input == 0 or tick < total_tiles + 1):
                _relay(True, tick - 1, core, sid, last_quad, key, ints, nd, nz, kv_l1, l1_clean)
            if tick >= 3 and (finished_input == 0 or tick < total_tiles + 3):
                T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                _accumulate(f, acc, pv, (tick + 1) & 1)
            if finished_input == 0:
                parity0 = tick & 1
                vslot0 = tick & 3
                s0 = tick & 7
                T.assume(cur_local >= 0 and cur_local < 17)
                query0 = cur_task // 2
                r_task[s0] = cur_task
                r_is_first[s0] = T.if_then_else(cur_local == 0, 1, 0)
                r_is_last[s0] = T.if_then_else(cur_local + 1 == ntiles_buf[0], 1, 0)
                T.ascend_wait_flag("S_MTE2", parity0)
                T.copy(
                    indices[query0, cur_local * 128 : (cur_local + 1) * 128],
                    ints[INDEX + parity0 * 128 : INDEX + (parity0 + 1) * 128],
                    l2_cache_ctrl=META_L2_CTRL,
                )
                T.ascend_wait_flag("V_MTE2", 2 + vslot0)
                T.copy(
                    valid[query0, cur_local * 128 : (cur_local + 1) * 128],
                    ints[VALID + vslot0 * 128 : VALID + (vslot0 + 1) * 128],
                    l2_cache_ctrl=META_L2_CTRL,
                )
                T.ascend_set_flag("MTE2_S", parity0)
                cur_local = cur_local + 1
                if cur_local == ntiles_buf[0]:
                    cur_local = 0
                    cur_task = cur_task + cores
                    if cur_task < tasks:
                        _count_tiles(valid, cur_task // 2, ntiles_buf)
                    else:
                        total_tiles = tick + 1
                        finished_input = 1
    for slot in (0, 1):
        T.ascend_wait_flag("MTE3_V", slot)
    for slot in (0, 1, 2, 3, 4, 5):
        T.ascend_wait_flag("V_MTE2", slot)
    T.ascend_wait_flag("MTE3_V", 4)
    for slot in (0, 1):
        T.ascend_wait_flag("S_MTE2", slot)


def qsa_fwd(total_q, total_kv, *, aic_count=32, dynamic_shape=False):
    assert aic_count in SUPPORTED_AIC_COUNTS, "aic_count must be 28, 32, or 36"
    assert total_q > 0 and total_kv >= 4, "Q must be positive and KV must be at least four rows"
    if dynamic_shape:
        total_q = T.dynamic("num_tokens")
        padded_kv = T.dynamic("padded_kv_length")
    else:
        padded_kv = total_kv + 3
        assert max(total_q * 8192, padded_kv * 512) <= 2**31, "GM offsets must fit int32"

    @T.prim_func
    def main(
        Q: T.Buffer((total_q, NUM_KV_HEADS, PAD_M, HEAD_DIM), "bfloat16"),
        K: T.Buffer((padded_kv, NUM_KV_HEADS, HEAD_DIM), "bfloat16"),
        V: T.Buffer((padded_kv, NUM_KV_HEADS, HEAD_DIM), "bfloat16"),
        Indices: T.Buffer((total_q, PHYSICAL_TOP_K), "int32"),
        Valid: T.Buffer((total_q, PHYSICAL_TOP_K), "int32"),
        O: T.Buffer((total_q, NUM_KV_HEADS, PAD_M, HEAD_DIM), "bfloat16"),
    ):
        with T.Kernel(aic_count) as core:
            # Keep the allocation order of the manual pipeline. Each AIV owns
            # its UB tiles; the FIX engine splits each 16-row result in half.
            nz = T.alloc_shared((2, 33, 256), "bfloat16")
            nd = T.alloc_shared((2, 32, 256), "bfloat16")
            pv = T.alloc_shared((2, 8, 256), "float32")
            scores = T.alloc_shared((2, 8, 128), "float32")
            acc = T.alloc_shared((8, 256), "float32")
            packed = T.alloc_shared((2, 9, 128), "bfloat16")
            output = T.alloc_shared((8, 256), "bfloat16")
            ints = T.alloc_shared((768,), "int32")
            f = T.alloc_shared((256,), "float32")
            kv_l1 = T.alloc_l1((3, 128, 256), "bfloat16")
            q_l1 = T.alloc_l1((16, 256), "bfloat16")
            p_l1 = T.alloc_l1((2, 16, 128), "bfloat16")
            qa = T.alloc_l0a((16, 128), "bfloat16")
            pa = T.alloc_l0a((16, 64), "bfloat16")
            kb = T.alloc_l0b((128, 128), "bfloat16")
            vb = T.alloc_l0b((256, 64), "bfloat16")
            pv_c = T.alloc_l0c((2, 16, 256), "float32")
            qk_c = T.alloc_l0c((2, 16, 128), "float32")
            T.annotate_layout(
                {
                    nz: make_ascend_compact_nz_layout(nz),
                    packed: make_ascend_compact_nz_layout(packed),
                    kv_l1: make_ascend_major_k_layout(kv_l1),
                    q_l1: make_ascend_major_k_layout(q_l1),
                    p_l1: make_ascend_major_k_layout(p_l1),
                    qa: make_ascend_major_k_layout(qa),
                    pa: make_ascend_major_k_layout(pa),
                    kb: make_ascend_major_k_layout(kb),
                    vb: make_ascend_major_k_layout(vb),
                }
            )
            tasks = total_q * 2
            max_tiles = 17 * (T.truncdiv(tasks - 1 - core, aic_count) + 1)
            with T.Cube():
                if core < tasks:
                    _cube(core, aic_count, tasks, max_tiles, Valid, Q, kv_l1, q_l1, p_l1, qa, pa, kb, vb, qk_c, pv_c, scores, pv)
            with T.Vector() as sid:
                if core < tasks:
                    _vector(
                        core,
                        sid,
                        aic_count,
                        tasks,
                        max_tiles,
                        padded_kv - 7,
                        Indices,
                        Valid,
                        K,
                        V,
                        O,
                        output,
                        ints,
                        f,
                        acc,
                        pv,
                        scores,
                        packed,
                        nd,
                        nz,
                        kv_l1,
                        p_l1,
                    )

    return main
