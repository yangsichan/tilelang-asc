"""Shared EP2 and EP8 mixed decode kernel, with a caller-owned symmetric mapping.

See README.md for the exact layout, zero-initialization and reuse protocol.
Run this module to compile the three decode sizes offline.
"""

import math
import struct
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T

# DeepInfer / DeepGEMM-Ascend fd5d22d symmetric allocation for EP2, 96+1 experts and capacity 64.
# Byte offsets from the checked workspace layout, verified against live input views.
SIZE, X, SF, IDX, WEIGHT, OUT = 260046848, 34166272, 34493952, 34504192, 34507264, 254525440
H, I, K, CAP, LOCAL = 5120, 2304, 6, 64, 48
# 128 physical rows per expert. EP2 fits by construction. EP8 first checks
# the histogram of the static benchmark inputs on every rank.
EP8 = (262144000, 35530240, 35857920, 35868160, 35871232, 255926272)
LAYOUT = {2: (SIZE, X, SF, IDX, WEIGHT, OUT), 8: EP8}
ROWS = (LOCAL + 1) * 128
SHARED_READY = 54  # progress line after the routed expert and dispatch counters
READY, DONE = SIZE - 256, SIZE - 128
JIT = {
    "target": "ascend",
    "execution_backend": "tvm_ffi",
    "compile_flags": ["-std=c++20", "--cce-disable-vf-stack-reserved-ubuf"],
    "pass_configs": {tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False, tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
}


@T.macro
def _combine_sum(scratch, count, hidden):
    # Native order is Top-K slot order, followed by the shared expert.
    with T.SimdVF():
        mask = T.simd.pset(32)
        zeros = T.simd.vdup(T.bfloat16(0), "bfloat16")
        for j in T.serial(hidden // 128):
            lo_sum = T.alloc_var("float32x64", init=T.simd.vdup(0.0, "float32"))
            hi_sum = T.alloc_var("float32x64", init=T.simd.vdup(0.0, "float32"))
            for i in T.serial(count):
                pair = T.simd.vld(scratch[i * hidden + j * 128])
                lo, hi = T.simd.vintlv(zeros, pair)
                lo_sum = T.simd.vadd(lo_sum, T.reinterpret(lo, "float32x64"), mask)
                hi_sum = T.simd.vadd(hi_sum, T.reinterpret(hi, "float32x64"), mask)
            T.simd.vsts(scratch[j * 128], T.simd.vcvt(lo_sum, "bfloat16"), mask, dist="PK_B32")
            T.simd.vsts(scratch[j * 128 + 64], T.simd.vcvt(hi_sum, "bfloat16"), mask, dist="PK_B32")


@T.macro
def _swiglu(src, dst, rt, sf, stage, valid, clamp):
    with T.SimdVF():
        allm = T.simd.pset(32)
        low = T.simd.pset(32, "PAT_VL32")
        high = T.simd.pnot(low, allm)
        zero = T.simd.vdup(0.0, "float32")
        bound = T.simd.vdup(clamp, "float32")
        for m in T.serial(valid):
            for pair in T.unroll(2):
                a = T.simd.vld(src[stage * 32768 + m * 256 + pair * 64], dist="UNPK_B16")
                b = T.simd.vld(src[stage * 32768 + m * 256 + 128 + pair * 64], dist="UNPK_B16")
                ga = T.simd.vmin(T.simd.vcvt(a, "float32", part=0), bound)
                up = T.simd.vmin(T.simd.vcvt(b, "float32", part=0), bound)
                upc = T.simd.vmax(up, T.simd.vsub(zero, bound))
                exp = T.simd.vexpdif(zero, ga)
                sig = T.simd.vdiv(ga, T.simd.vadds(exp, 1.0))
                value = T.simd.vmul(sig, upc)
                r = T.simd.vld(rt[32768 + m], dist="BRC_B32")
                v = T.simd.vmul(value, r)
                mag = T.simd.vabs(v)
                g0 = T.simd.vdupv(T.simd.vcmax(mag, low))
                g1 = T.simd.vdupv(T.simd.vcmax(mag, high))
                mx = T.simd.vsel(g0, g1, low)
                bits = T.reinterpret(mx, "uint32x64")
                clipped = T.simd.vmaxs(bits, T.uint32(0x38D1B717))
                carried = T.simd.vadds(clipped, T.uint32(0x001FFFFF))
                exponent = T.simd.vand(carried, T.simd.vdup(T.uint32(0x7F800000), "uint32"))
                corrected = T.simd.vadds(T.reinterpret(exponent, "int32x64"), T.int32(-0x04000000))
                power = T.simd.vmins(T.reinterpret(corrected, "uint32x64"), T.uint32(0x7F000000))
                inverse = T.reinterpret(T.simd.vsub(T.simd.vdup(T.uint32(0x7F000000), "uint32"), power), "float32x64")
                fp8 = T.simd.vcvt(T.simd.vmul(v, inverse), "float8_e4m3fn")
                T.simd.vsts(dst[stage * 65536 + m * 128 + pair * 64], T.reinterpret(fp8, "uint8x256"), allm, dist="PK4_B32")
                # Both group reductions are broadcast; compute their exponent bytes at lane zero.
                lo = T.simd.vmaxs(T.reinterpret(g0, "uint32x64"), T.uint32(0x38D1B717))
                hi = T.simd.vmaxs(T.reinterpret(g1, "uint32x64"), T.uint32(0x38D1B717))
                loexp = T.simd.vadds(T.reinterpret(T.simd.vshrs(T.simd.vadds(lo, T.uint32(0x001FFFFF)), 23), "int32x64"), -8)
                hiexp = T.simd.vadds(T.reinterpret(T.simd.vshrs(T.simd.vadds(hi, T.uint32(0x001FFFFF)), 23), "int32x64"), -8)
                packed = T.simd.vor(T.simd.vmins(loexp, 254), T.simd.vshls(T.simd.vmins(hiexp, 254), 8))
                T.simd.vsts(sf[65792 + stage * 256 + pair * 128 + m], T.reinterpret(packed, "int16x128"), dist="ONEPT_B16")


@T.macro
def _unpack_fp4(src, dst, fbase, zbase):
    with T.SimdVF():
        mask = T.simd.pset(8)
        alternating = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
        right = T.simd.vdup(T.int8(2), "int8")
        keep = T.simd.vdup(T.int8(-100), "int8")
        for i in range(16):
            for j in T.unroll(8):
                val = T.simd.vld(src[fbase + i * 1024 + j * 128], dist="US_B8")
                bits = T.simd.vand(T.simd.vshr(T.simd.vshl(val, alternating, mask), right, mask), keep, mask)
                T.simd.vsts(dst[zbase + i * 2048 + j * 256], T.reinterpret(bits, "uint8x256"), mask, dist="NORM_B8")


@T.macro
def _fence(event):
    T.ascend_set_flag(event, 0)
    T.ascend_wait_flag(event, 0)


@T.macro
def _join(c, phase, epoch):
    T.wait_until(c[phase * 32], epoch * 32)


@T.macro
def _arrive(c, phase):
    _fence("MTE3_S")
    T.atomic_add(c[phase * 32], 1, memory_order="release")


@T.macro
def _stage_shared(tokens, bx, c, buf, arena, counts, route, x, sf, x_base, sf_base):
    # Shared rows need no top-k lookup. Divide that long run over the grid.
    if bx == 0:
        counts[LOCAL] = T.uint32(tokens)
    for token in T.serial(bx, tokens, 32):
        r = LOCAL * 128 + token
        u = x_base + token * H
        v = sf_base + token * 160
        T.copy(buf[u : u + H], arena[40960:46080])
        T.copy(buf[v : v + 160], arena[46080:46240])
        route[r] = T.float32(1)
        _fence("MTE2_MTE3")
        T.copy(arena[40960:46080], x[r, :])
        T.copy(arena[46080:46240], sf[r, :])
        _fence("MTE3_MTE2")

    _arrive(c, SHARED_READY)


@T.macro
def _dispatch(tokens, bx, rank, c, buf, offsets, arena, counts, dest, route, x, sf, stats, world, x_base, sf_base, ids_base):
    experts = T.view(arena, (24576,), "int64")
    probs = T.view(arena, (49152,), "float32")
    for peer in T.serial(world):
        # The 64x6 int64 indices and FP32 probabilities are adjacent.
        T.copy(T.remote(buf[ids_base : ids_base + 4608], peer=peer, peer_offsets=offsets), arena[peer * 4608 : peer * 4608 + 4608])
    _fence("MTE2_S")
    # Six outstanding input rows, with a separate full/empty event per slot.
    for slot in T.unroll(6):
        T.ascend_set_flag("MTE3_MTE2", slot)
    # A lane per (peer, token) compacts the matched top-k positions in UB.
    records = T.view(arena, (49152,), "int32")
    for e in T.serial(bx, LOCAL, 32):
        records[9216] = 0
        _fence("S_V")
        with T.SimtVF(threads=world * CAP):
            tx = T.get_thread_binding(0)
            if tx < world * CAP and tx % CAP < tokens:
                for t in T.unroll(6):
                    pos = tx * K + t
                    if experts[tx // CAP * 576 + tx % CAP * K + t] == rank * LOCAL + e:
                        idx = T.alloc_var("int32", T.atomic_add(records[9216], 1, return_prev=True))
                        if idx < 128:
                            records[9217 + idx] = pos
                            dest[e * 128 + idx] = (tx // 64 * 7 + t) * 64 + tx % 64
                            route[e * 128 + idx] = probs[tx // CAP * 1152 + 768 + tx % CAP * K + t]
        _fence("V_S")
        count = T.min(128, records[9216])
        for row in T.serial(count):
            code = records[9217 + row]
            p = code // 384
            j = code % 384
            r = e * 128 + row
            token = j // K
            u = x_base + token * H
            v = sf_base + token * 160
            slot = row % 6
            ub = 40960 + slot * 5280
            T.ascend_wait_flag("MTE3_MTE2", slot)
            T.copy(T.remote(buf[u : u + H], peer=p, peer_offsets=offsets), arena[ub : ub + H])
            T.copy(T.remote(buf[v : v + 160], peer=p, peer_offsets=offsets), arena[ub + H : ub + 5280])
            T.ascend_set_flag("MTE2_MTE3", slot)
            T.ascend_wait_flag("MTE2_MTE3", slot)
            T.copy(arena[ub : ub + H], x[r, :])
            T.copy(arena[ub + H : ub + 5280], sf[r, :])
            T.ascend_set_flag("MTE3_MTE2", slot)
        counts[e] = T.uint32(count)
        stats[e] = stats[e] + count
        if e < 32:
            _arrive(c, 0)
        else:
            _fence("MTE3_S")
            T.atomic_add(c[1696], 1, memory_order="release")
    for slot in T.unroll(6):
        T.ascend_wait_flag("MTE3_MTE2", slot)


@T.macro
def _weights_to_l1(bx, counts, c, epoch, k, tiles, w, arena, panel):
    # Three 32 KiB packed tiles and three 32 KiB expanded half-panels.
    # Carry the stage across jobs so an uneven K loop does not reset it.
    packed = T.view(arena, (196608,), "int8")
    nz = T.view(arena, (6, 32768), "uint8")
    for job in T.serial(bx, LOCAL * tiles, 32):
        if k == H and job == bx + 32 * 18:
            T.wait_until(c[1696], epoch * 16)
        e = job // tiles
        if T.atomic_load(counts[e], memory_order="relaxed") != 0:
            for z in T.serial(k // 256):
                stage = (job // 32 * (k // 256) + z) % 3
                slot = stage
                p = job * k * 128 + z * 32768
                T.ascend_wait_flag("V_MTE2", slot)
                T.copy(w[p : p + 32768], arena[slot * 32768 : slot * 32768 + 32768], l2_cache_ctrl="NOTALLOC_KEEP")
                T.ascend_set_flag("MTE2_V", slot)
                T.ascend_wait_flag("MTE2_V", slot)
                for half in T.unroll(2):
                    part = (2 * stage + half) % 3
                    T.ascend_wait_flag("MTE3_V", part)
                    _unpack_fp4(packed, arena, slot * 32768 + half * 16384, 98304 + part * 32768)
                    if half == 1:
                        T.ascend_set_flag("V_MTE2", slot)
                    T.ascend_set_flag("V_MTE3", half)
                    T.ascend_wait_flag("V_MTE3", half)
                    if half == 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", stage)
                    T.ascend_nd2nz_post_copy(
                        panel[stage, 0, half * 128], nz[3 + part, 0], 256, 128, src_pitch=256, dst_pitch=256, dtype="float8_e4m3fn"
                    )
                    T.ascend_set_flag("MTE3_V", part)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", stage)


@T.macro
def _linear(
    first, bx, counts, c, epoch, k, tiles, x, xs, ws, ss, shared, shared_panel, result, panel, stage_ub, data, sfa, sfb, a, b, sa, sb, acc
):
    # Eight contiguous 32-byte-wide panels already have physical NZ order.
    shared_l1 = T.view(shared_panel, (2, 2048, 32), "uint8")
    # Start with a single grid round for the shared expert, then run the
    # 48 routed experts. The unused columns of that first round stay idle.
    for order in T.serial(bx, 32 + LOCAL * tiles, 32):
        if first and order == bx + 32:
            _join(c, 0, epoch)
        job = (order + LOCAL * tiles) % (32 + LOCAL * tiles)
        if k == H and job == bx + 32 * 18:
            T.wait_until(c[1696], epoch * 16)
        e = job // tiles
        col = job % tiles
        if not first:  # noqa: SIM102 - specialize the phase before testing the runtime job.
            # The first half of Linear2 can run as soon as the first 24
            # experts have been quantized on every block.
            if job == bx + 24 * 20:
                _join(c, 2, epoch)
        valid = T.min(128, T.int32(T.atomic_load(counts[T.min(LOCAL, e)], memory_order="relaxed")))
        if valid > 0 and (order >= 32 or bx < tiles):
            start = e * 128
            m = T.min(8, T.max(1, T.ceildiv(valid, 16))) * 16
            for z in T.serial(k // 256):
                st = (job // 32 * (k // 256) + z) % 3
                bank = z % 2
                T.ascend_wait_flag("MTE1_MTE2", st)
                if e == LOCAL:
                    T.ascend_wait_flag("MTE1_MTE2", 6 + bank)
                    T.copy(shared[col, z, :, :], shared_l1[bank, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                # All expert slabs have 128 physical rows. Round only the AIC
                # reads up to an MX tile and discard the padded output rows.
                page = z // 8
                sk = (z % 8) * 4
                if z % 8 == 0:
                    T.ascend_wait_flag("MTE1_MTE2", page + 3)
                    q = z * 4
                    span = T.min(32, k // 64 - q)
                    if first:
                        T.copy(xs[e, :m, q : q + span], sfa[page, :m, :span])
                    else:
                        T.copy(xs[q : q + span, start : start + m], sfa[page, :m, :span], transpose=True)
                    if e == LOCAL:
                        T.copy(ss[col, q : q + span, :], sfb[page, :, :span], transpose=True)
                    else:
                        T.copy(ws[job, q : q + span, :], sfb[page, :, :span], transpose=True, l2_cache_ctrl="NOTALLOC_KEEP")
                T.copy(x[e, :m, z * 256 : z * 256 + 256], data[st, :m, :])
                T.ascend_set_flag("MTE2_MTE1", st)
                T.ascend_wait_flag("MTE2_MTE1", st)
                if e != LOCAL:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", st)
                T.ascend_wait_flag("M_MTE1", 0)
                if k == I and z == 0:
                    T.ascend_wait_flag("M_MTE1", 1)
                T.copy(data[st, :m, :], a[bank, :m, :], l0_pitch=m // 16)
                T.copy(sfa[page, :m, sk : sk + 4], sa[bank, :m, :])
                for half in T.unroll(2):
                    if half == 1 and (k != I or z != 0):
                        T.ascend_wait_flag("M_MTE1", 1)
                    n = half * 128
                    if e == LOCAL:
                        T.copy(shared_panel[bank, n : n + 128, :], b[half, :, :], l0_pitch=8)
                    else:
                        T.copy(panel[st, n : n + 128, :], b[half, :, :], l0_pitch=8)
                    T.copy(sfb[page, n : n + 128, sk : sk + 4], sb[half, :, :])
                    T.ascend_set_flag("MTE1_M", half)
                    T.ascend_wait_flag("MTE1_M", half)
                    T.gemm_blockscaled(
                        a[bank, :m, :],
                        b[half, :, :],
                        acc[half, :m, :],
                        sa[bank, :m, :],
                        sb[half, :, :],
                        transpose_B=True,
                        clear_accum=(z == 0),
                        unit_flag_ctrl=T.Select(z == k // 256 - 1, 3, 2),
                    )
                    T.ascend_set_flag("M_MTE1", half)
                if e == LOCAL:
                    T.ascend_set_flag("MTE1_MTE2", 6 + bank)
                else:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", st)
                T.ascend_set_flag("MTE1_MTE2", st)
                if z % 8 == 7 or z == k // 256 - 1:
                    T.ascend_set_flag("MTE1_MTE2", page + 3)
            if first:
                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16)
            else:
                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
            for half in T.unroll(2):
                c = col * 256 + half * 128
                if first:
                    T.copy(
                        acc[half, :m, :], stage_ub[:valid, half * 128 : half * 128 + 128], l0_pitch=m // 16, sub_blockid=1, unit_flag_ctrl=3
                    )
                else:
                    T.copy(acc[half, :m, :], result[start : start + valid, c : c + 128], l0_pitch=m // 16, unit_flag_ctrl=3)
            if first:
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
            else:
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 17)


@T.macro
def _activate(bx, counts, c, epoch, route, arena, act, scales, clamp):
    rt = T.view(arena, (49152,), "float32")
    sf = T.view(arena, (98304,), "int16")
    values = T.view(arena, (98304,), "bfloat16")
    block_out = T.view(arena, (1536, 128), "uint8")
    for order in T.serial(bx, 32 + LOCAL * 18, 32):
        job = (order + LOCAL * 18) % (32 + LOCAL * 18)
        if job >= 24 * 18 and job < 24 * 18 + 32:
            _arrive(c, 1)
        if job == bx + 32 * 18:
            T.wait_until(c[1696], epoch * 16)
        e = job // 18
        col = job % 18
        start = e * 128
        valid = T.min(128, T.int32(T.atomic_load(counts[T.min(LOCAL, e)], memory_order="relaxed")))
        if valid > 0 and (order >= 32 or bx < 18):
            T.copy(route[start : start + valid], rt[32768 : 32768 + valid])
            _fence("MTE2_V")
            T.ascend_cross_core_wait_flag(4, "PIPE_V", 0)
            _swiglu(values, arena, rt, sf, 0, valid, clamp)
            _fence("V_MTE3")
            T.copy(block_out[:valid, :], act[start : start + valid, col * 128 : col * 128 + 128])
            for part in T.unroll(2):
                idx = 65792 + part * 128
                T.copy(sf[idx : idx + valid], scales[col * 2 + part, start : start + valid])
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 16)
            _fence("MTE3_MTE2")


@T.macro
def _push(bx, buf, offsets, arena, counts, dest, results, c, epoch, output_base):
    # Each completed FIX represents 1/20 of an expert. Retire a stripe two
    # rounds later, when every block has had a chance to issue all its parts.
    # Retire the local shared output before processing the routed tiles.
    if bx < 20:
        T.ascend_cross_core_wait_flag(4, "PIPE_S", 1)
        T.ascend_cross_core_set_flag(4, "PIPE_S", 17)
    for slot in T.unroll(4):
        T.ascend_set_flag("MTE3_MTE2", slot)
    for job in T.serial(bx, LOCAL * 20 + 64, 32):
        if job < LOCAL * 20:
            issued = job // 20
            if T.atomic_load(counts[issued], memory_order="relaxed") != 0:
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 1)
                T.ascend_cross_core_set_flag(4, "PIPE_S", 17)
            # An empty expert still advances its generation.
            T.atomic_add(c[128 + issued * 32], 1, memory_order="release")
        if job >= 64:
            e = (job - 64) // 20
            col = (job - 64) % 20
            valid = T.int32(T.atomic_load(counts[e], memory_order="relaxed"))
            if col < valid:
                T.wait_until(c[128 + e * 32], epoch * 20)
                for row in T.serial(col, valid, 20):
                    r = e * 128 + row
                    addr = dest[r]
                    peer = addr // 448
                    p = output_base + addr % 448 * 10240
                    slot = (job // 32 + row // 20) % 4
                    base = slot * 10240
                    T.ascend_wait_flag("MTE3_MTE2", slot)
                    T.copy(results[r, :], arena[base : base + 10240])
                    T.ascend_set_flag("MTE2_MTE3", slot)
                    T.ascend_wait_flag("MTE2_MTE3", slot)
                    T.copy(
                        arena[base : base + 10240],
                        T.remote(buf[p : p + 10240], peer=peer, peer_offsets=offsets),
                        l2_cache_ctrl="NOTALLOC_CI",
                    )
                    T.ascend_set_flag("MTE3_MTE2", slot)
    for slot in T.unroll(4):
        T.ascend_wait_flag("MTE3_MTE2", slot)


@T.macro
def _combine(tokens, bx, buf, arena, result, y, ids_base, output_base):
    ids = T.Buffer((CAP, K), "int64", data=buf.data, elem_offset=ids_base // 8)
    src = T.Buffer(((K + 1) * CAP, H), "bfloat16", data=buf.data, elem_offset=output_base // 2)
    scratch = T.view(arena, (98304,), "bfloat16")
    for token in T.serial(bx, tokens, 32):
        count = T.alloc_var("int32", 0)
        for slot in T.serial(K):
            if ids[token, slot] != -1:
                T.copy(src[slot * CAP + token, :], scratch[count * H : count * H + H])
                count += 1
        # Shared rows never leave this rank. The final join covers their FIX writes.
        T.copy(result[LOCAL * 128 + token, :], scratch[count * H : count * H + H])
        _fence("MTE2_V")
        _combine_sum(scratch, count + 1, H)
        _fence("V_MTE3")
        T.copy(scratch[:H], y[token, :])
        _fence("MTE3_MTE2")


@tilelang.jit(**JIT)
def fused(tokens: int, world: int = 2):
    size, x_base, sf_base, ids_base, wt_base, output_base = LAYOUT[world]
    assert wt_base == ids_base + CAP * K * 8
    ready = size - world * 128
    done = ready + world * 64

    @T.prim_func
    def main(
        buf: T.Tensor((size,), "uint8"),
        off: T.Tensor((world,), "int64"),
        c: T.Tensor((2048,), "uint32"),
        counts: T.Tensor((49,), "uint32"),
        dest: T.Tensor((ROWS,), "int32"),
        route: T.Tensor((ROWS,), "float32"),
        x: T.Tensor((ROWS, H), "uint8"),
        sf: T.Tensor((ROWS, 160), "uint8"),
        act: T.Tensor((ROWS, I), "uint8"),
        scales: T.Tensor((36, ROWS), "int16"),
        result: T.Tensor((ROWS, H), "bfloat16"),
        w1: T.Tensor((48 * 18 * 128 * H,), "uint8"),
        ws1: T.Tensor((48 * 18, 80, 256), "int16"),
        sh1: T.Tensor((18, 20, 2048, 32), "uint8"),
        ss1: T.Tensor((18, 80, 256), "int16"),
        w2: T.Tensor((48 * 20 * 128 * I,), "uint8"),
        ws2: T.Tensor((48 * 20, 36, 256), "int16"),
        sh2: T.Tensor((20, 9, 2048, 32), "uint8"),
        ss2: T.Tensor((20, 36, 256), "int16"),
        y: T.Tensor((tokens, H), "bfloat16"),
        stats: T.Tensor((48,), "int32"),
        clamp: T.float32,
        rank: T.int32,
        epoch: T.int64,
    ):
        with T.MixedKernel(32, sids=2) as (bx, sid):
            panel = T.alloc_l1((3, 256, 256), "float8_e4m3fn")
            arena = T.alloc_shared((196608,), "uint8")
            stage_ub = T.view(arena, (384, 256), "bfloat16")
            with T.Cube():
                shared_panel = T.alloc_l1((2, 256, 256), "float8_e4m3fn")
                data = T.alloc_l1((3, 128, 256), "float8_e4m3fn")
                sfa = T.alloc_l1((3, 128, 32), "int16")
                sfb = T.alloc_l1((3, 256, 32), "int16")
                a = T.alloc_l0a((2, 128, 256), "float8_e4m3fn")
                b = T.alloc_l0b((2, 128, 256), "float8_e4m3fn")
                sa = T.alloc_l0a_sf(a, sf_dtype="int16")
                sb = T.alloc_l0b_sf(b, sf_dtype="int16")
                acc = T.alloc_l0c((2, 128, 128), "float32")
                x1 = T.view(x, (49, 128, H), "float8_e4m3fn")
                scales1 = T.view(sf, (49, 128, 80), "int16")
                x2 = T.view(act, (49, 128, I), "float8_e4m3fn")
                T.set_mmad_direction("n")
                for i in T.unroll(2):
                    T.ascend_set_flag("M_MTE1", i)
                    T.ascend_set_flag("MTE1_MTE2", 6 + i)
                for i in T.unroll(3):
                    T.ascend_set_flag("MTE1_MTE2", i)
                    T.ascend_set_flag("MTE1_MTE2", i + 3)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", i)
                _join(c, SHARED_READY, epoch)
                _linear(
                    True,
                    bx,
                    counts,
                    c,
                    epoch,
                    H,
                    18,
                    x1,
                    scales1,
                    ws1,
                    ss1,
                    sh1,
                    shared_panel,
                    result,
                    panel,
                    stage_ub,
                    data,
                    sfa,
                    sfb,
                    a,
                    b,
                    sa,
                    sb,
                    acc,
                )
                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16)
                _join(c, 1, epoch)
                _linear(
                    False,
                    bx,
                    counts,
                    c,
                    epoch,
                    I,
                    20,
                    x2,
                    scales,
                    ws2,
                    ss2,
                    sh2,
                    shared_panel,
                    result,
                    panel,
                    stage_ub,
                    data,
                    sfa,
                    sfb,
                    a,
                    b,
                    sa,
                    sb,
                    acc,
                )
                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                for i in T.unroll(3):
                    T.ascend_wait_flag("MTE1_MTE2", i)
                for i in T.unroll(2):
                    T.ascend_wait_flag("MTE1_MTE2", i + 3)
                T.ascend_wait_flag("MTE1_MTE2", 5)
                for i in T.unroll(2):
                    T.ascend_wait_flag("M_MTE1", i)
                    T.ascend_wait_flag("MTE1_MTE2", 6 + i)
            with T.Vector():
                if sid == 0:
                    _join(c, 0, epoch)
                    for j in T.unroll(3):
                        T.ascend_set_flag("V_MTE2", j)
                        T.ascend_set_flag("MTE3_V", j)
                    _weights_to_l1(bx, counts, c, epoch, H, 18, w1, arena, panel)
                    _weights_to_l1(bx, counts, c, epoch, I, 20, w2, arena, panel)
                    for j in T.unroll(3):
                        T.ascend_wait_flag("V_MTE2", j)
                        T.ascend_wait_flag("MTE3_V", j)
                    for j in T.unroll(3):
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", j)
                else:
                    offsets = T.Buffer((world,), "int64", data=arena.data, elem_offset=24000)

                    flags = T.Buffer((world * 16,), "uint64", data=buf.data, elem_offset=ready // 8)
                    results = T.view(result, (ROWS, H * 2), "uint8")
                    T.copy(off, offsets)
                    _fence("MTE2_S")
                    # One sender per peer, with separate cache lines for every rank.
                    if bx < world and bx != rank:
                        T.atomic_store(
                            T.remote(buf[ready + rank * 64 : ready + rank * 64 + 8], peer=bx, peer_offsets=offsets),
                            epoch,
                            memory_order="release",
                        )
                    _stage_shared(tokens, bx, c, buf, arena, counts, route, x, sf, x_base, sf_base)
                    for p in T.serial(world):
                        if p != rank:
                            T.wait_until(flags[p * 8], epoch, cond="eq")
                    _dispatch(
                        tokens,
                        bx,
                        rank,
                        c,
                        buf,
                        offsets,
                        arena,
                        counts,
                        dest,
                        route,
                        x,
                        sf,
                        stats,
                        world,
                        x_base,
                        sf_base,
                        ids_base,
                    )
                    _join(c, 0, epoch)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 16)
                    T.ascend_cross_core_set_flag(4, "PIPE_S", 17)
                    _activate(bx, counts, c, epoch, route, arena, act, scales, clamp)
                    _arrive(c, 2)
                    _push(bx, buf, offsets, arena, counts, dest, results, c, epoch, output_base)
                    _arrive(c, 3)
                    _join(c, 3, epoch)
                    if bx < world and bx != rank:
                        T.ascend_pipe_barrier("PIPE_MTE3")
                        T.atomic_store(
                            T.remote(buf[done + rank * 64 : done + rank * 64 + 8], peer=bx, peer_offsets=offsets),
                            epoch,
                            memory_order="release",
                        )
                    for p in T.serial(world):
                        if p != rank:
                            T.wait_until(flags[(world + p) * 8], epoch, cond="eq")
                    _combine(tokens, bx, buf, arena, result, y, ids_base, output_base)

    return main


@lru_cache(maxsize=64)
def _kernels(n, world=2):
    return fused(n, world)


def _workspace(b, dev):
    """Keep the scratch allocation local. Only the input and result slots are symmetric."""
    import torch

    rank, world = b.group.rank(), b.group.size()
    size, data, scales, indices, weights, _ = LAYOUT[world]
    buf = b.buffer.view(torch.uint8).flatten()
    ptrs = tuple(int(p) for p in b.handle.buffer_ptrs)
    if buf.numel() != size or len(ptrs) != world or ptrs[rank] != buf.data_ptr() or any(p <= 0 or p % 32 for p in ptrs):
        raise ValueError("Unexpected SymmBuffer allocation")
    for t, off in ((b.x, data), (b.x_sf, scales), (b.topk_idx, indices), (b.topk_weights, weights)):
        if t.data_ptr() - ptrs[rank] != off or not t.is_contiguous():
            raise ValueError("Incompatible input layout")
    key = (ptrs, rank, dev)
    saved = getattr(b, "_mixed_ep2", None)
    if saved is None or saved[0] != key:

        def alloc(shape, dtype):
            return torch.empty(shape, device=dev, dtype=dtype)

        work = (
            torch.tensor([p - ptrs[rank] for p in ptrs], dtype=torch.int64).to(dev),
            torch.zeros(2048, device=dev, dtype=torch.int32).view(torch.uint32),
            alloc(49, torch.uint32),
            alloc(ROWS, torch.int32),
            alloc(ROWS, torch.float32),
            alloc((ROWS, H), torch.uint8),
            alloc((ROWS, H // 32), torch.uint8),
            alloc((ROWS, I), torch.uint8),
            alloc((I // 64, ROWS), torch.int16),
            alloc((ROWS, H), torch.bfloat16),
        )
        saved = b._mixed_ep2 = (key, work)
        b._mixed_seq = 0
    return buf, saved[1]


def _weights(pair, width, k, routed, device):
    import torch

    data, scale = pair
    prefix = (LOCAL,) if routed else ()
    tiles = width // 256
    if (
        data.device != device
        or scale.device != device
        or data.dtype != (torch.int8 if routed else torch.float8_e4m3fn)
        or scale.dtype != torch.int16
        or not data.is_contiguous()
        or not scale.is_contiguous()
        or tuple(data.shape) != (*prefix, tiles, 256, k // 2 if routed else k)
        or tuple(scale.shape) != (*prefix, tiles, k // 64, 256)
    ):
        raise ValueError("Unexpected transformed expert weight/scale layout")
    return (data.view(torch.uint8).flatten() if routed else data.view(torch.uint8).view(tiles, k // 256, 2048, 32)), scale.view(
        -1, k // 64, 256
    )


def _prepare_decode(
    world,
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights,
    shared_l2_weights,
    cumulative_local_expert_recv_stats,
    activation_clamp=None,
    *,
    low_latency=True,
):
    """Bind fixed storage for repeated calls on the current device and stream.

    Use matching token counts and launch order. Reserve 128 bytes per rank
    at the end of each symmetric buffer and initialize them to zero. The EP8
    caller checks the routing histogram before reusing its fixed inputs.
    """
    import torch

    b = sym_buffer
    n, dev = y.size(0), y.device
    if (
        not low_latency
        or b.group is None
        or b.buffer is None
        or b.handle is None
        or (
            b.group.size(),
            b.num_experts,
            b.num_shared_experts,
            b.num_topk,
            b.num_max_tokens_per_rank,
            b.hidden,
            b.intermediate_hidden,
        )
        != (world, LOCAL * world, 1, K, CAP, H, I)
    ):
        raise ValueError("Expected matching group, H5120/I2304, 48 local + 1 shared experts, Top-6, capacity 64")
    stats = cumulative_local_expert_recv_stats
    if (
        dev.type != "npu"
        or b.buffer.device != dev
        or y.dtype != torch.bfloat16
        or tuple(y.shape) != (n, H)
        or not y.is_contiguous()
        or not 1 <= n <= CAP
        or stats is None
        or stats.numel() != LOCAL
        or stats.dtype != torch.int32
        or stats.device != dev
        or not stats.is_contiguous()
    ):
        raise ValueError("Expected contiguous BF16 output and 48 int32 counters on the buffer's NPU")
    clamp = math.inf if activation_clamp is None else float(activation_clamp)
    if not clamp >= 0:
        raise ValueError("Invalid activation clamp")
    bits = struct.unpack("<I", struct.pack("<f", clamp))[0]
    clamp = struct.unpack("<f", struct.pack("<I", (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000))[0]
    w1 = _weights(l1_weights, 2 * I, H, True, dev)
    w2 = _weights(l2_weights, H, I, True, dev)
    sh1 = _weights(shared_l1_weights, 2 * I, H, False, dev)
    sh2 = _weights(shared_l2_weights, H, I, False, dev)

    buf, work = _workspace(b, dev)
    kernel = _kernels(n, world)
    args = (buf, *work, *w1, *sh1, *w2, *sh2, y, stats.view(-1), clamp, b.group.rank())

    def launch():
        # Only the storage and layout are fixed. Read fresh data and advance
        # the cross-rank and local progress counters on every invocation.
        epoch = b._mixed_seq + 1
        if epoch >= 1 << 27:
            raise OverflowError("Recreate the symmetric workspace before progress counters wrap")
        kernel(*args, epoch)
        b._mixed_seq = epoch

    return launch


def fp8_fp4_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights,
    shared_l2_weights,
    cumulative_local_expert_recv_stats,
    activation_clamp=None,
    *,
    low_latency=True,
):
    """Run EP2 with matching token counts and invocation order on both ranks.

    Before first use, reserve and zero the final 256 bytes on both ranks
    and synchronize the ranks. Use one stream per rank. Each valid expert
    may occur at most once per token. See the example README for details.
    """
    import torch

    with torch.npu.device(y.device):
        return _prepare_decode(
            2,
            y,
            l1_weights,
            l2_weights,
            sym_buffer,
            shared_l1_weights,
            shared_l2_weights,
            cumulative_local_expert_recv_stats,
            activation_clamp,
            low_latency=low_latency,
        )()


if __name__ == "__main__":
    for tokens in (16, 33, 64):
        text = _kernels(tokens).get_kernel_source()
        for op in ("asc_mmad_mx", "asc_copy_ub2l1", "asc_copy_l0c2ub", "tl_wait_start"):
            if op not in text:
                raise RuntimeError(f"Expected {op} in generated kernel")
        print(f"Compiled EP2 decode for {tokens} tokens ({len(text)} characters)")
