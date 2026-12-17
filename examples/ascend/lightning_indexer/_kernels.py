"""AscendC kernels for the DeepSeek V4.1 Lightning Indexer."""

import tilelang
import tilelang.ascend.language as T
from tvm import tirx


H = 32
D = 128
BLK_N_BIG = 512
BLK_N_SMALL = 256
NUM_BLOCKS = 28
VL = 64
QG = 2
BLK_N = 512
GPT = 2


@T.macro
def _accumulate_prefill_scores(
    dots,
    head_weight,
    packed,
    col,
    half,
    tile,
    split_rounding=False,
):
    """Store weighted FP32 scores for the rows owned by one vector subcore."""
    lane = 64
    vectors = tile // lane
    m32 = T.simd.pset(32)

    accum = T.simd.alloc_local((half, vectors), "float32")
    for j in T.Unroll(vectors, explicit=True):
        for q in T.Unroll(half, explicit=True):
            accum[q, j] = T.simd.vdup(T.float32(0), "float32", m32)

    values = T.simd.alloc_local((2, 2, vectors), "float32")
    weights = T.simd.alloc_local((2, 2), "float32")
    for pair in T.serial(16):
        for rp in T.Unroll(half // 2, explicit=True):
            for h in T.Unroll(2, explicit=True):
                head = pair * 2 + h
                for q in T.Unroll(2, explicit=True):
                    row = rp * 2 + q
                    weights[h, q] = T.simd.vld(head_weight[row, head], "BRC_B32")
                    for j in T.Unroll(vectors, explicit=True):
                        values[h, q, j] = T.simd.vld(dots[row * 32 + head, j * lane], "NORM")
            for h in T.Unroll(2, explicit=True):
                for q in T.Unroll(2, explicit=True):
                    for j in T.Unroll(vectors, explicit=True):
                        val = T.simd.vrelu(values[h, q, j], m32)
                        if split_rounding:
                            product = T.simd.vmul(val, weights[h, q], m32)
                            accum[rp * 2 + q, j] = T.simd.vadd(accum[rp * 2 + q, j], product, m32)
                        else:
                            T.simd.vmula(accum[rp * 2 + q, j], val, weights[h, q], m32)

    for q in T.Unroll(half, explicit=True):
        for j in T.Unroll(vectors, explicit=True):
            T.simd.vsts(packed[q, col + j * lane], accum[q, j], m32, "NORM_B32")


@T.macro
def _radix_select_bucket(keys_ub, vectors, valid_keys, rank, seed, digit_start, result, need):
    # Two 7-bit digits locate the cutoff bucket. Three 6-bit digits refine it and compute the tie quota.
    full = T.simd.pset(32)
    m16 = T.simd.pset(16)
    m8m4 = T.simd.pset(8, "PAT_M4")
    prefix = T.simd.alloc_var("uint32")
    prefix = T.simd.vdup(seed, "uint32", full)
    nk = tirx.reinterpret("uint16", T.int16(rank))
    bits = 7 if digit_start == 0 else 6
    digit_mask = T.simd.vdup(T.uint32((1 << bits) - 1), "uint32", full)
    below = T.simd.vdup(T.uint32(0), "uint32", full)
    above = T.simd.vdup(T.uint32(127), "uint32", full)
    zero16 = T.simd.vdup(T.int16(0), "int16", m16)
    one16 = T.simd.vdup(T.int16(1), "int16", m16)
    one32 = T.simd.vdup(T.uint32(1), "uint32", full)
    for digit in T.serial(2 if digit_start == 0 else 3):
        shift = (25 if digit_start == 0 else 12) - digit * bits
        lower = T.simd.vshls(prefix, bits)
        upper = T.simd.vor(lower, digit_mask)
        cum = T.simd.alloc_var("uint16")
        cum = T.simd.vdup(T.uint16(0), "uint16", m16)
        for c in T.serial(vectors):
            key = T.simd.vld(keys_ub[c * 64], dist="NORM")
            shifted = T.simd.vshrs(key, shift)
            small = T.simd.vcmp(shifted, lower, op="lt")
            large = T.simd.vcmp(shifted, upper, op="gt")
            bucket = T.simd.vand(shifted, digit_mask)
            if digit_start != 0:
                bucket = T.simd.vadds(bucket, T.uint32(1))
            bucket = T.simd.vsel(below, bucket, small)
            bucket = T.simd.vsel(above, bucket, large)
            if digit_start != 0:
                # Rounded-up lanes act as lower keys, paired with the adjusted rank.
                lanes = T.simd.vci(c * 64, "int32")
                bucket = T.simd.vsel(bucket, below, T.simd.vcmps(lanes, valid_keys, full, "lt"))
            bucketf = T.simd.vcvt(tirx.reinterpret("int32x64", bucket), "float32")
            bucket16 = T.simd.vcvt(bucketf, "int16", round="ROUND_Z")
            T.simd.chistv2(cum, T.simd.vcvt(bucket16, "uint8"), m8m4, bin=0)
        hit = T.simd.vcmps(cum, nk, op="le")
        counts = T.simd.vsel(one16, zero16, hit)
        count = T.simd.vdupv(T.simd.vcadd(counts), pos="POS_LOWEST")
        index = tirx.reinterpret("uint32x64", T.simd.vcvt(T.simd.vcvt(count, "float32"), "int32"))
        if digit_start == 0:
            prefix = T.simd.vadd(lower, index)
        else:
            prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))
        if digit_start != 0 and digit == 2:
            above = T.simd.vcmps(cum, nk, op="gt")
            big16 = T.simd.vdup(T.int16(32767), "int16", m16)
            selected = T.simd.vsel(tirx.reinterpret("int16x128", cum), big16, above)
            le = T.simd.vdupv(T.simd.vcmin(selected), pos="POS_LOWEST")
            # Inclusive end of the cutoff bin minus the zero-based padded rank.
            le32 = T.simd.vcvt(T.simd.vcvt(le, "float32"), "int32")
            quota = T.simd.vsub(le32, T.simd.vdup(rank, "int32", full))
            T.simd.vsts(need[0], quota, dist="ONEPT_B32", extent=1)
    T.simd.vsts(result[0], prefix, dist="ONEPT_B32", extent=1)


@T.macro
def _find_bucketed_cutoff(keys_ub, nvec, rank, capacity, cutoff, need):
    coarse = T.alloc_shared((1,), "uint32")
    compact = T.alloc_shared((capacity,), "uint32")
    compact_size = T.alloc_shared((1,), "int32")
    lower_count = T.alloc_shared((1,), "int32")
    exact = T.alloc_shared((1,), "uint32")
    with T.SimdVF():
        _radix_select_bucket(keys_ub, nvec, nvec * 64, rank, T.uint32(0), 0, coarse, need)
    T.ascend_pipe_barrier("PIPE_ALL")

    with T.SimdVF():
        full = T.simd.pset(32)
        coarse_v = T.simd.vdupv(T.simd.vld(coarse[0]), pos="POS_LOWEST")
        run = T.simd.alloc_var("int32")
        lower = T.simd.alloc_var("int32")
        run = T.simd.vdup(T.int32(0), "int32", full)
        lower = T.simd.vdup(T.int32(0), "int32", full)
        one = T.simd.vdup(T.int32(1), "int32", full)
        zero = T.simd.vdup(T.int32(0), "int32", full)
        for c in T.serial(nvec):
            key = T.simd.vld(keys_ub[c * 64])
            high = T.simd.vshrs(key, 18)
            same = T.simd.vcmp(high, coarse_v, op="eq")
            less = T.simd.vcmp(high, coarse_v, op="lt")
            offset = T.simd.vadd(run, T.simd.vusqz(same, "int32"))
            T.simd.vscatter(key, compact[0], tirx.reinterpret("uint32x64", offset), same)
            run = T.simd.vadd(run, T.simd.vdupv(T.simd.vcadd(T.simd.vsel(one, zero, same)), pos="POS_LOWEST"))
            lower = T.simd.vadd(lower, T.simd.vdupv(T.simd.vcadd(T.simd.vsel(one, zero, less)), pos="POS_LOWEST"))
        T.simd.vsts(compact_size[0], run, dist="ONEPT_B32", extent=1)
        T.simd.vsts(lower_count[0], lower, dist="ONEPT_B32", extent=1)
    T.ascend_pipe_barrier("PIPE_ALL")

    count = compact_size[0]
    blocks = T.ceildiv(count, 64)
    rank_in_bucket = rank - lower_count[0] + blocks * 64 - count
    with T.SimdVF():
        _radix_select_bucket(compact, blocks, count, rank_in_bucket, coarse[0], 3, exact, need)
    T.ascend_pipe_barrier("PIPE_ALL")
    with T.SimdVF():
        full = T.simd.pset(32)
        prefix = T.simd.vld(exact[0])
        sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
        ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
        positive = T.simd.vcmps(tirx.reinterpret("int32x64", prefix), T.int32(0), op="lt")
        score = tirx.reinterpret("float32x64", T.simd.vxor(prefix, T.simd.vsel(sign, ones, positive)))
        T.simd.vsts(cutoff[0], score, dist="ONEPT_B32", extent=1)


@tilelang.jit(target="ascend")
def _prefill_bucketed_kernel(batch, rows, keys, top, launch_blocks):
    """Fuse query-resident scoring with exact selection in a compacted cutoff bucket."""
    group = 8
    half = 4
    tile = 128
    groups_per_batch = rows // group
    active_per_batch = groups_per_batch
    total_active = batch * active_per_batch
    split_b = batch > 1 and launch_blocks >= batch and (launch_blocks % batch == 0)
    k_l2 = "NORMAL_PERS"
    q_l2 = "NOTALLOC_CLEAN"
    o_l2 = "NOTALLOC_PW"

    @T.prim_func
    def main(
        Q: T.Tensor((batch * rows * 32, 128), "bfloat16"),
        K: T.Tensor((batch * keys, 128), "bfloat16"),
        W: T.Tensor((batch * rows, 32), "float32"),
        Lengths: T.Tensor((batch * rows,), "int32"),
        OI: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),
        OV: T.Tensor((batch, groups_per_batch, 2, half, top), "float32"),
    ):
        with T.MixedKernel(launch_blocks) as (block, sid):
            if total_active > 0:
                stride = launch_blocks // batch if split_b else launch_blocks
                lane0 = block % stride if split_b else block
                n_items = active_per_batch if split_b else total_active
                active_steps = (n_items + stride - 1 - lane0) // stride

                for step in T.serial(active_steps):
                    r_lane = lane0 + (step & 1) * (stride - 1 - 2 * lane0)
                    is_full = T.Cast("int32", (step + 1) * stride <= n_items)
                    rank = step * stride + lane0 + is_full * (r_lane - lane0)
                    batch_id = (block // stride) if split_b else (rank % batch)
                    local_group = groups_per_batch - 1 - (rank if split_b else rank // batch)
                    local_row = local_group * group
                    row = batch_id * rows + local_row

                    packed = T.alloc_shared((half, keys), "float32")
                    head_weight = T.alloc_shared((half, 32), "float32")
                    q_l1 = T.alloc_l1((group * 32, 128), "bfloat16")
                    q_l0 = T.alloc_l0a((group * 32, 128), "bfloat16")
                    key = T.alloc_l1((tile, 128), "bfloat16")
                    key_l0 = T.alloc_l0b((tile, 128), "bfloat16")
                    prod = T.alloc_l0c((group * 32, tile), "float32")
                    dots = T.alloc_shared((half * 32, tile), "float32")

                    T.copy(Q[row * 32, 0], q_l1, l2_cache_ctrl=q_l2)
                    T.copy(q_l1, q_l0)
                    T.annotate_buffer_versions(
                        {
                            key: 2,
                            key_l0: 2,
                            prod: 2,
                            dots: 2,
                        }
                    )

                    T.copy(W[row + sid * half, 0], head_weight, l2_cache_ctrl=q_l2)
                    end = T.min(
                        keys,
                        T.max(
                            0,
                            T.max(
                                T.max(T.max(Lengths[row + 0], Lengths[row + 1]), T.max(Lengths[row + 2], Lengths[row + 3])),
                                T.max(T.max(Lengths[row + 4], Lengths[row + 5]), T.max(Lengths[row + 6], Lengths[row + 7])),
                            ),
                        ),
                    )
                    n_parts = T.ceildiv(end, tile)
                    for part in T.Pipelined(
                        n_parts,
                        num_stages=3,
                        annotations={"enable_offset": True},
                    ):
                        col = part * tile
                        key_off = batch_id * keys + col
                        T.copy(K[key_off, 0], key, l2_cache_ctrl=k_l2)
                        T.copy(key, key_l0)
                        T.gemm(
                            q_l0,
                            key_l0,
                            prod,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(prod, dots, unit_flag_ctrl=3)
                        with T.SimdVF():
                            _accumulate_prefill_scores(
                                dots,
                                head_weight,
                                packed,
                                col,
                                half,
                                tile,
                            )

                    T.ascend_pipe_barrier("PIPE_ALL")
                    for rnd in T.serial(half):
                        visible = T.min(keys, T.max(0, Lengths[row + sid * half + rnd]))
                        nvec = T.ceildiv(visible, 64)
                        a_ub = packed
                        oi_ub = T.alloc_shared((1, top), "int32")
                        ov_ub = T.alloc_shared((1, top), "float32")
                        if visible <= top:
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                miss = T.simd.vdup(T.int32(-1), "int32", full)
                                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                for c in T.serial(top // 64):
                                    if c < nvec:
                                        ids = T.simd.vci(c * 64, "int32")
                                        keep = T.simd.vcmps(ids, visible, full, "lt")
                                        x = T.simd.vld(packed[rnd, c * 64], dist="NORM")
                                        T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(ids, miss, keep), full, "NORM_B32")
                                        T.simd.vsts(ov_ub[0, c * 64], T.simd.vsel(x, ninf, keep), full, "NORM_B32")
                                    else:
                                        T.simd.vsts(oi_ub[0, c * 64], miss, full, "NORM_B32")
                                        T.simd.vsts(ov_ub[0, c * 64], ninf, full, "NORM_B32")
                        else:
                            key_ub = T.alloc_shared((keys,), "uint32")
                            lo_ub = T.alloc_shared((1,), "float32")
                            need_ub = T.alloc_shared((1,), "int32")
                            oif_ub = T.alloc_shared((top,), "float32")
                            if visible % 64 != 0:
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    first = (nvec - 1) * 64
                                    ids = T.simd.vci(first, "int32")
                                    valid = T.simd.vcmps(ids, visible, full, "lt")
                                    x = T.simd.vld(packed[rnd, first], dist="NORM")
                                    ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                    T.simd.vsts(packed[rnd, first], T.simd.vsel(x, ninf, valid), full, "NORM_B32")
                                T.ascend_pipe_barrier("PIPE_ALL")
                            # Map finite floats to monotonically ordered unsigned keys, with both zeros tied.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
                                ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
                                zero = T.simd.vdup(T.uint32(0), "uint32", full)
                                for c in T.serial(nvec):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    bits = T.simd.vsel(zero, tirx.reinterpret("uint32x64", x), T.simd.vcmps(x, T.float32(0.0), op="eq"))
                                    negative = T.simd.vcmps(tirx.reinterpret("int32x64", bits), T.int32(0), op="lt")
                                    key = T.simd.vxor(bits, T.simd.vsel(ones, sign, negative))
                                    T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            _find_bucketed_cutoff(key_ub, nvec, nvec * 64 - top, keys, lo_ub, need_ub)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            cp = nvec * 64
                            # pass B: keep all x>lo, then the first `need` of x==lo (by index)
                            with T.SimdVF():
                                runv = T.simd.alloc_var("int32")
                                eqrv = T.simd.alloc_var("int32")
                                runv = T.simd.vdup(T.int32(0), "int32")
                                eqrv = T.simd.vdup(T.int32(0), "int32")
                                needv = T.simd.vdupv(T.simd.vld(need_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                one_i = T.simd.vdup(T.int32(1), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    gt = T.simd.vcmp(x, lovb, op="gt")
                                    eq = T.simd.vcmp(x, lovb, op="eq")
                                    eqp = T.simd.vusqz(eq, "int32")
                                    eqtot = T.simd.vadd(eqrv, eqp)
                                    ok_eq = T.simd.vcmp(eqtot, needv, op="lt")
                                    gti = T.simd.vsel(one_i, zero_i, gt)
                                    oki = T.simd.vsel(one_i, zero_i, ok_eq)
                                    tkeep = T.simd.vsel(oki, gti, eq)
                                    keep = T.simd.vcmps(tkeep, T.int32(0), op="ne")
                                    eqk = T.simd.vsel(oki, zero_i, eq)
                                    pos2 = T.simd.vusqz(keep, "int32")
                                    offi2 = T.simd.vadd(pos2, runv)
                                    off = tirx.reinterpret("uint32x64", offi2)
                                    T.simd.vscatter(x, ov_ub[0, 0], off, keep)
                                    idxf = T.simd.vcvt(T.simd.vci(c * 64, "int32"), "float32")
                                    T.simd.vscatter(idxf, oif_ub[0], off, keep)
                                    onek = T.simd.vsel(one_i, zero_i, keep)
                                    runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                    tote = T.simd.vcadd(eqk)
                                    eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimdVF():
                                for c in T.serial(top // 64):
                                    f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                                    i = T.simd.vcvt(f, "int32")
                                    T.simd.vsts(oi_ub[0, c * 64], i, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(oi_ub, OI[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)
                        T.copy(ov_ub, OV[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)

    return main


@tilelang.jit(target="ascend")
def _prefill_all_keys_kernel(
    m: int,
    n: int,
    k: int,
    h: int = H,
    d: int = D,
    blk_n: int = BLK_N,
    num_blocks: int = NUM_BLOCKS,
    qg: int = QG,
    gpt: int = GPT,
    rows_per_batch: int = 2048,
):
    nchunk = blk_n // VL
    rows_per_tile = qg * gpt
    nrt = m // rows_per_tile
    rq = qg // 2  # rows per AIV per 2-row round  # noqa: F841

    @T.prim_func
    def main(
        q: T.Tensor((m * h, d), "bfloat16"),
        kk: T.Tensor((m // rows_per_batch * n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        cl: T.Tensor((m,), "int32"),
        out_idx: T.Tensor((m, k), "int32"),
        out_val: T.Tensor((m, k), "float32"),
    ):
        nt = n // blk_n  # noqa: F841
        with T.Kernel(num_blocks) as bx:
            for pair in T.Persistent([nrt // 2], num_blocks, bx):
                for slot in T.serial(2):
                    g = pair * 2 + slot
                    q_l1a = T.alloc_l1((qg * h, d), "bfloat16")
                    q_l1b = T.alloc_l1((qg * h, d), "bfloat16")
                    w_a = T.alloc_shared((1, h), "float32")
                    w_b = T.alloc_shared((1, h), "float32")
                    acc0 = T.alloc_l0c((qg * h, blk_n), "float32")
                    acc1 = T.alloc_l0c((qg * h, blk_n), "float32")
                    lg0 = T.alloc_shared((h, blk_n), "float32")
                    lg1 = T.alloc_shared((h, blk_n), "float32")
                    ob0 = T.alloc_shared((1, blk_n), "float32")
                    ob1 = T.alloc_shared((1, blk_n), "float32")
                    a_ub = T.alloc_shared((gpt, n), "float32")

                    clv_ub = T.alloc_shared((64,), "int32")
                    ov_ub = T.alloc_shared((1, k), "float32")
                    oi_ub = T.alloc_shared((1, k), "int32")
                    length_pair = T.alloc_shared((1,), "int32")
                    im0 = g * rows_per_tile
                    T.copy(q[im0 * h, 0], q_l1a)
                    T.copy(q[(im0 + qg) * h, 0], q_l1b)
                    T.dual_copy(w[im0 : im0 + qg, 0:h], w_a)
                    T.dual_copy(w[im0 + qg : im0 + qg + qg, 0:h], w_b)
                    kt = 0
                    k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                    T.copy(kk[(im0 // rows_per_batch) * n + kt * blk_n, 0], k_l1)
                    for acc, lg, ob, qb, wb, roff in (  # noqa: B007
                        (acc0, lg0, ob0, q_l1a, w_a, 0),
                        (acc1, lg1, ob1, q_l1b, w_b, qg),
                    ):
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(1):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(h):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * h + j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(a_ub[roff // qg, kt * blk_n + c * VL], accv[c], full)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    for rnd in T.serial(gpt):
                        row = im0 + rnd * qg
                        T.dual_copy(cl[row : row + qg], length_pair)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        clv_ub[0] = length_pair[0]
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            count = T.simd.vdupv(T.simd.vld(clv_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                            invalid = T.simd.vdup(T.int32(-1), "int32")
                            ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                            for c in T.serial(nchunk):
                                lane = T.simd.vci(c * VL, "int32")
                                keep = T.simd.vcmp(lane, count, op="lt")
                                x = T.simd.vld(a_ub[rnd, c * VL], dist="NORM")
                                T.simd.vsts(oi_ub[0, c * VL], T.simd.vsel(lane, invalid, keep), full, dist="NORM_B32")
                                T.simd.vsts(ov_ub[0, c * VL], T.simd.vsel(x, ninf, keep), full, dist="NORM_B32")
                        T.dual_copy(ov_ub, out_val[row : row + qg, 0:k])
                        T.dual_copy(oi_ub, out_idx[row : row + qg, 0:k])

    return main


@T.macro
def _pack_u32_keys(logits_ub, khi_ub, klo_ub, khi_bytes, klo_bytes, clv, n, base=0, col_base=0):
    """Encode FP32 scores as two uint16 planes, with invisible lanes mapped to zero."""
    with T.SimdVF():
        m16 = T.simd.pset(16)
        m32 = T.simd.pset(32)
        pos_xor = T.simd.vdup(T.int32(-2147483648), "int32", m32)
        neg_xor = T.simd.vdup(T.int32(-1), "int32", m32)
        zero32 = T.simd.vdup(T.int32(0), "int32", m32)
        for chunk in T.serial(n // 64):
            lane = T.simd.vci(col_base + chunk * 64, "int32")
            vis = T.simd.vcmps(lane, clv, m32, "lt")
            v = T.simd.vld(logits_ub[0, chunk * 64], "NORM")
            bits = T.reinterpret(v, "int32x64")
            neg = T.simd.vcmps(bits, T.int32(0), m32, "lt")
            k = T.simd.vxor(bits, T.simd.vsel(neg_xor, pos_xor, neg), m32)
            k = T.simd.vsel(k, zero32, vis)
            khi_words = T.reinterpret(T.simd.vshrs(k, 16, m32), "uint16x128")
            T.simd.vsts(khi_ub[0, base + chunk * 64], khi_words, m16, "PK_B32")
            klo_words = T.reinterpret(k, "uint16x128")
            T.simd.vsts(klo_ub[0, base + chunk * 64], klo_words, m16, "PK_B32")
        T.simd.mem_bar("VST_VLD")


@T.macro
def _select_topk_u32(khi_ub, klo_ub, khi_bytes, klo_bytes, clv_ub, clv, n, top, ids16_ub, khi16_ub, klo16_ub, oi_ub, ov_ub, base=0):
    # The in-region VST_VLD barrier orders scatter stores before output reloads.
    with T.SimdVF():
        m8 = T.simd.pset(8)
        m16 = T.simd.pset(16)
        m32 = T.simd.pset(32)
        mask = m16
        # For n=65536, unsigned subtraction from zero computes the rank modulo 65536.
        length = T.simd.vdup(T.uint16(0) if n == 65536 else T.uint16(n), "uint16", mask)
        left = T.simd.alloc_var("uint16")
        pfx_hi = T.simd.alloc_var("uint16")
        pfx_lo = T.simd.alloc_var("uint16")
        left = T.simd.vdup(T.uint16(top), "uint16", mask)
        pfx_hi = T.simd.vdup(T.uint16(0), "uint16", mask)
        pfx_lo = T.simd.vdup(T.uint16(0), "uint16", mask)
        missing = T.simd.vdup(T.uint16(65535), "uint16", mask)
        lo_bins = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
        hi_bins = T.reinterpret(T.simd.vci(128, "int16"), "uint16x128")
        zero8 = T.simd.vdup(T.uint8(0), "uint8", m8)

        # Select the two high bytes first.
        for digit in T.Unroll(2, explicit=True):
            first = T.simd.alloc_var("uint16")
            second = T.simd.alloc_var("uint16")
            first = T.simd.vdup(T.uint16(0), "uint16", mask)
            second = T.simd.vdup(T.uint16(0), "uint16", mask)
            hi_raw = T.reinterpret(T.simd.vshrs(pfx_hi, 8, mask), "uint8x256")
            hi_byte = T.simd.vdupv(hi_raw, m8)
            for chunk in T.serial(n // 256):
                low, high = T.simd.vld2(khi_bytes[0, base + chunk * 512], "DINTLV_B8")
                if digit == 0:
                    T.simd.chistv2(first, high, m8, bin=0)
                    T.simd.chistv2(second, high, m8, bin=1)
                else:
                    matched = T.simd.vcmp(high, hi_byte, m8, "eq")
                    data = T.simd.vsel(low, zero8, matched)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)
            rank = T.simd.vsub(length, left, mask)
            k_lo = T.simd.vcmp(first, rank, mask, "gt")
            k_hi = T.simd.vcmp(second, rank, mask, "gt")
            bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, k_hi), k_lo)
            cdf = T.simd.vsel(first, T.simd.vsel(second, missing, k_hi), k_lo)
            bucket = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
            count = T.simd.vdupv(T.simd.vcmin(cdf, mask), mask)
            pfx_hi = T.simd.vor(pfx_hi, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, T.simd.vsub(length, count, mask), mask)

        # ---- pass 2: lo16 plane, gated on exact hi16 match (bytes b1/b0) ----
        b3_vec = T.simd.vdupv(T.reinterpret(T.simd.vshrs(pfx_hi, 8, mask), "uint8x256"), m8)
        b2_vec = T.simd.vdupv(T.reinterpret(pfx_hi, "uint8x256"), m8)
        for digit in T.Unroll(2, explicit=True):
            first = T.simd.alloc_var("uint16")
            second = T.simd.alloc_var("uint16")
            first = T.simd.vdup(T.uint16(0), "uint16", mask)
            second = T.simd.vdup(T.uint16(0), "uint16", mask)
            # Recompute the gate from the prefix selected by the preceding digit.
            b1_vec = T.simd.vdupv(T.reinterpret(T.simd.vshrs(pfx_lo, 8, mask), "uint8x256"), m8)
            for chunk in T.serial(n // 256):
                hlo, hhi = T.simd.vld2(khi_bytes[0, base + chunk * 512], "DINTLV_B8")
                llo, lhi = T.simd.vld2(klo_bytes[0, base + chunk * 512], "DINTLV_B8")
                gate2 = T.simd.pand(T.simd.vcmp(hhi, b3_vec, m8, "eq"), T.simd.vcmp(hlo, b2_vec, m8, "eq"), m8)
                if digit == 0:
                    data = T.simd.vsel(lhi, zero8, gate2)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)
                else:
                    gate3 = T.simd.pand(gate2, T.simd.vcmp(lhi, b1_vec, m8, "eq"), m8)
                    data = T.simd.vsel(llo, zero8, gate3)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)
            rank = T.simd.vsub(length, left, mask)
            k_lo = T.simd.vcmp(first, rank, mask, "gt")
            k_hi = T.simd.vcmp(second, rank, mask, "gt")
            bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, k_hi), k_lo)
            cdf = T.simd.vsel(first, T.simd.vsel(second, missing, k_hi), k_lo)
            bucket = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
            count = T.simd.vdupv(T.simd.vcmin(cdf, mask), mask)
            pfx_lo = T.simd.vor(pfx_lo, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, T.simd.vsub(length, count, mask), mask)

        # Compact all selected keys into one ascending-index stream.
        gpos = T.simd.alloc_var("uint16")
        epos = T.simd.alloc_var("uint16")
        gpos = T.simd.vdup(T.uint16(0), "uint16", mask)
        epos = T.simd.vsub(T.simd.vdup(T.uint16(top), "uint16", mask), left, mask)
        for chunk in T.serial(T.min(n // 128, T.ceildiv(clv_ub[0], 128))):
            khi_v = T.simd.vld(khi_ub[0, base + chunk * 128], "NORM")
            klo_v = T.simd.vld(klo_ub[0, base + chunk * 128], "NORM")
            ids = T.reinterpret(T.simd.vci(chunk * 128, "int16"), "uint16x128")
            gt_hi = T.simd.vcmp(khi_v, pfx_hi, mask, "gt")
            eq_hi = T.simd.vcmp(khi_v, pfx_hi, mask, "eq")
            gt_lo = T.simd.vcmp(klo_v, pfx_lo, mask, "gt")
            eq_lo = T.simd.vcmp(klo_v, pfx_lo, mask, "eq")
            visible_lane = T.simd.vcmps(ids, T.Cast("uint16", clv), mask, "lt")
            gt = T.simd.pand(T.simd.por(gt_hi, T.simd.pand(eq_hi, gt_lo, mask), mask), visible_lane, mask)
            eq = T.simd.pand(T.simd.pand(eq_hi, eq_lo, mask), visible_lane, mask)
            er = T.reinterpret(T.simd.vusqz(eq, "int16"), "uint16x128")
            es = T.simd.vadd(epos, er, mask)
            equal_keep = T.simd.pand(eq, T.simd.vcmps(es, T.Cast("uint16", top), mask, "lt"), mask)
            keep = T.simd.por(gt, equal_keep, mask)
            rank = T.reinterpret(T.simd.vusqz(keep, "int16"), "uint16x128")
            slot = T.simd.vadd(gpos, rank, mask)
            T.simd.vscatter(ids, ids16_ub[0], slot, keep)
            T.simd.vscatter(khi_v, khi16_ub[0], slot, keep)
            T.simd.vscatter(klo_v, klo16_ub[0], slot, keep)
            kept_count = T.simd.vcmax(T.simd.vadds(rank, T.uint16(1), keep), mask)
            eq_cnt = T.simd.vcmax(T.simd.vadds(er, T.uint16(1), eq), mask)
            gpos = T.simd.vadd(gpos, T.simd.vdupv(kept_count, mask), mask)
            epos = T.simd.vadd(epos, T.simd.vdupv(eq_cnt, mask), mask)

        # Complete vector scatter stores before reloading the output planes.
        T.simd.mem_bar("VST_VLD")

        # ---- tail: reload scattered planes, decode, write outputs in place ----
        m32 = T.simd.pset(32)
        minus1 = T.simd.vdup(T.int32(-1), "int32", m32)
        ninf = T.simd.vdup(-T.infinity("float32"), "float32", m32)
        pos_xor = T.simd.vdup(T.int32(-2147483648), "int32", m32)
        neg_xor = T.simd.vdup(T.int32(-1), "int32", m32)
        for chunk in T.Unroll((top + 63) // 64, explicit=True):
            ids16 = T.simd.vld(ids16_ub[chunk * 64], "UNPK_B16")
            ids32 = T.reinterpret(ids16, "int32x64")
            lane = T.simd.vci(chunk * 64, "int32")
            pred = T.simd.vcmps(lane, clv, m32, "lt")
            ids32 = T.simd.vsel(ids32, minus1, pred)
            T.simd.vsts(oi_ub[0, chunk * 64], ids32, m32, "NORM_B32")
            khi32 = T.reinterpret(T.simd.vld(khi16_ub[chunk * 64], "UNPK_B16"), "int32x64")
            klo32 = T.reinterpret(T.simd.vld(klo16_ub[chunk * 64], "UNPK_B16"), "int32x64")
            k32 = T.simd.vor(T.simd.vshls(khi32, 16, m32), klo32, m32)
            negm = T.simd.vcmps(k32, T.int32(0), m32, "lt")
            bits = T.simd.vxor(k32, T.simd.vsel(pos_xor, neg_xor, negm), m32)
            vv = T.reinterpret(bits, "float32x64")
            vv = T.simd.vsel(vv, ninf, pred)
            T.simd.vsts(ov_ub[0, chunk * 64], vv, m32, "NORM_B32")


@T.macro
def _vf_common(top, n):
    """Create radix constants in the current SIMD region."""
    m8 = T.simd.pset(8)
    m16 = T.simd.pset(16)
    m32 = T.simd.pset(32)
    mask = m16
    # Encode 65536 as zero for unsigned rank arithmetic.
    length = T.simd.vdup(T.uint16(0) if n == 65536 else T.uint16(n), "uint16", mask)
    missing = T.simd.vdup(T.uint16(65535), "uint16", mask)
    lo_bins = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
    hi_bins = T.reinterpret(T.simd.vci(128, "int16"), "uint16x128")
    zero8 = T.simd.vdup(T.uint8(0), "uint8", m8)
    return m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8


def _vf_bin_select(hist_ub, nsplit, left, mask, length, missing, lo_bins, hi_bins):
    """Return the selected radix bin and the number of keys above it."""
    first = T.simd.vld(hist_ub[0, 0], "NORM")
    second = T.simd.vld(hist_ub[0, 128], "NORM")
    if nsplit == 2:
        first2 = T.simd.vld(hist_ub[0, 256], "NORM")
        second2 = T.simd.vld(hist_ub[0, 384], "NORM")
        hlen = T.simd.vdup(T.uint16(32768), "uint16", mask)
        a1_lo = T.simd.vsub(hlen, first, mask)
        a1_hi = T.simd.vsub(hlen, second, mask)
        a2_lo = T.simd.vsub(hlen, first2, mask)
        a2_hi = T.simd.vsub(hlen, second2, mask)
        k_lo = T.simd.pand(
            T.simd.vcmp(a1_lo, left, mask, "lt"),
            T.simd.vcmp(a2_lo, T.simd.vsub(left, a1_lo, mask), mask, "lt"),
            mask,
        )
        k_hi = T.simd.pand(
            T.simd.vcmp(a1_hi, left, mask, "lt"),
            T.simd.vcmp(a2_hi, T.simd.vsub(left, a1_hi, mask), mask, "lt"),
            mask,
        )
        cnt = T.simd.vadd(
            T.simd.vcmin(T.simd.vsel(first, T.simd.vsel(second, missing, k_hi), k_lo), mask),
            T.simd.vcmin(T.simd.vsel(first2, T.simd.vsel(second2, missing, k_hi), k_lo), mask),
            mask,
        )
        amin = T.simd.vsub(length, T.simd.vdupv(cnt, mask), mask)
    else:
        above_lo = T.simd.vsub(length, first, mask)
        above_hi = T.simd.vsub(length, second, mask)
        k_lo = T.simd.vcmp(above_lo, left, mask, "lt")
        k_hi = T.simd.vcmp(above_hi, left, mask, "lt")
        cnt = T.simd.vcmin(T.simd.vsel(first, T.simd.vsel(second, missing, k_hi), k_lo), mask)
        amin = T.simd.vsub(length, T.simd.vdupv(cnt, mask), mask)
    bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, k_hi), k_lo)
    bucket = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
    return bucket, amin


@T.macro
def _select_topk_u32_gm(
    khi_gm,
    klo_gm,
    row_base,
    clv_ub,
    clv,
    n,
    top,
    ch,
    ids16_ub,
    khi16_ub,
    klo16_ub,
    oi_ub,
    ov_ub,
    khi_chunk,
    khi_cb,
    klo_chunk,
    klo_cb,
    state_ub,
    hist_ub,
    gpos_ub,
):
    """Select from row-major GM planes using chunk-sized UB mirrors."""
    with T.SimdVF():
        # pass 0: constants + radix state parked in state_ub
        m8 = T.simd.pset(8)
        m16 = T.simd.pset(16)
        m32 = T.simd.pset(32)
        mask = m16
        length = T.simd.vdup(T.uint16(0) if n == 65536 else T.uint16(n), "uint16", mask)
        missing = T.simd.vdup(T.uint16(65535), "uint16", mask)
        lo_bins = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
        hi_bins = T.reinterpret(T.simd.vci(128, "int16"), "uint16x128")
        zero8 = T.simd.vdup(T.uint8(0), "uint8", m8)
        left = T.simd.vdup(T.uint16(top), "uint16", mask)
        pfx_hi = T.simd.vdup(T.uint16(0), "uint16", mask)
        pfx_lo = T.simd.vdup(T.uint16(0), "uint16", mask)
        T.simd.vsts(state_ub[0, 0], left, mask, "NORM_B16")
        T.simd.vsts(state_ub[0, 128], pfx_hi, mask, "NORM_B16")
        T.simd.vsts(state_ub[0, 256], pfx_lo, mask, "NORM_B16")

    # Separate the 65536-wide histogram into two halves to keep uint16 counts exact.
    nsplit = 2 if n == 65536 else 1
    nblk = (n // ch) // nsplit
    assert nblk * nsplit * ch == n, "half split must tile the row exactly"

    # ---- pass 1: hi16 plane (bytes b3/b2), chunked mirror ----
    for digit in T.Unroll(2, explicit=True):
        with T.SimdVF():  # zero the histogram accumulators
            m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
            z16 = T.simd.vdup(T.uint16(0), "uint16", mask)
            T.simd.vsts(hist_ub[0, 0], z16, mask, "NORM_B16")
            T.simd.vsts(hist_ub[0, 128], z16, mask, "NORM_B16")
            if nsplit == 2:
                T.simd.vsts(hist_ub[0, 256], z16, mask, "NORM_B16")
                T.simd.vsts(hist_ub[0, 384], z16, mask, "NORM_B16")
        for half in T.Unroll(nsplit, explicit=True):
            hoff = half * 256
            for cblk in T.serial(nblk):
                cbase = (half * nblk + cblk) * ch
                cols = T.min(ch, n - cbase)
                T.copy(khi_gm[0, row_base + cbase : row_base + cbase + cols], khi_chunk)
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimdVF():
                    m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
                    first = T.simd.alloc_var("uint16")
                    second = T.simd.alloc_var("uint16")
                    first = T.simd.vld(hist_ub[0, hoff], "NORM")
                    second = T.simd.vld(hist_ub[0, hoff + 128], "NORM")
                    if digit == 0:
                        for chunk in T.serial(cols // 256):
                            low, high = T.simd.vld2(khi_cb[0, chunk * 512], "DINTLV_B8")
                            T.simd.chistv2(first, high, m8, bin=0)
                            T.simd.chistv2(second, high, m8, bin=1)
                    else:
                        pfx_cur = T.simd.vld(state_ub[0, 128], "NORM")
                        hi_byte = T.simd.vdupv(T.reinterpret(T.simd.vshrs(pfx_cur, 8, mask), "uint8x256"), m8)
                        for chunk in T.serial(cols // 256):
                            low, high = T.simd.vld2(khi_cb[0, chunk * 512], "DINTLV_B8")
                            matched = T.simd.vcmp(high, hi_byte, m8, "eq")
                            data = T.simd.vsel(low, zero8, matched)
                            T.simd.chistv2(first, data, m8, bin=0)
                            T.simd.chistv2(second, data, m8, bin=1)
                    T.simd.vsts(hist_ub[0, hoff], first, mask, "NORM_B16")
                    T.simd.vsts(hist_ub[0, hoff + 128], second, mask, "NORM_B16")
        with T.SimdVF():  # bin select on the completed histogram
            m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
            left = T.simd.vld(state_ub[0, 0], "NORM")
            pfx_hi = T.simd.vld(state_ub[0, 128], "NORM")
            bucket, above = _vf_bin_select(hist_ub, nsplit, left, mask, length, missing, lo_bins, hi_bins)
            pfx_hi = T.simd.vor(pfx_hi, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, above, mask)
            T.simd.vsts(state_ub[0, 0], left, mask, "NORM_B16")
            T.simd.vsts(state_ub[0, 128], pfx_hi, mask, "NORM_B16")

    # ---- pass 2: lo16 planes gated on exact hi16 match (bytes b1/b0) ----
    for digit in T.Unroll(2, explicit=True):
        with T.SimdVF():  # zero the histogram accumulators
            m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
            z16 = T.simd.vdup(T.uint16(0), "uint16", mask)
            T.simd.vsts(hist_ub[0, 0], z16, mask, "NORM_B16")
            T.simd.vsts(hist_ub[0, 128], z16, mask, "NORM_B16")
            if nsplit == 2:
                T.simd.vsts(hist_ub[0, 256], z16, mask, "NORM_B16")
                T.simd.vsts(hist_ub[0, 384], z16, mask, "NORM_B16")
        for half in T.Unroll(nsplit, explicit=True):
            hoff = half * 256
            for cblk in T.serial(nblk):
                cbase = (half * nblk + cblk) * ch
                cols = T.min(ch, n - cbase)
                T.copy(khi_gm[0, row_base + cbase : row_base + cbase + cols], khi_chunk)
                T.copy(klo_gm[0, row_base + cbase : row_base + cbase + cols], klo_chunk)
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimdVF():
                    m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
                    first = T.simd.alloc_var("uint16")
                    second = T.simd.alloc_var("uint16")
                    first = T.simd.vld(hist_ub[0, hoff], "NORM")
                    second = T.simd.vld(hist_ub[0, hoff + 128], "NORM")
                    hi_cur = T.simd.vld(state_ub[0, 128], "NORM")
                    lo_cur = T.simd.vld(state_ub[0, 256], "NORM")
                    b3_vec = T.simd.vdupv(T.reinterpret(T.simd.vshrs(hi_cur, 8, mask), "uint8x256"), m8)
                    b2_vec = T.simd.vdupv(T.reinterpret(hi_cur, "uint8x256"), m8)
                    if digit == 0:
                        for chunk in T.serial(cols // 256):
                            hlo, hhi = T.simd.vld2(khi_cb[0, chunk * 512], "DINTLV_B8")
                            _llo, lhi = T.simd.vld2(klo_cb[0, chunk * 512], "DINTLV_B8")
                            gate2 = T.simd.pand(
                                T.simd.vcmp(hhi, b3_vec, m8, "eq"),
                                T.simd.vcmp(hlo, b2_vec, m8, "eq"),
                                m8,
                            )
                            data = T.simd.vsel(lhi, zero8, gate2)
                            T.simd.chistv2(first, data, m8, bin=0)
                            T.simd.chistv2(second, data, m8, bin=1)
                    else:
                        b1_vec = T.simd.vdupv(T.reinterpret(T.simd.vshrs(lo_cur, 8, mask), "uint8x256"), m8)
                        for chunk in T.serial(cols // 256):
                            hlo, hhi = T.simd.vld2(khi_cb[0, chunk * 512], "DINTLV_B8")
                            llo, lhi = T.simd.vld2(klo_cb[0, chunk * 512], "DINTLV_B8")
                            gate2 = T.simd.pand(
                                T.simd.vcmp(hhi, b3_vec, m8, "eq"),
                                T.simd.vcmp(hlo, b2_vec, m8, "eq"),
                                m8,
                            )
                            gate3 = T.simd.pand(gate2, T.simd.vcmp(lhi, b1_vec, m8, "eq"), m8)
                            data = T.simd.vsel(llo, zero8, gate3)
                            T.simd.chistv2(first, data, m8, bin=0)
                            T.simd.chistv2(second, data, m8, bin=1)
                    T.simd.vsts(hist_ub[0, hoff], first, mask, "NORM_B16")
                    T.simd.vsts(hist_ub[0, hoff + 128], second, mask, "NORM_B16")
        with T.SimdVF():  # bin select on the completed histogram
            m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
            left = T.simd.vld(state_ub[0, 0], "NORM")
            pfx_lo = T.simd.vld(state_ub[0, 256], "NORM")
            bucket, above = _vf_bin_select(hist_ub, nsplit, left, mask, length, missing, lo_bins, hi_bins)
            pfx_lo = T.simd.vor(pfx_lo, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, above, mask)
            T.simd.vsts(state_ub[0, 0], left, mask, "NORM_B16")
            T.simd.vsts(state_ub[0, 256], pfx_lo, mask, "NORM_B16")

    # ---- scatter: gt/eq on both planes, vusqz compaction (chunked mirror) ----
    with T.SimdVF():  # scatter cursors, parked in gpos_ub
        m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
        left = T.simd.vld(state_ub[0, 0], "NORM")
        gpos = T.simd.vdup(T.uint16(0), "uint16", mask)
        epos = T.simd.vsub(T.simd.vdup(T.uint16(top), "uint16", mask), left, mask)
        T.simd.vsts(gpos_ub[0, 0], gpos, mask, "NORM_B16")
        T.simd.vsts(gpos_ub[0, 128], epos, mask, "NORM_B16")
        # Explicit vector stores mark the scatter destinations live across chunk loads.
        lane0 = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
        T.simd.vsts(ids16_ub[0], lane0, mask, "NORM_B16")
        T.simd.vsts(khi16_ub[0], lane0, mask, "NORM_B16")
        T.simd.vsts(klo16_ub[0], lane0, mask, "NORM_B16")
    # DMA covers the static row extent; the scatter mask excludes invisible lanes.
    for cblk in T.serial(T.ceildiv(n, ch)):
        cols = T.min(ch, n - cblk * ch)
        T.copy(khi_gm[0, row_base + cblk * ch : row_base + cblk * ch + cols], khi_chunk)
        T.copy(klo_gm[0, row_base + cblk * ch : row_base + cblk * ch + cols], klo_chunk)
        T.ascend_pipe_barrier("PIPE_ALL")
        with T.SimdVF():
            m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
            # Use mutable SIMD variables so scatter cursors carry across iterations.
            gpos = T.simd.alloc_var("uint16")
            epos = T.simd.alloc_var("uint16")
            gpos = T.simd.vld(gpos_ub[0, 0], "NORM")
            epos = T.simd.vld(gpos_ub[0, 128], "NORM")
            # Match the 128-lane uint16 compare to the scatter mask width.
            lane16 = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
            pfx_hi_v = T.simd.vld(state_ub[0, 128], "NORM")
            pfx_lo_v = T.simd.vld(state_ub[0, 256], "NORM")
            for chunk in T.serial(cols // 128):
                khi_v = T.simd.vld(khi_chunk[0, chunk * 128], "NORM")
                klo_v = T.simd.vld(klo_chunk[0, chunk * 128], "NORM")
                ids = T.reinterpret(T.simd.vci(cblk * ch + chunk * 128, "int16"), "uint16x128")
                lim = T.Cast(
                    "uint16",
                    T.max(T.min(clv - (cblk * ch + chunk * 128), 128), 0),
                )
                gt_hi = T.simd.vcmp(khi_v, pfx_hi_v, mask, "gt")
                eq_hi = T.simd.vcmp(khi_v, pfx_hi_v, mask, "eq")
                gt_lo = T.simd.vcmp(klo_v, pfx_lo_v, mask, "gt")
                eq_lo = T.simd.vcmp(klo_v, pfx_lo_v, mask, "eq")
                inrange = T.simd.vcmps(lane16, lim, mask, "lt")
                gt = T.simd.pand(T.simd.por(gt_hi, T.simd.pand(eq_hi, gt_lo, mask), mask), inrange, mask)
                eq = T.simd.pand(T.simd.pand(eq_hi, eq_lo, mask), inrange, mask)
                er = T.reinterpret(T.simd.vusqz(eq, "int16"), "uint16x128")
                es = T.simd.vadd(epos, er, mask)
                equal_keep = T.simd.pand(eq, T.simd.vcmps(es, T.Cast("uint16", top), mask, "lt"), mask)
                keep = T.simd.por(gt, equal_keep, mask)
                rank = T.reinterpret(T.simd.vusqz(keep, "int16"), "uint16x128")
                slot = T.simd.vadd(gpos, rank, mask)
                T.simd.vscatter(ids, ids16_ub[0], slot, keep)
                T.simd.vscatter(khi_v, khi16_ub[0], slot, keep)
                T.simd.vscatter(klo_v, klo16_ub[0], slot, keep)
                kept_count = T.simd.vcmax(T.simd.vadds(rank, T.uint16(1), keep), mask)
                eq_cnt = T.simd.vcmax(T.simd.vadds(er, T.uint16(1), eq), mask)
                gpos = T.simd.vadd(gpos, T.simd.vdupv(kept_count, mask), mask)
                epos = T.simd.vadd(epos, T.simd.vdupv(eq_cnt, mask), mask)
                # Persist cursors to UB while their SIMD variables are in scope.
                T.simd.vsts(gpos_ub[0, 0], gpos, mask, "NORM_B16")
                T.simd.vsts(gpos_ub[0, 128], epos, mask, "NORM_B16")

    # Order prior vector stores before reloading the compacted planes.
    with T.SimdVF():
        m8, m16, m32, mask, length, missing, lo_bins, hi_bins, zero8 = _vf_common(top, n)
        T.simd.mem_bar("VST_VLD")
        minus1 = T.simd.vdup(T.int32(-1), "int32", m32)
        ninf = T.simd.vdup(-T.infinity("float32"), "float32", m32)
        pos_xor = T.simd.vdup(T.int32(-2147483648), "int32", m32)
        neg_xor = T.simd.vdup(T.int32(-1), "int32", m32)
        for chunk in T.Unroll((top + 63) // 64, explicit=True):
            ids16 = T.simd.vld(ids16_ub[chunk * 64], "UNPK_B16")
            ids32 = T.reinterpret(ids16, "int32x64")
            lane = T.simd.vci(chunk * 64, "int32")
            pred = T.simd.vcmps(lane, clv, m32, "lt")
            ids32 = T.simd.vsel(ids32, minus1, pred)
            T.simd.vsts(oi_ub[0, chunk * 64], ids32, m32, "NORM_B32")
            khi32 = T.reinterpret(T.simd.vld(khi16_ub[chunk * 64], "UNPK_B16"), "int32x64")
            klo32 = T.reinterpret(T.simd.vld(klo16_ub[chunk * 64], "UNPK_B16"), "int32x64")
            k32 = T.simd.vor(T.simd.vshls(khi32, 16, m32), klo32, m32)
            negm = T.simd.vcmps(k32, T.int32(0), m32, "lt")
            bits = T.simd.vxor(k32, T.simd.vsel(pos_xor, neg_xor, negm), m32)
            vv = T.reinterpret(bits, "float32x64")
            vv = T.simd.vsel(vv, ninf, pred)
            T.simd.vsts(ov_ub[0, chunk * 64], vv, m32, "NORM_B32")


@T.macro
def _select_short_decode_topk(packed, visible, oi, ov, row, keys, top):
    """Select exact FP32 top-k and write scores in ascending index order."""
    nvec = T.ceildiv(visible, 64)
    a_ub = packed
    oi_ub = T.alloc_shared((1, top), "int32")
    ov_ub = T.alloc_shared((1, top), "float32")
    if visible <= top:
        with T.SimdVF():
            full = T.simd.pset(32)
            miss = T.simd.vdup(T.int32(-1), "int32", full)
            ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for c in T.serial(top // 64):
                if c < nvec:
                    ids = T.simd.vci(c * 64, "int32")
                    keep = T.simd.vcmps(ids, visible, full, "lt")
                    x = T.simd.vld(packed[0, c * 64], dist="NORM")
                    T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(ids, miss, keep), full, "NORM_B32")
                    T.simd.vsts(ov_ub[0, c * 64], T.simd.vsel(x, ninf, keep), full, "NORM_B32")
                else:
                    T.simd.vsts(oi_ub[0, c * 64], miss, full, "NORM_B32")
                    T.simd.vsts(ov_ub[0, c * 64], ninf, full, "NORM_B32")
    else:
        key_ub = T.alloc_shared((keys,), "uint32")
        lo_ub = T.alloc_shared((1,), "float32")
        ngt_ub = T.alloc_shared((1,), "int32")
        oif_ub = T.alloc_shared((top,), "float32")
        if visible % 64 != 0:
            with T.SimdVF():
                full = T.simd.pset(32)
                first = (nvec - 1) * 64
                ids = T.simd.vci(first, "int32")
                valid = T.simd.vcmps(ids, visible, full, "lt")
                x = T.simd.vld(packed[0, first], dist="NORM")
                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                T.simd.vsts(packed[0, first], T.simd.vsel(x, ninf, valid), full, "NORM_B32")
            T.ascend_pipe_barrier("PIPE_ALL")
        # Map finite floats to monotonically ordered unsigned keys, with both zeros tied.
        with T.SimdVF():
            full = T.simd.pset(32)
            sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
            ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
            zero = T.simd.vdup(T.uint32(0), "uint32", full)
            for c in T.serial(nvec):
                x = T.simd.vld(a_ub[0, c * 64], dist="NORM")
                bits = T.simd.vsel(zero, tirx.reinterpret("uint32x64", x), T.simd.vcmps(x, T.float32(0.0), op="eq"))
                negative = T.simd.vcmps(tirx.reinterpret("int32x64", bits), T.int32(0), op="lt")
                key = T.simd.vxor(bits, T.simd.vsel(ones, sign, negative))
                T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")
        T.ascend_pipe_barrier("PIPE_ALL")
        # For each digit, map lesser prefixes to bin 0 and greater prefixes to bin 127.
        # This keeps the same global rank for every digit. Digits occupy bins 1 through 64.
        with T.SimdVF():
            full = T.simd.pset(32)
            m16 = T.simd.pset(16)
            m8m4 = T.simd.pset(8, "PAT_M4")
            prefix = T.simd.alloc_var("uint32")
            prefix = T.simd.vdup(T.uint32(0), "uint32", full)
            nk = tirx.reinterpret("uint16", T.int16(nvec * 64 - top))
            digit_mask = T.simd.vdup(T.uint32(63), "uint32", full)
            below = T.simd.vdup(T.uint32(0), "uint32", full)
            above = T.simd.vdup(T.uint32(127), "uint32", full)
            zero16 = T.simd.vdup(T.int16(0), "int16", m16)
            one = T.simd.vdup(T.int16(1), "int16", m16)
            one32 = T.simd.vdup(T.uint32(1), "uint32", full)
            for digit in T.serial(6):
                shift = 30 - digit * 6
                lower = T.simd.vshls(prefix, 6)
                upper = T.simd.vor(lower, digit_mask)
                cum = T.simd.alloc_var("uint16")
                cum = T.simd.vdup(T.uint16(0), "uint16", m16)
                for c in T.serial(nvec):
                    key = T.simd.vld(key_ub[c * 64], dist="NORM")
                    shifted = T.simd.vshrs(key, shift)
                    small = T.simd.vcmp(shifted, lower, op="lt")
                    large = T.simd.vcmp(shifted, upper, op="gt")
                    bucket = T.simd.vadds(T.simd.vand(shifted, digit_mask), T.uint32(1))
                    bucket = T.simd.vsel(below, bucket, small)
                    bucket = T.simd.vsel(above, bucket, large)
                    bucketf = T.simd.vcvt(tirx.reinterpret("int32x64", bucket), "float32")
                    bucket16 = T.simd.vcvt(bucketf, "int16", round="ROUND_Z")
                    T.simd.chistv2(cum, T.simd.vcvt(bucket16, "uint8"), m8m4, bin=0)
                hit = T.simd.vcmps(cum, nk, op="le")
                counts = T.simd.vsel(one, zero16, hit)
                bin_index = T.simd.vdupv(T.simd.vcadd(counts), pos="POS_LOWEST")
                bin_float = T.simd.vcvt(bin_index, "float32")
                index = tirx.reinterpret("uint32x64", T.simd.vcvt(bin_float, "int32"))
                prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))
            sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
            ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
            positive = T.simd.vcmps(tirx.reinterpret("int32x64", prefix), T.int32(0), op="lt")
            cutoff = tirx.reinterpret("float32x64", T.simd.vxor(prefix, T.simd.vsel(sign, ones, positive)))
            T.simd.vsts(lo_ub[0], cutoff, dist="ONEPT_B32", extent=1)
        T.ascend_pipe_barrier("PIPE_ALL")
        cp = nvec * 64
        # pass A: count n_gt = #{x > lo}
        with T.SimdVF():
            ng = T.simd.alloc_var("int32")
            ng = T.simd.vdup(T.int32(0), "int32")
            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
            for c in T.serial(cp >> 6):
                x = T.simd.vld(a_ub[0, c * 64], dist="NORM")
                gt = T.simd.vcmp(x, lovb, op="gt")
                one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), gt)
                ng = T.simd.vadd(ng, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
            T.simd.vsts(ngt_ub[0], ng, dist="NORM_B32")
        T.ascend_pipe_barrier("PIPE_ALL")
        # pass B: keep all x>lo, then the first `need` of x==lo (by index)
        with T.SimdVF():
            runv = T.simd.alloc_var("int32")
            eqrv = T.simd.alloc_var("int32")
            runv = T.simd.vdup(T.int32(0), "int32")
            eqrv = T.simd.vdup(T.int32(0), "int32")
            ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
            needv = T.simd.vsub(T.simd.vdup(T.int32(top), "int32"), ngtv)
            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
            one_i = T.simd.vdup(T.int32(1), "int32")
            zero_i = T.simd.vdup(T.int32(0), "int32")
            for c in T.serial(cp >> 6):
                x = T.simd.vld(a_ub[0, c * 64], dist="NORM")
                gt = T.simd.vcmp(x, lovb, op="gt")
                eq = T.simd.vcmp(x, lovb, op="eq")
                eqp = T.simd.vusqz(eq, "int32")
                eqtot = T.simd.vadd(eqrv, eqp)
                ok_eq = T.simd.vcmp(eqtot, needv, op="lt")
                gti = T.simd.vsel(one_i, zero_i, gt)
                oki = T.simd.vsel(one_i, zero_i, ok_eq)
                tkeep = T.simd.vsel(oki, gti, eq)
                keep = T.simd.vcmps(tkeep, T.int32(0), op="ne")
                eqk = T.simd.vsel(oki, zero_i, eq)
                pos2 = T.simd.vusqz(keep, "int32")
                offi2 = T.simd.vadd(pos2, runv)
                off = tirx.reinterpret("uint32x64", offi2)
                T.simd.vscatter(x, ov_ub[0, 0], off, keep)
                idxf = T.simd.vcvt(T.simd.vci(c * 64, "int32"), "float32")
                T.simd.vscatter(idxf, oif_ub[0], off, keep)
                onek = T.simd.vsel(one_i, zero_i, keep)
                runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                tote = T.simd.vcadd(eqk)
                eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
        T.ascend_pipe_barrier("PIPE_ALL")
        with T.SimdVF():
            for c in T.serial(top // 64):
                f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                i = T.simd.vcvt(f, "int32")
                T.simd.vsts(oi_ub[0, c * 64], i, dist="NORM_B32")
        T.ascend_pipe_barrier("PIPE_ALL")
    T.copy(oi_ub[0, 0:top], oi[row, 0:top])
    T.copy(ov_ub[0, 0:top], ov[row, 0:top])


@T.macro
def _accumulate_decode_scores(dots, w, tile_scores):
    full = T.simd.pset(32)
    score = T.simd.alloc_local((2,), "float32")
    for c in T.unroll(2):
        score[c] = T.simd.vdup(T.float32(0), "float32", full)
    for head in T.serial(32):
        for c in T.unroll(2):
            x = T.simd.vld(dots[head, c * 64], "NORM")
            score[c] = T.simd.vadd(score[c], T.simd.vmuls(T.simd.vrelu(x, full), w[head], full), full)
    for c in T.unroll(2):
        T.simd.vsts(tile_scores[c * 64], score[c], full, "NORM_B32")


def _short_decode_single_kernel(keys, top):
    @T.prim_func
    def main(
        q: T.Tensor((32, 128), "bfloat16"),
        k: T.Tensor((keys, 128), "bfloat16"),
        weights: T.Tensor((32,), "float32"),
        lengths: T.Tensor((1,), "int32"),
        scratch_w: T.Tensor((keys,), "float32"),
        scratch_r: T.Tensor((keys,), "float32"),
        oi: T.Tensor((1, top), "int32"),
        ov: T.Tensor((1, top), "float32"),
    ):
        with T.MixedKernel(keys // 256) as (block, sid):
            query = T.alloc_l1((32, 128), "bfloat16")
            key = T.alloc_l1((256, 128), "bfloat16")
            query_l0 = T.alloc_l0a((32, 128), "bfloat16")
            key_l0 = T.alloc_l0b((256, 128), "bfloat16")
            products = T.alloc_l0c((32, 256), "float32")
            dots = T.alloc_shared((32, 128), "float32")
            w = T.alloc_shared((32,), "float32")
            tile_scores = T.alloc_shared((128,), "float32")
            for tile in T.Pipelined(block, block + 1, num_stages=2, annotations={"enable_offset": True}):
                T.copy(q, query, l2_cache_ctrl="NORMAL_PERS")
                T.copy(k[tile * 256, 0], key, l2_cache_ctrl="NORMAL_PERS")
                T.copy(query, query_l0)
                T.copy(key, key_l0)
                T.copy(weights, w, l2_cache_ctrl="NORMAL_PERS")
                T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                T.dual_copy(products, dots, unit_flag_ctrl=3)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    score = T.simd.alloc_local((2,), "float32")
                    for c in T.unroll(2):
                        score[c] = T.simd.vdup(T.float32(0), "float32", full)
                    for head in T.serial(32):
                        for c in T.unroll(2):
                            x = T.simd.vld(dots[head, c * 64], "NORM")
                            score[c] = T.simd.vadd(score[c], T.simd.vmuls(T.simd.vrelu(x, full), w[head], full), full)
                    for c in T.unroll(2):
                        T.simd.vsts(tile_scores[c * 64], score[c], full, "NORM_B32")
                col = tile * 256 + sid * 128
                T.copy(tile_scores, scratch_w[col : col + 128], l2_cache_ctrl="NORMAL_PERS")

            # Both vector subcores publish their scores before selection reads scratch.
            if sid == 0:
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            else:
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            for row in T.serial(block * 2 + sid, 1, keys // 128):
                packed = T.alloc_shared((1, keys), "float32")
                T.copy(scratch_r, packed, l2_cache_ctrl="NORMAL_PERS")
                T.ascend_pipe_barrier("PIPE_ALL")
                visible = T.min(keys, T.max(0, lengths[row]))
                _select_short_decode_topk(packed, visible, oi, ov, 0, keys, top)

    return main


def _short_decode_batched_kernel(batch, keys, top):
    tiles_per_row = keys // 256
    tiles = batch * tiles_per_row
    blocks = min(NUM_BLOCKS, tiles)

    @T.prim_func
    def main(
        q: T.Tensor((batch * 32, 128), "bfloat16"),
        k: T.Tensor((batch * keys, 128), "bfloat16"),
        weights: T.Tensor((batch, 32), "float32"),
        lengths: T.Tensor((batch,), "int32"),
        scratch_w: T.Tensor((batch, keys), "float32"),
        scratch_r: T.Tensor((batch, keys), "float32"),
        oi: T.Tensor((batch, top), "int32"),
        ov: T.Tensor((batch, top), "float32"),
    ):
        with T.MixedKernel(blocks) as (block, sid):
            first = block * tiles // blocks
            end = (block + 1) * tiles // blocks
            query = T.alloc_l1((32, 128), "bfloat16")
            key = T.alloc_l1((256, 128), "bfloat16")
            query_l0 = T.alloc_l0a((32, 128), "bfloat16")
            key_l0 = T.alloc_l0b((256, 128), "bfloat16")
            products = T.alloc_l0c((32, 256), "float32")
            dots = T.alloc_shared((32, 128), "float32")
            w = T.alloc_shared((32,), "float32")
            tile_scores = T.alloc_shared((128,), "float32")
            T.annotate_buffer_versions({key: 2, key_l0: 1, products: 2, dots: 2, tile_scores: 2})
            for row in T.serial(first // tiles_per_row, (end - 1) // tiles_per_row + 1):
                T.copy(q[row * 32, 0], query, l2_cache_ctrl="NORMAL_PERS")
                T.copy(query, query_l0)
                T.copy(weights[row, 0:32], w, l2_cache_ctrl="NORMAL_PERS")
                tile_first = T.max(first - row * tiles_per_row, 0)
                tile_end = T.min(end - row * tiles_per_row, tiles_per_row)
                for tile in T.Pipelined(tile_first, tile_end, num_stages=2, annotations={"enable_offset": True}):
                    col = tile * 256 + sid * 128
                    T.copy(k[row * keys + tile * 256, 0], key, l2_cache_ctrl="NORMAL_PERS")
                    T.copy(key, key_l0)
                    T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(products, dots, unit_flag_ctrl=3)
                    with T.SimdVF():
                        _accumulate_decode_scores(dots, w, tile_scores)
                    T.copy(tile_scores, scratch_w[row, col : col + 128], l2_cache_ctrl="NORMAL_PERS")

            if sid == 0:
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            else:
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            for row in T.serial(block * 2 + sid, batch, 2 * blocks):
                packed = T.alloc_shared((1, keys), "float32")
                T.copy(scratch_r[row, 0:keys], packed, l2_cache_ctrl="NORMAL_PERS")
                T.ascend_pipe_barrier("PIPE_ALL")
                visible = T.min(keys, T.max(0, lengths[row]))
                _select_short_decode_topk(packed, visible, oi, ov, row, keys, top)

    return main


@T.macro
def _pack_tile_keys(scores_ub, khi_tile, klo_tile, clv):
    """Pack each 128-column score tile into two uint16 order-key planes."""
    T.simd.mem_bar("VST_VLD")
    m16 = T.simd.pset(16)
    m32 = T.simd.pset(32)
    pos_xor = T.simd.vdup(T.int32(-2147483648), "int32", m32)
    neg_xor = T.simd.vdup(T.int32(-1), "int32", m32)
    zero32 = T.simd.vdup(T.int32(0), "int32", m32)
    for c in T.unroll(2):
        lane = T.simd.vci(c * 64, "int32")
        vis = T.simd.vcmps(lane, clv, m32, "lt")
        v = T.simd.vld(scores_ub[c * 64], "NORM")
        bits = T.reinterpret(v, "int32x64")
        neg = T.simd.vcmps(bits, T.int32(0), m32, "lt")
        key = T.simd.vxor(bits, T.simd.vsel(neg_xor, pos_xor, neg), m32)
        key = T.simd.vsel(key, zero32, vis)
        khi_words = T.reinterpret(T.simd.vshrs(key, 16, m32), "uint16x128")
        T.simd.vsts(khi_tile[0, c * 64], khi_words, m16, "PK_B32")
        klo_words = T.reinterpret(key, "uint16x128")
        T.simd.vsts(klo_tile[0, c * 64], klo_words, m16, "PK_B32")


def _long_fused_kernel(batch, keys, top):
    """Fuse scoring and exact Top-K through GM-resident order-key planes."""
    tiles_per_row = keys // 256
    tiles = batch * tiles_per_row
    blocks = min(NUM_BLOCKS, tiles)

    @T.prim_func
    def main(
        q: T.Tensor((batch * 32, 128), "bfloat16"),
        k: T.Tensor((batch * keys, 128), "bfloat16"),
        weights: T.Tensor((batch, 32), "float32"),
        lengths: T.Tensor((batch,), "int32"),
        khi_w: T.Tensor((batch, keys), "uint16"),
        khi_r: T.Tensor((batch, keys), "uint16"),
        klo_w: T.Tensor((batch, keys), "uint16"),
        klo_r: T.Tensor((batch, keys), "uint16"),
        oi: T.Tensor((batch, top), "int32"),
        ov: T.Tensor((batch, top), "float32"),
    ):
        with T.MixedKernel(blocks) as (block, sid):
            first = block * tiles // blocks
            end = (block + 1) * tiles // blocks
            query = T.alloc_l1((32, 128), "bfloat16")
            key = T.alloc_l1((256, 128), "bfloat16")
            query_l0 = T.alloc_l0a((32, 128), "bfloat16")
            key_l0 = T.alloc_l0b((256, 128), "bfloat16")
            products = T.alloc_l0c((32, 256), "float32")
            dots = T.alloc_shared((32, 128), "float32")
            w = T.alloc_shared((32,), "float32")
            tile_scores = T.alloc_shared((128,), "float32")
            khi_tile = T.alloc_shared((1, 128), "uint16")
            klo_tile = T.alloc_shared((1, 128), "uint16")
            T.annotate_buffer_versions({key: 2, key_l0: 1, products: 2, dots: 2, tile_scores: 2, khi_tile: 2, klo_tile: 2})
            for row in T.serial(first // tiles_per_row, (end - 1) // tiles_per_row + 1):
                row_clv = T.min(keys, T.max(0, lengths[row]))
                T.copy(q[row * 32, 0], query, l2_cache_ctrl="NORMAL_PERS")
                T.copy(query, query_l0)
                T.copy(weights[row, 0:32], w, l2_cache_ctrl="NORMAL_PERS")
                tile_first = T.max(first - row * tiles_per_row, 0)
                tile_end = T.min(end - row * tiles_per_row, tiles_per_row)
                for tile in T.Pipelined(tile_first, tile_end, num_stages=2, annotations={"enable_offset": True}):
                    col = tile * 256 + sid * 128
                    T.copy(k[row * keys + tile * 256, 0], key, l2_cache_ctrl="NORMAL_PERS")
                    T.copy(key, key_l0)
                    T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(products, dots, unit_flag_ctrl=3)
                    with T.SimdVF():
                        _accumulate_decode_scores(dots, w, tile_scores)
                        _pack_tile_keys(tile_scores, khi_tile, klo_tile, T.min(128, T.max(0, row_clv - col)))
                    T.copy(khi_tile, khi_w[row, col : col + 128], l2_cache_ctrl="NORMAL_PERS")
                    T.copy(klo_tile, klo_w[row, col : col + 128], l2_cache_ctrl="NORMAL_PERS")

            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            for row in T.serial(block * 2 + sid, batch, 2 * blocks):
                khi_ub = T.alloc_shared((1, keys), "uint16")
                klo_ub = T.alloc_shared((1, keys), "uint16")
                khi_bytes = T.view(khi_ub, shape=(1, keys * 2), dtype="uint8")
                klo_bytes = T.view(klo_ub, shape=(1, keys * 2), dtype="uint8")
                clv_ub = T.alloc_shared((1,), "int32")
                ids16_ub = T.alloc_shared((top,), "uint16")
                khi16_ub = T.alloc_shared((top + 64,), "uint16")
                klo16_ub = T.alloc_shared((top + 128,), "uint16")
                oi_ub = T.alloc_shared((1, top), "int32")
                ov_ub = T.alloc_shared((1, top), "float32")
                T.copy(khi_r[row, 0:keys], khi_ub, l2_cache_ctrl="NORMAL_PERS")
                T.copy(klo_r[row, 0:keys], klo_ub, l2_cache_ctrl="NORMAL_PERS")
                row_clv = T.min(keys, T.max(0, lengths[row]))
                clv_ub[0] = row_clv
                _select_topk_u32(
                    khi_ub, klo_ub, khi_bytes, klo_bytes, clv_ub, row_clv, keys, top, ids16_ub, khi16_ub, klo16_ub, oi_ub, ov_ub
                )
                T.copy(oi_ub[0, 0:top], oi[row, 0:top])
                T.copy(ov_ub[0, 0:top], ov[row, 0:top])

    return main


def fused_wide_kernel(
    batch,
    rows,
    keys,
    top,
    kpad,
    apply_mask=True,
    offset=0,
    logical_keys=None,
    scalar_lengths=False,
    transposed_lengths=False,
    int64_lengths=False,
):
    logical_keys = keys if logical_keys is None else logical_keys
    assert 1 <= logical_keys <= keys <= 65536 and keys % 8192 == 0
    assert (0 < top <= kpad <= 512 and kpad % 64 == 0) or ((batch, rows, logical_keys, top, kpad) == (1, 1, 65536, 513, 576))
    complete_tiles = logical_keys // 256
    tail_keys = logical_keys % 256
    rows_total = batch * rows
    ch = min(keys, 8192)
    tiles_per_row = keys // 256
    tiles = rows_total * tiles_per_row
    blocks = min(NUM_BLOCKS, tiles)
    lengths_type = T.int32 if scalar_lengths else T.Tensor((rows_total,), "int32")
    if int64_lengths:
        lengths_type = T.Tensor((rows_total,), "int64")
    if transposed_lengths:
        lengths_type = T.StridedTensor((batch, rows), (1, batch), "int32")

    @T.prim_func
    def main(
        q: T.Tensor((rows_total * 32, 128), "bfloat16"),
        k: T.Tensor((batch * logical_keys, 128), "bfloat16"),
        weights: T.Tensor((rows_total, 32), "float32"),
        lengths: lengths_type,
        khi_w: T.Tensor((1, rows_total * keys), "uint16"),
        khi_r: T.Tensor((1, rows_total * keys), "uint16"),
        klo_w: T.Tensor((1, rows_total * keys), "uint16"),
        klo_r: T.Tensor((1, rows_total * keys), "uint16"),
        oi: T.Tensor((rows_total, top), "int32"),
        ov: T.Tensor((rows_total, top), "float32"),
    ):
        with T.MixedKernel(blocks) as (block, sid):
            first = block * tiles // blocks
            end = (block + 1) * tiles // blocks
            query = T.alloc_l1((32, 128), "bfloat16")
            key = T.alloc_l1((256, 128), "bfloat16")
            query_l0 = T.alloc_l0a((32, 128), "bfloat16")
            key_l0 = T.alloc_l0b((256, 128), "bfloat16")
            products = T.alloc_l0c((32, 256), "float32")
            dots = T.alloc_shared((32, 128), "float32")
            w = T.alloc_shared((32,), "float32")
            tile_scores = T.alloc_shared((128,), "float32")
            khi_tile = T.alloc_shared((1, 128), "uint16")
            klo_tile = T.alloc_shared((1, 128), "uint16")
            T.annotate_buffer_versions({key: 2, key_l0: 1, products: 2, dots: 2, tile_scores: 2, khi_tile: 2, klo_tile: 2})
            for row in T.serial(first // tiles_per_row, (end - 1) // tiles_per_row + 1):
                row_clv = logical_keys
                if apply_mask:
                    length = lengths if scalar_lengths else (lengths[row // rows, row % rows] if transposed_lengths else lengths[row])
                    if int64_lengths:
                        length = T.Cast("int32", length)
                    row_clv = T.min(logical_keys, T.max(0, length))
                T.copy(q[row * 32, 0], query, l2_cache_ctrl="NORMAL_PERS")
                T.copy(query, query_l0)
                T.copy(weights[row, 0:32], w, l2_cache_ctrl="NORMAL_PERS")
                tile_first = T.max(first - row * tiles_per_row, 0)
                tile_end = T.min(end - row * tiles_per_row, tiles_per_row)
                for tile in T.Pipelined(tile_first, tile_end, num_stages=2, annotations={"enable_offset": True}):
                    col = tile * 256 + sid * 128
                    batch_base = (row // rows) * logical_keys
                    if logical_keys < 256:
                        for repeat in T.serial(256 // logical_keys):
                            start = repeat * logical_keys
                            T.copy(k[batch_base : batch_base + logical_keys, 0:128], key[start : start + logical_keys, 0:128])
                        if 256 % logical_keys:
                            start = (256 // logical_keys) * logical_keys
                            T.copy(k[batch_base : batch_base + 256 % logical_keys, 0:128], key[start:256, 0:128])
                    elif tile < complete_tiles:
                        T.copy(k[batch_base + tile * 256, 0], key, l2_cache_ctrl="NORMAL_PERS")
                    else:
                        T.copy(k[batch_base, 0], key, l2_cache_ctrl="NORMAL_PERS")
                        if tail_keys > 0 and tile == complete_tiles:
                            start = batch_base + complete_tiles * 256
                            T.copy(k[start : start + tail_keys, 0:128], key[0:tail_keys, 0:128], l2_cache_ctrl="NORMAL_PERS")
                    T.copy(key, key_l0)
                    T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(products, dots, unit_flag_ctrl=3)
                    with T.SimdVF():
                        _accumulate_decode_scores(dots, w, tile_scores)
                        _pack_tile_keys(tile_scores, khi_tile, klo_tile, T.min(128, T.max(0, row_clv - col)))
                    T.copy(khi_tile, khi_w[0, row * keys + col : row * keys + col + 128], l2_cache_ctrl="NORMAL_PERS")
                    T.copy(klo_tile, klo_w[0, row * keys + col : row * keys + col + 128], l2_cache_ctrl="NORMAL_PERS")

            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            for row in T.serial(block * 2 + sid, rows_total, 2 * blocks):
                visible = logical_keys
                if apply_mask:
                    length = lengths if scalar_lengths else (lengths[row // rows, row % rows] if transposed_lengths else lengths[row])
                    if int64_lengths:
                        length = T.Cast("int32", length)
                    visible = T.min(logical_keys, T.max(0, length))
                khi_chunk = T.alloc_shared((1, ch), "uint16")
                klo_chunk = T.alloc_shared((1, ch), "uint16")
                khi_cb = T.view(khi_chunk, shape=(1, ch * 2), dtype="uint8")
                klo_cb = T.view(klo_chunk, shape=(1, ch * 2), dtype="uint8")
                state_ub = T.alloc_shared((1, 384), "uint16")
                hist_ub = T.alloc_shared((1, 512), "uint16")
                gpos_ub = T.alloc_shared((1, 256), "uint16")
                ids16_ub = T.alloc_shared((kpad,), "uint16")
                khi16_ub = T.alloc_shared((kpad + 64,), "uint16")
                klo16_ub = T.alloc_shared((kpad + 128,), "uint16")
                oi_ub = T.alloc_shared((1, kpad), "int32")
                ov_ub = T.alloc_shared((1, kpad), "float32")
                clv_ub = T.alloc_shared((1,), "int32")
                clv_ub[0] = visible
                _select_topk_u32_gm(
                    khi_r,
                    klo_r,
                    row * keys,
                    clv_ub,
                    visible,
                    keys,
                    top,
                    ch,
                    ids16_ub,
                    khi16_ub,
                    klo16_ub,
                    oi_ub,
                    ov_ub,
                    khi_chunk,
                    khi_cb,
                    klo_chunk,
                    klo_cb,
                    state_ub,
                    hist_ub,
                    gpos_ub,
                )
                if offset:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for c in T.serial(kpad // 64):
                            idx = T.simd.vld(oi_ub[0, c * 64], "NORM_B32")
                            valid = T.simd.vcmps(idx, 0, full, "ge")
                            shifted = T.simd.vadds(idx, T.int32(offset))
                            T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(shifted, idx, valid), full, "NORM_B32")
                T.copy(oi_ub[0, 0:top], oi[row, 0:top])
                T.copy(ov_ub[0, 0:top], ov[row, 0:top])

    return main


@T.macro
def _accumulate_prefill_scores_aligned(
    dots,
    head_weight,
    packed,
    col,
    half,
    tile,
):
    """Store weighted FP32 scores for the rows owned by one vector subcore."""
    lane = 64
    vectors = tile // lane
    m32 = T.simd.pset(32)

    accum = T.simd.alloc_local((half, vectors), "float32")
    for j in T.Unroll(vectors, explicit=True):
        for q in T.Unroll(half, explicit=True):
            accum[q, j] = T.simd.vdup(T.float32(0), "float32", m32)

    values = T.simd.alloc_local((2, 2, vectors), "float32")
    weights = T.simd.alloc_local((2, 2), "float32")
    for pair in T.serial(16):
        for rp in T.Unroll(half // 2, explicit=True):
            for h in T.Unroll(2, explicit=True):
                head = pair * 2 + h
                for q in T.Unroll(2, explicit=True):
                    row = rp * 2 + q
                    weights[h, q] = T.simd.vld(head_weight[row, head], "BRC_B32")
                    for j in T.Unroll(vectors, explicit=True):
                        values[h, q, j] = T.simd.vld(dots[row * 32 + head, j * lane], "NORM")
            for h in T.Unroll(2, explicit=True):
                for q in T.Unroll(2, explicit=True):
                    for j in T.Unroll(vectors, explicit=True):
                        val = T.simd.vrelu(values[h, q, j], m32)
                        T.simd.vmula(accum[rp * 2 + q, j], val, weights[h, q], m32)

    for q in T.Unroll(half, explicit=True):
        for j in T.Unroll(vectors, explicit=True):
            T.simd.vsts(packed[q, col + j * lane], accum[q, j], m32, "NORM_B32")


@tilelang.jit(target="ascend")
def _prefill_radix_aligned_kernel(batch, rows, keys, top, launch_blocks):
    """Fuse query-resident scoring with full-row FP32 radix selection."""
    group = 8
    half = 4
    tile = 128
    groups_per_batch = rows // group
    active_per_batch = groups_per_batch
    total_active = batch * active_per_batch
    split_b = batch > 1 and launch_blocks >= batch and (launch_blocks % batch == 0)
    k_l2 = "NORMAL_PERS"
    q_l2 = "NOTALLOC_CLEAN"
    o_l2 = "NOTALLOC_PW"

    @T.prim_func
    def main(
        Q: T.Tensor((batch * rows * 32, 128), "bfloat16"),
        K: T.Tensor((batch * keys, 128), "bfloat16"),
        W: T.Tensor((batch * rows, 32), "float32"),
        Lengths: T.Tensor((batch * rows,), "int32"),
        OI: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),
        OV: T.Tensor((batch, groups_per_batch, 2, half, top), "float32"),
    ):
        with T.MixedKernel(launch_blocks) as (block, sid):
            if total_active > 0:
                stride = launch_blocks // batch if split_b else launch_blocks
                lane0 = block % stride if split_b else block
                n_items = active_per_batch if split_b else total_active
                active_steps = (n_items + stride - 1 - lane0) // stride

                for step in T.serial(active_steps):
                    r_lane = lane0 + (step & 1) * (stride - 1 - 2 * lane0)
                    is_full = T.Cast("int32", (step + 1) * stride <= n_items)
                    rank = step * stride + lane0 + is_full * (r_lane - lane0)
                    batch_id = (block // stride) if split_b else (rank % batch)
                    local_group = groups_per_batch - 1 - (rank if split_b else rank // batch)
                    local_row = local_group * group
                    row = batch_id * rows + local_row

                    packed = T.alloc_shared((half, keys), "float32")
                    head_weight = T.alloc_shared((half, 32), "float32")
                    q_l1 = T.alloc_l1((group * 32, 128), "bfloat16")
                    q_l0 = T.alloc_l0a((group * 32, 128), "bfloat16")
                    key = T.alloc_l1((tile, 128), "bfloat16")
                    key_l0 = T.alloc_l0b((tile, 128), "bfloat16")
                    prod = T.alloc_l0c((group * 32, tile), "float32")
                    dots = T.alloc_shared((half * 32, tile), "float32")

                    T.copy(Q[row * 32, 0], q_l1, l2_cache_ctrl=q_l2)
                    T.copy(q_l1, q_l0)
                    T.annotate_buffer_versions(
                        {
                            key: 2,
                            key_l0: 2,
                            prod: 2,
                            dots: 2,
                        }
                    )

                    T.copy(W[row + sid * half, 0], head_weight, l2_cache_ctrl=q_l2)
                    end = T.min(
                        keys,
                        T.max(
                            0,
                            T.max(
                                T.max(T.max(Lengths[row + 0], Lengths[row + 1]), T.max(Lengths[row + 2], Lengths[row + 3])),
                                T.max(T.max(Lengths[row + 4], Lengths[row + 5]), T.max(Lengths[row + 6], Lengths[row + 7])),
                            ),
                        ),
                    )
                    n_parts = T.ceildiv(end, tile)
                    for part in T.Pipelined(
                        n_parts,
                        num_stages=3,
                        annotations={"enable_offset": True},
                    ):
                        col = part * tile
                        key_off = batch_id * keys + col
                        T.copy(K[key_off, 0], key, l2_cache_ctrl=k_l2)
                        T.copy(key, key_l0)
                        T.gemm(
                            q_l0,
                            key_l0,
                            prod,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(prod, dots, unit_flag_ctrl=3)
                        with T.SimdVF():
                            _accumulate_prefill_scores_aligned(
                                dots,
                                head_weight,
                                packed,
                                col,
                                half,
                                tile,
                            )

                    T.ascend_pipe_barrier("PIPE_ALL")
                    for rnd in T.serial(half):
                        visible = T.min(keys, T.max(0, Lengths[row + sid * half + rnd]))
                        nvec = T.ceildiv(visible, 64)
                        a_ub = packed
                        oi_ub = T.alloc_shared((1, top), "int32")
                        ov_ub = T.alloc_shared((1, top), "float32")
                        if visible <= top:
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                miss = T.simd.vdup(T.int32(-1), "int32", full)
                                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                for c in T.serial(top // 64):
                                    if c < nvec:
                                        ids = T.simd.vci(c * 64, "int32")
                                        keep = T.simd.vcmps(ids, visible, full, "lt")
                                        x = T.simd.vld(packed[rnd, c * 64], dist="NORM")
                                        T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(ids, miss, keep), full, "NORM_B32")
                                        T.simd.vsts(ov_ub[0, c * 64], T.simd.vsel(x, ninf, keep), full, "NORM_B32")
                                    else:
                                        T.simd.vsts(oi_ub[0, c * 64], miss, full, "NORM_B32")
                                        T.simd.vsts(ov_ub[0, c * 64], ninf, full, "NORM_B32")
                        else:
                            key_ub = T.alloc_shared((keys,), "uint32")
                            lo_ub = T.alloc_shared((1,), "float32")
                            ngt_ub = T.alloc_shared((1,), "int32")
                            oif_ub = T.alloc_shared((top,), "float32")
                            if visible % 64 != 0:
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    first = (nvec - 1) * 64
                                    ids = T.simd.vci(first, "int32")
                                    valid = T.simd.vcmps(ids, visible, full, "lt")
                                    x = T.simd.vld(packed[rnd, first], dist="NORM")
                                    ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                    T.simd.vsts(packed[rnd, first], T.simd.vsel(x, ninf, valid), full, "NORM_B32")
                                T.ascend_pipe_barrier("PIPE_ALL")
                            # Map finite floats to monotonically ordered unsigned keys, with both zeros tied.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
                                ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
                                zero = T.simd.vdup(T.uint32(0), "uint32", full)
                                for c in T.serial(nvec):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    bits = T.simd.vsel(zero, tirx.reinterpret("uint32x64", x), T.simd.vcmps(x, T.float32(0.0), op="eq"))
                                    negative = T.simd.vcmps(tirx.reinterpret("int32x64", bits), T.int32(0), op="lt")
                                    key = T.simd.vxor(bits, T.simd.vsel(ones, sign, negative))
                                    T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # For each digit, map lesser prefixes to bin 0 and greater prefixes to bin 127.
                            # This keeps the same global rank for every digit. Digits occupy bins 1 through 64.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                m16 = T.simd.pset(16)
                                m8m4 = T.simd.pset(8, "PAT_M4")
                                prefix = T.simd.alloc_var("uint32")
                                prefix = T.simd.vdup(T.uint32(0), "uint32", full)
                                nk = tirx.reinterpret("uint16", T.int16(nvec * 64 - top))
                                digit_mask = T.simd.vdup(T.uint32(63), "uint32", full)
                                below = T.simd.vdup(T.uint32(0), "uint32", full)
                                above = T.simd.vdup(T.uint32(127), "uint32", full)
                                zero16 = T.simd.vdup(T.int16(0), "int16", m16)
                                one = T.simd.vdup(T.int16(1), "int16", m16)
                                one32 = T.simd.vdup(T.uint32(1), "uint32", full)
                                for digit in T.serial(6):
                                    shift = 30 - digit * 6
                                    lower = T.simd.vshls(prefix, 6)
                                    upper = T.simd.vor(lower, digit_mask)
                                    cum = T.simd.alloc_var("uint16")
                                    cum = T.simd.vdup(T.uint16(0), "uint16", m16)
                                    for c in T.serial(nvec):
                                        key = T.simd.vld(key_ub[c * 64], dist="NORM")
                                        shifted = T.simd.vshrs(key, shift)
                                        small = T.simd.vcmp(shifted, lower, op="lt")
                                        large = T.simd.vcmp(shifted, upper, op="gt")
                                        bucket = T.simd.vadds(T.simd.vand(shifted, digit_mask), T.uint32(1))
                                        bucket = T.simd.vsel(below, bucket, small)
                                        bucket = T.simd.vsel(above, bucket, large)
                                        bucketf = T.simd.vcvt(tirx.reinterpret("int32x64", bucket), "float32")
                                        bucket16 = T.simd.vcvt(bucketf, "int16", round="ROUND_Z")
                                        T.simd.chistv2(cum, T.simd.vcvt(bucket16, "uint8"), m8m4, bin=0)
                                    hit = T.simd.vcmps(cum, nk, op="le")
                                    counts = T.simd.vsel(one, zero16, hit)
                                    bin_index = T.simd.vdupv(T.simd.vcadd(counts), pos="POS_LOWEST")
                                    bin_float = T.simd.vcvt(bin_index, "float32")
                                    index = tirx.reinterpret("uint32x64", T.simd.vcvt(bin_float, "int32"))
                                    prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))
                                sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
                                ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
                                positive = T.simd.vcmps(tirx.reinterpret("int32x64", prefix), T.int32(0), op="lt")
                                cutoff = tirx.reinterpret("float32x64", T.simd.vxor(prefix, T.simd.vsel(sign, ones, positive)))
                                T.simd.vsts(lo_ub[0], cutoff, dist="ONEPT_B32", extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            cp = nvec * 64
                            # pass A: count n_gt = #{x > lo}
                            with T.SimdVF():
                                ng = T.simd.alloc_var("int32")
                                ng = T.simd.vdup(T.int32(0), "int32")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    gt = T.simd.vcmp(x, lovb, op="gt")
                                    one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), gt)
                                    ng = T.simd.vadd(ng, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
                                T.simd.vsts(ngt_ub[0], ng, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # pass B: keep all x>lo, then the first `need` of x==lo (by index)
                            with T.SimdVF():
                                runv = T.simd.alloc_var("int32")
                                eqrv = T.simd.alloc_var("int32")
                                runv = T.simd.vdup(T.int32(0), "int32")
                                eqrv = T.simd.vdup(T.int32(0), "int32")
                                ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                needv = T.simd.vsub(T.simd.vdup(T.int32(top), "int32"), ngtv)
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                one_i = T.simd.vdup(T.int32(1), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    gt = T.simd.vcmp(x, lovb, op="gt")
                                    eq = T.simd.vcmp(x, lovb, op="eq")
                                    eqp = T.simd.vusqz(eq, "int32")
                                    eqtot = T.simd.vadd(eqrv, eqp)
                                    ok_eq = T.simd.vcmp(eqtot, needv, op="lt")
                                    gti = T.simd.vsel(one_i, zero_i, gt)
                                    oki = T.simd.vsel(one_i, zero_i, ok_eq)
                                    tkeep = T.simd.vsel(oki, gti, eq)
                                    keep = T.simd.vcmps(tkeep, T.int32(0), op="ne")
                                    eqk = T.simd.vsel(oki, zero_i, eq)
                                    pos2 = T.simd.vusqz(keep, "int32")
                                    offi2 = T.simd.vadd(pos2, runv)
                                    off = tirx.reinterpret("uint32x64", offi2)
                                    T.simd.vscatter(x, ov_ub[0, 0], off, keep)
                                    idxf = T.simd.vcvt(T.simd.vci(c * 64, "int32"), "float32")
                                    T.simd.vscatter(idxf, oif_ub[0], off, keep)
                                    onek = T.simd.vsel(one_i, zero_i, keep)
                                    runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                    tote = T.simd.vcadd(eqk)
                                    eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimdVF():
                                for c in T.serial(top // 64):
                                    f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                                    i = T.simd.vcvt(f, "int32")
                                    T.simd.vsts(oi_ub[0, c * 64], i, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(oi_ub, OI[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)
                        T.copy(ov_ub, OV[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)

    return main
