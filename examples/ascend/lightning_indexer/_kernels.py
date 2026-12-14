"""AscendC kernels for the DeepSeek V4.1 Lightning Indexer example.

The implementation was adapted from the TileLang MLIR Ascend indexer.
"""

import functools

import tilelang
import tilelang.ascend.language as T
from tvm import tirx


H = 32
D = 128
BLK_N_BIG = 512
BLK_N_SMALL = 256
NUM_BLOCKS = 28
MASK_BLOCKS = 56  # mask is vector-only; use the full AIV count
VL = 64
QG = 2
NL = 3  # refinement levels after the first histogram
CAP = 8192
BLK_N = 512
GPT = 2


def _chunk(n):
    c = min(4096, n)
    while n % c != 0:
        c //= 2
    return c


@tilelang.jit(target="ascend")
def _score_kernel_big(
    h: int = H,
    d: int = D,
    blk_n: int = BLK_N_BIG,
    num_blocks: int = NUM_BLOCKS,
    mchunks: int = 1,
    gpc: int = 1,
    qg: int = QG,
    m: int = 0,
    n: int = 0,
    bsz: int = 1,
    use_vis: int = 0,
):
    half = blk_n // 2
    nchunk = half // VL

    @T.prim_func
    def main(
        q: T.Tensor((bsz * m * h, d), "bfloat16"),
        k: T.Tensor((bsz * n, d), "bfloat16"),
        w: T.Tensor((bsz * m, h), "float32"),
        vis: T.Tensor((bsz * m,), "int32"),
        o: T.Tensor((bsz * m * n,), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for t in T.Persistent([bsz * nt * mchunks], num_blocks, bx):
                b = t // (nt * mchunks)
                rem = t % (nt * mchunks)
                kt = rem // mchunks
                mc = rem % mchunks
                k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                q_l1a = T.alloc_l1((qg * h, d), "bfloat16")
                q_l1b = T.alloc_l1((qg * h, d), "bfloat16")
                acc0 = T.alloc_l0c((qg * h, blk_n), "float32")
                acc1 = T.alloc_l0c((qg * h, blk_n), "float32")
                lg0 = T.alloc_shared((qg * h, half), "float32")
                lg1 = T.alloc_shared((qg * h, half), "float32")
                w_a = T.alloc_shared((qg, h), "float32")
                w_b = T.alloc_shared((qg, h), "float32")
                ob0 = T.alloc_shared((qg * half,), "float32")
                ob1 = T.alloc_shared((qg * half,), "float32")

                # Skip a whole (kt, mc) task when none of its query rows
                # can see this K tile.  vis is nondecreasing over the
                # task rows for causal prefill and constant for decode, so
                # the last row is the maximum.
                if use_vis > 0:
                    _vals = [vis[b * m + mc * gpc * qg + rv] for rv in range(gpc * qg)]
                    mxv = functools.reduce(lambda a, v: T.max(a, v), _vals[1:], _vals[0])
                    run = mxv > kt * blk_n
                else:
                    run = True
                if run:
                    T.copy(k[b * n + kt * blk_n, 0], k_l1)
                    for gp in T.Pipelined(gpc // 2, num_stages=2):
                        for acc, lg, ob, off, qb, wb in ((acc0, lg0, ob0, 0, q_l1a, w_a), (acc1, lg1, ob1, 1, q_l1b, w_b)):
                            g = mc * gpc + gp * 2 + off
                            im0 = g * qg
                            T.copy(q[(b * m + im0) * h, 0], qb)
                            T.copy(w[b * m + im0, 0], wb)
                            T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                            T.dual_copy(acc, lg)
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                for qi in T.unroll(qg):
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
                                        T.simd.vsts(ob[qi * half + c * VL], accv[c], full)
                            for qi in T.unroll(qg):
                                base = (b * m + im0 + qi) * n + kt * blk_n
                                T.dual_copy(ob[qi * half : (qi + 1) * half], o[base : base + blk_n])
                    if gpc % 2 == 1:
                        g = mc * gpc + gpc - 1
                        im0 = g * qg
                        T.copy(q[(b * m + im0) * h, 0], q_l1a)
                        T.copy(w[b * m + im0, 0], w_a)
                        T.gemm(q_l1a, k_l1, acc0, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc0, lg0)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(qg):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(h):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg0[qi * h + j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), w_a[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob0[qi * half + c * VL], accv[c], full)
                        for qi in T.unroll(qg):
                            base = (b * m + im0 + qi) * n + kt * blk_n
                            T.dual_copy(ob0[qi * half : (qi + 1) * half], o[base : base + blk_n])

    return main


@tilelang.jit(target="ascend")
def _score_kernel_small(
    h: int = H, d: int = D, blk_n: int = BLK_N_SMALL, num_blocks: int = NUM_BLOCKS, mchunks: int = 1, rows: int = 1, bsz: int = 1
):
    n = T.symbolic("n")
    nchunk = blk_n // 2 // VL

    @T.prim_func
    def main(
        q: T.Tensor((bsz * rows, h, d), "bfloat16"),
        k: T.Tensor((bsz * n, d), "bfloat16"),
        w: T.Tensor((bsz * rows, h), "float32"),
        o: T.Tensor((bsz * rows * n,), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for t in T.Persistent([bsz * nt * mchunks], num_blocks, bx):
                b = t // (nt * mchunks)
                rem = t % (nt * mchunks)
                kt = rem // mchunks
                mc = rem % mchunks
                k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                q_l1 = T.alloc_l1((h, d), "bfloat16")
                q_l0a = T.alloc_l0a((h, d), "bfloat16")
                k_l0b = T.alloc_l0b((blk_n, d), "bfloat16")
                acc0 = T.alloc_l0c((h, blk_n), "float32")
                acc1 = T.alloc_l0c((h, blk_n), "float32")
                lg0 = T.alloc_shared((h, blk_n // 2), "float32")
                lg1 = T.alloc_shared((h, blk_n // 2), "float32")
                w_ub = T.alloc_shared((h,), "float32")
                ob0 = T.alloc_shared((blk_n // 2,), "float32")
                ob1 = T.alloc_shared((blk_n // 2,), "float32")

                T.copy(k[b * n + kt * blk_n, 0], k_l1)
                T.copy(k_l1, k_l0b)
                for rp in T.Pipelined(rows // 2, num_stages=4):
                    for acc, lg, ob, off in ((acc0, lg0, ob0, 0), (acc1, lg1, ob1, 1)):
                        im = mc * rows + rp * 2 + off
                        T.copy(q[b * rows + im, 0, 0], q_l1)
                        T.copy(w[b * rows + im, 0], w_ub)
                        T.copy(q_l1, q_l0a)
                        T.gemm(q_l0a, k_l0b, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            accv = T.simd.alloc_local((nchunk,), "float32")
                            for c in T.unroll(nchunk):
                                accv[c] = T.simd.vdup(0.0, "float32", full)
                            for j in T.serial(h):
                                for c in T.unroll(nchunk):
                                    xr = T.simd.vld(lg[j, c * VL])
                                    accv[c] = T.simd.vadd(
                                        accv[c],
                                        T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[j], full),
                                        full,
                                    )
                            for c in T.unroll(nchunk):
                                T.simd.vsts(ob[c * VL], accv[c], full)
                        base = (b * rows + im) * n + kt * blk_n
                        T.dual_copy(ob, o[base : base + blk_n])
                if rows % 2 == 1:
                    im = mc * rows + rows - 1
                    T.copy(q[b * rows + im, 0, 0], q_l1)
                    T.copy(w[b * rows + im, 0], w_ub)
                    T.copy(q_l1, q_l0a)
                    T.gemm(q_l0a, k_l0b, acc0, transpose_B=True, clear_accum=True)
                    T.dual_copy(acc0, lg0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        accv = T.simd.alloc_local((nchunk,), "float32")
                        for c in T.unroll(nchunk):
                            accv[c] = T.simd.vdup(0.0, "float32", full)
                        for j in T.serial(h):
                            for c in T.unroll(nchunk):
                                xr = T.simd.vld(lg0[j, c * VL])
                                accv[c] = T.simd.vadd(
                                    accv[c],
                                    T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[j], full),
                                    full,
                                )
                        for c in T.unroll(nchunk):
                            T.simd.vsts(ob0[c * VL], accv[c], full)
                    base = (b * rows + im) * n + kt * blk_n
                    T.dual_copy(ob0, o[base : base + blk_n])

    return main


@tilelang.jit(target="ascend")
def _mask_kernel(tile: int = 4096, num_blocks: int = NUM_BLOCKS):
    # `tile` must divide n; the caller picks 512 or 4096 (n is a multiple of 512).
    m = T.symbolic("m")
    n = T.symbolic("n")

    @T.prim_func
    def main(
        o: T.Tensor((m, n), "float32"),
        cl: T.Tensor((m,), "int32"),
    ):
        with T.Kernel(num_blocks) as bx:
            neg_ub = T.alloc_shared((tile,), "float32")
            head_ub = T.alloc_shared((tile,), "float32")
            with T.SimdVF():
                full = T.simd.pset(32)
                neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                for c in T.unroll(tile // VL):
                    T.simd.vsts(neg_ub[c * VL], neg, full)
            for row in T.Persistent([m], num_blocks, bx):
                start = cl[row]
                if start < n:
                    # The tile containing `start` may have a valid prefix
                    # [base, start): load it, mask the suffix in UB, write back.
                    base = (start // tile) * tile
                    off = start - base
                    T.copy(o[row, base : base + tile], head_ub)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                        a = (off // VL) * VL
                        lane = T.simd.vci(a, "int32")
                        keep = T.simd.vcmps(lane, off, op="ge")
                        T.simd.vsts(head_ub[a], neg, keep)
                        for c in T.serial((a + VL) // VL, tile // VL):
                            T.simd.vsts(head_ub[c * VL], neg, full)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(head_ub, o[row, base : base + tile])
                    # remaining full tiles are entirely invalid
                    for c in T.serial(base // tile + 1, n // tile):
                        T.copy(neg_ub, o[row, c * tile : (c + 1) * tile])

    return main


@tilelang.jit(target="ascend")
def _topk_kernel(m: int, n: int, k: int, num_blocks: int = 28, cap: int = CAP, nl: int = NL, kpad: int = 0, scan: int = 0):
    ch = _chunk(n)
    nch = n // ch  # noqa: F841
    rows = (m + num_blocks - 1) // num_blocks
    kpad = kpad or k

    @T.prim_func
    def main(
        logits: T.Tensor((m, n), "float32"),
        out_idx: T.Tensor((m, kpad), "int32"),
        out_val: T.Tensor((m, kpad), "float32"),
        cl: T.Tensor((m,), "int32"),
    ):
        with T.Kernel(num_blocks) as bx:
            # whole row in UB when it fits (n<=32768); else one chunk at a time
            a_ub = T.alloc_shared(((max(n, kpad) if n <= 32768 else ch),), "float32")
            cum_ub = T.alloc_shared((128,), "uint16")
            m_ub = T.alloc_shared((1,), "float32")
            s_ub = T.alloc_shared((1,), "float32")
            lo_ub = T.alloc_shared((1,), "float32")
            hi_ub = T.alloc_shared((1,), "float32")
            inv_ub = T.alloc_shared((1,), "float32")
            b_ub = T.alloc_shared((1,), "int16")  # noqa: F841
            cnt_ub = T.alloc_shared((1,), "int32")
            if scan:
                nvec_ub = T.alloc_shared((1,), "int32")
            ngt_ub = T.alloc_shared((1,), "int32")
            need_ub = T.alloc_shared((1,), "int32")  # noqa: F841
            run_ub = T.alloc_shared((64,), "int32")
            eqrun_ub = T.alloc_shared((64,), "int32")  # noqa: F841
            clv_ub = T.alloc_shared((64,), "int32")
            cv_ub = T.alloc_shared((cap,), "float32")
            cif_ub = T.alloc_shared((cap,), "float32")
            ov_ub = T.alloc_shared((kpad,), "float32")
            oif_ub = T.alloc_shared((kpad,), "float32")
            oi_ub = T.alloc_shared((kpad,), "int32")

            for rr in T.serial(rows):
                row = bx + rr * num_blocks
                if row < m:
                    clv_ub[0] = cl[row]
                    # scan only the chunks that can hold visible positions
                    cnt_ub[0] = (clv_ub[0] + ch - 1) // ch
                    if scan:
                        nvec_ub[0] = (clv_ub[0] + 63) // 64
                    T.ascend_pipe_barrier("PIPE_ALL")
                    if n <= 32768:
                        T.copy(logits[row, 0:n], a_ub)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # exclude j >= cl[row] in UB once, so the scan passes
                        # below need no per-chunk masking.
                        if clv_ub[0] < n:
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                cntv = T.simd.vdupv(T.simd.vld(clv_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                if scan:
                                    # only the vector holding the cl boundary can
                                    # contain lanes >= cl; later vectors are not scanned.
                                    base = (clv_ub[0] // 64) * 64
                                    lane = T.simd.vci(base, "int32")
                                    x = T.simd.vld(a_ub[base], dist="NORM")
                                    x = T.simd.vsel(x, ninf, T.simd.vcmp(lane, cntv, op="lt"))
                                    T.simd.vsts(a_ub[base], x, full, dist="NORM_B32")
                                else:
                                    for c in T.serial(n // 64):
                                        lane = T.simd.vci(c * 64, "int32")
                                        x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                        x = T.simd.vsel(x, ninf, T.simd.vcmp(lane, cntv, op="lt"))
                                        T.simd.vsts(a_ub[c * 64], x, full, dist="NORM_B32")
                                T.simd.mem_bar("VST_VLD")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # all visible positions fit in K -> identity output
                        if ((n <= 32768) if scan else (n <= 1024)) and (clv_ub[0] <= k):
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                m1 = T.simd.vdup(T.int32(-1), "int32")
                                cntv = T.simd.vdupv(T.simd.vld(clv_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                for c in T.serial(kpad // 64):
                                    lane = T.simd.vci(c * 64, "int32")
                                    keep = T.simd.vcmp(lane, cntv, op="lt")
                                    T.simd.vsts(oi_ub[c * 64], T.simd.vsel(lane, m1, keep), full, dist="NORM_B32")
                                    T.simd.vsts(
                                        ov_ub[c * 64], T.simd.vsel(T.simd.vld(a_ub[c * 64], dist="NORM"), ninf, keep), full, dist="NORM_B32"
                                    )
                                T.simd.mem_bar("VST_VLD")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(ov_ub[0:k], out_val[row, 0:k])
                            T.copy(oi_ub[0:k], out_idx[row, 0:k])
                        if ((n > 32768) if scan else (n > 1024)) or (clv_ub[0] > k):
                            # ---------------- pass 1: max ----------------
                            if n <= 32768:
                                with T.SimdVF():
                                    macc = T.simd.alloc_var("float32")
                                    macc = T.simd.vdup(T.float32(-1.0), "float32")
                                    for ci in T.serial(cnt_ub[0]):
                                        for c in T.serial(T.min(ch // 64, nvec_ub[0] - ci * (ch // 64)) if scan else ch // 64):
                                            x = T.simd.vld(a_ub[ci * ch + c * 64], dist="NORM")
                                            macc = T.simd.vmax(macc, T.simd.vcmax(x))
                                    T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)
                                T.ascend_pipe_barrier("PIPE_ALL")
                            else:
                                m_ub[0] = T.float32(-1.0)
                                for ci in T.serial(cnt_ub[0]):
                                    T.copy(logits[row, ci * ch : ci * ch + ch], a_ub)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        macc = T.simd.alloc_var("float32")
                                        macc = T.simd.vld(m_ub[0], dist="NORM")
                                        for c in T.serial(ch // 64):
                                            x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                            macc = T.simd.vmax(macc, T.simd.vcmax(x))
                                        T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                            if n <= 32768:
                                with T.SimdVF():
                                    mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                                    T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                                    m16 = T.simd.pset(16)
                                    m8m4 = T.simd.pset(8, "PAT_M4")
                                    cum = T.simd.alloc_var("uint16")
                                    cum = T.simd.vdup(T.uint16(0), "uint16")
                                    for ci in T.serial(cnt_ub[0]):
                                        for c in T.serial(T.min(ch // 64, nvec_ub[0] - ci * (ch // 64)) if scan else ch // 64):
                                            x = T.simd.vld(a_ub[ci * ch + c * 64], dist="NORM")
                                            y = T.simd.vmins(T.simd.vmul(x, inv), T.float32(127.0))
                                            s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                            b8 = T.simd.vcvt(s16, "uint8")
                                            T.simd.chistv2(cum, b8, m8m4, bin=0)
                                    T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                T.ascend_pipe_barrier("PIPE_ALL")
                            else:
                                with T.SimdVF():
                                    mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                                    T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                                    m16 = T.simd.pset(16)
                                    z = T.simd.vdup(T.uint16(0), "uint16")
                                    T.simd.vsts(cum_ub[0], z, m16, dist="NORM_B16")
                                for ci in T.serial(cnt_ub[0]):
                                    T.copy(logits[row, ci * ch : ci * ch + ch], a_ub)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        m16 = T.simd.pset(16)
                                        m8m4 = T.simd.pset(8, "PAT_M4")
                                        cum = T.simd.alloc_var("uint16")
                                        cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                        for c in T.serial(ch // 64):
                                            x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                            y = T.simd.vmins(T.simd.vmuls(x, s_ub[0]), T.float32(127.0))
                                            s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                            b8 = T.simd.vcvt(s16, "uint8")
                                            T.simd.chistv2(cum, b8, m8m4, bin=0)
                                        T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                            # cum[127] == n; for n >= 65536 the uint16 accumulator wraps it to a
                            # small value that would falsely look "<= nk". Pin it above nk.
                            cum_ub[127] = T.uint16(65535)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # ---------------- level-1 bin search ----------------
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                nk = T.uint16(nvec_ub[0] * 64 - k) if scan else T.uint16(n - k)
                                mk = T.simd.vcmps(cum, nk, op="le")
                                onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                sv = T.simd.vdupv(T.simd.vld(s_ub[0], dist="NORM"), pos="POS_LOWEST")
                                lov = T.simd.vdiv(bv, sv)
                                hiv = T.simd.vdiv(T.simd.vadds(bv, 1.0), sv)
                                span = T.simd.vsub(hiv, lov)
                                iv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), span)
                                T.simd.vsts(lo_ub[0], lov, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(hi_ub[0], hiv, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(inv_ub[0], iv, dist="ONEPT_B32", extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # ---------------- pass 3: compact candidates >= lo ----------------
                            with T.SimdVF():
                                zr = T.simd.vdup(T.int32(0), "int32")
                                T.simd.vsts(run_ub[0], zr, dist="NORM_B32")
                                zf = T.simd.vdup(T.float32(0.0), "float32")
                                for zc in T.serial(cap // 64):
                                    T.simd.vsts(cv_ub[zc * 64], zf, dist="NORM_B32")
                            for ci in T.serial(cnt_ub[0]):
                                if n > 32768:
                                    T.copy(logits[row, ci * ch : ci * ch + ch], a_ub)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimdVF():
                                    runv = T.simd.alloc_var("int32")
                                    runv = T.simd.vld(run_ub[0], dist="NORM_B32")
                                    lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    for c in T.serial(T.min(ch // 64, nvec_ub[0] - ci * (ch // 64))) if scan else range(ch // 64):
                                        x = T.simd.vld(a_ub[(ci * ch if n <= 32768 else 0) + c * 64], dist="NORM")
                                        mk = T.simd.vcmp(x, lovb, op="ge")
                                        pos = T.simd.vusqz(mk, "int32")
                                        offi = T.simd.vadd(pos, runv)
                                        off = tirx.reinterpret("uint32x64", offi)
                                        T.simd.vscatter(x, cv_ub[0], off, mk)
                                        idx = T.simd.vci(c * 64 + ci * ch, "int32")
                                        idxf = T.simd.vcvt(idx, "float32")
                                        T.simd.vscatter(idxf, cif_ub[0], off, mk)
                                        one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), mk)
                                        totb = T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST")
                                        runv = T.simd.vadd(runv, totb)
                                    T.simd.vsts(run_ub[0], runv, dist="NORM_B32")
                                    T.simd.mem_bar("VST_VLD")
                                T.ascend_pipe_barrier("PIPE_ALL")
                            cnt_ub[0] = run_ub[0]
                            # ---------------- refinement levels (cum in register) ----------------
                            for lev in T.serial(nl):  # noqa: B007
                                cp = ((cnt_ub[0] + 63) >> 6) << 6
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    m8m4 = T.simd.pset(8, "PAT_M4")
                                    cum = T.simd.alloc_var("uint16")
                                    cum = T.simd.vdup(T.uint16(0), "uint16")
                                    lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    for c in T.serial(cp >> 6):
                                        x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                        y = T.simd.vmins(
                                            T.simd.vmaxs(T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0]), T.float32(0.0)), T.float32(127.0)
                                        )
                                        s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                        b8 = T.simd.vcvt(s16, "uint8")
                                        T.simd.chistv2(cum, b8, m8m4, bin=0)
                                    T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                    nk = T.uint16(cp - k)
                                    mk = T.simd.vcmps(cum, nk, op="le")
                                    onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                    bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                    lov = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    iv = T.simd.vdupv(T.simd.vld(inv_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    step = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), iv)
                                    lon = T.simd.vadd(lov, T.simd.vmul(bv, step))
                                    hin = T.simd.vadd(lon, step)
                                    ivn = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), step)
                                    T.simd.vsts(lo_ub[0], lon, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(hi_ub[0], hin, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(inv_ub[0], ivn, dist="ONEPT_B32", extent=1)
                                T.ascend_pipe_barrier("PIPE_ALL")
                            # ---------------- output compaction (counters in register) ----------------
                            cp = ((cnt_ub[0] + 63) >> 6) << 6
                            # pass A: count n_gt = #{x > lo}
                            with T.SimdVF():
                                ng = T.simd.alloc_var("int32")
                                ng = T.simd.vdup(T.int32(0), "int32")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(cv_ub[c * 64], dist="NORM")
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
                                needv = T.simd.vsub(T.simd.vdup(T.int32(k), "int32"), ngtv)
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                one_i = T.simd.vdup(T.int32(1), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(cv_ub[c * 64], dist="NORM")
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
                                    T.simd.vscatter(x, ov_ub[0], off, keep)
                                    idxf = T.simd.vld(cif_ub[c * 64], dist="NORM")
                                    T.simd.vscatter(idxf, oif_ub[0], off, keep)
                                    onek = T.simd.vsel(one_i, zero_i, keep)
                                    runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                    tote = T.simd.vcadd(eqk)
                                    eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # convert float indices to int32
                            with T.SimdVF():
                                for c in T.serial(kpad // 64):
                                    f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                                    i = T.simd.vcvt(f, "int32")
                                    T.simd.vsts(oi_ub[c * 64], i, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # slots past the row's visible length -> idx -1 / val -inf.
                            # kept entries are written in ascending index order, so every
                            # finite position precedes every masked (-inf) one.
                            run_ub[0] = cl[row]
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                m1 = T.simd.vdup(T.int32(-1), "int32")
                                cntv = T.simd.vdupv(T.simd.vld(run_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                for c in T.serial(kpad // 64):
                                    lane = T.simd.vci(c * 64, "int32")
                                    keep = T.simd.vcmp(lane, cntv, op="lt")
                                    f = T.simd.vsel(T.simd.vld(ov_ub[c * 64], dist="NORM"), ninf, keep)
                                    T.simd.vsts(ov_ub[c * 64], f, full, dist="NORM_B32")
                                    i = T.simd.vsel(T.simd.vld(oi_ub[c * 64], dist="NORM_B32"), m1, keep)
                                    T.simd.vsts(oi_ub[c * 64], i, full, dist="NORM_B32")
                                T.simd.mem_bar("VST_VLD")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(ov_ub[0:k], out_val[row, 0:k])
                            T.copy(oi_ub[0:k], out_idx[row, 0:k])

    return main


@tilelang.jit(target="ascend")
def _fused_kernel(
    m: int,
    n: int,
    k: int,
    h: int = H,
    d: int = D,
    blk_n: int = BLK_N,
    num_blocks: int = NUM_BLOCKS,
    qg: int = QG,
    cap: int = CAP,
    nl: int = NL,
    gpt: int = GPT,
    rows_per_batch: int = 2048,
):
    nchunk = blk_n // VL
    ch = _chunk(n)
    nch = n // ch  # noqa: F841
    rows_per_tile = qg * gpt
    nrt = m // rows_per_tile
    rq = qg // 2  # rows per AIV per 2-row round  # noqa: F841

    scan = True
    kpad = k

    @T.prim_func
    def main(
        q: T.Tensor((m * h, d), "bfloat16"),
        kk: T.Tensor((m // rows_per_batch * n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        cl: T.Tensor((m,), "int32"),
        cl_pack: T.Tensor((m, 64), "int32"),
        o: T.Tensor((m, n), "float32"),
        out_idx: T.Tensor((m, k), "int32"),
        out_val: T.Tensor((m, k), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for pair_id in T.Persistent([nrt // 2], num_blocks, bx):
                if m == 8192 and rows_per_batch == 2048:
                    wave = pair_id // num_blocks
                    first = wave * num_blocks
                    width = T.min(num_blocks, nrt // 2 - first)
                    pair = T.alloc_var("int32")
                    pair = T.if_then_else(wave % 2 == 0, pair_id, first * 2 + width - 1 - pair_id)
                else:
                    pair = pair_id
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
                    cum_ub = T.alloc_shared((128,), "uint16")
                    m_ub = T.alloc_shared((1,), "float32")
                    s_ub = T.alloc_shared((1,), "float32")
                    lo_ub = T.alloc_shared((1,), "float32")
                    hi_ub = T.alloc_shared((1,), "float32")
                    inv_ub = T.alloc_shared((1,), "float32")
                    b_ub = T.alloc_shared((1,), "int16")  # noqa: F841
                    cnt_ub = T.alloc_shared((1,), "int32")
                    if scan:
                        nvec_ub = T.alloc_shared((1,), "int32")
                    ngt_ub = T.alloc_shared((1,), "int32")
                    need_ub = T.alloc_shared((1,), "int32")  # noqa: F841
                    run_ub = T.alloc_shared((64,), "int32")
                    eqrun_ub = T.alloc_shared((64,), "int32")  # noqa: F841
                    clv_ub = T.alloc_shared((64,), "int32")
                    cv_ub = T.alloc_shared((cap,), "float32")
                    cif_ub = T.alloc_shared((cap,), "float32")
                    ov_ub = T.alloc_shared((1, kpad), "float32")
                    oif_ub = T.alloc_shared((kpad,), "float32")
                    oi_ub = T.alloc_shared((1, kpad), "int32")

                    length_pair = T.alloc_shared((1, 64), "int32")
                    im0 = g * rows_per_tile
                    T.copy(q[im0 * h, 0], q_l1a)
                    T.copy(q[(im0 + qg) * h, 0], q_l1b)
                    T.dual_copy(w[im0 : im0 + qg, 0:h], w_a)
                    T.dual_copy(w[im0 + qg : im0 + qg + qg, 0:h], w_b)
                    for kt in T.Pipelined(nt, num_stages=3 if m == 8192 and rows_per_batch == 2048 else 2):
                        if kt * blk_n < T.max(T.max(cl[im0], cl[im0 + 1]), T.max(cl[im0 + 2], cl[im0 + 3])):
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
                        T.dual_copy(cl_pack[row : row + 2, 0:64], length_pair)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        clv_ub[0] = length_pair[0, 0]
                        # scan only the chunks that can hold visible positions
                        cnt_ub[0] = (clv_ub[0] + ch - 1) // ch
                        if scan:
                            nvec_ub[0] = (clv_ub[0] + 63) // 64
                        T.ascend_pipe_barrier("PIPE_ALL")
                        if n <= 32768:
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # exclude j >= cl[row] in UB once, so the scan passes
                            # below need no per-chunk masking.
                            if clv_ub[0] < n:
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                    cntv = T.simd.vdupv(T.simd.vld(clv_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                    if scan:
                                        # only the vector holding the cl boundary can
                                        # contain lanes >= cl; later vectors are not scanned.
                                        base = (clv_ub[0] // 64) * 64
                                        lane = T.simd.vci(base, "int32")
                                        x = T.simd.vld(a_ub[rnd, base], dist="NORM")
                                        x = T.simd.vsel(x, ninf, T.simd.vcmp(lane, cntv, op="lt"))
                                        T.simd.vsts(a_ub[rnd, base], x, full, dist="NORM_B32")
                                    else:
                                        for c in T.serial(n // 64):
                                            lane = T.simd.vci(c * 64, "int32")
                                            x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                            x = T.simd.vsel(x, ninf, T.simd.vcmp(lane, cntv, op="lt"))
                                            T.simd.vsts(a_ub[rnd, c * 64], x, full, dist="NORM_B32")
                                    T.simd.mem_bar("VST_VLD")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # all visible positions fit in K -> identity output
                            if ((n <= 32768) if scan else (n <= 1024)) and (clv_ub[0] <= k):
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                    m1 = T.simd.vdup(T.int32(-1), "int32")
                                    cntv = T.simd.vdupv(T.simd.vld(clv_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                    for c in T.serial(kpad // 64):
                                        lane = T.simd.vci(c * 64, "int32")
                                        keep = T.simd.vcmp(lane, cntv, op="lt")
                                        T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(lane, m1, keep), full, dist="NORM_B32")
                                        T.simd.vsts(
                                            ov_ub[0, c * 64],
                                            T.simd.vsel(T.simd.vld(a_ub[rnd, c * 64], dist="NORM"), ninf, keep),
                                            full,
                                            dist="NORM_B32",
                                        )
                                    T.simd.mem_bar("VST_VLD")
                                T.ascend_pipe_barrier("PIPE_ALL")
                                pass
                                pass
                            if ((n > 32768) if scan else (n > 1024)) or (clv_ub[0] > k):
                                # ---------------- pass 1: max ----------------
                                if n <= 32768:
                                    with T.SimdVF():
                                        macc = T.simd.alloc_var("float32")
                                        macc = T.simd.vdup(T.float32(-1.0), "float32")
                                        for ci in T.serial(cnt_ub[0]):
                                            for c in T.serial(T.min(ch // 64, nvec_ub[0] - ci * (ch // 64)) if scan else ch // 64):
                                                x = T.simd.vld(a_ub[rnd, ci * ch + c * 64], dist="NORM")
                                                macc = T.simd.vmax(macc, x)
                                        T.simd.vsts(m_ub[0], T.simd.vcmax(macc), dist="ONEPT_B32", extent=1)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                else:
                                    m_ub[0] = T.float32(-1.0)
                                    for ci in T.serial(cnt_ub[0]):
                                        T.copy(o[row, ci * ch : ci * ch + ch], a_ub)
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        with T.SimdVF():
                                            macc = T.simd.alloc_var("float32")
                                            macc = T.simd.vld(m_ub[0], dist="NORM")
                                            for c in T.serial(ch // 64):
                                                x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                                macc = T.simd.vmax(macc, T.simd.vcmax(x))
                                            T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                if n <= 32768:
                                    with T.SimdVF():
                                        mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                                        T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                                        m16 = T.simd.pset(16)
                                        m8m4 = T.simd.pset(8, "PAT_M4")
                                        cum = T.simd.alloc_var("uint16")
                                        cum = T.simd.vdup(T.uint16(0), "uint16")
                                        for ci in T.serial(cnt_ub[0]):
                                            for c in T.serial(T.min(ch // 64, nvec_ub[0] - ci * (ch // 64)) if scan else ch // 64):
                                                x = T.simd.vld(a_ub[rnd, ci * ch + c * 64], dist="NORM")
                                                y = T.simd.vmins(T.simd.vmul(x, inv), T.float32(127.0))
                                                s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                                b8 = T.simd.vcvt(s16, "uint8")
                                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                                        T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                else:
                                    with T.SimdVF():
                                        mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                                        T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                                        m16 = T.simd.pset(16)
                                        z = T.simd.vdup(T.uint16(0), "uint16")
                                        T.simd.vsts(cum_ub[0], z, m16, dist="NORM_B16")
                                    for ci in T.serial(cnt_ub[0]):
                                        T.copy(o[row, ci * ch : ci * ch + ch], a_ub)
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        with T.SimdVF():
                                            m16 = T.simd.pset(16)
                                            m8m4 = T.simd.pset(8, "PAT_M4")
                                            cum = T.simd.alloc_var("uint16")
                                            cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                            for c in T.serial(ch // 64):
                                                x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                                y = T.simd.vmins(T.simd.vmuls(x, s_ub[0]), T.float32(127.0))
                                                s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                                b8 = T.simd.vcvt(s16, "uint8")
                                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                                            T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                # cum[127] == n; for n >= 65536 the uint16 accumulator wraps it to a
                                # small value that would falsely look "<= nk". Pin it above nk.
                                cum_ub[127] = T.uint16(65535)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                # ---------------- level-1 bin search ----------------
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                    nk = T.uint16(nvec_ub[0] * 64 - k) if scan else T.uint16(n - k)
                                    mk = T.simd.vcmps(cum, nk, op="le")
                                    onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                    bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                    sv = T.simd.vdupv(T.simd.vld(s_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    lov = T.simd.vdiv(bv, sv)
                                    hiv = T.simd.vdiv(T.simd.vadds(bv, 1.0), sv)
                                    span = T.simd.vsub(hiv, lov)
                                    iv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), span)
                                    T.simd.vsts(lo_ub[0], lov, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(hi_ub[0], hiv, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(inv_ub[0], iv, dist="ONEPT_B32", extent=1)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                # ---------------- pass 3: compact candidates >= lo ----------------
                                with T.SimdVF():
                                    zr = T.simd.vdup(T.int32(0), "int32")
                                    T.simd.vsts(run_ub[0], zr, dist="NORM_B32")
                                    zf = T.simd.vdup(T.float32(0.0), "float32")
                                    for zc in T.serial(cap // 64):
                                        T.simd.vsts(cv_ub[zc * 64], zf, dist="NORM_B32")
                                for ci in T.serial(cnt_ub[0]):
                                    if n > 32768:
                                        T.copy(o[row, ci * ch : ci * ch + ch], a_ub)
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        runv = T.simd.alloc_var("int32")
                                        runv = T.simd.vld(run_ub[0], dist="NORM_B32")
                                        lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        for c in T.serial(T.min(ch // 64, nvec_ub[0] - ci * (ch // 64))) if scan else range(ch // 64):
                                            x = T.simd.vld(a_ub[rnd, (ci * ch if n <= 32768 else 0) + c * 64], dist="NORM")
                                            mk = T.simd.vcmp(x, lovb, op="ge")
                                            pos = T.simd.vusqz(mk, "int32")
                                            offi = T.simd.vadd(pos, runv)
                                            off = tirx.reinterpret("uint32x64", offi)
                                            T.simd.vscatter(x, cv_ub[0], off, mk)
                                            idx = T.simd.vci(c * 64 + ci * ch, "int32")
                                            idxf = T.simd.vcvt(idx, "float32")
                                            T.simd.vscatter(idxf, cif_ub[0], off, mk)
                                            one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), mk)
                                            totb = T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST")
                                            runv = T.simd.vadd(runv, totb)
                                        T.simd.vsts(run_ub[0], runv, dist="NORM_B32")
                                        T.simd.mem_bar("VST_VLD")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                cnt_ub[0] = run_ub[0]
                                # ---------------- refinement levels (cum in register) ----------------
                                for lev in T.serial(nl):  # noqa: B007
                                    cp = ((cnt_ub[0] + 63) >> 6) << 6
                                    with T.SimdVF():
                                        m16 = T.simd.pset(16)
                                        m8m4 = T.simd.pset(8, "PAT_M4")
                                        cum = T.simd.alloc_var("uint16")
                                        cum = T.simd.vdup(T.uint16(0), "uint16")
                                        lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        for c in T.serial(cp >> 6):
                                            x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                            y = T.simd.vmins(
                                                T.simd.vmaxs(T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0]), T.float32(0.0)),
                                                T.float32(127.0),
                                            )
                                            s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                            b8 = T.simd.vcvt(s16, "uint8")
                                            T.simd.chistv2(cum, b8, m8m4, bin=0)
                                        T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        m16 = T.simd.pset(16)
                                        cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                        nk = T.uint16(cp - k)
                                        mk = T.simd.vcmps(cum, nk, op="le")
                                        onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                        bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                        lov = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        iv = T.simd.vdupv(T.simd.vld(inv_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        step = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), iv)
                                        lon = T.simd.vadd(lov, T.simd.vmul(bv, step))
                                        hin = T.simd.vadd(lon, step)
                                        ivn = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), step)
                                        T.simd.vsts(lo_ub[0], lon, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(hi_ub[0], hin, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(inv_ub[0], ivn, dist="ONEPT_B32", extent=1)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                # ---------------- output compaction (counters in register) ----------------
                                cp = ((cnt_ub[0] + 63) >> 6) << 6
                                # pass A: count n_gt = #{x > lo}
                                with T.SimdVF():
                                    ng = T.simd.alloc_var("int32")
                                    ng = T.simd.vdup(T.int32(0), "int32")
                                    lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    for c in T.serial(cp >> 6):
                                        x = T.simd.vld(cv_ub[c * 64], dist="NORM")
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
                                    needv = T.simd.vsub(T.simd.vdup(T.int32(k), "int32"), ngtv)
                                    lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    one_i = T.simd.vdup(T.int32(1), "int32")
                                    zero_i = T.simd.vdup(T.int32(0), "int32")
                                    for c in T.serial(cp >> 6):
                                        x = T.simd.vld(cv_ub[c * 64], dist="NORM")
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
                                        idxf = T.simd.vld(cif_ub[c * 64], dist="NORM")
                                        T.simd.vscatter(idxf, oif_ub[0], off, keep)
                                        onek = T.simd.vsel(one_i, zero_i, keep)
                                        runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                        tote = T.simd.vcadd(eqk)
                                        eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                                T.ascend_pipe_barrier("PIPE_ALL")
                                # convert float indices to int32
                                with T.SimdVF():
                                    for c in T.serial(kpad // 64):
                                        f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                                        i = T.simd.vcvt(f, "int32")
                                        T.simd.vsts(oi_ub[0, c * 64], i, dist="NORM_B32")
                                T.ascend_pipe_barrier("PIPE_ALL")
                                if not scan or n > 32768:
                                    # slots past the row's visible length -> idx -1 / val -inf.
                                    # kept entries are written in ascending index order, so every
                                    # finite position precedes every masked (-inf) one.
                                    run_ub[0] = cl[row]
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                        m1 = T.simd.vdup(T.int32(-1), "int32")
                                        cntv = T.simd.vdupv(T.simd.vld(run_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                        for c in T.serial(kpad // 64):
                                            lane = T.simd.vci(c * 64, "int32")
                                            keep = T.simd.vcmp(lane, cntv, op="lt")
                                            f = T.simd.vsel(T.simd.vld(ov_ub[0, c * 64], dist="NORM"), ninf, keep)
                                            T.simd.vsts(ov_ub[0, c * 64], f, full, dist="NORM_B32")
                                            i = T.simd.vsel(T.simd.vld(oi_ub[0, c * 64], dist="NORM_B32"), m1, keep)
                                            T.simd.vsts(oi_ub[0, c * 64], i, full, dist="NORM_B32")
                                        T.simd.mem_bar("VST_VLD")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                pass
                                pass
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.dual_copy(ov_ub, out_val[row : row + 2, 0:k])
                        T.dual_copy(oi_ub, out_idx[row : row + 2, 0:k])

    return main


@tilelang.jit(target="ascend")
def _p1_identity_kernel(
    m: int,
    n: int,
    k: int,
    h: int = H,
    d: int = D,
    blk_n: int = BLK_N,
    num_blocks: int = NUM_BLOCKS,
    qg: int = QG,
    cap: int = CAP,
    nl: int = NL,
    gpt: int = GPT,
    rows_per_batch: int = 2048,
):
    nchunk = blk_n // VL
    ch = _chunk(n)
    nch = n // ch  # noqa: F841
    rows_per_tile = qg * gpt
    nrt = m // rows_per_tile
    rq = qg // 2  # rows per AIV per 2-row round  # noqa: F841

    scan = True  # noqa: F841
    kpad = k  # noqa: F841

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
