"""AscendC kernels for the DeepSeek V4.1 Lightning Indexer."""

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

                # Skip the tile only if it is invisible to every row in this task.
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
    # Each mask tile covers an integral portion of the score row.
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
                    # Copy the visible prefix directly when it fits in the output.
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


@T.macro
def _accumulate_prefill_scores(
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
def _prefill_radix_kernel(batch, rows, keys, top, launch_blocks):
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
                            # convert float indices to int32
                            with T.SimdVF():
                                for c in T.serial(top // 64):
                                    f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                                    i = T.simd.vcvt(f, "int32")
                                    T.simd.vsts(oi_ub[0, c * 64], i, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(oi_ub, OI[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)
                        T.copy(ov_ub, OV[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)

    return main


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
                            # convert float indices to int32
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


@T.macro
def _pack_u32_keys(logits_ub, khi_ub, klo_ub, khi_bytes, klo_bytes, clv, n):
    """fp32 row -> uint32 order keys -> two compact u16 planes (PK_B32).

    `clv` is the runtime visible-length scalar expression, consumed directly
    as a vcmps operand (scan-kernel L1491 idiom); no UB round trip.
    """
    with T.SimdVF():
        m16 = T.simd.pset(16)
        m32 = T.simd.pset(32)
        pos_xor = T.simd.vdup(T.int32(-2147483648), "int32", m32)
        neg_xor = T.simd.vdup(T.int32(-1), "int32", m32)
        zero32 = T.simd.vdup(T.int32(0), "int32", m32)
        for chunk in T.serial(n // 64):
            lane = T.simd.vci(chunk * 64, "int32")
            vis = T.simd.vcmps(lane, clv, m32, "lt")
            v = T.simd.vld(logits_ub[0, chunk * 64], "NORM")
            bits = T.reinterpret(v, "int32x64")
            neg = T.simd.vcmps(bits, T.int32(0), m32, "lt")
            k = T.simd.vxor(bits, T.simd.vsel(neg_xor, pos_xor, neg), m32)
            k = T.simd.vsel(k, zero32, vis)
            khi_words = T.reinterpret(T.simd.vshrs(k, 16, m32), "uint16x128")
            T.simd.vsts(khi_ub[0, chunk * 64], khi_words, m16, "PK_B32")
            klo_words = T.reinterpret(k, "uint16x128")
            T.simd.vsts(klo_ub[0, chunk * 64], klo_words, m16, "PK_B32")
        T.simd.mem_bar("VST_VLD")


@T.macro
def _select_topk_u32(khi_ub, klo_ub, khi_bytes, klo_bytes, clv_ub, clv, n, top,
                   ids16_ub, khi16_ub, klo16_ub, oi_ub, ov_ub):
    # One SimdVF region: radix + scatter + VST_VLD barrier + reload/decode.
    # The scatter -> reload edge must be ordered by an *in-region* explicit
    # instruction: the compiler's sync pass models MTE/S/MTE3 pipes and
    # inter-core flags only, so a T-level pipe_barrier at a SimdVF boundary
    # is dropped from the device code (verified in device_kernel.asc for
    # every fused compile, before and after the region split). The scan
    # kernel's production discipline is exactly this: scatters, then
    # simd_inst::mem_bar(VST_VLD) inside the same SimdVF region, then the
    # reloads. Output planes are written in place (no UB->UB staging copies:
    # the compiler can emit the V->MTE3 event *before* the staging loops,
    # which let the GM copies read unstaged planes).
    with T.SimdVF():
        m8 = T.simd.pset(8)
        m16 = T.simd.pset(16)
        m32 = T.simd.pset(32)
        mask = m16
        length = T.simd.vdup(T.uint16(n), "uint16", mask)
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

        # ---- pass 1: hi16 plane (bytes b3/b2) -- PR33 digits, verbatim ----
        for digit in T.Unroll(2, explicit=True):
            first = T.simd.alloc_var("uint16")
            second = T.simd.alloc_var("uint16")
            first = T.simd.vdup(T.uint16(0), "uint16", mask)
            second = T.simd.vdup(T.uint16(0), "uint16", mask)
            hi_raw = T.reinterpret(T.simd.vshrs(pfx_hi, 8, mask), "uint8x256")
            hi_byte = T.simd.vdupv(hi_raw, m8)
            for chunk in T.serial(n // 256):
                low, high = T.simd.vld2(khi_bytes[0, chunk * 512], "DINTLV_B8")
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
            # re-derived from the *current* prefix each digit (PR33 pattern);
            # digit 0 does not consume it, digit 1 sees the b1 found by digit 0
            b1_vec = T.simd.vdupv(
                T.reinterpret(T.simd.vshrs(pfx_lo, 8, mask), "uint8x256"), m8)
            for chunk in T.serial(n // 256):
                hlo, hhi = T.simd.vld2(khi_bytes[0, chunk * 512], "DINTLV_B8")
                llo, lhi = T.simd.vld2(klo_bytes[0, chunk * 512], "DINTLV_B8")
                gate2 = T.simd.pand(
                    T.simd.vcmp(hhi, b3_vec, m8, "eq"),
                    T.simd.vcmp(hlo, b2_vec, m8, "eq"), m8)
                if digit == 0:
                    data = T.simd.vsel(lhi, zero8, gate2)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)
                else:
                    gate3 = T.simd.pand(gate2, T.simd.vcmp(lhi, b1_vec, m8, "eq"), m8)
                    data = T.simd.vsel(llo, zero8, gate3)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)
            rank = T.simd.vadds(T.simd.vsub(length, left, mask), T.uint16(1), mask)
            k_lo = T.simd.vcmp(first, rank, mask, "ge")
            k_hi = T.simd.vcmp(second, rank, mask, "ge")
            bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, k_hi), k_lo)
            cdf = T.simd.vsel(first, T.simd.vsel(second, missing, k_hi), k_lo)
            bucket = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
            count = T.simd.vdupv(T.simd.vcmin(cdf, mask), mask)
            pfx_lo = T.simd.vor(pfx_lo, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, T.simd.vsub(length, count, mask), mask)

        # ---- scatter: gt/eq on both planes, vusqz compaction (PR33 verbatim) ----
        gpos = T.simd.alloc_var("uint16")
        epos = T.simd.alloc_var("uint16")
        gpos = T.simd.vdup(T.uint16(0), "uint16", mask)
        epos = T.simd.vsub(T.simd.vdup(T.uint16(top), "uint16", mask), left, mask)
        for chunk in T.serial(T.min(n // 128, T.ceildiv(clv_ub[0], 128))):
            khi_v = T.simd.vld(khi_ub[0, chunk * 128], "NORM")
            klo_v = T.simd.vld(klo_ub[0, chunk * 128], "NORM")
            ids = T.reinterpret(T.simd.vci(chunk * 128, "int16"), "uint16x128")
            gt_hi = T.simd.vcmp(khi_v, pfx_hi, mask, "gt")
            eq_hi = T.simd.vcmp(khi_v, pfx_hi, mask, "eq")
            gt_lo = T.simd.vcmp(klo_v, pfx_lo, mask, "gt")
            eq_lo = T.simd.vcmp(klo_v, pfx_lo, mask, "eq")
            gt = T.simd.por(gt_hi, T.simd.pand(eq_hi, gt_lo, mask), mask)
            eq = T.simd.pand(eq_hi, eq_lo, mask)
            gr = T.reinterpret(T.simd.vusqz(gt, "int16"), "uint16x128")
            er = T.reinterpret(T.simd.vusqz(eq, "int16"), "uint16x128")
            gs = T.simd.vadd(gpos, gr, mask)
            es = T.simd.vadd(epos, er, mask)
            keep = T.simd.pand(eq, T.simd.vcmps(es, T.Cast("uint16", top), mask, "lt"), mask)
            T.simd.vscatter(ids, ids16_ub[0], gs, gt)
            T.simd.vscatter(ids, ids16_ub[0], es, keep)
            T.simd.vscatter(khi_v, khi16_ub[0], gs, gt)
            T.simd.vscatter(khi_v, khi16_ub[0], es, keep)
            T.simd.vscatter(klo_v, klo16_ub[0], gs, gt)
            T.simd.vscatter(klo_v, klo16_ub[0], es, keep)
            gt_cnt = T.simd.vcmax(T.simd.vadds(gr, T.uint16(1), gt), mask)
            eq_cnt = T.simd.vcmax(T.simd.vadds(er, T.uint16(1), eq), mask)
            gpos = T.simd.vadd(gpos, T.simd.vdupv(gt_cnt, mask), mask)
            epos = T.simd.vadd(epos, T.simd.vdupv(eq_cnt, mask), mask)

        # VST_VLD memory barrier: every vscatter above completes before any
        # load below. This is the scan kernel's production discipline and it
        # survives compilation as simd_inst::mem_bar(VST_VLD) *inside* the
        # region, where the sync pass cannot drop it (a T-level pipe_barrier
        # at the region boundary was silently removed from the device code).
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
        khi_ub = T.alloc_shared((1, keys), "uint16")
        klo_ub = T.alloc_shared((1, keys), "uint16")
        khi_bytes = T.view(khi_ub, shape=(1, keys * 2), dtype="uint8")
        klo_bytes = T.view(klo_ub, shape=(1, keys * 2), dtype="uint8")
        clv_ub = T.alloc_shared((1,), "int32")
        ids16_ub = T.alloc_shared((top,), "uint16")
        khi16_ub = T.alloc_shared((top,), "uint16")
        klo16_ub = T.alloc_shared((top,), "uint16")
        clv_ub[0] = visible
        _pack_u32_keys(packed, khi_ub, klo_ub, khi_bytes, klo_bytes, visible, keys)
        _select_topk_u32(khi_ub, klo_ub, khi_bytes, klo_bytes, clv_ub, visible, keys, top,
                         ids16_ub, khi16_ub, klo16_ub, oi_ub, ov_ub)
    # The select's tail writes oi_ub/ov_ub with in-band V-pipe stores; the
    # compiler emits the V->MTE3 handshake before these GM copies (verified
    # in device_kernel.asc), so they read fully-written planes. There is no
    # UB->UB staging anymore: its V->MTE3 event used to fire *before* the
    # staging loops, letting the GM copies read unstaged planes.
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
    """128 fp32 scores -> u32 order keys -> two u16 half-planes (PK_B32).

    Invisible lanes (lane >= clv) are packed as key 0 so the radix histograms
    over the full plane always rank visible lanes first.  `clv` is the
    runtime tile-local visible-count scalar expression consumed directly as
    a vcmps operand (same idiom as _pack_u32_keys).  Must be called inside
    the caller's SimdVF region (same convention as _accumulate_decode_scores).
    """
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
    """Fully fused long-context decode (2048 < keys <= 32768).

    One launch computes cube scores, packs exact fp32 order keys inline into
    two uint16 planes in GM (same byte footprint as the fp32 scratch of the
    split path), then selects exact top-k from the planes in UB via the
    C1 radix macros.  No intermediate full-row fp32 round trip.
    """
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
            T.annotate_buffer_versions(
                {key: 2, key_l0: 1, products: 2, dots: 2, tile_scores: 2,
                 khi_tile: 2, klo_tile: 2})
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
                        _pack_tile_keys(tile_scores, khi_tile, klo_tile,
                                        T.min(128, T.max(0, row_clv - col)))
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
                khi16_ub = T.alloc_shared((top,), "uint16")
                klo16_ub = T.alloc_shared((top,), "uint16")
                oi_ub = T.alloc_shared((1, top), "int32")
                ov_ub = T.alloc_shared((1, top), "float32")
                T.copy(khi_r[row, 0:keys], khi_ub, l2_cache_ctrl="NORMAL_PERS")
                T.copy(klo_r[row, 0:keys], klo_ub, l2_cache_ctrl="NORMAL_PERS")
                row_clv = T.min(keys, T.max(0, lengths[row]))
                clv_ub[0] = row_clv
                _select_topk_u32(khi_ub, klo_ub, khi_bytes, klo_bytes, clv_ub, row_clv, keys, top,
                                 ids16_ub, khi16_ub, klo16_ub, oi_ub, ov_ub)
                T.copy(oi_ub[0, 0:top], oi[row, 0:top])
                T.copy(ov_ub[0, 0:top], ov[row, 0:top])

    return main
