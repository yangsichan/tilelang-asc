"""Dynamic M256 projection with grouped partial DMA and single-VF reduction."""

from dataclasses import dataclass
import tilelang.ascend.language as T
from tilelang import tvm


@dataclass(frozen=True)
class Config:
    tokens: int
    sequences: int
    hidden: int
    dim: int
    ratio: int
    overlap: int
    blocks: int  # actual device query or explicit offline simulation configuration
    dynamic_tokens: bool = False  # runtime compiles length-independent schedules

    def __post_init__(self):
        if self.hidden not in (4096, 7168) or (self.dim, self.ratio, self.overlap) not in (
            (512, 128, 1),
            (512, 4, 2),
            (128, 4, 2),
            (512, 2, 2),
            (128, 2, 2),
        ):
            raise ValueError("unsupported compressor shape")
        if not (1 <= self.sequences <= min(self.tokens, 4096) and self.tokens <= 131072) or not self.dtiles <= self.blocks <= 128:
            raise ValueError("invalid packed shape/core count")

    @property
    def vector_dbase(self):
        if self.ratio not in (2, 4):
            return 64
        tc = max(1, min(self.capacity, (self.span + self.ratio - 1) // self.ratio + self.sequences))
        aiv = 2 * self.blocks
        groupsize = min(1 << (aiv.bit_length() - 1), 1 << (((aiv + tc - 1) // tc - 1).bit_length()))
        # r2's four-row window is fully unrolled by Bisheng. Limit it to four
        # D64 accumulator chains to avoid spilling the eight-chain D512 VF.
        limit = 256 if self.ratio == 2 else 512
        return min(limit, max(64, self.dim // groupsize))

    @property
    def vector_batch(self):
        if self.ratio not in (2, 4):
            return 1
        tc = max(1, min(self.capacity, (self.span + self.ratio - 1) // self.ratio + self.sequences))
        dg = self.dim // self.vector_dbase
        groups = 2 * self.blocks // dg
        return max(1, min(1 if self.vector_dbase == 512 else 8, 32768 // (self.overlap * self.ratio * self.vector_dbase * 4), tc // groups))

    @property
    def width(self):
        return self.overlap * self.dim

    @property
    def slots(self):
        return self.overlap * self.ratio

    @property
    def capacity(self):
        return min(self.tokens, self.tokens // self.ratio + self.sequences)

    @property
    def dbase(self):
        return 128 // self.overlap

    @property
    def dtiles(self):
        return self.dim // self.dbase

    @property
    def cube_groups(self):
        return self.blocks // self.dtiles

    @property
    def splits(self):
        return self.cube_groups if (self.tokens + 255) // 256 * self.dtiles < self.blocks else 1

    @property
    def mgroups(self):
        return 1 if self.splits > 1 else self.cube_groups

    @property
    def span(self):
        return self.mgroups * 256

    @property
    def waves(self):
        return (self.tokens + self.span - 1) // self.span

    @property
    def kbase(self):
        return ((self.hidden + self.splits - 1) // self.splits) // 16 * 16 if self.splits > 1 else self.hidden

    @property
    def klast(self):
        return self.hidden - self.kbase * (self.splits - 1)

    @property
    def mma_m(self):
        return min(128, (self.tokens + 15) // 16 * 16)

    @property
    def ring_shape(self):
        return (2, self.splits, 2, self.span, self.overlap * self.dim)

    @property
    def halo_shape(self):
        return (2, 2, self.overlap * self.ratio, self.overlap * self.dim)


def _prepare_r4(cfg):
    ns, d, r, c = cfg.sequences, cfg.dim, cfg.ratio, cfg.overlap
    slots, width = c * r, c * d
    grid = cfg.blocks
    # Each AIV owns complete contiguous state rows. Copy only slots that will
    # not be overwritten. Short sequences preserve their whole input state.
    # Metadata remains a tiny SIMT region, never per-element state stores.
    row_tile = min(16, slots)

    @T.prim_func
    def initialize(
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Pout: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(grid) as bx:
            ub = T.alloc_shared((row_tile, width), "float32")
            for task in T.serial(T.ceildiv(ns * T.ceildiv(slots, row_tile), grid)):
                index = task * grid + bx
                seq = index // T.ceildiv(slots, row_tile)
                q = index % T.ceildiv(slots, row_tile) * row_tile
                if seq < ns and Cu[seq + 1] - Cu[seq] < slots:
                    # Conservative tile copy: updated rows are overwritten by
                    # the following fused launch, untouched rows remain exact.
                    T.copy(Kin[seq, q : q + row_tile, :], ub)
                    T.copy(ub, Kout[seq, q : q + row_tile, :])
                    T.copy(Sin[seq, q : q + row_tile, :], ub)
                    T.copy(ub, Sout[seq, q : q + row_tile, :])
            with T.SimtVF(threads=128):
                for i in T.Parallel(T.ceildiv(ns + 1, grid)):
                    b = i * grid + bx
                    if b <= ns:
                        total = T.alloc_local((1,), "int32")
                        total[0] = 0
                        for seq in T.serial(b):
                            total[0] += T.cast((Past[seq] % r + T.cast(Cu[seq + 1] - Cu[seq], "int64")) // r, "int32")
                        OutCu[b] = total[0]
                        if b < ns:
                            Pout[b] = Past[b] + T.cast(Cu[b + 1] - Cu[b], "int64")

    return initialize


def _fused_r2(cfg):
    """Overlapping r2 pooling: two rows per block, four rows per window."""
    return _fused_overlap(cfg)


def _fused_r4(cfg):
    return _fused_overlap(cfg)


def _fused_overlap(cfg):
    """Shared r2/r4 projection, grouped split-K reduction and bulk SIMD pooling."""
    nt, ns, h, d, r, c = cfg.tokens, cfg.sequences, cfg.hidden, cfg.dim, cfg.ratio, cfg.overlap
    nt = T.dynamic("total_token") if cfg.dynamic_tokens else nt
    capacity = T.dynamic("output_capacity") if cfg.dynamic_tokens else cfg.capacity
    width, slots = c * d, c * r
    cores, db, nd = cfg.blocks, cfg.dbase, cfg.dtiles
    span, ks, groups, waves, bm = cfg.span, cfg.splits, cfg.cube_groups, cfg.waves, cfg.mma_m
    bm = 128 if cfg.dynamic_tokens else bm
    waves = T.ceildiv(nt, span) if cfg.dynamic_tokens else waves
    nvec = (2 * cores // (d // 64)) * (d // 64)
    vtiles = d // 64
    bulk = r in (2, 4)
    batch = cfg.vector_batch
    vd = cfg.vector_dbase
    fvt = d // vd
    fast_workers = (2 * cores // fvt) * fvt
    bulk_rows = batch * r if bulk else 1
    bulk_dim = vd if bulk else 64
    grouped = r in (2, 4) and ks > 1
    gr = max(slots, bulk_rows) if grouped else 1
    gd = max(64, bulk_dim) if grouped else 64
    gs = min(ks, max(1, 32768 // (gr * gd * 4))) if grouped else 1
    nblocks = 2 * db // 128
    fix_op = tvm.tirx.op.Op.get("tl.ascend_copy_matrix_cc_to_gm")

    @T.macro
    def vf_to_load():
        T.ascend_set_flag("V_MTE2", 0)
        T.ascend_wait_flag("V_MTE2", 0)

    @T.macro
    def load_to_vf():
        T.ascend_set_flag("MTE2_V", 0)
        T.ascend_wait_flag("MTE2_V", 0)

    @T.macro
    def vf_to_store():
        T.ascend_set_flag("V_MTE3", 0)
        T.ascend_wait_flag("V_MTE3", 0)

    @T.macro
    def store_to_vf():
        T.ascend_set_flag("MTE3_V", 0)
        T.ascend_wait_flag("MTE3_V", 0)

    @T.macro
    def read_ring(P, uk, us, tk, ts, gk, gscore, slot, row, count, col, dest):
        if grouped:
            for base in T.serial(T.ceildiv(ks, gs)):
                vf_to_load()
                for j in T.serial(T.min(gs, ks - base * gs)):
                    T.copy(P[slot, base * gs + j, 0, row : row + count, col : col + 64], gk[j, :count, :64])
                    T.copy(P[slot, base * gs + j, 1, row : row + count, col : col + 64], gscore[j, :count, :64])
                load_to_vf()
                with T.SimdVF():
                    av = T.simd.alloc_local((1,), "float32")
                    bv = T.simd.alloc_local((1,), "float32")
                    for q in T.serial(count):
                        if base == 0:
                            av[0] = T.simd.vld(gk[0, q, 0])
                            bv[0] = T.simd.vld(gscore[0, q, 0])
                        else:
                            av[0] = T.simd.vld(uk[dest + q, 0])
                            bv[0] = T.simd.vld(us[dest + q, 0])
                        for j in T.serial(T.if_then_else(base == 0, 1, 0), T.min(gs, ks - base * gs)):
                            av[0] = T.simd.vadd(av[0], T.simd.vld(gk[j, q, 0]))
                            bv[0] = T.simd.vadd(bv[0], T.simd.vld(gscore[j, q, 0]))
                        T.simd.vsts(uk[dest + q, 0], av[0])
                        T.simd.vsts(us[dest + q, 0], bv[0])
        else:
            for split in T.serial(ks):
                vf_to_load()
                if split == 0:
                    T.copy(P[slot, split, 0, row : row + count, col : col + 64], uk[dest : dest + count, :])
                    T.copy(P[slot, split, 1, row : row + count, col : col + 64], us[dest : dest + count, :])
                else:
                    T.copy(P[slot, split, 0, row : row + count, col : col + 64], tk[dest : dest + count, :])
                    T.copy(P[slot, split, 1, row : row + count, col : col + 64], ts[dest : dest + count, :])
                load_to_vf()
                if split > 0:
                    with T.SimdVF():
                        for j in T.serial(count):
                            T.simd.vsts(uk[dest + j, 0], T.simd.vadd(T.simd.vld(uk[dest + j, 0]), T.simd.vld(tk[dest + j, 0])))
                            T.simd.vsts(us[dest + j, 0], T.simd.vadd(T.simd.vld(us[dest + j, 0]), T.simd.vld(ts[dest + j, 0])))

    @T.macro
    def bulk_pool(P, bk, bs, bt, bulk_score_tmp, ba, bo, gk, gscore, slot, row, vcol):
        # A full compression batch is wholly within this ring epoch and sequence.
        # Two projection halves are adjacent token ranges separated by r rows.
        for part in T.unroll(c):
            if grouped:
                for base in T.serial(T.ceildiv(ks, gs)):
                    vf_to_load()
                    for j in T.serial(T.min(gs, ks - base * gs)):
                        T.copy(
                            P[slot, base * gs + j, 0, row + part * r : row + part * r + bulk_rows, part * d + vcol : part * d + vcol + vd],
                            gk[j, :bulk_rows, :vd],
                        )
                        T.copy(
                            P[slot, base * gs + j, 1, row + part * r : row + part * r + bulk_rows, part * d + vcol : part * d + vcol + vd],
                            gscore[j, :bulk_rows, :vd],
                        )
                    load_to_vf()
                    with T.SimdVF():
                        av = T.simd.alloc_local((1,), "float32")
                        bv = T.simd.alloc_local((1,), "float32")
                        for flat in T.serial(bulk_rows * (vd // 64)):
                            q = flat // (vd // 64)
                            ch = flat % (vd // 64) * 64
                            if base == 0:
                                av[0] = T.simd.vld(gk[0, q, ch])
                                bv[0] = T.simd.vld(gscore[0, q, ch])
                            else:
                                av[0] = T.simd.vld(bk[part, q, ch])
                                bv[0] = T.simd.vld(bs[part, q, ch])
                            for j in T.serial(T.if_then_else(base == 0, 1, 0), T.min(gs, ks - base * gs)):
                                av[0] = T.simd.vadd(av[0], T.simd.vld(gk[j, q, ch]))
                                bv[0] = T.simd.vadd(bv[0], T.simd.vld(gscore[j, q, ch]))
                            T.simd.vsts(bk[part, q, ch], av[0])
                            T.simd.vsts(bs[part, q, ch], bv[0])
            else:
                for split in T.serial(ks):
                    vf_to_load()
                    if split == 0:
                        T.copy(
                            P[slot, split, 0, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd],
                            bk[part, :, :],
                        )
                        T.copy(
                            P[slot, split, 1, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd],
                            bs[part, :, :],
                        )
                    else:
                        T.copy(P[slot, split, 0, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd], bt)
                        T.copy(
                            P[slot, split, 1, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd],
                            bulk_score_tmp,
                        )
                    load_to_vf()
                    if split > 0:
                        with T.SimdVF():
                            # Elementwise partial sums have no cross-D recurrence.
                            # Flat serial vectors bound scalar address-register liveness.
                            for flat in T.serial(batch * r * (vd // 64)):
                                q = flat // (vd // 64)
                                ch = flat % (vd // 64) * 64
                                T.simd.vsts(bk[part, q, ch], T.simd.vadd(T.simd.vld(bk[part, q, ch]), T.simd.vld(bt[q, ch])))
                                T.simd.vsts(bs[part, q, ch], T.simd.vadd(T.simd.vld(bs[part, q, ch]), T.simd.vld(bulk_score_tmp[q, ch])))
        with T.SimdVF():
            for part in T.unroll(c):
                for q in T.serial(batch * r):
                    for ch in T.unroll(vd // 64):
                        T.simd.vsts(
                            bs[part, q, ch * 64], T.simd.vadd(T.simd.vld(bs[part, q, ch * 64]), T.simd.vld(ba[part, q % r, ch * 64]))
                        )
            T.simd.mem_bar("VST_VLD")
            # Eight independent D64 accumulator chains for D512, sharing one VF.
            mx = T.simd.alloc_local((vd // 64,), "float32")
            z = T.simd.alloc_local((vd // 64,), "float32")
            val = T.simd.alloc_local((vd // 64,), "float32")
            for out in T.serial(batch):
                for ch in T.unroll(vd // 64):
                    mx[ch] = T.simd.vdup(-T.infinity("float32"), "float32")
                    z[ch] = T.simd.vdup(0.0, "float32")
                    val[ch] = T.simd.vdup(0.0, "float32")
                for q in T.unroll(slots):
                    for ch in T.unroll(vd // 64):
                        mx[ch] = T.simd.vmax(mx[ch], T.simd.vld(bs[q // r, out * r + q % r, ch * 64]))
                for q in T.unroll(slots):
                    for ch in T.unroll(vd // 64):
                        w = T.simd.vexp(T.simd.vsub(T.simd.vld(bs[q // r, out * r + q % r, ch * 64]), mx[ch]))
                        z[ch] = T.simd.vadd(z[ch], w)
                        val[ch] = T.simd.vadd(val[ch], T.simd.vmul(T.simd.vld(bk[q // r, out * r + q % r, ch * 64]), w))
                for ch in T.unroll(vd // 64):
                    T.simd.vsts(bo[out, ch * 64], T.simd.vdiv(val[ch], z[ch], precision="ftz_true"))

    @T.macro
    def mma_slot(xl, wl, xa, wb, acc, aid, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot):
        cs = mhalf * 2 + nb + part
        T.ascend_wait_flag("M_MTE1", aid)
        T.copy(xl[xs, mhalf * bm : mhalf * bm + bm, koff : koff + km], xa[aid, :, :km])
        T.copy(wl[wsid, nb * 128 : nb * 128 + 128, koff : koff + km], wb[aid, :, :km])
        T.ascend_set_flag("MTE1_M", aid)
        if kfirst:
            T.ascend_wait_flag("FIX_M", cs)
        T.ascend_wait_flag("MTE1_M", aid)
        T.gemm(xa[aid, :, :km], wb[aid, :, :km], acc[cs, :, :], transpose_B=True, clear_accum=kfirst)
        T.ascend_set_flag("M_MTE1", aid)
        if klast:
            T.ascend_set_flag("M_FIX", cs)
            T.ascend_wait_flag("M_FIX", cs)
            if c == 2:
                T.call_intrin(
                    "void",
                    fix_op,
                    T.access_ptr(P[slot, kgroup, 0, group * 256 + mhalf * bm, part * d + base], "w", extent=(bm - 1) * width + db),
                    T.access_ptr(acc[cs, 0, 0], "r", extent=bm * db),
                    0,
                    db,
                    bm,
                    width,
                    bm,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
                T.call_intrin(
                    "void",
                    fix_op,
                    T.access_ptr(P[slot, kgroup, 1, group * 256 + mhalf * bm, part * d + base], "w", extent=(bm - 1) * width + db),
                    T.access_ptr(acc[cs, 0, db], "r", extent=bm * db),
                    0,
                    db,
                    bm,
                    width,
                    bm,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            else:
                T.copy(acc[cs, :, :], P[slot, kgroup, nb, group * 256 + mhalf * bm : group * 256 + mhalf * bm + bm, base : base + 128])
            T.ascend_set_flag("FIX_M", cs)

    @T.macro
    def mma_piece(xl, wl, xa, wb, acc, ab, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot):
        if T.floormod(ab[0], 2) == 0:
            mma_slot(xl, wl, xa, wb, acc, 0, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot)
        else:
            mma_slot(xl, wl, xa, wb, acc, 1, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot)
        ab[0] += 1

    @T.macro
    def k_chunk(X, Wk, Ws, P, xl, wl, xa, wb, acc, ab, ki, koff, kw, first, last, raw, base, group, kgroup, slot):
        xs = ki % 2
        T.ascend_wait_flag("MTE1_MTE2", xs)
        # Keep the full L1 K axis for compiler row-tail zero padding;
        # MMAD consumes only kw (extra loaded columns never enter accumulation).
        T.copy(X[raw : raw + 256, koff : koff + 256], xl[xs, :, :])
        T.ascend_set_flag("MTE2_MTE1", xs)
        T.ascend_wait_flag("MTE2_MTE1", xs)
        for part in T.unroll(c):
            wsid = (ki * c + part) % 2
            T.ascend_wait_flag("MTE1_MTE2", 4 + wsid)
            T.copy(Wk[part * d + base : part * d + base + db, koff : koff + kw], wl[wsid, :db, :kw])
            T.copy(Ws[part * d + base : part * d + base + db, koff : koff + kw], wl[wsid, db : 2 * db, :kw])
            T.ascend_set_flag("MTE2_MTE1", 4 + wsid)
            T.ascend_wait_flag("MTE2_MTE1", 4 + wsid)
            for mhalf in T.unroll(2 if cfg.dynamic_tokens else T.ceildiv(min(256, nt), bm)):
                if raw + mhalf * bm < nt:
                    for nb in T.unroll(nblocks):
                        mma_piece(
                            xl,
                            wl,
                            xa,
                            wb,
                            acc,
                            ab,
                            xs,
                            wsid,
                            part,
                            mhalf,
                            nb,
                            0,
                            min(128, kw),
                            first,
                            last and kw <= 128,
                            base,
                            group,
                            kgroup,
                            P,
                            slot,
                        )
                        if kw > 128:
                            mma_piece(
                                xl, wl, xa, wb, acc, ab, xs, wsid, part, mhalf, nb, 128, kw - 128, False, last, base, group, kgroup, P, slot
                            )
            T.ascend_set_flag("MTE1_MTE2", 4 + wsid)
        T.ascend_set_flag("MTE1_MTE2", xs)

    @T.macro
    def project(X, Wk, Ws, P, xl, wl, xa, wb, acc, ab, klen, start, raw, base, group, kgroup, slot):
        for ki in T.serial(klen // 256):
            k_chunk(
                X,
                Wk,
                Ws,
                P,
                xl,
                wl,
                xa,
                wb,
                acc,
                ab,
                ki,
                start + ki * 256,
                256,
                ki == 0,
                (ki == klen // 256 - 1) and klen % 256 == 0,
                raw,
                base,
                group,
                kgroup,
                slot,
            )
        if klen % 256 > 0:
            k_chunk(
                X,
                Wk,
                Ws,
                P,
                xl,
                wl,
                xa,
                wb,
                acc,
                ab,
                klen // 256,
                start + klen // 256 * 256,
                klen % 256,
                klen // 256 == 0,
                True,
                raw,
                base,
                group,
                kgroup,
                slot,
            )

    @T.prim_func
    def compressor(
        X: T.Tensor((nt, h), "bfloat16"),
        Wk: T.Tensor((width, h), "bfloat16"),
        Ws: T.Tensor((width, h), "bfloat16"),
        Ape: T.Tensor((r, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, d), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        P: T.Tensor(cfg.ring_shape, "float32"),
        Halo: T.Tensor(cfg.halo_shape, "float32"),
    ):
        with T.Kernel(cores) as bx:
            xl = T.alloc_l1((2, 256, 256), "bfloat16")
            wl = T.alloc_l1((2, 2 * db, 256), "bfloat16")
            xa = T.alloc_l0a((2, bm, 128), "bfloat16")
            wb = T.alloc_l0b((2, 128, 128), "bfloat16")
            acc = T.alloc_l0c((4, bm, 128), "float32")
            uk = T.alloc_shared((slots, 64), "float32")
            us = T.alloc_shared((slots, 64), "float32")
            tk = T.alloc_shared((slots, 64), "float32")
            ts = T.alloc_shared((slots, 64), "float32")
            ape = T.alloc_shared((c, r, 64), "float32")
            result = T.alloc_shared((1, 64), "float32")
            bk = T.alloc_shared((c, bulk_rows, bulk_dim), "float32")
            bs = T.alloc_shared((c, bulk_rows, bulk_dim), "float32")
            bt = T.alloc_shared((bulk_rows if ks > 1 else 1, bulk_dim), "float32")
            bulk_score_tmp = T.alloc_shared((bulk_rows if ks > 1 else 1, bulk_dim), "float32")
            ba = T.alloc_shared((c, r if bulk else 1, bulk_dim), "float32")
            bo = T.alloc_shared((batch if bulk else 1, bulk_dim), "float32")
            gk = T.alloc_shared((gs, gr, gd), "float32")
            gscore = T.alloc_shared((gs, gr, gd), "float32")
            with T.Cube():
                ab = T.alloc_local((1,), "int32")
                ab[0] = 0
                for j in T.unroll(2):
                    T.ascend_set_flag("MTE1_MTE2", j)
                    T.ascend_set_flag("MTE1_MTE2", 4 + j)
                    T.ascend_set_flag("M_MTE1", j)
                for j in T.unroll(4):
                    T.ascend_set_flag("FIX_M", j)
                for wave in T.serial(waves):
                    slot = wave % 2
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 9 + slot)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 25 + slot)
                    if bx < groups * nd:
                        gi = bx // nd
                        base = bx % nd * db
                        mg = 0 if ks > 1 else gi
                        kg = gi if ks > 1 else 0
                        raw = wave * span + mg * 256
                        if raw < nt:
                            if ks > 1 and gi == ks - 1:
                                project(X, Wk, Ws, P, xl, wl, xa, wb, acc, ab, cfg.klast, gi * cfg.kbase, raw, base, mg, kg, slot)
                            else:
                                project(
                                    X,
                                    Wk,
                                    Ws,
                                    P,
                                    xl,
                                    wl,
                                    xa,
                                    wb,
                                    acc,
                                    ab,
                                    cfg.kbase,
                                    gi * cfg.kbase if ks > 1 else 0,
                                    raw,
                                    base,
                                    mg,
                                    kg,
                                    slot,
                                )
                    T.ascend_cross_core_set_flag(0, "PIPE_FIX", 3)
                    T.ascend_cross_core_wait_flag(0, "PIPE_FIX", 3)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 7 + slot)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 23 + slot)
                for j in T.unroll(2):
                    T.ascend_wait_flag("MTE1_MTE2", j)
                    T.ascend_wait_flag("MTE1_MTE2", 4 + j)
                    T.ascend_wait_flag("M_MTE1", j)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 9 + j)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 25 + j)
                for j in T.unroll(4):
                    T.ascend_wait_flag("FIX_M", j)
            with T.Vector() as sid:
                vid = bx * 2 + sid
                col = vid % vtiles * 64
                T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 9)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 10)
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5)
                for part in T.unroll(c):
                    T.copy(Ape[:, part * d + col : part * d + col + 64], ape[part, :, :])
                load_to_vf()
                for wave in T.serial(waves):
                    slot = wave % 2
                    lo = wave * span
                    hi = T.min(nt, lo + span)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 7 + slot)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 5 + slot)
                    for seq in T.serial(ns):
                        cu0 = Cu[seq]
                        if cu0 < hi and Cu[seq + 1] > lo:
                            p = Past[seq]
                            length = Cu[seq + 1] - cu0
                            outcount = T.cast((p % r + T.cast(length, "int64")) // r, "int32")
                            g0 = T.max(0, T.cast(T.floordiv(T.cast(lo - cu0, "int64") + p % r, r), "int32"))
                            g1 = T.min(outcount, T.cast(T.floordiv(T.cast(hi - cu0, "int64") + p % r, r), "int32"))
                            if bulk:
                                for it in T.serial(T.ceildiv(T.ceildiv(T.max(0, g1 - g0), batch) * fvt, fast_workers)):
                                    gb = g0 + ((it * fast_workers + vid) // fvt) * batch
                                    vcol = vid % fvt * vd
                                    first = (p // r + 1 + T.cast(gb, "int64")) * r - slots
                                    first_raw = T.cast(T.cast(cu0, "int64") + first - p, "int32")
                                    if vid < fast_workers and gb + batch <= g1 and first >= p and first_raw >= lo:
                                        store_to_vf()
                                        vf_to_load()
                                        # Reload per tile: fallback scratch may alias this bulk-only buffer.
                                        for part in T.unroll(c):
                                            T.copy(Ape[:, part * d + vcol : part * d + vcol + vd], ba[part, :, :])
                                        bulk_pool(P, bk, bs, bt, bulk_score_tmp, ba, bo, gk, gscore, slot, first_raw - lo, vcol)
                                        vf_to_store()
                                        T.copy(bo, Out[OutCu[seq] + gb : OutCu[seq] + gb + batch, vcol : vcol + vd])
                            for it in T.serial(T.ceildiv(T.max(0, g1 - g0) * vtiles, nvec)):
                                task = it * nvec + vid
                                if vid < nvec and task < (g1 - g0) * vtiles:
                                    g = g0 + task // vtiles
                                    outend = (p // r + 1 + T.cast(g, "int64")) * r
                                    gb = g0 + (g - g0) // batch * batch
                                    first = (p // r + 1 + T.cast(gb, "int64")) * r - slots
                                    first_raw = T.cast(T.cast(cu0, "int64") + first - p, "int32")
                                    if not bulk or gb + batch > g1 or first < p or first_raw < lo:
                                        store_to_vf()
                                        with T.SimdVF():
                                            for q in T.serial(slots):
                                                T.simd.vsts(uk[q, 0], T.simd.vdup(0.0, "float32"))
                                                T.simd.vsts(us[q, 0], T.simd.vdup(-T.infinity("float32"), "float32"))
                                        for part in T.unroll(c):
                                            a0 = outend - slots + part * r
                                            hs = T.max(T.int64(0), a0)
                                            he = T.min(p, a0 + r)
                                            if hs < he:
                                                q = T.cast(part * r + hs - a0, "int32")
                                                count = T.cast(he - hs, "int32")
                                                ring = T.cast(hs % slots, "int32")
                                                run = T.min(count, slots - ring)
                                                vf_to_load()
                                                T.copy(
                                                    Kin[seq, ring : ring + run, part * d + col : part * d + col + 64], uk[q : q + run, :]
                                                )
                                                T.copy(
                                                    Sin[seq, ring : ring + run, part * d + col : part * d + col + 64], us[q : q + run, :]
                                                )
                                                if count > run:
                                                    T.copy(
                                                        Kin[seq, : count - run, part * d + col : part * d + col + 64],
                                                        uk[q + run : q + count, :],
                                                    )
                                                    T.copy(
                                                        Sin[seq, : count - run, part * d + col : part * d + col + 64],
                                                        us[q + run : q + count, :],
                                                    )
                                                load_to_vf()
                                            start = T.max(p, T.max(T.int64(0), a0))
                                            stop = a0 + r
                                            if start < stop:
                                                flo = T.cast(T.cast(cu0, "int64") + start - p, "int32")
                                                fhi = T.cast(T.cast(cu0, "int64") + stop - p, "int32")
                                                prev = T.min(fhi, lo)
                                                if flo < prev:
                                                    q = T.cast(part * r + start - a0, "int32")
                                                    vf_to_load()
                                                    T.copy(
                                                        Halo[
                                                            1 - slot,
                                                            0,
                                                            flo - lo + slots : prev - lo + slots,
                                                            part * d + col : part * d + col + 64,
                                                        ],
                                                        uk[q : q + prev - flo, :],
                                                    )
                                                    T.copy(
                                                        Halo[
                                                            1 - slot,
                                                            1,
                                                            flo - lo + slots : prev - lo + slots,
                                                            part * d + col : part * d + col + 64,
                                                        ],
                                                        us[q : q + prev - flo, :],
                                                    )
                                                    load_to_vf()
                                                cur = T.max(flo, lo)
                                                if cur < fhi:
                                                    q = T.cast(part * r + start - a0, "int32") + cur - flo
                                                    read_ring(P, uk, us, tk, ts, gk, gscore, slot, cur - lo, fhi - cur, part * d + col, q)
                                        with T.SimdVF():
                                            for q in T.serial(slots):
                                                pos = outend - slots + q
                                                if pos >= p:
                                                    T.simd.vsts(
                                                        us[q, 0],
                                                        T.simd.vadd(
                                                            T.simd.vld(us[q, 0]), T.simd.vld(ape[q // r, T.cast(pos % r, "int32"), 0])
                                                        ),
                                                    )
                                            T.simd.mem_bar("VST_VLD")
                                            mx = T.simd.alloc_local((1,), "float32")
                                            z = T.simd.alloc_local((1,), "float32")
                                            v = T.simd.alloc_local((1,), "float32")
                                            mx[0] = T.simd.vdup(-T.infinity("float32"), "float32")
                                            z[0] = T.simd.vdup(0.0, "float32")
                                            v[0] = T.simd.vdup(0.0, "float32")
                                            for q in T.serial(slots):
                                                mx[0] = T.simd.vmax(mx[0], T.simd.vld(us[q, 0]))
                                            for q in T.serial(slots):
                                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(us[q, 0]), mx[0]))
                                                z[0] = T.simd.vadd(z[0], weight)
                                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(uk[q, 0]), weight))
                                            T.simd.vsts(result[0, 0], T.simd.vdiv(v[0], z[0], precision="exact"))
                                        vf_to_store()
                                        T.copy(result, Out[OutCu[seq] + g : OutCu[seq] + g + 1, col : col + 64])
                            # Full FP32 ring state is a contract extension over native API.
                            st = T.max(lo, cu0 + T.max(0, length - slots))
                            en = T.min(hi, Cu[seq + 1])
                            if vid < width // 64 and st < en:
                                store_to_vf()
                                read_ring(P, uk, us, tk, ts, gk, gscore, slot, st - lo, en - st, vid * 64, 0)
                                with T.SimdVF():
                                    for j in T.serial(en - st):
                                        phase = T.cast((p + T.cast(st - cu0 + j, "int64")) % r, "int32")
                                        T.simd.vsts(us[j, 0], T.simd.vadd(T.simd.vld(us[j, 0]), T.simd.vld(ape[vid // vtiles, phase, 0])))
                                dst = T.cast((p + T.cast(st - cu0, "int64")) % slots, "int32")
                                run = T.min(en - st, slots - dst)
                                vf_to_store()
                                T.copy(uk[:run, :], Kout[seq, dst : dst + run, vid * 64 : vid * 64 + 64])
                                T.copy(us[:run, :], Sout[seq, dst : dst + run, vid * 64 : vid * 64 + 64])
                                if en - st > run:
                                    T.copy(uk[run : en - st, :], Kout[seq, : en - st - run, vid * 64 : vid * 64 + 64])
                                    T.copy(us[run : en - st, :], Sout[seq, : en - st - run, vid * 64 : vid * 64 + 64])
                    # Preserve only the boundary projected rows, not a full-T workspace.
                    if vid < width // 64:
                        store_to_vf()
                        hs = T.max(lo, hi - slots)
                        read_ring(P, uk, us, tk, ts, gk, gscore, slot, hs - lo, hi - hs, vid * 64, 0)
                        vf_to_store()
                        T.copy(uk[: hi - hs, :], Halo[slot, 0, : hi - hs, vid * 64 : vid * 64 + 64])
                        T.copy(us[: hi - hs, :], Halo[slot, 1, : hi - hs, vid * 64 : vid * 64 + 64])
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE2", 4)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 4)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 9 + slot)
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5 + (1 - slot))
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 5 + waves % 2)
                T.ascend_pipe_barrier("PIPE_ALL")

    return compressor


def prepare_r128(cfg):
    ns, slots, width = cfg.sequences, cfg.ratio, cfg.dim
    grid = 2 * cfg.blocks
    tile = 16

    @T.prim_func
    def initialize(
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Pout: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(grid) as bx:
            ub = T.alloc_shared((tile, width), "float32")
            for task in T.serial(T.ceildiv(ns * (slots // tile), grid)):
                index = task * grid + bx
                seq = index // (slots // tile)
                row = index % (slots // tile) * tile
                if seq < ns:
                    length = Cu[seq + 1] - Cu[seq]
                    if length < slots:
                        # Untouched slots form a circular interval starting at end.
                        start = T.cast((Past[seq] + T.cast(length, "int64")) % slots, "int32")
                        end = start + slots - length
                        for segment in T.unroll(2):
                            low = T.max(row, start if segment == 0 else 0)
                            high = T.min(row + tile, T.min(slots, end) if segment == 0 else T.max(0, end - slots))
                            if low < high:
                                T.copy(Kin[seq, low:high, :], ub[: high - low, :])
                                T.copy(ub[: high - low, :], Kout[seq, low:high, :])
                                T.copy(Sin[seq, low:high, :], ub[: high - low, :])
                                T.copy(ub[: high - low, :], Sout[seq, low:high, :])
            with T.SimtVF(threads=128):
                for i in T.Parallel(T.ceildiv(ns + 1, grid)):
                    seq = i * grid + bx
                    if seq <= ns:
                        total = T.alloc_local((1,), "int32")
                        total[0] = 0
                        for b in T.serial(seq):
                            total[0] += T.cast((Past[b] % slots + T.cast(Cu[b + 1] - Cu[b], "int64")) // slots, "int32")
                        OutCu[seq] = total[0]
                        if seq < ns:
                            Pout[seq] = Past[seq] + T.cast(Cu[seq + 1] - Cu[seq], "int64")

    return initialize


def prepare(cfg):
    return prepare_r128(cfg) if cfg.ratio == 128 else _prepare_r4(cfg)


def fused(cfg):
    if cfg.ratio == 2:
        return _fused_r2(cfg)
    if cfg.ratio != 128:
        return _fused_r4(cfg)
    nt, ns, h, d, r, c = cfg.tokens, cfg.sequences, cfg.hidden, cfg.dim, cfg.ratio, cfg.overlap
    nt = T.dynamic("total_token") if cfg.dynamic_tokens else nt
    capacity = T.dynamic("output_capacity") if cfg.dynamic_tokens else cfg.capacity
    width, slots = c * d, c * r
    cores, db, nd = cfg.blocks, cfg.dbase, cfg.dtiles
    span, ks, groups, waves, bm = cfg.span, cfg.splits, cfg.cube_groups, cfg.waves, cfg.mma_m
    bm = 128 if cfg.dynamic_tokens else bm
    waves = T.ceildiv(nt, span) if cfg.dynamic_tokens else waves
    nvec = (2 * cores // (d // 64)) * (d // 64)
    vtiles = d // 64
    bulk = r == 4
    batch = cfg.vector_batch
    vd = cfg.vector_dbase
    fvt = d // vd
    fast_workers = (2 * cores // fvt) * fvt
    bulk_rows = batch * r if bulk else 1
    bulk_dim = vd if bulk else 64
    grouped = r == 4 and ks > 1
    gr = max(slots, bulk_rows) if grouped else 1
    gd = max(64, bulk_dim) if grouped else 64
    gs = min(ks, max(1, 32768 // (gr * gd * 4))) if grouped else 1
    nblocks = 2 * db // 128
    fix_op = tvm.tirx.op.Op.get("tl.ascend_copy_matrix_cc_to_gm")

    @T.macro
    def vf_to_load():
        T.ascend_set_flag("V_MTE2", 0)
        T.ascend_wait_flag("V_MTE2", 0)

    @T.macro
    def load_to_vf():
        T.ascend_set_flag("MTE2_V", 0)
        T.ascend_wait_flag("MTE2_V", 0)

    @T.macro
    def vf_to_store():
        T.ascend_set_flag("V_MTE3", 0)
        T.ascend_wait_flag("V_MTE3", 0)

    @T.macro
    def store_to_vf():
        T.ascend_set_flag("MTE3_V", 0)
        T.ascend_wait_flag("MTE3_V", 0)

    @T.macro
    def read_ring(P, uk, us, tk, ts, gk, gscore, slot, row, count, col, dest):
        if grouped:
            for base in T.serial(T.ceildiv(ks, gs)):
                vf_to_load()
                for j in T.serial(T.min(gs, ks - base * gs)):
                    T.copy(P[slot, base * gs + j, 0, row : row + count, col : col + 64], gk[j, :count, :64])
                    T.copy(P[slot, base * gs + j, 1, row : row + count, col : col + 64], gscore[j, :count, :64])
                load_to_vf()
                with T.SimdVF():
                    av = T.simd.alloc_local((1,), "float32")
                    bv = T.simd.alloc_local((1,), "float32")
                    for q in T.serial(count):
                        if base == 0:
                            av[0] = T.simd.vld(gk[0, q, 0])
                            bv[0] = T.simd.vld(gscore[0, q, 0])
                        else:
                            av[0] = T.simd.vld(uk[dest + q, 0])
                            bv[0] = T.simd.vld(us[dest + q, 0])
                        for j in T.serial(T.if_then_else(base == 0, 1, 0), T.min(gs, ks - base * gs)):
                            av[0] = T.simd.vadd(av[0], T.simd.vld(gk[j, q, 0]))
                            bv[0] = T.simd.vadd(bv[0], T.simd.vld(gscore[j, q, 0]))
                        T.simd.vsts(uk[dest + q, 0], av[0])
                        T.simd.vsts(us[dest + q, 0], bv[0])
        else:
            for split in T.serial(ks):
                vf_to_load()
                if split == 0:
                    T.copy(P[slot, split, 0, row : row + count, col : col + 64], uk[dest : dest + count, :])
                    T.copy(P[slot, split, 1, row : row + count, col : col + 64], us[dest : dest + count, :])
                else:
                    T.copy(P[slot, split, 0, row : row + count, col : col + 64], tk[dest : dest + count, :])
                    T.copy(P[slot, split, 1, row : row + count, col : col + 64], ts[dest : dest + count, :])
                load_to_vf()
                if split > 0:
                    with T.SimdVF():
                        for j in T.serial(count):
                            T.simd.vsts(uk[dest + j, 0], T.simd.vadd(T.simd.vld(uk[dest + j, 0]), T.simd.vld(tk[dest + j, 0])))
                            T.simd.vsts(us[dest + j, 0], T.simd.vadd(T.simd.vld(us[dest + j, 0]), T.simd.vld(ts[dest + j, 0])))

    @T.macro
    def bulk_pool(P, bk, bs, bt, bulk_score_tmp, ba, bo, gk, gscore, slot, row, vcol):
        # A full compression batch is wholly within this ring epoch and sequence.
        # Two projection halves are adjacent token ranges separated by r rows.
        for part in T.unroll(c):
            if grouped:
                for base in T.serial(T.ceildiv(ks, gs)):
                    vf_to_load()
                    for j in T.serial(T.min(gs, ks - base * gs)):
                        T.copy(
                            P[slot, base * gs + j, 0, row + part * r : row + part * r + bulk_rows, part * d + vcol : part * d + vcol + vd],
                            gk[j, :bulk_rows, :vd],
                        )
                        T.copy(
                            P[slot, base * gs + j, 1, row + part * r : row + part * r + bulk_rows, part * d + vcol : part * d + vcol + vd],
                            gscore[j, :bulk_rows, :vd],
                        )
                    load_to_vf()
                    with T.SimdVF():
                        av = T.simd.alloc_local((1,), "float32")
                        bv = T.simd.alloc_local((1,), "float32")
                        for flat in T.serial(bulk_rows * (vd // 64)):
                            q = flat // (vd // 64)
                            ch = flat % (vd // 64) * 64
                            if base == 0:
                                av[0] = T.simd.vld(gk[0, q, ch])
                                bv[0] = T.simd.vld(gscore[0, q, ch])
                            else:
                                av[0] = T.simd.vld(bk[part, q, ch])
                                bv[0] = T.simd.vld(bs[part, q, ch])
                            for j in T.serial(T.if_then_else(base == 0, 1, 0), T.min(gs, ks - base * gs)):
                                av[0] = T.simd.vadd(av[0], T.simd.vld(gk[j, q, ch]))
                                bv[0] = T.simd.vadd(bv[0], T.simd.vld(gscore[j, q, ch]))
                            T.simd.vsts(bk[part, q, ch], av[0])
                            T.simd.vsts(bs[part, q, ch], bv[0])
            else:
                for split in T.serial(ks):
                    vf_to_load()
                    if split == 0:
                        T.copy(
                            P[slot, split, 0, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd],
                            bk[part, :, :],
                        )
                        T.copy(
                            P[slot, split, 1, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd],
                            bs[part, :, :],
                        )
                    else:
                        T.copy(P[slot, split, 0, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd], bt)
                        T.copy(
                            P[slot, split, 1, row + part * r : row + part * r + batch * r, part * d + vcol : part * d + vcol + vd],
                            bulk_score_tmp,
                        )
                    load_to_vf()
                    if split > 0:
                        with T.SimdVF():
                            # Elementwise partial sums have no cross-D recurrence.
                            # Flat serial vectors bound scalar address-register liveness.
                            for flat in T.serial(batch * r * (vd // 64)):
                                q = flat // (vd // 64)
                                ch = flat % (vd // 64) * 64
                                T.simd.vsts(bk[part, q, ch], T.simd.vadd(T.simd.vld(bk[part, q, ch]), T.simd.vld(bt[q, ch])))
                                T.simd.vsts(bs[part, q, ch], T.simd.vadd(T.simd.vld(bs[part, q, ch]), T.simd.vld(bulk_score_tmp[q, ch])))
        with T.SimdVF():
            for part in T.unroll(c):
                for q in T.serial(batch * r):
                    for ch in T.unroll(vd // 64):
                        T.simd.vsts(
                            bs[part, q, ch * 64], T.simd.vadd(T.simd.vld(bs[part, q, ch * 64]), T.simd.vld(ba[part, q % r, ch * 64]))
                        )
            T.simd.mem_bar("VST_VLD")
            # Eight independent D64 accumulator chains for D512, sharing one VF.
            mx = T.simd.alloc_local((vd // 64,), "float32")
            z = T.simd.alloc_local((vd // 64,), "float32")
            val = T.simd.alloc_local((vd // 64,), "float32")
            for out in T.serial(batch):
                for ch in T.unroll(vd // 64):
                    mx[ch] = T.simd.vdup(-T.infinity("float32"), "float32")
                    z[ch] = T.simd.vdup(0.0, "float32")
                    val[ch] = T.simd.vdup(0.0, "float32")
                for q in T.unroll(slots):
                    for ch in T.unroll(vd // 64):
                        mx[ch] = T.simd.vmax(mx[ch], T.simd.vld(bs[q // r, out * r + q % r, ch * 64]))
                for q in T.unroll(slots):
                    for ch in T.unroll(vd // 64):
                        w = T.simd.vexp(T.simd.vsub(T.simd.vld(bs[q // r, out * r + q % r, ch * 64]), mx[ch]))
                        z[ch] = T.simd.vadd(z[ch], w)
                        val[ch] = T.simd.vadd(val[ch], T.simd.vmul(T.simd.vld(bk[q // r, out * r + q % r, ch * 64]), w))
                for ch in T.unroll(vd // 64):
                    T.simd.vsts(bo[out, ch * 64], T.simd.vdiv(val[ch], z[ch], precision="ftz_true"))

    @T.macro
    def mma_slot(xl, wl, xa, wb, acc, aid, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot):
        cs = mhalf * 2 + nb + part
        T.ascend_wait_flag("M_MTE1", aid)
        T.copy(xl[xs, mhalf * bm : mhalf * bm + bm, koff : koff + km], xa[aid, :, :km])
        T.copy(wl[wsid, nb * 128 : nb * 128 + 128, koff : koff + km], wb[aid, :, :km])
        T.ascend_set_flag("MTE1_M", aid)
        if kfirst:
            T.ascend_wait_flag("FIX_M", cs)
        T.ascend_wait_flag("MTE1_M", aid)
        T.gemm(xa[aid, :, :km], wb[aid, :, :km], acc[cs, :, :], transpose_B=True, clear_accum=kfirst)
        T.ascend_set_flag("M_MTE1", aid)
        if klast:
            T.ascend_set_flag("M_FIX", cs)
            T.ascend_wait_flag("M_FIX", cs)
            if c == 2:
                T.call_intrin(
                    "void",
                    fix_op,
                    T.access_ptr(P[slot, kgroup, 0, group * 256 + mhalf * bm, part * d + base], "w", extent=(bm - 1) * width + db),
                    T.access_ptr(acc[cs, 0, 0], "r", extent=bm * db),
                    0,
                    db,
                    bm,
                    width,
                    bm,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
                T.call_intrin(
                    "void",
                    fix_op,
                    T.access_ptr(P[slot, kgroup, 1, group * 256 + mhalf * bm, part * d + base], "w", extent=(bm - 1) * width + db),
                    T.access_ptr(acc[cs, 0, db], "r", extent=bm * db),
                    0,
                    db,
                    bm,
                    width,
                    bm,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            else:
                T.copy(acc[cs, :, :], P[slot, kgroup, nb, group * 256 + mhalf * bm : group * 256 + mhalf * bm + bm, base : base + 128])
            T.ascend_set_flag("FIX_M", cs)

    @T.macro
    def mma_piece(xl, wl, xa, wb, acc, ab, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot):
        if T.floormod(ab[0], 2) == 0:
            mma_slot(xl, wl, xa, wb, acc, 0, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot)
        else:
            mma_slot(xl, wl, xa, wb, acc, 1, xs, wsid, part, mhalf, nb, koff, km, kfirst, klast, base, group, kgroup, P, slot)
        ab[0] += 1

    @T.macro
    def k_chunk(X, Wk, Ws, P, xl, wl, xa, wb, acc, ab, ki, koff, kw, first, last, raw, base, group, kgroup, slot):
        xs = ki % 2
        T.ascend_wait_flag("MTE1_MTE2", xs)
        # Keep the full L1 K axis for compiler row-tail zero padding;
        # MMAD consumes only kw (extra loaded columns never enter accumulation).
        T.copy(X[raw : raw + 256, koff : koff + 256], xl[xs, :, :])
        T.ascend_set_flag("MTE2_MTE1", xs)
        T.ascend_wait_flag("MTE2_MTE1", xs)
        for part in T.unroll(c):
            wsid = (ki * c + part) % 2
            T.ascend_wait_flag("MTE1_MTE2", 4 + wsid)
            T.copy(Wk[part * d + base : part * d + base + db, koff : koff + kw], wl[wsid, :db, :kw])
            T.copy(Ws[part * d + base : part * d + base + db, koff : koff + kw], wl[wsid, db : 2 * db, :kw])
            T.ascend_set_flag("MTE2_MTE1", 4 + wsid)
            T.ascend_wait_flag("MTE2_MTE1", 4 + wsid)
            for mhalf in T.unroll(2 if cfg.dynamic_tokens else T.ceildiv(min(256, nt), bm)):
                if raw + mhalf * bm < nt:
                    for nb in T.unroll(nblocks):
                        mma_piece(
                            xl,
                            wl,
                            xa,
                            wb,
                            acc,
                            ab,
                            xs,
                            wsid,
                            part,
                            mhalf,
                            nb,
                            0,
                            min(128, kw),
                            first,
                            last and kw <= 128,
                            base,
                            group,
                            kgroup,
                            P,
                            slot,
                        )
                        if kw > 128:
                            mma_piece(
                                xl, wl, xa, wb, acc, ab, xs, wsid, part, mhalf, nb, 128, kw - 128, False, last, base, group, kgroup, P, slot
                            )
            T.ascend_set_flag("MTE1_MTE2", 4 + wsid)
        T.ascend_set_flag("MTE1_MTE2", xs)

    @T.macro
    def project(X, Wk, Ws, P, xl, wl, xa, wb, acc, ab, klen, start, raw, base, group, kgroup, slot):
        for ki in T.serial(klen // 256):
            k_chunk(
                X,
                Wk,
                Ws,
                P,
                xl,
                wl,
                xa,
                wb,
                acc,
                ab,
                ki,
                start + ki * 256,
                256,
                ki == 0,
                (ki == klen // 256 - 1) and klen % 256 == 0,
                raw,
                base,
                group,
                kgroup,
                slot,
            )
        if klen % 256 > 0:
            k_chunk(
                X,
                Wk,
                Ws,
                P,
                xl,
                wl,
                xa,
                wb,
                acc,
                ab,
                klen // 256,
                start + klen // 256 * 256,
                klen % 256,
                klen // 256 == 0,
                True,
                raw,
                base,
                group,
                kgroup,
                slot,
            )

    @T.prim_func
    def compressor(
        X: T.Tensor((nt, h), "bfloat16"),
        Wk: T.Tensor((width, h), "bfloat16"),
        Ws: T.Tensor((width, h), "bfloat16"),
        Ape: T.Tensor((r, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, d), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        P: T.Tensor(cfg.ring_shape, "float32"),
        Halo: T.Tensor(cfg.halo_shape, "float32"),
    ):
        with T.Kernel(cores) as bx:
            xl = T.alloc_l1((2, 256, 256), "bfloat16")
            wl = T.alloc_l1((2, 2 * db, 256), "bfloat16")
            xa = T.alloc_l0a((2, bm, 128), "bfloat16")
            wb = T.alloc_l0b((2, 128, 128), "bfloat16")
            acc = T.alloc_l0c((4, bm, 128), "float32")
            uk = T.alloc_shared((slots, 64), "float32")
            us = T.alloc_shared((slots, 64), "float32")
            tk = T.alloc_shared((slots, 64), "float32")
            ts = T.alloc_shared((slots, 64), "float32")
            ape = T.alloc_shared((c, r, 64), "float32")
            result = T.alloc_shared((1, 64), "float32")
            bk = T.alloc_shared((c, bulk_rows, bulk_dim), "float32")
            bs = T.alloc_shared((c, bulk_rows, bulk_dim), "float32")
            bt = T.alloc_shared((bulk_rows if ks > 1 else 1, bulk_dim), "float32")
            bulk_score_tmp = T.alloc_shared((bulk_rows if ks > 1 else 1, bulk_dim), "float32")
            ba = T.alloc_shared((c, r if bulk else 1, bulk_dim), "float32")
            bo = T.alloc_shared((batch if bulk else 1, bulk_dim), "float32")
            gk = T.alloc_shared((gs, gr, gd), "float32")
            gscore = T.alloc_shared((gs, gr, gd), "float32")
            with T.Cube():
                ab = T.alloc_local((1,), "int32")
                ab[0] = 0
                for j in T.unroll(2):
                    T.ascend_set_flag("MTE1_MTE2", j)
                    T.ascend_set_flag("MTE1_MTE2", 4 + j)
                    T.ascend_set_flag("M_MTE1", j)
                for j in T.unroll(4):
                    T.ascend_set_flag("FIX_M", j)
                for wave in T.serial(waves):
                    slot = wave % 2
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 9 + slot)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 25 + slot)
                    if bx < groups * nd:
                        gi = bx // nd
                        base = bx % nd * db
                        mg = 0 if ks > 1 else gi
                        kg = gi if ks > 1 else 0
                        raw = wave * span + mg * 256
                        if raw < nt:
                            if ks > 1 and gi == ks - 1:
                                project(X, Wk, Ws, P, xl, wl, xa, wb, acc, ab, cfg.klast, gi * cfg.kbase, raw, base, mg, kg, slot)
                            else:
                                project(
                                    X,
                                    Wk,
                                    Ws,
                                    P,
                                    xl,
                                    wl,
                                    xa,
                                    wb,
                                    acc,
                                    ab,
                                    cfg.kbase,
                                    gi * cfg.kbase if ks > 1 else 0,
                                    raw,
                                    base,
                                    mg,
                                    kg,
                                    slot,
                                )
                    T.ascend_cross_core_set_flag(0, "PIPE_FIX", 3)
                    T.ascend_cross_core_wait_flag(0, "PIPE_FIX", 3)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 7 + slot)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 23 + slot)
                for j in T.unroll(2):
                    T.ascend_wait_flag("MTE1_MTE2", j)
                    T.ascend_wait_flag("MTE1_MTE2", 4 + j)
                    T.ascend_wait_flag("M_MTE1", j)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 9 + j)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 25 + j)
                for j in T.unroll(4):
                    T.ascend_wait_flag("FIX_M", j)
            with T.Vector() as sid:
                vid = bx * 2 + sid
                col = vid % vtiles * 64
                T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 9)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 10)
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5)
                for part in T.unroll(c):
                    T.copy(Ape[:, part * d + col : part * d + col + 64], ape[part, :, :])
                load_to_vf()
                for wave in T.serial(waves):
                    slot = wave % 2
                    lo = wave * span
                    hi = T.min(nt, lo + span)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 7 + slot)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 5 + slot)
                    for seq in T.serial(ns):
                        cu0 = Cu[seq]
                        if cu0 < hi and Cu[seq + 1] > lo:
                            p = Past[seq]
                            length = Cu[seq + 1] - cu0
                            outcount = T.cast((p % r + T.cast(length, "int64")) // r, "int32")
                            g0 = T.max(0, T.cast(T.floordiv(T.cast(lo - cu0, "int64") + p % r, r), "int32"))
                            g1 = T.min(outcount, T.cast(T.floordiv(T.cast(hi - cu0, "int64") + p % r, r), "int32"))
                            if bulk:
                                for it in T.serial(T.ceildiv(T.ceildiv(T.max(0, g1 - g0), batch) * fvt, fast_workers)):
                                    gb = g0 + ((it * fast_workers + vid) // fvt) * batch
                                    vcol = vid % fvt * vd
                                    first = (p // r + 1 + T.cast(gb, "int64")) * r - slots
                                    first_raw = T.cast(T.cast(cu0, "int64") + first - p, "int32")
                                    if vid < fast_workers and gb + batch <= g1 and first >= p and first_raw >= lo:
                                        store_to_vf()
                                        vf_to_load()
                                        # Reload per tile: fallback scratch may alias this bulk-only buffer.
                                        for part in T.unroll(c):
                                            T.copy(Ape[:, part * d + vcol : part * d + vcol + vd], ba[part, :, :])
                                        bulk_pool(P, bk, bs, bt, bulk_score_tmp, ba, bo, gk, gscore, slot, first_raw - lo, vcol)
                                        vf_to_store()
                                        T.copy(bo, Out[OutCu[seq] + gb : OutCu[seq] + gb + batch, vcol : vcol + vd])
                            for it in T.serial(T.ceildiv(T.max(0, g1 - g0) * vtiles, nvec)):
                                task = it * nvec + vid
                                if vid < nvec and task < (g1 - g0) * vtiles:
                                    g = g0 + task // vtiles
                                    outend = (p // r + 1 + T.cast(g, "int64")) * r
                                    gb = g0 + (g - g0) // batch * batch
                                    first = (p // r + 1 + T.cast(gb, "int64")) * r - slots
                                    first_raw = T.cast(T.cast(cu0, "int64") + first - p, "int32")
                                    if not bulk or gb + batch > g1 or first < p or first_raw < lo:
                                        store_to_vf()
                                        with T.SimdVF():
                                            for q in T.serial(slots):
                                                T.simd.vsts(uk[q, 0], T.simd.vdup(0.0, "float32"))
                                                T.simd.vsts(us[q, 0], T.simd.vdup(-T.infinity("float32"), "float32"))
                                        for part in T.unroll(c):
                                            a0 = outend - slots + part * r
                                            hs = T.max(T.int64(0), a0)
                                            he = T.min(p, a0 + r)
                                            if hs < he:
                                                q = T.cast(part * r + hs - a0, "int32")
                                                count = T.cast(he - hs, "int32")
                                                ring = T.cast(hs % slots, "int32")
                                                run = T.min(count, slots - ring)
                                                vf_to_load()
                                                T.copy(
                                                    Kin[seq, ring : ring + run, part * d + col : part * d + col + 64], uk[q : q + run, :]
                                                )
                                                T.copy(
                                                    Sin[seq, ring : ring + run, part * d + col : part * d + col + 64], us[q : q + run, :]
                                                )
                                                if count > run:
                                                    T.copy(
                                                        Kin[seq, : count - run, part * d + col : part * d + col + 64],
                                                        uk[q + run : q + count, :],
                                                    )
                                                    T.copy(
                                                        Sin[seq, : count - run, part * d + col : part * d + col + 64],
                                                        us[q + run : q + count, :],
                                                    )
                                                load_to_vf()
                                            start = T.max(p, T.max(T.int64(0), a0))
                                            stop = a0 + r
                                            if start < stop:
                                                flo = T.cast(T.cast(cu0, "int64") + start - p, "int32")
                                                fhi = T.cast(T.cast(cu0, "int64") + stop - p, "int32")
                                                prev = T.min(fhi, lo)
                                                if flo < prev:
                                                    q = T.cast(part * r + start - a0, "int32")
                                                    vf_to_load()
                                                    T.copy(
                                                        Halo[
                                                            1 - slot,
                                                            0,
                                                            flo - lo + slots : prev - lo + slots,
                                                            part * d + col : part * d + col + 64,
                                                        ],
                                                        uk[q : q + prev - flo, :],
                                                    )
                                                    T.copy(
                                                        Halo[
                                                            1 - slot,
                                                            1,
                                                            flo - lo + slots : prev - lo + slots,
                                                            part * d + col : part * d + col + 64,
                                                        ],
                                                        us[q : q + prev - flo, :],
                                                    )
                                                    load_to_vf()
                                                cur = T.max(flo, lo)
                                                if cur < fhi:
                                                    q = T.cast(part * r + start - a0, "int32") + cur - flo
                                                    read_ring(P, uk, us, tk, ts, gk, gscore, slot, cur - lo, fhi - cur, part * d + col, q)
                                        # r128/coff1: outend is r-aligned, so pos % r == q.
                                        # Compute the historical/current boundary once outside VF.
                                        ape_start = T.cast(T.max(T.int64(0), p - (outend - slots)), "int32")
                                        with T.SimdVF():
                                            for q in T.serial(ape_start, slots):
                                                T.simd.vsts(us[q, 0], T.simd.vadd(T.simd.vld(us[q, 0]), T.simd.vld(ape[0, q, 0])))
                                            T.simd.mem_bar("VST_VLD")
                                            # Four independent recurrence chains; constant indices avoid VF scalar spills.
                                            mx = T.simd.alloc_local((4,), "float32")
                                            z = T.simd.alloc_local((4,), "float32")
                                            v = T.simd.alloc_local((4,), "float32")
                                            for lane in T.unroll(4):
                                                mx[lane] = T.simd.vdup(-T.infinity("float32"), "float32")
                                                z[lane] = T.simd.vdup(0.0, "float32")
                                                v[lane] = T.simd.vdup(0.0, "float32")
                                            for q in T.serial(slots // 4):
                                                for lane in T.unroll(4):
                                                    mx[lane] = T.simd.vmax(mx[lane], T.simd.vld(us[q * 4 + lane, 0]))
                                            maximum = T.simd.vmax(T.simd.vmax(mx[0], mx[1]), T.simd.vmax(mx[2], mx[3]))
                                            for q in T.serial(slots // 4):
                                                for lane in T.unroll(4):
                                                    weight = T.simd.vexpdif(T.simd.vld(us[q * 4 + lane, 0]), maximum)
                                                    z[lane] = T.simd.vadd(z[lane], weight)
                                                    T.simd.vmula(v[lane], T.simd.vld(uk[q * 4 + lane, 0]), weight)
                                            numerator = T.simd.vadd(T.simd.vadd(v[0], v[1]), T.simd.vadd(v[2], v[3]))
                                            denominator = T.simd.vadd(T.simd.vadd(z[0], z[1]), T.simd.vadd(z[2], z[3]))
                                            T.simd.vsts(result[0, 0], T.simd.vdiv(numerator, denominator, precision="exact"))
                                        vf_to_store()
                                        T.copy(result, Out[OutCu[seq] + g : OutCu[seq] + g + 1, col : col + 64])
                                        if r == 128:
                                            # Reuse the final completed pool block's raw K / APE-adjusted S.
                                            state_start = p + T.cast(T.max(0, length - slots), "int64")
                                            if g == outcount - 1 and state_start < outend:
                                                q = T.cast(state_start - (outend - slots), "int32")
                                                T.copy(uk[q:slots, :], Kout[seq, q:slots, col : col + 64])
                                                T.copy(us[q:slots, :], Sout[seq, q:slots, col : col + 64])
                            if r == 128:
                                phase = T.cast((p + T.cast(length, "int64")) % r, "int32")
                                st = T.max(lo, cu0 + T.max(0, length - phase))
                                en = T.min(hi, Cu[seq + 1])
                                for it in T.serial(T.ceildiv(T.ceildiv(T.max(0, en - st), 16) * vtiles, nvec)):
                                    task = it * nvec + vid
                                    offset = task // vtiles * 16
                                    count = T.min(16, en - st - offset)
                                    if vid < nvec and count > 0:
                                        store_to_vf()
                                        read_ring(P, uk, us, tk, ts, gk, gscore, slot, st + offset - lo, count, col, 0)
                                        with T.SimdVF():
                                            for j in T.serial(count):
                                                pos = T.cast((p + T.cast(st + offset - cu0 + j, "int64")) % r, "int32")
                                                T.simd.vsts(us[j, 0], T.simd.vadd(T.simd.vld(us[j, 0]), T.simd.vld(ape[0, pos, 0])))
                                        dst = T.cast((p + T.cast(st + offset - cu0, "int64")) % slots, "int32")
                                        run = T.min(count, slots - dst)
                                        vf_to_store()
                                        T.copy(uk[:run, :], Kout[seq, dst : dst + run, col : col + 64])
                                        T.copy(us[:run, :], Sout[seq, dst : dst + run, col : col + 64])
                                        if count > run:
                                            T.copy(uk[run:count, :], Kout[seq, : count - run, col : col + 64])
                                            T.copy(us[run:count, :], Sout[seq, : count - run, col : col + 64])
                            else:
                                # Full FP32 ring state is a contract extension over native API.
                                st = T.max(lo, cu0 + T.max(0, length - slots))
                                en = T.min(hi, Cu[seq + 1])
                                if vid < width // 64 and st < en:
                                    store_to_vf()
                                    read_ring(P, uk, us, tk, ts, gk, gscore, slot, st - lo, en - st, vid * 64, 0)
                                    with T.SimdVF():
                                        for j in T.serial(en - st):
                                            phase = T.cast((p + T.cast(st - cu0 + j, "int64")) % r, "int32")
                                            T.simd.vsts(
                                                us[j, 0], T.simd.vadd(T.simd.vld(us[j, 0]), T.simd.vld(ape[vid // vtiles, phase, 0]))
                                            )
                                    dst = T.cast((p + T.cast(st - cu0, "int64")) % slots, "int32")
                                    run = T.min(en - st, slots - dst)
                                    vf_to_store()
                                    T.copy(uk[:run, :], Kout[seq, dst : dst + run, vid * 64 : vid * 64 + 64])
                                    T.copy(us[:run, :], Sout[seq, dst : dst + run, vid * 64 : vid * 64 + 64])
                                    if en - st > run:
                                        T.copy(uk[run : en - st, :], Kout[seq, : en - st - run, vid * 64 : vid * 64 + 64])
                                        T.copy(us[run : en - st, :], Sout[seq, : en - st - run, vid * 64 : vid * 64 + 64])
                    if r == 128:
                        keep = T.alloc_local((1,), "int32")
                        keep[0] = 0
                        if hi < nt:
                            for b in T.serial(ns):
                                if Cu[b] < hi and hi < Cu[b + 1]:
                                    keep[0] = T.min(hi - Cu[b], T.cast((Past[b] + T.cast(hi - Cu[b], "int64")) % r, "int32"))
                        # Only this unfinished compression block can cross the next boundary.
                        for it in T.serial(T.ceildiv(T.ceildiv(keep[0], 16) * vtiles, nvec)):
                            task = it * nvec + vid
                            offset = task // vtiles * 16
                            count = T.min(16, keep[0] - offset)
                            if vid < nvec and count > 0:
                                store_to_vf()
                                read_ring(P, uk, us, tk, ts, gk, gscore, slot, hi - keep[0] + offset - lo, count, col, 0)
                                vf_to_store()
                                T.copy(
                                    uk[:count, :],
                                    Halo[slot, 0, slots - keep[0] + offset : slots - keep[0] + offset + count, col : col + 64],
                                )
                                T.copy(
                                    us[:count, :],
                                    Halo[slot, 1, slots - keep[0] + offset : slots - keep[0] + offset + count, col : col + 64],
                                )
                    else:
                        # Preserve only the boundary projected rows, not a full-T workspace.
                        if vid < width // 64:
                            store_to_vf()
                            hs = T.max(lo, hi - slots)
                            read_ring(P, uk, us, tk, ts, gk, gscore, slot, hs - lo, hi - hs, vid * 64, 0)
                            vf_to_store()
                            T.copy(uk[: hi - hs, :], Halo[slot, 0, : hi - hs, vid * 64 : vid * 64 + 64])
                            T.copy(us[: hi - hs, :], Halo[slot, 1, : hi - hs, vid * 64 : vid * 64 + 64])
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE2", 4)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 4)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 9 + slot)
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5 + (1 - slot))
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 5 + waves % 2)
                T.ascend_pipe_barrier("PIPE_ALL")

    return compressor
