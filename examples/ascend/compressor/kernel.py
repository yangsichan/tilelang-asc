"""Compressor forward: shape-specialized TileLang, no host tensor computation.

Projection -> deterministic partial reduction/state/metadata -> stable pooling.
The immutable historical inputs remain live until pooling finishes.
"""

from dataclasses import dataclass

import tilelang.ascend.language as T


@dataclass(frozen=True)
class Config:
    tokens: int
    sequences: int
    hidden: int
    dim: int
    ratio: int
    overlap: int

    def __post_init__(self):
        if self.hidden not in (4096, 7168):
            raise ValueError("hidden must be 4096 or 7168")
        if (self.overlap, self.ratio, self.dim) not in (
            (1, 128, 512),
            (2, 4, 512),
            (2, 4, 128),
        ):
            raise ValueError("unsupported compressor configuration")
        if not 1 <= self.sequences <= min(self.tokens, 4096) or self.tokens > 131072:
            raise ValueError("invalid packed shape")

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
    def splits(self):
        output_tiles = ((self.tokens + 127) // 128) * (self.width // 128)
        return max(1, 28 // output_tiles)

    @property
    def projection_blocks(self):
        return min(28, ((self.tokens + 127) // 128) * (self.width // 128) * self.splits)

    @property
    def pool_groups(self):
        return 4 if self.ratio == 4 else 1

    @property
    def pool_dim(self):
        return 32 if self.ratio == 4 and self.dim == 128 else 64

    @property
    def pool_blocks(self):
        return min(
            56,
            ((self.capacity + self.pool_groups - 1) // self.pool_groups) * (self.dim // self.pool_dim),
        )


def projection(cfg):
    nt, h, width, splits = cfg.tokens, cfg.hidden, cfg.width, cfg.splits
    bm, bn, bk = 128, 128, 256
    mt, nw = (nt + bm - 1) // bm, width // bn
    tasks = mt * nw * splits
    blocks = cfg.projection_blocks
    ksteps = ((h + bk - 1) // bk + splits - 1) // splits

    @T.prim_func
    def projection_kernel(
        X: T.Tensor((nt, h), "bfloat16"),
        Wkv: T.Tensor((width, h), "bfloat16"),
        Ws: T.Tensor((width, h), "bfloat16"),
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            xl = T.alloc_l1((bm, bk), "bfloat16")
            kl = T.alloc_l1((bn, bk), "bfloat16")
            sl = T.alloc_l1((bn, bk), "bfloat16")
            ka = T.alloc_l0c((bm, bn), "float32")
            sa = T.alloc_l0c((bm, bn), "float32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < tasks:
                    split = task % splits
                    col = task // splits % nw
                    row = task // (splits * nw)
                    for step in T.Pipelined(ksteps, num_stages=2):
                        k = (step * splits + split) * bk
                        T.copy(X[row * bm : (row + 1) * bm, k : k + bk], xl)
                        T.copy(Wkv[col * bn : (col + 1) * bn, k : k + bk], kl)
                        T.copy(Ws[col * bn : (col + 1) * bn, k : k + bk], sl)
                        T.gemm(xl, kl, ka, transpose_B=True, clear_accum=step == 0)
                        T.gemm(xl, sl, sa, transpose_B=True, clear_accum=step == 0)
                    T.copy(
                        ka,
                        Pkv[split, row * bm : (row + 1) * bm, col * bn : (col + 1) * bn],
                    )
                    T.copy(
                        sa,
                        Ps[split, row * bm : (row + 1) * bm, col * bn : (col + 1) * bn],
                    )

    return projection_kernel


def reduce_state_metadata(cfg):
    nt, ns, width, slots, ratio, splits = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.slots,
        cfg.ratio,
        cfg.splits,
    )
    tiles, rows = width // 128, 8
    projection_tasks = ((nt + rows - 1) // rows) * tiles
    state_tasks = ns * slots * tiles
    blocks = 56

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(blocks) as bx:
            pk = T.alloc_shared((rows, 128), "float32")
            ps = T.alloc_shared((rows, 128), "float32")
            ak = T.alloc_shared((rows, 128), "float32")
            ass = T.alloc_shared((rows, 128), "float32")
            ape = T.alloc_shared((128,), "float32")
            T.annotate_buffer_versions({pk: 2, ps: 2, ak: 1, ass: 1, ape: 1})
            seq = T.alloc_var("int32")
            lo = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            for it in T.serial((projection_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < projection_tasks:
                    first = task // tiles * rows
                    channel = task % tiles * 128
                    count = T.min(rows, nt - first)
                    with T.SimdVF():
                        for row in T.serial(count):
                            for chunk in T.unroll(2):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(ak[row, chunk * 64], zero)
                                T.simd.vsts(ass[row, chunk * 64], zero)
                    for split in T.Pipelined(splits, num_stages=2):
                        T.copy(
                            Pkv[split, first : first + count, channel : channel + 128],
                            pk[:count, :],
                        )
                        T.copy(
                            Ps[split, first : first + count, channel : channel + 128],
                            ps[:count, :],
                        )
                        with T.SimdVF():
                            for row in T.serial(count):
                                for chunk in T.unroll(2):
                                    offset = chunk * 64
                                    T.simd.vsts(
                                        ak[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ak[row, offset]),
                                            T.simd.vld(pk[row, offset]),
                                        ),
                                    )
                                    T.simd.vsts(
                                        ass[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ass[row, offset]),
                                            T.simd.vld(ps[row, offset]),
                                        ),
                                    )
                    for row in T.serial(count):
                        token = first + row
                        lo = 0
                        hi = ns
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if Cu[mid + 1] <= token:
                                lo = mid + 1
                            else:
                                hi = mid
                        seq = lo
                        pos = Past[seq] + T.cast(token - Cu[seq], "int64")
                        T.copy(
                            Ape[T.cast(pos % ratio, "int32"), channel : channel + 128],
                            ape,
                        )
                        with T.SimdVF():
                            for chunk in T.unroll(2):
                                offset = chunk * 64
                                T.simd.vsts(
                                    ass[row, offset],
                                    T.simd.vadd(
                                        T.simd.vld(ass[row, offset]),
                                        T.simd.vld(ape[offset]),
                                    ),
                                )
                        end = Past[seq] + T.cast(Cu[seq + 1] - Cu[seq], "int64")
                        if end - pos <= slots:
                            slot = T.cast(pos % slots, "int32")
                            T.copy(ak[row, :], Kout[seq, slot, channel : channel + 128])
                            T.copy(ass[row, :], Sout[seq, slot, channel : channel + 128])
                    T.copy(
                        ak[:count, :],
                        Qkv[first : first + count, channel : channel + 128],
                    )
                    T.copy(
                        ass[:count, :],
                        Qs[first : first + count, channel : channel + 128],
                    )
            # Only retained old slots are copied here. Updated slots have their
            # unique writer in the Q producer above; no cross-core Q reads.
            for it in T.serial((state_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < state_tasks:
                    batch = task // (slots * tiles)
                    slot = task // tiles % slots
                    channel = task % tiles * 128
                    end = Past[batch] + T.cast(Cu[batch + 1] - Cu[batch], "int64")
                    last = end - 1 - T.floormod(end - 1 - T.cast(slot, "int64"), slots)
                    if last < Past[batch] or last < 0:
                        T.copy(Kin[batch, slot, channel : channel + 128], pk[0, :])
                        T.copy(Sin[batch, slot, channel : channel + 128], ps[0, :])
                        T.copy(pk[0, :], Kout[batch, slot, channel : channel + 128])
                        T.copy(ps[0, :], Sout[batch, slot, channel : channel + 128])
            # Independent prefix queries avoid a global barrier in this kernel.
            # N=1 in the frozen performance set; large-N throughput is unmeasured.
            with T.SimtVF(threads=128):
                prefix = T.alloc_local((1,), "int32")
                for index in T.Parallel(ns + 1):
                    if index % blocks == bx:
                        prefix[0] = 0
                        for j in T.serial(index):
                            prefix[0] += T.cast((Past[j] % ratio + Cu[j + 1] - Cu[j]) // ratio, "int32")
                        OutCu[index] = prefix[0]
                        if index < ns:
                            PastOut[index] = Past[index] + T.cast(Cu[index + 1] - Cu[index], "int64")

    return reduce_state_kernel


def pool(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, ratio, overlap, capacity = cfg.dim, cfg.ratio, cfg.overlap, cfg.capacity
    groups, dc = cfg.pool_groups, cfg.pool_dim
    dtiles = dim // dc
    tasks = ((capacity + groups - 1) // groups) * dtiles
    blocks = cfg.pool_blocks

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            keys = T.alloc_shared((slots, groups * dc), "float32")
            scores = T.alloc_shared((slots, groups * dc), "float32")
            numerator = T.alloc_shared((groups * dc,), "float32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < tasks:
                    first = task // dtiles * groups
                    dbase = task % dtiles * dc
                    with T.SimdVF():
                        # Invalid capacity groups use finite dummy scores.
                        for q in T.serial(slots):
                            for chunk in T.unroll(groups * dc // 64):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(keys[q, chunk * 64], zero)
                                T.simd.vsts(scores[q, chunk * 64], zero)
                    for g in T.serial(groups):
                        outrow = first + g
                        if outrow < OutCu[ns]:
                            lo = T.alloc_var("int32")
                            hi = T.alloc_var("int32")
                            lo = 0
                            hi = ns
                            while lo < hi:
                                mid = (lo + hi) // 2
                                if OutCu[mid + 1] <= outrow:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            seq = lo
                            localgroup = outrow - OutCu[seq]
                            blockend = (Past[seq] // ratio + 1 + T.cast(localgroup, "int64")) * ratio
                            absolute0 = blockend - slots
                            with T.SimdVF():
                                mask = T.simd.update_mask(dc)
                                minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                                for q in T.serial(slots):
                                    T.simd.vsts(scores[q, g * dc], minus_inf, mask, extent=dc)
                            for part in T.unroll(overlap):
                                qlo, qhi = part * ratio, (part + 1) * ratio
                                channel = dbase + part * dim
                                valid = T.max(T.cast(qlo, "int64"), -absolute0)
                                histend = T.min(T.cast(qhi, "int64"), Past[seq] - absolute0)
                                if valid < histend:
                                    hs = T.cast(valid, "int32")
                                    slot = T.cast((absolute0 + valid) % slots, "int32")
                                    length = T.min(T.cast(histend - valid, "int32"), slots - slot)
                                    T.copy(
                                        Kin[
                                            seq,
                                            slot : slot + length,
                                            channel : channel + dc,
                                        ],
                                        keys[hs : hs + length, g * dc : (g + 1) * dc],
                                    )
                                    T.copy(
                                        Sin[
                                            seq,
                                            slot : slot + length,
                                            channel : channel + dc,
                                        ],
                                        scores[hs : hs + length, g * dc : (g + 1) * dc],
                                    )
                                    rest = T.cast(histend - valid, "int32") - length
                                    if rest > 0:
                                        T.copy(
                                            Kin[seq, :rest, channel : channel + dc],
                                            keys[
                                                hs + length : hs + length + rest,
                                                g * dc : (g + 1) * dc,
                                            ],
                                        )
                                        T.copy(
                                            Sin[seq, :rest, channel : channel + dc],
                                            scores[
                                                hs + length : hs + length + rest,
                                                g * dc : (g + 1) * dc,
                                            ],
                                        )
                                current = T.max(valid, Past[seq] - absolute0)
                                if current < qhi:
                                    begin = T.cast(current, "int32")
                                    token = Cu[seq] + T.cast(absolute0 + current - Past[seq], "int32")
                                    length = qhi - begin
                                    T.copy(
                                        Qkv[
                                            token : token + length,
                                            channel : channel + dc,
                                        ],
                                        keys[begin:qhi, g * dc : (g + 1) * dc],
                                    )
                                    T.copy(
                                        Qs[
                                            token : token + length,
                                            channel : channel + dc,
                                        ],
                                        scores[begin:qhi, g * dc : (g + 1) * dc],
                                    )
                    with T.SimdVF():
                        m = T.simd.alloc_local((1,), "float32")
                        z = T.simd.alloc_local((1,), "float32")
                        v = T.simd.alloc_local((1,), "float32")
                        # Dc32 packs two independent output groups per vector.
                        for chunk in T.unroll(groups * dc // 64):
                            base = chunk * 64
                            m[0] = T.simd.vld(scores[0, base])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, base]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, base]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, base]), weight))
                            T.simd.vsts(
                                numerator[base],
                                T.simd.vdiv(v[0], z[0], precision="exact"),
                            )
                    for g in T.serial(groups):
                        if first + g < OutCu[ns]:
                            T.copy(
                                numerator[g * dc : (g + 1) * dc],
                                Out[first + g, dbase : dbase + dc],
                            )

    return pool_kernel


def _reduce_state_n1_r4(cfg):
    nt, ns, width, slots, ratio, splits = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.slots,
        cfg.ratio,
        cfg.splits,
    )
    tiles, rows = width // 128, 8
    projection_tasks = ((nt + rows - 1) // rows) * tiles
    state_tasks = ns * slots * tiles
    blocks = 56

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(blocks) as bx:
            pk = T.alloc_shared((rows, 128), "float32")
            ps = T.alloc_shared((rows, 128), "float32")
            ak = T.alloc_shared((rows, 128), "float32")
            ass = T.alloc_shared((rows, 128), "float32")
            ape = T.alloc_shared((4, 128), "float32")
            T.annotate_buffer_versions({pk: 2, ps: 2, ak: 1, ass: 1, ape: 1})
            p = Past[0]
            lo = Cu[0]
            hi = Cu[1]
            residue = T.cast(p % 4, "int32")
            end = p + T.cast(hi - lo, "int64")
            for it in T.serial((projection_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < projection_tasks:
                    first = task // tiles * rows
                    channel = task % tiles * 128
                    count = T.min(rows, nt - first)
                    with T.SimdVF():
                        for row in T.serial(count):
                            for chunk in T.unroll(2):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(ak[row, chunk * 64], zero)
                                T.simd.vsts(ass[row, chunk * 64], zero)
                    for split in T.Pipelined(splits, num_stages=2):
                        T.copy(
                            Pkv[split, first : first + count, channel : channel + 128],
                            pk[:count, :],
                        )
                        T.copy(
                            Ps[split, first : first + count, channel : channel + 128],
                            ps[:count, :],
                        )
                        with T.SimdVF():
                            for row in T.serial(count):
                                for chunk in T.unroll(2):
                                    offset = chunk * 64
                                    T.simd.vsts(
                                        ak[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ak[row, offset]),
                                            T.simd.vld(pk[row, offset]),
                                        ),
                                    )
                                    T.simd.vsts(
                                        ass[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ass[row, offset]),
                                            T.simd.vld(ps[row, offset]),
                                        ),
                                    )
                    T.copy(Ape[:, channel : channel + 128], ape)
                    with T.SimdVF():
                        for row in T.serial(count):
                            phase = (residue + first + row - lo) % 4
                            for chunk in T.unroll(2):
                                offset = chunk * 64
                                T.simd.vsts(
                                    ass[row, offset],
                                    T.simd.vadd(
                                        T.simd.vld(ass[row, offset]),
                                        T.simd.vld(ape[phase, offset]),
                                    ),
                                )
                    for row in T.serial(count):
                        pos = p + T.cast(first + row - lo, "int64")
                        if end - pos <= slots:
                            slot = T.cast(pos % slots, "int32")
                            T.copy(ak[row, :], Kout[0, slot, channel : channel + 128])
                            T.copy(ass[row, :], Sout[0, slot, channel : channel + 128])
                    T.copy(
                        ak[:count, :],
                        Qkv[first : first + count, channel : channel + 128],
                    )
                    T.copy(
                        ass[:count, :],
                        Qs[first : first + count, channel : channel + 128],
                    )
            # Only retained old slots are copied here. Updated slots have their
            # unique writer in the Q producer above; no cross-core Q reads.
            for it in T.serial((state_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < state_tasks:
                    batch = task // (slots * tiles)
                    slot = task // tiles % slots
                    channel = task % tiles * 128
                    last = end - 1 - T.floormod(end - 1 - T.cast(slot, "int64"), slots)
                    if last < p or last < 0:
                        T.copy(Kin[batch, slot, channel : channel + 128], pk[0, :])
                        T.copy(Sin[batch, slot, channel : channel + 128], ps[0, :])
                        T.copy(pk[0, :], Kout[batch, slot, channel : channel + 128])
                        T.copy(ps[0, :], Sout[batch, slot, channel : channel + 128])
            # The caller provides distinct metadata outputs. Cache device inputs
            # once per AIV, preserving same-address reuse between invocations.
            if bx == 0:
                with T.SimtVF(threads=128):
                    for _index in T.Parallel(1):
                        OutCu[0] = 0
                        OutCu[1] = (residue + hi - lo) // 4
                        PastOut[0] = end

    return reduce_state_kernel


def _reduce_state_n1_r4_d512(cfg):
    nt, ns, width, slots, ratio, splits = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.slots,
        cfg.ratio,
        cfg.splits,
    )
    tiles, rows = width // 128, 12
    projection_tasks = ((nt + rows - 1) // rows) * tiles
    state_tasks = ns * slots * tiles
    blocks = 56

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(blocks) as bx:
            pk = T.alloc_shared((rows, 128), "float32")
            ps = T.alloc_shared((rows, 128), "float32")
            ak = T.alloc_shared((rows, 128), "float32")
            ass = T.alloc_shared((rows, 128), "float32")
            ape = T.alloc_shared((4, 128), "float32")
            T.annotate_buffer_versions({pk: 2, ps: 2, ak: 1, ass: 1, ape: 1})
            p = Past[0]
            lo = Cu[0]
            hi = Cu[1]
            residue = T.cast(p % 4, "int32")
            end = p + T.cast(hi - lo, "int64")
            for it in T.serial((projection_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < projection_tasks:
                    first = task // tiles * rows
                    channel = task % tiles * 128
                    count = T.min(rows, nt - first)
                    with T.SimdVF():
                        for row in T.serial(count):
                            for chunk in T.unroll(2):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(ak[row, chunk * 64], zero)
                                T.simd.vsts(ass[row, chunk * 64], zero)
                    for split in T.Pipelined(splits, num_stages=2):
                        T.copy(
                            Pkv[split, first : first + count, channel : channel + 128],
                            pk[:count, :],
                        )
                        T.copy(
                            Ps[split, first : first + count, channel : channel + 128],
                            ps[:count, :],
                        )
                        with T.SimdVF():
                            for row in T.serial(count):
                                for chunk in T.unroll(2):
                                    offset = chunk * 64
                                    T.simd.vsts(
                                        ak[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ak[row, offset]),
                                            T.simd.vld(pk[row, offset]),
                                        ),
                                    )
                                    T.simd.vsts(
                                        ass[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ass[row, offset]),
                                            T.simd.vld(ps[row, offset]),
                                        ),
                                    )
                    T.copy(Ape[:, channel : channel + 128], ape)
                    with T.SimdVF():
                        for row in T.serial(count):
                            phase = (residue + first + row - lo) % 4
                            for chunk in T.unroll(2):
                                offset = chunk * 64
                                T.simd.vsts(
                                    ass[row, offset],
                                    T.simd.vadd(
                                        T.simd.vld(ass[row, offset]),
                                        T.simd.vld(ape[phase, offset]),
                                    ),
                                )
                    # Each tile owns its retained suffix, including a suffix
                    # split across rows12 tiles. GM rows retain width stride.
                    start = T.min(count, T.max(0, hi - slots - first))
                    length = count - start
                    if length > 0:
                        pos = p + T.cast(first + start - lo, "int64")
                        slot = T.cast(pos % slots, "int32")
                        n1 = T.min(length, slots - slot)
                        T.copy(
                            ak[start : start + n1, :],
                            Kout[0, slot : slot + n1, channel : channel + 128],
                        )
                        T.copy(
                            ass[start : start + n1, :],
                            Sout[0, slot : slot + n1, channel : channel + 128],
                        )
                        n2 = length - n1
                        if n2 > 0:
                            T.copy(
                                ak[start + n1 : start + length, :],
                                Kout[0, 0:n2, channel : channel + 128],
                            )
                            T.copy(
                                ass[start + n1 : start + length, :],
                                Sout[0, 0:n2, channel : channel + 128],
                            )
                    T.copy(
                        ak[:count, :],
                        Qkv[first : first + count, channel : channel + 128],
                    )
                    T.copy(
                        ass[:count, :],
                        Qs[first : first + count, channel : channel + 128],
                    )
            # Only retained old slots are copied here. Updated slots have their
            # unique writer in the Q producer above; no cross-core Q reads.
            for it in T.serial((state_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < state_tasks:
                    batch = task // (slots * tiles)
                    slot = task // tiles % slots
                    channel = task % tiles * 128
                    last = end - 1 - T.floormod(end - 1 - T.cast(slot, "int64"), slots)
                    if last < p or last < 0:
                        T.copy(Kin[batch, slot, channel : channel + 128], pk[0, :])
                        T.copy(Sin[batch, slot, channel : channel + 128], ps[0, :])
                        T.copy(pk[0, :], Kout[batch, slot, channel : channel + 128])
                        T.copy(ps[0, :], Sout[batch, slot, channel : channel + 128])
            # The caller provides distinct metadata outputs. Cache device inputs
            # once per AIV, preserving same-address reuse between invocations.
            if bx == 0:
                with T.SimtVF(threads=128):
                    for _index in T.Parallel(1):
                        OutCu[0] = 0
                        OutCu[1] = (residue + hi - lo) // 4
                        PastOut[0] = end

    return reduce_state_kernel


def _pool_n1_r4(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, capacity = cfg.dim, cfg.capacity
    groups, dc = cfg.pool_groups, cfg.pool_dim
    dtiles = dim // dc
    tasks = ((capacity + groups - 1) // groups) * dtiles
    blocks = cfg.pool_blocks

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # 64-lane physical rows are initialized even for Dc32 packing.
            uk = T.alloc_shared((2, 20, 64), "float32")
            us = T.alloc_shared((2, 20, 64), "float32")
            keys = T.alloc_shared((slots, groups * dc), "float32")
            scores = T.alloc_shared((slots, groups * dc), "float32")
            numerator = T.alloc_shared((groups * dc,), "float32")
            T.annotate_buffer_versions({uk: 1, us: 1, keys: 1, scores: 1, numerator: 1})
            p = Past[0]
            lo = Cu[0]
            hi = Cu[1]
            end = p + T.cast(hi - lo, "int64")
            outputs = (T.cast(p % 4, "int32") + hi - lo) // 4
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                first = task // dtiles * groups
                if task < tasks and first < outputs:
                    dbase = task % dtiles * dc
                    active = T.min(4, outputs - first)
                    u0 = (p // 4 + 1 + T.cast(first, "int64")) * 4 - 8
                    length = 8 + 4 * (active - 1)
                    with T.SimdVF():
                        zero = T.simd.vdup(0.0, "float32")
                        minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                        for part in T.serial(2):
                            for row in T.serial(20):
                                T.simd.vsts(uk[part, row, 0], zero)
                                T.simd.vsts(us[part, row, 0], minus_inf)
                        # Inactive groups keep finite dummy scores.
                        for q in T.serial(slots):
                            for chunk in T.unroll(groups * dc // 64):
                                T.simd.vsts(keys[q, chunk * 64], zero)
                                T.simd.vsts(scores[q, chunk * 64], zero)
                    for part in T.unroll(2):
                        channel = dbase + part * dim
                        hbegin = T.max(u0, T.int64(0))
                        hend = T.min(u0 + T.cast(length, "int64"), p)
                        if hbegin < hend:
                            offset = T.cast(hbegin - u0, "int32")
                            slot = T.cast(hbegin % 8, "int32")
                            count = T.cast(hend - hbegin, "int32")
                            run = T.min(count, 8 - slot)
                            T.copy(
                                Kin[0, slot : slot + run, channel : channel + dc],
                                uk[part, offset : offset + run, :dc],
                            )
                            T.copy(
                                Sin[0, slot : slot + run, channel : channel + dc],
                                us[part, offset : offset + run, :dc],
                            )
                            rest = count - run
                            if rest > 0:
                                T.copy(
                                    Kin[0, :rest, channel : channel + dc],
                                    uk[part, offset + run : offset + run + rest, :dc],
                                )
                                T.copy(
                                    Sin[0, :rest, channel : channel + dc],
                                    us[part, offset + run : offset + run + rest, :dc],
                                )
                        begin = T.max(u0, p)
                        stop = T.min(u0 + T.cast(length, "int64"), end)
                        if begin < stop:
                            offset = T.cast(begin - u0, "int32")
                            token = lo + T.cast(begin - p, "int32")
                            count = T.cast(stop - begin, "int32")
                            T.copy(
                                Qkv[token : token + count, channel : channel + dc],
                                uk[part, offset : offset + count, :dc],
                            )
                            T.copy(
                                Qs[token : token + count, channel : channel + dc],
                                us[part, offset : offset + count, :dc],
                            )
                    with T.SimdVF():
                        mask = T.simd.update_mask(dc)
                        for g in T.serial(active):
                            for q in T.serial(8):
                                part = q // 4
                                row = 4 * g + q
                                T.simd.vsts(
                                    keys[q, g * dc],
                                    T.simd.vld(uk[part, row, 0]),
                                    mask,
                                    extent=dc,
                                )
                                T.simd.vsts(
                                    scores[q, g * dc],
                                    T.simd.vld(us[part, row, 0]),
                                    mask,
                                    extent=dc,
                                )
                    with T.SimdVF():
                        m = T.simd.alloc_local((1,), "float32")
                        z = T.simd.alloc_local((1,), "float32")
                        v = T.simd.alloc_local((1,), "float32")
                        # Dc32 packs two independent output groups per vector.
                        for chunk in T.unroll(groups * dc // 64):
                            base = chunk * 64
                            m[0] = T.simd.vld(scores[0, base])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, base]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, base]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, base]), weight))
                            T.simd.vsts(
                                numerator[base],
                                T.simd.vdiv(v[0], z[0], precision="exact"),
                            )
                    for g in T.serial(groups):
                        if first + g < outputs:
                            T.copy(
                                numerator[g * dc : (g + 1) * dc],
                                Out[first + g, dbase : dbase + dc],
                            )

    return pool_kernel


def _reduce_state_packed_r4(cfg):
    nt, ns, width, slots, ratio, splits = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.slots,
        cfg.ratio,
        cfg.splits,
    )
    tiles, rows = width // 128, 12
    projection_tasks = ((nt + rows - 1) // rows + ns - 1) * tiles
    state_tasks = ns * slots * tiles
    blocks = 56

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(blocks) as bx:
            pk = T.alloc_shared((rows, 128), "float32")
            ps = T.alloc_shared((rows, 128), "float32")
            ak = T.alloc_shared((rows, 128), "float32")
            ass = T.alloc_shared((rows, 128), "float32")
            ape = T.alloc_shared((4, 128), "float32")
            T.annotate_buffer_versions({pk: 2, ps: 2, ak: 1, ass: 1, ape: 1})
            seq = T.alloc_var("int32")
            chunk_id = T.alloc_var("int32")
            for it in T.serial((projection_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                seq = 0
                chunk_id = task // tiles
                for batch in T.serial(ns):
                    chunks = (Cu[batch + 1] - Cu[batch] + rows - 1) // rows
                    if seq == batch and chunk_id >= chunks:
                        chunk_id -= chunks
                        seq += 1
                if task < projection_tasks and seq < ns:
                    p = Past[seq]
                    lo = Cu[seq]
                    hi = Cu[seq + 1]
                    end = p + T.cast(hi - lo, "int64")
                    residue = T.cast(p % 4, "int32")
                    first = lo + chunk_id * rows
                    channel = task % tiles * 128
                    count = T.min(rows, hi - first)
                    with T.SimdVF():
                        # Full allocated tile initialization avoids a CANN 9.2 dynamic zero-fill VF backend failure.
                        for row in T.serial(rows):
                            for chunk in T.unroll(2):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(ak[row, chunk * 64], zero)
                                T.simd.vsts(ass[row, chunk * 64], zero)
                    for split in T.Pipelined(splits, num_stages=2):
                        T.copy(
                            Pkv[split, first : first + count, channel : channel + 128],
                            pk[:count, :],
                        )
                        T.copy(
                            Ps[split, first : first + count, channel : channel + 128],
                            ps[:count, :],
                        )
                        with T.SimdVF():
                            for row in T.serial(count):
                                for chunk in T.unroll(2):
                                    offset = chunk * 64
                                    T.simd.vsts(
                                        ak[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ak[row, offset]),
                                            T.simd.vld(pk[row, offset]),
                                        ),
                                    )
                                    T.simd.vsts(
                                        ass[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ass[row, offset]),
                                            T.simd.vld(ps[row, offset]),
                                        ),
                                    )
                    T.copy(Ape[:, channel : channel + 128], ape)
                    with T.SimdVF():
                        for row in T.serial(count):
                            phase = (residue + first + row - lo) % 4
                            for chunk in T.unroll(2):
                                offset = chunk * 64
                                T.simd.vsts(
                                    ass[row, offset],
                                    T.simd.vadd(
                                        T.simd.vld(ass[row, offset]),
                                        T.simd.vld(ape[phase, offset]),
                                    ),
                                )
                    # Each tile owns its retained suffix, including a suffix
                    # split across rows12 tiles. GM rows retain width stride.
                    start = T.min(count, T.max(0, hi - slots - first))
                    length = count - start
                    if length > 0:
                        pos = p + T.cast(first + start - lo, "int64")
                        slot = T.cast(pos % slots, "int32")
                        n1 = T.min(length, slots - slot)
                        T.copy(
                            ak[start : start + n1, :],
                            Kout[seq, slot : slot + n1, channel : channel + 128],
                        )
                        T.copy(
                            ass[start : start + n1, :],
                            Sout[seq, slot : slot + n1, channel : channel + 128],
                        )
                        n2 = length - n1
                        if n2 > 0:
                            T.copy(
                                ak[start + n1 : start + length, :],
                                Kout[seq, 0:n2, channel : channel + 128],
                            )
                            T.copy(
                                ass[start + n1 : start + length, :],
                                Sout[seq, 0:n2, channel : channel + 128],
                            )
                    T.copy(
                        ak[:count, :],
                        Qkv[first : first + count, channel : channel + 128],
                    )
                    T.copy(
                        ass[:count, :],
                        Qs[first : first + count, channel : channel + 128],
                    )
            # Only retained old slots are copied here. Updated slots have their
            # unique writer in the Q producer above; no cross-core Q reads.
            for it in T.serial((state_tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < state_tasks:
                    batch = task // (slots * tiles)
                    slot = task // tiles % slots
                    channel = task % tiles * 128
                    p = Past[batch]
                    end = p + T.cast(Cu[batch + 1] - Cu[batch], "int64")
                    last = end - 1 - T.floormod(end - 1 - T.cast(slot, "int64"), slots)
                    if last < p or last < 0:
                        T.copy(Kin[batch, slot, channel : channel + 128], pk[0, :])
                        T.copy(Sin[batch, slot, channel : channel + 128], ps[0, :])
                        T.copy(pk[0, :], Kout[batch, slot, channel : channel + 128])
                        T.copy(ps[0, :], Sout[batch, slot, channel : channel + 128])
            with T.SimtVF(threads=128):
                prefix = T.alloc_local((1,), "int32")
                for index in T.Parallel(ns + 1):
                    if index % blocks == bx:
                        prefix[0] = 0
                        for j in T.serial(index):
                            prefix[0] += T.cast((Past[j] % ratio + Cu[j + 1] - Cu[j]) // ratio, "int32")
                        OutCu[index] = prefix[0]
                        if index < ns:
                            PastOut[index] = Past[index] + T.cast(Cu[index + 1] - Cu[index], "int64")

    return reduce_state_kernel


def _pool_packed_r4(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, capacity = cfg.dim, cfg.capacity
    groups, dc = cfg.pool_groups, cfg.pool_dim
    dtiles = dim // dc
    tasks = ((capacity + groups - 1) // groups + ns - 1) * dtiles
    blocks = cfg.pool_blocks

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # 64-lane physical rows are initialized even for Dc32 packing.
            uk = T.alloc_shared((2, 20, 64), "float32")
            us = T.alloc_shared((2, 20, 64), "float32")
            keys = T.alloc_shared((slots, groups * dc), "float32")
            scores = T.alloc_shared((slots, groups * dc), "float32")
            numerator = T.alloc_shared((groups * dc,), "float32")
            T.annotate_buffer_versions({uk: 1, us: 1, keys: 1, scores: 1, numerator: 1})
            seq = T.alloc_var("int32")
            group_id = T.alloc_var("int32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                seq = 0
                group_id = task // dtiles
                for batch in T.serial(ns):
                    count_out = T.cast((Past[batch] % 4 + Cu[batch + 1] - Cu[batch]) // 4, "int32")
                    chunks = (count_out + groups - 1) // groups
                    if seq == batch and group_id >= chunks:
                        group_id -= chunks
                        seq += 1
                if task < tasks and seq < ns:
                    p = Past[seq]
                    lo = Cu[seq]
                    hi = Cu[seq + 1]
                    end = p + T.cast(hi - lo, "int64")
                    outputs = T.cast((p % 4 + hi - lo) // 4, "int32")
                    first = group_id * groups
                    dbase = task % dtiles * dc
                    active = T.min(4, outputs - first)
                    u0 = (p // 4 + 1 + T.cast(first, "int64")) * 4 - 8
                    length = 8 + 4 * (active - 1)
                    with T.SimdVF():
                        zero = T.simd.vdup(0.0, "float32")
                        minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                        for part in T.serial(2):
                            for row in T.serial(20):
                                T.simd.vsts(uk[part, row, 0], zero)
                                T.simd.vsts(us[part, row, 0], minus_inf)
                        # Inactive groups keep finite dummy scores.
                        for q in T.serial(slots):
                            for chunk in T.unroll(groups * dc // 64):
                                T.simd.vsts(keys[q, chunk * 64], zero)
                                T.simd.vsts(scores[q, chunk * 64], zero)
                    for part in T.unroll(2):
                        channel = dbase + part * dim
                        hbegin = T.max(u0, T.int64(0))
                        hend = T.min(u0 + T.cast(length, "int64"), p)
                        if hbegin < hend:
                            offset = T.cast(hbegin - u0, "int32")
                            slot = T.cast(hbegin % 8, "int32")
                            count = T.cast(hend - hbegin, "int32")
                            run = T.min(count, 8 - slot)
                            T.copy(
                                Kin[seq, slot : slot + run, channel : channel + dc],
                                uk[part, offset : offset + run, :dc],
                            )
                            T.copy(
                                Sin[seq, slot : slot + run, channel : channel + dc],
                                us[part, offset : offset + run, :dc],
                            )
                            rest = count - run
                            if rest > 0:
                                T.copy(
                                    Kin[seq, :rest, channel : channel + dc],
                                    uk[part, offset + run : offset + run + rest, :dc],
                                )
                                T.copy(
                                    Sin[seq, :rest, channel : channel + dc],
                                    us[part, offset + run : offset + run + rest, :dc],
                                )
                        begin = T.max(u0, p)
                        stop = T.min(u0 + T.cast(length, "int64"), end)
                        if begin < stop:
                            offset = T.cast(begin - u0, "int32")
                            token = lo + T.cast(begin - p, "int32")
                            count = T.cast(stop - begin, "int32")
                            T.copy(
                                Qkv[token : token + count, channel : channel + dc],
                                uk[part, offset : offset + count, :dc],
                            )
                            T.copy(
                                Qs[token : token + count, channel : channel + dc],
                                us[part, offset : offset + count, :dc],
                            )
                    with T.SimdVF():
                        mask = T.simd.update_mask(dc)
                        for g in T.serial(active):
                            for q in T.serial(8):
                                part = q // 4
                                row = 4 * g + q
                                T.simd.vsts(
                                    keys[q, g * dc],
                                    T.simd.vld(uk[part, row, 0]),
                                    mask,
                                    extent=dc,
                                )
                                T.simd.vsts(
                                    scores[q, g * dc],
                                    T.simd.vld(us[part, row, 0]),
                                    mask,
                                    extent=dc,
                                )
                    with T.SimdVF():
                        m = T.simd.alloc_local((1,), "float32")
                        z = T.simd.alloc_local((1,), "float32")
                        v = T.simd.alloc_local((1,), "float32")
                        # Dc32 packs two independent output groups per vector.
                        for chunk in T.unroll(groups * dc // 64):
                            base = chunk * 64
                            m[0] = T.simd.vld(scores[0, base])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, base]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, base]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, base]), weight))
                            T.simd.vsts(
                                numerator[base],
                                T.simd.vdiv(v[0], z[0], precision="exact"),
                            )
                    for g in T.serial(groups):
                        if first + g < outputs:
                            T.copy(
                                numerator[g * dc : (g + 1) * dc],
                                Out[OutCu[seq] + first + g, dbase : dbase + dc],
                            )

    return pool_kernel


DIRECT_SPLIT1 = True


def state_metadata_direct(cfg):
    nt, ns, width, slots, ratio = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.slots,
        cfg.ratio,
    )
    tiles, tasks = width // 128, ns * slots * (width // 128)

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((1, nt, width), "float32"),
        Ps: T.Tensor((1, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Kout: T.Tensor((ns, slots, width), "float32"),
        Sout: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int64"),
    ):
        with T.Kernel(56) as bx:
            key = T.alloc_shared((128,), "float32")
            score = T.alloc_shared((128,), "float32")
            ape = T.alloc_shared((128,), "float32")
            for it in T.serial((tasks + 55) // 56):
                task = it * 56 + bx
                if task < tasks:
                    seq = task // (slots * tiles)
                    slot = task // tiles % slots
                    channel = task % tiles * 128
                    p = Past[seq]
                    end = p + T.cast(Cu[seq + 1] - Cu[seq], "int64")
                    last = end - 1 - T.floormod(end - 1 - T.cast(slot, "int64"), slots)
                    if last >= p and last >= 0:
                        token = Cu[seq] + T.cast(last - p, "int32")
                        T.copy(Pkv[0, token, channel : channel + 128], key)
                        T.copy(Ps[0, token, channel : channel + 128], score)
                        phase = T.cast(last % ratio, "int32")
                        T.copy(Ape[phase, channel : channel + 128], ape)
                        with T.SimdVF():
                            for chunk in T.unroll(2):
                                off = chunk * 64
                                T.simd.vsts(
                                    score[off],
                                    T.simd.vadd(T.simd.vld(score[off]), T.simd.vld(ape[off])),
                                )
                    else:
                        T.copy(Kin[seq, slot, channel : channel + 128], key)
                        T.copy(Sin[seq, slot, channel : channel + 128], score)
                    T.copy(key, Kout[seq, slot, channel : channel + 128])
                    T.copy(score, Sout[seq, slot, channel : channel + 128])
            with T.SimtVF(threads=128):
                prefix = T.alloc_local((1,), "int32")
                for index in T.Parallel(ns + 1):
                    if index % 56 == bx:
                        prefix[0] = 0
                        for j in T.serial(index):
                            prefix[0] += T.cast((Past[j] % ratio + Cu[j + 1] - Cu[j]) // ratio, "int32")
                        OutCu[index] = prefix[0]
                        if index < ns:
                            PastOut[index] = Past[index] + T.cast(Cu[index + 1] - Cu[index], "int64")

    return reduce_state_kernel


def _pool_packed_r4_direct(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, capacity = cfg.dim, cfg.capacity
    groups, dc = cfg.pool_groups, cfg.pool_dim
    dtiles = dim // dc
    tasks = ((capacity + groups - 1) // groups + ns - 1) * dtiles
    blocks = cfg.pool_blocks

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Ape: T.Tensor((4, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # 64-lane physical rows are initialized even for Dc32 packing.
            uk = T.alloc_shared((2, 20, 64), "float32")
            us = T.alloc_shared((2, 20, 64), "float32")
            keys = T.alloc_shared((slots, groups * dc), "float32")
            scores = T.alloc_shared((slots, groups * dc), "float32")
            numerator = T.alloc_shared((groups * dc,), "float32")
            T.annotate_buffer_versions({uk: 1, us: 1, keys: 1, scores: 1, numerator: 1})
            ape = T.alloc_shared((4, width + 64), "float32")
            with T.SimdVF():
                zero = T.simd.vdup(0.0, "float32")
                for row in T.serial(4):
                    for chunk in T.unroll((width + 64) // 64):
                        T.simd.vsts(ape[row, chunk * 64], zero)
            T.copy(Ape, ape[:, :width])
            seq = T.alloc_var("int32")
            group_id = T.alloc_var("int32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                seq = 0
                group_id = task // dtiles
                for batch in T.serial(ns):
                    count_out = T.cast((Past[batch] % 4 + Cu[batch + 1] - Cu[batch]) // 4, "int32")
                    chunks = (count_out + groups - 1) // groups
                    if seq == batch and group_id >= chunks:
                        group_id -= chunks
                        seq += 1
                if task < tasks and seq < ns:
                    p = Past[seq]
                    lo = Cu[seq]
                    hi = Cu[seq + 1]
                    end = p + T.cast(hi - lo, "int64")
                    outputs = T.cast((p % 4 + hi - lo) // 4, "int32")
                    first = group_id * groups
                    dbase = task % dtiles * dc
                    active = T.min(4, outputs - first)
                    u0 = (p // 4 + 1 + T.cast(first, "int64")) * 4 - 8
                    length = 8 + 4 * (active - 1)
                    with T.SimdVF():
                        zero = T.simd.vdup(0.0, "float32")
                        minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                        for part in T.serial(2):
                            for row in T.serial(20):
                                T.simd.vsts(uk[part, row, 0], zero)
                                T.simd.vsts(us[part, row, 0], minus_inf)
                        # Inactive groups keep finite dummy scores.
                        for q in T.serial(slots):
                            for chunk in T.unroll(groups * dc // 64):
                                T.simd.vsts(keys[q, chunk * 64], zero)
                                T.simd.vsts(scores[q, chunk * 64], zero)
                    for part in T.unroll(2):
                        channel = dbase + part * dim
                        hbegin = T.max(u0, T.int64(0))
                        hend = T.min(u0 + T.cast(length, "int64"), p)
                        if hbegin < hend:
                            offset = T.cast(hbegin - u0, "int32")
                            slot = T.cast(hbegin % 8, "int32")
                            count = T.cast(hend - hbegin, "int32")
                            run = T.min(count, 8 - slot)
                            T.copy(
                                Kin[seq, slot : slot + run, channel : channel + dc],
                                uk[part, offset : offset + run, :dc],
                            )
                            T.copy(
                                Sin[seq, slot : slot + run, channel : channel + dc],
                                us[part, offset : offset + run, :dc],
                            )
                            rest = count - run
                            if rest > 0:
                                T.copy(
                                    Kin[seq, :rest, channel : channel + dc],
                                    uk[part, offset + run : offset + run + rest, :dc],
                                )
                                T.copy(
                                    Sin[seq, :rest, channel : channel + dc],
                                    us[part, offset + run : offset + run + rest, :dc],
                                )
                        begin = T.max(u0, p)
                        stop = T.min(u0 + T.cast(length, "int64"), end)
                        if begin < stop:
                            offset = T.cast(begin - u0, "int32")
                            token = lo + T.cast(begin - p, "int32")
                            count = T.cast(stop - begin, "int32")
                            T.copy(
                                Qkv[token : token + count, channel : channel + dc],
                                uk[part, offset : offset + count, :dc],
                            )
                            T.copy(
                                Qs[token : token + count, channel : channel + dc],
                                us[part, offset : offset + count, :dc],
                            )
                    with T.SimdVF():
                        mask = T.simd.update_mask(dc)
                        for g in T.serial(active):
                            for q in T.serial(8):
                                part = q // 4
                                row = 4 * g + q
                                T.simd.vsts(
                                    keys[q, g * dc],
                                    T.simd.vld(uk[part, row, 0]),
                                    mask,
                                    extent=dc,
                                )
                                absolute = u0 + T.cast(row, "int64")
                                if absolute >= p and absolute < end:
                                    phase = T.cast(absolute % 4, "int32")
                                    T.simd.vsts(
                                        scores[q, g * dc],
                                        T.simd.vadd(
                                            T.simd.vld(us[part, row, 0]),
                                            T.simd.vld(ape[phase, dbase + part * dim]),
                                        ),
                                        mask,
                                        extent=dc,
                                    )
                                else:
                                    T.simd.vsts(
                                        scores[q, g * dc],
                                        T.simd.vld(us[part, row, 0]),
                                        mask,
                                        extent=dc,
                                    )
                    with T.SimdVF():
                        m = T.simd.alloc_local((1,), "float32")
                        z = T.simd.alloc_local((1,), "float32")
                        v = T.simd.alloc_local((1,), "float32")
                        # Dc32 packs two independent output groups per vector.
                        for chunk in T.unroll(groups * dc // 64):
                            base = chunk * 64
                            m[0] = T.simd.vld(scores[0, base])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, base]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, base]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, base]), weight))
                            T.simd.vsts(
                                numerator[base],
                                T.simd.vdiv(v[0], z[0], precision="exact"),
                            )
                    for g in T.serial(groups):
                        if first + g < outputs:
                            T.copy(
                                numerator[g * dc : (g + 1) * dc],
                                Out[OutCu[seq] + first + g, dbase : dbase + dc],
                            )

    return pool_kernel


def pool_direct(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, ratio, overlap, capacity = cfg.dim, cfg.ratio, cfg.overlap, cfg.capacity
    groups, dc = cfg.pool_groups, cfg.pool_dim
    dtiles = dim // dc
    tasks = ((capacity + groups - 1) // groups) * dtiles
    blocks = cfg.pool_blocks

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int64"),
        Kin: T.Tensor((ns, slots, width), "float32"),
        Sin: T.Tensor((ns, slots, width), "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            keys = T.alloc_shared((slots, groups * dc), "float32")
            scores = T.alloc_shared((slots, groups * dc), "float32")
            ape = T.alloc_shared((ratio, 64), "float32")
            numerator = T.alloc_shared((groups * dc,), "float32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < tasks:
                    first = task // dtiles * groups
                    dbase = task % dtiles * dc
                    with T.SimdVF():
                        # Invalid capacity groups use finite dummy scores.
                        for q in T.serial(slots):
                            for chunk in T.unroll(groups * dc // 64):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(keys[q, chunk * 64], zero)
                                T.simd.vsts(scores[q, chunk * 64], zero)
                    for g in T.serial(groups):
                        outrow = first + g
                        if outrow < OutCu[ns]:
                            lo = T.alloc_var("int32")
                            hi = T.alloc_var("int32")
                            lo = 0
                            hi = ns
                            while lo < hi:
                                mid = (lo + hi) // 2
                                if OutCu[mid + 1] <= outrow:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            seq = lo
                            localgroup = outrow - OutCu[seq]
                            blockend = (Past[seq] // ratio + 1 + T.cast(localgroup, "int64")) * ratio
                            absolute0 = blockend - slots
                            with T.SimdVF():
                                mask = T.simd.update_mask(dc)
                                minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                                for q in T.serial(slots):
                                    T.simd.vsts(scores[q, g * dc], minus_inf, mask, extent=dc)
                            for part in T.unroll(overlap):
                                qlo, qhi = part * ratio, (part + 1) * ratio
                                channel = dbase + part * dim
                                valid = T.max(T.cast(qlo, "int64"), -absolute0)
                                histend = T.min(T.cast(qhi, "int64"), Past[seq] - absolute0)
                                if valid < histend:
                                    hs = T.cast(valid, "int32")
                                    slot = T.cast((absolute0 + valid) % slots, "int32")
                                    length = T.min(T.cast(histend - valid, "int32"), slots - slot)
                                    T.copy(
                                        Kin[
                                            seq,
                                            slot : slot + length,
                                            channel : channel + dc,
                                        ],
                                        keys[hs : hs + length, g * dc : (g + 1) * dc],
                                    )
                                    T.copy(
                                        Sin[
                                            seq,
                                            slot : slot + length,
                                            channel : channel + dc,
                                        ],
                                        scores[hs : hs + length, g * dc : (g + 1) * dc],
                                    )
                                    rest = T.cast(histend - valid, "int32") - length
                                    if rest > 0:
                                        T.copy(
                                            Kin[seq, :rest, channel : channel + dc],
                                            keys[
                                                hs + length : hs + length + rest,
                                                g * dc : (g + 1) * dc,
                                            ],
                                        )
                                        T.copy(
                                            Sin[seq, :rest, channel : channel + dc],
                                            scores[
                                                hs + length : hs + length + rest,
                                                g * dc : (g + 1) * dc,
                                            ],
                                        )
                                current = T.max(valid, Past[seq] - absolute0)
                                if current < qhi:
                                    begin = T.cast(current, "int32")
                                    token = Cu[seq] + T.cast(absolute0 + current - Past[seq], "int32")
                                    length = qhi - begin
                                    T.copy(
                                        Qkv[
                                            token : token + length,
                                            channel : channel + dc,
                                        ],
                                        keys[begin:qhi, g * dc : (g + 1) * dc],
                                    )
                                    T.copy(
                                        Qs[
                                            token : token + length,
                                            channel : channel + dc,
                                        ],
                                        scores[begin:qhi, g * dc : (g + 1) * dc],
                                    )
                                    phase = begin % ratio
                                    T.copy(
                                        Ape[
                                            phase : phase + length,
                                            channel : channel + dc,
                                        ],
                                        ape[:length, :dc],
                                    )
                                    with T.SimdVF():
                                        mask = T.simd.update_mask(dc)
                                        for row in T.serial(length):
                                            T.simd.vsts(
                                                scores[begin + row, g * dc],
                                                T.simd.vadd(
                                                    T.simd.vld(scores[begin + row, g * dc]),
                                                    T.simd.vld(ape[row, 0]),
                                                ),
                                                mask,
                                                extent=dc,
                                            )

                    with T.SimdVF():
                        m = T.simd.alloc_local((1,), "float32")
                        z = T.simd.alloc_local((1,), "float32")
                        v = T.simd.alloc_local((1,), "float32")
                        # Dc32 packs two independent output groups per vector.
                        for chunk in T.unroll(groups * dc // 64):
                            base = chunk * 64
                            m[0] = T.simd.vld(scores[0, base])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, base]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, base]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, base]), weight))
                            T.simd.vsts(
                                numerator[base],
                                T.simd.vdiv(v[0], z[0], precision="exact"),
                            )
                    for g in T.serial(groups):
                        if first + g < OutCu[ns]:
                            T.copy(
                                numerator[g * dc : (g + 1) * dc],
                                Out[first + g, dbase : dbase + dc],
                            )

    return pool_kernel


def programs(cfg):
    if cfg.splits == 1:
        return {
            "projection": projection(cfg),
            "reduce_state": state_metadata_direct(cfg),
            "pool": _pool_packed_r4_direct(cfg) if cfg.ratio == 4 else pool_direct(cfg),
        }
    if cfg.ratio == 4 and cfg.sequences > 1:
        return {
            "projection": projection(cfg),
            "reduce_state": _reduce_state_packed_r4(cfg),
            "pool": _pool_packed_r4(cfg),
        }
    n1_r4 = cfg.sequences == 1 and cfg.ratio == 4
    return {
        "projection": projection(cfg),
        "reduce_state": (_reduce_state_n1_r4_d512(cfg) if cfg.dim == 512 else _reduce_state_n1_r4(cfg))
        if n1_r4
        else reduce_state_metadata(cfg),
        "pool": _pool_n1_r4(cfg) if n1_r4 else pool(cfg),
    }
