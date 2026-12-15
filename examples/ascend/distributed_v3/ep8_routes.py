"""EP8 expanded dispatch and rank-local BF16 combine, with 256-row expert alignment."""

import tilelang
import tilelang.ascend.language as T

from ep2_decode import JIT, _combine_sum, _fence

H, N, K, LOCAL, ALIGN = 5120, 64, 6, 48, 256
ROWS = 15360  # align(8*64*6 + 48*(256-1), 256)
# The packet contains 327680 FP8 bytes, 10240 scale bytes, 3072 index
# bytes and 1536 weight bytes. Scale, index and weight views start at
# element 163840 (int16), 42240 (int64) and 85248 (float32), respectively.
STRIDE = 344064  # padded so that every lane sends whole cache lines


@tilelang.jit(**JIT)
def pack():
    @T.prim_func
    def pack_planes(
        x: T.Tensor((327680,), "uint8"),
        sf: T.Tensor((10240,), "uint8"),
        ids: T.Tensor((3072,), "uint8"),
        probs: T.Tensor((1536,), "uint8"),
        tx: T.Tensor((STRIDE,), "uint8"),
        step: T.Tensor((8,), "int64"),
        epoch: T.int64,
    ):
        with T.Kernel(32) as bx:
            scratch = T.alloc_shared((10752,), "uint8")
            if bx == 0:
                step[0] = epoch
            T.copy(x[bx * 10240 : bx * 10240 + 10240], scratch[:10240])
            T.copy(sf[bx * 320 : bx * 320 + 320], scratch[10240:10560])
            T.copy(ids[bx * 96 : bx * 96 + 96], scratch[10560:10656])
            if bx < 16:
                T.copy(probs[bx * 96 : bx * 96 + 96], scratch[10656:10752])
            _fence("MTE2_MTE3")
            T.copy(scratch[:10240], tx[bx * 10240 : bx * 10240 + 10240])
            T.copy(scratch[10240:10560], tx[327680 + bx * 320 : 328000 + bx * 320])
            T.copy(scratch[10560:10656], tx[337920 + bx * 96 : 338016 + bx * 96])
            if bx < 16:
                T.copy(scratch[10656:10752], tx[340992 + bx * 96 : 341088 + bx * 96])

    return pack_planes


@tilelang.jit(**JIT)
def make_layout():
    @T.prim_func
    def layout(
        packet: T.Tensor((8, STRIDE), "uint8"),
        slots: T.Tensor((512, 6), "int32"),
        psum: T.Tensor((48,), "int32"),
        stats: T.Tensor((48,), "int32"),
        weights: T.Tensor((ROWS,), "float32"),
        rank: T.int32,
    ):
        with T.Kernel(1):
            ids = T.view(packet, (8, STRIDE // 8), "int64")
            probs = T.view(packet, (8, STRIDE // 4), "float32")
            # One thread per source token. Its slot is the position returned by
            # the expert counter plus the aligned start of that expert's rows.
            counts = T.alloc_shared((48,), "int32")
            indices = T.alloc_shared((512, 6), "int32")
            for e in T.serial(48):
                counts[e] = 0
            _fence("S_V")
            with T.SimtVF(threads=512):
                t = T.get_thread_binding(0)
                for j in T.unroll(6):
                    expert = T.int32(ids[t // 64, 42240 + t % 64 * 6 + j]) - rank * 48
                    if expert >= 0 and expert < 48:
                        pos = T.alloc_var("int32", T.atomic_add(counts[expert], 1, return_prev=True))
                        indices[t, j] = pos
                    else:
                        indices[t, j] = -1
            _fence("V_S")
            start = T.alloc_var("int32", 0)
            for e in T.serial(48):
                n = counts[e]
                psum[e] = start + n
                stats[e] = stats[e] + n
                counts[e] = start
                start += T.ceildiv(n, 256) * 256
            _fence("S_V")
            with T.SimtVF(threads=512):
                t = T.get_thread_binding(0)
                for j in T.unroll(6):
                    pos = indices[t, j]
                    if pos >= 0:
                        expert = T.int32(ids[t // 64, 42240 + t % 64 * 6 + j]) - rank * 48
                        row = counts[expert] + pos
                        slots[t, j] = row
                        weights[row] = probs[t // 64, 85248 + t % 64 * 6 + j]
                    else:
                        slots[t, j] = -1
            T.ascend_pipe_barrier("PIPE_ALL")

    return layout


@tilelang.jit(**JIT)
def expand():
    @T.prim_func
    def scatter(
        packet: T.Tensor((8, STRIDE), "uint8"),
        slots: T.Tensor((512, 6), "int32"),
        out: T.Tensor((ROWS, H), "uint8"),
        scales: T.Tensor((80, ROWS), "int16"),
    ):
        with T.Kernel(32) as bx:
            sf = T.view(packet, (8, STRIDE // 2), "int16")
            scratch = T.alloc_shared((H,), "uint8")
            for t in T.serial(bx, 512, 32):
                for j in T.serial(6):
                    row = slots[t, j]
                    if row >= 0:
                        at = t % 64 * H
                        T.copy(packet[t // 64, at : at + H], scratch)
                        _fence("MTE2_MTE3")
                        T.copy(scratch, out[row, :])
                        _fence("MTE3_MTE2")
            with T.SimtVF(threads=512):
                tx = T.get_thread_binding(0)
                for q in T.unroll(3):
                    item = tx + q * 512
                    t = item // 80 * 32 + bx
                    col = item % 80
                    if item < 1280:
                        for j in T.unroll(6):
                            row = slots[t, j]
                            if row >= 0:
                                scales[col, row] = sf[t // 64, 163840 + t % 64 * 80 + col]
            T.ascend_pipe_barrier("PIPE_ALL")

    return scatter


@tilelang.jit(**JIT)
def local_sum():
    @T.prim_func
    def reduce_slots(
        y: T.Tensor((ROWS, H), "bfloat16"),
        slots: T.Tensor((512, 6), "int32"),
        tx: T.Tensor((512, H), "bfloat16"),
        step: T.Tensor((8,), "int64"),
        epoch: T.int64,
    ):
        with T.Kernel(32) as bx:
            if bx == 0:
                step[0] = epoch
            scratch = T.alloc_shared((6 * H,), "bfloat16")
            for t in T.serial(bx, 512, 32):
                count = T.alloc_var("int32", 0)
                for j in T.serial(6):
                    row = slots[t, j]
                    if row >= 0:
                        T.copy(y[row, :], scratch[count * H : count * H + H])
                        count += 1
                if count > 0:
                    _fence("MTE2_V")
                    _combine_sum(scratch, count, H)
                    _fence("V_MTE3")
                    T.copy(scratch[:H], tx[t, :])
                    _fence("MTE3_MTE2")

    return reduce_slots


@tilelang.jit(**JIT)
def final_sum():
    @T.prim_func
    def reduce_ranks(
        rx: T.Tensor((8, 64, H), "bfloat16"),
        ids: T.Tensor((64, 6), "int64"),
        bias: T.Tensor((64, H), "bfloat16"),
        out: T.Tensor((64, H), "bfloat16"),
    ):
        with T.Kernel(32) as bx:
            scratch = T.alloc_shared((7 * H,), "bfloat16")
            # The last occurrence of a rank carries the entire BF16 partial.
            # Accumulate in top-k order to match the native rounding order.
            for t in T.serial(bx, 64, 32):
                T.copy(bias[t, :], scratch[:H])
                count = T.alloc_var("int32", 1)
                for j in T.serial(6):
                    p = T.int32(ids[t, j] // 48)
                    last = T.alloc_var("int32", 1)
                    for k in T.serial(j + 1, 6):
                        if ids[t, k] // 48 == p:
                            last = 0
                    if last != 0:
                        T.copy(rx[p, t, :], scratch[count * H : count * H + H])
                        count += 1
                _fence("MTE2_V")
                _combine_sum(scratch, count, H)
                _fence("V_MTE3")
                T.copy(scratch[:H], out[t, :])
                _fence("MTE3_MTE2")

    return reduce_ranks


if __name__ == "__main__":
    for factory in (pack, make_layout, expand, local_sum, final_sum):
        print(len(factory().get_kernel_source()), flush=True)
