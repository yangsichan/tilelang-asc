"""Strict FP32 dense causal FP8 Lightning Indexer prefill kernel (QM1)."""

import tilelang.ascend.language as T

from .selection import compact_topk_pair_simd, pack_ordered_keys


@T.macro
def score_rows_f32(
    dots,
    head_weight,
    key_scale,
    packed,
    local_row,
    col,
    ratio,
    half,
    tile,
):
    """Accumulate 4 query rows x 128 keys in strict FP32 and pack BF16 ordered keys."""
    lane = 64
    vectors = tile // lane
    m16 = T.simd.pset(16)
    m32 = T.simd.pset(32)

    scales = T.simd.alloc_local((vectors,), "float32")
    accum = T.simd.alloc_local((half, vectors), "float32")
    for j in T.Unroll(vectors, explicit=True):
        scales[j] = T.simd.vld(key_scale[col + j * lane], "NORM")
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

    neg_xor = T.simd.vdup(T.uint16(65535), "uint16", m16)
    pos_xor = T.simd.vdup(T.uint16(32768), "uint16", m16)
    zero16 = T.simd.vdup(T.uint16(0), "uint16", m16)
    ids = T.simd.alloc_local((vectors,), "int32")
    for j in T.Unroll(vectors, explicit=True):
        ids[j] = T.simd.vci(col + j * lane, "int32")

    for q in T.Unroll(half, explicit=True):
        limit = (local_row + q + 1) // ratio
        for j in T.Unroll(vectors, explicit=True):
            score = T.simd.vmul(accum[q, j], scales[j], m32)
            pack_ordered_keys(
                score,
                packed,
                q,
                col + j * lane,
                ids[j],
                limit,
                neg_xor,
                pos_xor,
                zero16,
                False,
                True,
            )


def prefill_kernel(batch, rows, keys, ratio, top, launch_blocks):
    """Strict FP32 auto-scheduled Prefill kernel (tile=128, dual_copy, exact bad=0)."""
    group = 8
    half = 4
    tile = 128
    assert (top * ratio) % group == 0
    groups_per_batch = rows // group
    short_groups = min(groups_per_batch, (top * ratio) // group)
    active_per_batch = groups_per_batch - short_groups
    total_short = batch * short_groups
    total_active = batch * active_per_batch
    split_b = batch > 1 and launch_blocks >= batch and (launch_blocks % batch == 0)
    k_l2 = "NORMAL_PERS"
    q_l2 = "NOTALLOC_CLEAN"
    o_l2 = "NOTALLOC_PW"

    @T.prim_func
    def main(
        Q: T.Tensor((batch * rows * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((batch * rows, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((batch * rows, 32), "float32"),
        O: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),
    ):
        with T.MixedKernel(launch_blocks) as (block, sid):
            s_blk = launch_blocks - 1 - block
            if total_short > 0:
                short_steps = (total_short + launch_blocks - 1 - s_blk) // launch_blocks
                for s_step in T.Pipelined(
                    short_steps,
                    num_stages=2,
                    annotations={"enable_offset": True},
                ):
                    s_task = s_blk + s_step * launch_blocks
                    b_s = s_task // short_groups
                    lg_s = s_task % short_groups
                    first_s = lg_s * group + sid * half
                    prefix = T.alloc_shared((half, top), "int32")
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        miss = T.simd.vdup(T.int32(-1), "int32", m32)
                        for ch in T.Unroll(top // 64, explicit=True):
                            ids = T.simd.vci(ch * 64, "int32")
                            for g in T.Unroll(half, explicit=True):
                                valid = (first_s + g + 1) // ratio
                                keep = T.simd.vcmps(ids, valid, m32, "lt")
                                T.simd.vsts(
                                    prefix[g, ch * 64],
                                    T.simd.vsel(ids, miss, keep),
                                    m32,
                                    "NORM_B32",
                                )
                    T.copy(prefix, O[b_s, lg_s, sid, 0, 0], l2_cache_ctrl=o_l2)

            if total_active > 0:
                stride = launch_blocks // batch if split_b else launch_blocks
                lane0 = block % stride if split_b else block
                n_items = active_per_batch if split_b else total_active
                active_steps = (n_items + stride - 1 - lane0) // stride
                key_scales = T.alloc_shared((keys,), "float32")
                if batch == 1 or split_b:
                    scale_batch = block // stride if split_b else 0
                    T.copy(KS[scale_batch * keys], key_scales, l2_cache_ctrl=k_l2)

                for step in T.serial(active_steps):
                    r_lane = lane0 + (step & 1) * (stride - 1 - 2 * lane0)
                    is_full = T.Cast("int32", (step + 1) * stride <= n_items)
                    rank = step * stride + lane0 + is_full * (r_lane - lane0)
                    batch_id = (block // stride) if split_b else (rank % batch)
                    local_group = groups_per_batch - 1 - (rank if split_b else rank // batch)
                    local_row = local_group * group
                    first_local = local_row + sid * half
                    row = batch_id * rows + local_row

                    if batch > 1 and not split_b:
                        T.copy(KS[batch_id * keys], key_scales, l2_cache_ctrl=k_l2)

                    packed = T.alloc_shared((half, keys), "uint16")
                    packed_bytes = T.view(packed, shape=(half, keys * 2), dtype="uint8")
                    qs = T.alloc_shared((half, 32), "float32")
                    w = T.alloc_shared((half, 32), "float32")
                    head_weight = T.alloc_shared((half, 32), "float32")
                    q_l1 = T.alloc_l1((group * 32, 128), "float8_e4m3fn")
                    q_l0 = T.alloc_l0a((group * 32, 128), "float8_e4m3fn")
                    key = T.alloc_l1((tile, 128), "float8_e4m3fn")
                    key_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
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

                    T.copy(QS[row + sid * half, 0], qs, l2_cache_ctrl=q_l2)
                    T.copy(W[row + sid * half, 0], w, l2_cache_ctrl=q_l2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_VL32")
                        for g in T.serial(half):
                            sc = T.simd.vmul(
                                T.simd.vld(qs[g, 0], "NORM"),
                                T.simd.vld(w[g, 0], "NORM"),
                                m32,
                            )
                            T.simd.vsts(head_weight[g, 0], sc, m32, "NORM_B32")

                    end = (local_row + group) // ratio
                    if keys > top:  # noqa: SIM102 - compile-time guard around a symbolic condition.
                        if end <= T.ceildiv(end, 256) * 256 - 128:
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                z16 = T.simd.vdup(T.uint16(0), "uint16", m16)
                                pad_col = T.ceildiv(end, 128) * 128
                                for g in T.serial(half):
                                    T.simd.vsts(packed[g, pad_col], z16, m16, "NORM_B16")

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
                            score_rows_f32(
                                dots,
                                head_weight,
                                key_scales,
                                packed,
                                first_local,
                                col,
                                ratio,
                                half,
                                tile,
                            )

                    for pair_idx in T.Pipelined(
                        half // 2,
                        num_stages=2,
                        annotations={"enable_offset": True},
                    ):
                        r0 = pair_idx * 2
                        res16_pair = T.alloc_shared((2, top), "uint16")
                        res_pair = T.alloc_shared((2, top), "int32")
                        max_vis = (first_local + r0 + 2) // ratio
                        compact_topk_pair_simd(
                            packed,
                            packed_bytes,
                            r0,
                            res16_pair,
                            res_pair,
                            max_vis,
                            top,
                        )
                        T.copy(res_pair, O[batch_id, local_group, sid, r0, 0], l2_cache_ctrl=o_l2)

    return main
