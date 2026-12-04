"""Strict FP32 MXFP8 Lightning Indexer prefill kernel (QM3: E8M0 blockscaled GEMM)."""

import tilelang.ascend.language as T

from .selection import compact_topk_pair_simd, pack_ordered_keys


@T.macro
def score_rows_scale_fp8(dots, head_weight, packed, local_row, col, half, tile, ratio):
    """Accumulate 4 query rows x 128 keys in strict FP32 (E8M0 scales folded in GEMM)."""
    lane = 64
    vectors = tile // lane
    m16 = T.simd.pset(16)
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

    neg_xor = T.simd.vdup(T.uint16(65535), "uint16", m16)
    pos_xor = T.simd.vdup(T.uint16(32768), "uint16", m16)
    zero16 = T.simd.vdup(T.uint16(0), "uint16", m16)
    ids = T.simd.alloc_local((vectors,), "int32")
    for j in T.Unroll(vectors, explicit=True):
        ids[j] = T.simd.vci(col + j * lane, "int32")

    for q in T.Unroll(half, explicit=True):
        limit = (local_row + q + 1) // ratio
        for j in T.Unroll(vectors, explicit=True):
            pack_ordered_keys(
                accum[q, j],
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


def prefill_scale_fp8_kernel(batch, rows, keys, ratio, top, launch_blocks):
    """Strict FP32 auto-scheduled MXFP8 Prefill kernel using hardware gemm_blockscaled."""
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
        QS: T.Tensor((batch * rows * 32, 2), "uint16"),
        KS: T.Tensor((batch * keys, 2), "uint16"),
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

                for step in T.serial(active_steps):
                    r_lane = lane0 + (step & 1) * (stride - 1 - 2 * lane0)
                    is_full = T.Cast("int32", (step + 1) * stride <= n_items)
                    rank = step * stride + lane0 + is_full * (r_lane - lane0)
                    batch_id = (block // stride) if split_b else (rank % batch)
                    local_group = groups_per_batch - 1 - (rank if split_b else rank // batch)
                    local_row = local_group * group
                    first_local = local_row + sid * half
                    row = batch_id * rows + local_row

                    packed = T.alloc_shared((half, keys), "uint16")
                    packed_bytes = T.view(packed, shape=(half, keys * 2), dtype="uint8")
                    head_weight = T.alloc_shared((half, 32), "float32")
                    q_l1 = T.alloc_l1((group * 32, 128), "float8_e4m3fn")
                    qsf = T.alloc_l1((group * 32, 2), "uint16")
                    q_l0 = T.alloc_l0a((group * 32, 128), "float8_e4m3fn")
                    q_sf = T.alloc_l0a_sf(q_l0, "uint16")
                    key = T.alloc_l1((tile, 128), "float8_e4m3fn")
                    ksf = T.alloc_l1((tile, 2), "uint16")
                    key_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
                    key_l0_sf = T.alloc_l0b_sf(key_l0, "uint16")
                    prod = T.alloc_l0c((group * 32, tile), "float32")
                    dots = T.alloc_shared((half * 32, tile), "float32")

                    T.copy(Q[row * 32, 0], q_l1, l2_cache_ctrl=q_l2)
                    T.copy(QS[row * 32, 0], qsf, l2_cache_ctrl=q_l2)
                    T.copy(q_l1, q_l0)
                    T.copy(qsf, q_sf)
                    T.annotate_buffer_versions(
                        {
                            key: 2,
                            ksf: 2,
                            key_l0: 2,
                            prod: 2,
                            dots: 2,
                        }
                    )

                    T.copy(W[row + sid * half, 0], head_weight, l2_cache_ctrl=q_l2)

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
                        T.copy(KS[key_off, 0], ksf, l2_cache_ctrl=k_l2)
                        T.copy(key, key_l0)
                        T.copy(ksf, key_l0_sf)
                        T.gemm_blockscaled(
                            q_l0,
                            key_l0,
                            prod,
                            q_sf,
                            key_l0_sf,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(prod, dots, unit_flag_ctrl=3)
                        with T.SimdVF():
                            score_rows_scale_fp8(
                                dots,
                                head_weight,
                                packed,
                                first_local,
                                col,
                                half,
                                tile,
                                ratio,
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
