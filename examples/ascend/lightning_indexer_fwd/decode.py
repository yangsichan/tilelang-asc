"""Single-kernel L2-optimized FP8 Lightning Indexer decode kernel."""

import tilelang.ascend.language as T

from .selection import (
    compact_topk_merge_simd,
    compact_topk_shard_simd,
    compact_topk_simd,
    pack_ordered_keys,
)


@T.macro
def global_barrier(sid, fid):
    """Cross-core AIV barrier syncing Phase A MTE3 stores before Phase B MTE2 loads."""
    if sid == 0:
        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", fid)
        T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", fid)
    else:
        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", fid)
        T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", fid)


@T.macro
def decode_score_v1_simd(dots, factors, key_scale, dst_packed, vectors):
    """Paired-head FP32 vrelu + vmula and BF16 ordered-key packing."""
    m32 = T.simd.pset(32)
    m16 = T.simd.pset(16)
    accum = T.simd.alloc_local((vectors,), "float32")
    values = T.simd.alloc_local((2, vectors), "float32")
    wv = T.simd.alloc_local((2,), "float32")

    for j in T.Unroll(vectors, explicit=True):
        accum[j] = T.simd.vdup(T.float32(0), "float32", m32)

    for pair in T.serial(16):
        for h in T.Unroll(2, explicit=True):
            head = pair * 2 + h
            wv[h] = T.simd.vld(factors[head], "BRC_B32")
            for j in T.Unroll(vectors, explicit=True):
                values[h, j] = T.simd.vld(dots[head, j * 64], "NORM")
        for h in T.Unroll(2, explicit=True):
            for j in T.Unroll(vectors, explicit=True):
                T.simd.vmula(accum[j], T.simd.vrelu(values[h, j], m32), wv[h], m32)

    neg_xor = T.simd.vdup(T.uint16(65535), "uint16", m16)
    pos_xor = T.simd.vdup(T.uint16(32768), "uint16", m16)
    z16 = T.simd.vdup(T.uint16(0), "uint16", m16)
    for j in T.Unroll(vectors, explicit=True):
        ks = T.simd.vld(key_scale[j * 64], "NORM")
        score = T.simd.vmul(accum[j], ks, m32)
        pack_ordered_keys(
            score,
            dst_packed,
            0,
            j * 64,
            z16,
            0,
            neg_xor,
            pos_xor,
            z16,
            False,
            False,
        )


def decode_fused_kernel(
    batch,
    keys,
    top,
    launch_blocks=36,
    *,
    tile=512,
    pipe_stages=3,
    par_shards=8,
):
    """Fused Decode: 36-AIC split-K + L2 bypass/residency + AIV barrier + parallel Top-K."""
    assert keys % tile == 0 and tile % 128 == 0
    half = tile // 2
    vectors = half // 64
    tiles_per_row = keys // tile
    total_tiles = batch * tiles_per_row
    eff_blocks = min(launch_blocks, total_tiles)
    total_aivs = eff_blocks * 2

    k_l2 = "NOTALLOC_CLEAN" if batch * keys * 132 > 64 * 1024 * 1024 else "NORMAL_PERS"
    q_l2 = "NORMAL_PERS"
    p_l2 = "NORMAL_PERS"
    o_l2 = "NOTALLOC_PW"

    use_par2 = batch < 8 and keys >= 4096 and keys % par_shards == 0 and total_aivs >= batch * par_shards
    shard_len = keys // par_shards if use_par2 else keys
    total_cands = par_shards * top if use_par2 else top
    row_ub_len = max(shard_len, total_cands, half) if use_par2 else max(keys, half)
    key_l0_ver = 1 if tile >= 512 else 2

    @T.prim_func
    def main(
        Q: T.Tensor((batch * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((batch, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((batch, 32), "float32"),
        PackedW: T.Tensor((batch, keys), "uint16"),
        PackedR: T.Tensor((batch, keys), "uint16"),
        CandValW: T.Tensor((batch, par_shards, top), "uint16"),
        CandValR: T.Tensor((batch, par_shards * top), "uint16"),
        CandIdW: T.Tensor((batch, par_shards, top), "uint16"),
        CandIdR: T.Tensor((batch, par_shards * top), "uint16"),
        Output: T.Tensor((batch, top), "int32"),
    ):
        with T.MixedKernel(eff_blocks) as (block, sid):
            aiv_id = block * 2 + sid
            start_t = block * total_tiles // eff_blocks
            end_t = (block + 1) * total_tiles // eff_blocks

            query = T.alloc_l1((32, 128), "float8_e4m3fn")
            query_l0 = T.alloc_l0a((32, 128), "float8_e4m3fn")
            key = T.alloc_l1((tile, 128), "float8_e4m3fn")
            key_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
            products = T.alloc_l0c((32, tile), "float32")
            dots = T.alloc_shared((32, half), "float32")
            key_scale = T.alloc_shared((half,), "float32")
            qs = T.alloc_shared((64,), "float32")
            w = T.alloc_shared((64,), "float32")
            factors = T.alloc_shared((32,), "float32")
            row_buf = T.alloc_shared((1, row_ub_len), "uint16")
            row_bytes = T.view(row_buf, shape=(1, row_ub_len * 2), dtype="uint8")
            T.annotate_buffer_versions(
                {
                    key: 4,
                    key_l0: key_l0_ver,
                    products: 2,
                    dots: 2,
                    key_scale: 2,
                    row_buf: 1,
                }
            )

            r_first = start_t // tiles_per_row
            r_last = (end_t - 1) // tiles_per_row
            for row in T.serial(r_first, r_last + 1):
                t0 = T.max(start_t - row * tiles_per_row, 0)
                t1 = T.min(end_t - row * tiles_per_row, tiles_per_row)
                T.copy(Q[row * 32, 0], query, l2_cache_ctrl=q_l2)
                T.copy(query, query_l0)
                T.copy(QS[row, 0], qs[:32], l2_cache_ctrl=q_l2)
                T.copy(W[row, 0], w[:32], l2_cache_ctrl=q_l2)
                with T.SimdVF():
                    heads = T.simd.pset(32, "PAT_VL32")
                    fac = T.simd.vmul(
                        T.simd.vld(qs[0], "NORM"),
                        T.simd.vld(w[0], "NORM"),
                        heads,
                    )
                    T.simd.vsts(factors[0], fac, heads, "NORM_B32")

                for part in T.Pipelined(
                    t1 - t0,
                    num_stages=pipe_stages,
                    annotations={"enable_offset": True},
                ):
                    col = (t0 + part) * tile
                    subcol = col + sid * half
                    T.copy(K[row * keys + col, 0], key, l2_cache_ctrl=k_l2)
                    T.copy(key, key_l0)
                    T.gemm(
                        query_l0,
                        key_l0,
                        products,
                        transpose_B=True,
                        clear_accum=True,
                        unit_flag_ctrl=3,
                    )
                    T.dual_copy(products, dots, unit_flag_ctrl=3)
                    T.copy(KS[row * keys + subcol], key_scale, l2_cache_ctrl=k_l2)
                    with T.SimdVF():
                        decode_score_v1_simd(dots, factors, key_scale, row_buf, vectors)
                    T.copy(
                        row_buf[0, 0:half],
                        PackedW[row, subcol : subcol + half],
                        l2_cache_ctrl=p_l2,
                    )

            global_barrier(sid, 8)
            res16 = T.alloc_shared((top,), "uint16")
            res32 = T.alloc_shared((top,), "int32")

            if use_par2:
                cand_v = T.alloc_shared((top,), "uint16")
                merge_ids = T.alloc_shared((1, total_cands), "uint16")
                if aiv_id < batch * par_shards:
                    b_id = aiv_id // par_shards
                    s_id = aiv_id % par_shards
                    s_off = s_id * shard_len
                    T.copy(
                        PackedR[b_id, s_off : s_off + shard_len],
                        row_buf[0, 0:shard_len],
                        l2_cache_ctrl=p_l2,
                    )
                    compact_topk_shard_simd(
                        row_buf,
                        row_bytes,
                        s_off,
                        cand_v,
                        merge_ids,
                        shard_len,
                        top,
                    )
                    T.copy(cand_v, CandValW[b_id, s_id, 0:top], l2_cache_ctrl=p_l2)
                    T.copy(merge_ids[0, 0:top], CandIdW[b_id, s_id, 0:top], l2_cache_ctrl=p_l2)

                global_barrier(sid, 9)
                if aiv_id < batch:
                    T.copy(
                        CandValR[aiv_id, 0:total_cands],
                        row_buf[0, 0:total_cands],
                        l2_cache_ctrl=p_l2,
                    )
                    T.copy(
                        CandIdR[aiv_id, 0:total_cands],
                        merge_ids[0, 0:total_cands],
                        l2_cache_ctrl=p_l2,
                    )
                    compact_topk_merge_simd(
                        row_buf,
                        row_bytes,
                        merge_ids,
                        res16,
                        res32,
                        total_cands,
                        top,
                    )
                    T.copy(res32, Output[aiv_id, 0:top], l2_cache_ctrl=o_l2)
            else:
                for b_id in T.serial(aiv_id, batch, total_aivs):
                    T.copy(
                        PackedR[b_id, 0:keys],
                        row_buf[0, 0:keys],
                        l2_cache_ctrl=p_l2,
                    )
                    compact_topk_simd(row_buf, row_bytes, 0, res16, res32, keys, top)
                    T.copy(res32, Output[b_id, 0:top], l2_cache_ctrl=o_l2)

    return main
