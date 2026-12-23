"""Fused EP8 Mega MoE decode for Ascend 950DT (32 Cube cores, two Vector lanes each).

The single MixedKernel dispatches 96 tokens, runs two block-scaled projections
with SwiGLU, adds the shared output to the routed sum, then applies RMSNorm.
All 32 Cube cores and 64 Vector lanes must be able to run concurrently.
Use input_views() to fill a mapped rank window and prepare() once per window.

The activation, quantization and weight layout code is adapted from
voidLitchi/tilelang 90833b7 (MIT, Copyright (c) Tile-AI). See LICENSE.
"""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T

__all__ = ["WORLD", "SIZE", "OUT", "build", "input_views", "pack_weights", "prepare"]


# One shared expert follows the nine local routed experts in every row table.
WORLD, LOCAL_EXPERTS, TOP_K = 8, 9, 8
TOKENS, HIDDEN, INTERMEDIATE = 96, 7168, 3072
EXPERT_ROWS = 128
ROUTED_ROWS = LOCAL_EXPERTS * EXPERT_ROWS
ROWS = ROUTED_ROWS + EXPERT_ROWS
FC1_TILES = 2 * INTERMEDIATE // 256
FC2_TILES = HIDDEN // 256
CORES, DOMAIN_CORES = 32, 16
FC1_PER_DOMAIN, FC2_PER_DOMAIN = FC1_TILES // 2, FC2_TILES // 2
WRITERS = CORES // WORLD

# Byte offsets in the symmetric Stage 4 window. SIZE and OUT are also used
# by the paired benchmark to reserve storage and poison the return plane.
SIZE = 333_447_168
READY_OFFSET, LOCAL_DONE_OFFSET, PROGRESS_OFFSET = 0, 1024, 4096
COUNTS_OFFSET, DONE_OFFSET, DEST_OFFSET, ROUTE_OFFSET = 8192, 12288, 16384, 32768
INBOX_OFFSET = 131_072
INPUT_OFFSET, INPUT_SF_OFFSET = 1_051_136, 1_739_264
IDS_OFFSET, PROBS_OFFSET = 1_760_768, 1_766_912
FC1_INPUT_OFFSET, FC1_SF_OFFSET = 1_769_984, 89_850_368
FC2_INPUT_OFFSET, FC2_SF_OFFSET = 92_719_616, 130_468_352
RESULT_OFFSET, OUT = 131_648_000, 307_808_768

# One progress counter per 128-byte line. The two FC layers publish one
# arrival per column tile. Dispatch publishes one arrival per Cube core.
COUNTER_STRIDE = 32
SHARED_FC2_READY = 3
ROUTED_FC2_BASE = 4  # 4..12
METADATA_READY = 13
FC1_READY_BASE = 16  # 16..25, including the shared expert
PULL_READY_BASE = 26  # 26..29, expert groups ending in 1, 3, 5 and 8
EXPERT_ZERO_READY = 30

# Each source sends a header and two padded tables of 32-bit words.
ROUTES = TOKENS * TOP_K
ROUTING_BYTES = ROUTES * (8 + 4)
HEADER_WORDS = 32
PACKET_WORDS = HEADER_WORDS + 2 * ROUTED_ROWS
PACKET_BYTES = PACKET_WORDS * 4
PACKET_BASE = ROUTING_BYTES // 4  # UB word offset after the ID and probability planes
CODE_BASE = PACKET_BASE + HEADER_WORDS
WEIGHT_BASE = CODE_BASE + ROUTED_ROWS

# The first 192 KiB of each 224 KiB UB form the activation and routing arena.
# The weight producer and final combine need the entire allocation.
UB_BYTES, ARENA_BYTES = 224 * 1024, 192 * 1024
RECORD_BASE, LENGTH_BASE = 36864, 38144  # 32-bit word offsets in the AIV1 arena
TABLE_ENTRIES = ROUTED_ROWS + LOCAL_EXPERTS * WORLD
PEER_TABLE_BASE = 24_000  # int64 elements
# While compacting, the front of the arena contains one slice per source.
# Once the metadata is in GM, pull slots may reuse the compacted table.
INCOMING_CODES = WORLD * HEADER_WORDS
INCOMING_WEIGHTS = INCOMING_CODES + WORLD * EXPERT_ROWS
COMPACT_COUNT = 18_720
COMPACT_CODES = COMPACT_COUNT + 32
COMPACT_WEIGHTS = COMPACT_CODES + EXPERT_ROWS
COMPACT_RANGES = COMPACT_WEIGHTS + EXPERT_ROWS

INPUT_SF_BYTES = HIDDEN // 32
PULL_ROW_BYTES = HIDDEN + INPUT_SF_BYTES
PULL_BASE, RETURN_BASE = 75_776, 65_536  # byte offsets in the AIV1 arena
PULL_SLOTS, RETURN_SLOTS = 6, 4

# Mode 4 uses the high bit to address the second Vector lane. AIV0 and
# Cube exchange three routed weight slots. AIV1 consumes the FC1 result
# and the two FC2 completion tickets at local indices 0, 1 and 2.
FC1_EVENT, FC2_EVENT_BASE = 16, 17


JIT = {
    "target": "ascend",
    "execution_backend": "tvm_ffi",
    "compile_flags": [
        "-std=c++20",
        "--cce-disable-vf-stack-reserved-ubuf",
        "--cce-disable-asc-reserved-ubuf",
        "-mllvm",
        "-enable-hiipu-vf-loop-unroll",
        "-fno-strict-aliasing",
        "-mllvm",
        "-cce-aicore-dcpreload-args=false",
    ],
    "pass_configs": {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
}


@T.macro
def _fence(event):
    T.ascend_set_flag(event, 0)
    T.ascend_wait_flag(event, 0)


@T.macro
def _wait_for_cores(arrival_counts, counter, epoch):
    T.wait_until(arrival_counts[counter * COUNTER_STRIDE], epoch * CORES)


@T.macro
def _publish_arrival(arrival_counts, counter):
    _fence("MTE3_S")
    T.atomic_add(arrival_counts[counter * COUNTER_STRIDE], 1, memory_order="release")


@T.macro
def _send_route_packet(target_rank, rank, window, peer_offsets, arena, epoch):
    # Each sender builds one packet for its target rank. IDs and probabilities
    # are adjacent, so one DMA loads both input planes.
    # 32 words of header + 9 x 128 codes + 9 x 128 FP32 weights.
    words = T.view(arena, (ARENA_BYTES // 4,), "int32")
    probabilities = T.view(arena, (ARENA_BYTES // 4,), "float32")
    T.copy(window[IDS_OFFSET : IDS_OFFSET + ROUTING_BYTES], arena[:ROUTING_BYTES])
    for expert in T.unroll(LOCAL_EXPERTS):
        words[PACKET_BASE + expert] = 0
    _fence("S_V")
    _fence("MTE2_V")
    # Atomic reservations may reorder rows. Store the original top-k
    # slot and token with its weight so the final addition order is fixed.
    with T.SimtVF(threads=512):
        thread = T.get_thread_binding(0)
        for turn in T.unroll(2):
            route_index = turn * 512 + thread
            if route_index < ROUTES:
                expert = words[route_index * 2] - target_rank * LOCAL_EXPERTS
                if expert >= 0 and expert < LOCAL_EXPERTS:
                    slot = T.alloc_var("int32", T.atomic_add(words[PACKET_BASE + expert], 1, return_prev=True))
                    if slot < EXPERT_ROWS:
                        words[CODE_BASE + expert * EXPERT_ROWS + slot] = rank * ROUTES + route_index % TOP_K * TOKENS + route_index // TOP_K
                        probabilities[WEIGHT_BASE + expert * EXPERT_ROWS + slot] = probabilities[2 * ROUTES + route_index]
    _fence("V_MTE3")
    packet_offset = INBOX_OFFSET + rank * PACKET_BYTES
    T.copy(
        arena[ROUTING_BYTES : ROUTING_BYTES + PACKET_BYTES],
        T.remote(window[packet_offset : packet_offset + PACKET_BYTES], peer=target_rank, peer_offsets=peer_offsets),
    )
    # Release joins the preceding remote DMA. The local peer uses the same protocol.
    T.atomic_store(
        T.remote(window[READY_OFFSET + rank * 64 : READY_OFFSET + rank * 64 + 8], peer=target_rank, peer_offsets=peer_offsets),
        epoch,
        memory_order="release",
    )


@T.macro
def _compact_expert_routes(expert, window, arena, counts, destinations, route_weights):
    # Prefix sums preserve the source-rank ordering of each expert's rows.
    records = T.view(arena, (ARENA_BYTES // 4,), "int32")
    probabilities = T.view(arena, (ARENA_BYTES // 4,), "float32")
    packets = T.Buffer((WORLD, PACKET_WORDS), "int32", data=window.data, elem_offset=INBOX_OFFSET // 4)
    header = T.Buffer((WORLD, HEADER_WORDS), "int32", data=arena.data)
    codes = T.Buffer((WORLD, EXPERT_ROWS), "int32", data=arena.data, elem_offset=INCOMING_CODES)
    weight_bits = T.Buffer((WORLD, EXPERT_ROWS), "int32", data=arena.data, elem_offset=INCOMING_WEIGHTS)
    T.copy(packets[:, :HEADER_WORDS], header)
    T.copy(packets[:, HEADER_WORDS + expert * EXPERT_ROWS : HEADER_WORDS + (expert + 1) * EXPERT_ROWS], codes)
    T.copy(
        packets[
            :,
            HEADER_WORDS + ROUTED_ROWS + expert * EXPERT_ROWS : HEADER_WORDS + ROUTED_ROWS + (expert + 1) * EXPERT_ROWS,
        ],
        weight_bits,
    )
    _fence("MTE2_V")
    # One group of 128 lanes per source. Lane 1023 also exports the
    # total count, including the final source even if that source is empty.
    with T.SimtVF(threads=1024):
        thread = T.get_thread_binding(0)
        source = thread // EXPERT_ROWS
        slot = thread % EXPERT_ROWS
        prefix = T.alloc_var("int32", 0)
        for prior in T.unroll(WORLD - 1):
            if source > prior:
                prefix = prefix + records[prior * HEADER_WORDS + expert]
        # The high byte gives the first row, the low byte the row count.
        if slot == 0:
            records[COMPACT_RANGES + source] = prefix * 256 + records[source * HEADER_WORDS + expert]
        if thread == 1023:
            records[COMPACT_COUNT] = prefix + records[(WORLD - 1) * HEADER_WORDS + expert]
        if slot < records[source * HEADER_WORDS + expert]:
            row = prefix + slot
            if row < EXPERT_ROWS:
                records[COMPACT_CODES + row] = records[INCOMING_CODES + source * EXPERT_ROWS + slot]
                probabilities[COMPACT_WEIGHTS + row] = probabilities[INCOMING_WEIGHTS + source * EXPERT_ROWS + slot]
    _fence("V_S")
    counts[expert] = T.uint32(T.min(EXPERT_ROWS, records[COMPACT_COUNT]))
    _fence("V_MTE3")
    T.copy(records[COMPACT_CODES:COMPACT_WEIGHTS], destinations[expert * EXPERT_ROWS : expert * EXPERT_ROWS + EXPERT_ROWS])
    T.copy(
        records[COMPACT_RANGES : COMPACT_RANGES + WORLD],
        destinations[ROUTED_ROWS + expert * WORLD : ROUTED_ROWS + expert * WORLD + WORLD],
    )
    T.copy(
        probabilities[COMPACT_WEIGHTS:COMPACT_RANGES],
        route_weights[expert * EXPERT_ROWS : expert * EXPERT_ROWS + EXPERT_ROWS],
    )


@T.macro
def _pull_expert_rows(start_expert, stop_expert, core, window, peer_offsets, arena, records, lengths, x_fc1, scales_input, arrival_counts):
    # FIX may write the first 64 KiB while pulling. Six pull slots
    # occupy the gap between the FIX output and the routing weights.
    for expert in T.serial(start_expert, stop_expert):
        for row in T.serial(core, T.int32(lengths[LENGTH_BASE + expert]), CORES):
            expert_row = expert * EXPERT_ROWS + row
            code = records[RECORD_BASE + expert_row]
            source_rank = code // (TOKENS * TOP_K)
            token_offset = INPUT_OFFSET + code % TOKENS * HIDDEN
            scale_offset = INPUT_SF_OFFSET + code % TOKENS * INPUT_SF_BYTES
            slot = (expert * 3 + row // CORES) % PULL_SLOTS
            row_offset = PULL_BASE + slot * PULL_ROW_BYTES
            T.ascend_wait_flag("MTE3_MTE2", slot)
            T.copy(
                T.remote(window[token_offset : token_offset + HIDDEN], peer=source_rank, peer_offsets=peer_offsets),
                arena[row_offset : row_offset + HIDDEN],
            )
            T.copy(
                T.remote(
                    window[scale_offset : scale_offset + INPUT_SF_BYTES],
                    peer=source_rank,
                    peer_offsets=peer_offsets,
                ),
                arena[row_offset + HIDDEN : row_offset + PULL_ROW_BYTES],
            )
            T.ascend_set_flag("MTE2_MTE3", slot)
            T.ascend_wait_flag("MTE2_MTE3", slot)
            T.copy(arena[row_offset : row_offset + HIDDEN], x_fc1[expert_row, :])
            T.copy(arena[row_offset + HIDDEN : row_offset + PULL_ROW_BYTES], scales_input[expert_row, :])
            T.ascend_set_flag("MTE3_MTE2", slot)
        if expert == 0:
            _publish_arrival(arrival_counts, EXPERT_ZERO_READY)


@T.macro
def _unpack_fp4(src, dst, packed_offset, stripe_offset):
    # Place each FP4 sign, exponent and mantissa in the FP8 bit positions.
    # pack_weights compensates the exponent bias in the scales.
    with T.SimdVF():
        mask = T.simd.pset(8)
        alternating = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
        right = T.simd.vdup(T.int8(2), "int8")
        keep = T.simd.vdup(T.int8(-100), "int8")
        read = T.simd.make_ubuf_ptr(T.access_ptr(src[packed_offset], "r", extent=32768), "int8")
        for i in range(32):
            # Keep eight converted vectors live before issuing their stores.
            vectors = T.alloc_local((8,), "uint8x256")
            for j in T.unroll(8):
                val, read = T.simd.vld(read, dist="US_B8", post_inc=128)
                bits = T.simd.vand(T.simd.vshr(T.simd.vshl(val, alternating, mask), right, mask), keep, mask)
                vectors[j] = T.reinterpret(bits, "uint8x256")
            for j in T.unroll(8):
                T.simd.vsts(dst[stripe_offset + (i * 8 + j) * 512], vectors[j], mask, dist="NORM_B8")


@T.macro
def _stage_routed_weight(tile, k_size, phase, packed_weight, arena, weight_l1):
    # Two packed slots precede the interleaved FP8 panels and the third
    # follows them. The two FP8 slots alternate 256-byte stripes.
    # Inline modulo expressions give the DMA verifier explicit bounds.
    packed = T.view(arena, (UB_BYTES,), "int8")
    for k_block in T.serial(k_size // 256):
        l1_slot = (phase + k_block) % 3
        expanded_slot = k_block % 2
        packed_slot = (phase + k_block) % 3
        packed_offset = T.Select(packed_slot == 2, ARENA_BYTES, packed_slot * 32768)
        weight_offset = tile * k_size * 128 + k_block * 32768
        T.ascend_wait_flag("V_MTE2", packed_slot)
        T.copy(
            packed_weight[weight_offset : weight_offset + 32768],
            arena[packed_offset : packed_offset + 32768],
            l2_cache_ctrl="NOTALLOC_KEEP",
        )
        T.ascend_set_flag("MTE2_V", packed_slot)
        T.ascend_wait_flag("MTE2_V", packed_slot)
        T.ascend_wait_flag("MTE3_V", expanded_slot)
        _unpack_fp4(packed, arena, packed_offset, 65536 + expanded_slot * 256)
        T.ascend_set_flag("V_MTE2", packed_slot)
        T.ascend_set_flag("V_MTE3", expanded_slot)
        T.ascend_wait_flag("V_MTE3", expanded_slot)
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", l1_slot)
        T.ascend_copy_fp8_stripes(
            weight_l1[(phase + k_block) % 3, 0, 0],
            arena[65536 + (k_block % 2) * 256],
            stripe_bytes=256,
            src_pitch_bytes=512,
        )
        T.ascend_set_flag("MTE3_V", expanded_slot)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", l1_slot)


@T.macro
def _gemm_tile(is_shared, is_fc1, tile, phase, fc2_ticket, state, projection, routed_scales, shared_scales, shared_panel, buffers):
    counts, arrival_counts, epoch = state
    k_size, tile_count, local_input, local_scales, activations, activation_scales = projection
    (
        shared_l1,
        expert_output,
        routed_l1,
        fc1_ub,
        input_l1,
        input_sf_l1,
        weight_sf_l1,
        input_l0,
        weight_l0,
        input_sf_l0,
        weight_sf_l0,
        accumulator,
    ) = buffers

    # Overlap the first weight scale page with dispatch or activation.
    # Shared weights are already packed in NZ. Each K block is one 64 KiB DMA.
    # Routed weights arrive separately from AIV0 in the three-slot L1 ring.
    expert = LOCAL_EXPERTS if is_shared else T.min(LOCAL_EXPERTS - 1, T.max(0, tile // tile_count))
    column = tile % tile_count
    T.ascend_wait_flag("MTE1_MTE2", 3)
    if expert == LOCAL_EXPERTS:
        T.copy(shared_scales[column, :32, :], weight_sf_l1[0, :, :], transpose=True)
    else:
        T.copy(routed_scales[tile, :32, :], weight_sf_l1[0, :, :], transpose=True, l2_cache_ctrl="NOTALLOC_KEEP")
    if is_fc1:
        if expert == 0:
            _wait_for_cores(arrival_counts, EXPERT_ZERO_READY, epoch)
        elif expert < LOCAL_EXPERTS:
            _wait_for_cores(arrival_counts, PULL_READY_BASE + T.min(3, expert // 2), epoch)
    else:
        T.wait_until(arrival_counts[(FC1_READY_BASE + expert) * COUNTER_STRIDE], epoch * FC1_TILES)
    valid_rows = T.if_then_else(
        expert == LOCAL_EXPERTS,
        TOKENS,
        T.max(
            1,
            T.min(EXPERT_ROWS, T.int32(T.atomic_load(counts[T.min(LOCAL_EXPERTS - 1, expert)], memory_order="relaxed"))),
        ),
    )
    row_base = expert * EXPERT_ROWS
    padded_rows = T.min(8, T.max(1, T.ceildiv(valid_rows, 16))) * 16
    for k_block in T.serial(k_size // 256):
        l1_slot = (phase + k_block) % 3
        bank = k_block % 2
        T.ascend_wait_flag("MTE1_MTE2", l1_slot)
        if expert == LOCAL_EXPERTS:
            T.ascend_wait_flag("MTE1_MTE2", 6 + bank)
            T.ascend_copy_gm_to_l1_nz(
                shared_l1[k_block % 2, 0, 0],
                shared_panel[tile % tile_count, k_block % (k_size // 256), 0, 0],
                l2_cache_ctrl="NOTALLOC_KEEP",
            )
        # One double-buffered scale page covers eight 256-wide K blocks.
        # Load only valid rows. FIX discards the padding after the GEMM.
        scale_page = k_block // 8 % 2
        scale_offset = (k_block % 8) * 4
        if k_block % 8 == 0:
            scale_begin = k_block * 4
            scale_count = T.min(32, k_size // 64 - scale_begin)
            if k_block != 0:
                T.ascend_wait_flag("MTE1_MTE2", scale_page + 3)
                if expert == LOCAL_EXPERTS:
                    T.copy(
                        shared_scales[column, scale_begin : scale_begin + scale_count, :],
                        weight_sf_l1[scale_page, :, :scale_count],
                        transpose=True,
                    )
                else:
                    T.copy(
                        routed_scales[tile, scale_begin : scale_begin + scale_count, :],
                        weight_sf_l1[scale_page, :, :scale_count],
                        transpose=True,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
        if is_fc1 and expert == LOCAL_EXPERTS:
            T.copy(local_input[:valid_rows, k_block * 256 : k_block * 256 + 256], input_l1[l1_slot, :valid_rows, :])
        else:
            T.copy(activations[expert, :valid_rows, k_block * 256 : k_block * 256 + 256], input_l1[l1_slot, :valid_rows, :])
        T.ascend_set_flag("MTE2_MTE1", l1_slot)
        if k_block % 8 == 0:
            scale_begin = k_block * 4
            scale_count = T.min(32, k_size // 64 - scale_begin)
            if is_fc1:
                if expert == LOCAL_EXPERTS:
                    T.copy(
                        local_scales[:valid_rows, scale_begin : scale_begin + scale_count],
                        input_sf_l1[scale_page, :valid_rows, :scale_count],
                    )
                else:
                    T.copy(
                        activation_scales[expert, :valid_rows, scale_begin : scale_begin + scale_count],
                        input_sf_l1[scale_page, :valid_rows, :scale_count],
                    )
            else:
                T.copy(
                    activation_scales[scale_begin : scale_begin + scale_count, row_base : row_base + valid_rows],
                    input_sf_l1[scale_page, :valid_rows, :scale_count],
                    transpose=True,
                )
            T.ascend_set_flag("MTE2_MTE1", scale_page + 3)
        T.ascend_wait_flag("MTE2_MTE1", l1_slot)
        T.copy(input_l1[l1_slot, :padded_rows, :], input_l0[bank, :padded_rows, :], l0_pitch=padded_rows // 16)
        if k_block % 8 == 0:
            T.ascend_wait_flag("MTE2_MTE1", scale_page + 3)
        T.copy(input_sf_l1[scale_page, :padded_rows, scale_offset : scale_offset + 4], input_sf_l0[bank, :padded_rows, :])
        T.ascend_set_flag("MTE1_MTE2", l1_slot)
        if expert != LOCAL_EXPERTS:
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", l1_slot)
        T.ascend_wait_flag("M_MTE1", 0)
        for half in T.unroll(2):
            if half == 1:
                T.ascend_wait_flag("M_MTE1", 1)
            half_offset = half * 128
            if expert == LOCAL_EXPERTS:
                T.copy(shared_l1[bank, half_offset : half_offset + 128, :], weight_l0[half, :, :], l0_pitch=8)
            else:
                T.copy(routed_l1[l1_slot, half_offset : half_offset + 128, :], weight_l0[half, :, :], l0_pitch=8)
            T.copy(
                weight_sf_l1[scale_page, half_offset : half_offset + 128, scale_offset : scale_offset + 4],
                weight_sf_l0[half, :, :],
            )
            T.ascend_set_flag("MTE1_M", half)
            T.ascend_wait_flag("MTE1_M", half)
            T.gemm_blockscaled(
                input_l0[bank, :padded_rows, :],
                weight_l0[half, :, :],
                accumulator[half, :padded_rows, :],
                input_sf_l0[bank, :padded_rows, :],
                weight_sf_l0[half, :, :],
                transpose_B=True,
                clear_accum=(k_block == 0),
                unit_flag_ctrl=T.Select(k_block == k_size // 256 - 1, 3, 2),
            )
            T.ascend_set_flag("M_MTE1", half)
            # The first half reserves the FIX destination for both halves.
            if k_block == k_size // 256 - 1:
                if half == 0:
                    if is_fc1:
                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", FC1_EVENT)
                    else:
                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", FC2_EVENT_BASE + fc2_ticket)
                output_column = column * 256 + half * 128
                if is_fc1:
                    T.copy(
                        accumulator[half, :padded_rows, :],
                        fc1_ub[:valid_rows, half * 128 : half * 128 + 128],
                        l0_pitch=padded_rows // 16,
                        sub_blockid=1,
                        unit_flag_ctrl=3,
                    )
                else:
                    T.copy(
                        accumulator[half, :padded_rows, :],
                        expert_output[row_base : row_base + valid_rows, output_column : output_column + 128],
                        l0_pitch=padded_rows // 16,
                        unit_flag_ctrl=3,
                    )
        if expert == LOCAL_EXPERTS:
            T.ascend_set_flag("MTE1_MTE2", 6 + bank)
        else:
            T.ascend_cross_core_set_flag(4, "PIPE_MTE1", l1_slot)
        if k_block % 8 == 7 or k_block == k_size // 256 - 1:
            T.ascend_set_flag("MTE1_MTE2", scale_page + 3)
    if is_fc1:
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", FC1_EVENT)
    else:
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", FC2_EVENT_BASE + fc2_ticket)


@T.macro
def _quant_store_pair(v_vec, row, pair_idx: int, stage, quant_args):
    """Quantize two 32-element MXFP8 blocks and store their UE8M0 scale pair."""
    (
        out_bytes,
        packed_scales,
        mask_f32,
        mask32_f32,
        mask_hi32_f32,
        mask16,
        exp_mask,
        sub8_exp,
        inv_bias,
        hi_idx_u32,
    ) = quant_args
    abs_v = T.reinterpret(T.simd.vabs(v_vec, mask_f32), "uint32x64")
    hi_max = T.simd.vdupv(T.simd.vcmax(abs_v, mask_hi32_f32))
    lo_max = T.simd.vdupv(T.simd.vcmax(abs_v, mask32_f32))
    sel_max = T.simd.vsel(lo_max, hi_max, mask32_f32)
    sel_min = T.simd.vmaxs(sel_max, T.uint32(0x38D1B717), mask_f32)
    sel_adj = T.simd.vadds(sel_min, T.uint32(0x001FFFFF), mask_f32)
    exp_bits = T.simd.vmins(
        T.simd.vsub(T.simd.vand(sel_adj, exp_mask, mask_f32), sub8_exp, mask_f32),
        T.uint32(0x7F000000),
        mask_f32,
    )
    inv_scale = T.reinterpret(T.simd.vsub(inv_bias, exp_bits, mask_f32), "float32x64")
    scaled = T.simd.vmul(v_vec, inv_scale, mask_f32)
    fp8_vec = T.simd.vcvt(scaled, "float8_e4m3fn", mask_f32)
    T.simd.vsts(out_bytes[stage, row, pair_idx * 64], fp8_vec, mask_f32, "PK4_B32")
    e_sh = T.simd.vshrs(exp_bits, 23, mask_f32)
    e_hi = T.simd.vselr(e_sh, hi_idx_u32)
    sf_pk, _unused = T.simd.vintlv(T.reinterpret(e_sh, "uint8x256"), T.reinterpret(e_hi, "uint8x256"))
    T.simd.vsts(packed_scales[256 + stage * 256 + pair_idx * 128 + row], T.reinterpret(sf_pk, "int16x128"), mask16, "ONEPT_B16")


@T.macro
def _swiglu_quantize(
    ub_accum,
    stage,
    route_weights,
    packed_scales,
    valid_rows,
    clamp,
    apply_weight: bool,
):
    """In-place SwiGLU + optional route weight + 1x32 MXFP8 quantization.

    Keep four vectors in flight across exponential and division instructions.
    Pack the FP8 rows and their UE8M0 scale pairs directly into UB.
    """
    with T.SimdVF():
        out_bytes = T.view(ub_accum, (2, 512, 128), dtype="uint8")
        mask_f32 = T.simd.pset(32)
        mask32_f32 = T.simd.pset(32, "PAT_VL32")
        mask_hi32_f32 = T.simd.pnot(mask32_f32, mask_f32)
        mask16 = T.simd.pset(16)

        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        zero_f32 = T.reinterpret(zero_bf16, "float32x64")
        exp_mask = T.simd.vdup(T.uint32(0x7F800000), "uint32")
        sub8_exp = T.simd.vdup(T.uint32(0x04000000), "uint32")
        inv_bias = T.simd.vdup(T.uint32(0x7F000000), "uint32")
        hi_idx_u32 = T.simd.vadds(T.reinterpret(T.simd.vci(0, "int32"), "uint32x64"), T.uint32(32), mask32_f32)
        gate_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_accum[stage, 0, 0], "r", extent=32768), "bfloat16")
        up_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_accum[stage, 0, 128], "r", extent=32640), "bfloat16")
        if apply_weight:
            rw_ptr = T.simd.make_ubuf_ptr(T.access_ptr(route_weights[0], "r", extent=128), "float32")

        for row_pair in T.serial((valid_rows + 1) // 2):
            r0 = row_pair * 2
            r1 = r0 + 1

            # Odd row counts use one padding row. Only valid rows are stored to GM.
            g_bf16_0, gate_ptr = T.simd.vld(gate_ptr, post_inc=256)
            u_bf16_0, up_ptr = T.simd.vld(up_ptr, post_inc=256)
            g_bf16_1, gate_ptr = T.simd.vld(gate_ptr, post_inc=256)
            u_bf16_1, up_ptr = T.simd.vld(up_ptr, post_inc=256)
            g0_raw, g1_raw = T.simd.vintlv(zero_bf16, g_bf16_0)
            u0_raw, u1_raw = T.simd.vintlv(zero_bf16, u_bf16_0)
            g2_raw, g3_raw = T.simd.vintlv(zero_bf16, g_bf16_1)
            u2_raw, u3_raw = T.simd.vintlv(zero_bf16, u_bf16_1)

            # Issue the four exponentials before consuming any result.
            g0 = T.simd.vmins(T.reinterpret(g0_raw, "float32x64"), clamp, mask_f32)
            u0 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u0_raw, "float32x64"), clamp, mask_f32), -clamp, mask_f32)
            e0 = T.simd.vexpdif(zero_f32, g0, mask_f32)

            g1 = T.simd.vmins(T.reinterpret(g1_raw, "float32x64"), clamp, mask_f32)
            u1 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u1_raw, "float32x64"), clamp, mask_f32), -clamp, mask_f32)
            e1 = T.simd.vexpdif(zero_f32, g1, mask_f32)

            g2 = T.simd.vmins(T.reinterpret(g2_raw, "float32x64"), clamp, mask_f32)
            u2 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u2_raw, "float32x64"), clamp, mask_f32), -clamp, mask_f32)
            e2 = T.simd.vexpdif(zero_f32, g2, mask_f32)

            g3 = T.simd.vmins(T.reinterpret(g3_raw, "float32x64"), clamp, mask_f32)
            u3 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u3_raw, "float32x64"), clamp, mask_f32), -clamp, mask_f32)
            e3 = T.simd.vexpdif(zero_f32, g3, mask_f32)

            # Interleave the four divisions, then apply one route weight per row.
            e0 = T.simd.vadds(e0, T.float32(1.0), mask_f32)
            e1 = T.simd.vadds(e1, T.float32(1.0), mask_f32)
            e2 = T.simd.vadds(e2, T.float32(1.0), mask_f32)
            e3 = T.simd.vadds(e3, T.float32(1.0), mask_f32)
            q0 = T.simd.vdiv(g0, e0, mask_f32, precision="ftz_true")
            q1 = T.simd.vdiv(g1, e1, mask_f32, precision="ftz_true")
            q2 = T.simd.vdiv(g2, e2, mask_f32, precision="ftz_true")
            q3 = T.simd.vdiv(g3, e3, mask_f32, precision="ftz_true")
            v0 = T.simd.vmul(q0, u0, mask_f32)
            v1 = T.simd.vmul(q1, u1, mask_f32)
            v2 = T.simd.vmul(q2, u2, mask_f32)
            v3 = T.simd.vmul(q3, u3, mask_f32)
            if apply_weight:
                w0, rw_ptr = T.simd.vld(rw_ptr, "BRC_B32", post_inc=1)
                w1, rw_ptr = T.simd.vld(rw_ptr, "BRC_B32", post_inc=1)
                v0 = T.simd.vmul(v0, w0, mask_f32)
                v1 = T.simd.vmul(v1, w0, mask_f32)
                v2 = T.simd.vmul(v2, w1, mask_f32)
                v3 = T.simd.vmul(v3, w1, mask_f32)

            quant_args = (
                out_bytes,
                packed_scales,
                mask_f32,
                mask32_f32,
                mask_hi32_f32,
                mask16,
                exp_mask,
                sub8_exp,
                inv_bias,
                hi_idx_u32,
            )
            _quant_store_pair(v0, r0, 0, stage, quant_args)
            _quant_store_pair(v1, r0, 1, stage, quant_args)
            _quant_store_pair(v2, r1, 0, stage, quant_args)
            _quant_store_pair(v3, r1, 1, stage, quant_args)


@T.macro
def _store_activation(tile, arrival_counts, counts, route_weights, arena, x_fc2, scales_fc2, clamp):
    local_weights = T.Buffer((128,), "float32", data=arena.data, elem_offset=32768)
    packed_scales = T.Buffer((768,), "int16", data=arena.data, elem_offset=65536)
    fc1_values = T.Buffer((2, 128, 256), "bfloat16", data=arena.data)
    quantized = T.view(arena, (1536, 128), "uint8")
    expert = T.min(LOCAL_EXPERTS, T.max(0, tile // FC1_TILES))
    column = tile % FC1_TILES
    row_base = expert * EXPERT_ROWS
    valid_rows = T.if_then_else(
        expert == LOCAL_EXPERTS,
        TOKENS,
        T.max(
            1,
            T.min(EXPERT_ROWS, T.int32(T.atomic_load(counts[T.min(LOCAL_EXPERTS - 1, expert)], memory_order="relaxed"))),
        ),
    )
    if expert != LOCAL_EXPERTS:
        T.copy(route_weights[row_base : row_base + valid_rows], local_weights[:valid_rows])
        _fence("MTE2_V")
    T.ascend_cross_core_wait_flag(4, "PIPE_V", 0)
    if expert == LOCAL_EXPERTS:
        _swiglu_quantize(fc1_values, 0, local_weights, packed_scales, valid_rows, clamp, False)
    else:
        _swiglu_quantize(fc1_values, 0, local_weights, packed_scales, valid_rows, clamp, True)
    # Write through both planes before releasing the FC2 input.
    _fence("V_MTE3")
    T.copy(
        quantized[:valid_rows, :],
        x_fc2[row_base : row_base + valid_rows, column * 128 : column * 128 + 128],
        l2_cache_ctrl="WTS_FV",
    )
    for part in T.unroll(2):
        scale_index = 256 + part * 128
        T.copy(
            packed_scales[scale_index : scale_index + valid_rows],
            scales_fc2[column * 2 + part, row_base : row_base + valid_rows],
            l2_cache_ctrl="WTS_FV",
        )
    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", FC1_EVENT)
    # The pull ring uses events 0..5. The return ring reuses 0..3.
    T.ascend_set_flag("MTE3_MTE2", 6)
    T.ascend_wait_flag("MTE3_MTE2", 6)
    _publish_arrival(arrival_counts, FC1_READY_BASE + expert)


@T.macro
def _return_expert_rows(expert, core, rank, window, peer_offsets, arena, records, result_bytes, arrival_counts, epoch):
    # UB [0,64 KiB) is reserved for a concurrent FC1 FIX write.
    # Four 14 KiB return slots occupy [64,120 KiB). Routing weights
    # and activation scales live at 128 KiB, the route table at 144 KiB.
    T.wait_until(
        arrival_counts[(ROUTED_FC2_BASE + T.min(LOCAL_EXPERTS - 1, T.max(0, expert))) * COUNTER_STRIDE],
        epoch * FC2_TILES,
    )
    # The dispatch table is ordered by source rank within each expert.
    # Read the saved prefix and count, never the reusable packet inbox.
    target_rank = (rank + core % WORLD) % WORLD
    packed_range = records[RECORD_BASE + ROUTED_ROWS + expert * WORLD + target_rank]
    begin = packed_range // 256
    count = packed_range % 256
    sent = T.alloc_var("int32", 0)
    for offset in T.serial(count):
        row = begin + offset
        expert_row = expert * EXPERT_ROWS + row
        code = records[RECORD_BASE + expert_row]
        # code = source * 768 + topk_slot * 96 + token.
        # All routes of one token on this rank go through the same writer.
        if code % WRITERS == core // WORLD:
            return_offset = OUT + code % (TOP_K * TOKENS) * (HIDDEN * 2)
            slot = sent % RETURN_SLOTS
            sent = sent + 1
            slot_offset = RETURN_BASE + slot * (HIDDEN * 2)
            T.ascend_wait_flag("MTE3_MTE2", slot)
            T.copy(result_bytes[expert_row, :], arena[slot_offset : slot_offset + HIDDEN * 2])
            T.ascend_set_flag("MTE2_MTE3", slot)
            T.ascend_wait_flag("MTE2_MTE3", slot)
            T.copy(
                arena[slot_offset : slot_offset + HIDDEN * 2],
                T.remote(
                    window[return_offset : return_offset + HIDDEN * 2],
                    peer=target_rank,
                    peer_offsets=peer_offsets,
                ),
                l2_cache_ctrl="NOTALLOC_CI",
            )
            T.ascend_set_flag("MTE3_MTE2", slot)


@T.macro
def _sum_routed_half(route_rows, partial_sum, half):
    with T.SimdVF():
        m32 = T.simd.pset(32)
        zero = T.simd.vdup(T.bfloat16(0), "bfloat16")
        for j in T.serial(HIDDEN // 256):
            first_lo, first_hi = T.simd.vintlv(zero, T.simd.vld(route_rows[half * TOP_K * (HIDDEN // 2) + j * 128]))
            lo = T.alloc_var("float32x64", init=T.reinterpret(first_lo, "float32x64"))
            hi = T.alloc_var("float32x64", init=T.reinterpret(first_hi, "float32x64"))
            for i in T.unroll(TOP_K - 1):
                row = T.simd.vld(route_rows[(half * TOP_K + i + 1) * (HIDDEN // 2) + j * 128])
                a, b = T.simd.vintlv(zero, row)
                lo = T.simd.vadd(lo, T.reinterpret(a, "float32x64"), m32)
                hi = T.simd.vadd(hi, T.reinterpret(b, "float32x64"), m32)

            T.simd.vsts(partial_sum[half * (HIDDEN // 2) + j * 128], lo, m32, dist="NORM_B32")
            T.simd.vsts(partial_sum[half * (HIDDEN // 2) + j * 128 + 64], hi, m32, dist="NORM_B32")


@T.macro
def _add_shared_and_normalize(partial_sum, shared_row, output, rms_weight, epsilon):
    with T.SimdVF():
        m32 = T.simd.pset(32)
        m16 = T.simd.pset(16)
        zero = T.simd.vdup(T.bfloat16(0), "bfloat16")
        squares = T.alloc_var("float32x64", init=T.simd.vdup(0.0, "float32"))
        for j in T.serial(HIDDEN // 128):
            a, b = T.simd.vintlv(zero, T.simd.vld(shared_row[j * 128]))
            lo = T.simd.vadd(T.simd.vld(partial_sum[j * 128]), T.reinterpret(a, "float32x64"), m32)
            hi = T.simd.vadd(T.simd.vld(partial_sum[j * 128 + 64]), T.reinterpret(b, "float32x64"), m32)
            # Stage 4 rounds the sum before computing squares. Keep the same
            # 64 independent accumulators and the low-then-high add order.
            out_lo = T.simd.vcvt(lo, "bfloat16", m32)
            out_hi = T.simd.vcvt(hi, "bfloat16", m32)
            T.simd.vsts(output[j * 128], out_lo, m32, dist="PK_B32")
            T.simd.vsts(output[j * 128 + 64], out_hi, m32, dist="PK_B32")
            x = T.simd.vcvt(out_lo, "float32", m16)
            y = T.simd.vcvt(out_hi, "float32", m16)
            squares = T.simd.vadd(squares, T.simd.vmul(x, x, m32), m32)
            squares = T.simd.vadd(squares, T.simd.vmul(y, y, m32), m32)

        total = T.simd.vdupv(T.simd.vcadd(squares, m32), m32)
        mean = T.simd.vmuls(total, T.float32(1.0 / HIDDEN), m32)
        rms = T.simd.vsqrt(T.simd.vadds(mean, epsilon, m32), m32, precision="ftz_true")
        inv = T.simd.vdiv(T.simd.vdup(1.0, "float32"), rms, m32, precision="ftz_true")
        T.simd.mem_bar("VST_VLD")
        for j in T.serial(HIDDEN // 128):
            v0, v1 = T.simd.vintlv(zero, T.simd.vld(output[j * 128]))
            w0, w1 = T.simd.vintlv(zero, T.simd.vld(rms_weight[j * 128]))
            norm0 = T.simd.vmul(T.reinterpret(v0, "float32x64"), inv, m32)
            norm1 = T.simd.vmul(T.reinterpret(v1, "float32x64"), inv, m32)
            value0 = T.simd.vmul(norm0, T.reinterpret(w0, "float32x64"), m32)
            value1 = T.simd.vmul(norm1, T.reinterpret(w1, "float32x64"), m32)
            T.simd.vsts(output[j * 128], T.simd.vcvt(value0, "bfloat16", m32), m32, dist="PK_B32")
            T.simd.vsts(output[j * 128 + 64], T.simd.vcvt(value1, "bfloat16", m32), m32, dist="PK_B32")


@T.macro
def _wait_for_writer(local_done, remote_done, rank, epoch, source_rank, writer):
    if source_rank == rank:
        T.wait_until(local_done[writer * COUNTER_STRIDE], epoch)
    else:
        T.wait_until(remote_done[(source_rank * WRITERS + writer) * 16], epoch, cond="eq")


@T.macro
def _combine_tokens(token, window, arena, expert_output, output, rms_weight, arrival_counts, epoch, rank):
    local_done = T.Buffer((WORLD * COUNTER_STRIDE,), "uint32", data=window.data, elem_offset=LOCAL_DONE_OFFSET // 4)
    remote_done = T.Buffer((WORLD * WRITERS * 16,), "uint64", data=window.data, elem_offset=DONE_OFFSET // 8)
    returns = T.Buffer((TOP_K, TOKENS * HIDDEN), "bfloat16", data=window.data, elem_offset=OUT // 2)
    route_tiles = T.Buffer((2, TOP_K, HIDDEN // 2), "bfloat16", data=arena.data)
    route_rows = T.Buffer((TOP_K * HIDDEN,), "bfloat16", data=arena.data)
    out0 = T.Buffer((HIDDEN,), "bfloat16", data=arena.data)
    out1 = T.Buffer((HIDDEN,), "bfloat16", data=arena.data, elem_offset=HIDDEN)
    shared_0 = T.Buffer((HIDDEN,), "bfloat16", data=arena.data, elem_offset=8 * HIDDEN)
    shared_1 = T.Buffer((HIDDEN,), "bfloat16", data=arena.data, elem_offset=9 * HIDDEN)
    weight_ub = T.Buffer((HIDDEN,), "bfloat16", data=arena.data, elem_offset=10 * HIDDEN)
    partial_0 = T.Buffer((HIDDEN,), "float32", data=arena.data, elem_offset=11 * HIDDEN // 2)
    partial_1 = T.Buffer((HIDDEN,), "float32", data=arena.data, elem_offset=13 * HIDDEN // 2)
    # Keep the input ids outside the partials, route rows and output rows.
    ids = T.Buffer((TOKENS, TOP_K), "int64", data=window.data, elem_offset=IDS_OFFSET // 8)
    local_ids = T.Buffer((16,), "int64", data=arena.data, elem_offset=15 * HIDDEN // 4)
    T.copy(ids[token, :], local_ids[:8])
    if token < CORES:
        T.copy(ids[token + 2 * CORES, :], local_ids[8:16])
    T.copy(rms_weight, weight_ub)
    _fence("MTE2_S")
    # Each DONE covers one (source rank, token % WRITERS) pair.
    # Tokens i and i + 64 have identical classes, so AIV0 can reuse acquires.
    # Queue the first four routes while waiting for sources of the last four.
    # The per-half MTE2_V events cover both batches and preserve FP32 order.
    acquired = T.alloc_var("int32", 0)
    for j in T.unroll(4):
        source_rank = T.int32(local_ids[j]) // LOCAL_EXPERTS
        bit = T.int32(1) << source_rank
        if acquired & bit == 0:
            _wait_for_writer(local_done, remote_done, rank, epoch, source_rank, token % WRITERS)
            acquired = acquired | bit
    for half in T.unroll(2):
        half_start = token * HIDDEN + half * (HIDDEN // 2)
        T.copy(returns[:4, half_start : half_start + HIDDEN // 2], route_tiles[half, :4, :], l2_cache_ctrl="NOTALLOC_KEEP")
    for j in T.unroll(4):
        source_rank = T.int32(local_ids[4 + j]) // LOCAL_EXPERTS
        bit = T.int32(1) << source_rank
        if acquired & bit == 0:
            _wait_for_writer(local_done, remote_done, rank, epoch, source_rank, token % WRITERS)
            acquired = acquired | bit
    for half in T.unroll(2):
        half_start = token * HIDDEN + half * (HIDDEN // 2)
        T.copy(
            returns[4:8, half_start : half_start + HIDDEN // 2],
            route_tiles[half, 4:8, :],
            l2_cache_ctrl="NOTALLOC_KEEP",
        )
        T.ascend_set_flag("MTE2_V", half)
    for half in T.unroll(2):
        T.ascend_wait_flag("MTE2_V", half)
        _sum_routed_half(route_rows, partial_0, half)
        if token < CORES:
            T.ascend_set_flag("V_MTE2", half)
    if token < CORES:
        for j in T.unroll(TOP_K):
            second_source = T.int32(local_ids[8 + j]) // LOCAL_EXPERTS
            second_bit = T.int32(1) << second_source
            if acquired & second_bit == 0:
                _wait_for_writer(local_done, remote_done, rank, epoch, second_source, token % WRITERS)
                acquired = acquired | second_bit
        for half in T.unroll(2):
            second_start = (token + 2 * CORES) * HIDDEN + half * (HIDDEN // 2)
            T.ascend_wait_flag("V_MTE2", half)
            T.copy(
                returns[:, second_start : second_start + HIDDEN // 2],
                route_tiles[half, :, :],
                l2_cache_ctrl="NOTALLOC_KEEP",
            )
            T.ascend_set_flag("MTE2_V", half)
        for half in T.unroll(2):
            T.ascend_wait_flag("MTE2_V", half)
            _sum_routed_half(route_rows, partial_1, half)
    T.wait_until(arrival_counts[SHARED_FC2_READY * COUNTER_STRIDE], epoch * FC2_TILES)
    T.copy(expert_output[ROUTED_ROWS + token, :], shared_0, l2_cache_ctrl="NOTALLOC_KEEP")
    T.ascend_set_flag("MTE2_V", 0)
    if token < CORES:
        T.copy(expert_output[ROUTED_ROWS + token + 2 * CORES, :], shared_1, l2_cache_ctrl="NOTALLOC_KEEP")
        T.ascend_set_flag("MTE2_V", 1)
    T.ascend_pipe_barrier("PIPE_V")
    T.ascend_wait_flag("MTE2_V", 0)
    _add_shared_and_normalize(partial_0, shared_0, out0, weight_ub, T.float32(1e-6))
    _fence("V_MTE3")
    T.copy(out0, output[token, :])
    if token < CORES:
        T.ascend_wait_flag("MTE2_V", 1)
        _add_shared_and_normalize(partial_1, shared_1, out1, weight_ub, T.float32(1e-6))
        _fence("V_MTE3")
        T.copy(out1, output[token + 2 * CORES, :])
    _fence("MTE3_MTE2")
    # Retire every sender, including those with no rows for this card.
    # Only then can the stream launch the next epoch in the same window.
    if token < CORES:
        _wait_for_writer(local_done, remote_done, rank, epoch, token % WORLD, token // WORLD)


# Each domain has 16 lanes. The two domains work on different output columns.
# Wave 0 and wave 16 are shared FC1 and FC2. Routed FC1 uses waves
# 1, 2, 3, 5, 8, 10 and 13. The other eight waves are routed FC2.
@T.macro
def _is_fc1_wave(wave):
    return wave <= 3 or wave == 5 or wave == 8 or wave == 10 or wave == 13


@T.macro
def _fc1_index(wave, lane):
    step = T.Select(wave <= 3, wave - 1, 1 + (2 * wave) // 5)
    return T.Select(wave == 0, LOCAL_EXPERTS * FC1_PER_DOMAIN + lane, step * DOMAIN_CORES + (lane + 4) % DOMAIN_CORES)


@T.macro
def _fc2_step(wave):
    return T.Select(wave < 14, (3 * (wave - 4) + 1) // 5, wave - 8)


@T.macro
def _fc2_index(wave, step, lane):
    return T.Select(
        wave == 16,
        LOCAL_EXPERTS * FC2_PER_DOMAIN + (lane + 10) % DOMAIN_CORES,
        step * DOMAIN_CORES + (lane + 8) % DOMAIN_CORES,
    )


@T.macro
def _tile_id(index, domain, per_domain):
    # Expert-major numbering, followed by the column within its projection.
    return index // per_domain * (2 * per_domain) + domain * per_domain + index % per_domain


@T.macro
def _run_cube(core, window, state, activations, routed_scales, shared_weights, routed_l1, fc1_ub):
    x_fc1, scales_input, x_fc2, scales_fc2, expert_output = activations
    weights_scales_fc1, weights_scales_fc2 = routed_scales
    shared_fc1, shared_scales_fc1, shared_fc2, shared_scales_fc2 = shared_weights
    shared_l1 = T.alloc_l1((2, 256, 256), "float8_e4m3fn")
    input_l1 = T.alloc_l1((3, 128, 256), "float8_e4m3fn")
    input_sf_l1 = T.alloc_l1((2, 128, 32), "int16")
    weight_sf_l1 = T.alloc_l1((2, 256, 32), "int16")
    input_l0 = T.alloc_l0a((2, 128, 256), "float8_e4m3fn")
    weight_l0 = T.alloc_l0b((2, 128, 256), "float8_e4m3fn")
    input_sf_l0 = T.alloc_l0a_sf(input_l0, sf_dtype="int16")
    weight_sf_l0 = T.alloc_l0b_sf(weight_l0, sf_dtype="int16")
    accumulator = T.alloc_l0c((2, 256, 128), "float32")
    input_tiles_fc1 = T.view(x_fc1, (LOCAL_EXPERTS + 1, EXPERT_ROWS, HIDDEN), "float8_e4m3fn")
    input_scales_fc1 = T.view(scales_input, (LOCAL_EXPERTS + 1, EXPERT_ROWS, 112), "int16")
    input_tiles_fc2 = T.view(x_fc2, (LOCAL_EXPERTS + 1, EXPERT_ROWS, INTERMEDIATE), "float8_e4m3fn")
    T.set_mmad_direction("n")
    for i in T.unroll(2):
        T.ascend_set_flag("M_MTE1", i)
        T.ascend_set_flag("MTE1_MTE2", 6 + i)
    for i in T.unroll(3):
        T.ascend_set_flag("MTE1_MTE2", i)
    for i in T.unroll(2):
        T.ascend_set_flag("MTE1_MTE2", i + 3)
    local_input = T.Buffer((TOKENS, HIDDEN), "float8_e4m3fn", data=window.data, elem_offset=INPUT_OFFSET)
    local_scales = T.Buffer((TOKENS, 112), "int16", data=window.data, elem_offset=INPUT_SF_OFFSET // 2)

    # Tuple expansion is compile-time only. Both layers share the same L1,
    # L0 and FIX buffers and differ in input shape and packed weight views.
    fc1 = (
        (
            HIDDEN,
            FC1_TILES,
            local_input,
            local_scales,
            input_tiles_fc1,
            input_scales_fc1,
        ),
        weights_scales_fc1,
        shared_scales_fc1,
        shared_fc1,
    )
    fc2 = (
        (
            INTERMEDIATE,
            FC2_TILES,
            local_input,
            local_scales,
            input_tiles_fc2,
            scales_fc2,
        ),
        weights_scales_fc2,
        shared_scales_fc2,
        shared_fc2,
    )
    buffers = (
        shared_l1,
        expert_output,
        routed_l1,
        fc1_ub,
        input_l1,
        input_sf_l1,
        weight_sf_l1,
        input_l0,
        weight_l0,
        input_sf_l0,
        weight_sf_l0,
        accumulator,
    )

    # FC1 consumes 28 K blocks and FC2 consumes 12. Modulo the three L1
    # stages, only an issued routed FC1 advances the next starting slot.
    phase = T.alloc_var("int32", init=0)
    if core % DOMAIN_CORES < FC1_PER_DOMAIN:
        shared_tile = LOCAL_EXPERTS * FC1_TILES + core // DOMAIN_CORES * FC1_PER_DOMAIN + core % DOMAIN_CORES
        _gemm_tile(True, True, shared_tile, 0, 0, state, *fc1, buffers)

    # AIV0 can now start writing routed weights without delaying shared FC1.
    for slot in T.unroll(3):
        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", slot)
    for wave in T.serial(1, 16):
        lane = core % DOMAIN_CORES
        domain = core // DOMAIN_CORES
        if _is_fc1_wave(wave):
            fc1_index = _fc1_index(wave, lane)
            if fc1_index < LOCAL_EXPERTS * FC1_PER_DOMAIN:
                fc1_tile = _tile_id(fc1_index, domain, FC1_PER_DOMAIN)
                _gemm_tile(False, True, fc1_tile, phase, 0, state, *fc1, buffers)
                phase = phase + 1
        else:
            fc2_step = _fc2_step(wave)
            fc2_index = _fc2_index(wave, fc2_step, lane)
            if fc2_index < LOCAL_EXPERTS * FC2_PER_DOMAIN:
                fc2_tile = _tile_id(fc2_index, domain, FC2_PER_DOMAIN)
                _gemm_tile(False, False, fc2_tile, phase, fc2_step % 2, state, *fc2, buffers)

    if (core % DOMAIN_CORES + 10) % DOMAIN_CORES < FC2_PER_DOMAIN:
        shared_tile = LOCAL_EXPERTS * FC2_TILES + core // DOMAIN_CORES * FC2_PER_DOMAIN + (core % DOMAIN_CORES + 10) % DOMAIN_CORES
        _gemm_tile(True, False, shared_tile, phase, 0, state, *fc2, buffers)

    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", FC1_EVENT)
    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", FC2_EVENT_BASE)
    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", FC2_EVENT_BASE + 1)
    for i in T.unroll(3):
        T.ascend_wait_flag("MTE1_MTE2", i)
    for i in T.unroll(2):
        T.ascend_wait_flag("MTE1_MTE2", i + 3)
    for i in T.unroll(2):
        T.ascend_wait_flag("M_MTE1", i)
        T.ascend_wait_flag("MTE1_MTE2", 6 + i)


@T.macro
def _produce_routed_weights(core, routed_w1, routed_w2, ub, routed_l1):
    for j in T.unroll(3):
        T.ascend_set_flag("V_MTE2", j)
    for j in T.unroll(2):
        T.ascend_set_flag("MTE3_V", j)
    phase = T.alloc_var("int32", init=0)
    for wave in T.serial(1, 16):
        lane = core % DOMAIN_CORES
        domain = core // DOMAIN_CORES
        if _is_fc1_wave(wave):
            fc1_index = _fc1_index(wave, lane)
            if fc1_index < LOCAL_EXPERTS * FC1_PER_DOMAIN:
                fc1_tile = _tile_id(fc1_index, domain, FC1_PER_DOMAIN)
                _stage_routed_weight(fc1_tile, HIDDEN, phase, routed_w1, ub, routed_l1)
                phase = phase + 1
        else:
            fc2_step = _fc2_step(wave)
            fc2_index = _fc2_index(wave, fc2_step, lane)
            if fc2_index < LOCAL_EXPERTS * FC2_PER_DOMAIN:
                fc2_tile = _tile_id(fc2_index, domain, FC2_PER_DOMAIN)
                _stage_routed_weight(fc2_tile, INTERMEDIATE, phase, routed_w2, ub, routed_l1)

    for j in T.unroll(3):
        T.ascend_wait_flag("V_MTE2", j)
    for j in T.unroll(2):
        T.ascend_wait_flag("MTE3_V", j)
    for j in T.unroll(3):
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", j)
    _fence("MTE3_MTE2")


@T.macro
def _dispatch_and_return(core, rank, window, peer_offsets, arena, state, routes, activations, stats):
    counts, arrival_counts, epoch = state
    destinations, route_weights = routes
    x_fc1, scales_input, x_fc2, scales_fc2, expert_output = activations
    offsets = T.Buffer((WORLD,), "int64", data=arena.data, elem_offset=PEER_TABLE_BASE)

    local_done = T.Buffer((WORLD * COUNTER_STRIDE,), "uint32", data=window.data, elem_offset=LOCAL_DONE_OFFSET // 4)
    ready_flags = T.Buffer((WORLD * 16,), "uint64", data=window.data, elem_offset=READY_OFFSET // 8)
    result_bytes = T.view(expert_output, (ROWS, HIDDEN * 2), "uint8")
    T.copy(peer_offsets, offsets)
    _fence("MTE2_S")
    if core < WORLD:
        _send_route_packet(core, rank, window, offsets, arena, epoch)
    if core < LOCAL_EXPERTS:
        for source in T.serial(WORLD):
            T.wait_until(ready_flags[source * 8], epoch, cond="eq")
        _compact_expert_routes(core, window, arena, counts, destinations, route_weights)
        _publish_arrival(arrival_counts, METADATA_READY)
    T.wait_until(arrival_counts[METADATA_READY * COUNTER_STRIDE], epoch * LOCAL_EXPERTS)
    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", FC1_EVENT)
    T.ascend_cross_core_set_flag(4, "PIPE_S", FC2_EVENT_BASE)
    T.ascend_cross_core_set_flag(4, "PIPE_S", FC2_EVENT_BASE + 1)
    records = T.view(arena, (ARENA_BYTES // 4,), "int32")
    lengths = T.view(arena, (ARENA_BYTES // 4,), "uint32")
    T.copy(destinations[:TABLE_ENTRIES], records[RECORD_BASE : RECORD_BASE + TABLE_ENTRIES])
    T.copy(counts, lengths[LENGTH_BASE : LENGTH_BASE + LOCAL_EXPERTS])
    _fence("MTE2_S")
    for slot in T.unroll(PULL_SLOTS):
        T.ascend_set_flag("MTE3_MTE2", slot)
    for wave in T.serial(17):
        # Waves 0..3 pull experts [0,2), [2,4), [4,6), [6,9).
        # AIC waits for the corresponding publication. The
        # first three routed FC1 waves need only experts 0..3.
        if wave < 4:
            stop = T.Select(wave == 3, LOCAL_EXPERTS, 2 * wave + 2)
            _pull_expert_rows(wave * 2, stop, core, window, offsets, arena, records, lengths, x_fc1, scales_input, arrival_counts)
            _publish_arrival(arrival_counts, PULL_READY_BASE + wave)
        lane = core % DOMAIN_CORES
        domain = core // DOMAIN_CORES
        if _is_fc1_wave(wave):
            fc1_index = _fc1_index(wave, lane)
            if (wave == 0 and lane < FC1_PER_DOMAIN) or (wave != 0 and fc1_index < LOCAL_EXPERTS * FC1_PER_DOMAIN):
                fc1_tile = _tile_id(fc1_index, domain, FC1_PER_DOMAIN)
                _store_activation(fc1_tile, arrival_counts, counts, route_weights, arena, x_fc2, scales_fc2, T.float32(7.0))
        else:
            fc2_step = _fc2_step(wave)
            fc2_index = _fc2_index(wave, fc2_step, lane)
            if (wave == 16 and fc2_index < (LOCAL_EXPERTS + 1) * FC2_PER_DOMAIN) or (
                wave != 16 and fc2_index < LOCAL_EXPERTS * FC2_PER_DOMAIN
            ):
                fc2_tile = _tile_id(fc2_index, domain, FC2_PER_DOMAIN)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 1 + fc2_step % 2)
                T.ascend_cross_core_set_flag(4, "PIPE_S", FC2_EVENT_BASE + fc2_step % 2)
                if wave == 16:
                    T.atomic_add(arrival_counts[SHARED_FC2_READY * COUNTER_STRIDE], 1, memory_order="release")
                else:
                    T.atomic_add(
                        arrival_counts[(ROUTED_FC2_BASE + T.min(LOCAL_EXPERTS - 1, T.max(0, fc2_tile // FC2_TILES))) * COUNTER_STRIDE],
                        1,
                        memory_order="release",
                    )
            # FC2 steps 0..5 finish experts 0..5. Steps 6 and 7 finish 6+7 and 8.
            # The last routed FC2 wave has two inactive lanes per domain. They
            # still participate in pushing rows for expert 8.
            if wave != 16:
                for expert in T.serial(fc2_step * DOMAIN_CORES // FC2_PER_DOMAIN, (fc2_step + 1) * DOMAIN_CORES // FC2_PER_DOMAIN):
                    _return_expert_rows(expert, core, rank, window, offsets, arena, records, result_bytes, arrival_counts, epoch)
        if wave == 15:
            for slot in T.unroll(PULL_SLOTS):
                T.ascend_wait_flag("MTE3_MTE2", slot)
            # Drain each writer independently before publishing DONE.
            # The self path uses a local counter instead of a remote store.
            if core % WORLD > 0:
                # Keep the stride visible so T.atomic_store can prove 8-byte alignment.
                T.atomic_store(
                    T.remote(
                        window[
                            DONE_OFFSET + (rank * WRITERS + core // WORLD) * 128 : DONE_OFFSET + (rank * WRITERS + core // WORLD) * 128 + 8
                        ],
                        peer=(rank + core % WORLD) % WORLD,
                        peer_offsets=offsets,
                    ),
                    epoch,
                    memory_order="release",
                )
            else:
                _publish_arrival(local_done, core // WORLD)
    if core < LOCAL_EXPERTS:
        stats[core] = stats[core] + T.int32(T.atomic_load(counts[core], memory_order="relaxed"))


# The Ascend backend sorts GM parameters by lowered name, including
# aliases from T.view. Keep this ordering stable when updating the ABI.
@tilelang.jit(**JIT)
def _decode_kernel():
    @T.prim_func
    def kernel(
        window: T.Tensor((SIZE,), "uint8"),
        peer_offsets: T.Tensor((WORLD,), "int64"),
        arrival_counts: T.Tensor((1024,), "uint32"),
        counts: T.Tensor((LOCAL_EXPERTS,), "uint32"),
        destinations: T.Tensor((ROWS,), "int32"),
        route_weights: T.Tensor((ROWS,), "float32"),
        x_fc1: T.Tensor((ROWS, HIDDEN), "uint8"),
        scales_input: T.Tensor((ROWS, INPUT_SF_BYTES), "uint8"),
        x_fc2: T.Tensor((ROWS, INTERMEDIATE), "uint8"),
        scales_fc2: T.Tensor((48, ROWS), "int16"),
        expert_output: T.Tensor((ROWS, HIDDEN), "bfloat16"),
        weights_fc1: T.Tensor((LOCAL_EXPERTS * FC1_TILES * 128 * HIDDEN,), "uint8"),
        weights_scales_fc1: T.Tensor((LOCAL_EXPERTS * FC1_TILES, 112, 256), "int16"),
        weights_fc2: T.Tensor((LOCAL_EXPERTS * FC2_TILES * 128 * INTERMEDIATE,), "uint8"),
        weights_scales_fc2: T.Tensor((LOCAL_EXPERTS * FC2_TILES, 48, 256), "int16"),
        shared_fc1: T.Tensor((FC1_TILES, 28, 2048, 32), "uint8"),
        shared_scales_fc1: T.Tensor((FC1_TILES, 112, 256), "int16"),
        shared_fc2: T.Tensor((FC2_TILES, 12, 2048, 32), "uint8"),
        shared_scales_fc2: T.Tensor((FC2_TILES, 48, 256), "int16"),
        rms_weight: T.Tensor((HIDDEN,), "bfloat16"),
        y: T.Tensor((TOKENS, HIDDEN), "bfloat16"),
        stats: T.Tensor((LOCAL_EXPERTS,), "int32"),
        rank: T.int32,
        epoch: T.int64,
    ):
        with T.MixedKernel(CORES, sids=2) as (core, vector_lane):
            routed_l1 = T.alloc_l1((3, 256, 256), "float8_e4m3fn")
            ub = T.alloc_shared((UB_BYTES,), "uint8")
            arena = T.Buffer((ARENA_BYTES,), "uint8", data=ub.data)
            fc1_ub = T.view(arena, (384, 256), "bfloat16")
            state = (counts, arrival_counts, epoch)
            activations = (x_fc1, scales_input, x_fc2, scales_fc2, expert_output)
            with T.Cube():
                routed_scales = (weights_scales_fc1, weights_scales_fc2)
                shared_weights = (shared_fc1, shared_scales_fc1, shared_fc2, shared_scales_fc2)
                _run_cube(core, window, state, activations, routed_scales, shared_weights, routed_l1, fc1_ub)
            with T.Vector():
                if vector_lane == 0:
                    _produce_routed_weights(core, weights_fc1, weights_fc2, ub, routed_l1)
                    _combine_tokens(core, window, ub, expert_output, y, rms_weight, arrival_counts, epoch, rank)
                else:
                    routes = (destinations, route_weights)
                    _dispatch_and_return(core, rank, window, peer_offsets, arena, state, routes, activations, stats)
                    _combine_tokens(core + CORES, window, ub, expert_output, y, rms_weight, arrival_counts, epoch, rank)

    return kernel


@lru_cache(maxsize=1)
def build():
    """Compile the single EP8 kernel once per process."""
    return _decode_kernel()


def _plane(buf, offset, shape, dtype):
    nbytes = math.prod(shape) * dtype.itemsize
    return buf[offset : offset + nbytes].view(dtype).view(shape)


def input_views(buf):
    """Get views on a mapped byte window, without allocating or initializing storage."""
    import torch

    if buf.dtype != torch.uint8 or buf.shape != (SIZE,) or not buf.is_contiguous():
        raise ValueError(f"Expected a contiguous {SIZE}-byte window")
    return {
        "in_x": _plane(buf, INPUT_OFFSET, (TOKENS, HIDDEN), torch.float8_e4m3fn),
        "in_x_sf": _plane(buf, INPUT_SF_OFFSET, (TOKENS, HIDDEN // 64), torch.uint16),
        "topk_idx": _plane(buf, IDS_OFFSET, (TOKENS, TOP_K), torch.int64),
        "topk_weights": _plane(buf, PROBS_OFFSET, (TOKENS, TOP_K), torch.float32),
    }


def pack_weights(routed_fc1, routed_fc2, shared_fc1, shared_fc2):
    """Convert four (data, scales) pairs from row-major layout to Stage 4 NZ.

    Routed data is int8 with two FP4 values per byte, shared data is E4M3.
    Both use one 16-bit word per pair of 32-element UE8M0 scale groups.
    FC1 rows are gate then up. Call once, before prepare(). Already packed
    Stage 4 weights can be supplied to prepare() directly.
    """
    import torch

    def tile_rows(tensor, fc1):
        width = tensor.shape[-1]
        if fc1:
            # Form each 256-row tile from 128 gate rows and their matching up rows.
            gate, up = tensor.chunk(2, dim=-2)
            tensor = torch.stack((gate.reshape(-1, 128, width), up.reshape(-1, 128, width)), dim=1)
        return tensor.reshape(-1, 256, width)

    def pack_pair(pair, fc1, routed):
        data, scales = pair
        n, k = (2 * INTERMEDIATE, HIDDEN) if fc1 else (HIDDEN, INTERMEDIATE)
        rows = (LOCAL_EXPERTS, n) if routed else (n,)
        dtype = torch.int8 if routed else torch.float8_e4m3fn
        width = k // 2 if routed else k
        if data.dtype != dtype or data.shape != (*rows, width):
            raise ValueError(f"Expected {dtype} weights with shape {(*rows, width)}")
        if scales.dtype not in (torch.int16, torch.uint16) or scales.shape != (*rows, k // 64):
            raise ValueError(f"Expected packed 16-bit scale pairs with shape {(*rows, k // 64)}")

        # One NZ stripe encodes 32 values in either representation.
        stripe = 16 if routed else 32
        tiles = tile_rows(data.view(torch.uint8), fc1)
        nz = tiles.reshape(-1, 256, width // stripe, stripe).transpose(1, 2).contiguous()
        sf = tile_rows(scales.view(torch.int16), fc1).transpose(1, 2).contiguous()
        if routed:
            exponent = sf.view(torch.uint8)
            sf = torch.where(exponent == 255, exponent, exponent + 6)
        return nz.view(-1, 256, width).view(dtype), sf.view(torch.uint16)

    return (
        *pack_pair(routed_fc1, fc1=True, routed=True),
        *pack_pair(routed_fc2, fc1=False, routed=True),
        *pack_pair(shared_fc1, fc1=True, routed=False),
        *pack_pair(shared_fc2, fc1=False, routed=False),
    )


def prepare(buf, peers, views, weights, rms, y, stats, rank):
    """Bind a fresh zeroed symmetric workspace and return a one-launch decode.

    All eight ranks must submit in lockstep, on one stream per rank. Set
    stats to zero once. Keep all mappings alive until the last launch retires.
    peers holds signed byte displacements relative to the local window.
    Pass the eight NZ tensors from pack_weights() in their original order.

    Before every launch the caller must guarantee eight valid IDs in [0, 72)
    per token, with 1..128 rows per expert across all ranks. Overflow can
    invalidate return addresses. The hot path performs no routing checks.
    """
    import torch

    if buf.device.type != "npu" or peers.shape != (WORLD,) or peers.dtype != torch.int64 or not 0 <= rank < WORLD:
        raise ValueError("Expected an NPU window, eight int64 byte displacements and rank 0..7")
    offsets = peers.cpu().tolist()
    if offsets[rank] or len(set(offsets)) != WORLD or any((buf.data_ptr() + p) % 64 for p in offsets):
        raise ValueError("Expected distinct 64-byte aligned peer addresses and a zero local offset")
    for key, expected in input_views(buf).items():
        view = views[key]
        if (
            view.device != buf.device
            or view.data_ptr() != expected.data_ptr()
            or view.shape != expected.shape
            or view.dtype != expected.dtype
            or not view.is_contiguous()
        ):
            raise ValueError(f"Unexpected {key} view")
    if len(weights) != 8:
        raise ValueError("Expected four Stage 4 weight and scale pairs")
    if any(t.device != buf.device or not t.is_contiguous() for t in (peers, *weights, rms, y, stats)):
        raise ValueError("All tensors must be contiguous and on the window device")
    if (
        rms.shape != (HIDDEN,)
        or y.shape != (TOKENS, HIDDEN)
        or stats.shape != (LOCAL_EXPERTS,)
        or rms.dtype != torch.bfloat16
        or y.dtype != torch.bfloat16
        or stats.dtype != torch.int32
    ):
        raise ValueError("Expected BF16 rms_weight[7168], BF16 y[96,7168] and int32 stats[9]")

    def check_weight(data, sf, tiles, k, routed):
        dtype = torch.int8 if routed else torch.float8_e4m3fn
        width = k // 2 if routed else k
        if data.dtype != dtype or sf.dtype != torch.uint16 or data.shape != (tiles, 256, width) or sf.shape != (tiles, k // 64, 256):
            raise ValueError("Expected pre-transformed Stage 4 NZ weights and packed uint16 scales")

    # Carve local scratch from otherwise unused portions of this window.
    work = (
        _plane(buf, PROGRESS_OFFSET, (1024,), torch.uint32),
        _plane(buf, COUNTS_OFFSET, (LOCAL_EXPERTS,), torch.uint32),
        _plane(buf, DEST_OFFSET, (ROWS,), torch.int32),
        _plane(buf, ROUTE_OFFSET, (ROWS,), torch.float32),
        _plane(buf, FC1_INPUT_OFFSET, (ROWS, HIDDEN), torch.uint8),
        _plane(buf, FC1_SF_OFFSET, (ROWS, INPUT_SF_BYTES), torch.uint8),
        _plane(buf, FC2_INPUT_OFFSET, (ROWS, INTERMEDIATE), torch.uint8),
        _plane(buf, FC2_SF_OFFSET, (48, ROWS), torch.int16),
        _plane(buf, RESULT_OFFSET, (ROWS, HIDDEN), torch.bfloat16),
    )
    (
        routed_w1,
        routed_w1_scales,
        routed_w2,
        routed_w2_scales,
        shared_w1,
        shared_w1_scales,
        shared_w2,
        shared_w2_scales,
    ) = weights
    check_weight(routed_w1, routed_w1_scales, LOCAL_EXPERTS * FC1_TILES, HIDDEN, True)
    check_weight(routed_w2, routed_w2_scales, LOCAL_EXPERTS * FC2_TILES, INTERMEDIATE, True)
    check_weight(shared_w1, shared_w1_scales, FC1_TILES, HIDDEN, False)
    check_weight(shared_w2, shared_w2_scales, FC2_TILES, INTERMEDIATE, False)
    packed = (
        routed_w1.view(torch.uint8).flatten(),
        routed_w1_scales.view(torch.int16),
        routed_w2.view(torch.uint8).flatten(),
        routed_w2_scales.view(torch.int16),
        shared_w1.view(torch.uint8).view(FC1_TILES, 28, 2048, 32),
        shared_w1_scales.view(torch.int16),
        shared_w2.view(torch.uint8).view(FC2_TILES, 12, 2048, 32),
        shared_w2_scales.view(torch.int16),
    )
    kernel = build()
    args = (buf, peers, *work, *packed, rms, y, stats, rank)
    epoch = 0

    def launch():
        """Enqueue one decode. Results are written to y and counts accumulate in stats."""
        nonlocal epoch
        epoch += 1
        if epoch >= 1 << 24:
            raise OverflowError("Reset the workspace and cumulative int32 statistics before overflow")
        kernel(*args, epoch)

    return launch
