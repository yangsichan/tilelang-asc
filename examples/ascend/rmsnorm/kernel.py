"""SIMD device kernels for BF16 RMSNorm on Ascend.

Forward writes normalized rows and the inverse RMS needed by backward.
Backward writes input gradients and a separate FP32 Gamma partial per AIV.
"""

import tilelang
import tilelang.ascend.language as T

_FWD_BLOCK_B = 16
_FWD_DMA_TARGET_BYTES = 32 * 1024
_FWD_STREAM_DMA_TARGET_BYTES = 56 * 1024
_FWD_GAMMA_REGISTERS = 4
_UB_BUDGET = 232 * 1024
_FWD_UB_BUDGET = 236 * 1024  # Leave 12 KiB of the SIMD UB for compiler scratch.
_FWD_L2_BYTES = 128 * 1024 * 1024  # L2 size reported on the 950PR_9579.
_FWD_Y_STORE_CACHE_LIMIT = 4 * _FWD_L2_BYTES
_MAX_DIM = 8192
_BWD_BLOCK_B = 4
_BWD_VF_STACK_BYTES = 6144
_STAGES = 2
_LANES = 64
_EPSILON = 1e-7
_PASS_CONFIG = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}


def cdiv(x: int, y: int) -> int:
    return (x + y - 1) // y


def _fwd_rstd_scratch_rows(tile_rows: int) -> int:
    """Pad the RSTD scratch so a vector load can cover the final partial group."""
    return cdiv(tile_rows, _LANES) * _LANES


def _fwd_config(batch_size: int, dim: int, aiv_cores: int, max_rows: int | None) -> tuple[int, int, int, int, bool]:
    """Select the block count, tile rows, rows per core, wave count and row partition."""
    blocks = min(aiv_cores, max(1, batch_size))
    rows_per_core = cdiv(batch_size, blocks)
    row_bytes = 2 * dim
    if max_rows is None:
        dma_bytes = _FWD_STREAM_DMA_TARGET_BYTES if batch_size * row_bytes > _FWD_L2_BYTES else _FWD_DMA_TARGET_BYTES
        dma_rows = cdiv(dma_bytes, row_bytes)
        # Grow narrow tiles when each core has enough rows for two transfers.
        max_rows = max(_FWD_BLOCK_B, min(dma_rows, rows_per_core // 2))
    matrix_rows = (_UB_BUDGET - row_bytes) // (4 * row_bytes)
    tile_rows = min(max_rows, matrix_rows, max(1, rows_per_core))
    rstd_bytes = 2 * _fwd_rstd_scratch_rows(tile_rows) * 4
    capacity_rows = (_FWD_UB_BUDGET - row_bytes - rstd_bytes) // (4 * row_bytes)
    tile_rows = min(tile_rows, capacity_rows)

    waves = cdiv(rows_per_core, tile_rows)
    if waves > 0:
        tile_rows = cdiv(rows_per_core, waves)
    if waves == 1 and rows_per_core == 2:
        # Pack two rows per block while keeping the longest block at two rows.
        blocks = cdiv(batch_size, rows_per_core)
    # Balance short runs and partitions that would otherwise leave a block empty.
    balanced = waves <= 1 or (blocks - 1) * rows_per_core >= batch_size
    return blocks, tile_rows, rows_per_core, waves, balanced


def _fwd_y_cache_ctrl(batch_size: int, dim: int) -> str:
    """Use L2 write allocation up to the forward output-size limit."""
    return "NOTALLOC_CI" if batch_size * dim * 2 > _FWD_Y_STORE_CACHE_LIMIT else "NORMAL_FV"


def _fwd_gamma_vectors(dim: int, tile_rows: int, has_gamma: bool) -> int:
    """Return the number of Gamma vectors to reuse across the rows of a tile."""
    chunks = dim // _LANES
    return chunks if has_gamma and tile_rows > 1 and chunks <= _FWD_GAMMA_REGISTERS else 0


@tilelang.jit(out_idx=[], target="ascend", pass_configs=_PASS_CONFIG)
def _rms_norm_fwd_kernel(batch_size, dim, has_gamma, aiv_cores, fwd_tile_rows=None):
    """Compute normalized rows and the inverse RMS needed by backward."""
    blocks, block_b, rows_per_core, num_waves, balanced = _fwd_config(batch_size, dim, aiv_cores, fwd_tile_rows)
    base_rows, extra_rows = divmod(batch_size, blocks)
    slots = 2 if num_waves > 1 else 1
    stages = 4 if slots == 2 else 1
    y_cache_ctrl = _fwd_y_cache_ctrl(batch_size, dim)
    gamma_vectors = _fwd_gamma_vectors(dim, block_b, has_gamma)
    scalar_size = _fwd_rstd_scratch_rows(block_b)
    chunks = dim // _LANES
    parts = 4 if chunks % 4 == 0 else 1

    @T.macro
    def normalize_rstd_vector(rstd_ub, offset, count):
        """Replace the valid row sums with inverse RMS values in UB."""
        row_mask = T.simd.update_mask(count, 32)
        totals = T.simd.vld(rstd_ub[offset])
        means = T.simd.vmuls(totals, T.float32(1.0 / dim), row_mask)
        variance = T.simd.vadds(means, T.float32(_EPSILON), row_mask)
        root = T.simd.vsqrt(variance, row_mask, precision="ftz_true")
        inv_rows = T.simd.vdiv(T.simd.vdup(T.float32(1), "float32", row_mask), root, row_mask, precision="ftz_true")
        T.simd.vsts(rstd_ub[offset], inv_rows, row_mask)

    @T.prim_func
    def rms_norm_fwd(
        X: T.Tensor((batch_size, dim), "bfloat16"),
        G: T.Tensor((dim,), "bfloat16"),
        Y: T.Tensor((batch_size, dim), "bfloat16"),
        RSTD: T.Tensor((batch_size,), "float32"),
    ):
        with T.Kernel(blocks) as pid:
            x_ub = T.alloc_shared((block_b, dim), "bfloat16")
            y_ub = T.alloc_shared((block_b, dim), "bfloat16")
            g_ub = T.alloc_shared((dim,), "bfloat16")
            rstd_ub = T.alloc_shared((scalar_size,), "float32")
            T.annotate_buffer_versions({x_ub: slots, y_ub: slots, g_ub: 1, rstd_ub: slots})
            if has_gamma:
                T.copy(G, g_ub)
            if balanced:
                first_row = T.Cast("int64", pid) * base_rows + T.min(pid, extra_rows)
                row_limit = first_row + base_rows + T.if_then_else(pid < extra_rows, 1, 0)
            else:
                first_row = T.Cast("int64", pid) * rows_per_core
                row_limit = T.min(batch_size, first_row + rows_per_core)
            # Keep the tail tile in the same pipeline so it shares the UB buffer slots.
            for wave in T.Pipelined(num_waves, num_stages=stages):
                row = first_row + wave * block_b
                if row < row_limit:
                    count = T.min(block_b, row_limit - row)
                    T.copy(X[row : row + count, :], x_ub[:count, :])
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        lane0 = T.simd.pset(32, "PAT_VL1")

                        # Reduce the squares of each row into one FP32 value.
                        for b in T.serial(count):
                            sums = T.simd.alloc_local((parts,), "float32")
                            for p in T.Unroll(parts, explicit=True):
                                sums[p] = T.simd.vdup(T.float32(0), "float32", full)
                            for j in T.serial(chunks // parts):
                                for p in T.Unroll(parts, explicit=True):
                                    x = T.simd.vcvt(T.simd.vld(x_ub[b, (j * parts + p) * _LANES], "UNPK_B16"), "float32")
                                    T.simd.vmula(sums[p], x, x, full)
                            if parts == 4:
                                sums[0] = T.simd.vadd(T.simd.vadd(sums[0], sums[1], full), T.simd.vadd(sums[2], sums[3], full), full)
                            T.simd.vsts(rstd_ub[b], T.simd.vcadd(sums[0], full), lane0, dist="ONEPT_B32")

                        # Compute inverse RMS with one lane per valid row.
                        T.simd.mem_bar("VST_VLD")
                        if block_b <= _LANES:
                            normalize_rstd_vector(rstd_ub, 0, count)
                        else:
                            for v in T.serial(T.ceildiv(count, _LANES)):
                                offset = v * _LANES
                                normalize_rstd_vector(rstd_ub, offset, T.min(_LANES, count - offset))
                        T.simd.mem_bar("VST_VLD")

                        if gamma_vectors:
                            gamma_regs = T.simd.alloc_local((gamma_vectors,), "float32")
                            for j in T.Unroll(gamma_vectors, explicit=True):
                                gamma_regs[j] = T.simd.vcvt(T.simd.vld(g_ub[j * _LANES], "UNPK_B16"), "float32")
                        for b in T.serial(count):
                            inv = T.simd.vld(rstd_ub[b], "BRC_B32")
                            for j in T.Unroll(chunks, explicit=True) if gamma_vectors else T.serial(chunks):
                                x = T.simd.vcvt(T.simd.vld(x_ub[b, j * _LANES], "UNPK_B16"), "float32")
                                y = T.simd.vmul(x, inv, full)
                                if has_gamma:
                                    weight = (
                                        gamma_regs[j] if gamma_vectors else T.simd.vcvt(T.simd.vld(g_ub[j * _LANES], "UNPK_B16"), "float32")
                                    )
                                    y = T.simd.vmul(y, weight, full)
                                T.simd.vsts(y_ub[b, j * _LANES], T.simd.vcvt(y, "bfloat16", sat=False), full, dist="PK_B32")
                    T.copy(y_ub[:count, :], Y[row : row + count, :], l2_cache_ctrl=y_cache_ctrl)
                    T.copy(rstd_ub[:count], RSTD[row : row + count], l2_cache_ctrl="NORMAL_FV")

    return rms_norm_fwd


def _bwd_config(
    batch_size: int,
    dim: int,
    has_gamma: bool,
    aiv_cores: int,
    dma_rows: int | None = None,
) -> tuple[int, int, bool, bool]:
    """Select tile rows, DMA rows, Gamma caching and the traversal order."""
    block_b = min(_BWD_BLOCK_B, _MAX_DIM // dim)
    chunks = dim // _LANES
    parts = 4 if chunks % 4 == 0 else 1
    # Budget spills for Gamma, DG and reduction registers, plus eight temporary vectors.
    cache_bytes = (2 * chunks + parts + 8) * _LANES * 4
    cache = has_gamma and cache_bytes <= _BWD_VF_STACK_BYTES

    # Count two UB slots for X, DY, DX and RSTD, and one for each of Gamma and DG.
    supported = []
    for rows in (32, 8, block_b):
        ub_bytes = _STAGES * (3 * rows * dim * 2 + max(8, rows) * 4) + dim * (2 + 4)
        if ub_bytes <= _UB_BUDGET:
            supported.append(rows)
    if dma_rows is None:
        # Keep at least two full DMA tiles per core for double buffering.
        dma_rows = next((rows for rows in supported if batch_size // rows >= _STAGES * aiv_cores), block_b)
    elif dma_rows not in supported:
        raise ValueError(f"DMA rows {dma_rows} do not fit the backward tile configuration for dim={dim}")

    # Column-first traverses pairs of column vectors across a group of full rows.
    column_first = has_gamma and not cache and chunks % 2 == 0 and block_b > 1 and dma_rows % block_b == 0 and batch_size % block_b == 0
    return block_b, dma_rows, cache, column_first


@tilelang.jit(out_idx=[], target="ascend", pass_configs=_PASS_CONFIG)
def _rms_norm_bwd_kernel(batch_size, dim, has_gamma, aiv_cores, bwd_dma_rows=None):
    """Compute input gradients and per-core FP32 Gamma gradients in one launch."""
    block_b, dma_rows, cache, column_first = _bwd_config(batch_size, dim, has_gamma, aiv_cores, bwd_dma_rows)
    blocks = aiv_cores
    num_tiles = cdiv(batch_size, dma_rows)
    chunks = dim // _LANES
    parts = 4 if chunks % 4 == 0 else 1
    rstd_rows = max(8, dma_rows)
    registers = chunks if cache else 1
    reduce_unroll = chunks if cache else parts
    dx_unroll = chunks if cache else 1
    dg_partial_shape = (blocks, dim) if has_gamma else (dim,)

    @T.prim_func
    def rms_norm_bwd(
        DY: T.Tensor((batch_size, dim), "bfloat16"),
        X: T.Tensor((batch_size, dim), "bfloat16"),
        G: T.Tensor((dim,), "bfloat16"),
        RSTD: T.Tensor((batch_size,), "float32"),
        DX: T.Tensor((batch_size, dim), "bfloat16"),
        DG_PARTIAL: T.Tensor(dg_partial_shape, "float32"),
    ):
        with T.Kernel(blocks) as pid:
            x_ub = T.alloc_shared((dma_rows, dim), "bfloat16")
            dy_ub = T.alloc_shared((dma_rows, dim), "bfloat16")
            dx_ub = T.alloc_shared((dma_rows, dim), "bfloat16")
            g_ub = T.alloc_shared((dim,), "bfloat16")
            rstd_ub = T.alloc_shared((rstd_rows,), "float32")
            dg_ub = T.alloc_shared((dim,), "float32")
            T.annotate_buffer_versions({x_ub: _STAGES, dy_ub: _STAGES, dx_ub: _STAGES, g_ub: 1, rstd_ub: _STAGES, dg_ub: 1})
            if has_gamma:
                T.copy(G, g_ub)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    zero = T.simd.vdup(T.float32(0), "float32", full)
                    for j in T.serial(chunks):
                        T.simd.vsts(dg_ub[j * _LANES], zero, full)
                    T.simd.mem_bar("VST_VLD")
            for wave in T.Pipelined(cdiv(num_tiles, blocks), num_stages=_STAGES):
                tile = wave * blocks + pid
                if tile < num_tiles:
                    row = T.Cast("int64", tile) * dma_rows
                    count = T.min(dma_rows, batch_size - row)
                    T.copy(X[row : row + count, :], x_ub[:count, :])
                    T.copy(DY[row : row + count, :], dy_ub[:count, :])
                    T.copy(RSTD[row : row + count], rstd_ub[:count])
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        if column_first:
                            groups = dma_rows // block_b if batch_size % dma_rows == 0 else count // block_b
                            for group in T.serial(groups):
                                row_offset = group * block_b
                                inv_rows = T.simd.alloc_local((block_b,), "float32")
                                dots = T.simd.alloc_local((2 * block_b,), "float32")
                                x_scales = T.simd.alloc_local((block_b,), "float32")
                                for b in T.Unroll(block_b, explicit=True):
                                    inv_rows[b] = T.simd.vld(rstd_ub[row_offset + b], "BRC_B32")
                                    dots[2 * b] = T.simd.vdup(T.float32(0), "float32", full)
                                    dots[2 * b + 1] = T.simd.vdup(T.float32(0), "float32", full)
                                for j in T.serial(chunks // 2):
                                    for p in T.Unroll(2, explicit=True):
                                        col = (2 * j + p) * _LANES
                                        acc = T.simd.alloc_var("float32")
                                        acc = T.simd.vld(dg_ub[col])
                                        weight = T.simd.vcvt(T.simd.vld(g_ub[col], "UNPK_B16"), "float32")
                                        for b in T.Unroll(block_b, explicit=True):
                                            x = T.simd.vcvt(T.simd.vld(x_ub[row_offset + b, col], "UNPK_B16"), "float32")
                                            dy = T.simd.vcvt(T.simd.vld(dy_ub[row_offset + b, col], "UNPK_B16"), "float32")
                                            xy = T.simd.vmul(x, inv_rows[b], full)
                                            T.simd.vmula(acc, dy, xy, full)
                                            weighted_dy = T.simd.vmul(dy, weight, full)
                                            T.simd.vmula(dots[2 * b + p], weighted_dy, xy, full)
                                        T.simd.vsts(dg_ub[col], acc, full)
                                for b in T.Unroll(block_b, explicit=True):
                                    dot = T.simd.vdupv(T.simd.vcadd(T.simd.vadd(dots[2 * b], dots[2 * b + 1], full), full), full)
                                    r = T.simd.vmuls(T.simd.vmul(dot, inv_rows[b], full), T.float32(-1.0 / dim), full)
                                    x_scales[b] = T.simd.vmul(inv_rows[b], r, full)
                                for j in T.serial(chunks):
                                    col = j * _LANES
                                    weight = T.simd.vcvt(T.simd.vld(g_ub[col], "UNPK_B16"), "float32")
                                    for b in T.Unroll(block_b, explicit=True):
                                        x = T.simd.vcvt(T.simd.vld(x_ub[row_offset + b, col], "UNPK_B16"), "float32")
                                        dy = T.simd.vcvt(T.simd.vld(dy_ub[row_offset + b, col], "UNPK_B16"), "float32")
                                        weighted_dy = T.simd.vmul(dy, weight, full)
                                        dx = T.simd.alloc_var("float32")
                                        dx = T.simd.vmul(x, x_scales[b], full)
                                        T.simd.vmula(dx, inv_rows[b], weighted_dy, full)
                                        T.simd.vsts(dx_ub[row_offset + b, col], T.simd.vcvt(dx, "bfloat16", sat=False), full, dist="PK_B32")
                                T.simd.mem_bar("VST_VLD")
                        else:
                            dg = T.simd.alloc_local((registers,), "float32")
                            gamma = T.simd.alloc_local((registers,), "float32")
                            if cache:
                                for j in T.Unroll(chunks, explicit=True):
                                    dg[j] = T.simd.vld(dg_ub[j * _LANES])
                                    gamma[j] = T.simd.vcvt(T.simd.vld(g_ub[j * _LANES], "UNPK_B16"), "float32")
                            for b in T.serial(count):
                                inv = T.simd.vld(rstd_ub[b], "BRC_B32")
                                dots = T.simd.alloc_local((parts,), "float32")
                                for p in T.Unroll(parts, explicit=True):
                                    dots[p] = T.simd.vdup(T.float32(0), "float32", full)
                                for chunk_group in T.serial(chunks // reduce_unroll):
                                    for j in T.Unroll(reduce_unroll, explicit=True):
                                        col = (chunk_group * reduce_unroll + j) * _LANES
                                        x = T.simd.vcvt(T.simd.vld(x_ub[b, col], "UNPK_B16"), "float32")
                                        dy = T.simd.vcvt(T.simd.vld(dy_ub[b, col], "UNPK_B16"), "float32")
                                        xy = T.simd.vmul(x, inv, full)
                                        if has_gamma:
                                            if cache:
                                                T.simd.vmula(dg[j], dy, xy, full)
                                                weight = gamma[j]
                                            else:
                                                acc = T.simd.alloc_var("float32")
                                                acc = T.simd.vld(dg_ub[col])
                                                T.simd.vmula(acc, dy, xy, full)
                                                T.simd.vsts(dg_ub[col], acc, full)
                                                weight = T.simd.vcvt(T.simd.vld(g_ub[col], "UNPK_B16"), "float32")
                                            dy = T.simd.vmul(dy, weight, full)
                                        T.simd.vmula(dots[j % parts], dy, xy, full)
                                if parts == 4:
                                    dots[0] = T.simd.vadd(T.simd.vadd(dots[0], dots[1], full), T.simd.vadd(dots[2], dots[3], full), full)
                                # Here dy is weighted by Gamma when present, and xy is x * rstd.
                                # dx = rstd * (dy - xy * sum(dy * xy) / dim).
                                dot = T.simd.vdupv(T.simd.vcadd(dots[0], full), full)
                                r = T.simd.vmuls(T.simd.vmul(dot, inv, full), T.float32(-1.0 / dim), full)
                                x_scale = T.simd.vmul(inv, r, full)
                                for chunk_group in T.serial(chunks // dx_unroll):
                                    for j in T.Unroll(dx_unroll, explicit=True):
                                        col = (chunk_group * dx_unroll + j) * _LANES
                                        x = T.simd.vcvt(T.simd.vld(x_ub[b, col], "UNPK_B16"), "float32")
                                        dy = T.simd.vcvt(T.simd.vld(dy_ub[b, col], "UNPK_B16"), "float32")
                                        if has_gamma:
                                            if cache:
                                                weight = gamma[j]
                                            else:
                                                weight = T.simd.vcvt(T.simd.vld(g_ub[col], "UNPK_B16"), "float32")
                                            dy = T.simd.vmul(dy, weight, full)
                                        dx = T.simd.alloc_var("float32")
                                        dx = T.simd.vmul(x, x_scale, full)
                                        T.simd.vmula(dx, inv, dy, full)
                                        T.simd.vsts(dx_ub[b, col], T.simd.vcvt(dx, "bfloat16", sat=False), full, dist="PK_B32")
                                if has_gamma and not cache:
                                    T.simd.mem_bar("VST_VLD")
                            if cache:
                                for j in T.Unroll(chunks, explicit=True):
                                    T.simd.vsts(dg_ub[j * _LANES], dg[j], full)
                                T.simd.mem_bar("VST_VLD")
                    T.copy(dx_ub[:count, :], DX[row : row + count, :], l2_cache_ctrl="NORMAL_FV")
            if has_gamma:
                T.copy(dg_ub, DG_PARTIAL[pid, :])

    return rms_norm_bwd
