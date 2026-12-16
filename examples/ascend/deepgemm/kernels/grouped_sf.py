"""Joint FP32 -> packed UE8M0 conversion for contiguous M-grouped inputs."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from .common import MK_ALIGNMENT
from .transform_sf import _transpose_16rows


@tilelang.jit
def build_grouped_sf(n, cols, blocks):
    """One AIV grid for both operands. Each tile fits one 64-lane load per row."""
    rows = 128
    pairs = cols // 2
    stride = rows + 16
    assert 0 < cols <= 64 and cols % 8 == 0 and n % rows == 0 and MK_ALIGNMENT % rows == 0
    m, g = T.dynamic("m"), T.dynamic("g")

    @T.prim_func
    def pack_grouped_sf(
        a: T.Tensor((m, cols), "float32"),
        b: T.Tensor((g, n, cols), "float32"),
        ends: T.Tensor((g,), "int32"),
        sa: T.Tensor((pairs, m), "int16"),
        sb: T.Tensor((g, pairs, n), "int16"),
    ):
        with T.Kernel(blocks) as core:
            T.assume(m > 0 and m % MK_ALIGNMENT == 0 and g > 0)
            src = T.alloc_shared((rows, 64), "float32")
            bits = T.view(src, dtype="uint32")
            packed = T.alloc_shared((rows, 32), "uint16")
            bytes_ub = T.view(packed, (rows, 64), dtype="uint8")
            transposed = T.alloc_shared((32, stride), "uint16")
            out = T.view(transposed, dtype="int16")
            check = T.alloc_shared((64,), "uint32")
            T.annotate_buffer_versions({src: 2, packed: 2, transposed: 2, check: 1})
            with T.SimdVF():
                S.vsts(check[0], S.vdup(0, "uint32"))
            a_tiles = m // rows
            total = a_tiles + g * (n // rows)
            for step in T.Pipelined(T.ceildiv(total - core, blocks), num_stages=2):
                tile = core + step * blocks
                base = tile * rows
                group = (tile - a_tiles) // (n // rows)
                col = (tile - a_tiles) % (n // rows) * rows
                valid = T.alloc_var("int32", init=rows)
                if tile < a_tiles:
                    T.copy(a[base : base + rows, :], src[:, :cols], l2_cache_ctrl="NOTALLOC_KEEP")
                    # Each aligned interval belongs to at most one group. Search
                    # from its start so the second half can be entirely padding.
                    lo = T.alloc_var("int32", init=0)
                    hi = T.alloc_var("int32", init=g)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if ends[mid] <= base // MK_ALIGNMENT * MK_ALIGNMENT:
                            lo = mid + 1
                        else:
                            hi = mid
                    valid = 0
                    if lo < g:
                        valid = T.max(0, T.min(rows, ends[lo] - base))
                else:
                    T.copy(b[group, col : col + rows, :], src[:, :cols], l2_cache_ctrl="NOTALLOC_KEEP")
                with T.SimdVF():
                    full = S.pset(32)
                    mask = S.vcmps(S.vci(0, "int32"), cols, full, "lt")
                    zero = S.vdup(0, "uint32")
                    acc = S.alloc_var("uint32")
                    acc = S.vld(check[0])
                    for row in T.serial(valid):
                        value = S.vsel(S.vld(bits[row, 0]), zero, mask)
                        acc = S.vor(acc, value, full)
                        S.vsts(bytes_ub[row, 0], S.vshrs(value, 23, full), full, dist="PK4_B32")
                    for row in T.serial(valid, rows):
                        S.vsts(bytes_ub[row, 0], zero, full, dist="PK4_B32")
                    S.vsts(check[0], acc)
                    S.mem_bar("VST_VLD")
                    mask16 = S.pset(16)
                    for block in T.serial(rows // 16):
                        _transpose_16rows(packed, transposed, block * 16, 32, stride, mask16)
                if tile < a_tiles:
                    T.copy(out[:pairs, :rows], sa[:, base : base + rows], l2_cache_ctrl="NORMAL_FV")
                else:
                    T.copy(out[:pairs, :rows], sb[group, :, col : col + rows], l2_cache_ctrl="NORMAL_FV")
            with T.SimdVF():
                invalid = S.vand(S.vld(check[0]), S.vdup(T.uint32(0x807FFFFF), "uint32"))
                S.vsts(check[0], S.vcmax(invalid), dist="ONEPT_B32")
            T.device_assert(check[0] == 0, no_stack_info=True)

    return pack_grouped_sf
