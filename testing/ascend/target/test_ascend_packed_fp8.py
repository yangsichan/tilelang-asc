"""Transfers of pre-packed FP8 NZ panels from GM and UB to L1."""

import pytest
from tvm import tirx
import tilelang
from tilelang.ascend import language as T


@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
def test_packed_fp8_gm_to_l1_nz(dtype):
    panel = tirx.decl_buffer((2, 256, 256), "float8_e4m3fn", scope="shared.l1")
    weights = tirx.decl_buffer((24, 28, 2048, 32), dtype)
    copy = T.ascend_copy_gm_to_l1_nz(panel[1, 0, 0], weights[3, 5, 0, 0], l2_cache_ctrl="NOTALLOC_KEEP")
    assert copy.op.name == "tl.ascend_copy_gm_to_cbuf"
    dst, src = copy.args[:2]
    assert dst.op.name == src.op.name == "tl.access_ptr"
    assert [int(i) for i in dst.args[0].indices] == [1, 0, 0]
    assert [int(i) for i in src.args[0].indices] == [3, 5, 0, 0]
    assert [int(i) for i in dst.args[1:]] == [65536, 2]
    assert [int(i) for i in src.args[1:]] == [65536, 1]
    assert [int(i) for i in copy.args[2:]] == [65536, 4]
    # A rectangular panel also works without any leading tile indices.
    small = tirx.decl_buffer((16, 64), "float8_e4m3fn", scope="shared.l1")
    packed = tirx.decl_buffer((32, 32), dtype)
    op = T.ascend_copy_gm_to_l1_nz(small[0, 0], packed[0, 0])
    assert [int(i) for i in op.args[2:]] == [1024, 0]


def test_packed_fp8_gm_to_l1_nz_reject_invalid_buffers():
    copy = T.ascend_copy_gm_to_l1_nz
    panel = tirx.decl_buffer((2, 256, 256), "float8_e4m3fn", scope="shared.l1")
    weights = tirx.decl_buffer((28, 2048, 32), "uint8")
    dst, src = panel[0, 0, 0], weights[0, 0, 0]
    with pytest.raises(TypeError, match="explicit"):
        copy(panel, src)
    with pytest.raises(ValueError, match="GM to L1"):
        copy(dst, tirx.decl_buffer((2048, 32), "uint8", scope="shared")[0, 0])
    with pytest.raises(ValueError, match="GM to L1"):
        copy(tirx.decl_buffer((256, 256), "float8_e4m3fn", scope="shared")[0, 0], src)
    with pytest.raises(TypeError, match="FP8 bytes"):
        copy(dst, tirx.decl_buffer((2048, 32), "float16")[0, 0])
    with pytest.raises(TypeError, match="FP8 bytes"):
        copy(tirx.decl_buffer((256, 256), "uint8", scope="shared.l1")[0, 0], src)
    with pytest.raises(ValueError, match="contiguous"):
        copy(dst, tirx.decl_buffer((2048, 32), "uint8", strides=[64, 1])[0, 0])
    with pytest.raises(ValueError, match="zero base offset"):
        copy(dst, tirx.decl_buffer((2048, 32), "uint8", elem_offset=32)[0, 0])
    with pytest.raises(ValueError, match="capacity"):
        copy(tirx.decl_buffer((9, 256, 256), "float8_e4m3fn", scope="shared.l1")[0, 0, 0], src)
    for cache in (-1, 7, 16, "NOTALLOC_RED"):
        with pytest.raises(ValueError, match="cache policy"):
            copy(dst, src, l2_cache_ctrl=cache)


def test_packed_fp8_gm_to_l1_nz_reject_invalid_geometry():
    copy = T.ascend_copy_gm_to_l1_nz
    panel = tirx.decl_buffer((2, 256, 256), "float8_e4m3fn", scope="shared.l1")
    weights = tirx.decl_buffer((28, 2048, 32), "uint8")
    dst, src = panel[0, 0, 0], weights[0, 0, 0]
    i = tirx.Var("i", "int32")
    for bad_dst in (panel[-1, 0, 0], panel[2, 0, 0], panel[i, 0, 0]):
        with pytest.raises(ValueError, match="in bounds"):
            copy(bad_dst, src)
    for bad_src in (weights[-1, 0, 0], weights[28, 0, 0], weights[i, 0, 0]):
        with pytest.raises(ValueError, match="in bounds"):
            copy(dst, bad_src)
    with pytest.raises(ValueError, match="complete panel origins"):
        copy(panel[0, 0, 32], src)
    with pytest.raises(ValueError, match="complete panel origins"):
        copy(dst, weights[0, 16, 0])
    with pytest.raises(ValueError, match="static positive"):
        copy(dst, tirx.decl_buffer((i, 32), "uint8")[0, 0])
    for shape in ((256, 256), (1024, 64), (1024, 32)):
        with pytest.raises(ValueError, match="16x32"):
            copy(dst, tirx.decl_buffer(shape, "uint8")[0, 0])
    for shape in ((15, 64), (16, 48)):
        with pytest.raises(ValueError, match="16x32"):
            copy(tirx.decl_buffer(shape, "float8_e4m3fn", scope="shared.l1")[0, 0], src)


def test_packed_fp8_gm_to_l1_nz_lower():
    @T.prim_func
    def kernel(weights: T.Tensor((24, 28, 2048, 32), "uint8")):
        with T.Kernel(1):
            panel = T.alloc_l1((2, 256, 256), "float8_e4m3fn")
            for k in T.serial(28):
                T.ascend_copy_gm_to_l1_nz(panel[k % 2, 0, 0], weights[3, k % 28, 0, 0], l2_cache_ctrl="NOTALLOC_KEEP")

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        code = tilelang.lower(kernel, target="ascend", runtime_only=True).kernel_source
    transfers = [line for line in code.splitlines() if "asc_copy_gm2l1_align(" in line]
    assert len(transfers) == 1
    assert code.index("asc_set_gm2l1_loop_size(1, 1);") < code.index("asc_copy_gm2l1_align(")
    assert "(__cbuf__ uint8_t*)" in transfers[0] and "(__gm__ uint8_t*)" in transfers[0]
    assert transfers[0].endswith(", 1, 65536, 0, 0, false, static_cast<asc_load_l2_cache_mode>(4), 65536, 65536);")
    assert "asc_copy_gm2l1_nd2nz(" not in code and "asc_copy_gm2l1_dn2nz(" not in code
    assert "asc_set_gm2l1_nz_para(" not in code


def post(dst, src, m=256, n=256, pitch=256):
    return T.ascend_nd2nz_post_copy(dst, src, m, n, src_pitch=pitch, dst_pitch=pitch, dtype="float8_e4m3fn")


def test_packed_fp8_geometry():
    dst = tirx.decl_buffer((256, 256), "float8_e4m3fn", scope="shared.l1")
    src = tirx.decl_buffer((65536,), "uint8", scope="shared.dyn")
    copy = post(dst[0, 0], src[0])
    assert copy.op.name == "tl.ascend_copy_ubuf_to_cbuf"
    assert [int(x) for x in copy.args[2:]] == [0, 8, 256, 0, 0]
    with pytest.raises(ValueError, match="zero-based"):
        post(dst[0, 0], src[32])
    with pytest.raises(ValueError, match="contiguous"):
        post(dst[0, 0], tirx.decl_buffer((65504,), "uint8", scope="shared")[0])
    with pytest.raises(ValueError, match="UB to L1"):
        post(dst[0, 0], tirx.decl_buffer((65536,), "uint8")[0])
    with pytest.raises(TypeError, match="FP8 bytes"):
        post(dst[0, 0], tirx.decl_buffer((65536,), "float16", scope="shared")[0])
    with pytest.raises(ValueError, match="compact"):
        post(dst[0, 0], src[0], pitch=257)
    with pytest.raises(ValueError, match="compact"):
        post(dst[0, 0], src[0], n=255)
    with pytest.raises(ValueError, match="matrix shape"):
        post(dst[0, 0], src[0], m=128, n=512, pitch=128)


def test_original_post_copy_unchanged():
    dst = tirx.decl_buffer((32, 64), "bfloat16", scope="shared.l1")
    src = tirx.decl_buffer((32, 64), "bfloat16", scope="shared.dyn")
    op = T.ascend_nd2nz_post_copy(dst[0, 0], src[0, 0], 32, 64, src_pitch=32, dst_pitch=32, dtype="bfloat16")
    assert op.op.name == "tl.ascend_nd2nz_post_copy"


def test_packed_fp8_column_panel():
    dst = tirx.decl_buffer((3, 256, 256), "float8_e4m3fn", scope="shared.l1")
    src = tirx.decl_buffer((6, 32768), "uint8", scope="shared.dyn")
    copy = post(dst[1, 0, 128], src[3, 0], n=128)
    assert [int(x) for x in copy.args[2:]] == [0, 4, 256, 0, 0]
    # The fractal layout pass must receive (row 0, column 128), not
    # a flattened half-tile address that would be decoded as row 128.
    ptr = copy.args[0]
    assert ptr.op.name == "tl.access_ptr"
    assert [int(i) for i in ptr.args[0].indices] == [1, 0, 128]
    for row, col in ((16, 0), (0, 1), (0, 160), (0, -32)):
        with pytest.raises(ValueError, match="L1 panel"):
            post(dst[0, row, col], src[0, 0], n=128)


def stripes(dst, src, stripe=256, pitch=512):
    return T.ascend_copy_fp8_stripes(dst, src, stripe_bytes=stripe, src_pitch_bytes=pitch)


@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
def test_packed_fp8_stripes(dtype):
    panel = tirx.decl_buffer((3, 256, 256), "float8_e4m3fn", scope="shared.l1")
    arena = tirx.decl_buffer((196608,), dtype, scope="shared.dyn")
    blocks = set()
    for slot in range(2):
        start = 65536 + slot * 256
        copy = stripes(panel[slot + 1, 0, 0], arena[start])
        assert copy.op.name == "tl.ascend_copy_ubuf_to_cbuf"
        dst, src = copy.args[:2]
        assert [int(i) for i in dst.args[2:]] == [(slot + 1) * 65536, 65536, 2]
        assert [int(i) for i in src.args[2:]] == [start, 130816, 1]
        subblock, bursts, size, gap, dst_gap = map(int, copy.args[2:])
        assert (subblock, bursts, size, gap, dst_gap) == (0, 256, 8, 8, 0)
        blocks.update(start // 32 + b * (size + gap) + i for b in range(bursts) for i in range(size))
    assert blocks == set(range(65536 // 32, 196608 // 32))


def test_packed_fp8_stripes_reject_invalid_geometry():
    dst = tirx.decl_buffer((256, 256), "float8_e4m3fn", scope="shared.l1")
    src = tirx.decl_buffer((131072,), "uint8", scope="shared")
    for stripe, pitch in ((0, 512), (-32, 512), (8, 512), (96, 512), (256, 128), (256, 513)):
        with pytest.raises(ValueError, match="whole FP8 stripes"):
            stripes(dst[0, 0], src[0], stripe, pitch)
    with pytest.raises(TypeError, match="static integers"):
        stripes(dst[0, 0], src[0], tirx.Var("stripe", "int32"))
    with pytest.raises(ValueError, match="instruction limits"):
        stripes(dst[0, 0], src[0], 256, 256 + 65536 * 32)
    with pytest.raises(ValueError, match="instruction limits"):
        stripes(tirx.decl_buffer((512, 256), "float8_e4m3fn", scope="shared.l1")[0, 0], src[0], 32, 32)


def test_packed_fp8_stripes_reject_invalid_buffers():
    panel = tirx.decl_buffer((3, 256, 256), "float8_e4m3fn", scope="shared.l1")
    arena = tirx.decl_buffer((196608,), "uint8", scope="shared.dyn")
    dst = panel[2, 0, 0]
    i = tirx.Var("i", "int32")
    for slot in (-1, 3, i):
        with pytest.raises(ValueError, match="L1 buffer"):
            stripes(panel[slot, 0, 0], arena[0])
    for offset in (-32, 65536 + 256 + 32, i * 32):
        with pytest.raises(ValueError, match="UB buffer"):
            stripes(dst, arena[offset])
    with pytest.raises(ValueError, match="UB buffer"):
        stripes(dst, tirx.decl_buffer((130816 - 32,), "uint8", scope="shared")[0])
    with pytest.raises(ValueError, match="aligned FP8 source"):
        stripes(dst, arena[1])
    with pytest.raises(ValueError, match="origin"):
        stripes(panel[0, 0, 32], arena[0])
    with pytest.raises(ValueError, match="16x32"):
        stripes(tirx.decl_buffer((16, 48), "float8_e4m3fn", scope="shared.l1")[0, 0], arena[0])
    with pytest.raises(ValueError, match="contiguous"):
        stripes(dst, tirx.decl_buffer((131072,), "uint8", scope="shared", strides=[2])[0])
    with pytest.raises(ValueError, match="capacity"):
        stripes(tirx.decl_buffer((9, 256, 256), "float8_e4m3fn", scope="shared.l1")[0, 0, 0], arena[0])
    with pytest.raises(ValueError, match="capacity"):
        stripes(dst, tirx.decl_buffer((256 * 1024,), "uint8", scope="shared")[0])
    with pytest.raises(TypeError, match="FP8 bytes"):
        stripes(dst, tirx.decl_buffer((131072,), "float16", scope="shared")[0])
    with pytest.raises(TypeError, match="FP8 bytes"):
        stripes(tirx.decl_buffer((256, 256), "uint8", scope="shared.l1")[0, 0], arena[0])
    with pytest.raises(ValueError, match="UB to L1"):
        stripes(dst, tirx.decl_buffer((131072,), "uint8")[0])


def test_packed_fp8_stripes_lower():
    @T.prim_func
    def kernel(x: T.Tensor((196608,), "uint8")):
        with T.Kernel(1):
            panel = T.alloc_l1((3, 256, 256), "float8_e4m3fn")
            arena = T.alloc_shared((196608,), "uint8")
            T.copy(x, arena)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            for k in T.serial(6):
                T.ascend_copy_fp8_stripes(panel[k % 3, 0, 0], arena[65536 + k % 2 * 256], stripe_bytes=256, src_pitch_bytes=512)

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        code = tilelang.lower(kernel, target="ascend", runtime_only=True).kernel_source
    transfers = [line for line in code.splitlines() if "asc_copy_ub2l1(" in line]
    assert len(transfers) == 1 and transfers[0].endswith(", 256, 8, 8, 0);")
