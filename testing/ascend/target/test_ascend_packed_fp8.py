"""FP8 panels already packed in NZ order need only the final UB-to-L1 transfer."""

import pytest
from tvm import tirx
from tilelang.ascend import language as T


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
