"""DMA address expressions must emit valid C++ statements."""

import re

import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tvm import tirx


def test_ub_to_ub_codegen():
    dst = tirx.decl_buffer((4, 80), "float16", name="dst", scope="shared.dyn")
    src = tirx.decl_buffer((4, 64), "float16", name="src", scope="shared.dyn")
    op = tvm.ir.Op.get("tl.ascend_copy_ubuf_to_ubuf")
    call = tirx.call_intrin("void", op, dst.data, src.data, 4, 3, 1, 2)
    func = tirx.PrimFunc([dst.data, src.data], tirx.Evaluate(call)).with_attr({"global_symbol": "main", "calling_conv": 2})
    build = tvm.ffi.get_global_func("target.build.tilelang_ascend_without_compile")
    source = build(tvm.IRModule({"main": func}), tvm.target.Target("ascend")).inspect_source()
    assert re.search(r"asc_copy_ub2ub\([^,]*dst[^,]*, [^,]*src[^,]*, 4, 3, 1, 2\);", source), source


def runtime_divisor_copy():
    @T.prim_func
    def kernel(
        src: T.Tensor((16, 8), "float32"),
        dst: T.Tensor((16, 8), "float32"),
        num_cols: T.int32,
    ):
        with T.Kernel(1):
            buf = T.alloc_shared((4, 8), "float32")
            for i in T.serial(4):
                row = i // num_cols
                T.copy(src[row * 4, 0], buf)
                T.copy(buf, dst[row * 4, 0])

    return kernel


def test_mte_copy_hoists_let_bindings_before_calls():
    source = tilelang.lower(runtime_divisor_copy(), target="ascend").kernel_source

    for call_name in ("asc_copy_gm2ub_align", "asc_copy_ub2gm_align"):
        call_start = source.index(call_name)
        call_end = source.index(");", call_start)
        call = source[call_start:call_end]
        assert not re.search(r"\bint(?:32|64)_t\s+\w+\s*=", call), source
