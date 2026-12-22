"""Explicit JIT synchronization should survive lowering, including read-only arguments."""

import pytest
from tvm import tirx
import tilelang
from tilelang.ascend import language as T


def lower(f):
    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        return tilelang.lower(f, target="ascend", runtime_only=True).kernel_source


def test_local_read_only_control():
    @T.prim_func
    def kernel(c: T.Tensor((64,), "uint32"), flag: T.Tensor((2,), "uint64"), y: T.Tensor((2,), "uint64")):
        with T.Kernel(1):
            T.wait_until(flag[0], 2, cond="eq")
            T.wait_until(flag[1], 3, cond="eq")
            T.wait_until(c[0], 5)
            y[0] = T.atomic_load(flag[1], memory_order="relaxed")
            y[1] = T.uint64(T.atomic_load(c[0], memory_order="relaxed"))

    s = lower(kernel)
    assert s.count("while (") == 3
    assert s.count("tl::read_gm_bypass_dcache(") == 5
    assert "asc_sync_data_barrier(DSB_DDR)" in s and "PIPE_S, PIPE_MTE2" in s


def test_simt_control_load():
    @T.prim_func
    def kernel(c: T.Tensor((512,), "uint32"), flag: T.Tensor((512,), "uint64"), y: T.Tensor((512,), "uint64")):
        with T.Kernel(1), T.SimtVF(threads=512):
            t = T.get_thread_binding(0)
            count = T.atomic_load(c[t], memory_order="relaxed")
            epoch = T.atomic_load(flag[t], memory_order="relaxed")
            y[t] = T.uint64(count) + epoch

    s = lower(kernel)
    assert s.count("asc_ldcg(") == 2
    assert "tl::read_gm_bypass_dcache(" not in s


def test_progress_lowering():
    @T.prim_func
    def kernel(c: T.Tensor((32,), "uint32"), buf: T.Tensor((512,), "uint8"), off: T.Tensor((2,), "int64")):
        with T.Kernel(1):
            table = T.alloc_shared((2,), "int64")
            T.copy(off, table)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.ascend_set_flag("MTE3_S", 0)
            T.ascend_wait_flag("MTE3_S", 0)
            T.atomic_add(c[0], 1, memory_order="release")
            T.atomic_add(c[2], 2, memory_order="release", annotations={"engine": "mte3"})
            T.ascend_pipe_barrier("PIPE_MTE3")
            T.atomic_store(T.remote(buf[128:136], peer=1, peer_offsets=table), 11, memory_order="release")

    s = lower(kernel)
    assert s.index("PIPE_MTE3, PIPE_S") < s.index("asc_atomic_add(")
    assert s.index("asc_set_atomic_add_int32") < s.index("asc_copy_ub2gm_align") < s.index("asc_set_atomic_none")
    writes = [line for line in s.splitlines() if "asc_copy_ub2gm_align(" in line]
    assert "asc_atomic_exch(" in s and "((uint64_t)tl_epoch_ptr & 7)" in s
    assert len(writes) == 1 and all("1, 8," in line for line in writes)


def test_invalid_control():
    x = tirx.decl_buffer((32,), "uint32")
    f = tirx.decl_buffer((16,), "uint64")
    with pytest.raises(ValueError, match="relaxed"):
        T.atomic_load(x[0], memory_order="acquire")
    with pytest.raises(TypeError, match="uint32"):
        T.wait_until((x[0], x[1]), 3)
    with pytest.raises(ValueError, match="positive"):
        T.atomic_add(x[0], 0, "release")
    with pytest.raises(ValueError, match="previous"):
        T.atomic_add(x[0], 1, "release", return_prev=True)
    with pytest.raises(ValueError, match="eq"):
        T.wait_until(x[0], 1, cond="eq")
    with pytest.raises(ValueError, match="eq"):
        T.wait_until(f[0], 1)
    with pytest.raises(ValueError, match="target"):
        T.wait_until(f[0], 0, cond="eq")
    with pytest.raises(ValueError, match="target"):
        T.wait_until(x[0], 2**32)
    with pytest.raises(ValueError, match="epoch"):
        T.atomic_store(f[0], 0, "release")
    with pytest.raises(ValueError, match="release"):
        T.atomic_store(f[0], 1)


def test_wait_orders_read_only_scalar():
    @T.prim_func
    def kernel(flag: T.Tensor((16,), "uint64"), data: T.Tensor((128,), "int32"), out: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            T.wait_until(flag[0], 1, cond="eq")
            out[0] = data[1]

    s = lower(kernel)
    assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)data + 1)" in s


@pytest.mark.parametrize("start, size", [(128, 4), (124, 8)])
def test_store_rejects_bad_slot(start, size):
    with pytest.raises(ValueError, match="8-byte aligned"):

        @T.prim_func
        def kernel(data: T.Tensor((512,), "uint8")):
            with T.Kernel(1):
                off = T.alloc_shared((2,), "int64")
                T.atomic_store(T.remote(data[start : start + size], peer=1, peer_offsets=off), 5, memory_order="release")


def test_indexed_packed_panel():
    panel = tirx.decl_buffer((3, 256, 256), "float8_e4m3fn", scope="shared.l1")
    arena = tirx.decl_buffer((3, 65536), "uint8", scope="shared.dyn")

    def emit(slot):
        return T.ascend_nd2nz_post_copy(panel[slot, 0, 0], arena[1, 0], 256, 256, src_pitch=256, dst_pitch=256, dtype="float8_e4m3fn")

    copy = emit(2)
    assert int(copy.args[0].args[2]) == 2 * 65536
    assert int(copy.args[1].args[2]) == 65536
    with pytest.raises(ValueError, match="outside buffer"):
        emit(3)


def test_control_slot_bounds():
    flags = tirx.decl_buffer((8,), "uint64")
    c = tirx.decl_buffer((3,), "uint32")
    with pytest.raises(ValueError, match="outside"):
        T.atomic_load(flags[8], "relaxed")
    with pytest.raises(ValueError, match="outside"):
        T.atomic_load(c[-1], "relaxed")
    with pytest.raises(ValueError, match="aligned uint32 pair"):
        T.atomic_add(c[2], 1, "release", annotations={"engine": "mte3"})


def test_local_publication():
    @T.prim_func
    def kernel(c: T.Tensor((64,), "uint32"), flags: T.Tensor((8,), "uint64")):
        with T.Kernel(1):
            T.wait_until(c[0], 2)
            T.atomic_store(flags[0], 1, memory_order="release")

    src = lower(kernel)
    assert src.index("while (") < src.index("asc_sync_data_barrier(DSB_DDR)") < src.index("asc_atomic_exch(")
