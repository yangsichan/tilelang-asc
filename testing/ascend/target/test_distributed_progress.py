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
            T.poll(flag[0], 2, scope="device")
            T.acquire(c, consumer="mte2", after=(flag[1], 3))
            T.wait_until((c[0], c[32]), 5)
            y[0] = T.read_signal(flag[1], scope="device")
            y[1] = T.uint64(T.atomic_load(c[0], memory_order="relaxed"))

    s = lower(kernel)
    assert s.count("while (") == 3
    assert s.count("tl::read_gm_bypass_dcache(") == 6
    assert " + (uint64_t)tl::read_gm_bypass_dcache" in s
    assert "asc_sync_data_barrier(DSB_DDR)" in s and "PIPE_S, PIPE_MTE2" in s


def test_progress_lowering():
    @T.prim_func
    def kernel(c: T.Tensor((32,), "uint32"), buf: T.Tensor((512,), "uint8"), off: T.Tensor((2,), "int64")):
        with T.Kernel(1):
            scratch = T.alloc_shared((4,), "uint64")
            delta = T.alloc_shared((8,), "int32")
            table = T.alloc_shared((2,), "int64")
            T.copy(off, table)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.progress_add(c[0], pipes=("MTE3", "S"), engine="scalar")
            T.progress_add(c[2], pipes=("MTE3",), engine="mte3", scratch=delta)
            T.publish(
                T.remote(buf[128:136], peer=1, peer_offsets=table),
                11,
                pipes=("MTE3",),
                covers=(T.remote(buf[0:64], peer=1, peer_offsets=table),),
                scratch=scratch,
            )

    s = lower(kernel)
    assert s.index("PIPE_MTE3, PIPE_S") < s.index("asc_atomic_add(")
    assert s.index("asc_set_atomic_add_int32") < s.index("asc_copy_ub2gm_align") < s.index("asc_set_atomic_none")
    writes = [line for line in s.splitlines() if "asc_copy_ub2gm_align(" in line]
    assert len(writes) == 2 and all("1, 8," in line for line in writes)


def test_invalid_control():
    x = tirx.decl_buffer((32,), "uint32")
    f = tirx.decl_buffer((16,), "uint64")
    with pytest.raises(ValueError, match="relaxed"):
        T.atomic_load(x[0], memory_order="acquire")
    with pytest.raises(TypeError, match="uint32"):
        T.atomic_load(f[0], memory_order="relaxed")
    with pytest.raises(TypeError, match="uint64"):
        T.read_signal(x[0], scope="device")
    with pytest.raises(ValueError, match="positive"):
        T.progress_add(x[0], 0, pipes=("S",), engine="scalar")
    with pytest.raises(ValueError, match="subset"):
        T.progress_add(x[0], pipes=("FIX",), engine="scalar")
    with pytest.raises(ValueError, match="monotonic"):
        T.wait_until(x[0], 1, cond="eq")
    with pytest.raises(ValueError, match="epoch"):
        T.poll(f[0], 0, scope="device")


def test_acquire_read_only_scalar():
    @T.prim_func
    def kernel(flag: T.Tensor((16,), "uint64"), data: T.Tensor((128,), "int32"), out: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            T.acquire(data[:32], consumer="scalar", after=(flag[0], 1))
            out[0] = data[1]

    s = lower(kernel)
    assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)data + 1)" in s


def test_publish_rejects_cross_peer_and_short_slot():
    def make(peer, size):
        @T.prim_func
        def kernel(data: T.Tensor((512,), "uint8")):
            with T.Kernel(1):
                off = T.alloc_shared((2,), "int64")
                scratch = T.alloc_shared((4,), "uint64")
                T.publish(
                    T.remote(data[128 : 128 + size], peer=1, peer_offsets=off),
                    5,
                    pipes=("MTE3",),
                    covers=(T.remote(data[0:64], peer=peer, peer_offsets=off),),
                    scratch=scratch,
                )

        return kernel

    with pytest.raises(ValueError, match="same peer"):
        make(0, 8)
    with pytest.raises(ValueError, match="8-byte aligned"):
        make(1, 4)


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


def test_control_slot_bounds_and_acquire_scope():
    flags = tirx.decl_buffer((8,), "uint64")
    c = tirx.decl_buffer((3,), "uint32")
    offsets = tirx.decl_buffer((2,), "int64", scope="shared")
    buf = tirx.decl_buffer((512,), "uint8")
    with pytest.raises(ValueError, match="outside"):
        T.read_signal(flags[8], scope="device")
    with pytest.raises(ValueError, match="outside"):
        T.atomic_load(c[-1], memory_order="relaxed")
    with pytest.raises(ValueError, match="one or more"):
        T.wait_until((), 1)
    with pytest.raises(ValueError, match="local GM"):
        T.acquire(T.remote(buf[:64], peer=1, peer_offsets=offsets), after=(flags[0], 1))
    with pytest.raises(ValueError, match="aligned uint32 pair"):
        T.progress_add(c[2], pipes=("MTE3",), engine="mte3", scratch=tirx.decl_buffer((8,), "int32", scope="shared"))


def test_publication_checks_table_and_overlapping_payload():
    buf = tirx.decl_buffer((512,), "uint8")
    offsets = tirx.decl_buffer((2,), "int64", scope="shared")
    other = tirx.decl_buffer((2,), "int64", scope="shared", data=offsets.data, elem_offset=2)
    slot = T.remote(buf[128:136], peer=1, peer_offsets=offsets)
    with pytest.raises(ValueError, match="same peer and mapping"):
        T.publish(slot, 1, pipes=("MTE3",), covers=(T.remote(buf[:64], peer=1, peer_offsets=other),))
    with pytest.raises(ValueError, match="overlaps"):
        T.publish(slot, 1, pipes=("MTE3",), covers=(T.remote(buf[96:160], peer=1, peer_offsets=offsets),))


def test_local_publication_and_shard_acquire():
    @T.prim_func
    def kernel(c: T.Tensor((64,), "uint32"), flags: T.Tensor((8,), "uint64"), payload: T.Tensor((64,), "uint8")):
        with T.Kernel(1):
            T.acquire(payload, after=((c[0], c[32]), 2))
            T.publish(flags[0], 1, pipes=("S",), covers=(payload,))

    src = lower(kernel)
    assert src.count("tl::read_gm_bypass_dcache(") == 2
    assert src.index("while (") < src.index("asc_sync_data_barrier(DSB_DDR)") < src.index("tl::write_gm_bypass_dcache(")
