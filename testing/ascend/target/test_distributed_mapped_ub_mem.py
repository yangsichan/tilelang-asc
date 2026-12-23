"""Code generation for a caller-owned UB_MEM mapping. No device needed."""

import re

import pytest
from tvm import tirx

import tilelang
from tilelang.ascend import language as T


def test_mapped_remote_copy_lowering():
    @T.prim_func
    def kernel(X: T.Tensor((1024,), "uint8"), Off: T.Tensor((4,), "int64")):
        with T.Kernel(1):
            offsets = T.alloc_shared((4,), "int64")
            ub = T.alloc_shared((160,), "uint8")
            T.copy(Off, offsets)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(T.remote(X[64:224], peer=1, peer_offsets=offsets), ub, l2_cache_ctrl="NOTALLOC_KEEP")
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(ub, T.remote(X[256:416], peer=1, peer_offsets=offsets), l2_cache_ctrl="NOTALLOC_CI")

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        src = tilelang.lower(kernel, target="ascend", runtime_only=True).kernel_source
    (read,) = [line for line in src.splitlines() if "asc_copy_gm2ub_align" in line and "1, 160," in line]
    (write,) = [line for line in src.splitlines() if "asc_copy_ub2gm_align" in line and "1, 160," in line]
    assert "asc_load_l2_cache_mode>(4)" in read
    assert "asc_store_l2_cache_mode>(4)" in write
    assert re.search(r"\b64\b", read) and re.search(r"\b256\b", write)
    assert "int64_t" in read and "int64_t" in write
    assert src.index(read) < src.index(write)


def test_reject_invalid_mapping():
    gm = tirx.decl_buffer((64,), "uint8")
    offsets = tirx.decl_buffer((2,), "int64", scope="shared")
    with pytest.raises(ValueError, match="peer"):
        T.remote(gm, peer=-1, peer_offsets=offsets)
    with pytest.raises(ValueError, match="peer"):
        T.remote(gm, peer=2, peer_offsets=offsets)
    with pytest.raises(TypeError, match="UB table"):
        T.remote(gm, peer=0, peer_offsets=tirx.decl_buffer((2,), "int64"))
    with pytest.raises(TypeError, match="int64"):
        T.remote(gm, peer=0, peer_offsets=tirx.decl_buffer((2,), "uint64", scope="shared"))
    with pytest.raises(TypeError, match="uint8"):
        T.remote(tirx.decl_buffer((64,), "float32"), peer=0, peer_offsets=offsets)
    with pytest.raises(ValueError, match="GM"):
        T.remote(tirx.decl_buffer((64,), "uint8", scope="shared"), peer=0, peer_offsets=offsets)


def test_reject_invalid_copy():
    gm = tirx.decl_buffer((64,), "uint8")
    ub = tirx.decl_buffer((64,), "uint8", scope="shared")
    offsets = tirx.decl_buffer((2,), "int64", scope="shared")
    remote = T.remote(gm, peer=0, peer_offsets=offsets)
    with pytest.raises(ValueError, match="UB endpoint"):
        T.copy(gm, remote)
    with pytest.raises(ValueError, match="UB endpoint"):
        T.copy(remote, remote)
    with pytest.raises(ValueError, match="equal byte counts"):
        T.copy(remote, tirx.decl_buffer((32,), "uint8", scope="shared"))
    with pytest.raises(ValueError, match="32-byte aligned"):
        T.copy(remote, tirx.decl_buffer((64,), "uint8", scope="shared", elem_offset=1))
    with pytest.raises(ValueError, match="l2_cache_ctrl"):
        T.copy(ub, remote, transpose=True)


def test_mapped_epoch_respects_sliced_ub_offset_table():
    @T.prim_func
    def kernel(X: T.Tensor((1024,), "uint8"), Off: T.Tensor((8,), "int64")):
        with T.Kernel(8) as bx:
            arena = T.alloc_shared((4096,), "uint8")
            offsets = tirx.decl_buffer((8,), "int64", data=arena.data, elem_offset=384)
            T.copy(Off, offsets)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.atomic_store(T.remote(X[64:72], peer=bx, peer_offsets=offsets), 1, memory_order="release")

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        src = tilelang.lower(kernel, target="ascend", runtime_only=True).kernel_source
    (store,) = [line for line in src.splitlines() if "tl_epoch_ptr =" in line]
    assert "384" in store and "block_idx" in store
