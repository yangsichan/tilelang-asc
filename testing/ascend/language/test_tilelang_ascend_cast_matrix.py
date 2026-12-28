"""End-to-end matrix tests for the extended ``T.cast`` / ``T.Cast`` dtypes on Ascend."""

import pytest
import torch
import tilelang
import tilelang.ascend.language as T
import tilelang.testing


N = 256
LANES = 128

E4 = "float8_e4m3fn"
E5 = "float8_e5m2"

DTYPE_BITS = {
    "bool": 8,  # a bool element occupies one byte in UB storage
    "int8": 8,
    "uint8": 8,
    E4: 8,
    E5: 8,
    "int16": 16,
    "uint16": 16,
    "float16": 16,
    "bfloat16": 16,
    "int32": 32,
    "uint32": 32,
    "float32": 32,
    "int64": 64,
    "uint64": 64,
}

PAIRS = [
    ("uint8", "bfloat16"),
    ("uint8", E4),
    ("uint8", E5),
    ("int8", "bfloat16"),
    ("int8", E4),
    ("int8", E5),
    ("uint16", "bfloat16"),
    ("uint16", E4),
    ("uint16", E5),
    ("int16", "bfloat16"),
    ("int16", E4),
    ("int16", E5),
    ("uint32", "bfloat16"),
    ("uint32", E4),
    ("uint32", E5),
    ("int32", "bfloat16"),
    ("int32", E4),
    ("int32", E5),
    ("uint64", "bfloat16"),
    ("uint64", E4),
    ("uint64", E5),
    ("int64", "bfloat16"),
    ("int64", E4),
    ("int64", E5),
    ("float16", "uint32"),
    ("float16", "uint64"),
    ("float16", "bfloat16"),
    ("float16", E4),
    ("float16", E5),
    ("float32", "uint64"),
    ("float32", "bfloat16"),
    ("float32", E4),
    ("float32", E5),
    ("bfloat16", "uint8"),
    ("bfloat16", "int8"),
    ("bfloat16", "uint16"),
    ("bfloat16", "int16"),
    ("bfloat16", "uint32"),
    ("bfloat16", "int32"),
    ("bfloat16", "uint64"),
    ("bfloat16", "int64"),
    ("bfloat16", "float16"),
    ("bfloat16", "float32"),
    ("bfloat16", E4),
    ("bfloat16", E5),
    ("bfloat16", "bool"),
    (E4, "uint8"),
    (E4, "int8"),
    (E4, "uint16"),
    (E4, "int16"),
    (E4, "uint32"),
    (E4, "int32"),
    (E4, "uint64"),
    (E4, "int64"),
    (E4, "float16"),
    (E4, "float32"),
    (E4, "bfloat16"),
    (E4, E5),
    (E4, "bool"),
    (E5, "uint8"),
    (E5, "int8"),
    (E5, "uint16"),
    (E5, "int16"),
    (E5, "uint32"),
    (E5, "int32"),
    (E5, "uint64"),
    (E5, "int64"),
    (E5, "float16"),
    (E5, "float32"),
    (E5, "bfloat16"),
    (E5, E4),
    (E5, "bool"),
    ("bool", E4),
    ("bool", E5),
]


def _physical_lanes(dtype: str) -> int:
    return 256 * 8 // DTYPE_BITS[dtype]


def _storage_len(dtype: str, extent: int) -> int:
    padded = ((extent + LANES - 1) // LANES) * LANES
    return max(padded, padded - LANES + _physical_lanes(dtype))


def _torch_dtype(name: str) -> torch.dtype:
    if name == E4:
        return torch.float8_e4m3fn
    if name == E5:
        return torch.float8_e5m2
    return getattr(torch, name)


@tilelang.jit(target="ascend")
def cast_kernel(n: int, storage: int, in_dtype: T.dtype, out_dtype: T.dtype):
    @T.prim_func
    def main(A: T.Tensor((storage,), in_dtype), C: T.Tensor((storage,), out_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((storage,), in_dtype)
            c = T.alloc_shared((storage,), out_dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(n):
                    c[i] = T.cast(a[i], out_dtype)
            T.copy(c, C)

    return main


@tilelang.jit(target="ascend")
def cast_ctor_kernel(n: int, storage: int, in_dtype: T.dtype, out_dtype: T.dtype):
    @T.prim_func
    def main(A: T.Tensor((storage,), in_dtype), C: T.Tensor((storage,), out_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((storage,), in_dtype)
            c = T.alloc_shared((storage,), out_dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(n):
                    c[i] = T.Cast(out_dtype, a[i])
            T.copy(c, C)

    return main


def _make_input(src: str, n: int) -> torch.Tensor:
    if src == "bool":
        return torch.arange(n) % 3 == 0
    if src in ("float16", "bfloat16", "float32", E4, E5):
        base = (torch.arange(n, dtype=torch.float64) - n // 2) * 0.5
        return base.to(_torch_dtype(src))
    if src.startswith("uint"):
        x = torch.arange(n, dtype=torch.int64) * 7
    else:
        x = torch.arange(n, dtype=torch.int64) - n // 2
    return x.to(_torch_dtype(src))


def _reference_convert(x_cpu: torch.Tensor, src: str, dst: str) -> torch.Tensor:
    if dst == "bool":
        return x_cpu != 0
    float_src = src in ("float16", "bfloat16", "float32", E4, E5)
    int_dsts = ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")
    if dst in int_dsts:
        base = x_cpu.to(torch.float64) if float_src else x_cpu.to(torch.int64)
        return base.to(_torch_dtype(dst))
    return x_cpu.to(_torch_dtype(dst))


def _comparable(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.bool:
        return tensor.to(torch.uint8)
    if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return tensor.view(torch.uint8)
    if tensor.dtype in (torch.uint16, torch.uint32, torch.uint64):
        return tensor.to(torch.int64).to(torch.float64)
    return tensor.to(torch.float64)


def _run_cast(kernel, src: str, dst: str):
    storage = _storage_len(src, N)
    x_cpu = _make_input(src, storage)
    x_npu = x_cpu.to("npu")
    y_npu = torch.empty(storage, dtype=_torch_dtype(dst), device="npu")
    kernel(x_npu, y_npu)
    torch.npu.synchronize()
    got = y_npu.cpu()[:N]
    ref = _reference_convert(x_cpu[:N], src, dst)
    got_cmp = _comparable(got)
    ref_cmp = _comparable(ref)
    if not torch.equal(got_cmp, ref_cmp):
        diff = int((got_cmp != ref_cmp).sum().item())
        idx = (got_cmp != ref_cmp).nonzero().flatten()[:6].tolist()
        mismatch = [[i, float(got_cmp[i]), float(ref_cmp[i])] for i in idx]
        raise AssertionError(f"{src}->{dst}: diff {diff}/{got_cmp.numel()}, first mismatches: {mismatch}")


@pytest.mark.parametrize("src,dst", PAIRS, ids=[f"{src}->{dst}" for src, dst in PAIRS])
def test_ascend_cast(src, dst):
    storage = _storage_len(src, N)
    kernel = cast_kernel(N, storage, src, dst)
    _run_cast(kernel, src, dst)


@pytest.mark.parametrize(
    "src,dst",
    [
        ("uint8", "bfloat16"),
        ("float32", "uint64"),
        ("bfloat16", "bool"),
        (E4, "float16"),
        ("bool", E5),
    ],
    ids=["uint8->bfloat16", "float32->uint64", "bfloat16->bool", f"{E4}->float16", f"bool->{E5}"],
)
def test_ascend_cast_ctor(src, dst):
    storage = _storage_len(src, N)
    kernel = cast_ctor_kernel(N, storage, src, dst)
    _run_cast(kernel, src, dst)


if __name__ == "__main__":
    tilelang.testing.main()
