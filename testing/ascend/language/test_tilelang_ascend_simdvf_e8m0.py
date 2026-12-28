"""A6 SIMD conversions between BF16 values and E8M0 scale bytes.

Run the device cases directly on A6 or npusim with
ASCEND_NPU_ARCH=dav-9201 python3 test_tilelang_ascend_simdvf_e8m0.py
"""

from itertools import product

import torch

import tilelang
import tilelang.ascend.language as T
from tilelang.contrib.bisheng import get_npu_arch

A6_ARCHS = ("dav-9201", "dav-9202", "dav-920r1", "dav-920r2")
ROUND_CASES = [(None, [126, 127, 128, 129]), ("ROUND_Z", [126, 127, 127, 128])]
ROUNDTRIP_CASES = [(part, sat, mode, codes) for part, sat, (mode, codes) in product((0, 1), (True, False), ROUND_CASES)]


def _e8m0_kernel(round_mode, sat, part):
    @T.prim_func
    def kernel(
        X: T.Tensor((128,), "bfloat16"),
        Codes: T.Tensor((256,), "uint8"),
        Y: T.Tensor((128,), "bfloat16"),
    ):
        with T.Kernel(1):
            x_ub = T.alloc_shared((128,), "bfloat16")
            codes_ub = T.alloc_shared((256,), "uint8")
            y_ub = T.alloc_shared((128,), "bfloat16")
            T.copy(X, x_ub)
            with T.SimdVF():
                x = T.simd.vld(x_ub[0])
                scale = T.simd.vcvt(x, "float8_e8m0fnu", round=round_mode, sat=sat, part=part)
                y = T.simd.vcvt(scale, "bfloat16", part=part)
                T.simd.vsts(codes_ub[0], T.reinterpret(scale, "uint8x256"), dist="NORM_B8")
                T.simd.vsts(y_ub[0], y, dist="NORM_B16")
            T.copy(codes_ub, Codes)
            T.copy(y_ub, Y)

    return kernel


def _check_roundtrip(part, sat, round_mode, codes):
    kernel = tilelang.compile(_e8m0_kernel(round_mode, sat, part), target="ascend", out_idx=[1, 2])
    x = torch.tensor([0.5, 1.0, 1.5, 3.0], dtype=torch.bfloat16).repeat(32)
    packed, y = kernel(x.to("npu"))
    expected = torch.zeros(256, dtype=torch.uint8)
    expected[part::2] = torch.tensor(codes, dtype=torch.uint8).repeat(32)
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    # Normal E8M0 codes are BF16 exponents with a zero significand field.
    decoded = (expected[part::2].to(torch.int16) << 7).view(torch.bfloat16)
    torch.testing.assert_close(y.cpu(), decoded, rtol=0, atol=0)


if __name__ == "__main__":
    if get_npu_arch() not in A6_ARCHS:
        raise SystemExit("Set ASCEND_NPU_ARCH to your A6 target, e.g. dav-9201")

    for part, sat, round_mode, codes in ROUNDTRIP_CASES:
        print(f"round={round_mode} sat={sat} part={part}", end=" ", flush=True)
        _check_roundtrip(part, sat, round_mode, codes)
        print("PASS", flush=True)
    print(f"All {len(ROUNDTRIP_CASES)} E8M0 roundtrips passed.")
    raise SystemExit(0)


# Keep pytest and its device checks out of the standalone npusim run.
import pytest

import tilelang.testing
from tilelang.engine.lower import lower
from tvm import tirx
from tvm.target import Target


@pytest.mark.parametrize("round_mode, expected_round", [(None, "ROUND_C"), ("ROUND_Z", "ROUND_Z")])
@pytest.mark.parametrize("sat, expected_sat", [(True, "RS_ENABLE"), (False, "RS_DISABLE")])
@pytest.mark.parametrize("part, expected_part", [(0, "PART_EVEN"), (1, "PART_ODD")])
def test_e8m0_vcvt_codegen(round_mode, expected_round, sat, expected_sat, part, expected_part):
    target = Target({"kind": "ascend", "arch": "dav-9201"})
    source = lower(_e8m0_kernel(round_mode, sat, part), target=target).kernel_source
    narrow, widen = [line for line in source.splitlines() if "simd_inst::vcvt<" in line]
    assert "simd_inst::vcvt<fp8_e8_t>(" in narrow
    assert f", {expected_round}, {expected_sat}, {expected_part}, MODE_ZEROING)" in narrow
    assert "simd_inst::vcvt<bfloat16_t>(" in widen
    assert f", {expected_part}, MODE_ZEROING)" in widen


@pytest.mark.parametrize("dtype, expected", [("float8_e8m0fnu", "ROUND_C"), ("float8_e4m3fn", "ROUND_R"), ("float8_e5m2", "ROUND_R")])
def test_bf16_to_fp8_default_round(dtype, expected):
    x = tirx.Var("x", "bfloat16x128")
    mask = tirx.Var("mask", "boolx256")
    assert T.simd.vcvt(x, dtype, mask).args[2].value == expected


def test_e8m0_vcvt_partial_masks():
    x = tirx.Var("x", "bfloat16x128")
    narrow_mask = T.simd.pset(16, "PAT_VL64")
    wide_mask = T.simd.pset(8, "PAT_VL128")
    scale = T.simd.vcvt(x, "float8_e8m0fnu", mask=narrow_mask, round="ROUND_C", part=1)
    y = T.simd.vcvt(scale, "bfloat16", mask=wide_mask, part=1)
    assert scale.args[1].same_as(narrow_mask)
    assert y.args[1].same_as(wide_mask)


@pytest.mark.parametrize("src, dst", [("float32x64", "float8_e8m0fnu"), ("float8_e8m0fnux256", "float32")])
def test_e8m0_rejects_fp32(src, dst):
    with pytest.raises(ValueError, match="Unsupported vcvt conversion"):
        T.simd.vcvt(tirx.Var("x", src), dst, tirx.Var("mask", "boolx256"))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("part, sat, round_mode, codes", ROUNDTRIP_CASES)
def test_e8m0_vcvt_roundtrip(part, sat, round_mode, codes):
    if get_npu_arch() not in A6_ARCHS:
        pytest.skip("BF16/E8M0 vcvt requires A6")
    _check_roundtrip(part, sat, round_mode, codes)
