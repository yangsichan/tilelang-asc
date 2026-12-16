"""Pytest unit, codegen, and device correctness suite for Lightning Indexer Sparse Backward."""

from __future__ import annotations

import math
import os
import shutil

import pytest
import torch
import tilelang
import tilelang.testing

from examples.ascend.lightning_indexer.kernel import (
    STATIC_D,
    STATIC_H,
    STATIC_K,
    SUPPORTED_NUM_CORES,
    build_cast_fp32_to_bf16_kernel,
    build_lightning_indexer_sparse_bwd_kernel,
    build_zero_fp32_kernel,
    get_compile_count,
    lightning_indexer_sparse_bwd,
    reset_compile_cache,
)
from examples.ascend.lightning_indexer.reference import (
    SPEC_THRESHOLDS,
    compute_accuracy_metrics,
    make_causal_random_indices,
    make_random_indices,
    make_unique_topk_indices,
    ref_lightning_indexer_sparse_bwd,
    ref_lightning_indexer_sparse_bwd_analytical,
    ref_lightning_indexer_sparse_fwd,
)


def _assert_npu_case(
    q_cpu: torch.Tensor,
    k_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    idx_cpu: torch.Tensor,
    dI_cpu: torch.Tensor,
    *,
    scale: float,
    num_cores: int,
    use_analytical_ref: bool = False,
    expect_all_zero: bool = False,
    zero_query_rows: list[tuple[int, int]] | None = None,
) -> None:
    B, S_q, H, D = q_cpu.shape
    S_k = k_cpu.shape[1]

    q_npu = q_cpu.to("npu")
    k_npu = k_cpu.to("npu")
    w_npu = w_cpu.to("npu")
    idx_npu = idx_cpu.to("npu")
    dI_npu = dI_cpu.to("npu")

    # Pre-fill outputs with NaN sentinels so any unwritten element is immediately caught.
    dq_out = torch.full((B, S_q, H, D), float("nan"), dtype=torch.bfloat16).to("npu")
    dk_out = torch.full((B, S_k, D), float("nan"), dtype=torch.bfloat16).to("npu")
    dw_out = torch.full((B, S_q, H), float("nan"), dtype=torch.float32).to("npu")

    dq_npu, dk_npu, dw_npu = lightning_indexer_sparse_bwd(
        q_npu, k_npu, w_npu, idx_npu, dI_npu,
        scale=scale,
        num_cores=num_cores,
        dq_out=dq_out,
        dk_out=dk_out,
        dw_out=dw_out,
    )
    torch.npu.synchronize()

    # Verify inputs remain read-only.
    assert torch.equal(idx_npu.to("cpu"), idx_cpu)
    assert torch.equal(torch.isnan(dI_npu.to("cpu")), torch.isnan(dI_cpu))

    dq_act, dk_act, dw_act = dq_npu.to("cpu"), dk_npu.to("cpu"), dw_npu.to("cpu")

    # Sanitize invalid-slot NaNs for the PyTorch reference (autograd 0 * NaN = NaN).
    valid_mask = (idx_cpu >= 0) & (idx_cpu < S_k)
    dI_ref_in = torch.where(valid_mask, dI_cpu, torch.zeros_like(dI_cpu))
    ref_fn = ref_lightning_indexer_sparse_bwd_analytical if use_analytical_ref else ref_lightning_indexer_sparse_bwd
    dq_ref, dk_ref, dw_ref = ref_fn(q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref_in, scale=scale)

    for name, act, ref in (("dq", dq_act, dq_ref), ("dk", dk_act, dk_ref), ("dw", dw_act, dw_ref)):
        m = compute_accuracy_metrics(name, act, ref)
        thr = SPEC_THRESHOLDS[name]
        assert m.passes(min_cos=thr["min_cos"], max_rel_l2=thr["max_rel_l2"]), f"{name} accuracy failed: {m}"
        if expect_all_zero:
            assert m.max_abs_error == 0.0, f"{name} expected strict all-zero, got max_abs={m.max_abs_error}"

    if zero_query_rows:
        for b, t in zero_query_rows:
            assert dq_act[b, t].float().abs().max().item() == 0.0
            assert dw_act[b, t].float().abs().max().item() == 0.0


def test_cpu_reference_and_gradcheck():
    """Verify FP64 autograd gradcheck and Autograd vs Analytical FP32 equivalence on CPU."""
    torch.manual_seed(1234)
    B, S_q, S_k, H, D = 2, 4, 6, 3, 5
    q64 = torch.randn(B, S_q, H, D, dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(B, S_k, D, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(B, S_q, H, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor(
        [
            [
                [0, 1, 2, 3, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1, -1],
                [0, 1, 5, -1, 2, 99, -1, 4],
                [0, 1, 2, 3, 4, 5, -1, -1],
            ],
            [
                [0, 1, 2, -1, -1, -1, -1, -1],
                [5, 4, 3, 2, 1, 0, -1, -1],
                [0, 1, -1, -1, -1, -1, -1, -1],
                [3, 1, 4, 0, -1, -1, -1, -1],
            ],
        ],
        dtype=torch.int32,
    )
    scale = 1.0 / math.sqrt(D)
    assert torch.autograd.gradcheck(
        lambda q_, k_, w_: ref_lightning_indexer_sparse_fwd(q_, k_, w_, indices, scale=scale),
        (q64, k64, w64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    torch.manual_seed(100)
    q = torch.randn(1, 16, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(1, 600, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(1, 16, STATIC_H, dtype=torch.float32)
    dI = torch.randn(1, 16, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(1, 16, 600, STATIC_K, seed=7)
    dq_auto, dk_auto, dw_auto = ref_lightning_indexer_sparse_bwd(q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D), q_chunk_size=4)
    dq_ana, dk_ana, dw_ana = ref_lightning_indexer_sparse_bwd_analytical(q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D), q_chunk_size=4)
    for name, a, b in (("dq", dq_auto, dq_ana), ("dk", dk_auto, dk_ana), ("dw", dw_auto, dw_ana)):
        m = compute_accuracy_metrics(name, a, b)
        assert not m.has_nan and not m.has_inf and m.max_abs_error < 1e-4 and m.rel_l2_error < 1e-5


@pytest.mark.parametrize("num_cores", SUPPORTED_NUM_CORES)
def test_ascend_compile_and_codegen_audit(num_cores):
    """Offline Ascend 950 compilation & CCE audit (zero SIMT, zero asc_lock, no serialized scatter)."""
    if shutil.which("bisheng") is None and not os.environ.get("BISHENG_HOME"):
        pytest.skip("CANN bisheng compiler not available")

    prim_func = build_lightning_indexer_sparse_bwd_kernel(STATIC_H, STATIC_D, STATIC_K, num_cores=num_cores)
    compiled = tilelang.compile(prim_func, target="ascend", out_idx=[])
    src = compiled.get_kernel_source()
    assert src and len(src) > 100
    assert "__simt__" not in src and "asc_syncthreads" not in src
    assert "asc_lock" not in src
    assert src.count("asc_sync_pipe(PIPE_MTE3)") <= 2
    assert "asc_set_atomic_add_float" in src and "asc_set_atomic_none" in src
    assert "vcadd" in src and "vcvt" in src and "vsstb" in src and "asc_datacache_preload" in src
    assert "(0 <= a0) && (a0 < S_k_val)" in src and "(0 <= a1) && (a1 < S_k_val)" in src

    z_src = tilelang.compile(build_zero_fp32_kernel(STATIC_D, num_cores=num_cores), target="ascend", out_idx=[]).get_kernel_source()
    c_src = tilelang.compile(build_cast_fp32_to_bf16_kernel(STATIC_D, num_cores=num_cores), target="ascend", out_idx=[]).get_kernel_source()
    assert z_src and "__simt__" not in z_src and "asc_syncthreads" not in z_src
    assert c_src and "__simt__" not in c_src and "asc_syncthreads" not in c_src


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("num_cores", [28, 32])
def test_npu_basic_and_causal_ramp(num_cores):
    """Verify batched random_sorted, causal prefill ramp (t=0..511), and S_k < K on Ascend NPU."""
    # 1. Batched random_sorted + non-unit scale (gold autograd ref)
    torch.manual_seed(42)
    B, S_q, S_k = 2, 64, 1024
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=42)
    _assert_npu_case(q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D), num_cores=num_cores)

    # 2. Realistic causal prefill ramp: queries 0..510 have trailing -1; 511..1023 have full 512 causal Top-K
    B, S_q, S_k = 1, 1024, 1024
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=43)
    _assert_npu_case(q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D), num_cores=num_cores, use_analytical_ref=True)

    # 3. Short sequence S_k = 128 < K = 512 (trailing -1 padding on all rows)
    B, S_q, S_k = 1, 64, 128
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=44)
    _assert_npu_case(q, k, w, idx, dI, scale=1.0, num_cores=num_cores)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("num_cores", [28, 32])
def test_npu_boundary_and_defensive_contracts(num_cores):
    """Verify underfull grid, all-(-1) rows, invalid-slot NaN isolation, OOB guard, sink contention, all-negative ReLU."""
    torch.manual_seed(45)
    # 1. Underfull grid (S_q=16 < num_cores), non-BK-aligned valid counts, all-(-1) rows, NaN in invalid dI
    B, S_q, S_k = 1, 16, 600
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    vc = torch.tensor([[0, 73, 1, 63, 64, 65, 127, 128, 129, 0, 512, 255, 256, 333, 511, 0]], dtype=torch.int32)
    idx = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc, seed=45)
    dI_nan = torch.where(idx < 0, torch.full_like(dI, float("nan")), dI)
    _assert_npu_case(q, k, w, idx, dI_nan, scale=1.0, num_cores=num_cores, zero_query_rows=[(0, 0), (0, 9), (0, 15)])

    # 2. Defensive contract: shuffled -1 slots + OOB sentinel (>= S_k)
    idx_oob = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc, seed=46, shuffle_invalid=True)
    idx_oob[0, 1, 0] = S_k + 17
    _assert_npu_case(q, k, w, idx_oob, dI, scale=0.5, num_cores=num_cores, zero_query_rows=[(0, 0), (0, 9), (0, 15)])

    # 3. High-contention sink tokens (indices[..., 0:4] = [0, 1, 2, 3]) with causal random Top-K
    B, S_q, S_k = 1, 1024, 2048
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, sink_tokens=4, seed=47)
    _assert_npu_case(q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D), num_cores=num_cores, use_analytical_ref=True)

    # 4. All-negative dot products (strict all-zero output)
    B, S_q, S_k = 1, 64, 1024
    q_pos = torch.abs(torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)) + 0.5
    k_neg = -(torch.abs(torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)) + 0.5)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=48)
    _assert_npu_case(q_pos, k_neg, w, idx, dI, scale=1.0, num_cores=num_cores, expect_all_zero=True)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("num_cores", [28, 32])
def test_npu_dynamic_shape_reuse_and_accumulate_dk(num_cores):
    """Verify single-compile reuse across dynamic shapes, in-place buffer mutation, and accumulate_dk."""
    reset_compile_cache()
    for s_q, s_k in ((1024, 512), (4096, 2048), (8193, 4097)):
        q = torch.randn(1, s_q, STATIC_H, STATIC_D, dtype=torch.bfloat16).to("npu")
        k = torch.randn(1, s_k, STATIC_D, dtype=torch.bfloat16).to("npu")
        w = torch.randn(1, s_q, STATIC_H, dtype=torch.float32).to("npu")
        dI = torch.randn(1, s_q, STATIC_K, dtype=torch.float32).to("npu")
        idx = make_random_indices(1, s_q, s_k, STATIC_K, sorted_rows=True, seed=s_q + s_k).to("npu")
        dq, dk, dw = lightning_indexer_sparse_bwd(q, k, w, idx, dI, scale=1.0, num_cores=num_cores)
        torch.npu.synchronize()
        assert get_compile_count() == 1
        assert not torch.isnan(dq.to("cpu")).any()
        assert not torch.isnan(dk.to("cpu")).any()
        assert not torch.isnan(dw.to("cpu")).any()

    # In-place mutation of indices & dI at same device pointer + accumulate_dk=True
    torch.manual_seed(80)
    B, S_q, S_k = 1, 32, 600
    q_cpu = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k_cpu = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w_cpu = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI1_cpu = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx1_cpu = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=80)

    q_m, k_m, w_m, idx_m, dI_m = (t.to("npu") for t in (q_cpu, k_cpu, w_cpu, idx1_cpu, dI1_cpu))
    ws = torch.zeros(B, S_k, STATIC_D, dtype=torch.float32).to("npu")
    _, dk1, _ = lightning_indexer_sparse_bwd(q_m, k_m, w_m, idx_m, dI_m, dk_workspace=ws, num_cores=num_cores)
    torch.npu.synchronize()
    dk1_cpu = dk1.to("cpu")

    idx2_cpu = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=81)
    dI2_cpu = dI1_cpu * (-1.5)
    idx_m.copy_(idx2_cpu)
    dI_m.copy_(dI2_cpu)

    _, dk_acc, _ = lightning_indexer_sparse_bwd(
        q_m, k_m, w_m, idx_m, dI_m, dk_workspace=ws, accumulate_dk=True, num_cores=num_cores
    )
    torch.npu.synchronize()
    _, dk2_ref, _ = ref_lightning_indexer_sparse_bwd(q_cpu, k_cpu, w_cpu, idx2_cpu, dI2_cpu, scale=1.0)
    m_acc = compute_accuracy_metrics("dk_accumulated", dk_acc.to("cpu"), dk1_cpu.float() + dk2_ref)
    assert m_acc.passes(min_cos=SPEC_THRESHOLDS["dk"]["min_cos"], max_rel_l2=SPEC_THRESHOLDS["dk"]["max_rel_l2"])
