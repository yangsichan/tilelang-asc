"""Device regression tests for M3 paged sparse GQA on Ascend 950."""

import pytest
import torch

from examples.ascend.m3_sparse_gqa.kernel import PAGE
from examples.ascend.m3_sparse_gqa.prefill import clear_kernel_cache
from examples.ascend.m3_sparse_gqa.testing import (
    bind_board,
    board_tensors,
    check_output,
    check_rows,
    edge_inputs,
    make_inputs,
)


def _require_npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)


def _run_and_verify(inputs, max_q, *, layout="NHD", mode="auto", fp8_mode="native", check_all=True):
    on_device = board_tensors(inputs, layout=layout)
    launch, out = bind_board(on_device, max_q=max_q, mode=mode, fp8_mode=fp8_mode)
    launch()
    torch.npu.synchronize()
    host = out.cpu()
    assert torch.isfinite(host.float()).all(), "non-finite output detected"
    rows = check_rows(inputs[4], inputs[6], check_all=check_all)
    check_output(host, inputs, rows)
    return launch


@pytest.mark.parametrize(
    ("dtype", "fp8_mode"),
    [
        (torch.bfloat16, "native"),
        (torch.float8_e4m3fn, "native"),
        (torch.float8_e4m3fn, "bf16-cast"),
    ],
    ids=["bf16", "fp8-native", "fp8-bf16cast"],
)
def test_ragged_edge_cases(dtype, fp8_mode):
    _require_npu()
    inputs = edge_inputs(dtype, seed=17)
    _run_and_verify(inputs, max_q=5, layout="NHD", fp8_mode=fp8_mode, check_all=True)


@pytest.mark.parametrize(
    ("dtype", "layout"),
    [
        (torch.bfloat16, "NHD"),
        (torch.bfloat16, "HND"),
        (torch.float16, "NHD"),
        (torch.float8_e4m3fn, "NHD"),
        (torch.float8_e4m3fn, "HND"),
    ],
    ids=["bf16-NHD", "bf16-HND", "fp16-NHD", "fp8-NHD", "fp8-HND"],
)
def test_dtypes_and_layouts(dtype, layout):
    _require_npu()
    inputs = make_inputs([64, 48], [512, 384], topk=16, dtype=dtype, seed=17)
    _run_and_verify(inputs, max_q=64, layout=layout, check_all=True)


@pytest.mark.parametrize(
    "columns",
    [40, 68],
    ids=["compact-lut-40cols", "compact-linear-68cols"],
)
def test_compact_schedule_paths(columns):
    _require_npu()
    kv_len = columns * PAGE
    inputs = make_inputs([32], [kv_len], topk=16, dtype=torch.bfloat16, seed=17)
    launch = _run_and_verify(inputs, max_q=32, layout="NHD", check_all=True)
    assert "compact" in launch.resolved_mode


def test_large_topk_64():
    _require_npu()
    inputs = make_inputs([32], [2048], topk=64, dtype=torch.bfloat16, seed=17)
    _run_and_verify(inputs, max_q=32, layout="NHD", check_all=True)


def test_dynamic_shape_kernel_cache_reuse():
    _require_npu()
    clear_kernel_cache()
    first = make_inputs([16], [256], topk=16, dtype=torch.bfloat16, seed=17)
    launch1 = _run_and_verify(first, max_q=16, layout="NHD", check_all=True)
    assert "dyn:miss" in launch1.resolved_mode

    second = make_inputs([48, 32, 24], [1024, 768, 512], topk=16, dtype=torch.bfloat16, seed=19)
    launch2 = _run_and_verify(second, max_q=48, layout="NHD", check_all=True)
    assert "dyn:hit" in launch2.resolved_mode
