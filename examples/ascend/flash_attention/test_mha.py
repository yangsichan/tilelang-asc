"""pytest test for example_mha.py — MHA Mix kernel (SimdVF softmax)."""

import pytest
import torch

from core import max_relative_error
from example_mha import compile_mha, ref_program


@pytest.mark.parametrize(
    "actual,expected,error",
    [
        ([0.0, 0.0], [0.0, 0.0], 0.0),
        ([0.0, 1.0], [0.0, 0.0], float("inf")),
        ([1.0, -3.0], [1.0, -4.0], 0.25),
    ],
)
def test_max_relative_error(actual, expected, error):
    assert max_relative_error(torch.tensor(actual), torch.tensor(expected)) == error


@pytest.mark.parametrize(
    "dynamic,shapes",
    [
        pytest.param(False, ((4096, 4096),), id="static"),
        pytest.param(True, ((129, 128), (513, 256), (640, 384)), id="dynamic"),
    ],
)
def test_mha(dynamic, shapes):
    # Four Cube cores make the direct and split-KV cases independent of the device-wide core count.
    kernel = compile_mha(num_blocks=4) if dynamic else compile_mha(*shapes[0])
    device = torch.device("npu")
    torch.manual_seed(42)
    for q_len, kv_len in shapes:
        Q = torch.randn(q_len, 128, dtype=torch.bfloat16, device=device)
        K = torch.randn(kv_len, 128, dtype=torch.bfloat16, device=device)
        V = torch.randn(kv_len, 128, dtype=torch.bfloat16, device=device)

        output = kernel(Q, K, V).cpu()
        expected = ref_program(Q, K, V).cpu()
        assert output.shape == Q.shape
        assert output.dtype == torch.float32
        assert torch.isfinite(output).all()
        rel = max_relative_error(output, expected)
        assert rel < 0.05, f"q_len={q_len}, kv_len={kv_len}, rel={rel:.4f}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
