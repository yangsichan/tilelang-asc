"""CPU reference checks and Ascend device correctness tests for BF16 RMSNorm."""

import pytest
import torch

from examples.ascend.rmsnorm.reference import forward_backward_ref
from examples.ascend.rmsnorm.rmsnorm import _AIV_CORES, rms_norm_bwd, rms_norm_fwd


@pytest.fixture(scope="module")
def npu_config() -> tuple[torch.device, int]:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    device = torch.device("npu", torch.npu.current_device())
    properties = torch.npu.get_device_properties(device)
    aiv_cores = getattr(properties, "vector_core_num", 0) or properties.multi_processor_count
    return device, min(aiv_cores, _AIV_CORES)


@pytest.mark.parametrize("has_gamma", (False, True), ids=("no-gamma", "gamma"))
def test_reference_known_values(has_gamma: bool) -> None:
    x = torch.zeros((2, 64), dtype=torch.bfloat16, device="cpu")
    x[1, ::2] = 1
    x[1, 1::2] = -1
    dy = torch.ones_like(x)
    dy[1] = x[1]
    gamma = torch.full((64,), 2, dtype=x.dtype, device=x.device) if has_gamma else None

    y, rstd, dx, dg = forward_backward_ref(dy, x, x.size(1), gamma)
    expected_rstd = torch.tensor((1e-7, 1 + 1e-7), dtype=torch.float32, device=x.device).rsqrt()
    normalized = x.float() * expected_rstd[:, None]
    scale = 2 if has_gamma else 1
    expected_dx = dy.float() * expected_rstd[:, None] * scale
    # The second row has unit mean square and DY parallel to X.
    expected_dx[1] = dy[1].float() * scale * 1e-7 * expected_rstd[1].pow(3)
    torch.testing.assert_close(rstd, expected_rstd)
    torch.testing.assert_close(y, (normalized * scale).to(x.dtype))
    torch.testing.assert_close(dx, expected_dx.to(x.dtype), rtol=0, atol=1e-6)
    if has_gamma:
        torch.testing.assert_close(dg, (dy.float() * normalized).sum(dim=0).to(x.dtype))
    else:
        assert dg is None


@pytest.mark.parametrize(
    "rows,dim,has_gamma",
    [
        pytest.param(1, 64, False, id="single-row-no-gamma"),
        pytest.param(4, 1792, True, id="short-backward"),
        pytest.param(64, 1792, True, id="two-rows-per-block"),
        pytest.param(65, 1792, True, id="odd-row-tail"),
        pytest.param(128, 256, True, id="gamma-register-cache"),
        pytest.param(129, 192, False, id="non-power-of-two-dim"),
        pytest.param(4096, 1792, True, id="column-first"),
        pytest.param(256, 8192, True, id="max-dim"),
    ],
)
def test_rmsnorm(npu_config: tuple[torch.device, int], rows: int, dim: int, has_gamma: bool) -> None:
    device, aiv_cores = npu_config
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(rows, dim, generator=generator, device="cpu").to(torch.bfloat16)
    gamma = torch.randn(dim, generator=generator, device="cpu").to(torch.bfloat16) if has_gamma else None
    dy = torch.randn(rows, dim, generator=generator, device="cpu").to(torch.bfloat16)
    y_ref, rstd_ref, dx_ref, dg_ref = forward_backward_ref(dy, x, dim, gamma)

    x_device = x.to(device)
    gamma_device = gamma.to(device) if gamma is not None else None
    y, rstd = rms_norm_fwd(x_device, dim, gamma_device, aiv_cores=aiv_cores)
    dx, dg = rms_norm_bwd(dy.to(device), x_device, dim, gamma_device, rstd, aiv_cores=aiv_cores)

    for name, actual, expected in (("Y", y, y_ref), ("RSTD", rstd, rstd_ref), ("DX", dx, dx_ref), ("DG", dg, dg_ref)):
        if expected is None:
            assert actual is None, name
        else:
            assert actual is not None, name
            torch.testing.assert_close(actual.cpu(), expected, atol=1e-2, rtol=1e-2, msg=lambda msg, name=name: f"{name}\n{msg}")
