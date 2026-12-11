"""CPU reference checks and Ascend device correctness tests for BF16 RMSNorm."""

import pytest
import torch

from examples.ascend.rmsnorm.reference import forward_backward_ref, gamma_grad_ref, torch_ref
from examples.ascend.rmsnorm.rmsnorm import _AIV_CORES, _format_fwd_config, rms_norm_bwd, rms_norm_fwd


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
        torch.testing.assert_close(dg, (dy.float() * normalized).sum(dim=0))
        chunked_dg = gamma_grad_ref(dy.repeat(2, 1), x.repeat(2, 1), rstd.repeat(2), chunk_rows=1)
        torch.testing.assert_close(chunked_dg, dg * 2)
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
        pytest.param(1025, 2304, True, id="gamma-reduction-tight-ub"),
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


def test_streaming_forward_tail(npu_config: tuple[torch.device, int]) -> None:
    device, aiv_cores = npu_config
    # One row past the L2 threshold exercises the cyclic partition and partial final wave.
    rows, dim = 8193, 8192
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(rows, dim, generator=generator, device="cpu").to(torch.bfloat16)
    y_ref, rstd_ref = torch_ref(x, dim, gamma=None)
    y, rstd = rms_norm_fwd(x.to(device), dim, gamma=None, aiv_cores=aiv_cores)

    torch.testing.assert_close(y.cpu(), y_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(rstd.cpu(), rstd_ref, atol=1e-2, rtol=1e-2)


def bench_rmsnorm(rows: int, dim: int, aiv_cores: int, direction: str, rounds: int = 3) -> None:
    """Compare TileLang and CANN device time for one direction."""
    from functools import partial
    from math import comb
    from statistics import median

    import torch_npu
    from tilelang.profiler import do_bench

    from examples.ascend.rmsnorm.kernel import _EPSILON, _LANES, _MAX_DIM

    if rows <= 0 or aiv_cores <= 0 or dim <= 0 or dim > _MAX_DIM or dim % _LANES:
        raise ValueError(f"rows and aiv_cores must be positive, with dim a multiple of {_LANES} up to {_MAX_DIM}")
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    device = torch.device("npu", torch.npu.current_device())
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(rows, dim, generator=gen, device="cpu").to(torch.bfloat16).to(device)
    gamma = torch.randn(dim, generator=gen, device="cpu").to(torch.bfloat16).to(device)

    if direction == "bwd":
        dy = torch.randn(rows, dim, generator=gen, device="cpu").to(torch.bfloat16).to(device)
        y, rstd = torch_npu.npu_rms_norm(x, gamma, _EPSILON)
        del y
        tilelang_call = partial(rms_norm_bwd, dy, x, dim, gamma, rstd.reshape(rows), aiv_cores=aiv_cores)
        cann_call = partial(torch.ops.npu.npu_rms_norm_backward, dy, x, gamma, rstd)
    else:
        print(_format_fwd_config(rows, dim, aiv_cores, has_gamma=True), flush=True)
        tilelang_call = partial(rms_norm_fwd, x, dim, gamma, aiv_cores=aiv_cores)
        cann_call = partial(torch_npu.npu_rms_norm, x, gamma, _EPSILON)

    result, aux = tilelang_call()
    result_cann, aux_cann = cann_call()
    if direction == "bwd" and (aux.dtype != torch.float32 or aux_cann.dtype != torch.float32):
        raise RuntimeError(f"Expected FP32 DG from both implementations, got TileLang={aux.dtype}, CANN={aux_cann.dtype}")
    tolerance = {"atol": 1e-2, "rtol": 1e-2}
    torch.testing.assert_close(result.cpu(), result_cann.cpu(), **tolerance)
    del result, result_cann
    aux_cpu = aux.cpu()
    aux_cann_cpu = aux_cann.cpu().reshape(aux.shape)
    del aux, aux_cann
    try:
        torch.testing.assert_close(aux_cpu, aux_cann_cpu, **tolerance)
    except AssertionError:
        if direction == "bwd":
            print("[DG diagnosis] Computing a chunked CPU reference with the shared RSTD", flush=True)
            dg_ref = gamma_grad_ref(dy, x, rstd)
            for name, dg in (("TileLang", aux_cpu), ("CANN", aux_cann_cpu)):
                mismatches = (~torch.isclose(dg, dg_ref, **tolerance)).sum().item()
                abs_error = (dg - dg_ref).abs()
                column = abs_error.argmax().item()
                print(
                    f"[DG vs CPU] {name} mismatched={mismatches}/{dg_ref.numel()} "
                    f"max_abs_err={abs_error[column].item():.6g} column={column} "
                    f"got={dg[column].item():.6g} ref={dg_ref[column].item():.6g}",
                    flush=True,
                )
        raise
    print(f"ACCURACY: PASS | {direction} BF16 [{rows}, {dim}] | aiv_cores={aiv_cores} | eps={_EPSILON:g}", flush=True)

    calls = (("TileLang", tilelang_call), ("CANN", cann_call))
    samples = {name: [] for name, _ in calls}
    deltas = []
    for round_idx in range(rounds):
        for name, fn in (calls if round_idx % 2 == 0 else reversed(calls)):
            time_us = 1e3 * do_bench(fn, backend="msprof", device=device, _n_warmup=30, _n_repeat=50)
            samples[name].append(time_us)
            print(f"[round {round_idx + 1}] {name}: {time_us:.3f} us", flush=True)
        delta = samples["TileLang"][-1] - samples["CANN"][-1]
        deltas.append(delta)
        print(f"[round {round_idx + 1}] TileLang - CANN = {delta:+.3f} us", flush=True)

    tilelang_us = median(samples["TileLang"])
    cann_us = median(samples["CANN"])
    print(f"[median] TileLang {tilelang_us:.3f} us | CANN {cann_us:.3f} us | {cann_us / tilelang_us:.4f}x")
    wins = sum(delta < 0 for delta in deltas)
    losses = sum(delta > 0 for delta in deltas)
    # The one-sided sign test treats a win and loss as equally likely under the null.
    non_ties = wins + losses
    sign_p = sum(comb(non_ties, count) for count in range(wins, non_ties + 1)) / (1 << non_ties)
    print(
        f"[paired] TileLang wins {wins}/{rounds} | median delta {median(deltas):+.3f} us "
        f"| range [{min(deltas):+.3f}, {max(deltas):+.3f}] us | sign p={sign_p:.4g}"
    )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Benchmark BF16 RMSNorm on Ascend.")
    parser.add_argument("--direction", choices=("fwd", "bwd"), default="fwd")
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--dim", type=int, default=1792)
    parser.add_argument("--aiv-cores", type=int, default=56)
    parser.add_argument("--rounds", type=int, default=3)
    bench_rmsnorm(**vars(parser.parse_args()))
