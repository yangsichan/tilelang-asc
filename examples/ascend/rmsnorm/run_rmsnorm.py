"""Run a single RMSNorm shape for diagnostics and profiling."""

import argparse
import statistics
import time
from collections.abc import Callable

import torch

from .reference import forward_backward_ref, torch_ref
from .rmsnorm import _AIV_CORES, rms_norm_bwd, rms_norm_fwd


def bench(fn: Callable[[], object], device: torch.device, iters: int, warmup: int) -> float:
    """Return the median synchronized launcher time in milliseconds."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        if device.type == "npu":
            torch.npu.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device.type == "npu":
            torch.npu.synchronize(device)
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def main() -> None:
    """Validate one shape and optionally time its launchers."""
    import torch_npu  # noqa: F401 (register the NPU device)
    import tilelang

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=600_000, help="number of normalized rows")
    ap.add_argument("--dim", type=int, default=1792, help="normalized dimension")
    ap.add_argument("--fwd-only", action="store_true", help="validate and time forward only")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--no-bench", action="store_true", help="keep accuracy checks; let external msopprof measure performance")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--aiv-cores",
        type=int,
        default=_AIV_CORES,
        help="available AIV blocks (default: %(default)s); forward may use fewer for short inputs",
    )
    ap.add_argument("--fwd-tile-rows", type=int, choices=(8, 16), help="optional row cap for forward tiles; defaults to automatic sizing")
    ap.add_argument(
        "--bwd-dma-rows",
        type=int,
        choices=(4, 8, 32),
        help="override backward DMA tile rows; omit to select by UB capacity and workload size",
    )
    args = ap.parse_args()
    if args.rows <= 0:
        ap.error("--rows must be a positive integer")
    if args.aiv_cores <= 0:
        ap.error("--aiv-cores must be a positive integer")

    if args.device is not None:
        device = torch.device(args.device)
    elif torch.npu.is_available():
        device = torch.device("npu")
    else:
        raise SystemExit("No Ascend NPU available — TileLang kernels require an NPU.")
    torch.npu.set_device(device)

    from .kernel import _EPSILON, _LANES, _MAX_DIM, _bwd_config, _fwd_config, _fwd_gamma_vectors, _fwd_y_cache_ctrl

    if args.dim <= 0 or args.dim > _MAX_DIM or args.dim % _LANES:
        raise SystemExit(f"keep dim a positive multiple of 64 and <= {_MAX_DIM}")

    dtype = torch.bfloat16
    rtol = atol = 1e-2

    print("=" * 72)
    print(
        f"rms_norm | device={device} dtype=bf16 rows={args.rows} dim={args.dim} "
        f"seed={args.seed} eps={_EPSILON:g} fwd_tile_rows_max={args.fwd_tile_rows or 'auto'}"
    )
    if device.type == "npu":
        print(f"npu={torch.npu.get_device_name(device)} | torch={torch.__version__} | tilelang={tilelang.__version__}")
    print("=" * 72)

    # Generate BF16 inputs once so the CPU reference and NPU use the same values.
    gen = torch.Generator().manual_seed(args.seed)
    x = torch.randn(args.rows, args.dim, generator=gen).to(dtype)
    gamma = torch.randn(args.dim, generator=gen).to(dtype)
    if args.fwd_only:
        y_ref, rstd_ref = torch_ref(x, args.dim, gamma)
    else:
        dy = torch.randn(args.rows, args.dim, generator=gen).to(dtype)
        y_ref, rstd_ref, dx_ref, dgamma_ref = forward_backward_ref(dy, x, args.dim, gamma)

    xd = x.to(device)
    gd = gamma.to(device)
    fwd_options = {"aiv_cores": args.aiv_cores, "fwd_tile_rows": args.fwd_tile_rows}
    blocks, fwd_rows, _, waves, balanced = _fwd_config(args.rows, args.dim, args.aiv_cores, args.fwd_tile_rows)
    print(
        f"[forward config] blocks={blocks} dma_rows={fwd_rows} waves={waves} y_slots={2 if waves > 1 else 1} "
        f"partition={'balanced-rows' if balanced else 'contiguous-rows'} "
        f"y_cache_ctrl={_fwd_y_cache_ctrl(args.rows, args.dim)} "
        f"gamma_regs={_fwd_gamma_vectors(args.dim, fwd_rows, True)}",
        flush=True,
    )
    y_dev, rstd_dev = rms_norm_fwd(xd, args.dim, gd, **fwd_options)

    def rel_l2(dev_t: torch.Tensor, ref_t: torch.Tensor) -> float:
        return ((dev_t.float() - ref_t.float()).norm() / (ref_t.float().norm() + 1e-12)).item()

    def report(name: str, dev_t: torch.Tensor, ref_t: torch.Tensor) -> bool:
        m = (dev_t.cpu() - ref_t).abs().max().item()
        ok = torch.allclose(dev_t.cpu(), ref_t, rtol=rtol, atol=atol)
        print(f"[{name}] max_abs_err={m:.3e}  rel_l2={rel_l2(dev_t.cpu(), ref_t):.3e}  acc_ok={ok}")
        return ok

    ok = report("forward  y ", y_dev, y_ref)
    rstd_ok = report("forward rstd", rstd_dev, rstd_ref)
    ok = ok and rstd_ok
    del y_dev
    bwd_options = {"aiv_cores": args.aiv_cores, "bwd_dma_rows": args.bwd_dma_rows}
    if not args.fwd_only:
        _, dma_rows, cache, column_first = _bwd_config(args.rows, args.dim, True, args.aiv_cores, args.bwd_dma_rows)
        strategy = "column-first" if column_first else "register-cache" if cache else "row-first"
        print(f"[backward config] blocks={args.aiv_cores} dma_rows={dma_rows} strategy={strategy} dg=per-core", flush=True)
        if args.no_bench:
            # Release cached forward output memory before profiler replay.
            torch.npu.empty_cache()
        dyd = dy.to(device)
        dx_dev, dgamma_dev = rms_norm_bwd(dyd, xd, args.dim, gd, rstd_dev, **bwd_options)
        dx_ok = report("backward dx", dx_dev, dx_ref)
        dg_ok = report("backward dg", dgamma_dev, dgamma_ref)
        ok = ok and dx_ok and dg_ok
    print(f"ACCURACY: {'PASS' if ok else 'FAIL'}")

    if not ok:
        raise SystemExit(1)
    if args.no_bench:
        return

    fwd_ms = bench(lambda: rms_norm_fwd(xd, args.dim, gd, **fwd_options), device, args.iters, 10)
    print(f"[forward launcher ] {fwd_ms:.4f} ms")
    if args.fwd_only:
        return
    bwd_ms = bench(lambda: rms_norm_bwd(dyd, xd, args.dim, gd, rstd_dev, **bwd_options), device, args.iters, 10)
    print(f"[backward launcher] {bwd_ms:.4f} ms")


if __name__ == "__main__":
    main()
