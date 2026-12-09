"""Correctness verification and benchmark runner for M3 sparse GQA on Ascend 950."""

import argparse
import math
import statistics

import tilelang
import torch
import torch_npu

from examples.ascend.m3_sparse_gqa.prefill import PREFILL_MODES
from examples.ascend.m3_sparse_gqa.testing import (
    ALL_CASES,
    bind_board,
    board_tensors,
    check_output,
    check_rows,
    edge_inputs,
    make_inputs,
    time_round,
)


def run_case(inputs, max_q, label, args, *, layout="NHD", edge=False):
    device_inputs = board_tensors(inputs, layout=layout)
    runs = {}
    rows = check_rows(inputs[4], inputs[6], edge or args.check_all)
    for mode in args.modes:
        print(f"BUILD {label} mode={mode}", flush=True)
        launch, out = bind_board(device_inputs, max_q, args.cores, mode, args.fp8_mode)
        launch()
        torch.npu.synchronize()
        host = out.cpu()
        if not torch.isfinite(host.float()).all():
            raise AssertionError(f"{label} {mode} has non-finite output")
        max_fp32_err, rel_rms = check_output(host, inputs, rows)
        print(
            f"VERIFY {label} mode={launch.resolved_mode} fp32_max_abs={max_fp32_err:.5g} rel_rms={rel_rms:.4g}",
            flush=True,
        )
        runs[mode] = launch

    if edge or args.no_bench:
        return

    for _ in range(args.warmup):
        for launch in runs.values():
            launch()
    torch.npu.synchronize()

    modes = list(runs)
    samples = {m: [] for m in modes}
    for r in range(args.rounds):
        first = r % len(modes)
        for m in modes[first:] + modes[:first]:
            samples[m].append(time_round(runs[m], args.repeat))

    base_us = statistics.median(samples[modes[0]])
    for m in modes:
        med = statistics.median(samples[m])
        p90 = sorted(samples[m])[math.ceil(0.9 * len(samples[m])) - 1]
        parts = [f"RESULT {label} {runs[m].resolved_mode} median_us={med:.2f} p90_us={p90:.2f}"]
        if len(modes) > 1:
            parts.append(f"speedup={base_us / med:.3f}")
        if hasattr(runs[m], "sched_only"):
            sched_us = statistics.median(time_round(runs[m].sched_only, args.repeat) for _ in range(args.rounds))
            parts.append(f"sched_us={sched_us:.2f} attn_us={med - sched_us:.2f}")
        print(" ".join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=PREFILL_MODES, default=["auto"])
    parser.add_argument(
        "--fp8-mode",
        choices=("native", "bf16-cast"),
        default="native",
        help="native: FP8 Q/K Cube + FP8 output (default); bf16-cast: external BF16 casts",
    )
    parser.add_argument("--dtype", choices=("all", "bf16", "fp16", "fp8"), default="all")
    parser.add_argument("--case", help="Substring filter on case name, e.g. B8-Q1024")
    parser.add_argument("--skip-edges", action="store_true")
    parser.add_argument("--no-bench", action="store_true", help="Run correctness checks only")
    parser.add_argument("--cores", type=int, default=28)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--check-all", action="store_true")
    args = parser.parse_args()

    if not torch.npu.is_available():
        raise SystemExit("This benchmark requires an available Ascend NPU.")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print(
        f"DEVICE {torch.npu.get_device_name()} torch={torch.__version__} "
        f"torch_npu={torch_npu.__version__} tilelang={tilelang.__version__} "
        f"seed={args.seed} cores={args.cores} modes={','.join(args.modes)} "
        f"fp8_mode={args.fp8_mode}",
        flush=True,
    )

    dtype_map = {"bf16": "bfloat16", "fp16": "float16", "fp8": "float8_e4m3fn"}
    cases = [c for c in ALL_CASES if (args.dtype == "all" or c.dtype == dtype_map[args.dtype]) and (not args.case or args.case in c.name)]

    with torch.inference_mode():
        if not args.skip_edges:
            run_case(edge_inputs(torch.bfloat16, args.seed), 5, "edges-bf16", args, layout="NHD", edge=True)
            if args.dtype in ("all", "fp8"):
                run_case(edge_inputs(torch.float8_e4m3fn, args.seed), 5, "edges-fp8", args, layout="NHD", edge=True)
        for case in cases:
            try:
                inputs = make_inputs(
                    [case.query] * case.batch,
                    [case.kv] * case.batch,
                    case.topk,
                    getattr(torch, case.dtype),
                    args.seed,
                )
                run_case(inputs, case.query, case.name, args, layout=case.layout)
            except Exception as exc:
                print(f"ERROR {case.name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
