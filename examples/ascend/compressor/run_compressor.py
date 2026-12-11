"""Check and profile packed Compressor forward on Ascend 950."""

from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from examples.ascend.compressor.testing import cases, collect_environment, run_case, save_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        default=[128, 512, 2048, 8192],
        help="sweep T values",
    )
    parser.add_argument(
        "--hidden",
        nargs="+",
        type=int,
        choices=[4096, 7168],
        default=[7168],
        help="sweep H values",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        choices=["single", "packed"],
        default=["single", "packed"],
    )
    parser.add_argument(
        "--ascendc-cache-mode",
        choices=["auto", "linear", "ring"],
        default="linear",
        help="linear keeps the same native cache mode across all T",
    )
    parser.add_argument(
        "--suite",
        choices=["smoke", "baseline", "typical", "large", "decode", "sweep"],
        default="smoke",
    )
    parser.add_argument("--case", action="append", help="Exact case ID; repeat to select multiple cases")
    parser.add_argument(
        "--start-from",
        help="Resume from this case ID (inclusive); use a new output directory",
    )
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument(
        "--ratios", nargs="+", type=int, choices=[2, 4, 128], default=[4, 128], help="compression ratios; r2 uses overlap c=2 and is opt-in"
    )

    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["tilelang", "ascendc"],
        default=["tilelang", "ascendc"],
    )
    parser.add_argument(
        "--ascendc-module",
        default="cann_ops_transformer_custom",
        help="Installed wheel package used to register the Compressor operator",
    )
    parser.add_argument("--ascendc-op", default="cann_ops_transformer::compressor")
    parser.add_argument(
        "--ascendc-atol",
        type=float,
        default=1e-2,
        help="Native BF16 compressed diagnostic tolerance only",
    )
    parser.add_argument(
        "--ascendc-rtol",
        type=float,
        default=1e-2,
        help="Native BF16 compressed diagnostic tolerance only",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--profile-repeat", type=int, default=3)
    parser.add_argument(
        "--metrics",
        choices=[
            "PipeUtilization",
            "Memory",
            "MemoryL0",
            "MemoryUB",
            "ResourceConflictRatio",
        ],
        default="PipeUtilization",
    )
    parser.add_argument(
        "--do-bench",
        action="store_true",
        help="Also record TileLang do_bench(backend=msprof), as a secondary diagnostic",
    )
    parser.add_argument("--no-profile", action="store_true", help="Skip retained torch_npu/CANN profile")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results") / time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    args.variant = "packed-direct"
    args.ascendc_api = "wheel"
    if args.suite == "sweep":
        selected = []
        for h in args.hidden:
            for dim, ratio, overlap in ((512, 128, 1), (512, 4, 2), (128, 4, 2), (512, 2, 2), (128, 2, 2)):
                if ratio not in args.ratios:
                    continue
                for nt in args.tokens:
                    if not 4 <= nt <= 131072:
                        parser.error("sweep T must be in [4,131072]")
                    for layout in args.layouts:
                        lengths = [nt] if layout == "single" else [nt // 4 - 1, 1, nt // 4, nt - 2 * (nt // 4)]
                        past = [0] if layout == "single" else [ratio - 1] * 4
                        selected.append(
                            {
                                "id": f"h{h}-d{dim}-r{ratio}-c{overlap}-{layout}-t{nt}",
                                "H": h,
                                "D": dim,
                                "r": ratio,
                                "c": overlap,
                                "T": nt,
                                "N": len(lengths),
                                "lengths": lengths,
                                "past": past,
                            }
                        )
    else:
        selected = cases(args.suite, args.ratios)
    for case in selected:
        case["native_cache_mode"] = args.ascendc_cache_mode
    if args.case:
        known = {c["id"] for c in selected}
        if set(args.case) - known:
            parser.error("Unknown case IDs: " + ", ".join(sorted(set(args.case) - known)))
        selected = [c for c in selected if c["id"] in args.case]
    if args.start_from:
        ids = [case["id"] for case in selected]
        if args.start_from not in ids:
            parser.error("--start-from is not in the selected case list")
        selected = selected[ids.index(args.start_from) :]
    if args.list_cases:
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return
    if min(args.samples, args.repeat, args.profile_repeat) < 1 or args.warmup < 0:
        parser.error("samples/repeat/profile-repeat must be positive; warmup must be nonnegative")
    if not all(math.isfinite(v) and v >= 0 for v in (args.ascendc_atol, args.ascendc_rtol)):
        parser.error("native BF16 tolerances must be finite and nonnegative")
    if len(set(args.providers)) != len(args.providers):
        parser.error("duplicate providers")
    import torch
    import torch_npu  # noqa: F401 -- registers NPU device support
    import tilelang

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.npu.set_device(args.device)
    if not torch.npu.is_available():
        raise RuntimeError("Real NPU required; this runner does not invoke the simulator")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "shared").mkdir()
    from examples.ascend.compressor import kernel as module

    if "ascendc" not in args.providers:
        args.ascendc_module = ""
    save_json(args.output / "environment.json", collect_environment(torch, tilelang, args))
    save_json(args.output / "cases.json", selected)
    reports, failures = [], []
    for index, case in enumerate(selected):
        print(f"[{index + 1}/{len(selected)}] {case['id']}", flush=True)
        try:
            with torch.no_grad():
                reports.append(run_case(torch, tilelang, module, args, case, args.output))
        except Exception:
            failure = {"case": case["id"], "traceback": traceback.format_exc()}
            failures.append(failure)
            save_json(args.output / case["id"] / "failure.json", failure)
            print(failure["traceback"], file=sys.stderr, flush=True)
            if not args.continue_on_error:
                break
        finally:
            save_json(
                args.output / "summary.json",
                {
                    "completed": len(reports),
                    "expected": len(selected),
                    "failures": failures,
                    "results": reports,
                    "variant": args.variant,
                    "timing_policy": "fixed inputs, warm cache; TileLang preallocated, native wheel allocates outputs/in-place expanded cache; diagnostic comparison with different contracts",
                },
            )
    save_json(
        args.output / "environment_after.json",
        collect_environment(torch, tilelang, args),
    )
    with (args.output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case",
                "provider",
                "variant",
                "T",
                "N",
                "H",
                "D",
                "r",
                "c",
                "tokens_per_second",
                "us_per_token",
                "event_median_us",
                "event_min_us",
                "event_max_us",
                "scratch_bytes",
                "workspace_bytes",
                "accuracy",
                "comparison_contract",
                "cache_mode",
                "cache_bytes",
                "status",
            ],
        )
        writer.writeheader()
        for report in reports:
            for provider, info in report["implementations"].items():
                if "event" not in info:
                    writer.writerow(
                        {
                            "case": report["case"]["id"],
                            "provider": provider,
                            "status": info.get("status", "not_timed"),
                            "comparison_contract": "native_wheel_different_contract"
                            if args.ascendc_api == "wheel" and provider == "ascendc"
                            else "FP32_five_outputs",
                        }
                    )
                    continue
                writer.writerow(
                    {
                        "case": report["case"]["id"],
                        "provider": provider,
                        **{key: report["case"][key] for key in ("T", "N", "H", "D", "r", "c")},
                        "tokens_per_second": report["case"]["T"] * 1e6 / info["event"]["median"],
                        "us_per_token": info["event"]["median"] / report["case"]["T"],
                        "variant": args.variant if provider == "tilelang" else "",
                        "event_median_us": info["event"]["median"],
                        "event_min_us": info["event"]["min"],
                        "event_max_us": info["event"]["max"],
                        "scratch_bytes": info["setup"].get("scratch_bytes", ""),
                        "workspace_bytes": info["setup"].get("workspace_bytes", ""),
                        "accuracy": info["accuracy"]["status"],
                        "comparison_contract": "native_wheel_different_contract"
                        if args.ascendc_api == "wheel" and provider == "ascendc"
                        else "FP32_five_outputs",
                        "cache_mode": info["setup"].get("cache_mode", ""),
                        "cache_bytes": info["setup"].get("cache_bytes", ""),
                        "status": "timed_and_validated",
                    }
                )
    save_json(
        args.output / "artifact_manifest.json",
        {
            str(f.relative_to(args.output)): {
                "bytes": f.stat().st_size,
                "sha256": sha(f),
            }
            for f in sorted(args.output.rglob("*"))
            if f.is_file() and f.name != "artifact_manifest.json"
        },
    )
    if failures:
        raise SystemExit(1)
    print(f"Saved {len(reports)} cases to {args.output}", flush=True)


if __name__ == "__main__":
    main()
