"""Inputs, environment capture and retained CANN profiling for Compressor examples."""

from __future__ import annotations
import csv
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
INPUT_NAMES = (
    "x",
    "w_kv",
    "w_score",
    "ape",
    "cu_seqlens",
    "processed_lens",
    "kv_state",
    "score_state",
)
OUTPUT_NAMES = (
    "compressed",
    "out_cu_seqlens",
    "kv_state_out",
    "score_state_out",
    "processed_lens_out",
)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {
            "command": args,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except Exception as e:
        return {"command": args, "error": str(e)}


def cases(suite, ratios=(4, 128)):
    result = []
    configs = [
        (h, d, r, c) for h in (4096, 7168) for d, r, c in ((512, 128, 1), (512, 4, 2), (128, 4, 2), (512, 2, 2), (128, 2, 2)) if r in ratios
    ]
    for h, d, r, c in configs:
        fixtures = {
            "smoke": [("tail", [17], [r - 1])],
            "baseline": [("t128", [128], [0])],
            "typical": [
                ("t128", [128], [0]),
                ("t2048", [2048], [0]),
                ("ragged512", [127, 1, 128, 256], [0, r - 1, r + 1, 2 * r + 3]),
                ("boundary17", [0, 5, 12], [2**53 + r - 1, r - 1, 2 * r + 1]),
            ],
            "large": [
                ("t8192", [8192], [0]),
                ("packed8192", [2047, 1, 2048, 4096], [r - 1] * 4),
            ],
            "decode": [("decode", [1], [r - 1])],
        }[suite]
        for label, lengths, past in fixtures:
            result.append(
                {
                    "id": f"h{h}-d{d}-r{r}-c{c}-{label}",
                    "H": h,
                    "D": d,
                    "r": r,
                    "c": c,
                    "lengths": lengths,
                    "past": past,
                    "T": sum(lengths),
                    "N": len(lengths),
                }
            )
    return result


def collect_environment(torch, tilelang, args):
    import torch_npu

    versions = {}
    for name in (
        "torch",
        "torch-npu",
        "tilelang",
        "numpy",
        "cann-ops-transformer-custom",
        "cann-ops-transformer",
    ):
        try:
            from importlib.metadata import version

            versions[name] = version(name)
        except Exception:
            versions[name] = "unknown"
    source_files = [
        ROOT / name
        for name in (
            "kernel.py",
            "fwd.py",
            "testing.py",
            "run_compressor.py",
            "ascendc.py",
            "reference.py",
            "reference/compressor_original.py.txt",
        )
    ]
    info = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "args": vars(args),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "versions": versions,
        "module_origins": {m.__name__: m.__file__ for m in (torch, torch_npu, tilelang)},
        "device": str(torch.npu.current_device()),
        "device_name": torch.npu.get_device_name(),
        "sources_sha256": {str(f.relative_to(ROOT)): sha(f) for f in source_files},
        "environment": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("ASCEND", "CANN", "TILELANG", "NPU", "OMP_", "MKL_")) or k in ("LD_LIBRARY_PATH", "PYTHONPATH", "PATH")
        },
        "npu_smi": command(["npu-smi", "info"]),
        "msprof_version": command(["msprof", "--version"]),
        "pip_freeze": command([sys.executable, "-m", "pip", "freeze"]),
    }
    if args.ascendc_module:
        module = importlib.import_module(args.ascendc_module)
        origin = getattr(module, "__file__", None)
        info["ascendc_module"] = {
            "name": args.ascendc_module,
            "path": origin,
            "sha256": sha(origin) if origin and Path(origin).is_file() else None,
        }
    libs = []
    maps = Path("/proc/self/maps")
    if maps.exists():
        for line in maps.read_text().splitlines():
            candidate = line.split()[-1]
            if candidate.startswith("/") and any(
                k in candidate.lower()
                for k in (
                    "tilelang",
                    "libtvm",
                    "libascendcl",
                    "libruntime",
                    "libtorch_npu",
                    "compressor",
                    "cann_ops_transformer",
                )
            ):
                libs.append(candidate)
    info["loaded_libraries"] = [{"path": f, "sha256": sha(f)} for f in sorted(set(libs)) if Path(f).is_file()]
    return info


def make_inputs(torch, case, seed, shared):
    h, width = case["H"], case["c"] * case["D"]
    key = f"h{h}-w{width}-seed{seed}"
    weights_path = shared / (key + ".pt")
    gen = torch.Generator().manual_seed(seed + h + width)
    if weights_path.exists():
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    else:
        weights = {k: (torch.randn(width, h, generator=gen) / math.sqrt(h)).to(torch.bfloat16) for k in ("w_kv", "w_score")}
        torch.save(weights, weights_path)
    # A stable ID digest avoids Python's randomized hash(). BF16 inputs, FP32 CPU golden.
    gen.manual_seed(seed + int(hashlib.sha256(case["id"].encode()).hexdigest()[:8], 16))
    cu = [0]
    for n in case["lengths"]:
        cu.append(cu[-1] + n)
    shape = (case["N"], case["c"] * case["r"], width)
    tensors = {
        "x": torch.randn(case["T"], h, generator=gen).to(torch.bfloat16),
        **weights,
        "ape": torch.randn(case["r"], width, generator=gen) * 0.1,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32),
        "processed_lens": torch.tensor(case["past"], dtype=torch.int64),
        "kv_state": torch.randn(shape, generator=gen),
        "score_state": torch.randn(shape, generator=gen),
    }
    return tensors, weights_path


def allocate_outputs(torch, case, device):
    cap = min(case["T"], case["T"] // case["r"] + case["N"])
    state = (case["N"], case["c"] * case["r"], case["c"] * case["D"])
    shapes = ((cap, case["D"]), (case["N"] + 1,), state, state, (case["N"],))
    dtypes = (torch.float32, torch.int32, torch.float32, torch.float32, torch.int64)
    # Poison all outputs: a missing store must fail validation before performance is accepted.
    return {
        n: torch.full(s, float("nan") if dt.is_floating_point else -1, dtype=dt, device=device)
        for n, s, dt in zip(OUTPUT_NAMES, shapes, dtypes)
    }


def output_statistics(torch, actual, expected):
    stats = {}
    valid = int(expected["out_cu_seqlens"][-1])
    for name in OUTPUT_NAMES:
        a, e = actual[name].cpu(), expected[name]
        if name == "compressed":
            a, e = a[:valid], e[:valid]
        record = {"shape": list(a.shape), "dtype": str(a.dtype), "elements": a.numel()}
        if a.is_floating_point():
            finite = torch.isfinite(a) & torch.isfinite(e)
            diff = (a[finite] - e[finite]).abs()
            rel = diff / e[finite].abs().clamp_min(1e-12)
            record.update(
                max_abs_error=float(diff.max()) if diff.numel() else 0.0,
                max_relative_error=float(rel.max()) if rel.numel() else 0.0,
                nonfinite_mismatch=int((~finite & ~((a == e) & ~torch.isnan(a))).sum()),
            )
        else:
            record["mismatch_elements"] = int((a != e).sum())
        stats[name] = record
    return stats


def event_samples(torch, run, samples, repeat):
    times = []
    for _ in range(samples):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        for _ in range(repeat):
            run()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)) * 1000 / repeat)
    return {
        "unit": "us",
        "samples": times,
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "mean": statistics.mean(times),
        "calls_per_sample": repeat,
        "boundary": "full device-stream interval/call; includes inter-kernel and submission gaps; preallocated buffers",
    }


def persistent_profile(torch, run, path, repeat, metrics):
    import torch_npu

    path.mkdir(parents=True, exist_ok=True)
    metric = getattr(torch_npu.profiler.AiCMetrics, metrics)
    config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=metric,
        l2_cache=False,
        data_simplification=False,
    )
    # One capture per provider and case. No allocation, reset copies, golden, or event timing here.
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path)),
        experimental_config=config,
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for i in range(repeat):
            with torch.autograd.profiler.record_function(f"compressor_call_{i}"):
                run()
        torch.npu.synchronize()
        prof.step()
    return summarize_profile(path, repeat)


def summarize_profile(path, repeat):
    summaries = []
    # Preserve every CSV column; only normalize duration where the export supplies known units.
    for f in path.rglob("kernel_details.csv"):
        with f.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        groups = {}
        for row in rows:
            name = row.get("Name") or row.get("Op Name") or row.get("Kernel Name") or "<unknown>"
            raw = row.get("Duration(us)", row.get("Task Duration(us)"))
            if raw is None:
                continue
            try:
                duration = float(raw)
            except ValueError:
                continue
            if not math.isfinite(duration):
                continue
            groups.setdefault(name, []).append(duration)
        summaries.append(
            {
                "file": str(f),
                "columns": list(rows[0]) if rows else [],
                "rows": len(rows),
                "kernels": {
                    k: {
                        "count": len(v),
                        "sum_us": sum(v),
                        "mean_us": statistics.mean(v),
                    }
                    for k, v in groups.items()
                },
                "kernel_sum_per_call_us": sum(sum(v) for v in groups.values()) / repeat if groups else None,
            }
        )
    result = {
        "profile_calls": repeat,
        "export_status": "csv_available" if summaries else "no_kernel_details_csv_check_raw_directory",
        "exports": summaries,
        "note": "Raw CSV/trace/PROF retained. Kernel-sum excludes runtime gaps; inspect launch counts and names before attribution.",
    }
    save_json(path / "profile_summary.json", result)
    return result


def run_case(torch, tilelang, module, args, case, root):
    from examples.ascend.compressor.reference import official_golden
    from examples.ascend.compressor.reference import compare_outputs

    path = root / case["id"]
    path.mkdir()
    save_json(path / "case.json", case | {"seed": args.seed})
    cpu, shared = make_inputs(torch, case, args.seed, root / "shared")
    torch.save(
        {
            "tensors": {k: v for k, v in cpu.items() if k not in ("w_kv", "w_score")},
            "shared_weights": os.path.relpath(shared, path),
        },
        path / "inputs.pt",
    )
    cpu_values = [cpu[n] for n in INPUT_NAMES]
    begin = time.perf_counter()
    expected = official_golden(*cpu_values, r=case["r"], c=case["c"], safe_capacity=True)
    torch.save(expected, path / "golden.pt")
    report = {
        "case": case,
        "golden_seconds": time.perf_counter() - begin,
        "implementations": {},
    }
    inputs = {k: v.to(f"npu:{args.device}") for k, v in cpu.items()}
    torch.npu.synchronize()
    # Both implementations receive identical pointers/values and read-only input states.
    for provider in args.providers:
        folder = path / provider
        folder.mkdir()
        if provider == "ascendc" and args.ascendc_api == "wheel":
            from examples.ascend.compressor.ascendc import benchmark

            report["implementations"][provider] = benchmark(torch, args, case, inputs, cpu, expected, folder)
            save_json(path / "result.json", report)
            continue
        output = allocate_outputs(torch, case, inputs["x"].device)
        run, setup = make_tilelang(torch, tilelang, module, case, inputs, output, folder)
        run()
        torch.npu.synchronize()
        actual = {k: v.cpu() for k, v in output.items()}
        torch.save(actual, folder / "outputs.pt")
        info = {"setup": setup, "errors": output_statistics(torch, actual, expected)}
        report["implementations"][provider] = info
        try:
            info["accuracy"] = compare_outputs(actual, expected, cpu_values, r=case["r"], c=case["c"])
            for name in INPUT_NAMES:
                if not torch.equal(inputs[name].cpu().view(torch.uint8), cpu[name].view(torch.uint8)):
                    raise AssertionError(f"input mutated: {name}; benchmarks require read-only inputs")
        except Exception:
            info["accuracy"] = {"status": "failed", "traceback": traceback.format_exc()}
            save_json(path / "result.json", report)
            raise
        save_json(folder / "result.json", info)
        save_json(path / "result.json", report)
        for _ in range(args.warmup):
            run()
        torch.npu.synchronize()
        info["event"] = event_samples(torch, run, args.samples, args.repeat)
        save_json(folder / "result.json", info)
        save_json(path / "result.json", report)
        # Optional TileLang helper. Its returned number is secondary: implementations vary by version,
        # and the currently inspected backend averages per-core records and deletes its temporary raw data.
        if args.do_bench:
            from tilelang.profiler import do_bench

            sig = inspect.signature(do_bench)
            kwargs = {"backend": "msprof", "warmup": 0, "rep": 1}
            for key, value in (("_n_warmup", 1), ("_n_repeat", args.profile_repeat)):
                if key in sig.parameters:
                    kwargs[key] = value
            value = do_bench(run, **kwargs)
            info["do_bench_msprof"] = {
                "returned_ms": float(value),
                "kwargs": kwargs,
                "diagnostic_only": True,
                "source": inspect.getfile(do_bench),
            }
        save_json(folder / "result.json", info)
        save_json(path / "result.json", report)
        if not args.no_profile:
            info["profile"] = persistent_profile(torch, run, folder / "profiler", args.profile_repeat, args.metrics)
        torch.npu.synchronize()
        # Revalidate after all repeated execution, including input immutability.
        post = {k: v.cpu() for k, v in output.items()}
        info["post_timing_accuracy"] = compare_outputs(post, expected, cpu_values, r=case["r"], c=case["c"])
        for name in INPUT_NAMES:
            if not torch.equal(inputs[name].cpu().view(torch.uint8), cpu[name].view(torch.uint8)):
                raise AssertionError(f"input mutated after timing: {name}")
        torch.save(post, folder / "outputs_after_timing.pt")
        save_json(folder / "result.json", info)
        save_json(path / "result.json", report)
        del run, output
    if set(args.providers) == {"tilelang", "ascendc"}:
        impl = report["implementations"]
        if "event" in impl["ascendc"]:
            label = (
                "native_api_ascendc_over_tilelang_event_ratio_NOT_SAME_CONTRACT"
                if args.ascendc_api == "wheel"
                else "ascendc_over_tilelang_event_ratio"
            )
            report[label] = impl["ascendc"]["event"]["median"] / impl["tilelang"]["event"]["median"]
        report["same_contract_performance_acceptance"] = args.ascendc_api != "wheel"
    save_json(path / "result.json", report)
    return report


def make_tilelang(torch, tilelang, module, case, inputs, outputs, path):
    from examples.ascend.compressor.fwd import prepare_compressor

    started = time.perf_counter()
    prepared = prepare_compressor(*(inputs[name] for name in INPUT_NAMES), r=case["r"], c=case["c"], D=case["D"], outputs=outputs)
    for name, kernel in prepared.kernels.items():
        (path / f"{name}.asc").write_text(kernel.get_kernel_source())
    cfg = prepared.config
    return prepared, {
        "compile_wall_seconds": time.perf_counter() - started,
        "config": vars(cfg),
        "splits": cfg.splits,
        "scratch_bytes": prepared.scratch_bytes,
        "dynamic_total_token": True,
        "pipeline": "prepare + mixed fused projection/state/pool",
        "grid": {"prepare": cfg.blocks * (2 if cfg.ratio == 128 else 1), "fused": cfg.blocks},
    }
