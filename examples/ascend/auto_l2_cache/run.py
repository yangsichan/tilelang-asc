"""AutoL2Cache experiments: analysis, device behaviour and performance.

    python examples/ascend/auto_l2_cache/run.py analyze --case reuse_around_stream
    python examples/ascend/auto_l2_cache/run.py device  --case reuse_around_stream
    python examples/ascend/auto_l2_cache/run.py bench   --case reuse_around_stream --rounds 21

``analyze`` needs no NPU: it lowers the kernel, runs the three pass stages and
prints the analysis, the decision and its provenance for every access site,
plus the coverage counters. ``device`` compiles the kernel with the pass off
and on, checks the result against a reference, and records the L2 operand of
the generated device code together with the ELF fingerprint. ``bench``
alternates the two variants in a random order for at least 21 rounds and
records the median, the spread and the per-kernel L2 counters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import cases  # noqa: E402

ARCH = cases.ARCH
ENABLE = "tl.enable_auto_l2_cache"
CAPACITY = "tl.l2_cache_size_bytes"
USER_KEY = "l2_cache_ctrl"
PASS_NAME = "tl.AutoL2Cache"
LOAD_MODE = re.compile(r"static_cast<asc_load_l2_cache_mode>\((\d+)\)")
STORE_MODE = re.compile(r"static_cast<asc_store_l2_cache_mode>\((\d+)\)")


# ---------------------------------------------------------------------------
# Tensors and references
# ---------------------------------------------------------------------------


def tensors(name: str, torch):
    if name == "reuse_around_stream":
        tile, a_tiles, tiles = 8192, 2048, 4096
        return {
            "A": torch.randn(tile * a_tiles, device="npu"),
            "B": torch.randn(tile * tiles, device="npu"),
            "C": torch.zeros(tile, device="npu"),
        }, {"tile": tile, "a_tiles": a_tiles, "tiles": tiles}

    if name == "hot_weight_stream_blocks":
        tile, w_tiles, x_tiles, blocks = 8192, 2048, 4096, 8
        return {
            "W": torch.randn(tile * w_tiles, device="npu"),
            "X": torch.randn(tile * x_tiles * blocks, device="npu"),
            "C": torch.zeros(tile * blocks, device="npu"),
        }, {"tile": tile, "w_tiles": w_tiles, "x_tiles": x_tiles, "blocks": blocks}
    if name == "shared_param_stream":
        tile, blocks, iters = 8192, 8, 4096
        return {
            "X": torch.randn(tile * blocks * iters, device="npu"),
            "W": torch.randn(tile, device="npu"),
            "C": torch.zeros(tile * blocks * iters, device="npu"),
        }, {"tile": tile}
    if name == "matrix_add_pingpong":
        m = n = 8192
        return {
            "X": torch.randn(m, n, device="npu").to(torch.float16),
            "Y": torch.randn(m, n, device="npu").to(torch.float16),
            "Z": torch.zeros(m, n, device="npu", dtype=torch.float16),
        }, {"m": m, "n": n}
    if name == "vecadd":
        n = 1 << 28
        return {
            "A": torch.randn(n, device="npu"),
            "B": torch.randn(n, device="npu"),
            "C": torch.zeros(n, device="npu"),
        }, {"n": n}
    if name == "reread":
        tile, tiles, passes = 8192, 64, 4
        return {
            "X": torch.randn(tile * tiles, device="npu"),
            "C": torch.zeros(tile, device="npu"),
        }, {"tile": tile, "tiles": tiles, "passes": passes}
    if name == "rmsnorm":
        batch, d = 4096, 4096
        return {
            "X": torch.randn(batch * d, device="npu"),
            "Y": torch.zeros(batch * d, device="npu"),
            "W": torch.randn(d, device="npu"),
            "RSTD": torch.zeros(batch, device="npu"),
            "eps": 1e-6,
        }, {"batch": batch, "d": d}
    if name == "gemm":
        M = N = K = 4096
        return {
            "X": torch.randn(M, K, device="npu").to(torch.bfloat16),
            "W": torch.randn(N, K, device="npu").to(torch.bfloat16),
            "C": torch.zeros(M, N, device="npu", dtype=torch.float32),
        }, {"M": M, "N": N, "K": K}
    raise ValueError(name)


def reference(name: str, data: dict, meta: dict, torch):
    if name == "reuse_around_stream":
        tile, a_tiles, tiles = meta["tile"], meta["a_tiles"], meta["tiles"]
        a_view = data["A"].view(a_tiles, tile)
        b_view = data["B"].view(tiles, tile)
        return a_view[-1] * 1e-3 + 1e-6 * b_view.double().sum(0).float() + 1e-3 * a_view.double().sum(0).float()

    if name == "hot_weight_stream_blocks":
        tile, w_tiles, x_tiles, blocks = meta["tile"], meta["w_tiles"], meta["x_tiles"], meta["blocks"]
        w = data["W"].view(w_tiles, tile).double().sum(0)
        x = data["X"].view(x_tiles, blocks, tile).double().sum(0)
        return (2 * w.unsqueeze(0) * 1e-3 + x * 1e-6).float().reshape(-1)
    if name == "shared_param_stream":
        tile = meta["tile"]
        return data["X"].view(-1, tile) * data["W"]
    if name == "matrix_add_pingpong":
        return data["X"].float() + data["Y"].float()
    if name == "vecadd":
        return data["A"] + data["B"]
    if name == "reread":
        tile, tiles, passes = meta["tile"], meta["tiles"], meta["passes"]
        tiles_view = data["X"].view(tiles, tile)
        return tiles_view[0] + passes * tiles_view.double().sum(0).float()
    if name == "rmsnorm":
        from examples.ascend.example_rmsnorm import ref_program

        x = data["X"].view(meta["batch"], meta["d"])
        return ref_program(x, data["W"], data["eps"]).view(-1)
    if name == "gemm":
        from examples.ascend.example_gemm import ref_program

        return ref_program(data["X"], data["W"], None, "float32")
    raise ValueError(name)


def call_args(name: str, data: dict):
    order = {
        "reuse_around_stream": ("A", "B", "C"),

        "hot_weight_stream_blocks": ("W", "X", "C"),
        "shared_param_stream": ("X", "W", "C"),
        "matrix_add_pingpong": ("X", "Y", "Z"),
        "vecadd": ("A", "B", "C"),
        "reread": ("X", "C"),
        "rmsnorm": ("X", "Y", "W", "RSTD", "eps"),
        "gemm": ("X", "W", "C"),
    }[name]
    return [data[key] for key in order]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def lower_with_trace(func, config: dict):
    import tvm
    import tilelang

    order, snapshots = [], {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            name = getattr(info, "name", None)
            if name:
                order.append(str(name))
                snapshots.setdefault(str(name), mod)

    with tvm.transform.PassContext(config=dict(config), instruments=[Capture()]):
        with tvm.target.Target("ascend"):
            artifact = tilelang.lower(func, target="ascend")
    return {"artifact": artifact, "order": order, "snapshots": snapshots}


def analyze(name: str, capacity: int | None) -> dict:
    from tilelang.ascend import transform

    func = cases.CASES[name][0]()
    config = {ENABLE: True}
    if capacity is not None:
        config[CAPACITY] = capacity
    trace = lower_with_trace(func, config)
    order = trace["order"]
    if PASS_NAME not in order:
        raise SystemExit("the pass did not run; is tl.enable_auto_l2_cache accepted?")
    before = trace["snapshots"][order[order.index(PASS_NAME) - 1]]
    report = json.loads(transform.AutoL2CacheReport(before, ARCH, capacity if capacity is not None else -1))
    report = report["functions"][0]["report"]
    after = trace["snapshots"][PASS_NAME]
    modes = copy_modes(after)
    return {"case": name, "capacity": capacity, "report": report, "injected": modes}


def copy_modes(mod):
    """l2_cache_ctrl of every semantic copy, in statement order."""
    import tvm
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    func = mod["main"] if isinstance(mod, tvm.IRModule) else mod
    found = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.tileop.ascend_copy":
            found.append(int(node.annotations[USER_KEY]) if USER_KEY in node.annotations else None)

    post_order_visit(func.body, visit)
    return found


def print_analysis(result: dict) -> None:
    report = result["report"]
    print(f"== {result['case']} (capacity={result['capacity']}) ==")
    print(
        "coverage: total={total_gm_access_sites} analyzed={analyzed_access_sites} "
        "classified={classified_access_sites} eligible={eligible_access_sites} "
        "hinted={auto_hinted_access_sites} bytes={auto_hinted_bytes}/{eligible_bytes}".format(**report)
    )
    for site in report["sites"]:
        decision = site["decision"]
        print(
            f"  [{site['order']}] {site['buffer']:>8} {site['operation']:<6} {site['path']:<9} "
            f"region={'ok' if site['region_resolved'] else 'UNRESOLVED'} "
            f"footprint={site['footprint_bytes']} reuse={site['reuse']}({site['evidence']}) "
            f"scope={site['reuse_scope']} -> mode={decision['mode']} "
            f"{decision['source']}/{decision['reason']}"
        )
        for conclusion in site["conclusions"]:
            if conclusion["kind"] in ("region_known", "footprint_known", "no_unmodeled_alias"):
                continue
            print(
                f"        {conclusion['kind']:<13} {conclusion['relation']:<10} "
                f"{conclusion['level']:<8} other={conclusion['other_site']} {conclusion['detail']}"
            )
    print(f"  injected l2_cache_ctrl: {result['injected']}")


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------


def source_modes(source: str) -> dict:
    return {
        "load": [int(m) for m in LOAD_MODE.findall(source)],
        "store": [int(m) for m in STORE_MODE.findall(source)],
    }


def device_binary(source: str) -> dict:
    """Compile the generated source the way the JIT adapter does and
    fingerprint the result, so a run can be tied to its binary."""
    from tilelang.contrib import bisheng
    from tilelang.env import TILELANG_TEMPLATE_PATH

    data = bytes(bisheng.compile_ascend(source, ARCH, options=["-I" + TILELANG_TEMPLATE_PATH]))
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def compile_variant(name: str, enable: bool, capacity: int | None):
    import tilelang

    func = cases.CASES[name][0]()
    config = {ENABLE: True} if enable else {}
    if capacity is not None:
        config[CAPACITY] = capacity
    kernel = tilelang.compile(func, out_idx=None, target="ascend", pass_configs=config)
    return kernel


def device(name: str, capacity: int | None, torch) -> dict:
    data, meta = tensors(name, torch)
    args = call_args(name, data)
    expected = reference(name, data, meta, torch)
    record = {"case": name, "capacity": capacity, "variants": {}}
    for variant, enable in (("off", False), ("on", True)):
        kernel = compile_variant(name, enable, capacity)
        kernel(*args)
        torch.npu.synchronize()
        source = kernel.get_kernel_source()
        got = data[{"rmsnorm": "Y", "matrix_add_pingpong": "Z"}.get(name, "C")]
        if name == "shared_param_stream":
            got = got.view(-1, meta["tile"])
        max_diff = float((got.float() - expected.float()).abs().max().item())
        scale = float(expected.float().abs().max().item()) or 1.0
        record["variants"][variant] = {
            "source_modes": source_modes(source),
            "elf": device_binary(source),
            "max_abs_diff": max_diff,
            "relative_diff": max_diff / scale,
        }
    off, on = record["variants"]["off"], record["variants"]["on"]
    record["modes_changed"] = off["source_modes"] != on["source_modes"]
    record["elf_changed"] = off["elf"]["sha256"] != on["elf"]["sha256"]
    record["numerics_ok"] = all(v["relative_diff"] < 2e-2 for v in record["variants"].values())
    return record


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


# Two profiler passes are needed for the full metric set: AiCMetrics.L2Cache
# exports the L2 hit/miss/victim counters, AiCMetrics.PipeUtilization exports the
# MTE2 / MTE3 / vec / scalar time and ratio breakdown. Task Duration(us) is the
# authoritative kernel time.
COMMON_COUNTERS = (
    "Duration(us)",
    "Task Duration(us)",
    "aiv_time(us)",
    "aicore_time(us)",
    "aiv_total_cycles",
    "aic_total_cycles",
)
L2_COUNTERS = COMMON_COUNTERS + (
    "aiv_read_local_l2_hit",
    "aiv_read_local_l2_miss",
    "aiv_read_local_l2_victim",
    "aiv_write_local_l2_hit",
    "aiv_write_local_l2_miss",
    "aiv_write_local_l2_victim",
    "aic_read_local_l2_hit",
    "aic_read_local_l2_miss",
    "aic_read_local_l2_victim",
    "aic_write_local_l2_hit",
    "aic_write_local_l2_miss",
    "aic_write_local_l2_victim",
)
PIPE_COUNTERS = COMMON_COUNTERS + (
    "aiv_mte2_time(us)",
    "aiv_mte2_ratio",
    "aiv_mte3_time(us)",
    "aiv_mte3_ratio",
    "aiv_vec_time(us)",
    "aiv_vec_ratio",
    "aiv_scalar_time(us)",
    "aiv_scalar_ratio",
    "aic_mte1_time(us)",
    "aic_mte1_ratio",
    "aic_mte2_time(us)",
    "aic_mte2_ratio",
    "aic_mte3_time(us)",
    "aic_mte3_ratio",
    "aic_mac_time(us)",
    "aic_mac_ratio",
    "aiv_icache_miss_rate",
    "aic_icache_miss_rate",
    "cube_utilization(%)",
)

def time_ms(fn, torch) -> float:
    from tilelang.profiler import do_bench

    for backend in ("msprof", "event"):
        try:
            return float(do_bench(fn, backend=backend, _n_warmup=5, _n_repeat=10, return_mode="median"))
        except Exception:  # noqa: BLE001 - fall back to the next backend
            continue
    raise RuntimeError("no timing backend worked")


def profile_counters(kernel, args, torch, torch_npu, metric_name: str, counters, steps: int = 3) -> dict:
    """Profile ``steps`` cold launches and return every raw row plus medians."""
    import csv
    import shutil

    trace_dir = Path("auto_l2_cache_out") / "pmu" / f"{id(kernel)}_{metric_name}"
    shutil.rmtree(trace_dir, ignore_errors=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    scratch = torch.ones((256 << 20) // 4, dtype=torch.int32, device="npu")
    for _ in range(3):
        kernel(*args)
    torch.npu.synchronize()

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=steps, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=getattr(torch_npu.profiler.AiCMetrics, metric_name),
            l2_cache=True,
            data_simplification=False,
        ),
    ) as prof:
        for _ in range(steps):
            scratch.sum()
            kernel(*args)
            torch.npu.synchronize()
            prof.step()

    def number(value):
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return None

    launches = []
    for path in sorted(trace_dir.rglob("*.csv")):
        if not (path.name.startswith("kernel_details") or path.name.startswith("op_summary")):
            continue
        with path.open(encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("Name") or row.get("Op Name") or "") == "main_kernel":
                    launches.append({key: number(row.get(key)) for key in counters})
    if not launches:
        return {"error": "no main_kernel rows in the profiler output"}
    medians = {}
    for key in counters:
        values = [row[key] for row in launches if row.get(key) is not None]
        medians[key] = statistics.median(values) if values else None
    return {"launches": launches, "medians": medians}


def l2_counters(kernel, args, torch, torch_npu, steps: int = 3) -> dict:
    """L2 hit/miss/victim counters with the hit rate the field guide defines."""
    result = profile_counters(kernel, args, torch, torch_npu, "L2Cache", L2_COUNTERS, steps)
    if "error" in result:
        return result
    medians = result["medians"]
    read_total = sum(medians.get(key) or 0 for key in ("aiv_read_local_l2_hit", "aiv_read_local_l2_miss", "aiv_read_local_l2_victim"))
    write_total = sum(medians.get(key) or 0 for key in ("aiv_write_local_l2_hit", "aiv_write_local_l2_miss", "aiv_write_local_l2_victim"))
    result["derived"] = {
        "read_accesses": read_total,
        # L2 hit rate = hit / (hit + miss + victim)
        "read_hit_ratio": (medians.get("aiv_read_local_l2_hit") or 0) / read_total if read_total else None,
        "read_miss_ratio": (medians.get("aiv_read_local_l2_miss") or 0) / read_total if read_total else None,
        "read_victim_ratio": (medians.get("aiv_read_local_l2_victim") or 0) / read_total if read_total else None,
        "write_accesses": write_total,
        "write_hit_ratio": (medians.get("aiv_write_local_l2_hit") or 0) / write_total if write_total else None,
    }
    return result


def pipe_counters(kernel, args, torch, torch_npu, steps: int = 3) -> dict:
    """MTE2 / MTE3 / vec / scalar time and cycle ratio breakdown."""
    return profile_counters(kernel, args, torch, torch_npu, "PipeUtilization", PIPE_COUNTERS, steps)

def bench(name: str, capacity: int | None, rounds: int, torch, torch_npu) -> dict:
    data, meta = tensors(name, torch)
    args = call_args(name, data)
    kernels = {variant: compile_variant(name, enable, capacity) for variant, enable in (("off", False), ("on", True))}
    rows = {variant: [] for variant in kernels}
    order = list(kernels)
    for _ in range(rounds):
        random.shuffle(order)
        for variant in order:
            rows[variant].append(time_ms(lambda kernel=kernels[variant]: kernel(*args), torch))
    record = {"case": name, "capacity": capacity, "rounds": rounds, "variants": {}}
    for variant, samples in rows.items():
        record["variants"][variant] = {
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
            "stdev_ms": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
            "l2": l2_counters(kernels[variant], args, torch, torch_npu),
            "pipe": pipe_counters(kernels[variant], args, torch, torch_npu),
        }
    off = record["variants"]["off"]["median_ms"]
    record["on_vs_off_pct"] = round(100.0 * (record["variants"]["on"]["median_ms"] / off - 1.0), 3)
    return record


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("analyze", "device", "bench", "all"))
    parser.add_argument("--case", default="reuse_around_stream")
    parser.add_argument("--capacity", type=int, default=None, help="tl.l2_cache_size_bytes override")
    parser.add_argument("--rounds", type=int, default=21)

    parser.add_argument("--out", type=Path, default=Path("auto_l2_cache_out"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "analyze":
        result = analyze(args.case, args.capacity)
        print_analysis(result)
        (args.out / f"analysis_{args.case}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return 0

    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    import tilelang

    tilelang.disable_cache()
    if args.stage in ("device", "all"):
        result = device(args.case, args.capacity, torch)
        print(json.dumps(result, indent=1))
        (args.out / f"device_{args.case}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if args.stage in ("bench", "all"):
        result = bench(args.case, args.capacity, args.rounds, torch, torch_npu)
        print(json.dumps({k: v for k, v in result.items() if k != "variants"}, indent=1))
        for variant, stats in result["variants"].items():
            print(variant, {k: v for k, v in stats.items() if k != "samples_ms"})
        (args.out / f"bench_{args.case}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
