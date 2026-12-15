"""Two-rank hardware correctness and paired timing for the 950DT MoE sample."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed.codegen import compile_device, export_source
from mega_moe import CAP, H, M, ROWS, mega_moe


def inputs(seed, skew):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.6, (2, M, H)).astype("float32")
    w1 = rng.normal(0, 0.12, (4, 2 * H, H)).astype("float32")
    w2 = rng.normal(0, 0.12, (4, H, H)).astype("float32")
    scores = rng.normal(size=(2, M, 4)).astype("float32")
    if skew:
        scores[:, :, 1] += 30
        scores[:, :, 2] += 30
    ids = scores.argsort(axis=-1)[:, :, -2:]
    p = np.take_along_axis(scores, ids, axis=-1)
    p = np.exp(p - p.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    gather = np.zeros((4, CAP), np.int32)
    slots = np.zeros((2, M, 2), np.int32)
    counts = np.zeros(4, int)
    expected = np.zeros_like(x)
    for r, i, k in np.ndindex(2, M, 2):
        e = ids[r, i, k]
        j = counts[e]
        counts[e] += 1
        gather[e, j] = r * M + i
        slots[r, i, k] = e * CAP + j
        gate, up = np.split(w1[e] @ x[r, i], 2)
        expected[r, i] += (w2[e] @ (gate / (1 + np.exp(-gate)) * up)) * p[r, i, k]
    return (
        dict(X=x, W1=w1.reshape(2, 4 * H, H), W2=w2.reshape(2, 2 * H, H), Gather=gather.reshape(2, ROWS), Slots=slots, Weight=p),
        expected,
        counts,
    )


def run(args):
    f = mega_moe(args.path)
    kernel = dist.compile_mesh(f)
    kernels = {"tilelang": kernel}
    if not args.tl_only:
        a = export_source(f, backend="aiv_ub_mem_mesh")
        assert a.device_params == ("Act", "Expert", "Flag", "GateUp", "Gather", "Out", "Pack", "Slots", "W1", "W2", "Weight", "X")
        source = Path(__file__).with_name("moe_control.asc").read_text()
        symbol = "ascendc_" + kernel.symbol
        source = (
            f"#define ENTRY {symbol}\n#define CTP_IN {int(args.path == 'ub_ctp')}\n#define CTP_OUT {int(args.path != 'ub_mem')}\n" + source
        )
        kernels["ascendc"] = replace(kernel, _binary=bytes(compile_device(replace(a, source=source, symbol=symbol))), symbol=symbol)
    print(args.path, kernel.dump_plan(), flush=True)
    ctx = dist.init_mesh(args.devices, (2,), config=dist.InitConfig(protocols=kernel.protocols, arena_bytes=1 << 20))
    try:
        buffers = {
            name: (dist.alloc_signal(shape, ctx=ctx) if dtype == "uint64" else dist.alloc_window(shape, dtype, ctx=ctx))
            for name, shape, dtype in kernel._parameters
        }
        zero = np.zeros(buffers["Flag"].shape, dtype=buffers["Flag"].dtype)

        def launch(key):
            for r in range(2):
                buffers["Flag"].copy_from(r, zero)
            begin = perf_counter_ns()
            dist.wait(dist.launch(kernels[key], *buffers.values(), ctx=ctx))
            return (perf_counter_ns() - begin) * 1e-3

        def verify():
            out = np.stack([buffers["Out"].numpy(r) for r in range(2)])
            np.testing.assert_allclose(out, expected, rtol=3e-4, atol=2e-5)
            return float(np.max(abs(out - expected)))

        for i in range(3):
            data, expected, counts = inputs(2026 + i, i == 1)
            for key in kernels:
                for name, b in buffers.items():
                    for rank in range(2):
                        b.copy_from(
                            rank, data[name][rank] if name in data else np.full(b.shape, -7 if b.dtype == "float32" else 0, dtype=b.dtype)
                        )
                launch(key)
                print(key, counts.tolist(), "max_abs", verify(), flush=True)
        samples = {k: [] for k in kernels}
        for i in range(args.warmup + args.repeat):
            for key in list(kernels) if i % 2 == 0 else list(reversed(kernels)):
                dt = launch(key)
                if i >= args.warmup:
                    samples[key].append(dt)
        verify()
        for key, times in samples.items():
            print(key, "host launch+wait us", len(times), "p50 p95", np.percentile(times, [50, 95]), flush=True)
    finally:
        dist.finalize(ctx=ctx)
    print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", choices=["ub_mem", "ub_ctp", "hybrid"])
    parser.add_argument("--devices", nargs=2, type=int, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--tl-only", action="store_true")
    run(parser.parse_args())
