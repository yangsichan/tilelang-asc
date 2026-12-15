"""Paired EP8 measurement on the current stream of each rank."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def initialize():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if int(os.environ["WORLD_SIZE"]) != 8 or min(args.warmup, args.samples) < 0 or args.repeat < 1:
        raise ValueError("Use eight workers with non-negative warmup/samples and a positive repeat")
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    if rank != dist.get_rank():
        raise ValueError("Single-node rank order required")
    check = torch.tensor([rank], dtype=torch.int32, device="npu")
    dist.all_reduce(check)
    assert check.item() == 28
    free = torch.npu.mem_get_info()[0] // 2**20
    print(f"rank {rank} free {free} MiB", flush=True)
    if free < 4096:
        raise RuntimeError("Insufficient memory for the EP8 fixture")
    torch.npu.set_per_process_memory_fraction(0.035)
    return args


def sync():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def paired(args, name, native, tilelang):
    """Use the slowest rank per sample, then compute percentiles across samples."""
    if not args.samples:
        return
    records = [[], []]
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    for i in range(args.warmup + args.samples):
        for arm in (0, 1) if i % 2 == 0 else (1, 0):
            fn = (native, tilelang)[arm]
            sync()
            start.record()
            for _ in range(args.repeat):
                fn()
            end.record()
            end.synchronize()
            if i >= args.warmup:
                records[arm].append(1000 * start.elapsed_time(end) / args.repeat)
    data = torch.tensor(records, device="npu", dtype=torch.float32)
    dist.all_reduce(data, op=dist.ReduceOp.MAX)
    times = data.cpu().numpy()
    if dist.get_rank() == 0:
        p50, p95 = np.percentile(times, [50, 95], axis=1)
        result = dict(
            name=name,
            arms=["DeepInfer", "TileLang"],
            tokens=64,
            ranks=8,
            warmup=args.warmup,
            repeat=args.repeat,
            samples=args.samples,
            p50_us=p50.tolist(),
            p95_us=p95.tolist(),
            ratio=float(p50[1] / p50[0]),  # TileLang time divided by DeepInfer time
            relative_performance=float(p50[0] / p50[1]),
        )
        print(json.dumps(result), flush=True)
        args.output.mkdir(exist_ok=True, parents=True)
        (args.output / f"{name}.json").write_text(json.dumps(dict(result, max_rank_us=times.tolist()), indent=2) + "\n")
