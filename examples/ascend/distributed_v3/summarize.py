"""Pair two device tasks by launch order. Exclude 3 correctness and warmup pairs."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np


def summarize(directory, repeat, warmup):
    (path,) = directory.rglob("task_time_*.csv")
    with path.open(encoding="utf-8-sig") as f:
        by_rank = defaultdict(list)
        for row in csv.DictReader(f):
            if row["kernel_type"] == "MIX_AIC" and "moe_" in row["kernel_name"]:
                by_rank[row["Device_id"]].append((Decimal(row["task_start(us)"].strip()), row["kernel_name"], float(row["task_time(us)"])))
    data = defaultdict(lambda: defaultdict(list))
    expected = [False, True] * 3
    for i in range(warmup + repeat):
        expected.extend([True, False] if i % 2 else [False, True])
    for device, tasks in by_rank.items():
        tasks.sort()
        if [name.startswith("ascendc_") for _, name, _ in tasks] != expected:
            raise ValueError("Unexpected task order or incomplete run")
        for _, name, dt in tasks:
            data[name][device].append(dt)
    if len(data) != 2:
        raise ValueError("Expected both implementations")
    for k, per_device in sorted(data.items()):
        if len(per_device) != 2 or any(len(rows) != repeat + warmup + 3 for rows in per_device.values()):
            raise ValueError("Incomplete or mismatched device task count")
        times = np.array([rows[-repeat:] for rows in per_device.values()])
        print(
            k,
            repeat,
            "launches, us (p50, p95)",
            "max rank",
            np.percentile(times.max(axis=0), [50, 95]),
            "min rank",
            np.percentile(times.min(axis=0), [50, 95]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", type=Path, nargs="+")
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    for directory in args.dirs:
        summarize(directory, args.repeat, args.warmup)
