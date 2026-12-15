"""Common command line for the two-rank mesh examples."""

import argparse

from tilelang.ascend import distributed as dist


def run_example(func, check):
    parser = argparse.ArgumentParser(description="Compile offline or check the result on two idle NPUs.")
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"), help="physical device IDs in rank order")
    args = parser.parse_args()

    kernel = dist.compile_mesh(func)
    print(f"Compiled {kernel.symbol}", kernel.dump_plan())
    if args.devices is None:
        return

    config = dist.InitConfig(protocols=kernel.protocols, lanes=kernel.lanes)
    ctx = dist.init_mesh(args.devices, (2,), config=config)
    try:
        check(ctx, kernel)
        print("Both ranks match NumPy")
    finally:
        dist.finalize(ctx=ctx)
