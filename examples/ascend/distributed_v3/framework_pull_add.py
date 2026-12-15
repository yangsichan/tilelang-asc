"""Two torchrun workers borrow a DeepGEMM-Ascend symmetric input for pull_add."""

import argparse
import os

from examples.ascend.distributed_v3.ub_mem_add import ROWS, WIDTH, pull_add
from tilelang.ascend import distributed as dist


def run(group, symm, kernel):
    """Called on both ranks. This example has exclusive use of symm.x."""
    import torch
    import torch.distributed as distributed

    # A view into the input area, never the allocation's bookkeeping bytes.
    x = symm.x.view(torch.uint8).view(-1)[: ROWS * WIDTH * 4].view(torch.float32).view(ROWS, WIDTH)
    offset = x.data_ptr() - symm.buffer.data_ptr()
    peers = tuple(int(base) + offset for base in symm.handle.buffer_ptrs)
    y = torch.empty_like(x)
    ctx = dist.bind(group=group, mesh_shape=(2,))
    try:
        window = dist.bind_window(ctx, x, peer_ptrs=peers, owner=symm)
        x.fill_(group.rank() + 1)
        # Publish the immutable inputs before either worker pulls from its peer.
        torch.npu.current_stream().synchronize()
        distributed.barrier(group=group)

        dist.launch(kernel, window, y, ctx=ctx)
        result = y + 1  # Local consumer on the same stream. No host wait needed.
        dist.launch(kernel, window, y, ctx=ctx)
        torch.npu.current_stream().synchronize()
        distributed.barrier(group=group)  # Both readers have finished with symm.x.
        torch.testing.assert_close(result, torch.full_like(y, 4))
        torch.testing.assert_close(y, torch.full_like(y, 3))
    finally:
        dist.finalize(ctx=ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", help="Shared path to the pull_add AIBIN and adjacent .json")
    parser.add_argument("--compile", action="store_true", help="Compile once offline, before starting the workers")
    args = parser.parse_args()
    if args.compile:
        dist.compile_mesh(pull_add, output=args.binary)
        return

    import torch
    import torch.distributed as distributed
    import torch_npu  # noqa: F401  Register NPU and HCCL.
    import deep_gemm

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    distributed.init_process_group("hccl")
    try:
        group = distributed.group.WORLD
        if group.size() != 2:
            raise ValueError("Run with two local workers")
        kernel = dist.load_mesh(args.binary)
        symm = deep_gemm.SymmBuffer(group, 96, 64, 6, 5120, 2304, num_shared_experts=1)
        try:
            run(group, symm, kernel)
            print(f"rank {group.rank()}: pull_add passed")
        finally:
            symm.destroy()
    finally:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
