"""Compare one fused TileLang EP8 decode kernel with DeepInfer's DeepGEMM-Ascend."""

import torch
import torch.distributed as dist

import ep2_decode as moe
from ep8_bench import initialize, paired, sync


def run(args):
    from test_mega_moe import MegaMoECase

    moe._kernels(64, 8)
    case = MegaMoECase(dist.group.WORLD, 5120, 2304, 384, 6, 64, 1, with_baseline=False)
    try:
        case.create_inputs(64)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        b = case.buffer
        rank = dist.get_rank()

        def histogram():
            counts = torch.bincount(case.topk_idx.cpu().flatten(), minlength=384).int().npu()
            dist.all_reduce(counts)
            counts = counts.cpu().view(8, 48)
            if counts.max().item() > 128:
                raise ValueError("This EP8 demo reserves 128 rows per local expert")
            return counts

        expected = histogram()
        if rank == 0:
            print("EP8 max rows", int(expected.max()), "total", int(expected.sum()), flush=True)
        buf, _ = moe._workspace(b, case.y.device)
        buf[-1024:].zero_()
        ys = [torch.full_like(case.y, float("nan")) for _ in range(2)]
        stats = [torch.zeros(48, dtype=torch.int32, device="npu") for _ in range(2)]
        sync()

        def baseline():
            case.run_fused(stats[0], out=ys[0], low_latency=True)

        candidate = moe._prepare_decode(
            8,
            ys[1],
            case.transformed_l1_weights,
            case.transformed_l2_weights,
            b,
            case.transformed_shared_l1_weights,
            case.transformed_shared_l2_weights,
            stats[1],
            activation_clamp=case.activation_clamp,
        )

        def check(epoch, cumulative):
            baseline()
            sync()
            if rank == 0:
                print("native completed", epoch, flush=True)
            # Poison the shared return slots so stale native rows cannot pass.
            buf[moe.EP8[-1] : moe.EP8[-1] + 7 * 64 * 5120 * 2].view(torch.bfloat16).fill_(float("nan"))
            ys[1].fill_(float("nan"))
            sync()
            candidate()
            sync()
            ref, got = (y.cpu() for y in ys)
            assert torch.isfinite(got.float()).all()
            torch.testing.assert_close(ref.view(torch.int16), got.view(torch.int16), rtol=0, atol=0)
            for count in stats:
                torch.testing.assert_close(count.cpu(), cumulative, rtol=0, atol=0)
            print(f"rank {rank} epoch {epoch} exact BF16 and counts", flush=True)

        for epoch in (1, 2):
            check(epoch, expected[rank] * epoch)
        paired(args, "megamoe", baseline, candidate)
        sync()
        torch.testing.assert_close(ys[0].cpu().view(torch.int16), ys[1].cpu().view(torch.int16), rtol=0, atol=0)
        assert torch.equal(stats[0].cpu(), stats[1].cpu())
        # Update inputs in the same symmetric allocation after timing.
        previous = stats[0].cpu()
        case.create_inputs(64, seed_offset=100)
        check(b._mixed_seq + 1, previous + histogram()[rank])
    finally:
        case.destroy()


if __name__ == "__main__":
    options = initialize()
    try:
        run(options)
    finally:
        dist.destroy_process_group()
