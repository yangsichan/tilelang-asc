"""EP8 expanded MXFP8 dispatch and BF16 combine with a shared-expert bias."""

from pathlib import Path

import torch
import torch.distributed as dist

import ep8_routes as routes
from ep8_bench import initialize, paired, sync
from ep8_transport import Transport, load_exchanges

N, K, H, E = 64, 6, 5120, 384


class TileEP:
    def __init__(self, transport, x, ids, weights):
        self.tr = transport
        self.ids = ids
        self.layout, self.expand = routes.make_layout(), routes.expand()
        self.local, self.final = routes.local_sum(), routes.final_sum()
        self.pack = routes.pack()
        self.planes = tuple(plane.view(torch.uint8).flatten() for plane in (*x, ids, weights))
        self.packet = transport.tx[0].view(torch.uint8).flatten()

        def alloc(*dims, dtype):
            return torch.empty(dims, dtype=dtype, device="npu")

        self.slots = alloc(512, K, dtype=torch.int32)
        self.psum = alloc(48, dtype=torch.int32)
        self.stats = torch.zeros_like(self.psum)
        self.w = alloc(routes.ROWS, dtype=torch.float32)
        self.x = alloc(routes.ROWS, H, dtype=torch.uint8)
        self.sf = alloc(80, routes.ROWS, dtype=torch.int16)
        self.y = alloc(N, H, dtype=torch.bfloat16)
        self.partial = transport.tx[1].view(torch.bfloat16).view(512, H)

        self.output = (self.x.view(torch.float8_e4m3fn), self.sf.t()), self.w, self.slots

    def dispatch(self):
        packets = self.tr.send(0, self.pack, *self.planes, self.packet)
        self.layout(packets, self.slots, self.psum, self.stats, self.w, self.tr.rank)
        self.expand(packets, self.slots, self.x, self.sf)
        return self.output

    def combine(self, expert, bias):
        rx = self.tr.send(1, self.local, expert, self.slots, self.partial)
        self.final(rx, self.ids, bias, self.y)
        return self.y


def canonical(handle):
    count = handle.psum_num_recv_tokens_per_rank[-1].item()
    meta = handle.recv_src_metadata[:count].cpu()
    slots = torch.full((512, K), -1, dtype=torch.int32)
    assert meta[:, -2].unique().numel() == count
    slots[meta[:, -2].long()] = meta[:, :K].int()
    return slots


def verify_dispatch(ref, got, handle, ref_stats, tile):
    # Expert rows are unordered. Match the source token and its top-k position.
    slots = canonical(handle)
    got_slots = got[2].cpu()
    valid = slots >= 0
    assert torch.equal(valid, got_slots >= 0)
    assert torch.equal(ref_stats.cpu(), tile.stats.cpu())
    assert torch.equal(handle.psum_num_recv_tokens_per_expert.cpu(), tile.psum.cpu())
    for x, y in zip((*ref[0], ref[1]), (*got[0], got[1]), strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype and x.stride() == y.stride()
        if x.dtype == torch.float8_e4m3fn:
            x, y = x.view(torch.uint8), y.view(torch.uint8)
        torch.testing.assert_close(x.cpu()[slots[valid].long()], y.cpu()[got_slots[valid].long()], rtol=0, atol=0)
    # Verify the padded layout and rule out duplicate slots.
    ends = tile.psum.cpu()
    rows = got_slots[valid]
    assert rows.unique().numel() == rows.numel()
    assert torch.equal(rows.sort().values, slots[valid].sort().values)
    assert ends[-1] <= routes.ROWS
    assert torch.equal(torch.bucketize(rows, ends, right=True), torch.bucketize(slots[valid], ends, right=True))


def expert_output(slots, values):
    selected = slots >= 0
    rows = slots[selected].long().npu()
    data = values.view(-1, H)[selected.flatten().nonzero().flatten().npu()]
    dense = torch.empty((routes.ROWS, H), device="npu", dtype=torch.bfloat16)
    dense[rows] = data
    return dense


def run(args):
    import deep_ep
    import deep_gemm
    from deep_ep.utils.envs import init_seed
    from deep_ep.utils.refs import generate_pre_combine_data
    from test_mega_moe import make_npu_fp8, make_topk

    rank = dist.get_rank()
    init_seed(1234)
    x = make_npu_fp8((N, H), 22000 + rank)
    ids, weights = make_topk(N, K, E, 23000 + rank, num_ranks=8)
    bias = torch.randn((N, H), dtype=torch.bfloat16, device="npu")
    stats = torch.zeros(48, dtype=torch.int32, device="npu")
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    assert alignment == routes.ALIGN
    native_group = dist.new_group(backend="hccl")
    dist.barrier(native_group)
    torch.npu.synchronize()
    native = deep_ep.EPBuffer(
        native_group,
        num_max_tokens_per_rank=N,
        hidden=H,
        num_topk=K,
        use_fp8_dispatch=True,
        allow_multiple_reduction=True,
        explicitly_destroy=True,
        use_huge1g_page=False,
    )

    def dispatch():
        event = native.dispatch(
            x=x,
            topk_idx=ids,
            topk_weights=weights,
            num_experts=E,
            expert_alignment=alignment,
            num_max_tokens_per_rank=N,
            do_cpu_sync=False,
            do_expand=True,
            use_tma_aligned_col_major_sf=True,
            cumulative_local_expert_recv_stats=stats,
            async_with_compute_stream=True,
            defer_epilogue=True,
        )
        acts, _, w, handle = event.current_stream_wait()
        return acts, w, handle

    ref = dispatch()
    sync()
    print("native dispatch", rank, ref[0][0].shape, flush=True)
    values = generate_pre_combine_data(torch.arange(512, device="npu"), N, K, H)
    ref_expert = expert_output(canonical(ref[2]), values)

    def combine():
        event = native.combine(x=ref_expert, handle=ref[2], bias=bias, async_with_compute_stream=True, defer_epilogue=True)
        return event.current_stream_wait()[0]

    ref_y = combine()
    sync()
    print("native combine", rank, ref_y.shape, flush=True)
    group = dist.new_group(backend="hccl")
    dist.barrier(group)
    torch.npu.synchronize()
    tr = Transport(group, load_exchanges(Path("ep8_kernels")))
    try:
        tile = TileEP(tr, x, ids, weights)
        sync()
        got = tile.dispatch()
        sync()
        verify_dispatch(ref, got, ref[2], stats, tile)
        print("exact dispatch", rank, flush=True)
        paired(args, "dispatch", dispatch, tile.dispatch)
        # The last dispatch can permute expert rows again. Rebuild the
        # synthetic, already-weighted expert outputs outside both measurements.
        sync()
        verify_dispatch(ref, got, ref[2], stats, tile)
        expert = expert_output(tile.slots.cpu(), values)

        def candidate():
            return tile.combine(expert, bias)

        sync()
        y = candidate()
        sync()
        assert torch.isfinite(y.cpu().float()).all()
        torch.testing.assert_close(ref_y.cpu().view(torch.int16), y.cpu().view(torch.int16), rtol=0, atol=0)
        print("exact combine", rank, flush=True)
        paired(args, "combine", combine, candidate)
        sync()
        assert torch.equal(y.cpu(), ref_y.cpu())

        # Change all packet planes and the expert data across both receive
        # slots, including a reuse of the first slot. Keep the bound views.
        for step in range(3):
            new_x = make_npu_fp8((N, H), 24000 + rank + 8 * step)
            new_ids, new_weights = make_topk(N, K, E, 25000 + rank + 8 * step, num_ranks=8)
            for dst, src in zip((*x, ids, weights), (*new_x, new_ids, new_weights), strict=True):
                dst.view(torch.uint8).copy_(src.view(torch.uint8))
            sync()
            ref = dispatch()
            got = tile.dispatch()
            sync()
            verify_dispatch(ref, got, ref[2], stats, tile)
            values.neg_()
            ref_expert = expert_output(canonical(ref[2]), values)
            expert = expert_output(tile.slots.cpu(), values)
            sync()
            ref_y = combine()
            y = candidate()
            sync()
            torch.testing.assert_close(ref_y.cpu().view(torch.int16), y.cpu().view(torch.int16), rtol=0, atol=0)
        print("exact on three changed batches", rank, flush=True)
    finally:
        tr.close()
        dist.destroy_process_group(group)
        native.destroy()
        dist.destroy_process_group(native_group)


if __name__ == "__main__":
    options = initialize()
    try:
        run(options)
    finally:
        dist.destroy_process_group()
