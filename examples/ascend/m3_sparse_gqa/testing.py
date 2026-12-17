"""Synthetic input generators, CPU FP32 reference, accuracy checks, and NPU helpers."""

from dataclasses import dataclass
import math

import torch

from examples.ascend.m3_sparse_gqa.kernel import DIM, GROUP, HEADS, KV_HEADS, PAGE, SCALE
from examples.ascend.m3_sparse_gqa.prefill import prepare_prefill


@dataclass(frozen=True)
class Case:
    batch: int
    query: int
    kv: int
    topk: int
    dtype: str
    layout: str

    @property
    def name(self):
        return f"B{self.batch}-Q{self.query}-KV{self.kv}-T{self.topk}-{self.dtype}-{self.layout}"


ALL_CASES = (
    Case(1, 1024, 1024, 16, "bfloat16", "NHD"),
    Case(1, 1024, 1024, 16, "float8_e4m3fn", "NHD"),
    Case(1, 4096, 4096, 16, "bfloat16", "NHD"),
    Case(8, 1024, 4096, 16, "bfloat16", "NHD"),
    Case(8, 1024, 4096, 16, "float8_e4m3fn", "NHD"),
    Case(16, 512, 4096, 16, "bfloat16", "NHD"),
    Case(1, 8192, 8192, 16, "bfloat16", "NHD"),
    Case(4, 2048, 2048, 16, "bfloat16", "HND"),
    Case(4, 2048, 2048, 16, "bfloat16", "NHD"),
    Case(8, 1024, 1024, 16, "bfloat16", "NHD"),
    Case(4, 2048, 2048, 16, "float8_e4m3fn", "HND"),
    Case(4, 2048, 2048, 16, "float8_e4m3fn", "NHD"),
    Case(4, 2048, 2048, 16, "float16", "NHD"),
    Case(4, 2048, 2048, 64, "bfloat16", "NHD"),
)


def make_inputs(queries, lengths, topk, dtype, seed):
    """Generate deterministic paged sparse GQA inputs on CPU."""
    gen = torch.Generator().manual_seed(seed)
    batch, total_q = len(queries), sum(queries)
    counts = [(n + PAGE - 1) // PAGE for n in lengths]
    columns = max(counts)
    table = torch.full((batch, columns), -1, dtype=torch.int32)
    pool = torch.randperm(sum(counts), generator=gen, dtype=torch.int32)
    cursor = 0
    for b, n in enumerate(counts):
        table[b, :n] = pool[cursor : cursor + n]
        cursor += n
    q = torch.randn(total_q, HEADS, DIM, generator=gen).to(dtype)
    cache = torch.randn(sum(counts), PAGE, KV_HEADS, 2 * DIM, generator=gen).to(dtype).transpose(1, 2)
    cu = torch.tensor([0, *queries], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    seq = torch.tensor(lengths, dtype=torch.int32)
    prefix = seq - torch.tensor(queries, dtype=torch.int32)
    idx = torch.full((KV_HEADS, total_q, topk), -1, dtype=torch.int32)
    blocks = torch.arange(columns)
    for b, nq in enumerate(queries):
        last = (prefix[b] + torch.arange(nq)) // PAGE
        scores = torch.rand(KV_HEADS, nq, columns, generator=gen)
        scores.masked_fill_(blocks > last[:, None], -1)
        scores.masked_fill_(blocks == last[:, None], 2)
        ranks, logical = scores.topk(min(topk, columns), dim=-1)
        idx[:, cu[b] : cu[b + 1], : logical.shape[-1]] = logical.masked_fill(ranks < 0, -1).int()
    return q, cache, idx, table, cu, seq, prefix


def edge_inputs(dtype, seed):
    """Ragged batch covering empty selections, duplicate pages, out-of-range indices, and unallocated slots."""
    queries = [3, 5, 2]
    data = make_inputs(queries, [129, 897, 21], 16, dtype, seed)
    idx, table, cu = data[2:5]
    idx[:, 0].fill_(-1)
    idx[0, cu[2] - 1, :4] = idx.new_tensor([1, -1, 1, 3])
    idx[1, cu[2] - 1, :4] = idx.new_tensor([3, 99, 0, 2])
    idx[0, cu[2] - 1, 4:7] = idx.new_tensor([6, 0, 6])
    idx[:, -1, 1:].fill_(0)
    table[1, 2] = -1
    return data


def check_rows(cu, prefix, check_all):
    """Select query rows to verify against the CPU FP32 reference."""
    chosen = []
    for b in range(len(prefix)):
        start, end = int(cu[b]), int(cu[b + 1])
        length = end - start
        boundary = (-int(prefix[b])) % PAGE or PAGE
        offsets = range(length) if check_all else sorted({0, 1, boundary - 1, boundary, length // 2, length - 1})
        chosen.extend(start + i for i in offsets if 0 <= i < length)
    return chosen


def take_rows(x, indices):
    if x.dtype == torch.float8_e4m3fn:
        return x.view(torch.uint8).index_select(0, indices).view(x.dtype)
    return x.index_select(0, indices)


def reference(inputs, rows):
    """Exact CPU FP32 reference for paged sparse GQA with causal masking and duplicate page votes."""
    q, cache, idx, table, cu, seq, prefix = inputs
    topk = idx.shape[2]
    expected = torch.zeros(len(rows), HEADS, DIM)
    for b in range(len(seq)):
        select = [(i, t) for i, t in enumerate(rows) if cu[b] <= t < cu[b + 1]]
        if not select or seq[b] <= 0:
            continue
        length = int(seq[b])
        positions = torch.arange(length)
        logical = positions // PAGE
        npage = (length + PAGE - 1) // PAGE
        page_row = table[b, :npage].long()
        allocated = (page_row >= 0) & (page_row < cache.shape[0])
        physical = take_rows(cache, page_row.clamp(0, cache.shape[0] - 1)).float()
        for kh in range(KV_HEADS):
            keys, values = physical[:, kh].reshape(-1, 2 * DIM)[:length].split(DIM, dim=-1)
            head = slice(kh * GROUP, (kh + 1) * GROUP)
            for begin in range(0, len(select), 16):
                ids, tokens = zip(*select[begin : begin + 16])
                tokens = torch.tensor(tokens)
                visible = (prefix[b] + tokens - cu[b] + 1).clamp(0, length)
                active_slots = ((visible + PAGE - 1) // PAGE).clamp(max=topk)
                blocks = idx[kh, tokens].long()
                valid = (torch.arange(topk) < active_slots[:, None]) & (blocks >= 0) & (blocks < npage)
                votes = torch.zeros(len(tokens), npage)
                votes.scatter_add_(1, blocks.clamp(0, npage - 1), valid.float())
                votes[:, ~allocated] = 0
                bias = votes[:, logical].log().masked_fill(positions >= visible[:, None], -math.inf)
                query = take_rows(q, tokens)[:, head].float()
                scores = query @ keys.T * SCALE + bias[:, None, :]
                weights = torch.softmax(scores, dim=-1).nan_to_num(nan=0.0)
                expected[list(ids), head] = weights @ values
    return expected


def check_output(output, inputs, rows):
    """Compare NPU output against CPU FP32 reference and return ``(max_abs, rel_rms)``."""
    expected = reference(inputs, rows)
    host = output.detach().cpu()
    actual = take_rows(host, torch.tensor(rows)).float()
    target = expected.to(output.dtype).float()
    if output.dtype == torch.float8_e4m3fn:
        atol, rtol = 0.0625, 0.20
    elif output.dtype == torch.float16:
        atol, rtol = 0.002, 0.015
    else:
        atol, rtol = 0.004, 0.02
    torch.testing.assert_close(actual, target, atol=atol, rtol=rtol)
    diff = (actual - target).abs()
    rel_rms = (diff.square().mean().sqrt() / target.square().mean().sqrt().clamp_min(1e-12)).item()
    return diff.max().item(), rel_rms


def board_tensors(inputs, layout="NHD"):
    """Move synthetic CPU inputs onto the active Ascend NPU in NHD or HND layout."""
    q, cache, *meta = inputs
    if layout == "HND":
        kv_dev = cache.contiguous().to("npu")
    else:
        kv_dev = cache.transpose(1, 2).contiguous().to("npu").transpose(1, 2)
    return (q.to("npu"), kv_dev, *(t.to("npu") for t in meta))


def bind_board(on_device, max_q, cores=28, mode="auto", fp8_mode="native"):
    """Allocate a NaN-initialized output buffer and bind ``prepare_prefill``."""
    out = torch.empty_like(on_device[0])
    fill_dtype = torch.bfloat16 if out.dtype == torch.float8_e4m3fn else out.dtype
    out.copy_(torch.full(out.shape, math.nan, dtype=fill_dtype, device=out.device))
    _, launch = prepare_prefill(
        *on_device,
        out,
        max_q=max_q,
        cores=cores,
        prefill_mode=mode,
        fp8_mode=fp8_mode,
    )
    return launch, out


def time_round(launch, repeat):
    """Measure average launch duration in microseconds via NPU events."""
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        launch()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1e3 / repeat
