"""Contract test for the fused short-decode selection path (PR34 C1).

Drives the *fused* decode entry (`prepare_short_decode` -> single/batched
kernel -> `_select_short_decode_topk` -> uint32 two-plane radix selection),
not the scan-mode fallback covered by test_topk_contract.py.

Reference scores come from `indexer_fwd_v41` on the same q/k/w.  The fused
decode kernel accumulates each lane's score in the same head-serial
vrelu/vmuls/vadd order as the score kernel, so the two agree bit-exactly
and the comparison may use the plain scan-test tolerances.

Contract under test, per row:
  1. every returned index is a visible column (0 <= idx < clv),
  2. the returned values are the min(top, clv) largest visible values,
  3. each value really sits at its returned index (pair consistency).

Ties may permute indices among equal values; losing entries, out-of-row
indices, or value/position mismatches fail.  Weight-scale variants make
scores tiny/huge/negative; visible-length cases cover clv = 1, clv < top,
clv == top, clv > top and clv == keys, including mixed lengths inside one
batched launch.
"""

import torch

from lightning_indexer import (
    indexer_fwd_v41,
    indexer_fwd_v41_topk_batched,
    prepare_short_decode,
)

try:  # registers the 'npu' device; absent on hosts that cannot run these tests
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

try:  # optional: the direct-call contract driver runs without pytest
    import pytest

    _npu_skip = pytest.mark.skipif(torch_npu is None, reason="requires an Ascend NPU host")
except ImportError:
    pytest = None
    _npu_skip = lambda f: f  # noqa: E731

H, D = 32, 128
ATOL = 1e-5


def _check_row(name, idx, val, ref, clv, top):
    """Pair-exact + multiset contract for one row against reference scores."""
    kk = min(top, clv)
    filled = idx[:kk]
    assert (idx[kk:] < 0).all(), f"{name}: unfilled slots must be -1"
    assert ((filled >= 0) & (filled < clv)).all(), f"{name}: index outside visible row"
    vis_ref = ref[:clv].float()
    got_vals = vis_ref[filled.long()]
    assert torch.allclose(got_vals, val[:kk], rtol=0, atol=ATOL), (
        f"{name}: value/index pair mismatch (got {got_vals[:8].tolist()} at {filled[:8].tolist()}, row has {val[:kk][:8].tolist()})"
    )
    ref_sorted, _ = torch.sort(torch.topk(vis_ref, kk).values, descending=True)
    got_sorted, _ = torch.sort(val[:kk], descending=True)
    assert torch.allclose(ref_sorted, got_sorted, rtol=0, atol=ATOL), (
        f"{name}: top-k multiset mismatch: got {got_sorted[:8].tolist()} want {ref_sorted[:8].tolist()}"
    )


def _run_case(name, batch, keys, top, lengths, w_scale, seed):
    dev = torch.device("npu")
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, 1, H, D, generator=g).to(torch.bfloat16).to(dev)
    k = torch.randn(batch, keys, D, generator=g).to(torch.bfloat16).to(dev)
    w = (torch.randn(batch, 1, H, generator=g) * w_scale).to(dev)
    lengths = torch.tensor(lengths, dtype=torch.int32, device=dev)
    if keys > 2048:
        # 2048 < keys routes to the C2 long fused kernel via the top-level
        # batched entry; prepare_short_decode gates at keys <= 2048.
        idx, val = indexer_fwd_v41_topk_batched(q, k, w, lengths, topk=top)
    else:
        idx, val = prepare_short_decode(q, k, w, lengths, topk=top)()
    idx = idx.view(batch, top).cpu()
    val = val.view(batch, top).cpu()
    for b in range(batch):
        clv = int(lengths[b])
        kb = k[b]
        if keys % 512 != 0:
            # indexer_fwd_v41 gates on n % BLK_N_BIG == 0 (BLK_N_BIG = 512).
            # Zero-pad keys: each column's score only depends on that column's
            # key, so scores for the first `keys` columns are unchanged.
            pad = 512 - keys % 512
            kb = torch.cat([kb, torch.zeros(pad, kb.shape[-1], dtype=kb.dtype, device=kb.device)], dim=0)
        ref = indexer_fwd_v41(q[b], kb, w[b], clv, apply_mask=False).view(-1)[:keys].cpu()
        _check_row(f"{name}/r{b}", idx[b], val[b], ref, clv, top)


@_npu_skip
def test_short_decode_single_contract():
    # batch == 1 -> _short_decode_single_kernel with the C1 radix selection
    for clv in (1, 511, 512, 513, 1024, 2048):
        for w_scale in (1.0, 1e-3, 1e3):
            _run_case(f"single/n2048/k512/clv{clv}/w{w_scale}", 1, 2048, 512, [clv], w_scale, seed=clv + int(w_scale * 1000))


@_npu_skip
def test_short_decode_batched_contract():
    # batch > 1 -> _short_decode_batched_kernel; mixed lengths in one launch
    _run_case("batched/n1024/k512/mixed", 4, 1024, 512, [1, 511, 512, 513], 1.0, seed=11)
    _run_case("batched/n1024/k512/full", 4, 1024, 512, [1024, 1023, 600, 7], 1e-3, seed=12)
    _run_case("batched/n512/k512/mixed", 2, 512, 512, [512, 511], 1.0, seed=13)
    _run_case("batched/n512/k512/edge", 2, 512, 512, [1, 512], 1e3, seed=14)


@_npu_skip
def test_short_decode_small_top_contract():
    # small top on a short row exercises the k=64 scatter width
    for clv in (1, 63, 64, 65, 256):
        _run_case(f"single/n256/k64/clv{clv}", 1, 256, 64, [clv], 1.0, seed=clv + 500)


@_npu_skip
def test_short_decode_long_contract():
    # 2048 < keys <= 32768 routes to the C2 long fused kernel (cube scores +
    # inline two-plane packing + radix selection in a single launch).
    # clv variants are free: lengths are read per run, so one compile per
    # (batch, keys, top) shape covers fast/radix/padding-edge behaviour.
    for clv in (1, 513, 4095, 4096):
        _run_case(f"long/n4096/k512/clv{clv}", 1, 4096, 512, [clv], 1.0, seed=clv + 700)
    _run_case("long/n8192/k512/batched", 2, 8192, 512, [8192, 1024], 1e-3, seed=15)
    _run_case("long/n8192/k512/mixed", 2, 8192, 512, [1, 513], 1.0, seed=16)
    _run_case("long/n32768/k512/full", 1, 32768, 512, [32768], 1.0, seed=17)
    _run_case("long/n32768/k512/clv4096", 1, 32768, 512, [4096], 1e3, seed=18)
    _run_case("long/n4096/k64/clv2048", 1, 4096, 64, [2048], 1.0, seed=19)
    # n = 65536 is `_MAX_TOPK_KEYS`, and it exceeds the widest row the fused
    # long kernel takes (32768), so both rows below go through the same
    # pack+select fallback the retired scan kernel used to serve.  The padded
    # row keeps the kernel walking 65536 lanes with cl = 5000.
    _run_case("long/n65536/k512/full", 1, 65536, 512, [65536], 1.0, seed=20)
    _run_case("long/n65536/k512/padded", 1, 65536, 512, [5000], 1e-3, seed=21)
