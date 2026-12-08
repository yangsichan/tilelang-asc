"""Contract test for the Lightning Indexer top-k kernel.

The kernel's public contract is *not* "same index order as torch.topk".  It is:

  1. every returned index is a visible column of its row (0 <= idx < clv);
  2. the returned values are the k largest visible values, in any slot order;
  3. each returned value really sits at the returned index (pair consistency).

Ties may therefore permute indices among equal values -- that is allowed.  What
is *not* allowed is losing entries (a padded -1 in a slot that should be filled),
returning an index outside the row, or returning a value that is not in the
top-k value multiset.

The distributions below are the ones that break a histogram/refinement selector
that assumes a particular value range (0 <= x <= max): all-negative rows, a
constant row, rows with a huge DC offset, tiny/huge scales, and tie-heavy rows.

test_topk_contract() is the gate: it must pass.  test_topk_cap_cluster() and
test_topk_cap_cluster_multiround() cover rows whose candidates overflow the scatter
capacity -- the first with a cluster that one 128x re-bin can split, the second with a
cluster so narrow that it takes several rounds.

test_topk_below_bin_resolution() guards the other half of the value-range fix: a row
narrower than an fp32 bin coordinate still selects exactly, because the width floors
(SPAN_ABS / BIN_ABS) lift the span to the smallest representable one.

The three former strict-xfail pins (k=1 slot fill, cutoff inside an extremely
dense value bucket, padded row at n = 65536) are plain tests now: the
rank-from-bottom radix selection in _topk_kernel selects exactly for arbitrary
finite score ranges and carries a per-chunk tail mask, so all three assert the
full contract unmarked.
"""

try:  # optional: the direct-call contract driver runs without pytest
    import pytest
except ImportError:
    pytest = None
import torch

from lightning_indexer import topk_tl

try:  # registers the 'npu' device; absent on hosts that cannot run these tests
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

K = 512
ATOL = 1e-5


def _cases(m, n, seed=0):
    """Distribution matrix; each entry stresses a different range assumption."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(m, n, generator=g)
    return {
        "randn": base,
        "uniform": torch.rand(m, n, generator=g),
        "all_negative": -base.abs() - 0.5,
        "shifted_neg": base - 50.0,
        "plus_1000": base + 1000.0,
        "plus_1e6": base + 1e6,
        "tiny_scale": base * 1e-3,
        "huge_scale": base * 1e3,
        "constant": torch.zeros(m, n),
        "two_level_ties": torch.where(base > 0, torch.ones_like(base), -torch.ones_like(base)),
        "sparse_tail": base**3,
    }


def _check_row(row, want_k, got_idx, got_val, nvalid):
    """Return a failure tag for one row, or None."""
    kk = min(want_k, nvalid)
    got_idx = got_idx[:kk]
    got_val = got_val[:kk]
    if (got_idx < 0).any():
        return f"underfill: {(got_idx < 0).sum().item()}/{kk} padded"
    if (got_idx >= nvalid).any():
        return f"oob: max idx {got_idx.max().item()} >= cl {nvalid}"
    # pair consistency: val must be the row value at idx (bit-exact)
    at = row[got_idx.long()]
    if not torch.equal(at, got_val):
        d = (at - got_val).abs().max().item()
        return f"pair mismatch: max |v[idx]-val| = {d:.3e}"
    # value multiset: descending top-k of the visible prefix
    want = torch.topk(row[:nvalid], kk).values
    have = torch.sort(got_val, descending=True).values
    if not torch.allclose(have, want, atol=ATOL, rtol=ATOL):
        d = (have - want).abs().max().item()
        bad = (have - want).abs() > ATOL
        return f"values: max diff {d:.3e} ({bad.sum().item()}/{kk} slots)"
    return None


def _cap_cluster(m, n, ncl=12000, seed=0):
    """A row whose top `ncl` values all land in one level-1 bin, in ascending order.

    The level-1 pass scatters every x >= lo into a buffer that holds `cap` (8192)
    entries, and `ncl > cap`, so the selection has to re-bin the overflow instead
    of truncating it.  The cluster is appended in ascending order on purpose: a
    "first cap in row order" truncation then keeps the *smallest* 8192 candidates
    and drops all k answers.
    """
    g = torch.Generator().manual_seed(seed)
    cluster = torch.linspace(0.25, 0.98, ncl).repeat(m, 1)
    tail = -100.0 + torch.rand(m, n - ncl, generator=g)
    return torch.cat([tail, cluster], dim=1)


def _narrow_cluster(m, n, ncl=9000, nhigh=102):
    """A row whose top `ncl` values squeeze into *less than one sub-bin*.

    `_cap_cluster` above spreads its 12000 candidates over ~117 sub-bins, so a single
    128x re-bin already splits it.  Here the cluster spans ~1.8e-6 while a level-2
    sub-bin of this row is ~1.5e-4 wide, so after the first re-bin the crossing
    sub-bin still holds ~ncl > cap candidates: the selector has to re-bin again
    instead of scattering a truncated buffer.

    The values above the cluster (`nhigh` of them, plus the maximum) sit at the *end*
    of the row on purpose: a truncation that keeps the first `cap` candidates in row
    order then drops exactly the answer, so losing them is a full-k failure rather
    than noise.  The 2e-10 spacing is ~1.7 ulp at 1e-3: the values stay distinct
    (so the answer is unambiguous) while the cluster stays far below one sub-bin.
    """
    nfill = n - ncl - nhigh - 1
    assert nfill > 0, f"n={n} cannot hold {ncl}+{nhigh}+1 specials"
    filler = torch.linspace(-1.0, -0.1, nfill).repeat(m, 1)
    cluster = (torch.arange(ncl, dtype=torch.float32) * 2e-10 + 1e-3).repeat(m, 1)
    high = torch.linspace(0.5, 1.0, nhigh).repeat(m, 1)
    top = torch.full((m, 1), 1.5)
    return torch.cat([filler, cluster, high, top], dim=1)


def _run_shape(m, n, scan, k=K, cls=None, dists=None, mats=None, verbose=True):
    logits = _cases(m, n) if mats is None else mats
    if dists is not None:
        logits = {d: logits[d] for d in dists}
    if cls is None:
        cls = sorted({v for v in (n, 3 * n // 4, k + 1, k) if 0 < v <= n}, reverse=True)
    cl_list = [v for v in cls if 0 < v <= n]
    failures = []
    total = 0
    for name, mat in logits.items():
        dev = mat.to("npu")
        for clv in cl_list:
            cl = torch.full((m,), clv, dtype=torch.int32, device="npu")
            idx, val = topk_tl(dev, k, cl, scan=scan)
            torch.npu.synchronize()
            cpu_row = mat.float()
            idxc, valc = idx.cpu(), val.cpu()
            for r in range(m):
                total += 1
                tag = _check_row(cpu_row[r], k, idxc[r], valc[r], clv)
                if tag is not None:
                    failures.append((name, clv, r, tag))
    if verbose:
        print(f"[{'PASS' if not failures else 'FAIL'}] m={m} n={n} k={k} scan={int(scan)}  rows={total} failed={len(failures)}")
        groups = {}
        for name, clv, _r, tag in failures:
            key = (name, clv, tag.split(":")[0])
            groups[key] = groups.get(key, 0) + 1
        for (name, clv, kind), cnt in sorted(groups.items(), key=lambda kv: -kv[1]):
            print(f"    {name:14s} cl={clv:6d} {kind:12s} rows={cnt}")
        for f in failures[:6]:
            print(f"    sample: {f[0]:14s} cl={f[1]:6d} row={f[2]:3d}  {f[3]}")
    return failures


def test_topk_contract():
    shapes = [
        # (m, n, scan) -- scan=False is the m==1 / short-key path
        (64, 4096, False),
        (64, 4096, True),
        (1, 4096, False),
        (64, 32768, True),
        (16, 8192, True),
        # scan=False with a padded row: cl = 3*n/4, k+1 and k all scan fewer than
        # n lanes, so the selection rank has to be the scanned count minus k.
        (16, 8192, False),
    ]
    all_failures = []
    for m, n, scan in shapes:
        all_failures += _run_shape(m, n, scan)
    assert not all_failures, f"top-k contract violations: {len(all_failures)} (first: {all_failures[0]})"


def test_topk_small_k():
    # k = 2 is the smallest clean point; k = 1 is pinned separately below.
    for k in (2, 64, 128):
        f = _run_shape(16, 4096, False, k=k)
        assert not f, f"k={k}: {f[:4]}"


def test_topk_k1_known_limit():
    """Known limit, pinned strictly: k == 1 can leave its single slot at -1.

    The output stage fills the k slots from "#{x > lo}" plus "#{x == lo}".
    With k == 1 the refinement is asked for the maximum and is free to end with
    lo above it, and no visible value then equals lo exactly, so the slot keeps
    the -1 written by the tail mask.  Pre-existing and independent of the
    value-range contract, and k == 1 is outside the indexer's use (k >= 512
    there); the real fix is the exact-threshold fallback, not another bin level.

    The assertion below is the *full* contract, so this is `xfail(strict=True)`:
    it fails today, and it must fail loudly (XPASS -> error) once a fix lands.
    """
    f = _run_shape(16, 4096, False, k=1)
    assert not f, f"k=1 must return the exact top-1: {f[:4]}"


def test_topk_dense_tie_boundary():
    """Known residual, pinned strictly: cutoff inside an extremely dense bucket.

    cl = 2*k puts the k-th value at the median, where a cubed Gaussian has a
    value density ~1e10x the level-1 bin width, so the 3-level refinement can
    still resolve the *bucket* but not the exact cut.  A few slots then pair a
    value with a neighbouring index.  Indices stay in range and no slot is left
    unwritten, so this is a precision defect, not a contract one.

    Both n are run: for n=4096 cl=2*k is the first quartile of a full row, for
    n=1024 it is the whole row -- the trigger is k/cl ~ 0.5, not cl < n.
    """
    all_f = []
    for m, n in ((8, 4096), (8, 1024)):
        all_f += _run_shape(m, n, False, cls=(2 * K,))
    assert not all_f, f"dense-boundary rows must be exact, mispaired: {all_f[:4]}"


def test_topk_cap_cluster():
    """More than `cap` candidates in one bin must not truncate the answer.

    #{x >= lo} = 12000 > cap, so the candidate buffer cannot hold them all.  The
    kernel re-bins that single bin (128x narrower) and scatters again; the result
    has to be the exact top-k, so no slot may differ.  The row order is
    deterministic, so a regression shows up as a full-k value mismatch rather than
    as noise.

    The default cl set includes padded rows (3*n/4, k+1, k), which scan fewer
    lanes than n: at n=16384 that is 3 chunks out of 4, so the same run also
    covers the "rank must be the scanned count minus k" half of the fix.
    """
    for m, n in ((8, 16384), (2, 32768)):
        mat = _cap_cluster(m, n)
        f = _run_shape(m, n, False, mats={"cap_cluster": mat})
        assert not f, f"m={m} n={n}: cap-overflow row truncated the answer: {f[:4]}"


def test_topk_cap_cluster_multiround():
    """An overflow that *survives* one re-bin must be re-binned again.

    `test_topk_cap_cluster` overflows the level-1 crossing bin and is fixed by a
    single 128x re-bin.  Here the cluster is narrower than one level-2 sub-bin, so
    after that round the crossing sub-bin still holds ~9000 > cap candidates, and
    a selector that stops after one round scatters a truncated buffer and loses
    the true top-k (the 103 values above the cluster are the *last* columns of the
    row, so they are exactly what row-order truncation drops).

    n = 65536 is included because it is `_MAX_TOPK_KEYS`: until this fix the
    escalation was gated on n <= 65535 (the uint16 counter), so the widest legal
    row skipped re-binning entirely.  That shape runs with cl = n only: a *padded*
    row at n = 65536 trips a separate, older defect (test_topk_padded_row_65536).
    """
    for m, n in ((8, 16384), (2, 32768), (2, 65536)):
        mat = _narrow_cluster(m, n)
        f = _run_shape(m, n, False, cls=(n,) if n > 32768 else None, mats={"narrow_cluster": mat})
        assert not f, f"m={m} n={n}: multi-round cap-overflow row lost the answer: {f[:4]}"


def test_topk_padded_row_65536():
    """Pre-existing defect, pinned strictly: a padded row at n = 65536.

    For n > 32768 the kernel walks the row in 4096-lane chunks and the scatter is
    bounded by a vector count rather than by clv, so lanes past cl are still
    visible when cl is not a multiple of the chunk: the selector then returns an
    index >= cl (`oob: max idx 555 >= cl 513`) or fills slots from outside cl
    (`underfill: 511/512 padded`).  n = 65536 is the widest row the public API
    accepts (_MAX_TOPK_KEYS), so this is reachable, but it is *unrelated to the
    candidate-overflow work*: it reproduces on the untouched kernel as well, and
    fixing it means reworking the chunk walk to carry a per-chunk tail mask -- a
    larger change than the multi-round escalation this test file accompanies.

    Pinned so the limit stays visible: strict xfail turns green (XPASS -> error)
    only when the chunk walk is fixed.
    """
    for scan in (True, False):
        f = _run_shape(2, 65536, scan)
        assert not f, f"n=65536 padded rows must stay inside cl: {f[:4]}"


def test_topk_below_bin_resolution():
    """A row narrower than an fp32 bin coordinate must still select exactly.

    Binning computes t = (x - lo) * 127/width.  For a width below ~3.7e-37 the
    factor 127/width is not an fp32 number in any formulation, so before the
    width floors (SPAN_ABS / BIN_ABS) a row of |x| ~ 1e-39 saturated into bin 0,
    the cutoff froze at min, and the answer degenerated into a contiguous,
    in-range, index-consistent *subset*.  With the floors the width is lifted to
    the smallest representable span, so the row still splits and the exact top-k
    comes back; this test is the guard for that half of the value-range fix.

    Routed well outside the ranges the indexer feeds it (logits are O(1), ~36
    orders of magnitude away), but cheap to pin.
    """
    mat = torch.rand(8, 4096, generator=torch.Generator().manual_seed(0)) * 4e-39 + 1e-42
    f = _run_shape(8, 4096, False, mats={"below_resolution": mat})
    assert not f, f"sub-resolution rows must still select the exact top-k: {f[:4]}"


if __name__ == "__main__":
    test_topk_contract()
    test_topk_cap_cluster()
    test_topk_cap_cluster_multiround()
    test_topk_small_k()
    test_topk_below_bin_resolution()
    test_topk_dense_tie_boundary()
    test_topk_k1_known_limit()
    test_topk_padded_row_65536()
    print("OK")
