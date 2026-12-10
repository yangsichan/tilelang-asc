"""Compressor backward: reference autograd check and Ascend kernel checks."""

import os
from itertools import accumulate

import pytest
import torch
import tilelang.testing
from tvm import tirx

from examples.ascend.compressor import compressor_bwd as compressor
from examples.ascend.compressor.compressor_bwd import compressor_bwd, packed_meta_ranges
from examples.ascend.compressor.kernel import compressor_backward
from examples.ascend.compressor.reference import backward_math, backward_rounded, compress_forward


# The BF16 and FP32 gates follow the ops-transformer comparison. FP16 keeps
# the tolerances from the existing FP16 coverage while using the same verdict.
_TOLERANCES = {
    torch.bfloat16: (0.0078125, 0.0001),
    torch.float16: (0.02, 0.02),
    torch.float32: (0.005, 0.000025),
}
_OUTPUTS = ("d_x", "d_wkv", "d_wgate", "d_ape")


def _make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, hidden, device="cpu", dtype=dtype)
    compress_dim = coff * head_dim
    scale = hidden**-0.5
    wkv = torch.randn(compress_dim, hidden, device="cpu", dtype=dtype) * scale
    wgate = torch.randn(compress_dim, hidden, device="cpu", dtype=dtype) * scale
    ape = torch.randn(cmp_ratio, compress_dim, device="cpu", dtype=torch.float32) * 0.1
    return x, wkv, wgate, ape


def _check_output(actual, expected):
    """Report the fraction close, the worst failing finite error and nonfinite mismatches."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
        f"actual {tuple(actual.shape)} {actual.dtype}, expected {tuple(expected.shape)} {expected.dtype}"
    )
    rtol, atol = _TOLERANCES[expected.dtype]
    total = actual.numel()
    if total == 0:
        return True, "fulfill=100.000000% max_rel=0 bad=0"

    count, bad, max_rel = 0, 0, 0.0
    # Bound the temporary FP32 tensors for the large d_x cases.
    for a, e in zip(actual.reshape(-1).split(1 << 20), expected.reshape(-1).split(1 << 20), strict=True):
        a, e = a.float(), e.float()
        close = torch.isclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
        count += int(close.sum())
        finite = torch.isfinite(a) & torch.isfinite(e)
        err = ~close
        bad += int((err & ~finite).sum())
        failing = err & finite
        if failing.any():
            a, e = a[failing], e[failing]
            scale = torch.maximum(a.abs(), e.abs()).clamp_min((2**-14) / 0.005)
            max_rel = max(max_rel, float(((a - e).abs() / (scale + 1e-9)).max()))

    fulfill = count / total * 100.0
    return bad == 0 and fulfill >= 99.5 and max_rel < 10.0, f"fulfill={fulfill:.6f}% max_rel={max_rel:.6g} bad={bad}"


def test_precision_gate():
    expected = torch.ones(200, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0] = 2
    assert _check_output(actual, expected)[0]  # Exactly 99.5% close.
    actual[1] = 2
    assert not _check_output(actual, expected)[0]
    actual[0] = 1
    expected[1] = float("inf")
    assert not _check_output(actual, expected)[0]
    actual[1] = -float("inf")
    assert not _check_output(actual, expected)[0]


def run_correctness(
    batch=1,
    seq=128,
    hidden=512,
    head_dim=128,
    cmp_ratio=4,
    coff=2,
    dtype=torch.bfloat16,
    seqused=None,
    start_pos=None,
    packed=False,
    *,
    lengths=None,
    compact=False,
    d_cmp_dtype=None,
    cube_blocks=None,
):
    if lengths is None:
        lengths = [seq] * batch
    else:
        batch, seq, packed = 1, sum(lengths), True
    x, wkv, wgate, ape = _make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype)
    cu = None
    if packed:
        x = x.reshape(batch * seq, hidden)
        cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    used = lengths if seqused is None else [int(value) for value in seqused]
    out_cu = None
    if compact:
        out_cu = torch.tensor(list(accumulate((n // cmp_ratio for n in used), initial=0)), dtype=torch.int32)
    metadata = dict(seqused=seqused, start_pos=start_pos, cu_seqlens=cu, out_cu_seqlens=out_cu)
    _, softmax, kv = compress_forward(x, wkv, wgate, ape, cmp_ratio, coff, **metadata)
    groups = softmax.shape[0]
    d_cmp = torch.randn(groups, head_dim, dtype=dtype if d_cmp_dtype is None else d_cmp_dtype)
    expected = backward_rounded(x, wkv, wgate, d_cmp, softmax, kv, cmp_ratio, coff, **metadata)
    npu_inputs = tuple(tensor.npu() for tensor in (x, wkv, wgate, d_cmp, softmax, kv))
    npu_metadata = {name: torch.as_tensor(value, dtype=torch.int32).npu() for name, value in metadata.items() if value is not None}
    options = dict(cmp_ratio=cmp_ratio, coff=coff, cube_blocks=cube_blocks)
    actual = tuple(out.cpu() for out in compressor_bwd(*npu_inputs, **options, **npu_metadata))
    replay = compressor_bwd(*npu_inputs, **options, **npu_metadata)

    print(f"compressor_bwd ({dtype}, d_cmp={d_cmp.dtype}, c={coff}, r={cmp_ratio}, H={hidden}, D={head_dim}, T={sum(lengths)}, M={groups})")
    failures = []
    for name, got, ref, again in zip(_OUTPUTS, actual, expected, replay, strict=True):
        passed, report = _check_output(got, ref)
        print(f"  {name:7} {report} {'Pass' if passed else 'Failed'}")
        if not passed:
            failures.append(f"{name}: {report}")
        if not torch.equal(got, again.cpu()):
            failures.append(f"{name}: replay differs")

    offset = 0
    rows = actual[0].reshape(-1, hidden)
    for segment, (length, n_used) in enumerate(zip(lengths, used, strict=True)):
        covered = n_used // cmp_ratio * cmp_ratio
        if torch.count_nonzero(rows[offset + covered : offset + length]):
            failures.append(f"d_x: nonzero token gradient outside complete windows in segment {segment}")
        offset += length
    assert not failures, "\n".join(failures)


def _autograd_case(x, wkv, wgate, ape, cmp_ratio, coff, seqused=None, start_pos=None, cu_seqlens=None, *, out_cu_seqlens=None):
    x = x.detach().requires_grad_(True)
    wkv = wkv.detach().requires_grad_(True)
    wgate = wgate.detach().requires_grad_(True)
    ape = ape.detach().requires_grad_(True)
    cmp, softmax, kv = compress_forward(x, wkv, wgate, ape, cmp_ratio, coff, seqused, start_pos, cu_seqlens, out_cu_seqlens=out_cu_seqlens)
    grad = torch.randn_like(cmp)
    (cmp * grad).sum().backward()
    d_x, d_wkv, d_wgate, d_ape, _, _ = backward_math(
        x.detach(),
        wkv.detach(),
        wgate.detach(),
        grad,
        softmax.detach(),
        kv.detach(),
        cmp_ratio,
        coff,
        seqused,
        start_pos,
        cu_seqlens,
        out_cu_seqlens=out_cu_seqlens,
    )
    torch.testing.assert_close(d_x.view_as(x), x.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(d_wkv, wkv.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(d_wgate, wgate.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(d_ape, ape.grad, rtol=1e-4, atol=1e-4)


def test_reference_matches_autograd():
    torch.manual_seed(0)
    hidden = 16
    cases = [
        dict(batch=2, seq=16, head_dim=8, cmp_ratio=4, coff=1),
        dict(batch=1, seq=16, head_dim=8, cmp_ratio=4, coff=2, start_pos=[1]),
        dict(batch=2, seq=16, head_dim=4, cmp_ratio=4, coff=2, seqused=[8, 16], start_pos=[2, 0]),
    ]
    for case in cases:
        batch, seq = case["batch"], case["seq"]
        head_dim, coff = case["head_dim"], case["coff"]
        compress_dim = coff * head_dim
        x = torch.randn(batch, seq, hidden)
        wkv = torch.randn(compress_dim, hidden) / hidden**0.5
        wgate = torch.randn(compress_dim, hidden) / hidden**0.5
        ape = torch.randn(case["cmp_ratio"], compress_dim) * 0.1
        _autograd_case(
            x,
            wkv,
            wgate,
            ape,
            case["cmp_ratio"],
            coff,
            case.get("seqused"),
            case.get("start_pos"),
        )


def test_reference_packed_segments_match_autograd():
    torch.manual_seed(1)
    hidden, head_dim, ratio, coff = 16, 8, 4, 2
    lengths = [8, 16]
    x = torch.randn(sum(lengths), hidden)
    cu = torch.tensor([0, 8, 24], dtype=torch.int32)
    compress_dim = coff * head_dim
    wkv = torch.randn(compress_dim, hidden) / hidden**0.5
    wgate = torch.randn(compress_dim, hidden) / hidden**0.5
    ape = torch.randn(ratio, compress_dim) * 0.1
    _autograd_case(x, wkv, wgate, ape, ratio, coff, seqused=[8, 8], start_pos=[0, 3], cu_seqlens=cu)


@pytest.mark.parametrize("coff", [1, 2])
def test_reference_ragged_matches_autograd(coff):
    torch.manual_seed(2)
    x = torch.randn(18, 16)
    wkv = torch.randn(coff * 8, 16) / 4
    wgate = torch.randn_like(wkv) / 4
    ape = torch.randn(4, coff * 8) * 0.1
    # [3, 9, 1, 5] leaves a repeated group offset before and after the two overlap windows.
    cu = torch.tensor([0, 3, 12, 13, 18], dtype=torch.int32)
    out_cu = torch.tensor([0, 0, 2, 2, 3], dtype=torch.int32)
    _autograd_case(x, wkv, wgate, ape, 4, coff, cu_seqlens=cu, out_cu_seqlens=out_cu)


@pytest.mark.parametrize("d_cmp_dtype", [torch.bfloat16, torch.float32])
def test_ragged_zero_windows_and_bad_prefix(d_cmp_dtype):
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    wkv = torch.randn(256, 256, dtype=x.dtype)
    wgate = torch.randn_like(wkv)
    ape = torch.zeros(4, 256)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    out_cu = torch.tensor([0, 0, 0], dtype=torch.int32)
    cmp, softmax, kv = compress_forward(x, wkv, wgate, ape, 4, 2, cu_seqlens=cu, out_cu_seqlens=out_cu)
    assert cmp.shape == (0, 128)
    assert softmax.shape == kv.shape == (0, 8, 128)
    args = (x, wkv, wgate, cmp.to(d_cmp_dtype), softmax, kv)
    actual = compressor_bwd(*args, cmp_ratio=4, coff=2, cu_seqlens=cu, out_cu_seqlens=out_cu)
    expected = (torch.zeros_like(x), torch.zeros_like(wkv), torch.zeros_like(wgate), torch.zeros_like(ape))
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    invalid = torch.tensor([0, 1, 0], dtype=torch.int32)
    with pytest.raises(ValueError, match="complete active windows"):
        compressor_bwd(*args, cmp_ratio=4, coff=2, cu_seqlens=cu, out_cu_seqlens=invalid)


def test_ragged_routing_ranges():
    lengths = [3, 9, 1, 5]
    ranges, rows = packed_meta_ranges(lengths, lengths, [0, 0, 0, 0], [0, 2, 0, 1], 4, 3)
    assert rows == 7
    assert ranges == [
        (0, 3, 2, 0, -1),
        (2, 13, 1, 0, -1),
        (3, 0, 0, 0, 3),
        (4, 11, 0, 0, 12),
        (5, 12, 0, 0, 13),
        (6, 17, 0, 0, 18),
    ]


def test_compressor_bwd_rejects_projection_width_unsupported_by_joint_cube():
    x = torch.empty((1, 4, 256), dtype=torch.bfloat16)
    weights = torch.empty((128, 256), dtype=x.dtype)
    dc = torch.empty((1, 128), dtype=x.dtype)
    saved = torch.empty((1, 4, 128), dtype=torch.float32)
    with pytest.raises(ValueError, match="joint Cube work requires compress_dim divisible by 256"):
        compressor_bwd(x, weights, weights, dc, saved, saved, cmp_ratio=4)


@pytest.mark.parametrize(
    "tokens, hidden, head_dim, meta_shape",
    [(128, 256, 128, (1, 5)), (132, 256, 128, (64, 5)), (8192, 4096, 512, (1, 5))],
)
def test_fused_entry_launches_once_with_unpadded_x(monkeypatch, tokens, hidden, head_dim, meta_shape):
    x = torch.empty((1, tokens, hidden), dtype=torch.bfloat16)
    weight = torch.empty((2 * head_dim, hidden), dtype=x.dtype)
    dc = torch.empty((tokens // 4, head_dim), dtype=torch.float32)
    saved = torch.empty((tokens // 4, 8, head_dim), dtype=dc.dtype)
    padded_tokens = (tokens + 255) // 256 * 256
    launches = []

    def compile_stub(token_count, hidden_size, head_size, ratio, coff, *args):
        assert (token_count, hidden_size, head_size, ratio, coff) == (tokens, hidden, head_dim, 4, 2)
        assert args[-1] == 28

        def launch(device_x, *inputs):
            launches.append(device_x.shape)
            assert inputs[-4].shape == meta_shape
            assert inputs[-3].shape == inputs[-2].shape == (padded_tokens, 2 * head_dim)
            return torch.empty((padded_tokens, hidden), dtype=x.dtype), weight, weight, torch.empty((4, 2 * head_dim), dtype=dc.dtype)

        return launch

    monkeypatch.setattr(compressor, "resolve_cube_blocks", lambda device, count: 28 if count is None else count)
    monkeypatch.setattr(compressor, "compile_compressor_bwd", compile_stub)
    dx, dwkv, dwgate, dape = compressor_bwd(x, weight, weight, dc, saved, saved, cmp_ratio=4, coff=2)
    assert launches == [(tokens, hidden)]
    assert (dx.shape, dwkv.shape, dwgate.shape, dape.shape) == (x.shape, weight.shape, weight.shape, (4, 2 * head_dim))


@pytest.mark.parametrize(
    "tokens, hidden, head_dim, groups, num_ranges, aiv_flags, aic_flags",
    [(8192, 4096, 512, 2048, 0, [8, 9, 10, 11], [0, 17, 2, 19, 4, 21, 6, 23]), (132, 256, 128, 33, 1, [8, 9], [3, 20])],
)
def test_fused_handoffs_emit_cross_core_sync(tokens, hidden, head_dim, groups, num_ranges, aiv_flags, aic_flags):
    fn = compressor_backward(tokens, hidden, head_dim, 4, 2, "bfloat16", "bfloat16", groups, groups, num_ranges, 28)
    aiv_arrivals = []
    aiv_waits = []
    aic_waits = []

    def collect(node):
        if not isinstance(node, tirx.Call):
            return
        if node.op.name == "tl.ascend_cross_core_set_flag" and int(node.args[0]) == 0:
            aiv_arrivals.append(int(node.args[2]))
        if node.op.name == "tl.ascend_cross_core_wait_flag":
            mode, flag = int(node.args[0]), int(node.args[2])
            (aiv_waits if mode == 0 else aic_waits).append(flag)

    tirx.stmt_functor.post_order_visit(fn.body, collect)
    assert aiv_arrivals == aiv_waits == aiv_flags
    assert aic_waits == aic_flags


@tilelang.testing.requires_ascend
def test_compressor_bwd_kernel():
    run_correctness()
    run_correctness(seq=256, head_dim=512, coff=1, cmp_ratio=128)
    run_correctness(batch=2, seq=128, dtype=torch.float16, seqused=[64, 128], start_pos=[1, 0], packed=True)
    # dX has five M tiles and two N tiles, so the merged tail spans two windows.
    run_correctness(seq=1280, hidden=512)


@tilelang.testing.requires_ascend
def test_compressor_bwd_ragged():
    run_correctness(lengths=[3, 5], compact=True)
    run_correctness(lengths=[3, 9, 1, 5], head_dim=512, compact=True)
    run_correctness(lengths=[17, 7], seqused=[5, 0], start_pos=[1, 0], compact=True, dtype=torch.float16)
    run_correctness(lengths=[17, 7], seqused=[5, 0])
    run_correctness(lengths=[127, 130], head_dim=512, coff=1, cmp_ratio=128, compact=True)
    run_correctness(seq=255)
    run_correctness(lengths=[2, 3], compact=True)


@tilelang.testing.requires_ascend
def test_compressor_bwd_fp32_d_cmp():
    # The same shape exercises both scatter cache entries in a single process.
    run_correctness()
    run_correctness(d_cmp_dtype=torch.float32)
    run_correctness(lengths=[3, 9, 1, 5], head_dim=512, compact=True, d_cmp_dtype=torch.float32)
    run_correctness(lengths=[127, 130], head_dim=512, coff=1, cmp_ratio=128, compact=True, d_cmp_dtype=torch.float32)


@tilelang.testing.requires_ascend
def test_compressor_bwd_fp32_d_cmp_keeps_ape_gradient():
    ratio, head_dim, coff = 4, 128, 2
    x = torch.zeros(1, ratio, 256, dtype=torch.bfloat16)
    x[0, 0, 0], x[0, 1, 0] = 4, -4
    wkv = torch.zeros(coff * head_dim, x.shape[-1], dtype=x.dtype)
    wkv[:, 0] = 1
    wgate = torch.zeros_like(wkv)
    ape = torch.zeros(ratio, coff * head_dim)
    cmp, softmax, kv = compress_forward(x, wkv, wgate, ape, cmp_ratio=ratio, coff=coff)
    dc = 1 + 2**-9  # This FP32 value rounds to 1 in BF16.
    d_cmp = torch.full_like(cmp, dc)
    inputs = tuple(tensor.npu() for tensor in (x, wkv, wgate, d_cmp, softmax, kv))
    _, _, _, d_ape = compressor_bwd(*inputs, cmp_ratio=ratio, coff=coff)
    # The first window masks the previous group, so only the second half contributes.
    expected = torch.zeros_like(ape)
    expected[0, head_dim:], expected[1, head_dim:] = dc, -dc
    torch.testing.assert_close(d_ape.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_compressor_bwd_reuses_l0c_across_tiles():
    # dX has 64 output tiles on 32 blocks, so each block reuses its L0C.
    run_correctness(seq=2048, hidden=2048, head_dim=512)


@tilelang.testing.requires_ascend
def test_compressor_bwd_joint_cube_reuses_l0c_between_phases():
    # Four dW tiles and two dX tiles on three blocks. One block skips dX,
    # and the other two reuse the same physical storage across phases.
    run_correctness(seq=512, hidden=256, head_dim=512, coff=1, cube_blocks=3)


@tilelang.testing.requires_ascend
def test_compressor_bwd_joint_cube_unpadded_x_tail():
    run_correctness(seq=8196, hidden=4096, cube_blocks=28, d_cmp_dtype=torch.float32)


_LARGE_PRECISION = pytest.mark.skipif(
    os.environ.get("TILELANG_COMPRESSOR_LARGE_TESTS") != "1",
    reason="set TILELANG_COMPRESSOR_LARGE_TESTS=1 to include large precision cases",
)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("d_cmp_dtype", [torch.bfloat16, torch.float32], ids=["bf16_d_cmp", "fp32_d_cmp"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(seq=8192, head_dim=512), id="flash-c4a-dense-t8192"),
        pytest.param(dict(seq=8192), id="flash-c4li-dense-t8192"),
        pytest.param(dict(seq=8192, head_dim=512, cmp_ratio=128, coff=1), id="flash-c128a-dense-t8192"),
        pytest.param(dict(seq=384, head_dim=512), id="flash-c4a-dense-t384"),
        pytest.param(dict(seq=8196, head_dim=512), id="flash-c4a-dense-t8196"),
        pytest.param(dict(lengths=(2048, 2048, 2048, 2048), head_dim=512), id="flash-c4a-packed-n4-equal"),
        pytest.param(dict(lengths=(3, 5), head_dim=512), id="flash-c4a-packed-tail"),
        pytest.param(dict(seq=8192, hidden=7168, head_dim=512), id="pro-c4a-dense-t8192", marks=_LARGE_PRECISION),
        pytest.param(dict(seq=32768, head_dim=512), id="flash-c4a-dense-t32768", marks=_LARGE_PRECISION),
    ],
)
def test_compressor_bwd_precision(case, d_cmp_dtype):
    options = dict(hidden=4096, cube_blocks=28) | case
    run_correctness(**options, d_cmp_dtype=d_cmp_dtype)
