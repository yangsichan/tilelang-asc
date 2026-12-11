"""CPU reference contracts and Ascend-only Compressor regression coverage."""

import torch
import pytest

from examples.ascend.compressor.reference import compare_outputs, official_golden
from examples.ascend.compressor.testing import INPUT_NAMES, make_inputs


@pytest.mark.parametrize("r,c", [(2, 2), (4, 2), (128, 1)])
def test_history_completes_one_compressed_output(r, c):
    h, d = 32, 8
    x = torch.zeros(1, h, dtype=torch.bfloat16)
    weights = torch.zeros(c * d, h, dtype=torch.bfloat16)
    ape = torch.zeros(r, c * d)
    cu, past = torch.tensor([0, 1], dtype=torch.int32), torch.tensor([r - 1], dtype=torch.int64)
    kv, score = torch.full((1, c * r, c * d), 2.0), torch.zeros(1, c * r, c * d)
    if c == 2:
        for slot in range(r - 1):
            kv[0, slot, d:] = slot + 1
        expected = (r - 1) / 2
    else:
        expected = 2 * (r - 1) / r
    inputs = (x, weights, weights, ape, cu, past, kv, score)
    result = official_golden(*inputs, r=r, c=c, safe_capacity=True)
    torch.testing.assert_close(result["compressed"], torch.full((1, d), expected), rtol=0, atol=0)
    assert result["out_cu_seqlens"].tolist() == [0, 1]
    assert result["processed_lens_out"].tolist() == [r]
    torch.testing.assert_close(result["kv_state_out"][0, r - 1], torch.zeros(c * d), rtol=0, atol=0)
    compare_outputs(result, result, inputs, r=r, c=c)
    corrupt = {name: value.clone() for name, value in result.items()}
    corrupt["kv_state_out"][0, 0, :1].view(torch.int32).bitwise_xor_(1)
    with pytest.raises(AssertionError, match="bitwise"):
        compare_outputs(corrupt, result, inputs, r=r, c=c)


@pytest.mark.parametrize("lengths,past", [([1], [0]), ([1], [3]), ([9], [0]), ([0, 1, 6, 10], [2**53 + 1, 1, 3, 8])])
@pytest.mark.parametrize("score_scale", [1, 1000])
def test_r2_pooling_against_explicit_windows(lengths, past, score_scale):
    """Independently check the r2 extension, including stored APE and ring wrap."""
    torch.manual_seed(23)
    h, d, r, c = 32, 8, 2, 2
    t, n = sum(lengths), len(lengths)
    x = torch.randn(t, h).bfloat16()
    wk, ws = [torch.randn(c * d, h).bfloat16() / 8 for _ in range(2)]
    ws = ws * score_scale
    ape = torch.randn(r, c * d) * score_scale
    kin, sin = [torch.randn(n, c * r, c * d) for _ in range(2)]
    sin *= score_scale
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    p = torch.tensor(past, dtype=torch.int64)
    inputs = (x, wk, ws, ape, cu, p, kin, sin)
    actual = official_golden(*inputs, r=r, c=c)
    k, score = x.float() @ wk.float().T, x.float() @ ws.float().T
    expected, counts = [], [0]
    for seq, length in enumerate(lengths):
        start = past[seq]
        for end in range((start // r + 1) * r, start + length + 1, r):
            values, logits = [], []
            for pos in range(max(0, end - c * r), end):
                channel = 0 if pos < end - r else d
                if pos < start:
                    values.append(kin[seq, pos % (c * r), channel : channel + d])
                    logits.append(sin[seq, pos % (c * r), channel : channel + d])
                else:
                    token = int(cu[seq]) + pos - start
                    values.append(k[token, channel : channel + d])
                    logits.append(score[token, channel : channel + d] + ape[pos % r, channel : channel + d])
            expected.append((torch.stack(values) * torch.stack(logits).softmax(0)).sum(0))
        counts.append(len(expected))
        for token in range(length):
            pos, index = start + token, int(cu[seq]) + token
            if token >= length - c * r:
                torch.testing.assert_close(actual["kv_state_out"][seq, pos % (c * r)], k[index])
                torch.testing.assert_close(actual["score_state_out"][seq, pos % (c * r)], score[index] + ape[pos % r])
    expected = torch.stack(expected) if expected else torch.empty(0, d)
    torch.testing.assert_close(actual["compressed"], expected, atol=1e-6, rtol=1e-5)
    assert actual["out_cu_seqlens"].tolist() == counts
    assert actual["processed_lens_out"].tolist() == [p + length for p, length in zip(past, lengths)]
    compare_outputs(actual, actual, inputs, r=r, c=c)


def test_empty_sequence_and_huge_history_metadata():
    h, d = 32, 8
    x, weights = torch.zeros(5, h, dtype=torch.bfloat16), torch.zeros(2 * d, h, dtype=torch.bfloat16)
    cu = torch.tensor([0, 0, 1, 5], dtype=torch.int32)
    past = torch.tensor([2**53 + 3, 3, 7], dtype=torch.int64)
    inputs = (x, weights, weights, torch.zeros(4, 2 * d), cu, past, torch.ones(3, 8, 2 * d), torch.zeros(3, 8, 2 * d))
    result = official_golden(*inputs, r=4, c=2, safe_capacity=True)
    assert result["out_cu_seqlens"].tolist() == [0, 0, 1, 2]
    assert result["processed_lens_out"].tolist() == [2**53 + 3, 4, 11]
    torch.testing.assert_close(result["compressed"][:2], torch.tensor([0.75, 0.875])[:, None].expand(2, d), rtol=0, atol=0)
    compare_outputs(result, result, inputs, r=4, c=2)


@pytest.fixture
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize(
    "t,n,d,r,c",
    [
        (128, 4, 512, 4, 2),
        (512, 4, 512, 4, 2),
        (2048, 4, 128, 4, 2),
        (1024, 1, 512, 128, 1),
        (17, 3, 128, 4, 2),
        (1, 1, 128, 4, 2),
        (1, 1, 128, 2, 2),
        (17, 3, 128, 2, 2),
        (128, 4, 512, 2, 2),
        (512, 4, 128, 2, 2),
        (2049, 4, 512, 2, 2),
        (8193, 1, 128, 2, 2),
    ],
)
def test_forward_packed_direct_and_tails(npu_device, tmp_path, t, n, d, r, c):
    from examples.ascend.compressor.fwd import prepare_compressor

    lengths = [t] if n == 1 else ([0, 5, 12] if n == 3 else [t // 4 - 1, 1, t // 4, t - t // 2])
    case = dict(id=f"regression-{t}-{d}-{r}", T=t, N=n, H=7168, D=d, r=r, c=c, lengths=lengths, past=[r - 1] * n)
    cpu, _ = make_inputs(torch, case, 42, tmp_path)
    expected = official_golden(*(cpu[name] for name in INPUT_NAMES), r=r, c=c, safe_capacity=True)
    inputs = [cpu[name].to(npu_device) for name in INPUT_NAMES]
    prepared = prepare_compressor(*inputs, r=r, c=c, D=d)
    for _ in range(2):
        actual = prepared()
        torch.npu.synchronize()
        compare_outputs(actual, expected, [cpu[name] for name in INPUT_NAMES], r=r, c=c)
    for name, value in zip(INPUT_NAMES, inputs):
        assert torch.equal(value.cpu().view(torch.uint8), cpu[name].view(torch.uint8))


@pytest.mark.parametrize("r", [2, 4])
def test_same_addresses_metadata_and_state_continuation(npu_device, tmp_path, r):
    from examples.ascend.compressor.fwd import prepare_compressor

    case = dict(id="continuity", T=5, N=1, H=4096, D=128, r=r, c=2, lengths=[5], past=[2**53 + 6])
    cpu, _ = make_inputs(torch, case, 77, tmp_path)
    inputs = [cpu[name].to(npu_device) for name in INPUT_NAMES]
    prepared = prepare_compressor(*inputs, r=r, c=2, D=128)
    counts = []
    for _ in range(2):
        expected = official_golden(*(cpu[name] for name in INPUT_NAMES), r=r, c=2, safe_capacity=True)
        actual = prepared()
        torch.npu.synchronize()
        compare_outputs(actual, expected, [cpu[name] for name in INPUT_NAMES], r=r, c=2)
        counts.append(int(actual["out_cu_seqlens"][-1].cpu()))
        for index, source, target in [
            (5, "processed_lens", "processed_lens_out"),
            (6, "kv_state", "kv_state_out"),
            (7, "score_state", "score_state_out"),
        ]:
            cpu[source] = actual[target].cpu()
            inputs[index].copy_(actual[target])
    assert counts == ([2, 3] if r == 2 else [1, 2])


@pytest.mark.parametrize(
    "t,n,d,r,c",
    [(128, 1, 512, 4, 2), (512, 4, 512, 4, 2), (2048, 4, 128, 4, 2), (1024, 1, 512, 128, 1), (17, 3, 128, 2, 2), (513, 4, 512, 2, 2)],
)
def test_prepared_buffer_abi_without_device(monkeypatch, t, n, d, r, c):
    """Check the host API's storage and call ABI with explicit CPU mocks."""
    from types import SimpleNamespace
    from examples.ascend.compressor import fwd

    device = SimpleNamespace(type="npu")

    class Tensor:
        def __init__(self, value):
            self.value = value
            self.device = device

        @property
        def shape(self):
            return self.value.shape

        @property
        def ndim(self):
            return self.value.ndim

        @property
        def dtype(self):
            return self.value.dtype

        def is_contiguous(self):
            return self.value.is_contiguous()

        def untyped_storage(self):
            return self.value.untyped_storage()

        def view(self, *shape):
            return Tensor(self.value.view(*shape))

        def numel(self):
            return self.value.numel()

        def element_size(self):
            return self.value.element_size()

    fake = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        int32=torch.int32,
        int64=torch.int64,
        empty=lambda shape, *, dtype, device: Tensor(torch.empty(shape, dtype=dtype)),
    )
    monkeypatch.setattr(fwd, "torch", fake)
    monkeypatch.setattr(fwd, "cube_core_count", lambda device: (28, 28))
    cfg = fwd.Config(t, n, 4096, d, r, c, 28)
    observations = []

    def compilation(config):
        assert config == cfg

        def initialize(*args):
            assert len(args) == 8
            observations.append(int(args[3].value[0]))

        def fused(*args):
            assert len(args) == 14
            assert tuple(args[-2].shape) == cfg.ring_shape
            assert tuple(args[-1].shape) == cfg.halo_shape
            assert args[0] is inputs[0]

        return dict(prepare=initialize, fused=fused)

    monkeypatch.setattr(fwd, "compile_compressor", compilation)
    shapes = [(t, 4096), (cfg.width, 4096), (cfg.width, 4096), (r, cfg.width), (n + 1,), (n,), (n, c * r, cfg.width), (n, c * r, cfg.width)]
    types = [torch.bfloat16] * 3 + [torch.float32, torch.int32, torch.int64, torch.float32, torch.float32]
    inputs = [Tensor(torch.zeros(shape, dtype=dtype)) for shape, dtype in zip(shapes, types)]
    prepared = fwd.prepare_compressor(*inputs, r=r, c=c, D=d)
    prepared()
    inputs[5].value.fill_(5)
    prepared()
    assert observations == [0, 5]
    import math

    expected = 4 * (math.prod(cfg.ring_shape) + math.prod(cfg.halo_shape))
    assert prepared.scratch_bytes == expected


@pytest.mark.parametrize("dim,ratio,overlap", [(128, 4, 2), (512, 128, 1), (128, 2, 2), (512, 2, 2)])
def test_dynamic_compile_cache_ignores_total_token(monkeypatch, dim, ratio, overlap):
    import tilelang.testing

    if not tilelang.testing.ascend_backend_compiled():
        pytest.skip("Ascend backend required for explicit-target program construction")
    from examples.ascend.compressor import fwd

    calls = []
    monkeypatch.setattr(fwd.tilelang, "compile", lambda program, **kwargs: calls.append(program) or object())
    fwd._compile_schedules.cache_clear()
    try:
        for t in (17, 128, 512, 2048, 8192):
            fwd.compile_compressor(fwd.Config(t, 4, 7168, dim, ratio, overlap, 28))
            assert len(calls) == 3
        assert fwd._compile_schedules.cache_info().hits == 4
    finally:
        fwd._compile_schedules.cache_clear()
