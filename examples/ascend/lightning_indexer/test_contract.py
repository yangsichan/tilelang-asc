import pytest
import torch

from . import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched


@pytest.mark.parametrize("layout", ["int64-flat", "int64-matrix", "transpose"])
def test_lengths_layout(layout):
    pytest.importorskip("torch_npu")
    batch, rows, keys = 3, 2, 1024
    query = torch.zeros((batch, rows, 32, 128), dtype=torch.bfloat16, device="npu:0")
    key = torch.zeros((batch, keys, 128), dtype=torch.bfloat16, device="npu:0")
    weights = torch.zeros((batch, rows, 32), dtype=torch.float32, device="npu:0")
    visible = [[0, 3], [8, 17], [18, keys]]
    if layout.startswith("int64"):
        lengths = torch.tensor([[-1, 2**32 + 3], [8, 17], [18, keys + 1]], dtype=torch.int64, device="npu:0")
        if layout == "int64-flat":
            lengths = lengths.view(-1)
    else:
        lengths = torch.tensor(visible, dtype=torch.int32).T.contiguous().to("npu:0").T
        assert lengths.stride() == (1, batch)
    output = indexer_fwd_v41_topk_batched(query, key, weights, lengths, topk=17)
    indices, scores = (t.cpu() for t in output)
    for b, counts in enumerate(visible):
        for r, count in enumerate(counts):
            take = min(count, 17)
            torch.testing.assert_close(indices[b, r, :take], torch.arange(take, dtype=torch.int32))
            assert (indices[b, r, take:] == -1).all()
            assert (scores[b, r, :take] == 0).all()
            assert torch.isneginf(scores[b, r, take:]).all()


@pytest.mark.parametrize("keys, limits", [(2048, [0, 7, 511, 512, 513, 1023, 2047, 2048]), (32768, [32768])])
def test_signed_scores_and_ties(keys, limits):
    pytest.importorskip("torch_npu")
    rows = len(limits)
    query = torch.zeros((rows, 32, 128), dtype=torch.bfloat16)
    query[:, 0, 0] = 1
    key = torch.zeros((keys, 128), dtype=torch.bfloat16)
    key[:, 0] = torch.arange(keys) % 8
    weights = torch.zeros((rows, 32), dtype=torch.float32)
    weights[:, 0] = torch.tensor([-1 if row % 2 == 0 else 1 for row in range(rows)])
    lengths = torch.tensor(limits, dtype=torch.int32)
    args = (tensor.to("npu:0") for tensor in (query, key, weights, lengths))
    indices, values = (tensor.cpu() for tensor in indexer_fwd_v41_topk(*args))
    for row, visible in enumerate(limits):
        scores = key[:visible, 0].float() * weights[row, 0]
        selected = scores.argsort(descending=True, stable=True)[:512].sort().values
        count = selected.numel()
        torch.testing.assert_close(indices[row, :count], selected.int())
        torch.testing.assert_close(values[row, :count], scores[selected], atol=1e-5, rtol=0)
        assert (indices[row, count:] == -1).all()
        assert torch.isneginf(values[row, count:]).all()
