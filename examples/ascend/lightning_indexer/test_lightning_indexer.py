"""Check the Lightning Indexer dispatches against an FP32 reference."""

import pytest
import torch

import tilelang.testing

from .indexer import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched

CASES = [
    pytest.param(1, 512, 256, 2, id="P1"),
    pytest.param(1, 4096, 2048, 2, id="P2"),
    pytest.param(4, 2048, 2048, 1, id="P3"),
    pytest.param(1, 1, 2048, 1, id="P4"),
    pytest.param(16, 1, 2048, 1, id="P5"),
    pytest.param(1, 1, 32768, 1, id="P6-P8"),
]


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("batch,rows,keys,compression", CASES)
def test_lightning_indexer(batch, rows, keys, compression):
    generator = torch.Generator().manual_seed(0)
    q = torch.randn((batch, rows, 32, 128), dtype=torch.bfloat16, generator=generator)
    k = torch.randn((batch, keys, 128), dtype=torch.bfloat16, generator=generator)
    w = torch.rand((batch, rows, 32), generator=generator)
    if rows == 1:
        lengths = torch.full((batch, 1), keys, dtype=torch.int32)
        check_rows = [0]
    else:
        lengths = (torch.arange(1, rows + 1, dtype=torch.int32) // compression).repeat(batch, 1)
        check_rows = [0, rows // 2, rows - 1]
    topk = min(512, keys)
    if batch == 1:
        indices, values = indexer_fwd_v41_topk(q[0].npu(), k[0].npu(), w[0].npu(), lengths[0].npu(), topk=topk)
        indices, values = indices.unsqueeze(0), values.unsqueeze(0)
    else:
        indices, values = indexer_fwd_v41_topk_batched(q.npu(), k.npu(), w.npu(), lengths.npu(), topk=topk)
    assert indices.shape == values.shape == (batch, rows, topk)
    assert indices.dtype == torch.int32 and values.dtype == torch.float32
    indices, values = indices.cpu(), values.cpu()

    for b in range(batch):
        for row in check_rows:
            visible = lengths[b, row].item()
            count = min(topk, visible)
            actual = indices[b, row, :count].long()
            value = values[b, row, :count]
            assert ((actual >= 0) & (actual < visible)).all()
            assert (actual[1:] > actual[:-1]).all()
            assert (indices[b, row, count:] == -1).all()
            assert torch.isneginf(values[b, row, count:]).all()
            if count:
                dots = q[b, row].float() @ k[b, :visible].float().T
                expected = (dots.relu() * w[b, row, :, None]).sum(dim=0)
                torch.testing.assert_close(value, expected[actual], atol=1e-4, rtol=1e-5)
                torch.testing.assert_close(value.sort(descending=True).values, expected.topk(count).values, atol=1e-4, rtol=1e-5)
