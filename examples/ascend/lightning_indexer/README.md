# DeepSeek V4.1 Lightning Indexer

This Ascend 950 AscendC example computes weighted, rectified query-key scores
and returns the top-k key indices and scores. Input queries and keys are
BF16 and weights are FP32. Callers can supply BF16 tensors fake-quantized to
model the FP4 inputs used for the performance measurements.

- `indexer_fwd_v41_topk` accepts query `[S,32,128]`, key `[C,128]`,
  weights `[S,32]`, and visible lengths `[S]`.
- `indexer_fwd_v41_topk_batched` accepts query `[B,S,32,128]`, key
  `[B,C,128]`, weights `[B,S,32]`, and visible lengths `[B,S]`.
- Outputs have `min(topk,C)` columns. Each row lists the selected indices
  in ascending order and the corresponding FP32 scores. Padding uses
  index `-1` and score `-inf`.

The entry points in [indexer.py](indexer.py) dispatch to the kernels in
[_kernels.py](_kernels.py). The 256-key prefill uses an identity-selection
specialization. The two 2048-key prefill shapes use a fused score and
selector with 256-key tiles. The four-batch, 2048-query shape uses three
pipeline stages. Short and long decode use separate score and selection
kernels. The example retains the generic split path and score-only API.

Run the correctness checks on a configured Ascend 950 system.

```bash
python -m pytest examples/ascend/lightning_indexer -q
```

The tests exercise the specialized prefill and decode dispatches and verify
score values, index order, selection, and padding against an FP32 reference.
