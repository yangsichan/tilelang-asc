# FP8 Lightning Indexer forward on Ascend

This example computes right-aligned causal Top-K key indices on Ascend 950.
Q and K are FP8 E4M3FN in BSND layout, with 32 query heads, one shared key head,
and head dimension 128. The kernel applies ReLU to QK scores, reduces across
heads with FP32 input weights, and selects indices using BF16 ranking scores.

## Supported shapes

`B` is the batch size, `sq` counts query tokens in this call, and `sk` counts
key positions supplied to the kernel after KV compression. `ratio` is the
number of original token positions per key position. Use `ratio = 1` for
uncompressed keys or `ratio = 2` for 2× compression.

| Entry point | Scale format | Query length `sq` | Key length `sk` |
| --- | --- | --- | --- |
| `prefill_fwd` | FP32 per token and head | `sq = sk * ratio`, so 256–2048 at ratio 1 or 512–4096 at ratio 2 | 256–2048, in multiples of 256 |
| `prefill_scale_fp8_fwd` | E8M0 per 32 head elements | `sq = sk * ratio`, so 256–2048 at ratio 1 or 512–4096 at ratio 2 | 256–2048, in multiples of 256 |
| `decode_fwd` | FP32 per token and head | `sq = 1` | 512–32768, in multiples of 512 |

| Attribute | Value or constraint |
| --- | --- |
| Query heads / KV heads / head dimension | Fixed at `32 / 1 / 128` |
| Top-K | Fixed cap of `512`. Output width is `min(sk, 512)`. |
| KV compression ratio | `ratio = 1` or `2` for every entry point |
| Causal mask | Always right-aligned. For zero-based query row `q`, the visible key count is `clamp((sk * ratio - sq + q + 1) // ratio, 0, sk)`. This gives `(q + 1) // ratio` in Prefill and `sk` in Decode. |
| Batch size | Positive `B`. The entry points specialize on input shapes and set no explicit batch limit. |

| Parameter | Definition | Shape | dtype |
| --- | --- | --- | --- |
| `query` (`Q`) | Quantized queries | `[B, sq, 32, 128]` | FP8 E4M3FN |
| `key` (`K`) | Quantized compressed keys | `[B, sk, 1, 128]` | FP8 E4M3FN |
| `weights` (`W`) | Per-query head weights | `[B, sq, 32]` | FP32 |
| `query_scale` | Query scales for the FP32-scale entries | `[B, sq, 32]` | FP32 |
| `key_scale` | Key scales for the FP32-scale entries | `[B, sk, 1]` | FP32 |
| `query_scale` | Query block scales for MXFP8 Prefill | `[B, sq, 32, 2, 2]` | E8M0 bytes in `torch.uint8` |
| `key_scale` | Key block scales for MXFP8 Prefill | `[B, sk, 1, 2, 2]` | E8M0 bytes in `torch.uint8` |
| `indices` | Zero-based selected key indices, padded with `-1` when fewer keys are visible | `[B, sq, 1, min(sk, 512)]` | INT32 |

Pass contiguous input tensors on the same Ascend NPU.

## Run

Build TileLang with Ascend support and load the CANN environment. Import the
entry points from Python with the repository root on `PYTHONPATH`.

```python
import torch_npu

from examples.ascend.lightning_indexer_fwd import decode_fwd, prefill_fwd, prefill_scale_fp8_fwd

prefill_indices = prefill_fwd(q, k, qs, ks, w, ratio=2)
mxfp8_indices = prefill_scale_fp8_fwd(q, k, qs_e8m0, ks_e8m0, w, ratio=2)
decode_indices = decode_fwd(q_one, k_cache, qs_one, ks_cache, w_one, ratio=2)
```

### Correctness checks

The output contains local key indices in the compressed K tensor. The kernel
does not guarantee score order or index order. Validate membership per query
row.

1. Let `width = min(sk, 512)` and compute `visible` using the causal formula
   above. Check that the row contains exactly `min(visible, width)` distinct
   indices in `[0, visible)` and that every remaining entry is `-1`.
2. When `visible <= width`, expect every visible key. This includes Decode
   with `sk = 512` and Prefill rows with exactly 512 visible keys. Prefill
   rows with `visible < width` use the ascending prefix followed by padding.
3. When `visible > width`, round the reference scores to BF16 and find the
   `width`-th largest visible score. Every key above the cutoff must be
   present. Fill the remaining slots with keys tied at the cutoff.

For FP32-scale Prefill, the 950DT regression check permits exchanges caused by
FP8 Cube rounding at a BF16 midpoint. For each reference FP32 score, use
`16 * ulp_fp32(score) + 2 * gamma32 * sum(abs(head_contribution))` as the
radius, capped at `1/64` of the smaller adjacent BF16 spacing.
`gamma32 = (32 * 2^-24) / (1 - 32 * 2^-24)` and the head contributions
include the key scale. Round both interval endpoints to BF16. An exchange is
valid only when the lowest upper endpoint among selected keys is at least the
highest lower endpoint among visible excluded keys. Index bounds, uniqueness,
counts and padding are checked exactly.

Use finite FP8 data for accuracy checks. Clamp synthetic E4M3FN stress inputs
to `[-448, 448]` before conversion. For input immutability, compare the original
FP8 bytes using `tensor.view(torch.uint8)` so identical NaN bytes compare equal.

## Performance

Published 950DT measurements used 36 AIC / 72 AIV and CANN 9.3. These are
steady-state device Task Durations from the source implementation. The strict
paths passed CPU Top-K checks on the listed fixtures. [Delivery report](https://github.com/dangyw18/Private-ascend/blob/069d6e01a5a3b78f0d3cc24a24e7f0ebe5b0e102/indexer/indexer_fwd/Report.md#L251)

| Case | B / sq / sk / ratio | Path | Task (µs) | MFU / BWU |
| --- | --- | --- | ---: | ---: |
| P1 | 1 / 512 / 256 / 2 | FP32-scale prefill | 1.28 | — (short prefix) |
| P1 | 1 / 512 / 256 / 2 | MXFP8 prefill (R14) | 3.60 | — (short prefix) |
| P2 | 1 / 4096 / 2048 / 2 | FP32-scale prefill | 57.42 | 57.66% MFU |
| P2 | 1 / 4096 / 2048 / 2 | MXFP8 prefill (R14) | 56.11 | 59.01% MFU |
| P3 | 4 / 2048 / 2048 / 1 | FP32-scale prefill | 115.50 | 57.37% MFU |
| P3 | 4 / 2048 / 2048 / 1 | MXFP8 prefill (R14) | 108.83 | 60.88% MFU |
| P4 | 1 / 1 / 2048 / 1 | FP32-scale decode | 3.60 | 1.92% BWU |
| P5 | 16 / 1 / 2048 / 2 | FP32-scale decode | 5.75 | 19.27% BWU |
| P6 | 1 / 1 / 32768 / 2 | FP32-scale decode | 7.49 | 14.46% BWU |
| P7 | 1 / 1 / 32768 / 1 | FP32-scale decode | 7.62 | 14.20% BWU |
| P8 | 1 / 1 / 32768 / 1 | FP32-scale decode | 9.62 | 11.26% BWU |
| D1 | 32 / 1 / 32768 / 1 | FP32-scale decode | 51.31 | 67.53% BWU |
| D2 | 64 / 1 / 32768 / 1 | FP32-scale decode | 87.85 | 78.90% BWU |

MFU uses useful QK operations and a 973 TFLOP/s FP8 Cube peak. Decode BWU is
estimated from logical input/output bytes and a 4 TB/s peak. P7 and P8 use
different inputs.

Earlier same-device comparisons against native AscendC were recorded in R14
and R15. Use these rows for speedup comparisons. [R14/R15 paired results](https://github.com/dangyw18/Private-ascend/blob/069d6e01a5a3b78f0d3cc24a24e7f0ebe5b0e102/indexer/indexer_fwd/Report.md#L274)

| Path | Cases | TileLang Task (µs) | AscendC Task (µs) | Speedup |
| --- | --- | ---: | ---: | ---: |
| FP32-scale prefill | P2 / P3 | 56.89 / 110.28 | 123.09 / 211.96 | 2.16× / 1.92× |
| MXFP8 prefill | P1 / P2 / P3 | 3.60 / 56.11 / 108.83 | 10.77 / 122.83 / 211.11 | 2.99× / 2.19× / 1.94× |
| FP32-scale decode | P4 / P5 / P6 / P7 | 2.74 / 4.85 / 6.76 / 7.01 | 10.17 / 11.28 / 13.46 / 13.42 | 3.72× / 2.32× / 1.99× / 1.91× |
| FP32-scale decode | D1 / D2 | 46.19 / 83.85 | 60.90 / 135.22 | 1.32× / 1.61× |

MXFP8 figures are from the strict FP32 accumulation path measured in R14.
All three MXFP8 cases passed the CPU Top-K check. [R14 MXFP8 results](https://github.com/dangyw18/Private-ascend/blob/069d6e01a5a3b78f0d3cc24a24e7f0ebe5b0e102/indexer/reports/2026-12-03-950dt-r14.md#L4-L8)

## Extension targets

- Long-context Prefill with `sq = 65536`. A full Prefill at that length
  requires `sk = 65536` at `ratio = 1` or `sk = 32768` at `ratio = 2`.
  For chunked Prefill, `sq` is the chunk length and `sk` includes the
  available key history. Longer key lengths, such as `sk = 131072`, are
  additional validation targets for long-context Decode and chunked Prefill.
- The 64-query-head, Top-K 2048 configuration. [DeepSeek-V3.2 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json)
