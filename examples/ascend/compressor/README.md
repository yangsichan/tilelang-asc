# Compressor pooling backward on Ascend

`compressor_bwd` computes the gradients of the Compressor's two projections,
APE, softmax, and weighted pooling. Pass the gradient of the pooled output
before RMSNorm and RoPE, together with the saved forward window tensors.

## Specification

| Symbol | Meaning | Constraints |
| --- | --- | --- |
| `N` | Number of independent sequences | `B` for dense input. `len(cu_seqlens) - 1` for packed input. |
| `T` | Total number of input tokens | `B * S` for dense input, or the first dimension of packed `x`. Sequence lengths must be positive and may have incomplete windows. |
| `H` | Input hidden size | Positive multiple of 256. Flash uses 4096 and Pro uses 7168. |
| `D` | Pooled output width | 128 or 512. The projection width `c * D` must be divisible by 256. |
| `r` | Compression ratio, passed as `cmp_ratio` | Integer from 2 to 128. The model configurations below use 4 and 128. |
| `c` | Projection width multiplier, passed as `coff` | `1` for no overlap, `2` for overlap. The number of rows per saved window is `c * r`. |
| `M` | Number of window slots in the saved tensors | Computed per sequence as described below. |

| Model configuration | `c` | `r` | `D` | `c * D` |
| --- | ---: | ---: | ---: | ---: |
| Main attention, 128× compression (C128A) | 1 | 128 | 512 | 512 |
| Main attention, 4× compression (C4A) | 2 | 4 | 512 | 1024 |
| Indexer, 4× compression (C4Li) | 2 | 4 | 128 | 256 |

### Inputs and outputs

Use tensors on the same Ascend device for the six data inputs. `x`, `wkv`, and
`wgate` share one dtype. Sequence metadata can be supplied as CPU tensors.

| Input | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `x` | `[B, S, H]` or `[T, H]` | BF16 or FP16 | Dense input, or sequences concatenated along the token axis. |
| `wkv` | `[c * D, H]` | Same as `x` | Value projection weights. |
| `wgate` | `[c * D, H]` | Same as `x` | Score projection weights. |
| `d_cmp` | `[M, D]` | FP32 or same as `x` | Upstream gradient of the pooled output. |
| `softmax` | `[M, c * r, D]` | FP32 | Saved forward probabilities along the window axis, computed with APE and masking. |
| `kv` | `[M, c * r, D]` | FP32 | Saved projected values in the same window order as `softmax`, before weighting. |
| `cu_seqlens` | `[N + 1]` | INT32 | Required for packed `x`. Starts at 0, ends at `T`, and delimits the input sequences. |
| `out_cu_seqlens` | `[N + 1]` | INT32 | Optional prefix of active window counts. Starts at 0, ends at `M`, and may repeat for sequences with zero windows. |
| `seqused` | `[N]` | INT32 tensor or integer sequence | Optional number of active tokens per sequence. Defaults to the input sequence lengths. |
| `start_pos` | `[N]` | INT32 tensor or integer sequence | Optional nonnegative APE starting position for each sequence. Defaults to 0. |

| Output | Shape | Dtype |
| --- | --- | --- |
| `d_x` | Same as `x` | Same as `x` |
| `d_wkv` | `[c * D, H]` | Same as `wkv` |
| `d_wgate` | `[c * D, H]` | Same as `wgate` |
| `d_ape` | `[r, c * D]` | FP32 |

Each sequence starts its own groups of `r` tokens. For a sequence of input
length `L[i]` and active length `U[i]`, the operator uses `U[i] // r` windows.
With `out_cu_seqlens`, the difference between adjacent entries must equal
`U[i] // r`. Then `M = sum(U[i] // r)`. If the prefix is omitted, each
sequence reserves `L[i] // r` slots and `M = sum(L[i] // r)`. Slots after
the active windows are ignored. The `d_x` entries outside complete active
windows are zero. If `M = 0`, pass empty saved tensors and `d_cmp`, and all
four gradients are zero.

With `c = 1`, a window contains the current group's values and probabilities.
With `c = 2`, even window rows correspond to the previous group's first `D`
projection channels. Odd rows correspond to the current group's second `D`
channels. The previous slots of the first group of each sequence must be
masked in the forward pass. `start_pos` offsets the APE row within the
window. Grouping still starts at the first token of each input sequence.

## Usage

Import the host entry point from the TileLang repository root. For a dense
4× compression input, pass `x[B, S, H]` and omit `cu_seqlens`.

```python
from examples.ascend.compressor.compressor_bwd import compressor_bwd

d_x, d_wkv, d_wgate, d_ape = compressor_bwd(
    x,
    wkv,
    wgate,
    d_cmp,
    softmax,
    kv,
    cmp_ratio=4,
    coff=2,
)
```

For packed input, pass `x[T, H]` and the input prefix. For example, with
lengths `[3, 5]` and `r = 4`, only the second sequence produces a complete
window. Its saved tensors have one window, and the first three tokens and
the last token get zero `d_x`.

```python
import torch

cu = torch.tensor([0, 3, 8], dtype=torch.int32)
out_cu = torch.tensor([0, 0, 1], dtype=torch.int32)
d_x, d_wkv, d_wgate, d_ape = compressor_bwd(
    x_packed,
    wkv,
    wgate,
    d_cmp,
    softmax,
    kv,
    cmp_ratio=4,
    coff=2,
    cu_seqlens=cu,
    out_cu_seqlens=out_cu,
)
```

The first call for a new shape or dtype compiles the kernel. `cube_blocks`
defaults to the device's AIC count and can be set to a positive value up to
that count. The packed path supports up to 8192 routing ranges, with at most
one window range and one tail range per sequence. Each Ascend call launches
one kernel, including the zero-window case.

## Precision tests

Run from the repository root with an Ascend build of TileLang, CANN,
and `torch_npu` available for the device tests. Use `-rs` to see skip reasons.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
test_dir=examples/ascend/compressor
test_file="$test_dir/test_compressor_bwd.py"

python -m pytest --confcutdir="$test_dir" -q -rs "$test_file"
```

To run only Flash C4A at `T = 8192` with FP32 `d_cmp`, select its pytest node.
Use `-s` to see the results for each gradient.

```bash
python -m pytest --confcutdir="$test_dir" -q -s -rs \
  "${test_file}::test_compressor_bwd_precision[flash-c4a-dense-t8192-fp32_d_cmp]"
```

The Pro C4A `T = 8192` and Flash C4A `T = 32768` cases are opt-in. Each has
BF16 and FP32 `d_cmp` variants, so four items are skipped by default on
supported hardware. Set the flag below to include them in the full suite.

```bash
TILELANG_COMPRESSOR_LARGE_TESTS=1 python -m pytest \
  --confcutdir="$test_dir" -q -rs "$test_file"
```

The device tests compare all four gradients against the PyTorch reference.
At least 99.5% of each output must pass the dtype-specific `isclose` check.
BF16 uses `rtol = 0.0078125` and `atol = 0.0001`. FP32 uses `rtol = 0.005`
and `atol = 0.000025`. Failing elements must have normalized relative error
below 10. Nonfinite mismatches fail the test.
The tests also require zero token gradients outside active windows and
identical results on replay. The parameterized Flash and Pro shape tests
use 28 AICs.
