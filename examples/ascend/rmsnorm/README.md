# BF16 RMSNorm on Ascend

`rms_norm_fwd` normalizes each row of `X` and returns the inverse RMS needed
by `rms_norm_bwd`. Backward returns the gradient of `X` and, when Gamma is
present, the gradient of Gamma.

## Specification

| Parameter | Meaning | Constraints |
| --- | --- | --- |
| `M` (`rows`) | Number of independent rows | Positive integer with no divisibility requirement. The intended test range is 1 to 1,048,576, subject to memory capacity. |
| `D` (`dim`) | Number of elements normalized together in each row | Multiple of 64 in `[64, 8192]`. Default in the test driver is 1792. |
| `has_gamma` | Whether to apply the shared Gamma vector | Passing `gamma` enables scaling and its gradient. Passing `None` skips scaling and returns `None` for the Gamma gradient. |
| `aiv_cores` | AIV budget for forward and launch size for backward | Set to a positive integer up to the device's available AIV count. Defaults to 64. Use 56 on the profiled 950PR card. |
| `axis` | Normalization axis | Fixed to the last axis (`-1`). |
| `epsilon` | Stability term added to the mean square | Fixed to `1e-7`. |

`M` and `D` can vary between calls. TileLang specializes the kernels for
each launch configuration. Put the input tensors on the same Ascend device.

### Forward inputs

| Input | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `X` | `[M, D]` | BF16 | Input rows. |
| `G` (`gamma`) | `[D]` | BF16 | Optional scaling weights shared by all rows. |

### Forward outputs

| Output | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `Y` | `[M, D]` | BF16 | Normalized and optionally scaled rows. |
| `RSTD` | `[M]` | FP32 | Inverse RMS, one value per row. |

For each row `i`, `RSTD[i] = 1 / sqrt(mean(X[i, :] ** 2) + epsilon)`.
Forward computes `Y[i, j] = X[i, j] * RSTD[i]` and multiplies by `G[j]`
when Gamma is present.

Forward sizes its tiles from the row width and UB budget. Large inputs above
the 128 MiB L2 threshold distribute full tiles cyclically across AIVs and
balance the rows of the final partial wave. The multi-wave kernel uses
separate double buffers for `X` and `Y`. Stores of `Y` use `NOTALLOC_CI`
when the output exceeds 512 MiB.

### Backward inputs

| Input | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `DY` | `[M, D]` | BF16 | Upstream gradient of `Y`. |
| `X` | `[M, D]` | BF16 | Input from the matching forward call. |
| `G` (`gamma`) | `[D]` | BF16 | Optional Gamma from the matching forward call. |
| `RSTD` | `[M]` | FP32 | Inverse RMS from the matching forward call. |

### Backward outputs

| Output | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `DX` | `[M, D]` | BF16 | Gradient of `X`. |
| `DG` | `[D]` | FP32 | Gradient of Gamma when present. |

With Gamma enabled, each AIV writes an FP32 partial gradient to workspace.
After a cross-core barrier, the AIVs reduce disjoint column ranges and write
the final FP32 `DG` in the same kernel launch. The launcher groups two AIVs
per block to enable the hardware barrier.

## Usage

Import the host entries from the TileLang repository root. The example uses
56 AIVs as the device budget.

```python
from examples.ascend.rmsnorm.rmsnorm import rms_norm_bwd, rms_norm_fwd

y, rstd = rms_norm_fwd(x, dim=1792, gamma=gamma, aiv_cores=56)
dx, dg = rms_norm_bwd(dy, x, dim=1792, gamma=gamma, rstd=rstd, aiv_cores=56)
```

## Precision tests

Run from the TileLang repository root. The reference tests use PyTorch on CPU.
The device cases require CANN, TorchNPU and an Ascend build of TileLang.

```bash
python -m pytest --confcutdir=examples/ascend/rmsnorm -q -rs examples/ascend/rmsnorm/test_rmsnorm_bf16.py
```

The tests compare `Y`, `RSTD`, `DX` and `DG` with the CPU reference using
`atol=rtol=1e-2`. Cases cover Gamma on and off, short inputs, partial tiles,
grouped Gamma reduction under a tight UB budget, and `dim=8192`. The
forward-only `[8193, 8192]` case crosses the L2 threshold and checks `Y` and
`RSTD` for a partial final wave.

## Profiling

Run the single-shape driver from the TileLang repository root. After checking
accuracy, it uses `tilelang.profiler.do_bench` with `backend="msprof"` and
reports the mean device time per call in microseconds. The defaults are
30 warmup iterations and 50 timed iterations per direction.

```bash
python -m examples.ascend.rmsnorm.run_rmsnorm \
  --rows 65536 --dim 1792 --aiv-cores 56
```

Use `--warmup` and `--iters` to change the sample counts, or add `--fwd-only`
to validate and time only forward. The driver prepares `RSTD` before timing
backward. The backward device time includes the in-kernel Gamma-gradient
reduction and the write of the final FP32 gradient.

Use `--no-bench` with external `msprof op` to collect per-kernel statistics.
For example, the following command reports `Task Duration` for the backward
kernel that writes `DX` and the final `DG`.

```bash
msprof op --aic-metrics=Default,Roofline --kernel-name=rms_norm_bwd_kernel \
  python -m examples.ascend.rmsnorm.run_rmsnorm \
  --rows 65536 --dim 1792 --aiv-cores 56 --no-bench
```

For forward kernel statistics, use `--kernel-name=rms_norm_fwd_kernel` and
add `--fwd-only` to the driver arguments.

### Comparison with CANN

Run the test module as a CLI to check outputs against CANN and time both
implementations with `do_bench(backend="msprof")`. It prints the selected
forward partition and cache policies. Each round uses 30 warmups and 50
timed calls per implementation. With multiple rounds, the script alternates
measurement order and reports median device times. Speedup is CANN time
divided by TileLang time.

```bash
python -m examples.ascend.rmsnorm.test_rmsnorm_bf16 \
  --direction fwd --rows 242144 --dim 1792 --aiv-cores 56 --rounds 3
```
