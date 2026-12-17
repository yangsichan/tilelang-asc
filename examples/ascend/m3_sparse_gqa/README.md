# MiniMax M3 Paged Sparse GQA on Ascend

Dynamic-shape paged sparse GQA prefill kernels for Ascend 950, matching the
MiniMax M3 sparse attention semantics (`Hq = 32`, `Hkv = 2`, `Group = 16`,
`HeadDim = 128`, `PageSize = 128`).

| Files | Purpose |
| --- | --- |
| `kernel.py` | Dynamic-shape compact schedule (`qgroup_schedule_program`) and Q-tiled sparse GQA (`attention_qtile_program`) kernels |
| `prefill.py` | Compilation entry points (`compile_schedule`, `compile_prefill`), dynamic kernel cache, and NPU runtime binding (`prepare_prefill`) |
| `testing.py` | Synthetic/edge input generators, CPU FP32 reference, accuracy checks, and NPU tensor adapters |
| `run_prefill.py` | Standalone correctness verification and benchmark runner across all 14 transfer prefill specs |
| `test_m3_sparse_gqa.py` | Pytest regression suite covering ragged edge cases, dtypes, layouts, compact schedules, `topK = 64`, and dynamic cache reuse |

## Architecture & Capabilities

- **Dynamic Shapes & Kernel Caching**: `batch`, `total_q`, `max_q`, `pages`, and `columns` are runtime-dynamic. Compiled kernels are cached in `_KERNEL_CACHE` by `(mode, compact, qk_dtype, compute_dtype, out_dtype, topk, k_strides, v_strides, cores, scale)`.
- **Adaptive Q-Tiling & Scheduling**:
  - `columns <= 32` (`KV <= 4096`): `tile-q8` (`M = 128`) with fused in-UB AIV scheduling (single kernel launch, zero host/GM schedule round-trip).
  - `columns > 32` (`KV > 4096`): `tile-q4` (`M = 64`) paired with `qgroup_schedule_program`, using an O(1) UB LUT for `columns <= 64` and unbounded linear scan above 64.
- **Data Types & Layouts**: Supports `bfloat16`, `float16`, and `float8_e4m3fn` inputs/outputs with both `NHD` (token-major) and `HND` (head-major) paged KV cache layouts.
  - Native FP8 path (`--fp8-mode native`) runs FP8 Q/K DMA and FP8 QK Cube GEMM directly, casts V to BF16 for PV, and packs FP8 outputs in-kernel (`vcvt + vdintlv + vpack + NORM_B8`).
- **Sparse Semantics**: Supports causal masking, ragged variable-length batches, invalid/unallocated page slots (`-1` or out-of-range), empty selections (zero output), and duplicate page votes (`+log(mult)`).

## Run

Build TileLang with Ascend support; see the [backend guide](../../../tilelang/ascend/README.md).

From the TileLang repository root, select an idle NPU with `ASCEND_RT_VISIBLE_DEVICES`, then run:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0  # Replace 0 with an idle physical NPU.
export PYTHONPATH=.

# Full 14-spec + ragged edge correctness and benchmark sweep:
python examples/ascend/m3_sparse_gqa/run_prefill.py --rounds 8 --repeat 1

# Correctness-only run on a subset of cases:
python examples/ascend/m3_sparse_gqa/run_prefill.py --case KV4096 --no-bench

# Pytest regression suite:
python -m pytest examples/ascend/m3_sparse_gqa/test_m3_sparse_gqa.py -q
```
