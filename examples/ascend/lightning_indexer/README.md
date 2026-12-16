# Lightning Indexer Sparse Backward on Ascend 950

This example implements the DeepSeek-V4.1-Flash CSA2 / DSA sparse Lightning Indexer
backward operator on Ascend 950 (`dav-3510`). The TileLang kernel uses a 5-stage
cross-query pipeline with 3-way cooperative K gather (`32 AIC + 48 AIV0 + 48 AIV1`
per `BK=128` tile), 256B SIMD pair-sorting and contiguity analysis, packed-`uint64`
strided DMA, and FP32 atomic-add `dK` accumulation.

## Model contract

| Parameter | Supported value |
| --- | --- |
| Indexer heads `H` | `32` (static) |
| Head dimension `D` | `128` (static) |
| Top-K width `K` | `512` (static; invalid slots padded with `-1`) |
| `q`, `k`, `dq`, `dk` dtype | `bfloat16` |
| `w`, `dw`, `dI`, `dk_workspace` dtype | `float32` |
| `indices` dtype | `int32` (unique valid indices in `[0, S_k)` per row, invalid `< 0` or `>= S_k`) |
| `B`, `S_q`, `S_k`, `scale` | Runtime-dynamic (compiled once per `num_cores` SKU, zero recompile) |
| `num_cores` (AI Core count) | `28`, `32` (default), or `36` |

## Module layout

- `kernel.py`: Cooperative-gather backward kernel (`build_lightning_indexer_sparse_bwd_kernel`),
  pure-SIMD auxiliary kernels (`zero_fp32`, `cast_fp32_to_bf16`), and the public entrypoint
  `lightning_indexer_sparse_bwd`.
- `reference.py`: Independent PyTorch FP32/FP64 references (`torch.autograd.grad` and
  closed-form analytical), accuracy metrics, and realistic Top-K index generators
  (`causal_random_sorted`, `random_sorted`, `random`, `topk_realistic`).
- `run.py`: Standalone correctness and informational latency runner.
- `test_lightning_indexer_bwd.py`: Pytest CPU reference, offline Ascend compilation/CCE
  audit, and Ascend NPU correctness/boundary regression suite.

## Build and run

From the repository root with an Ascend-enabled TileLang build and CANN configured:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD"

# Correctness check only
python examples/ascend/lightning_indexer/run.py --check-only

# Correctness + informational latency on default shapes
python examples/ascend/lightning_indexer/run.py

# Custom shape and Top-K distribution
python examples/ascend/lightning_indexer/run.py \
  --batch-size 1 --seq-q 16384 --seq-k 16384 --pattern causal_random_sorted --num-cores 32
```

## Regression tests

```bash
# CPU reference + offline Ascend 950 compile/CCE audit (no NPU required)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$PWD" \
  python -m pytest examples/ascend/lightning_indexer/test_lightning_indexer_bwd.py -v

# Full regression including Ascend NPU device accuracy & boundary tests
PYTHONPATH="$PWD" python -m pytest examples/ascend/lightning_indexer/test_lightning_indexer_bwd.py -v
```
