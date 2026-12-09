# Kimi Delta Attention prefill

Chunked KDA prefill for Ascend. `KDAChunkPrefill` runs three kernels for one
packed batch:

1. **prepare** builds the per-chunk gate, the decayed `q` and `k`, and the
   intra-chunk factors `W`, `U`, and `Aqk`.
2. **state** walks each sequence in chunk order and updates the recurrent
   state. One block keeps a sequence's chunk chain.
3. **output** writes `scale * (qg @ h + Aqk @ vn)`.

`scale` is `1/sqrt(K)` and is applied to both terms. The state update itself
is unscaled. `q` and `k` are used as given; this entry does not L2-normalize
them. `beta` is consumed as BF16, so a caller that uses a sigmoid applies it
before the call.

## Specification

| Item | Value |
| --- | --- |
| Batch | Packed `B=1` |
| Heads | `H = HV`, even |
| Head dimension | `K = V = 128` |
| Chunk length | 64 |
| Activations | BF16 `q`, `k`, `v`, `beta` |
| Gate | FP32 `raw_g`, `a_log`, `dt_bias`; raw sigmoid gate bounded below by `-5` |
| Sequence index | `cu_seqlens` of shape `[num_seqs + 1]`, `int64`, at most 1024 sequences |
| State | FP32 `[num_seqs, H, K, V]` in and out |
| Output | BF16 `[1, T, H, V]` |
| Grid | One block per AIC |

`total_tokens` is dynamic and comes from `q`. Head count, sequence count,
alignment, and the AIC count select the compiled kernel.

A launch is aligned when every sequence length is a multiple of 64, including
an empty sequence. Aligned kernels store full chunks from L0C to global
memory. Any other length uses the variable-length kernels: a tail chunk loads
its valid rows and zero-fills the rest. Omitting `cu_seqlens` selects the
single sequence `[0, T]`.

The returned state is `[num_seqs, H, K, V]`. A caller that stores state as
`[num_seqs, H, V, K]` transposes the last two axes on the way in and on the
way out.

## `run_prefill.py`

Correctness and performance runner. It requires `torch_npu` and an NPU.
`smoke` and `correctness` compare the output and the final state with the
float32 `kda_ref` in that file, on CPU. `bench` times the aligned profile
`S=16384`, `H=96` and does not check accuracy.

From the repository root:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH=.
python examples/ascend/kda/run_prefill.py --mode smoke
python examples/ascend/kda/run_prefill.py --mode correctness
python examples/ascend/kda/run_prefill.py --mode correctness --varlen
python examples/ascend/kda/run_prefill.py --mode bench
```

| Flag | Meaning |
| --- | --- |
| `--mode {smoke,correctness,bench}` | `smoke` is one aligned shape (`T=128`, `H=2`). `correctness` is 15 packed shapes whose nominal lengths are multiples of 64. `bench` times `S=16384`, `H=96`. Default: `smoke`. |
| `--varlen` | With `correctness` only. Each sequence length is in `[75%, 125%]` of `T/N` and the set is not entirely 64-aligned, so the variable-length kernel runs. |
| `--case N` | Run only the zero-based case. |
| `--device N` | NPU index. Default: `0`. |
| `--output PATH` | JSON report. Default: `results.json`. |
| `--rounds N` | Timed rounds in `bench`. Default: `1`. |
| `--warmup N` | Warmup iterations. Default: `8`. |
| `--repeat N` | Timed iterations per round. Default: `20`. |

`correctness` draws a seeded `randn` in a BF16-safe range. `bench` uses
constant inputs. The report records the device name, TileLang version, and,
for correctness modes, pass/fail for the output and the final state.
