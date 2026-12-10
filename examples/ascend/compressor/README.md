# Compressor forward on Ascend

Stateful learned KV compression for Ascend 950 (`dav-3510`). The example computes
two BF16 projections with FP32 accumulation, adds positional scores, applies
stable softmax pooling, and returns FP32 compressed tokens and updated ring states.
It stops before RMSNorm, RoPE, rotation, and quantization.

| File | Purpose |
| --- | --- |
| `kernel.py` | Projection, packed bulk reduction/pooling, and direct split-one path |
| `fwd.py` | Shape-specialized compilation, prepared buffers, and functional API |
| `reference.py` | Frozen official CPU pooling reference and five-output checks |
| `reference/` | Immutable DeepSeek Compressor class snapshot and source attribution |
| `testing.py` | Deterministic cases, timing, environment capture, and retained profiling |
| `ascendc.py` | Native `cann-ops-transformer-custom` wheel comparison adapter |
| `run_compressor.py` | Correctness-gated benchmark and profiling runner |
| `test_compressor.py` | CPU reference contracts and NPU regression tests |

## Contract

Supported `(D,r,c)` configurations are `(512,128,1)`, `(512,4,2)`, `(128,4,2)`,
`(512,2,2)`, and `(128,2,2)`;
H is 4096 or 7168. Here r is the compression ratio and c selects overlap.
All tensors are contiguous on one NPU. Weights have shape `[cD,H]`, without a
transpose at the API boundary.

| Input | Shape | Dtype |
| --- | --- | --- |
| x | T,H | BF16 |
| w_kv, w_score | cD,H | BF16 |
| ape | r,cD | FP32 |
| cu_seqlens | N+1 | int32 |
| processed_lens | N | int64 |
| kv_state, score_state | N,c*r,cD | FP32 |

The result is a dictionary containing `compressed`, `out_cu_seqlens`,
`kv_state_out`, `score_state_out`, and `processed_lens_out`. States and
compressed values are FP32; metadata is int32/int64 respectively.

For sequence s with L new tokens and p processed tokens, the output count is
`(p+L)//r-p//r`. Output capacity is `min(T,T//r+N)`; only rows below
`out_cu_seqlens[-1]` are defined. Capacity can exceed `T//r` when history completes
a block. Input states are read-only, and output buffers must not alias inputs or
one another. Each absolute token position uses slot `position % (c*r)`, storing
all cD channels. Score state already includes APE; slots not written by this call
must preserve their input bits.

r2 and r4 pool the first D channels of the previous block with the second D channels
of the current block. Missing history is masked with zero KV and negative
infinity score. r128 uses a single non-overlapping block. Packed sequences may
have empty segments, but total T and N must be positive, with
`N <= min(T,4096)` and `T <= 131072`. Cu must start at zero, be nondecreasing, and
end at T. History lengths are nonnegative int64, and p+L must not overflow.
Tensor contents are not validated by host reads in the NPU API.

`prepare_compressor(..., r=r, c=c, D=D)` compiles and allocates once, returning a
callable with reusable output buffers. It rereads input metadata and states on
every call. To continue a sequence, explicitly provide/copy the preceding output
states and processed lengths into the next call's inputs. `compressor_fwd(...)`
is the allocating, one-call interface. Both submit on the current NPU stream.

## Implementation

The implementation uses a state/metadata preparation kernel followed by a mixed
Cube/Vector kernel. Projection uses M256 L1 tiles, M128 L0 tiles, split-K for
short inputs, and double-buffered projection storage with boundary halo rows.
The separate `_fused_r2` and `_fused_r4` entries share the parameterized overlap
implementation. For r2/r4 split-K, partials are loaded in groups into UB and reduced in one VF,
preserving the FP32 addition order. Each KV/score group buffer is at most 32 KiB.
Packed states are preserved with contiguous DMA rather than elementwise copies.
For r2, each overlapping window has four tokens and the ring state has shape
`[N,4,2D]`; bulk pooling still batches independent compressed tokens in one VF.
The frozen official model enables overlap only for r4. The r2 CPU reference
explicitly extends its constructor to enable overlap for r2, retaining the same
forward/pooling code; this is an extension of that model's supported configuration.

The r128 path reuses pooled blocks for complete state output, distributes residual
state rows across AIVs, and preserves only unfinished cross-wave halo rows. Its
preparation kernel uses the Vector core count and copies only unchanged state
slots. Softmax uses four independent max/sum/weighted-sum chains and fused vector
operations; APE row bounds are computed outside the VF. FP32 output and exact
division are retained.

`total_token` and output capacity use `T.dynamic()`. The first call for a fixed
(H,D,r,c,N,core-count) compiles preparation and short/long projection schedules;
changing only T selects a precompiled schedule and allocates new runner buffers,
without compiling again. Core count comes from the selected NPU. Each prepared
runner remains bound to its own tensor shapes and storage.

See [performance.md](performance.md) and [performance.csv](performance.csv) for
reported Ascend 950 measurements, comparison boundaries, and remaining slower
cases. Performance results do not replace NPU correctness checks.

## Run

Build TileLang with Ascend support; see the [backend guide](../../../tilelang/ascend/README.md).
Use matching PyTorch, torch_npu, CANN, and driver installations. The native
reference comparison additionally requires a server-built
`cann-ops-transformer-custom` wheel containing Compressor. The runner does not
install packages or build that wheel.

From the TileLang repository root:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH=.
python examples/ascend/compressor/run_compressor.py --suite smoke \
  --providers tilelang --output /tmp/compressor-smoke
python -m pytest examples/ascend/compressor/test_compressor.py -q
```

Select the r2 extension explicitly (default suites retain r4/r128):

```bash
python examples/ascend/compressor/run_compressor.py --suite typical --ratios 2 \
  --providers tilelang --no-profile --output /tmp/compressor-r2-correctness
python examples/ascend/compressor/run_compressor.py --suite sweep --ratios 2 \
  --tokens 4 17 128 513 2048 8192 --providers tilelang --no-profile \
  --output /tmp/compressor-r2-sweep
```

Use `--providers tilelang ascendc` only if the installed native wheel supports
the same r2/c2 configuration. Existing performance CSV data covers r4/r128.

The default smoke suite has six short history/tail cases. A sweep covers H7168,
three configurations, T128/512/2048/8192, and single/packed layouts (24 cases):

```bash
python examples/ascend/compressor/run_compressor.py --suite sweep \
  --output /tmp/compressor-sweep
python examples/ascend/compressor/run_compressor.py --suite sweep \
  --hidden 4096 7168 --tokens 128 256 512 1024 2048 8192 \
  --output /tmp/compressor-full
python examples/ascend/compressor/run_compressor.py --suite sweep \
  --tokens 127 129 511 513 2047 2049 --output /tmp/compressor-tails
```

`--list-cases` works without an NPU. Use `--case ID` to select cases, or
`--start-from ID` to resume inclusively into a new output directory. Other suites
are `baseline` (six T128 shapes), `typical` (ragged/empty/large-history cases),
`large` (T8192 single/packed), and `decode` (T1 completing a history block).
Shapes specialize compilation; large sweeps can take substantial compilation
and CPU-reference time. Maximum T/N and sustained decode throughput have not
been validated. This is a prefill-focused example.

## Native wheel and measurement boundaries

By default the runner imports `cann_ops_transformer_custom`, then resolves
`torch.ops.cann_ops_transformer.compressor`. When its internal
`_compressor_forward` is registered, the adapter binds that actual schema by
argument name and takes the compressed tensor from its tuple result. This avoids
public-wrapper positional ordering mismatches. `--ascendc-module` and
`--ascendc-op` override installed names. Both schemas and bound argument types
are saved before the first native call.

The wheel returns BF16 compressed values and updates a merged FP32 cache in
place; it does not return the TileLang metadata or complete separate ring-state
outputs. It also allocates outputs inside its API. Consequently the comparison
is a native-API diagnostic, not equal-boundary FP32 performance acceptance.
The adapter never synthesizes missing metadata as measured native outputs.

Native start_pos is int32; unsupported int64-history cases are marked skipped,
without truncation. Default `--ascendc-cache-mode linear` uses paged linear cache
for every T, avoiding a cache-mode change along the length sweep. `auto` permits
short ring cases; forced ring is skipped when the required block exceeds the
inspected arch35 limit of 1024. Cache layouts keep history reads disjoint from
new writes across repeated independent requests.

The runner checks all TileLang outputs before and after timing. Updated FP32
values use elementwise atol=rtol=1e-3; metadata and preserved state slots are
exact. Native BF16 compressed values use a separate configurable diagnostic
tolerance (`--ascendc-atol/rtol`, defaults 1e-2), with the original FP32 threshold
violations also recorded. Native updated FP32 cache still uses 1e-3 and unwritten
cache rows are bitwise checked.

Default timing is ten warmup calls and seven NPU Event samples of twenty calls.
It uses fixed inputs and warm caches, without explicit L2 flushing. Events cover
the complete device-stream interval, including submission and inter-kernel gaps;
they do not measure CPU API latency or isolated kernel time. Buffer allocation
and compilation for TileLang occur outside timing. Swap provider order with
`--providers ascendc tilelang` to check ordering effects.

A separate three-call torch_npu/CANN profile retains available raw data, traces,
and CSVs using Level1/PipeUtilization. `kernel_details.csv` is summarized by name;
its kernel-sum excludes gaps. Use `--metrics Memory` for another supported metric
collection, or `--no-profile` when wrapping the process with external msprof.
`--do-bench` adds `do_bench(backend="msprof")` for both full callables, separately
labeled as a secondary diagnostic because backend aggregation varies and its
temporary data may be deleted. Helper returns are milliseconds; Event results
are microseconds. Pipe ratios do not imply MFU or bandwidth saturation.

Each output directory saves environment/module/library identities, case/CLI
settings, exact inputs and shared weights, golden/results, generated ASC,
individual Event samples, throughput, errors, and retained profiles. A failure
keeps earlier checkpoints and exits nonzero; `--continue-on-error` collects more
cases but still reports failure. Native int32-unsupported cases are explicit
skips, not zero-latency samples.

## Evidence and limitations

The kernel matches the packed/direct candidate tested in the local development
campaign. The returned H7168 sweep reported all 24 cases passing their respective
accuracy gates. At T8192, r4 packed overhead versus N1 was about 3.86 us for D512
and 0.99 us for D128, down from approximately 461/195 us in historical runs.
These are different-run measurements, not controlled same-input A/B claims.
The resulting example API and runner have since been reorganized; they require
fresh device validation. The source snapshot, CPU hand checks and native compiler
checks are not a substitute for executing this integrated example on an NPU.

Long-sequence performance is not uniformly ahead of the native wheel. In the
returned sweep, T8192 TileLang/native latencies were about 878.60/800.84 us for
single D512/r4 and 270.51/228.55 us for single D128/r4. Static split/tiling choices
and device-stage profiles need further work; no universal speedup is claimed.
The supplied CSVs do not establish the server's exact SoC, clock, or full software
identity, nor support MFU/BWU conclusions.
