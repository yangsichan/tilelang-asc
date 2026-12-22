# Ascend 950DT distributed V3 examples

For inference integration, start with the two-worker example. Each process submits its own rank on the framework's current stream. The standalone examples run the same mesh ABI from one process and check both ranks with NumPy.

| Example | Communication | Computation |
| --- | --- | --- |
| [Two-worker peer add](framework_pull_add.py) | Framework-owned group and UB_MEM window | Reuse the peer add kernel with Torch inputs and outputs |
| [Peer add](ub_mem_add.py) | UB_MEM pull into UB | Four blocks each add a row of 64 FP32 values |
| [32 independent lanes](ub_ctp_lanes.py) | One UB_CTP channel per block to the other rank | Concurrent row exchange with per-row completion signals |
| [ReduceScatter](ub_ctp_reduce_scatter.py) | UB_CTP reads with one commit | Each rank adds two nonadjacent rows to its local rows |
| [Sharded linear layer](hybrid_gemm.py) | UB_MEM pull and UB_CTP write with notification | A vector core exchanges tiles while a cube core runs two GEMMs |
| [MC2 collectives](mc2_collectives.py) | Six group operations | [Fixed and variable layouts](#mc2-collective-tasks), repeated work and completion |
| [MegaMoE EP2 decode](ep2_decode.py) | Caller-owned UB_MEM mapping | [DeepInfer comparison](#compare-with-deepinfer) with routing, quantization, GEMMs and combine |
| [MegaMoE EP8 decode](ep8_megamoe.py) | One mixed UB_MEM kernel | [Compare against DeepGEMM-Ascend](#eight-rank-deepinfer-comparisons) using the native fixture |
| [DeepEP EP8](ep8_deepep.py) | 32 UB_CTP lanes per peer | [Compare expanded dispatch and combine](#eight-rank-deepinfer-comparisons) against DeepEP-Ascend |

## Bind an existing group and symmetric tensor

The [two-worker example](framework_pull_add.py) reuses the [standalone peer add](ub_mem_add.py). Each worker calls `ub_mem_add()` once and launches the resulting kernel twice on its current stream.

Use a dav-3510 build with `USE_ASCEND=ON` and `TILELANG_ASCEND_DISTRIBUTED_HOST=ON`, two connected NPUs, Torch NPU with HCCL, and the DeepGEMM-Ascend `SymmBuffer` API used by DeepInfer. Each worker needs a compatible CANN compiler for JIT compilation and the matching HCCL runtime for execution. If you use separate SDK installations, restore the runtime's library and kernel paths before creating the symmetric buffer.

From the repository root, select the two devices allocated to your job and run the example.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_NPU_ARCH=dav-3510
ex=examples/ascend/distributed_v3
ASCEND_RT_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc-per-node=2 \
    "$ex/framework_pull_add.py"
```

In an existing worker, keep its process group, device, stream and allocation. For a contiguous FP32 input `x[4, 64]` and a local FP32 output `y[4, 64]`, the integration is

```python
from examples.ascend.distributed_v3.ub_mem_add import ub_mem_add
from tilelang.ascend import distributed as dist

kernel = ub_mem_add()
# Each address points at the start of x as seen by this NPU.
ctx = dist.bind(group=group, mesh_shape=kernel.artifact.communication.mesh_shape)
window = dist.bind_window(ctx, x, peer_ptrs=peer_ptrs, owner=symm)

# Submit on this rank after both inputs become readable.
work = dist.launch(kernel, window, y, ctx=ctx)
result = y + 1
```

- Each peer address must already be accessible from this NPU. Exchanging process-local pointers does not create a mapping. For a subview, add its byte offset to every mapped allocation base. The entry at `group.rank()` must equal `x.data_ptr()`. Keep the allocation owner alive and the addresses stable. Rebind after moving storage.
- The current Torch NPU stream is resolved at each submission. A framework can provide `current_stream=callback` at bind time or pass `stream=stream` to an individual launch. Order dependencies between streams explicitly. There is no implicit group barrier.
- `dist.wait(work)` waits only for this rank's launch. The example uses framework barriers to establish input readiness and reader completion. Protect inputs from reuse until all remote readers finish. At teardown call `dist.finalize(ctx=ctx)` on the bound device. This leaves framework streams, groups and allocations intact.
- For UB_CTP, pass `commrw=dist.CommRW(arena=arena, peer_ptrs=bases, handles=handles)` to `bind`. The framework supplies an existing registered arena, per-rank CTP bases and exclusive device channel handles in group order, with zero for the local handle. Bind communication views at matching offsets in the arena. Use `dist.bind_window(ctx, data)` for data and `dist.bind_window(ctx, signal, signal=True)` for 64-byte aligned uint64 signal slots. Initialize the counters before first use. Binding does not clear them. In hybrid kernels supply the UB_MEM addresses for each remote view too. Finish outstanding CTP work before switching streams.
- The EP2 decode benchmark uses a separate JIT byte-offset mapping. The framework example demonstrates the typed mesh API without changing that benchmark.

## Run the standalone mesh examples

Use a dav-3510 TileLang build with `USE_ASCEND=ON` and `TILELANG_ASCEND_DISTRIBUTED_HOST=ON`. Source the matching CANN 9.2.1 environment. Run from the repository root. Without device IDs, the scripts compile device binaries and print the communication plan without initializing a mesh.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_NPU_ARCH=dav-3510
ex=examples/ascend/distributed_v3
python "$ex/ub_mem_add.py"
python "$ex/ub_ctp_reduce_scatter.py"
python "$ex/ub_ctp_lanes.py"
python "$ex/hybrid_gemm.py"
```

For a hardware check, select two idle, mutually connected NPUs. This example assigns device 2 to rank 0 and device 3 to rank 1. A single Python process manages both ranks. The [shared driver](_mesh_example.py) enables the protocols requested by the compiled kernel and finalizes the mesh after each check.

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for case in ub_mem_add ub_ctp_reduce_scatter ub_ctp_lanes hybrid_gemm; do
    python "$ex/$case.py" --devices 2 3
done
```

### Compile once with the lazy JIT

Each standalone example defines an outer `@tilelang.jit(target="ascend", execution_backend="distributed")` function that returns an inner `@T.prim_func`. Calling the outer function returns a `JITKernel`. The [shared driver](_mesh_example.py) reads the kernel's communication requirements before it creates the mesh.

```python
from examples.ascend.distributed_v3.hybrid_gemm import check, hybrid_gemm
from tilelang.ascend import distributed as dist

kernel = hybrid_gemm()
source = kernel.artifact.communication
config = dist.InitConfig(protocols=source.protocols, lanes=source.lanes)
ctx = dist.init_mesh((2, 3), source.mesh_shape, config=config)
try:
    check(ctx, kernel)  # Allocate buffers, launch with ctx, and compare with NumPy.
finally:
    dist.finalize(ctx=ctx)
```

With caching enabled, `@tilelang.jit` and `tilelang.compile` can reuse the same unbound `JITKernel` within a process. A new process sharing `TILELANG_CACHE_DIR` still lowers the kernel to recover its communication plan. On an AIBIN cache hit it skips Bisheng compilation and linking. Each launch uses the communication resources supplied by the caller.

To inspect the `PrimFunc` without compiling a device image, call `hybrid_gemm.get_tir()`.

You can reuse the kernel with another compatible mesh or a bound rank. Match the compiled mesh shape, protocols and lane requirements. Pass buffers from the new context in DSL order, including outputs.

### Choose the number of UB_CTP lanes

In [the row exchange](ub_ctp_lanes.py), `peer` selects a destination and `lane=bx` selects the issuing block's queue. Each of the 32 blocks writes one row and signals its own 64-byte slot. A drain covers only that block's lane to the selected peer. Protect the entire destination until all readers have finished.

```python
from examples.ascend.distributed_v3.ub_ctp_lanes import check, ub_ctp_lanes
from tilelang.ascend import distributed as dist

kernel = ub_ctp_lanes()
source = kernel.artifact.communication
assert source.lanes == 32
config = dist.InitConfig(protocols=source.protocols, lanes=source.lanes)
ctx = dist.init_mesh((0, 1), source.mesh_shape, config=config)
try:
    check(ctx, kernel)
finally:
    dist.finalize(ctx=ctx)
```

- Use `T.channel(peer, protocol="ub_ctp", lane=bx)` in each communicating block. The compiler checks that the lane equals the block index. A guard such as `if bx < 8:` needs only eight lanes for 32 blocks. If only block 0 issues requests, guard the whole sequence with `if bx == 0:` and keep the default lane.
- In a framework, use `dist.CommRW(..., handles=rows)` with one row per lane. Each row has one handle per group rank and a zero at the local rank. For rank 0 in a two-rank group the rows are `((0, h0), (0, h1), ...)`. The original flat handle list works for a single lane. Peer bases remain one-dimensional.
- A context with L lanes on P ranks requires L × (P − 1) independent channels per rank. At bind time the adapter checks for duplicate handles and underlying SQ/CQ addresses. Multi-lane mode requires CANN's `hcomm_res_entity_defs.h` and sufficient queue capacity. Rebuild both TileLang and the distributed Host adapter after updating the SDK.

### Follow one tile through the kernel

1. **Peer add.** Both ranks start with a different `X[4, 64]`. Block `i` loads row `i` from each rank. Both loads use MTE2, the memory transfer engine that reads into the on-chip unified buffer (UB). The `MTE2_V` event lets the SIMD addition consume the rows. The `V_MTE3` event lets the writeback engine store the result. Both ranks finish with the same four sums.
2. **ReduceScatter.** Each rank needs only half the sums. Rank 0 owns rows 0 and 2, rank 1 owns rows 1 and 3. A single block stages the two remote reads with `commit=False`, then issues them together with `T.commit(ch)`. The local destination `Inbox` is a registered window in global memory (GM). After `T.drain(ch)`, the block copies it into UB and adds its own rows. Each rank returns a `[2, 64]` tensor.
3. **Sharded linear layer.** Rank `r` starts with `X_r[32, 64]` and one weight shard `W_r[64, 64]`. Its vector core (AIV) pulls the other input while its cube core (AIC) computes the local product. Cross-core flag 2 tells the AIC it can read `PeerX`. Flag 3 tells the AIV it can send the second GEMM result back. Each rank gets two vertically stacked tiles, `X_r @ W_0.T` followed by `X_r @ W_1.T`. Each writer owns a different 32-row slice.

In the third example, `T.drain(ch)` completes the outgoing write. `T.wait_until(Ready[0], 1, cond="eq", scope="window")` waits for the incoming tile. The check uses a fresh zeroed signal for one launch. To reuse the buffers, agree on a new epoch and ensure all readers have finished with the old tile.

## MC2 collective tasks

[mc2_collectives.py](mc2_collectives.py) defines six independent kernels for two ranks. Each uses one AIV. The command line and `run()` share one lazy JIT entry per engine. The command line compiles kernels without creating a communication group or launching them. Run from the repository root with the matching CANN SDK. A positional case name selects one kernel. By default, the script compiles all cases supported by the selected engine.

```bash
ex=examples/ascend/distributed_v3
python "$ex/mc2_collectives.py" --engine ccu
python "$ex/mc2_collectives.py" --engine aicpu_ts
python "$ex/mc2_collectives.py" all_gather --engine ccu
```

Every task has three steps. Prepare a work handle, call `T.mc2_commit(work)` to submit a round, then call `T.mc2_wait(work)` before consuming that round's result. With `repeat=2`, the same handle needs two commits and two waits. Keep the calls in a straight-line schedule and use the same collective order on both ranks.

| Case | FP32 input per rank | Result per rank |
| --- | --- | --- |
| `all_gather` | Two rounds of 64 elements | `[2, 2, 64]` ordered by source rank, round, element |
| `all_reduce` | `[64]` | Each rank gets the same elementwise sum |
| `reduce_scatter` | `[2, 64]` | Rank `r` gets row `r` of the sum |
| `all_to_all` | `[2, 64]` indexed by destination | `[2, 64]` indexed by source |
| `all_to_all_varlen` | `[128]` and four tables | `[128]` with segment locations specified by the receive tables |
| `all_to_all_v_write` | `[2, 64]` and two tables | Two 256-byte slots in the group's receive window, CCU only |

**Variable exchange.** Each table has two contiguous `uint64` entries, indexed by peer. Counts and displacements are in elements. This example exchanges 96 elements with the peer and keeps 32 locally. Each send count must match the corresponding receive count.

| Rank | Send counts | Send displacements | Receive counts | Receive displacements |
| --- | --- | --- | --- | --- |
| 0 | `[32, 96]` | `[0, 32]` | `[32, 96]` | `[0, 32]` |
| 1 | `[96, 32]` | `[0, 96]` | `[96, 32]` | `[0, 96]` |

**Window write.** All sizes and offsets are in bytes. Set `send_offsets=[0, 256]` and `send_sizes=[256, 256]` on both ranks. The self transfer uses `local_data_size=256`. The framework must reserve at least 512 writable bytes per rank. Sender 0 writes at offset 0 and sender 1 at 256. The AI CPU engine in CANN 9.2.1 cannot run this case.

### Launch from a framework

Call `run` once on each rank with a bound group and local contiguous NPU tensors in the kernel's argument order. The helper initializes a context, compiles the chosen kernel, waits for the host launch and finalizes the context. The following check assumes the framework has selected the local NPU and supplied `group` with the [binding below](#framework-binding).

```python
import torch
from examples.ascend.distributed_v3 import mc2_collectives as mc2

x = torch.full((64,), group.rank() + 1, device="npu", dtype=torch.float32)
y = torch.empty_like(x)
mc2.run(group, "all_reduce", x, y, engine="ccu")
torch.testing.assert_close(y, torch.full_like(y, 3.0))
```

To compile before binding a group, select the engine in `pass_configs`. Use the same engine and the compiled group size at launch. The following code reuses `x`, `y` and `group` from above.

```python
import tilelang
from tilelang.ascend import distributed as dist
from examples.ascend.distributed_v3 import mc2_collectives as mc2

@tilelang.jit(target="ascend", execution_backend="distributed", pass_configs={"tl.ascend.mc2_engine": "ccu"})
def all_reduce():
    return mc2.all_reduce

kernel = all_reduce()
ctx = dist.init(mc2=dist.Mc2Config(engine="ccu", group=group))
try:
    dist.wait(dist.launch(kernel, x, y, ctx=ctx))
finally:
    dist.finalize(ctx=ctx)
```

### Framework binding

JIT compilation requires the matching SDK. Launch requires a framework adapter. A bare HCCL handle or unmodified process group does not provide the context, tiling and engine service. The [host test](../../../testing/python/runtime/test_ascend_distributed_mc2.py) illustrates this boundary with a mock.

* The group supplies `rank()`, `size()` and `bind_tilelang_mc2(engine=...)`. The latter returns a session with a local NPU `device` index. The engine is `ccu` or `aicpu_ts`.
* `session.validate(artifact)` checks collective, engine and layout support. `artifact.plan` lists preparations in order. The device source is in `artifact.source`.
* `session.launch(artifact, binary, ordered_tensors, sequence=...)` verifies agreement across ranks including dynamic counts, binds any receive window, prepares tiling and workspace, and enqueues the AIBIN on the framework stream. Append a GM pointer to the [launch record](../../../src/tl_templates/ascend/distributed_mc2.h) after the device-ordered tensor pointers. The record contains the context, a pointer to one `Mc2InitTiling` followed by one `Mc2CcTiling` per preparation, and up to 16 GM addresses in device order.
* Retain all adapter-owned resources through the returned request's `wait()`. `dist.finalize` waits for outstanding launches and calls `session.close()`. The framework retains ownership of the group and tensors.

## MegaMoE EP2 with a borrowed UB_MEM mapping

[ep2_decode.py](ep2_decode.py) schedules one mixed kernel with 32 blocks, one AIC and two AIVs per block. AIV0 supplies weights, AIC performs both MX GEMMs, and AIV1 dispatches, activates, quantizes, returns and combines rows. FC1 passes its accumulator to AIV1 through FIX. FC2 stores local GM tiles, then AIV1 returns completed experts while later experts are running. All device code is written in TileLang.

DeepInfer owns the symmetric mapping for this example. The [standalone mesh tests](#run-the-mesh-tests) use a separate allocation model.

| | Standalone mesh | Caller-owned mapping |
| --- | --- | --- |
| Setup | `dist.init_mesh` registers the arena for the requested protocols | The framework owns and maps all GM arenas until the last remote consumer finishes |
| Remote view | `T.remote(region, peer=p)` | `T.remote(gm_bytes, peer=p, peer_offsets=offsets)` |
| UB_MEM data | MTE2 pull to UB | MTE2 pull and MTE3 push with explicit `T.copy` |
| Synchronization | CommRW uses commit/drain and window notifications | The kernel schedules pipeline events, local progress and exact signal epochs |
| Coverage | 9.2.1 mesh tests include a MEM pull followed by CTP write-with-notify | 9.3.0.P257 EP2 decode uses UB_MEM only |

The offset table is a compact one-dimensional UB array of 1 to 256 signed int64 byte displacements relative to the local GM base. Its self entry is zero. Keep the table live and stable. Both endpoints of a mapped copy are compact one-dimensional uint8 slices with equal, positive, static lengths. Use 32-byte aligned starts and sizes. Only `l2_cache_ctrl` is supported. Check dynamic indices, offsets, permissions and peer lifetimes in the caller. Use a separate, aligned 8-byte signal slot for publication.

### Ordering within a manually scheduled kernel

* A producer publishes a positive contribution to a local uint32 counter with `T.atomic_add(counter[i], 1, memory_order="release")`. Hand MTE3 results to the scalar pipe with an MTE3→S event first. For `annotations={"engine": "mte3"}` use a preceding MTE3 barrier, an aligned pair of counters with a zero neighbour and one engine per counter. The compiler provides scratch space. Prevent overflow and reset only after readers finish.
* One writer publishes a nonzero uint64 epoch with `T.atomic_store(slot, epoch, memory_order="release")`. Use a naturally aligned local GM word or a writable, aligned 8-byte mapped slice. Mapped publication requires a mapping that supports scalar 64-bit atomic exchange. A DMA of eight bytes alone cannot provide this guarantee. The publisher must join other producers, keep payload and signal disjoint and prevent overwrites until readers finish.
* `T.wait_until(count[i], target)` waits for one counter to reach the threshold. `T.wait_until(flag[i], epoch, cond="eq")` waits for an exact epoch. Both order subsequent scalar and MTE2 reads on this core. `T.atomic_load(word, "relaxed")` only samples. An unrelated consumer must wait independently or receive a cross-core event.
* Reserve event 7 for the compiler's S→MTE2, S→MTE3 and MTE3→S handoffs. A device wait traps after 60 billion system cycles. The algorithm must guarantee progress.

### Compile and check the example

With a dav-3510 Ascend build and the matching BiSheng environment, run from the repository root. The script compiles 16, 33 and 64 tokens and checks the generated code. It does not launch a kernel or require DeepInfer to compile.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_NPU_ARCH=dav-3510 python examples/ascend/distributed_v3/ep2_decode.py
python -m pytest -q testing/ascend/target/test_distributed_{mapped_ub_mem,progress}.py testing/ascend/target/test_ascend_packed_fp8.py
```

### Compare with DeepInfer

Execution requires the DeepInfer symmetric buffer layout from DeepGEMM-Ascend `fd5d22d`, transformed FP4 routed and FP8 shared weights, and precomputed Top-6 indices and weights. The example assumes H=5120, I=2304, 96 routed experts, one shared expert, capacity 64 per rank, BF16 output and no RMSNorm. Use distinct valid expert IDs per token, with -1 for a masked slot. Each expert has 128 rows. Both ranks must use the same token count and call order. Use one stream per rank and serialize workspace access.

Before the first call, verify that the last 256 bytes of the mapping are reserved exclusively for this protocol. Zero them on both ranks and synchronize both ranks before launching. The host adapter checks the allocation and input layout. It does not register memory or initialize peer slots. Recreate the workspace collectively before progress counters wrap. Delayed consumers and all-empty route stress still require separate validation.

In the DeepInfer harness, use `MegaMoECase.run_fused(..., low_latency=True)` as the baseline and `ep2_decode.fp8_fp4_mega_moe(..., low_latency=True)` for TileLang. Use the same inputs, routes, transformed weights and activation clamp for each pair. Keep separate output tensors and zero-initialized expert counters. Before timing, compare the BF16 outputs and all 48 local expert counts on both ranks.

## Eight-rank DeepInfer comparisons

The two drivers use one process per device and the first 64-token decode shape in the [DeepGEMM-Ascend fixture](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/tests/test_mega_moe.py). Each rank owns 48 of the 384 routed experts. A token has six distinct routes. Both drivers use the fixture's uniform gate, MXFP8 data of shape `[64, 5120]`, packed INT16 scales of shape `[64, 80]`, INT64 indices and FP32 routing weights of shape `[64, 6]`. Both produce BF16 outputs of shape `[64, 5120]`.

* **MegaMoE** uses a single 32-block mixed kernel, two vector subblocks per block and the original framework's UB_MEM mappings. The [shared decode implementation](ep2_decode.py) includes MXFP4 routed weights, one MXFP8 shared expert, intermediate size 2304, SwiGLU with clamp 7, and FP32 accumulation. The driver calls `MegaMoECase.run_fused(low_latency=True)` on the same inputs and transformed weights. It checks the route histogram before launching. Each expert has 128 rows, so a more skewed input can exceed this example's capacity. Use the pinned 250 MiB symmetric layout with the last 1024 bytes reserved and initially zero. Both calls use fixed allocations. TileLang binds the weight views and scratch space once. Every invocation consumes the live inputs, updates progress and computes both expert layers. The sample checks consecutive epochs and poisons the return slots before running TileLang.
* **DeepEP** uses [32 blocks](ep8_transport.py) to exchange packed tokens, then [builds the expert layout and reduces results](ep8_routes.py). Dispatch broadcasts the local packet and expands matching routes on the receiver. It reserves 15,360 rows with 256-row expert alignment and column-major scales. Only valid rows are defined. Compare them by source token and top-k index because row order within an expert can vary. Combine uses the original DeepEP test's already-weighted synthetic expert rows and a BF16 shared-expert bias. It adds rows on the expert rank, returns one BF16 partial per source token and rank, and reduces in last-slot order. The dense return exchange includes unused slots. Only valid partials are read. There is no expert GEMM in these two measurements.

### Scheduling the eight-rank examples

* MegaMoE stages the shared input while remote ranks announce readiness. The Cube starts the shared expert before routed rows are ready. Each weight producer cycles through three packed 32 KiB tiles and three expanded 32 KiB half-panels in 192 KiB of UB. The two halves land at L1 columns 0 and 128. The final sum reads the shared result directly from local memory.
* DeepEP uses four blocks per peer. The four blocks for the local rank copy their own slices through UB. The other 28 blocks each write one contiguous stripe to one peer, notify that stripe, drain their lane and wait for the matching incoming stripe. Dispatch packs four live input planes on device. The pack and local reduction kernels each write their exchange epoch.
* Each exchange owns two receive buffers with separate completion signals. All ranks must invoke the same operations in order on a single stream per rank. Finish consuming round n before issuing round n+1. Receipt of every n+1 packet then proves that every peer has consumed n, so n+2 can safely overwrite its slot. A separate ready exchange is unnecessary under these conditions.
* The DeepEP check changes payloads, routes and weights after timing and compares three additional rounds, including reuse of a receive slot.

### Run on a single eight-device host

Build TileLang and the Ascend distributed host adapter. Each DeepEP worker calls `compile_exchanges()` during setup, before timing dispatch and combine. To check compilation separately, run the following optional command from the repository root with CANN 9.2.1. It prints both communication plans without starting an eight-rank group.

```bash
ex=examples/ascend/distributed_v3
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_NPU_ARCH=dav-3510 python "$ex/ep8_transport.py"
```

For execution use the Torch NPU environment for [DeepInfer 68f0edb](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df), including its DeepGEMM-Ascend `fd5d22d`, DeepEP-Ascend `f5ea304`, TileLang and the matching CANN compiler. Point `DG` to the vendor DeepGEMM-Ascend source tree. Both native libraries must support the host's actual network topology. A single-layer 950DT may need host-side link selection through the HCCL rank graph. The scripts use the native Python interfaces and do not patch vendor packages.

```bash
export PYTHONPATH="$PWD:$DG/tests${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=32 HCCL_OP_EXPANSION_MODE=AIV
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ASCEND_NPU_ARCH=dav-3510
ex=examples/ascend/distributed_v3
for op in megamoe deepep; do
    python -m torch.distributed.run --standalone --nproc-per-node=8 "$ex/ep8_$op.py" \
        --warmup 8 --samples 32 --repeat 16 --output ep8_results
done
```

DeepEP runs with `do_expand=True`, `do_cpu_sync=False`, deferred epilogues, and a flexible page size. The TileLang driver borrows a dedicated HCCL group, its communication buffer and 224 exclusive channels per rank. The tensor view uses Torch NPU's private storage API. The communication group must remain alive and exclusive to this transport until finalization. The world group handles measurement barriers separately.

The [paired driver](ep8_bench.py) alternates the order of the two implementations, records NPU events on each rank's stream and divides the elapsed time by the batch repeat count. It takes the maximum across ranks for each sample before computing p50 and p95. Event windows include gaps in submission, packing and all kernels in the measured call. Inputs, synthetic expert results, JIT compilation, group initialization and verification are outside the window. The JSON field `ratio` is TileLang p50 divided by DeepInfer p50. Its reciprocal `relative_performance` gives throughput at equal work. Use `--samples 0` for correctness checks only.

## Run the mesh tests

Use the environment above for the offline tests. The four-rank device case also needs `ml_dtypes`. Select idle, mutually connected devices before running the hardware commands.

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q testing/ascend/target/test_distributed_{v3,v3_examples,mc2}.py
python -m pytest -q testing/python/runtime/test_ascend_distributed_{rank_host,mesh_host,mc2}.py

# Optional hardware checks
for case in pull exchange batch hybrid; do
    python testing/ascend/target/test_distributed_v3.py "$case" 2 3
done
HCCL_BUFFSIZE=32 python testing/ascend/target/test_distributed_v3.py peers 2 3 5 7
```

[The test kernels](../../../testing/ascend/target/test_distributed_v3.py) exercise direct remote GM to UB on two blocks, ordinary deferred writes and a read, a group of reads and writes sharing one commit, a mixed-protocol round trip with write-with-notify, and four-rank BF16 all-peer writes plus signal reads. The real hardware cases are opt-in. The pytest cases check IR validation, generated source, communication plans and Host resource binding.

## Kernel and host contract

* Keep the local grid positional. Only an explicit `mesh=` selects a distributed mesh launch. `T.Kernel(B)` and `T.MixedKernel(B, sids=2)` keep their local bindings and ordinary compilation path.
* Use `T.Kernel(B, mesh=(P,)) as (rank, bx)` or `T.MixedKernel(B, mesh=(P,)) as (rank, bx, sid)`. A two-dimensional mesh prefixes `(row, col)` instead of `rank`. Independent UB_MEM pulls can partition work across both AIVs. CommRW allows one issuer per block, so use `T.MixedKernel(B, sids=1, mesh=(P,))` with `T.Vector(1)` and `lane=bx`. Schedule AIC/AIV handoffs explicitly.
* Use `T.copy(T.remote(src, peer=p), ub)` for UB_MEM. It issues a direct MTE2 load. Use a compact, nonempty region with 32-byte aligned length and offsets. Insert the pipeline dependency before consuming or overwriting the UB tile. Multiple blocks can own disjoint tiles.
* Use `ch = T.channel(p, protocol="ub_ctp")` for CommRW. An optional `workspace` supplies an exclusive 512-byte uint8 UB buffer. The default allocates one. Each communicating AIV owns its lane to each peer. No raw queue manipulation is required.
* `T.read` and `T.write` submit immediately by default. Use `commit=False` on up to eight contiguous ordinary operations, then `T.commit(ch)`. Only the last staged operation requests a CQE. Call `T.drain(ch)` to wait for published work. Keep each submission and drain in the same straight-line block. Check the generated plan with `kernel.artifact.communication.plan`. It lists static sites before loop expansion.
* Use `T.write(ch, value, T.remote(Control[i], peer=p))` for a scalar and `T.write(ch, X[:], T.remote(Y[:], peer=p), notify=(T.remote(Ready[i], peer=p), epoch))` for a region with a same-peer notification. Both submit immediately. The notification orders only that region. To cover several writes, drain them first, write the epoch separately and drain again.
* For standalone runs, use `dist.alloc_window(shape, "uint64", ctx=ctx)` for ordinary control values and `dist.alloc_window(shape, ctx=ctx, signal=True)` for zero-initialized uint64 signal slots. Publish only nonzero epochs. Sample an epoch with `T.atomic_load(Ready[i], "relaxed", scope="window")`. Use `T.wait_until(Ready[i], epoch, cond="eq", scope="window")` before consuming the associated payload. A reader of `T.read` results needs only `T.drain(ch)`. Protect the remote slot until the receiver has finished using it.
* For standalone runs, read `source = kernel.artifact.communication` and use `source.mesh_shape`, `source.protocols` and `source.lanes` for [mesh setup](#compile-once-with-the-lazy-jit). The runtime acquires peer links during initialization. Signal windows require UB_CTP. Wait for each launch before the next one. Always finalize the mesh.
* Unsupported standalone mesh configurations include concurrent CTP issuers sharing a lane, SIMT communication, remote MTE3 stores and direct remote L1 reads. For multiple processes use [rank-local binding](#bind-an-existing-group-and-symmetric-tensor). The caller owns buffer lifetimes, dynamic bounds, signaling discipline and progress. The verifier checks submission structure and does not prove general race freedom.
