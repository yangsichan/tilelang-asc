# Ascend 950DT distributed V3 · MegaMoE EP2 decode

[ep2_decode.py](ep2_decode.py) implements the TileLang side of the [DeepInfer comparison](#compare-with-deepinfer). Run the file directly for an [offline compilation check](#compile-and-check-the-example). Running the comparison on two NPUs requires an external DeepInfer installation and its test harness.

## JIT kernels with a borrowed UB_MEM mapping

The TileLang implementation schedules one mixed kernel with 32 blocks, one AIC and two AIVs per block. AIV0 supplies weights, AIC performs both MX GEMMs, and AIV1 dispatches, activates, quantizes, returns and combines rows. FC1 passes its accumulator to AIV1 through FIX. FC2 stores local GM tiles, then AIV1 returns completed experts while later experts are running. All device code is written in TileLang.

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

## Run the mesh tests

The separate standalone mesh tests use CANN 9.2.1 on dav-3510. Each rank runs in the same process with its own ACL stream. A kernel can use HCCL UB_MEM peer mappings and UB_CTP CommRW channels on a single registered HCCL arena.

Source the CANN environment, use a TileLang build with `USE_ASCEND=ON` and `TILELANG_ASCEND_DISTRIBUTED_HOST=ON`, and put the source root on `PYTHONPATH`. The four-rank case also needs `ml_dtypes`. Select idle, mutually connected devices and launch one Python process from the repository root.

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q testing/ascend/target/test_distributed_v3.py
for case in pull exchange batch hybrid; do
    python testing/ascend/target/test_distributed_v3.py "$case" 2 3
done
HCCL_BUFFSIZE=32 python testing/ascend/target/test_distributed_v3.py peers 2 3 5 7
```

[The test kernels](../../../testing/ascend/target/test_distributed_v3.py) exercise direct remote GM to UB on two blocks, ordinary deferred writes and a read, a group of reads and writes sharing one commit, a mixed-protocol round trip with write-with-notify, and four-rank BF16 all-peer writes plus signal reads. The real hardware cases are opt-in. The pytest cases exercise IR validation, export and manifest handling.

## Kernel and host contract

* Keep the local grid positional. Only an explicit `mesh=` selects a distributed mesh launch. `T.Kernel(B)` and `T.MixedKernel(B, sids=2)` keep their local bindings and ordinary compilation path.
* Use `T.Kernel(B, mesh=(P,)) as (rank, bx)` or `T.MixedKernel(B, mesh=(P,)) as (rank, bx, sid)`. A two-dimensional mesh prefixes `(row, col)` instead of `rank`. Independent UB_MEM pulls can partition work across both AIVs. CommRW requires one issuer per rank, so use `T.MixedKernel(1, sids=1, mesh=(P,))` with `T.Vector(1)`. Schedule AIC/AIV handoffs explicitly.
* Use `T.copy(T.remote(src, peer=p), ub)` for UB_MEM. It issues a direct MTE2 load. Use a compact, nonempty region with 32-byte aligned length and offsets. Insert the pipeline dependency before consuming or overwriting the UB tile. Multiple blocks can own disjoint tiles.
* Use `ch = T.channel(p, protocol="ub_ctp")` for CommRW. An optional `workspace` supplies an exclusive 512-byte uint8 UB buffer. The default allocates one. One AIV owns the submission queues, one lane per peer. No raw queue manipulation is required.
* `T.read` and `T.write` submit immediately by default. Use `commit=False` on up to eight contiguous ordinary operations, then `T.commit(ch)`. Only the last staged operation requests a CQE. Call `T.drain(ch)` to wait for published work. Keep each submission and drain in the same straight-line block. Check the generated plan with `kernel.dump_plan()`. It lists static sites before loop expansion.
* Use `T.write(ch, value, T.remote(Control[i], peer=p))` for a scalar and `T.write(ch, X[:], T.remote(Y[:], peer=p), notify=(T.remote(Ready[i], peer=p), epoch))` for a region with a same-peer notification. Both submit immediately. The notification orders only that region. To cover several writes, drain them first, write the epoch separately and drain again.
* Allocate independent uint64 values with `dist.alloc_window` and nonzero epochs with `dist.alloc_signal`. Sample an epoch with `T.atomic_load(Ready[i], "relaxed", scope="window")`. Use `T.wait_until(Ready[i], epoch, cond="eq", scope="window")` before consuming the associated payload. A reader of `T.read` results needs only `T.drain(ch)`. Protect the remote slot until the receiver has finished using it.
* Select protocols with `dist.init_mesh(devices, (2,), config=dist.InitConfig(protocols=("ub_mem","ub_ctp")))`. All peer links are acquired during initialization. Use `dist.alloc_window` for communication buffers, `dist.alloc_signal` for zeroed CTP slots and `dist.compile_kernel(func, ctx=ctx)` for compilation. Alternatively use `dist.compile_mesh(func, output=path)` and `dist.load_mesh(path)` for trusted AOT pairs. V3 manifests include the required protocols. Wait for each launch before the next one. Always finalize the mesh.
* Unsupported standalone mesh configurations include multiple CTP submitter blocks, SIMT communication, remote MTE3 stores, direct remote L1 reads, and cross-process V3 launches. The caller owns buffer lifetimes, dynamic bounds, signaling discipline and progress. The verifier checks submission structure and does not prove general race freedom.

## MC2 collective tasks

Use a separate kernel with an explicit mesh and one AIV per rank. The [compiler examples](../../../testing/ascend/target/test_distributed_mc2.py) show all six operations. A single preparation with `repeat=K` needs K commits and K waits on that handle. Use a straight-line schedule, with each wait following a matching commit. Fixed-size buffers use rank-major, then repeat-major order. The variable exchange uses uint64 counts and displacements in elements. Only the CCU window write takes byte offsets and sizes and runs once.

```python
@T.prim_func
def gather(x: T.Tensor((64,), "float32"), y: T.Tensor((128,), "float32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        work = T.mc2_all_gather(x, y)
        T.mc2_commit(work)
        T.mc2_wait(work)

ctx = dist.init(mc2=dist.Mc2Config(engine="ccu", group=group))
try:
    kernel = dist.compile_kernel(gather, ctx=ctx)
    dist.wait(dist.launch(kernel, x, y, ctx=ctx))
finally:
    dist.finalize(ctx=ctx)
```

### Framework binding

Offline export and device compilation require only the matching SDK. Launch requires a framework adapter. A bare HCCL handle or unmodified process group does not provide the context, tiling and engine service. The [host test](../../../testing/python/runtime/test_ascend_distributed_mc2.py) illustrates this boundary with a mock.

* The group supplies `rank()`, `size()` and `bind_tilelang_mc2(engine=...)`. The latter returns a session with a local NPU `device` index. The engine is `ccu` or `aicpu_ts`.
* `session.validate(artifact)` checks collective, engine and layout support. `artifact.plan` lists preparations in order. The device source is in `artifact.source`.
* `session.launch(artifact, binary, ordered_tensors, sequence=...)` verifies agreement across ranks including dynamic counts, binds any receive window, prepares tiling and workspace, and enqueues the AIBIN on the framework stream. Append a GM pointer to the [launch record](../../../src/tl_templates/ascend/distributed_mc2.h) after the device-ordered tensor pointers. The record contains the context, a pointer to one `Mc2InitTiling` followed by one `Mc2CcTiling` per preparation, and up to 16 GM addresses in device order.
* Retain all adapter-owned resources through the returned request's `wait()`. `dist.finalize` waits for outstanding launches and calls `session.close()`. The framework retains ownership of the group and tensors.

### Migration from V2

Legacy Jetty programs can import `from tilelang.ascend.language import legacy as T`. V3 uses `from tilelang.ascend import language as T` and requires an explicit `protocol="ub_ctp"` on each channel. Recompile previous CommRW images to generate the updated signal metadata.
