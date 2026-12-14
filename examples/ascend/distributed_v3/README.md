# Ascend 950DT distributed V3

The experimental standalone mesh uses CANN 9.2.1 on dav-3510. A kernel can use both HCCL UB_MEM peer mappings and UB_CTP CommRW channels on a single registered HCCL arena. Each rank runs in the same process with its own ACL stream. The old Jetty and Get/Wait entry points stay available separately.

For the single-kernel EP2 example, see [JIT kernels with a borrowed UB_MEM mapping](#jit-kernels-with-a-borrowed-ub_mem-mapping).

## Run the mesh tests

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

[The test kernels](../../../testing/ascend/target/test_distributed_v3.py) exercise direct remote GM to UB on two blocks, ordinary deferred writes and a read, a native one-channel batch, a mixed-protocol round trip with write-with-notify, and four-rank BF16 all-peer writes plus signal reads. The real hardware cases are opt-in. The pytest cases exercise IR validation, export and manifest handling.

## Kernel and host contract

* Keep the local grid positional. Only an explicit `mesh=` selects a distributed mesh launch. `T.Kernel(B)` and `T.MixedKernel(B, sids=2)` keep their local bindings and ordinary compilation path.
* Use `T.Kernel(B, mesh=(P,)) as (rank, bx)` or `T.MixedKernel(B, mesh=(P,)) as (rank, bx, sid)`. A two-dimensional mesh prefixes `(row, col)` instead of `rank`. Independent UB_MEM pulls can partition work across both AIVs. CommRW requires one issuer per rank, so use `T.MixedKernel(1, sids=1, mesh=(P,))` with `T.Vector(1)`. Schedule AIC/AIV handoffs explicitly.
* Use `T.copy(T.remote(src, peer=p), ub)` for UB_MEM. It issues a direct MTE2 load. Use a compact, nonempty region with 32-byte aligned length and offsets. Insert the pipeline dependency before consuming or overwriting the UB tile. Multiple blocks can own disjoint tiles.
* Use `ch = T.channel(p, protocol="ub_ctp")` for CommRW. An optional `workspace` supplies an exclusive 512-byte uint8 UB buffer. The default allocates one. One AIV owns the submission queues, one lane per peer. No raw queue manipulation is required.
* `T.read` and `T.write` submit immediately by default. Use `commit=False` on up to eight contiguous ordinary operations, then `T.commit(ch)`. Only the last staged operation requests a CQE. Call `T.drain(ch)` to wait for published work. Keep each submission and drain in the same straight-line block. Check the generated plan with `kernel.dump_plan()`. It lists static sites before loop expansion.
* `b = T.comm_batch([ch], workspace=ws)` uses the native SDK batch handle. Stage reads and writes on `b[p]`, then `T.commit(b)` and `T.drain(b)`. One active batch supports up to four single-segment requests, reserving two 64-byte WQEBBs each. Ordinary and native batch submission in one kernel are currently rejected.
* `T.release(ch)` lowers to a drain before a separate `T.notify`. `T.write_notify` issues a committed data transfer with its own same-peer signal. `T.write_value` submits a uint64 scalar. Exact epochs start at one. Observe them with `T.poll` or sample with `T.read_signal`. Use `T.acquire` for exclusively owned whole cache lines before scalar consumption. A transport drain alone gives no permission to reuse a remote slot still in use by the receiver.
* Select protocols with `dist.init_mesh(devices, (2,), config=dist.InitConfig(protocols=("ub_mem","ub_ctp")))`. All peer links are acquired during initialization. Use `dist.alloc_window` for communication buffers, `dist.alloc_signal` for zeroed CTP slots and `dist.compile_kernel(func, ctx=ctx)` for compilation. Alternatively use `dist.compile_mesh(func, output=path)` and `dist.load_mesh(path)` for trusted AOT pairs. V3 manifests include the required protocols. Wait for each launch before the next one. Always finalize the mesh.
* Unsupported standalone mesh configurations include multiple CTP submitter blocks, SIMT communication, remote MTE3 stores, direct remote L1 reads, and cross-process V3 launches. The caller owns buffer lifetimes, dynamic bounds, signaling discipline and progress. The verifier checks submission structure and does not prove general race freedom.

## JIT kernels with a borrowed UB_MEM mapping

[ep2_decode.py](ep2_decode.py) is a second, independent example for 950DT. It schedules one mixed kernel with 32 blocks, one AIC and two AIVs per block. AIV0 supplies weights, AIC performs both MX GEMMs, and AIV1 dispatches, activates, quantizes, returns and combines rows. FC1 passes its accumulator to AIV1 through FIX. FC2 stores local GM tiles, then AIV1 returns completed experts while later experts are running. All device code is written in TileLang.

The two entry points have different ownership rules.

| | Standalone mesh | Caller-owned mapping |
| --- | --- | --- |
| Setup | `dist.init_mesh` registers the arena for the requested protocols | The framework owns and maps all GM arenas until the last remote consumer finishes |
| Remote view | `T.remote(region, peer=p)` | `T.remote(gm_bytes, peer=p, peer_offsets=offsets)` |
| UB_MEM data | MTE2 pull to UB | MTE2 pull and MTE3 push with explicit `T.copy` |
| Synchronization | CommRW uses commit/drain and window notifications | The kernel schedules pipeline events, local progress and exact signal epochs |
| Coverage | 9.2.1 mesh tests include a MEM pull followed by CTP write-with-notify | 9.3.0.P257 EP2 decode uses UB_MEM only |

The offset table is a compact one-dimensional UB array of 1 to 256 signed int64 byte displacements relative to the local GM base. Its self entry is zero. Keep the table live and stable. Both endpoints of a mapped copy are compact one-dimensional uint8 slices with equal, positive, static lengths. Use 32-byte aligned starts and sizes. Only `l2_cache_ctrl` is supported. Check dynamic indices, offsets, permissions and peer lifetimes in the caller. Use a separate, aligned 8-byte signal slot for publication.

### Ordering within a manually scheduled kernel

* Each producer calls `T.progress_add(counter, pipes=("S", "MTE3"), engine="scalar")` after its last write. The uint32 counter lives in local GM. For `engine="mte3"`, reserve an aligned pair of uint32 words with a zero neighbour, plus a dedicated 8-element int32 UB scratch buffer. Use one engine per counter. Never reset or wrap a live counter.
* One writer calls `T.publish(slot, epoch, pipes=("S", "MTE3"), covers=(payload,), scratch=tmp)` to send an exact epoch. Mapped publication uses a dedicated 4-element uint64 UB scratch buffer. Both scratch types require 32-byte alignment. A local uint64 publication uses no scratch. Start epochs at one. Join other writers before publication and prevent the next overwrite until the last reader has finished. The `covers` checks for a mapped publication include the peer, mapping and statically visible overlap. They cannot establish completion of other blocks or CTP channels.
* `T.acquire(data, consumer="mte2", after=(control, target))` waits and orders the next read. A local uint64 control must match the exact epoch. A local uint32 counter or tuple of shards must reach the threshold by sum. Use `consumer="scalar"` for scalar GM loads. An explicit `after` always rechecks the predicate. DMA completion and buffer reuse still require pipeline events.
* Use `T.atomic_load(c[i], memory_order="relaxed")` or `T.read_signal(f[i], scope="device")` to sample a control word. `T.wait_until(shards, threshold)` and `T.poll(f[i], epoch, scope="device")` only wait. None of these four operations acquires the payload. Omitting `scope` on a signal selects the existing window API.
* Reserve event 7 for the internal S→MTE2, S→MTE3 and MTE3→S handoffs. Include all producing pipes in `pipes` and explicitly join any other producer first. A device wait traps after 60 billion system cycles. Ensure progress independently of this timeout.

### Compile and check the example

With a dav-3510 Ascend build and the matching BiSheng environment, run from the repository root. The script compiles 16, 33 and 64 tokens and checks the generated code. It does not launch a kernel or require DeepInfer to compile.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_NPU_ARCH=dav-3510 python examples/ascend/distributed_v3/ep2_decode.py
python -m pytest -q testing/ascend/target/test_distributed_{mapped_ub_mem,progress}.py testing/ascend/target/test_ascend_packed_fp8.py
```

Execution requires the DeepInfer symmetric buffer layout from DeepGEMM-Ascend `fd5d22d`, transformed FP4 routed and FP8 shared weights, and precomputed Top-6 indices and weights. The example assumes H=5120, I=2304, 96 routed experts, one shared expert, capacity 64 per rank, BF16 output and no RMSNorm. Use distinct valid expert IDs per token, with -1 for a masked slot. Each expert has 128 rows. Both ranks must use the same token count and call order. Use one stream per rank and serialize workspace access.

Before the first call, verify that the last 256 bytes of the mapping are reserved exclusively for this protocol. Zero them on both ranks and synchronize both ranks before launching. The host adapter checks the allocation and input layout. It does not register memory or initialize peer slots. Recreate the workspace collectively before progress counters wrap. Delayed consumers and all-empty route stress still require separate validation.

## Small mesh MoE comparison

[mega_moe.py](mega_moe.py) and [moe_control.asc](moe_control.asc) implement one mixed launch per rank. Both use FP32, two ranks, 16 tokens per rank, four experts, Top-2, hidden and intermediate widths of 64, one AIC and one active AIV per rank. The host supplies the route map, inverse slots and weights. Each expert has space for all 32 tokens. Padded rows are computed and ignored during combine. Both ranks exchange full input shards and full padded expert results. The example measures a small fused schedule and includes neither routing computation nor production-scale sparse packing or quantization.

| Path | Dispatch | Return |
| --- | --- | --- |
| ub_mem | Direct peer pull into UB | Publish a local ready line, poll and pull the peer's results with MTE2 |
| ub_ctp | CommRW read into GM, drain, acquire, load into UB | CommRW write-with-notify, drain, poll and acquire |
| hybrid | Direct peer pull into UB | Same CTP return |

The operation sequence is dispatch, route gather, FC1, SwiGLU, FC2, exchange of expert results and weighted inverse gather. Each launch uses fresh flags. Both streams finish before the host resets them. The hand-written Ascend C control shares transport, GEMM microkernel, SIMD math helpers, ABI and host launcher with TileLang. This comparison measures the cost of expressing the schedule in TileLang. It does not establish parity with a separately tuned vendor MoE implementation.

Run the following from this directory with the same environment as the tests. Use a fresh output directory per invocation.

```bash
out=$(mktemp -d)
for path in ub_mem hybrid ub_ctp; do
    mkdir "$out/$path"
    msprof --output="$out/$path" --task-time=on \
        --application="python -u bench.py $path --devices 2 3 --warmup 10 --repeat 300"
    python summarize.py --repeat 300 "$out/$path"
done
```

[bench.py](bench.py) checks each implementation on three NumPy references, including expert counts of 0, 32, 32 and 0. It then runs ten warmups per implementation followed by 300 timed launches each, alternating which implementation runs first. [summarize.py](summarize.py) checks device task order, drops the three correctness runs and the warmups, then pairs the two MIX_AIC durations by launch. Host launch and wait time is printed separately and excludes flag reset.

### Observed 950DT results

The device metric is the longer of the two rank tasks on each launch, in microseconds. It includes waits for the other rank and can reflect skew from sequential host submission. Each cell contains p50 / p95.

| Protocol | TileLang | Hand-written Ascend C | TileLang p50 change |
| --- | ---: | ---: | ---: |
| UB_MEM | 28.420 / 33.992 | 28.482 / 33.362 | −0.22% |
| UB_CTP | 44.343 / 54.015 | 44.412 / 53.397 | −0.15% |
| Hybrid | 41.745 / 51.869 | 41.590 / 53.670 | +0.37% |

The largest absolute error across all three paths and both implementations was 4.18e-7 or less. The small timing differences between implementations are within the variation seen across runs. For these shapes UB_MEM had the lowest observed device median. Recheck larger widths, token counts, multiple queue owners and skewed traffic before selecting a protocol for a deployment.
