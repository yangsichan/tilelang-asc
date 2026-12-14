# Ascend 950DT distributed V3

This experimental standalone mesh uses CANN 9.2.1 on dav-3510. A kernel can use both HCCL UB_MEM peer mappings and UB_CTP CommRW channels on a single registered HCCL arena. Each rank runs in the same process with its own ACL stream. The old Jetty and Get/Wait entry points stay available separately.

## Run the tests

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

* Declare a static mesh with `T.Kernel(mesh=(2,), blocks=1)`. A mixed kernel uses `mixed=True`, `T.Cube()` and one active `T.Vector(1)`. Schedule AIC/AIV handoffs explicitly.
* Use `T.copy(T.remote(src, peer=p), ub)` for UB_MEM. It issues a direct MTE2 load. Use a compact, nonempty region with 32-byte aligned length and offsets. Insert the pipeline dependency before consuming or overwriting the UB tile. Multiple blocks can own disjoint tiles.
* Use `ch = T.channel(p, protocol="ub_ctp")` for CommRW. An optional `workspace` supplies an exclusive 512-byte uint8 UB buffer. The default allocates one. One AIV owns the submission queues, one lane per peer. No raw queue manipulation is required.
* `T.read` and `T.write` submit immediately by default. Use `commit=False` on up to eight contiguous ordinary operations, then `T.commit(ch)`. Only the last staged operation requests a CQE. Call `T.drain(ch)` to wait for published work. Keep each submission and drain in the same straight-line block. Check the generated plan with `kernel.dump_plan()`. It lists static sites before loop expansion.
* `b = T.comm_batch([ch], workspace=ws)` uses the native SDK batch handle. Stage reads and writes on `b[p]`, then `T.commit(b)` and `T.drain(b)`. One active batch supports up to four single-segment requests, reserving two 64-byte WQEBBs each. Ordinary and native batch submission in one kernel are currently rejected.
* `T.release(ch)` lowers to a drain before a separate `T.notify`. `T.write_notify` issues a committed data transfer with its own same-peer signal. `T.write_value` submits a uint64 scalar. Exact epochs start at one. Observe them with `T.poll` or sample with `T.read_signal`. Use `T.acquire` for exclusively owned whole cache lines before scalar consumption. A transport drain alone gives no permission to reuse a remote slot still in use by the receiver.
* Select protocols with `dist.init_mesh(devices, (2,), config=dist.InitConfig(protocols=("ub_mem","ub_ctp")))`. All peer links are acquired during initialization. Use `dist.alloc_window` for communication buffers, `dist.alloc_signal` for zeroed CTP slots and `dist.compile_kernel(func, ctx=ctx)` for compilation. Alternatively use `dist.compile_mesh(func, output=path)` and `dist.load_mesh(path)` for trusted AOT pairs. V3 manifests include the required protocols. Wait for each launch before the next one. Always finalize the mesh.
* Unsupported configurations include multiple CTP submitter blocks, SIMT communication, remote MTE3 stores, direct remote L1 reads, and cross-process V3 launches. The caller owns buffer lifetimes, dynamic bounds, signaling discipline and progress. The verifier checks submission structure and does not prove general race freedom.

## Fused MoE comparison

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
