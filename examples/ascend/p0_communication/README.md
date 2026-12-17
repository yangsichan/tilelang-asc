# Ascend distributed examples

## Two- and four-card AllGather + GEMM (Python)

Build TileLang once with the matching CANN SDK enabled, using its normal
source build. The reusable native adapter is compiled by that build, not by
any kernel example:

```bash
source "$CANN_ROOT/set_env.sh"
cmake -S . -B build -DUSE_ASCEND=ON -DTILELANG_ASCEND_DISTRIBUTED_HOST=ON
cmake --build build -j
export PYTHONPATH="$PWD"
```

In an existing build directory reuse its generator and previous configure
options. If CANN was discovered after the initial configure, also pass
`-DTILELANG_ASCEND_DISTRIBUTED_SDK="$ASCEND_HOME_PATH"`. A source install can
pass the same CMake options to the build backend. The adapter lands in
`build/lib` or the package's `tilelang/lib`. No manual adapter path is needed. The Jetty Host library is also built when
the SDK has its Host resource library; device headers are checked separately.

With two healthy and low-occupancy logical NPU IDs (0 and 1 are examples):

```bash
python examples/ascend/p0_communication/ag_gemm_2card.py --devices 0 1
```

The script initializes an owned UB_MEM mesh, compiles the TileLang kernels for
its static shape, checks a device-side peer copy, then launches
AllGather + GEMM and compares every rank output against a CPU reference.
No C++ executable, per-operator Host library, or prebuilt AIBIN is required.
The native adapter does not build or launch arbitrary Host code. The selected
CANN runtime must match the SDK used to build TileLang; a compatible peer link
and a successful HCCL channel initialization are still required.

### Compile with Jetty lazy JIT and launch on a communication domain

Select `execution_backend="jetty"` on the existing `@tilelang.jit` decorator.
Calling the decorated function produces a `JITKernel` without opening a domain.
Launch it with windows in the original PrimFunc parameter order. The example
below assumes `read_next` is a distributed PrimFunc with two window parameters.

```python
@tilelang.jit(target="ascend", execution_backend="jetty",
              pass_configs={"tl.ascend.experimental_jetty": True})
def make_kernel():
    return read_next

kernel = make_kernel()
# ctx is the result of dist.init(config=cfg). Both windows belong to ctx.
dist.wait(dist.launch(kernel, src, dst, ctx=ctx))
```

Jetty reads `T.world_size()` at runtime by default. The same image can be
bound in another supported domain when its window and peer requirements match.
The Jetty adapter creates the communicator and registers memory at init.
On first launch or pair preparation, it resolves the kernel's peer expressions,
acquires the required channels, and records the outbound rank for the device.
Each rank needs one outgoing peer and one incoming peer. All peer expressions
must resolve to the same destination for a given rank and world size. The
resolver does not use branch conditions to discard unreachable accesses.
Rebuild both the Jetty Host library and device images for the updated launch ABI.
Rank, device IDs, addresses and channel handles remain runtime values.

The experimental flag opts in to hardware-validation-only operations such as
Jetty Read. Compilation is local to the calling process. Coordinate errors
before collective launch. This backend has no persistent JIT cache.
The BF16 example uses the offline `dist.compile_jetty` entry point to send one
device image to all ranks. For standalone Mesh, use `dist.compile_mesh` with
the static mesh geometry in the PrimFunc.

On a shared server, if HCCL reports that its default NPU listener (16666)
is already bound, select process-local dynamic NPU ports. For example, the
four-card correctness run on 950DT + CANN 9.2.1 uses:

```bash
HCCL_NPU_SOCKET_PORT_RANGE=auto \
  python examples/ascend/p0_communication/ag_gemm_distributed.py --devices 0 1 2 3
```

Do not stop another workload or change system port settings. Use the logical
IDs of four healthy, low-load devices. Dynamic ports resolve a listen-port
conflict, not a missing UB_MEM link. The mesh requires a link to every peer;
HCCL initialization succeeding does not by itself prove the windows work.
See [HCCL NPU socket port settings](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/user_guide/hccl_env/HCCL_NPU_SOCKET_PORT_RANGE.md).

## Two-card Jetty and MoE

Use a CANN SDK with matching Jetty device headers (for example, the
Jetty-capable 9.3 builds). The TileLang build provides the reusable Jetty
Host library. These programs require two healthy logical devices with a
working UBC_CTP link. They do not use the UB_MEM transport as a fallback.

```bash
python examples/ascend/p0_communication/jetty_distributed.py --devices 0 1 --case protocol
python examples/ascend/p0_communication/jetty_distributed.py --devices 0 1 --case explicit
python examples/ascend/p0_communication/jetty_distributed.py --devices 0 1 --case moe
```

The first two variants exercise two generations of signal handoff, reads and
visibility, using high-level and explicit queue primitives. The MoE case is
a small integer dispatch/expert/weighted-combine example with an independent
CPU oracle, not a DeepEP compatibility or performance benchmark. All cases
compile from Python to an in-memory device image, run, check results and
release their communication resources. No per-case native build, path to a
shared library, or pre-generated device image is required.

Some CANN 9.2.1 installations omit the Jetty device headers. If so, set
`TILELANG_ASCEND_JETTY_INCLUDE` to the AICore include root of a matching
asc-comm development tree (the directory containing `jetty/hcomm_jetty.h`).
Keep its relative implementation headers in their original layout. This only
selects device headers; TileLang still uses the installed CANN compiler and
Host runtime. Do not copy just the public header or mix in the newer WorkQueue
headers. See the [legacy SIMD Jetty sample](https://github.com/hicann/asc-comm/blob/85ab0028713010cbb0c46bb7e2b1fbb489892464/examples/aicore/jetty/01_hcomm_jetty_write/README_en.md)
for the versioned vendor API. The legacy SIMD sample documents formal CANN
9.2.0 and later (not 9.2.0 beta); the three TileLang examples were verified
on 950DT with CANN 9.2.1, not on 9.2.0.

For a project-local checkout of that pinned asc-comm source, stage its
existing implementation tree at the include layout expected by the headers:

```bash
mkdir -p "$ASC_COMM_ROOT/impl/comm_api"
ln -s ../../src/aicore "$ASC_COMM_ROOT/impl/comm_api/aicore"
export TILELANG_ASCEND_JETTY_INCLUDE="$ASC_COMM_ROOT/include/aicore"
```

If the development tree already has the installed include layout, skip the
symlink and set the variable directly to its AICore include root. The Python
commands above are unchanged.

## Compiler regression tests

Earlier AOT/legacy control kernels used by compiler regressions live under
`testing/ascend/fixtures/distributed/`; they are not example launchers. MC2
currently has [compiler tests](../../../testing/ascend/target/test_distributed_mc2.py),
not a runnable collective Host example.

### DeepEP-style fixed-route BF16 Combine (EP2, EP4 and EP8)

Build TileLang once with the distributed Host adapter
(`-DTILELANG_ASCEND_DISTRIBUTED_HOST=ON`) and use matching CANN/Jetty headers.
If the installed SDK does not include the Jetty device headers, set
`TILELANG_ASCEND_JETTY_INCLUDE` to a compatible AICore include directory.

```bash
HCCL_NPU_SOCKET_PORT_RANGE=auto python examples/ascend/p0_communication/jetty_bf16_combine.py \
  --devices 2 3 --rounds 30

HCCL_NPU_SOCKET_PORT_RANGE=auto python examples/ascend/p0_communication/jetty_bf16_combine.py \
  --devices 0 1 2 3 --rounds 2

HCCL_NPU_SOCKET_PORT_RANGE=auto python examples/ascend/p0_communication/jetty_bf16_combine.py \
  --devices 0 1 2 3 4 5 6 7 --rounds 8
```

The Python example compiles a one-AIV Jetty exchange and an eight-AIV SIMD
epilogue. The shared Host library prebinds both kernels and launches them on
one stream. Each rank validates the actual receives and BF16 outputs against
an independent CPU reference. Use `--acquire` for the conservative full-window
visibility control. The default DMA path is specific to this tested combination
of hardware, stream ordering and GM-to-UB consumption.

The example uses one communicator for 2, 4, or 8 ranks in device-list order.
The default `--pattern ring` sends to the next rank. With `--pattern pair`,
adjacent ranks exchange with each other (`rank ^ 1`). Both patterns require
bidirectional UBC_CTP links between communicating neighbors. Both use the
same `per_peer` queue policy. The legacy `ring_next` spelling is an alias
and does not select the communication pattern.

For example, run pairs 0–1 and 2–3 in the same four-rank domain:

```bash
HCCL_NPU_SOCKET_PORT_RANGE=auto python examples/ascend/p0_communication/jetty_bf16_combine.py \
  --devices 0 1 2 3 --pattern pair
```

This is Combine only, with 128 tokens/rank, hidden size 7168, one local plus
one remote expert result per token, and a compact fixed layout. It does not
implement dynamic routes, expert-major buffers, Dispatch or expert GEMM.

### Returning separate features and top-2 weights

When the return packet carries features and weights but the caller needs
separate output tensors, the local combine epilogue can write both outputs
while reducing the two feature rows. For the packed representation below this
saves one launch and one write and read of the intermediate packet.
The compact, feature-only example above already writes its final output directly.

Each input row stores BF16 features followed by an eight-word trailer.
The first two trailer words carry FP32 weight bits. Each slot has at most one
contributing packet and every absent contribution has all-zero bits. The
example adds feature values in FP32 and rounds to BF16. Four consecutive
rows share one aligned weight store. The last partial group writes exactly
its valid weights. The kernel supports contiguous buffers, positive row counts,
and hidden sizes from 64 through 8192 in multiples of 64.

From the repository root, run the local comparison on one A5 device with a
matching Ascend build of TileLang and PyTorch:

```bash
python examples/ascend/p0_communication/bench_packed_combine_epilogue.py \
  --shape 33 512 --shape 64 7168 --output combine.json
```

Omit the shape arguments for the full sweep. The script checks both paths
against a CPU reference, including the raw weight bits and guards around
both outputs. It alternates a two-kernel reduce/unpack reference with the
fused kernel. The JSON includes synchronized call latency and per-call stream
time for a replayed graph of 16 operations. Both measurements cover only the
local epilogue after the two packets are available.

## MC2 AllGather on Ascend 950

Use a single AIV block. The P0 exporter creates one MC2 client per kernel
and finalizes it on exit. Callers pass GM buffers directly. The host supplies
the communicator context, a device pointer to the tiling and the GM address
table in the final `tl_p0_launch` argument. Bind GM addresses in exported
device parameter order. Rebuild the native library after updating the ops.

```python
with T.Kernel(1):
    work = T.mc2_all_gather(Input, Gathered, world_size=3, send_count=128,
                            stride_count=320, repeat=2)
    T.mc2_commit(work)
    T.mc2_commit(work)
    T.mc2_wait(work)
    T.mc2_wait(work)
```

`T.mc2_all_gather(x, y)` defaults to two ranks and one deferred round.
Every call returns a Work. By default, commit each round when its data is
ready. With `commit=True`, AllGather submits all rounds. In both cases wait
once per round, finishing earlier requests first, before consuming the result.
Use at most 63 requests per launch. Keep calls unconditional in one block.

### Counts and ordering

Use contiguous GM regions in separate buffers with matching FP32 or INT32
types. The runner tests FP32 on the AICPU TS backend. All ranks must agree
on a static `world_size`, a per-round `send_count`, a rank pitch
`stride_count` and a round count `repeat` (1–255). Sizes are in elements.
Omitting `send_count` divides the static input evenly over the rounds.
The input must hold `total = send_count * repeat`. Zero stride packs the
slots. Rank r starts at `r * pitch`, where `pitch = stride_count or total`.
Allow at least `(world_size - 1) * pitch + total` output elements and keep
`pitch >= total`. Extra capacity is allowed.

Counts, stride and repeat may be runtime integers. Supply `send_count` for
a runtime repeat. Use a serial loop over exactly that repeat with one Work
per loop. P0 checks submission order at export. The device checks the rank
count and buffer capacities before issuing the operation.

```python
with T.Kernel(1):
    work = T.mc2_all_gather(Input, Gathered, world_size=3, send_count=count,
                            stride_count=stride, repeat=rounds, commit=True)
    for _ in T.serial(rounds):
        T.mc2_wait(work)
```

Export with `export_source(kernel, backend="mc2_aicpu_ts")` and build the
result with `compile_device`. Use the matching server and tiling for the
selected backend. The existing `mc2_ccu` exporter uses the same P0 interface.

### Build and run

Use a built source checkout and the same CANN environment on all ranks.
Run from the repository root. Select healthy process-visible device IDs.

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
sdk="$ASCEND_HOME_PATH"
export ASCEND_AICPU_PATH="$sdk" ASCEND_OPP_PATH="$sdk/opp"
export HCCL_CONNECT_TIMEOUT=120
out=build/mc2-all-gather
# Bypass editable installations so imports use this checkout.
export LD_LIBRARY_PATH="$PWD/build/lib:${LD_LIBRARY_PATH:-}"
deps="$PWD/build/mc2-all-gather/py$(python -S -c 'import sys; print("%d%d" % sys.version_info[:2])')"
export PYTHONPATH="$PWD:$deps:${PYTHONPATH:-}:$(python -S -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python -S -m pytest -q testing/ascend/target/test_{distributed_mc2,mc2_all_gather}.py
testfile=testing/ascend/target/test_mc2_all_gather.py
python -S "$testfile" 3 "$out/3"

hccl=()
if [[ -e "$sdk/lib64/libhccl.so" ]]; then hccl=(-lhccl); fi
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -D_GLIBCXX_USE_CXX11_ABI=0 \
  -Isrc -isystem "$sdk/include" -isystem "$sdk/include/hccl" -isystem "$sdk/include/hcomm" \
  -isystem "$sdk/pkg_inc" -isystem "$sdk/pkg_inc/runtime" -isystem "$sdk/asc" \
  -isystem "$sdk/asc/include" \
  -isystem "$sdk/asc/include/adv_api" testing/ascend/target/mc2_all_gather_runner.cpp \
  -L"$sdk/lib64" -Wl,--no-as-needed -lascendcl -lruntime -lmc2_client "${hccl[@]}" -lhcomm \
  -ltiling_api -lplatform -lc_sec -lunified_dlog -lregister -o "$out/runner"

export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_HOST_SOCKET_PORT_RANGE=auto
devices=(0 1 2)
timeout -k 5s 145s "$out/runner" "$out/3/mc2_all_gather_kernel.aibin" "${devices[@]}"
for mode in split repeat deferred dynamic; do
  python -S "$testfile" 3 "$out/3" "--$mode"
  args=()
  if [[ "$mode" == split || "$mode" == dynamic ]]; then args=("--$mode"); fi
  timeout -k 5s 145s "$out/runner" "${args[@]}" "$out/3/$mode.aibin" "${devices[@]}"
done
```

Regenerate for the actual number of ranks. The default and repeat cases read
the gathered data in the kernel. The deferred case fills the input between
preparation and commit. Split sends 128 + 128 + 44 elements per rank.
Dynamic uses three ranks with two rounds of 150 elements each. Both check
the data and the 20 untouched elements in each 320-element slot.

### Compare against direct Ascend C

```bash
MC2_COUNTS="256 16384 262144 1048576" MC2_WARMUP=20 MC2_ITERATIONS=200 \
  bash testing/ascend/target/benchmark_mc2_all_gather.sh 1 2 3
```

The script builds the runner and two kernels with identical flags, using
the [asc-comm sample](https://gitcode.com/cann/asc-comm/blob/e0cab39e06c71bdf5b9edd2e159399bb466535a4/examples/cc/aicpu_ts_builtin/01_allgather/README.md)
as the direct Ascend C reference. Choose 2–8 ranks and 1–16,777,216 FP32
elements per rank. Keep `sample.txt` with the binaries in
`${MC2_BENCH_OUT:-build/mc2-all-gather/benchmark}/<ranks>-<elements>/`.
Use `--sample` with either binary for a single correctness check.

Only compare runs marked `verified=PASS` in `benchmark.log`. The runner
alternates kernel order, verifies every output, and reports the slowest rank
in each pair. Events on the AIV stream include waiting and finalization.
Compilation, server launch, host copies and verification are outside the
timed interval. Positive P50 delta means higher TileLang latency.
