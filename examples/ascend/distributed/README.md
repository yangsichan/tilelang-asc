# Distributed operators on Ascend 950

Start with `allgather_gemm.py`. Two ranks each supply 16 token rows. Both gather
the same 32 rows, then multiply them by different weight shards. Compare the
vector core's `T.mc2_wait` with the Cube core's wait for flag 2. The first
completes communication and the second lets the GEMM read the result.

## Run one operator

Use an Ascend-enabled TileLang build, NumPy and a matching CANN environment
with Bisheng for `dav-3510`. For device execution, build TileLang with
`-DTILELANG_ASCEND_DISTRIBUTED_HOST=ON` against that SDK. Select two connected
NPUs that support the protocol and engine in the table. CommRW also requires
the Hcomm device headers and queue support.

From this directory, use a single Python process. Device IDs are in rank order.

```bash
python allgather_gemm.py
python allgather_gemm.py --devices 0 1
```

Every file contains the operator, its inputs, a launch and a NumPy check.
With `--devices` each script compiles, initializes the mesh, runs the operator,
checks both ranks and releases the mesh. Without it, the three CommRW scripts
stop after lowering and show the communication plan. The other four scripts
compile the device code offline and print the plan. Offline runs do not
verify the numerical result.

## What to try next

| Operator | Communication | What to follow |
| --- | --- | --- |
| `allgather_gemm.py` | MC2, CCU | Gather, commit and wait before the local projection in one mixed kernel. |
| `peer_add.py` | UB_MEM | Read a peer row with `T.copy(T.remote(...), ub)` and add it to the local row. |
| `reduce_scatter.py` | UB_CTP | Batch two noncontiguous reads with `commit=False`, then commit and drain once. Each rank reduces its alternating rows. |
| `exchange_rows.py` | UB_CTP | Give each block a lane. Read the round with `T.atomic_load` and reuse the notification slots for two launches. |
| `sharded_linear.py` | UB_MEM and UB_CTP | Overlap an activation pull with local GEMM, then send the second projection to the input owner. |
| `alltoallv_routing.py` | MC2, AICPU_TS | Route uneven token batches with element counts and displacements. Check that the unused receive rows stay untouched. |
| `megamoe.py` | UB_MEM | Route each token to two of four experts. Compute SwiGLU on the expert owners and combine weighted replies on the token owners. |

In `check`, compare `dist.alloc_window` with `dist.alloc_local`. Peer-visible
data needs a window. A CommRW transfer also needs a registered local endpoint.
A fresh signal window starts at zero. A sender's `T.drain` completes its own
writes. The receiver uses `T.wait_until` to observe the incoming notification.

MegaMoE uses NumPy for routing and two device kernels for expert computation
and combination. Fixed slots keep every source token addressable. The first
host wait ensures that all replies are ready for the second kernel.
