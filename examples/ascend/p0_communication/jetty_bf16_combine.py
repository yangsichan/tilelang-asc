"""Two-, four- or eight-card ring or paired BF16 Combine using Jetty + a TileLang SIMD epilogue.

This is not a drop-in DeepEP replacement. Each token has one local and one
remote expert result with a compact layout. No Dispatch or expert GEMM here.
"""

import argparse
import ctypes
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import time

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend.language import legacy as T
from tilelang.contrib.bisheng import compile_ascend
from tilelang.env import TILELANG_TEMPLATE_PATH

N = 128 * 7168
TILE=8192
BLOCKS=8

@T.prim_func
def reduce_dsl(X: T.Tensor((N,), "bfloat16"), Y: T.Tensor((N,), "bfloat16"),
               Z: T.Tensor((N,), "bfloat16")):
    with T.Kernel(BLOCKS) as block:
        x=T.alloc_shared((TILE,), "bfloat16")
        y=T.alloc_shared((TILE,), "bfloat16")
        z=T.alloc_shared((TILE,), "bfloat16")
        for i in range(N//(BLOCKS*TILE)):
            start=(block*(N//(BLOCKS*TILE))+i)*TILE
            T.copy(X[start:start+TILE],x)
            T.copy(Y[start:start+TILE],y)
            with T.SimdVF():
                mask=T.simd.pset(32)
                for j in range(TILE//64):
                    a=T.simd.vcvt(T.simd.vld(x[j*64], "UNPK_B16"), "float32")
                    b=T.simd.vcvt(T.simd.vld(y[j*64], "UNPK_B16"), "float32")
                    c=T.simd.vadd(a,b,mask)
                    T.simd.vsts(z[j*64],T.simd.vcvt(c,"bfloat16",round="ROUND_R",sat=False),mask,dist="PK_B32")
            T.copy(z,Z[start:start+TILE])

# Transport views are packed int32; the local epilogue views the same bytes as BF16.
PACKED = (N // 2,)
SIGNAL = (64,)


def destination(rank, world, pattern):
    if pattern == "pair":
        return rank ^ 1
    if pattern == "ring":
        return (rank + 1) % world
    raise ValueError(f"Unknown exchange pattern: {pattern}")


def transfer(acquire, pattern="ring"):
    @T.prim_func
    def exchange(Flag: T.Tensor(SIGNAL, "uint64"), Recv: T.Tensor(PACKED, "int32"),
                 Send: T.Tensor(PACKED, "int32")):
        with T.Kernel(1):
            peer = destination(T.rank(), T.world_size(), pattern)
            epoch = Flag[32]
            q = T.queue(0, owner=0)
            ch = T.channel(peer, queue=q)
            write = T.enqueue_write(ch, Send[:], T.remote(Recv[:], peer=peer))
            T.commit(q)
            signal = T.signal(T.remote(Flag[0], peer=peer), epoch, after=write)
            T.wait(signal)
            if acquire:
                T.wait_signal(Flag[0], epoch, acquire=Recv[:])
            else:
                # The next kernel reads via GM->UB DMA on the SAME ACL stream.
                # Not a replacement for acquire for arbitrary payload loads.
                T.wait_signal(Flag[0], epoch)
    return exchange


def compile_epilogue():
    # Compile the ordinary local kernel. No custom device helper or per-op Host library.
    module = tilelang.lower(reduce_dsl, target="ascend")
    sdk = Path(os.environ["ASCEND_HOME_PATH"]) / "asc/include"
    include = [sdk, *(sdk / sub for sub in ("basic_api", "tensor_api", "utils", "adv_api")), TILELANG_TEMPLATE_PATH]
    image = compile_ascend(module.kernel_source, npu_arch="dav-3510",
                           options=[*("-I" + str(p) for p in include), "-U__cpp_concepts"])
    return dist.JettyKernel(bytes(image), ((PACKED, "int32"),) * 3, "reduce_dsl_kernel")


def check(result, label):
    if result:
        raise RuntimeError(f"{label}: ACL status {result}")


def partial(owner, expert_rank, iteration):
    rng = np.random.default_rng([iteration, owner, expert_rank])
    f32 = rng.uniform(-8, 8, N).astype(np.float32)
    return (f32.view(np.uint32) >> 16).astype(np.uint16)


def sum_bf16(a, b):
    av = (a.astype(np.uint32) << 16).view(np.float32)
    bv = (b.astype(np.uint32) << 16).view(np.float32)
    f = (av + bv).view(np.uint32)
    return ((f + 32767 + ((f >> 16) & 1)) >> 16).astype(np.uint16)


def rank_main(rank, devices, values, barrier, epilogue, acquire, rounds, pattern):
    world = len(devices)
    device = devices[rank]
    # The reference uses the same mapping as the DSL to generate and check payloads.
    targets = [destination(r, world, pattern) for r in range(world)]
    source, target = targets.index(rank), targets[rank]
    acl = ctypes.CDLL("libascendcl.so")
    check(acl.aclInit(None), "init")
    selected, ctx = False, None
    try:
        check(acl.aclrtSetDevice(device), "set device")
        selected = True

        def agree(tag, local):
            values[rank] = (tag, local)
            barrier.wait(timeout=75)
            seen = tuple(values)
            barrier.wait(timeout=75)
            if any(other_tag != tag for other_tag, _ in seen):
                raise RuntimeError(f"Rendezvous mismatch at {tag}")
            return tuple(value for _, value in seen)

        root = agree("root", dist.jetty_root_info() if rank == 0 else None)[0]
        dist.configure_hccl(rank=rank, world_size=world, root_info=root)
        cfg = dist.InitConfig("ubc_ctp", "hccl_comm", "per_peer", rendezvous=agree, workspace_bytes=16 << 20)
        ctx = dist.init(config=cfg)
        # All ranks share one image. Propagate compiler errors before binding.
        exchange, error = None, None
        if rank == 0:
            try:
                exchange = dist.compile_kernel(transfer(acquire, pattern), ctx=ctx, experimental=True)
            except Exception as exc:
                error = str(exc)
        exchange, error = agree("exchange-image", (exchange, error))[0]
        if error is not None:
            raise RuntimeError(f"Jetty compilation failed: {error}")
        flag = dist.alloc_signal(SIGNAL, ctx=ctx)
        recv, send, local, out = [dist.alloc_window(PACKED, "int32", ctx=ctx) for _ in range(4)]
        submit = ctx.prepare_pair(exchange, (flag, recv, send), epilogue, (local, recv, out), blocks=BLOCKS)
        elapsed = []
        canary = np.full(N, 0x5A5A, dtype=np.uint16).tobytes()
        for i in range(rounds):
            own, other = partial(rank, rank, i), partial(rank, source, i)
            local.copy_from(own.tobytes())
            send.copy_from(partial(target, rank, i).tobytes())
            recv.copy_from(canary)
            out.copy_from(canary)
            flags = np.zeros(SIGNAL, dtype=np.uint64)
            flags[32] = i + 1
            flag.copy_from(flags.tobytes())
            agree("input-ready", i)
            t0 = time.perf_counter_ns()
            dist.wait(submit())
            elapsed.append((time.perf_counter_ns() - t0) / 1000)
            np.testing.assert_array_equal(np.frombuffer(recv.to_bytes(), dtype=np.uint16), other)
            np.testing.assert_array_equal(np.frombuffer(out.to_bytes(), dtype=np.uint16), sum_bf16(own, other))
            agree("checked", i)
        p50, p95 = np.percentile(elapsed[3:] or elapsed, [50, 95])
        print(f"PASS rank={rank} device={device} rounds={rounds} BF16={N} wall_p50_us={p50:.2f} "
              f"wall_p95_us={p95:.2f}", flush=True)
    finally:
        try:
            if ctx is not None:
                dist.finalize(ctx=ctx)
        finally:
            try:
                if selected:
                    check(acl.aclrtResetDevice(device), "reset device")
            finally:
                check(acl.aclFinalize(), "finalize")



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", required=True, type=int)
    p.add_argument("--pattern", choices=("ring", "pair"), default="ring")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--acquire", action="store_true", help="Use the explicit whole-window visibility control")
    args = p.parse_args()
    world = len(args.devices)
    if world not in (2, 4, 8) or len(set(args.devices)) != world or args.rounds < 1 or min(args.devices) < 0:
        p.error("Specify two, four or eight distinct nonnegative device IDs and a positive round count")
    ctx = mp.get_context("spawn")
    epilogue = compile_epilogue()
    with ctx.Manager() as manager:
        values = manager.list([(None, None)] * world)
        barrier = ctx.Barrier(world)
        procs = [
            ctx.Process(target=rank_main, args=(rank, args.devices, values, barrier, epilogue, args.acquire, args.rounds, args.pattern))
            for rank in range(world)
        ]
        started = []
        try:
            for proc in procs:
                proc.start()
                started.append(proc)
            deadline = time.monotonic() + 150
            pending = {proc.sentinel: proc for proc in started}
            while pending:
                ready = wait(list(pending), timeout=max(0, deadline - time.monotonic()))
                if not ready:
                    raise TimeoutError("Rank watchdog expired")
                for sentinel in ready:
                    proc = pending.pop(sentinel)
                    proc.join()
                    if proc.exitcode:
                        raise RuntimeError(f"Rank process failed: {proc.exitcode}")
        finally:
            for proc in started:
                if proc.is_alive():
                    proc.terminate()
            for proc in started:
                proc.join(2)
                if proc.is_alive():
                    proc.kill()
                    proc.join()


if __name__ == "__main__":
    main()
