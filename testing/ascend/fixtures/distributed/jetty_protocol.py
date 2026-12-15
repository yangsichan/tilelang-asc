"""Export the two-rank, one-AIV Jetty protocol experiment."""

import argparse
from pathlib import Path

from tilelang.ascend.language import legacy as T
from tilelang.ascend.distributed.codegen import compile_device, export_source


def make_jetty_protocol(*, batch_writes=False, mixed_layers=False):
    if batch_writes and mixed_layers:
        raise ValueError("Choose either explicit batch writes or the mixed-layer protocol")
    @T.macro
    def explicit_pull(Src, Pull, peer):
        q = T.queue(0, owner=0)
        ch = T.channel(peer, queue=q)
        rd = T.enqueue_read(ch, T.remote(Src[1, :], peer=peer), Pull)
        T.commit(q)
        T.wait(rd)
        T.acquire(Pull)

    @T.macro
    def automatic_pull(Src, Pull, peer):
        rd = T.get(T.remote(Src[1, :], peer=peer), Pull)
        T.wait(rd)

    pull = explicit_pull if mixed_layers else automatic_pull

    @T.prim_func
    def jetty_protocol(
        Src: T.Tensor((2, 256), "int32"),
        Inbox: T.Tensor((256,), "int32"),
        Pull: T.Tensor((256,), "int32"),
        Flag: T.Tensor((192,), "uint64"),
        Out: T.Tensor((8, 256), "int32"),
    ):
        with T.Kernel(1):
            peer = 1 - T.rank()
            if batch_writes:
                q = T.queue(0, owner=0)
                queued = T.channel(peer, queue=q)
            if mixed_layers:
                ch = T.channel(peer)
            Out[7, 0] = 1
            for r in T.serial(2):
                epoch = T.Cast("uint64", r) * T.uint64(4294967296) + T.uint64(1)
                for i in T.serial(256):
                    Out[3 * r, i] = Inbox[i]
                # Each receiver first reads the stale generation. The arm
                # handshake prevents either sender from publishing too early.
                arm = T.signal(T.remote(Flag[0], peer=peer), epoch)
                T.wait(arm)
                Out[7, 0] = r * 10 + 2
                T.wait_signal(Flag[0], epoch)
                Out[7, 0] = r * 10 + 3
                if batch_writes:
                    wa = T.enqueue_write(queued, Src[r, :128], T.remote(Inbox[:128], peer=peer))
                    wb = T.enqueue_write(queued, Src[r, 128:], T.remote(Inbox[128:], peer=peer))
                    T.commit(q)
                    T.wait(T.signal(T.remote(Flag[64], peer=peer), epoch, after=(wa, wb)))
                else:
                    wa = T.put(Src[r, :128], T.remote(Inbox[:128], peer=peer))
                    if mixed_layers:
                        wb = T.write(ch, Src[r, 128:], T.remote(Inbox[128:], peer=peer))
                        T.wait(T.signal(T.remote(Flag[64], peer=peer), epoch, after=(wa, wb)))
                    else:
                        wb = T.put(Src[r, 128:], T.remote(Inbox[128:], peer=peer))
                        T.wait(T.signal(T.remote(Flag[64], peer=peer), epoch, after=(wa, wb)))
                Out[7, 0] = r * 10 + 4
                T.wait_signal(Flag[64], epoch, acquire=(Inbox[0:128], Inbox[128:256]))
                Out[7, 0] = r * 10 + 5
                for i in T.serial(256):
                    Out[3 * r + 1, i] = Inbox[i]
                    Out[3 * r + 2, i] = T.call_extern("int32", "tl::read_gm_bypass_dcache", T.address_of(Inbox[i]))
                ack = T.signal(T.remote(Flag[128], peer=peer), epoch)
                T.wait(ack)
                Out[7, 0] = r * 10 + 6
                T.wait_signal(Flag[128], epoch)
                Out[7, 0] = r * 10 + 7
            pull(Src, Pull, peer)
            Out[7, 0] = 90
            for i in T.serial(256):
                Out[6, i] = Pull[i]

    return jetty_protocol


jetty_protocol = make_jetty_protocol()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--compile", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--batch-writes", action="store_true")
    modes.add_argument("--mixed-layers", action="store_true")
    args = parser.parse_args()
    art = export_source(make_jetty_protocol(batch_writes=args.batch_writes, mixed_layers=args.mixed_layers), backend="jetty")
    assert art.device_params == ("Flag", "Inbox", "Out", "Pull", "Src")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "jetty_protocol.asc").write_text(art.source)
    if args.compile:
        compile_device(art, path_target=args.output / "jetty_protocol.aibin", experimental_jetty=True)
    print(art.symbol, art.device_params)


if __name__ == "__main__":
    main()
