"""Two-rank MoE dispatch/combine spike using only the public Ascend communication primitives."""

from tilelang.ascend.language import legacy as T


@T.prim_func
def jetty_protocol(
    Src: T.Tensor((2, 256), "int32"),
    Inbox: T.Tensor((256,), "int32"),
    Pull: T.Tensor((256,), "int32"),
    Flag: T.Tensor((192,), "uint64"),
    Out: T.Tensor((8, 256), "int32"),
):
    # One AIV per rank. The host supplies top-2 assignments, not an already
    # packed dispatch buffer. Each token has at most one packet per peer.
    with T.Kernel(1):
        rank = T.rank()
        peer = 1 - rank
        ch = T.channel(peer)
        q = T.queue(0, owner=0)
        queued = T.channel(peer, queue=q)
        for step in T.serial(2):
            epoch = T.Cast("uint64", step) * T.uint64(4294967296) + T.uint64(1)
            Out[7, 0] = 10 * step + 1
            for t in T.serial(8):
                packet = (t + 3 + step) % 8
                e0 = Src[step, 128 + 4 * t]
                e1 = Src[step, 129 + 4 * t]
                d0 = e0 >= 0 and e0 // 2 == peer
                d1 = e1 >= 0 and e1 // 2 == peer
                # Write only bypassed GM stores to the sender-owned staging
                # region. A DDR fence makes them visible before Jetty reads it.
                for j in T.serial(16):
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl::write_gm_bypass_dcache",
                            T.access_ptr(Out[0, 32 * packet + j], "w", extent=1),
                            T.if_then_else(d0 or d1, Src[step, 16 * t + j], 0),
                        )
                    )
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl::write_gm_bypass_dcache",
                        T.access_ptr(Out[0, 32 * packet + 16], "w", extent=1),
                        T.if_then_else(d0, e0, -1),
                    )
                )
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl::write_gm_bypass_dcache",
                        T.access_ptr(Out[0, 32 * packet + 17], "w", extent=1),
                        T.if_then_else(d1, e1, -1),
                    )
                )
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl::write_gm_bypass_dcache",
                        T.access_ptr(Out[0, 32 * packet + 18], "w", extent=1),
                        T.if_then_else(d0, Src[step, 130 + 4 * t], 0),
                    )
                )
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl::write_gm_bypass_dcache",
                        T.access_ptr(Out[0, 32 * packet + 19], "w", extent=1),
                        T.if_then_else(d1, Src[step, 131 + 4 * t], 0),
                    )
                )
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl::write_gm_bypass_dcache",
                        T.access_ptr(Out[0, 32 * packet + 20], "w", extent=1),
                        t,
                    )
                )
            T.evaluate(T.call_extern("void", "AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>"))
            w0 = T.enqueue_write(queued, Out[0, 0:128], T.remote(Inbox[0:128], peer=peer))
            w1 = T.enqueue_write(queued, Out[0, 128:256], T.remote(Inbox[128:256], peer=peer))
            T.commit(q)
            Out[7, 0] = 10 * step + 2
            # Local expert work is independent of the peer packet delivery.
            # Affine stand-in with integer /4 fixed-point routing weights.
            for i in T.serial(128):
                t = i // 16
                e0 = Src[step, 128 + 4 * t]
                e1 = Src[step, 129 + 4 * t]
                x = Src[step, i]
                Out[step + 2, i] = T.if_then_else(
                    e0 >= 0 and e0 // 2 == rank,
                    Src[step, 130 + 4 * t] * ((e0 + 2) * x + 16 * (e0 + 1)),
                    0,
                ) + T.if_then_else(
                    e1 >= 0 and e1 // 2 == rank,
                    Src[step, 131 + 4 * t] * ((e1 + 2) * x + 16 * (e1 + 1)),
                    0,
                )
            dispatch = T.signal(T.remote(Flag[0], peer=peer), epoch, after=(w0, w1))
            T.wait(dispatch)
            T.wait_signal(Flag[0], epoch, acquire=Inbox)
            Out[7, 0] = 10 * step + 3
            for i in T.serial(256):
                Out[step + 4, i] = Inbox[i]
            for i in T.serial(128):
                t = i // 16
                e0 = Inbox[32 * t + 16]
                e1 = Inbox[32 * t + 17]
                x = Inbox[32 * t + i % 16]
                dest_token = Inbox[32 * t + 20]
                y = T.if_then_else(e0 >= 0, Inbox[32 * t + 18] * ((e0 + 2) * x + 16 * (e0 + 1)), 0) + T.if_then_else(
                    e1 >= 0,
                    Inbox[32 * t + 19] * ((e1 + 2) * x + 16 * (e1 + 1)),
                    0,
                )
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl::write_gm_bypass_dcache",
                        T.access_ptr(Out[1, 16 * dest_token + i % 16], "w", extent=1),
                        y,
                    )
                )
            T.evaluate(T.call_extern("void", "AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>"))
            result = T.write(ch, Out[1, 0:128], T.remote(Pull[0:128], peer=peer))
            combine = T.signal(T.remote(Flag[64], peer=peer), epoch, after=result)
            T.wait(combine)
            T.wait_signal(Flag[64], epoch, acquire=Pull[0:128])
            Out[7, 0] = 10 * step + 4
            for i in T.serial(128):
                Out[step + 2, i] = (Out[step + 2, i] + Pull[i]) // 4
            ack = T.signal(T.remote(Flag[128], peer=peer), epoch)
            T.wait(ack)
            T.wait_signal(Flag[128], epoch)
            Out[7, 0] = 10 * step + 5
