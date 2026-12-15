"""Exercise all explicit Jetty operations using the existing two-rank runner."""

from tilelang.ascend.language import legacy as T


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
        q = T.queue(0, owner=0)
        ch = T.channel(peer, queue=q)
        Out[7, 0] = 1
        for r in T.serial(2):
            epoch = T.Cast("uint64", r) * T.uint64(4294967296) + T.uint64(1)
            for i in T.serial(256):
                Out[3 * r, i] = Inbox[i]
            # Each receiver first reads the stale generation. The arm
            # handshake prevents either sender from publishing too early.
            arm = T.enqueue_signal(ch, T.remote(Flag[0], peer=peer), epoch)
            T.commit(q)
            T.wait(arm)
            Out[7, 0] = r * 10 + 2
            T.poll(Flag[0], epoch)
            Out[7, 0] = r * 10 + 3
            wr0 = T.enqueue_write(ch, Src[r, 0:128], T.remote(Inbox[0:128], peer=peer))
            wr1 = T.enqueue_write(ch, Src[r, 128:256], T.remote(Inbox[128:256], peer=peer))
            T.commit(q)
            T.release(after=(wr0, wr1))
            ready = T.enqueue_signal(ch, T.remote(Flag[64], peer=peer), epoch)
            T.commit(q)
            T.wait(ready)
            Out[7, 0] = r * 10 + 4
            T.poll(Flag[64], epoch)
            T.acquire(Inbox[0:128], Inbox[128:256])
            Out[7, 0] = r * 10 + 5
            for i in T.serial(256):
                Out[3 * r + 1, i] = Inbox[i]
                Out[3 * r + 2, i] = T.call_extern("int32", "tl::read_gm_bypass_dcache", T.address_of(Inbox[i]))
            ack = T.enqueue_signal(ch, T.remote(Flag[128], peer=peer), epoch)
            T.commit(q)
            T.wait(ack)
            Out[7, 0] = r * 10 + 6
            T.poll(Flag[128], epoch)
            Out[7, 0] = r * 10 + 7
        _read0 = T.enqueue_read(ch, T.remote(Src[1, 0:128], peer=peer), Pull[0:128])
        read1 = T.enqueue_read(ch, T.remote(Src[1, 128:256], peer=peer), Pull[128:256])
        T.commit(q)
        T.wait(read1)
        T.acquire(Pull[0:128], Pull[128:256])
        Out[7, 0] = 90
        for i in T.serial(256):
            Out[6, i] = Pull[i]
