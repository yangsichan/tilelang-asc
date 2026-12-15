"""Two 32-lane CommRW exchanges on a dedicated, framework-owned HCCL group."""

import ctypes
import math
from pathlib import Path

import tilelang.ascend.language as T
from tilelang.ascend import distributed as mesh

WORLD, LANES = 8, 32
STRIPES = LANES // WORLD
# int32 words per stripe. Pad the FP8, scale, index and weight planes to a cache line.
PACK, PARTIAL = 21504, 40960


def exchange(words, broadcast):
    @T.prim_func
    def send(
        Tx: T.Tensor((1 if broadcast else WORLD, STRIPES, words), "int32"),
        Rx: T.Tensor((WORLD, STRIPES, words), "int32"),
        Step: T.Tensor((8,), "uint64"),
        Done: T.Tensor((WORLD, STRIPES, 8), "uint64"),
    ):
        with T.Kernel(LANES, mesh=(WORLD,)) as (rank, bx):
            peer = bx // STRIPES
            part = bx % STRIPES
            if peer == rank:
                scratch = T.alloc_shared((words,), "int32")
                T.copy(Tx[0 if broadcast else peer, part, :], scratch)
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                T.copy(scratch, Rx[rank, part, :])
            else:
                epoch = T.atomic_load(Step[0], memory_order="relaxed", scope="window")
                ch = T.channel(peer, protocol="ub_ctp", lane=bx)
                T.write(
                    ch,
                    Tx[0 if broadcast else peer, part, :],
                    T.remote(Rx[rank, part, :], peer=peer),
                    notify=(T.remote(Done[rank, part, 0], peer=peer), epoch),
                )
                T.drain(ch)
                T.wait_until(Done[peer, part, 0], epoch, cond="eq", scope="window")

    return send


def compile_exchanges(path):
    path.mkdir(exist_ok=True, parents=True)
    return (
        mesh.compile_mesh(exchange(PACK, True), output=path / "dispatch.aibin"),
        mesh.compile_mesh(exchange(PARTIAL, False), output=path / "combine.aibin"),
    )


def load_exchanges(path):
    return tuple(mesh.load_mesh(path / f"{op}.aibin") for op in ("dispatch", "combine"))


class Transport:
    """Borrow the communication buffer for the lifetime of a dedicated HCCL group."""

    def __init__(self, group, kernels):
        import torch
        from tilelang.ascend.distributed._mesh import _Native

        self.rank = rank = group.rank()
        device = torch.device("npu", rank)
        name = group._get_backend(device).get_hccl_comm_name(rank)
        comm = ctypes.c_void_p()
        get_comm = ctypes.CDLL("libhccl.so").HcclCommGetHandleWithName
        get_comm.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))
        if get_comm(name.encode(), ctypes.byref(comm)) or not comm.value:
            raise RuntimeError("Failed to borrow the HCCL group")
        local, capacity, bases, handles = _Native(None).ctp_windows(comm, rank, WORLD, LANES)
        import torch_npu

        storage = torch_npu._C._construct_storage_from_data_pointer(local, device, capacity)
        arena = torch.empty(0, device=device, dtype=torch.uint8).set_(storage, 0, (capacity,), (1,))
        assert arena.data_ptr() == local
        rows = tuple(handles[i : i + WORLD] for i in range(0, len(handles), WORLD))
        bases = tuple(local if i == rank else p for i, p in enumerate(bases))
        rw = mesh.CommRW(arena=arena, peer_ptrs=bases, handles=rows)
        self.ctx = mesh.bind(group=group, mesh_shape=(WORLD,), commrw=rw)
        self.offset = 0

        def alloc(shape, signal=False):
            dtype = torch.uint64 if signal else torch.int32
            size = math.prod(shape) * (8 if signal else 4)
            if self.offset + size > capacity:
                raise RuntimeError("Increase HCCL_BUFFSIZE for EP8")
            view = arena[self.offset : self.offset + size].view(dtype).view(shape)
            self.offset += size
            view.view(torch.int32).zero_()
            return view, mesh.bind_window(self.ctx, view, signal=signal)

        self.tx, self.steps, self.ops = [], [], []
        for kernel, words, peers in zip(kernels, (PACK, PARTIAL), (1, WORLD), strict=True):
            tx, src = alloc((peers, STRIPES, words))
            step, token = alloc((8,), True)
            self.tx.append(tx)
            self.steps.append(step.view(torch.int64))
            slots = []
            # Each peer sends round n+1 only after its stream consumed round n.
            # Waiting for all n+1 packets therefore makes slot n safe to reuse at n+2.
            for _ in range(2):
                rx, dst = alloc((WORLD, STRIPES, words))
                _, done = alloc((WORLD, STRIPES, 8), True)
                view = rx.view(torch.uint8).view(WORLD, -1) if peers == 1 else rx.view(torch.bfloat16).view(WORLD, 64, -1)
                slots.append((kernel, (src, dst, token, done), view))
            self.ops.append(slots)
        self.seq = [0, 0]

    def send(self, i, produce, *args):
        seq = self.seq[i]
        kernel, windows, rx = self.ops[i][seq % 2]
        produce(*args, self.steps[i], seq + 1)
        mesh.launch(kernel, *windows, ctx=self.ctx)
        self.seq[i] = seq + 1
        return rx

    def close(self):
        mesh.finalize(ctx=self.ctx)


if __name__ == "__main__":
    for k in compile_exchanges(Path("ep8_kernels")):
        print(k.dump_plan())
