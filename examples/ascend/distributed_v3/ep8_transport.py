"""Two 32-lane CommRW exchanges on a dedicated, framework-owned HCCL group."""

import ctypes
import math
from pathlib import Path

import tilelang.ascend.language as T
from tilelang.ascend import distributed as mesh

WORLD, LANES = 8, 32
# int32 words per block. Pad the FP8, scale, index and weight planes to a cache line.
PACK, PARTIAL = 2688, 5120


def exchange(words, broadcast):
    @T.prim_func
    def send(
        Tx: T.Tensor((1 if broadcast else WORLD, LANES, words), "int32"),
        Rx: T.Tensor((WORLD, LANES, words), "int32"),
        Step: T.Tensor((8,), "uint64"),
        Ready: T.Tensor((WORLD, LANES, 8), "uint64"),
        Done: T.Tensor((WORLD, LANES, 8), "uint64"),
    ):
        with T.Kernel(LANES, mesh=(WORLD,)) as (rank, bx):
            epoch = T.atomic_load(Step[0], memory_order="relaxed", scope="window")
            # A peer may only reuse our receive buffer after our consumer has finished.
            for i in T.serial(1, WORLD):
                peer = (rank + i) % WORLD
                ch = T.channel(peer, protocol="ub_ctp", lane=bx)
                T.write(ch, epoch, T.remote(Ready[rank, bx, 0], peer=peer))
                T.drain(ch)
            for i in T.serial(1, WORLD):
                peer = (rank + i) % WORLD
                T.wait_until(Ready[peer, bx, 0], epoch, cond="eq", scope="window")
                ch = T.channel(peer, protocol="ub_ctp", lane=bx)
                T.write(
                    ch,
                    Tx[0 if broadcast else peer, bx, :],
                    T.remote(Rx[rank, bx, :], peer=peer),
                    notify=(T.remote(Done[rank, bx, 0], peer=peer), epoch),
                )
                T.drain(ch)
            for i in T.serial(1, WORLD):
                T.wait_until(Done[(rank + i) % WORLD, bx, 0], epoch, cond="eq", scope="window")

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

        self.ops = []
        for kernel, words, peers in zip(kernels, (PACK, PARTIAL), (1, WORLD), strict=True):
            views = [
                alloc((peers, LANES, words)),
                alloc((WORLD, LANES, words)),
                alloc((8,), True),
                alloc((WORLD, LANES, 8), True),
                alloc((WORLD, LANES, 8), True),
            ]
            self.ops.append((kernel, tuple(x[0] for x in views), tuple(x[1] for x in views)))
        self.seq = [0, 0]

    def send(self, i):
        import torch

        kernel, (tx, rx, step, *unused), windows = self.ops[i]
        self.seq[i] += 1
        step.view(dtype=torch.int64).fill_(self.seq[i])
        rx[self.rank].copy_(tx[0 if i == 0 else self.rank])
        mesh.launch(kernel, *windows, ctx=self.ctx)
        return rx

    def close(self):
        mesh.finalize(ctx=self.ctx)


if __name__ == "__main__":
    for k in compile_exchanges(Path("ep8_kernels")):
        print(k.dump_plan())
