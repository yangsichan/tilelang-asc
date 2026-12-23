"""Bind MC2 JIT kernels to a framework-owned HCCL group.

The group owns the rank mapping, engine service, tiling builder and launch
stream. Raw communicator addresses do not supply those resources.
"""

from dataclasses import dataclass
from math import prod
from weakref import WeakSet

from ._mc2_runtime import _scalar
from ._kernel import Mc2Kernel
from ._mc2_agreement import check_rank_layout


@dataclass(frozen=True, kw_only=True)
class Mc2Config:
    engine: str
    group: object

    def __post_init__(self):
        if self.engine not in ("ccu", "aicpu_ts"):
            raise ValueError("MC2 engine must be ccu or aicpu_ts")
        if self.group is None:
            raise ValueError("MC2 requires a live framework HCCL group")


@dataclass(eq=False)
class Mc2Work:
    ctx: object
    request: object
    keepalive: tuple
    error: Exception | None = None
    done: bool = False

    def wait(self):
        if not self.done:
            try:
                self.request.wait()
            except Exception as exc:
                self.error = exc
            finally:
                self.done = True
                self.keepalive = ()
                self.ctx.pending.remove(self)
        if self.error is not None:
            raise self.error


class Mc2Context:
    def __init__(self, config):
        self.config = config
        group = config.group
        bind = getattr(group, "bind_tilelang_mc2", None)
        if not callable(bind):
            raise NotImplementedError("The HCCL group needs a bind_tilelang_mc2 adapter for context, tiling and launch")
        self.size, self.rank = group.size(), group.rank()
        if not 0 <= self.rank < self.size or self.size < 2:
            raise ValueError("Invalid MC2 group rank or size")
        self.session = bind(engine=config.engine)
        self.pending = []
        self.sequence = 0
        self._validated = WeakSet()

    def require(self):
        if self.session is None:
            raise RuntimeError("MC2 context is closed")

    def _validate(self, source):
        if source in self._validated:
            return
        if source.backend != "mc2_" + self.config.engine:
            raise ValueError("MC2 kernel and group require the same engine")
        if prod(source.mesh_shape) != self.size:
            raise ValueError("MC2 requires explicit mesh= matching the HCCL group size")
        self.session.validate(source)
        self._validated.add(source)

    def launch(self, kernel, args):
        self.require()
        if not isinstance(kernel, Mc2Kernel):
            raise TypeError("Expected an MC2 kernel")
        self._validate(kernel.source)
        if len(args) != len(kernel._parameters):
            raise ValueError("Wrong MC2 argument count")
        buffers = {}
        spans = []
        for (name, shape, dtype), t in zip(kernel._parameters, args):
            if not shape:
                buffers[name] = _scalar(t, dtype)
                continue
            if (
                tuple(t.shape) != shape
                or str(t.dtype).removeprefix("torch.") != dtype
                or not t.is_contiguous()
                or getattr(t.device, "type", None) != "npu"
                or t.device.index != self.session.device
            ):
                raise ValueError(f"{name}: expected a contiguous local NPU tensor with shape {shape} and dtype {dtype}")
            start = t.data_ptr()
            end = start + prod(shape) * t.element_size()
            if not start or start % t.element_size() or any(start < hi and lo < end for lo, hi in spans):
                raise ValueError("MC2 buffers must be valid, naturally aligned and disjoint")
            spans.append((start, end))
            buffers[name] = t
        ordered = tuple(buffers[name] for name in kernel.source.device_params)
        check_rank_layout(kernel.source, ordered, self.rank, self.size)
        # The framework matches the collective sequence across ranks, checks
        # dynamic tables, and retains its tiling, windows and workspace until wait.
        request = self.session.launch(kernel.source, kernel.binary, ordered, sequence=self.sequence)
        self.sequence += 1
        work = Mc2Work(self, request, (kernel, args))
        self.pending.append(work)
        return work

    def close(self):
        self.require()
        error = None
        try:
            for work in tuple(self.pending):
                try:
                    work.wait()
                except Exception as exc:
                    error = error or exc
            self.session.close()
        finally:
            self.session = None
        if error is not None:
            raise error
