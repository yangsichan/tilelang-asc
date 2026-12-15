"""Bind MC2 AOT kernels to a framework-owned HCCL group.

The group owns the rank mapping, engine service, tiling builder and launch
stream. Raw communicator addresses do not supply those resources.
"""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True, kw_only=True)
class Mc2Config:
    engine: str
    group: object

    def __post_init__(self):
        if self.engine not in ("ccu", "aicpu_ts"):
            raise ValueError("MC2 engine must be ccu or aicpu_ts")
        if self.group is None:
            raise ValueError("MC2 requires a live framework HCCL group")


@dataclass(frozen=True, eq=False)
class Mc2Kernel:
    ctx: object
    artifact: object
    binary: bytes
    params: tuple


@dataclass(eq=False)
class Mc2Run:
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

    def require(self):
        if self.session is None:
            raise RuntimeError("MC2 context is closed")

    def compile(self, func):
        from .codegen import compile_device, export_source

        self.require()
        shape = tuple(int(v) for v in func.attrs.get("tl.distributed.mesh_shape", ())) if func.attrs else ()
        if not shape or prod(shape) != self.size:
            raise ValueError("MC2 requires explicit mesh= matching the HCCL group size")
        params = []
        for key in func.params:
            if key not in func.buffer_map:
                raise TypeError("MC2 expects static GM tensors")
            buf = func.buffer_map[key]
            dims = tuple(int(n) for n in buf.shape)
            if (
                not dims
                or min(dims) < 1
                or int(buf.elem_offset)
                or (buf.strides and tuple(map(int, buf.strides)) != tuple(prod(dims[i + 1 :]) for i in range(len(dims))))
            ):
                raise ValueError("MC2 expects compact, positive, zero-offset tensor parameters")
            params.append((buf.name, dims, str(buf.dtype)))
        artifact = export_source(func, backend="mc2_" + self.config.engine)
        if len(params) != len(artifact.device_params) or set(artifact.device_params) != {p[0] for p in params}:
            raise ValueError("Cannot map MC2 arguments to the device ABI")
        self.session.validate(artifact)
        return Mc2Kernel(self, artifact, bytes(compile_device(artifact)), tuple(params))

    def launch(self, kernel, args):
        self.require()
        if not isinstance(kernel, Mc2Kernel) or kernel.ctx is not self:
            raise ValueError("Expected an MC2 kernel compiled for this context")
        if len(args) != len(kernel.params):
            raise ValueError("Wrong MC2 argument count")
        buffers = {}
        spans = []
        for (name, shape, dtype), t in zip(kernel.params, args):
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
        ordered = tuple(buffers[name] for name in kernel.artifact.device_params)
        # The framework matches the collective sequence across ranks, checks
        # dynamic tables, and retains its tiling, windows and workspace until wait.
        request = self.session.launch(kernel.artifact, kernel.binary, ordered, sequence=self.sequence)
        self.sequence += 1
        run = Mc2Run(self, request, (kernel, args))
        self.pending.append(run)
        return run

    def close(self):
        self.require()
        error = None
        try:
            for run in tuple(self.pending):
                try:
                    run.wait()
                except Exception as exc:
                    error = error or exc
            self.session.close()
        finally:
            self.session = None
        if error is not None:
            raise error
