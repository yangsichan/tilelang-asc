"""AIV communication and MC2 kernel definitions and builders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import prod

_MAX_PARAMS = 16
_DTYPES = {"float32", "int32", "float16", "bfloat16", "uint64"}


@dataclass(frozen=True, eq=False)
class AivCommKernel:
    """Compiled kernel with explicit AIV communication over UB_MEM, UB_CTP or both."""

    mesh_shape: tuple[int, ...]
    blocks: int
    device_params: tuple[str, ...]
    window_params: tuple[int, ...]
    invoke: Callable | None = field(repr=False)
    # (name, shape, dtype) triples in original DSL parameter order.
    _parameters: tuple
    _remote: frozenset[str]
    _mixed: bool
    protocols: tuple[str, ...] = ("ub_mem",)
    _signals: tuple = ()
    _zeros: tuple = ()
    lanes: int = 1

    def __call__(self, *args, ctx=None, stream=None):
        from ._mesh import MeshContext
        from ._rank import RankContext

        if isinstance(ctx, RankContext):
            return ctx.launch(self, args, stream)
        if isinstance(ctx, MeshContext):
            if stream is not None:
                raise ValueError("The mesh backend uses owned streams")
            return ctx._launch(self, args)
        raise ValueError("Provide a bound rank or standalone mesh")


@dataclass(frozen=True, eq=False, kw_only=True)
class Mc2Kernel(AivCommKernel):
    """An ordinary distributed image with an additional collective task plan."""

    source: object
    binary: bytes = field(repr=False)
    scalar_types: tuple = ()

    @property
    def write_tasks(self):
        return self.source.plan.count("mc2_all_to_all_v_write")

    @property
    def params(self):
        return self._parameters

    def __call__(self, *args, ctx=None, stream=None):
        from . import Mc2Context, _lock

        if not isinstance(ctx, Mc2Context):
            return super().__call__(*args, ctx=ctx, stream=stream)
        if stream is not None:
            raise ValueError("The framework MC2 session owns the stream")
        with _lock:
            return ctx.launch(self, args)


def build_distributed_kernel(func, source, invoke=None):
    """Map DSL arguments for an AIV host callable or an MC2 device image."""
    mc2 = source.backend.startswith("mc2_")
    specs = []
    for p in func.params:
        if p not in func.buffer_map:
            if mc2 and str(p.dtype) in ("int32", "uint32", "int64", "uint64"):
                specs.append((p.name, (), str(p.dtype)))
                continue
            raise ValueError("Only static buffer parameters are supported by AIV communication kernels")
        buf = func.buffer_map[p]
        name, dtype = buf.name, str(buf.dtype)
        try:
            shape = tuple(int(d) for d in buf.shape)
            strides = tuple(int(d) for d in buf.strides)
            offset = int(buf.elem_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("AIV communication kernels require static shapes and strides") from exc
        if offset or (strides and strides != tuple(prod(shape[i + 1 :]) for i in range(len(shape)))):
            raise ValueError("AIV communication kernels require zero-offset compact row-major buffers")
        if not shape or min(shape) < 1 or dtype not in _DTYPES:
            raise ValueError("Expected a supported mesh dtype with positive static dimensions")
        specs.append((name, shape, dtype))
    order = source.device_params
    if (
        not 1 <= len(specs) <= _MAX_PARAMS
        or len(order) != len(specs)
        or len(set(order)) != len(order)
        or set(order) != {p[0] for p in specs}
    ):
        raise ValueError("Cannot map the original buffers to the device ABI")
    if (not mc2 and not source.remote_params) or not set(source.remote_params).issubset(source.window_params):
        raise ValueError("Expected compiler-identified remote windows")
    remote = frozenset(order[i] for i in source.remote_params)
    common = dict(
        mesh_shape=source.mesh_shape,
        blocks=source.blocks,
        device_params=order,
        window_params=source.window_params,
        _parameters=tuple(specs),
        _remote=remote,
        _mixed=source.mixed,
        protocols=source.protocols,
        _signals=source.signal_params,
        _zeros=source.zero_params,
        lanes=source.lanes,
    )
    if not mc2:
        if invoke is None:
            raise ValueError("AIV kernels require a host callable")
        return AivCommKernel(invoke=invoke, **common)

    from .codegen import compile_device

    scalars = {name: dtype for name, shape, dtype in specs if not shape}
    return Mc2Kernel(
        invoke=None,
        source=source,
        binary=bytes(compile_device(source)),
        scalar_types=tuple(scalars.get(name) for name in order) if scalars else (),
        **common,
    )
