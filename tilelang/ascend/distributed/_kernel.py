"""AIV communication and MC2 kernel definitions and builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

_MAX_PARAMS = 16
_DTYPES = {"float32", "int32", "float16", "bfloat16", "uint64"}


@dataclass(frozen=True, eq=False)
class AivCommKernel:
    """Compiled kernel with explicit AIV communication over UB_MEM, UB_CTP or both."""

    symbol: str
    mesh_shape: tuple[int, ...]
    blocks: int
    device_params: tuple[str, ...]
    window_params: tuple[int, ...]
    _binary: bytes = field(repr=False)
    # (name, shape, dtype) triples in original DSL parameter order.
    _parameters: tuple
    _remote: frozenset[str]
    _mixed: bool
    protocols: tuple[str, ...] = ("ub_mem",)
    _plan: tuple = ()
    _signals: tuple = ()
    _zeros: tuple = ()
    lanes: int = 1

    def dump_plan(self):
        """Static sites before control flow expansion, not dynamic invocation counts."""
        return dict(
            protocols=self.protocols,
            blocks=self.blocks,
            mixed=self._mixed,
            operations=self._plan,
            lanes=self.lanes if "ub_ctp" in self.protocols else 0,
            comm_workspace_bytes=512 if "ub_ctp" in self.protocols else 0,
            waits=tuple(op for op in self._plan if op in {"drain", "wait_until"}),
            explicit_commits=sum(op == "commit" for op in self._plan),
        )


def _build_aiv_comm_kernel(func, source):
    """Build a kernel with explicit AIV communication in the original DSL argument order."""
    from .codegen import compile_device

    specs = []
    for p in func.params:
        if p not in func.buffer_map:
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
    if not 1 <= len(specs) <= _MAX_PARAMS or len(order) != len(specs) or len(set(order)) != len(order) or set(order) != {p[0] for p in specs}:
        raise ValueError("Cannot map the original buffers to the device ABI")
    if not source.remote_params or not set(source.remote_params).issubset(source.window_params):
        raise ValueError("Expected compiler-identified remote windows")
    remote = frozenset(order[i] for i in source.remote_params)
    binary = bytes(compile_device(source))
    if len(binary) < 64 or binary[:6] != b"\x7fELF\x02\x01" or binary[16:18] != b"\x02\x00":
        raise ValueError("Expected an executable little-endian AIBIN")
    return AivCommKernel(
        source.symbol,
        source.mesh_shape,
        source.blocks,
        order,
        source.window_params,
        binary,
        tuple(specs),
        remote,
        source.mixed,
        protocols=source.protocols,
        _plan=source.plan,
        _signals=source.signal_params,
        _zeros=source.zero_params,
        lanes=source.lanes,
    )


@dataclass(frozen=True, eq=False)
class Mc2Kernel:
    """Device code and static communication requirements, independent of a session."""

    source: object
    binary: bytes
    params: tuple


def _build_mc2_kernel(func, source):
    from .codegen import compile_device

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
    if len(params) != len(source.device_params) or set(source.device_params) != {p[0] for p in params}:
        raise ValueError("Cannot map MC2 arguments to the device ABI")
    return Mc2Kernel(source, bytes(compile_device(source)), tuple(params))
