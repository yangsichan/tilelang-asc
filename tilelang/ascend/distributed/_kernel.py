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
    scalar_types: tuple = ()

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


@dataclass(frozen=True, eq=False, kw_only=True)
class Mc2Kernel(AivCommKernel):
    """An ordinary distributed image with an additional collective task plan."""

    source: object

    @property
    def write_tasks(self):
        return self.source.plan.count("mc2_all_to_all_v_write")

    @property
    def binary(self):
        return self._binary

    @property
    def params(self):
        return self._parameters


def build_distributed_kernel(func, source):
    """One argument map and one image for AIV, MC2 and combined kernels."""
    from .codegen import compile_device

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
    binary = bytes(compile_device(source))
    if not mc2 and (len(binary) < 64 or binary[:6] != b"\x7fELF\x02\x01" or binary[16:18] != b"\x02\x00"):
        raise ValueError("Expected an executable little-endian AIBIN")
    cls = Mc2Kernel if mc2 else AivCommKernel
    scalars = {name: dtype for name, shape, dtype in specs if not shape}
    return cls(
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
        _plan=source.aiv_plan if mc2 else source.plan,
        _signals=source.signal_params,
        _zeros=source.zero_params,
        lanes=source.lanes,
        scalar_types=tuple(scalars.get(name) for name in order) if scalars else (),
        **({"source": source} if mc2 else {}),
    )
