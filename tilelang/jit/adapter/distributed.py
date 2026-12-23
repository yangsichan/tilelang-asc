"""Bind Ascend communication resources to the selected JIT callable."""

import ctypes
import json
from pathlib import Path

from tvm import runtime, tirx
from tvm_ffi import use_raw_stream

from tilelang.ascend.distributed._kernel import build_distributed_kernel
from tilelang.ascend.distributed.codegen import DistributedArtifact, DistributedSource
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.base import BaseKernelAdapter


def restore_artifact(lib_path, device_source, params, context):
    """Restore static communication information without lowering or binding a rank."""
    data = json.loads(Path(lib_path).with_name("communication.json").read_text())
    text = device_source.text if device_source.text is not None else Path(device_source.path).read_text()
    source = DistributedSource(source=text, **{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})
    return DistributedArtifact(None, None, params, text, target=context.target, target_host=context.target_host, communication=source)


def adapter_signature(func, params):
    """The private record argument is not part of JITKernel.params."""
    record = tirx.Var("tl_dist_record", "int64")
    entry = tirx.PrimFunc([*func.params, record], func.body, func.ret_type, func.buffer_map, func.attrs, func.span)
    return entry, [*params, KernelParam.from_var(record)]


def bind_aiv_call(func, source, adapter: BaseKernelAdapter, backend: str):
    """Submit checked device addresses on the stream that owns this rank."""
    if backend == "tvm_ffi":
        device_type = adapter.target.get_target_device_type()

        def invoke(device, stream, pointers, record):
            with use_raw_stream(runtime.device(device_type, device), stream):
                adapter.func(*(ctypes.c_void_p(ptr) for ptr in pointers), record)
    elif backend == "cython":

        def invoke(device, stream, pointers, record):
            adapter.func(*pointers, record, stream=stream, skip_tensor_validation=True)
    else:
        raise ValueError(f"Unsupported Ascend communication execution backend: {backend}")

    return build_distributed_kernel(func, source, invoke=invoke)


class Mc2KernelAdapter(BaseKernelAdapter):
    """Submit the AIBIN through the MC2 runtime selected by the caller's context."""

    def __init__(self, func, artifact, compile_flags=None):
        self._kernel_source = artifact.kernel_source
        self.kernel = build_distributed_kernel(func, artifact.communication, compile_flags=compile_flags)
        super().__init__(artifact.host_mod, artifact.params, None)

    def get_host_source(self):
        # MC2 submits the device image directly, so only the host IR is available.
        return str(self.mod)

    def get_kernel_source(self, kernel_only=True):
        return self._kernel_source

    def _convert_torch_func(self):
        return self.kernel
