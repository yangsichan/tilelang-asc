"""JIT adapter for the Ascend Jetty launch-record ABI."""

from __future__ import annotations

from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.base import BaseKernelAdapter


class JettyKernelAdapter(BaseKernelAdapter):
    """Keep the device image unbound so multiple communication domains can reuse it."""

    def __init__(self, jetty_kernel, source, prim_func):
        self.jetty_kernel = jetty_kernel
        self._source = source.source
        buffers = [prim_func.buffer_map[p] for p in prim_func.params]
        positions = {buf.name: i for i, buf in enumerate(buffers)}
        self._device_order = tuple(positions[name] for name in source.device_params)
        super().__init__(None, [KernelParam.from_buffer(buf) for buf in buffers], None)

    def order_windows(self, windows):
        """Map public PrimFunc arguments to the exported device parameter order."""
        if len(windows) != len(self._device_order):
            raise ValueError(f"Expected {len(self._device_order)} Jetty windows, got {len(windows)}")
        return tuple(windows[i] for i in self._device_order)

    @classmethod
    def compile(cls, func, *, backend_context, out_idx, pass_configs, compile_flags):
        from tvm import transform

        from tilelang.ascend.distributed._jetty import _build_jetty
        from tilelang.contrib.bisheng import get_target_npu_arch
        from tilelang.transform import PassConfigKey

        if out_idx is not None and out_idx != []:
            raise ValueError("Jetty requires explicit communication windows and does not support out_idx")
        if compile_flags or pass_configs.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS):
            raise ValueError("Jetty currently uses fixed Bisheng options and does not accept compile_flags")
        if get_target_npu_arch(backend_context.target) != "dav-3510":
            raise ValueError("The Jetty exporter currently targets dav-3510")
        config = dict(pass_configs)
        experimental = config.pop(PassConfigKey.TL_ASCEND_EXPERIMENTAL_JETTY, False)
        if not isinstance(experimental, bool):
            raise ValueError("tl.ascend.experimental_jetty must be a bool")
        with transform.PassContext(opt_level=3, config=config):
            image, source = _build_jetty(func, experimental=experimental, backend_context=backend_context)
        return cls(image, source, func)

    def _convert_torch_func(self):
        def launch(*args, **kwargs):
            raise TypeError("Submit Jetty kernels with dist.launch(kernel, *windows, ctx=ctx)")

        return launch

    def get_kernel_source(self, kernel_only=True):
        return self._source

    def get_host_source(self):
        return ""
