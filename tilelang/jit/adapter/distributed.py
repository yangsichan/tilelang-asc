"""Adapt an AIV communication or MC2 device image to the existing Ascend Host runtime."""

from functools import partial

from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed._kernel import _build_aiv_comm_kernel, _build_mc2_kernel
from tilelang.ascend.distributed.codegen import DistributedArtifact, lower_distributed
from tilelang.contrib.bisheng import get_target_npu_arch
from tilelang.jit.adapter.base import BaseKernelAdapter
from tilelang.transform import PassConfigKey


def prepare_lowering(target, pass_configs):
    """Consume the static engine choice before entering TVM's PassContext."""
    if get_target_npu_arch(target) != "dav-3510":
        raise ValueError("The distributed compiler currently targets dav-3510")
    if pass_configs.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS):
        raise ValueError("Distributed kernels use fixed Bisheng options and do not support compile_flags")
    engine = pass_configs.pop(PassConfigKey.TL_ASCEND_MC2_ENGINE, None)
    if engine not in (None, "ccu", "aicpu_ts"):
        raise ValueError("tl.ascend.mc2_engine must be ccu or aicpu_ts")
    backend = "aiv_comm" if engine is None else "mc2_" + engine
    return partial(lower_distributed, backend=backend)


class DistributedKernelAdapter(BaseKernelAdapter):
    """Retain the unbound image. Both runtimes already accept DSL argument order."""

    def __init__(self, func, artifact: DistributedArtifact):
        self._kernel_source = artifact.kernel_source
        source = artifact.communication
        if source.backend == "aiv_comm":
            self.kernel = _build_aiv_comm_kernel(func, source)
        else:
            self.kernel = _build_mc2_kernel(func, source)
        super().__init__(None, artifact.params, None)

    def get_kernel_source(self, kernel_only=True):
        return self._kernel_source

    def _convert_torch_func(self):
        return partial(dist.launch, self.kernel)
