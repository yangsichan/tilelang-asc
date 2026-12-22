"""Ascend-specific full-kernel cache layouts."""

from tilelang.cache.kernel_cache import KernelCache
from tilelang.contrib import bisheng
from tilelang.jit.adapter.cython.kernel_cache import CythonKernelCache
from tilelang.jit.adapter.kernel_cache import TVMFFIKernelCache


class AscendDistributedKernelCache(KernelCache):
    """Keep unbound distributed JIT kernels in memory, including their communication plans."""

    _instance = None
    supports_disk_cache = False

    def _generate_key(self, *, target, toolchain, **kwargs):
        # A plain Ascend target can inherit its architecture from ASCEND_NPU_ARCH.
        stamp = {**toolchain, "npu_arch": bisheng.get_target_npu_arch(target)}
        return super()._generate_key(target=target, toolchain=stamp, **kwargs)


class AscendTVMFFIKernelCache(TVMFFIKernelCache):
    """Use source suffixes that describe the exported Ascend artifacts."""

    _instance = None
    device_kernel_path = "device_kernel.asc"
    host_kernel_path = "host_kernel.c"


class AscendCythonKernelCache(CythonKernelCache):
    """Cache the Bisheng device and combined launcher sources as AscendC."""

    _instance = None
    device_kernel_path = "device_kernel.asc"
    host_kernel_path = "host_kernel.asc"


class PTOTVMFFIKernelCache(TVMFFIKernelCache):
    """Use source suffixes that describe the exported PTO artifacts."""

    _instance = None
    device_kernel_path = "device_kernel.ptodsl.py"
    host_kernel_path = "host_kernel.c"
