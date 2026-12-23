"""Ascend-specific full-kernel cache layouts."""

import json
import os
from dataclasses import asdict

from tilelang.cache.kernel_cache import KernelCache
from tilelang.contrib import bisheng
from tilelang.jit.adapter.cython.kernel_cache import CythonKernelCache
from tilelang.jit.adapter.kernel_cache import TVMFFIKernelCache


class _AscendDistributedCacheMixin:
    """Include the NPU architecture in distributed cache keys and persist static communication metadata."""

    def _generate_key(self, func, *args, **kwargs):
        if getattr(func, "attrs", None) and "tl.distributed.mesh_shape" in func.attrs:
            # Plain Ascend targets can inherit the actual arch from ASCEND_NPU_ARCH.
            arch = bisheng.get_target_npu_arch(kwargs["target"])
            kwargs["toolchain"] = {**(kwargs.get("toolchain") or {}), "npu_arch": arch}
        return super()._generate_key(func, *args, **kwargs)

    def _save_kernel_source_code_to_disk(self, kernel, cache_path, verbose=False):
        super()._save_kernel_source_code_to_disk(kernel, cache_path, verbose)
        source = getattr(kernel.artifact, "communication", None)
        if source is not None:
            data = asdict(source)
            del data["source"]  # Already stored in device_kernel.asc.
            self._safe_write_file(os.path.join(cache_path, "communication.json"), "w", lambda file: json.dump(data, file))

    def _get_required_files(self, cache_path):
        paths = super()._get_required_files(cache_path)
        metadata = os.path.join(cache_path, "communication.json")
        if os.path.isfile(metadata):
            paths.append(metadata)
        return paths


class AscendMc2KernelCache(_AscendDistributedCacheMixin, KernelCache):
    """MC2 sessions launch a cached AIBIN instead of a host library."""

    _instance = None
    supports_disk_cache = False


class AscendTVMFFIKernelCache(_AscendDistributedCacheMixin, TVMFFIKernelCache):
    """Use source suffixes that describe the exported Ascend artifacts."""

    _instance = None
    device_kernel_path = "device_kernel.asc"
    host_kernel_path = "host_kernel.c"


class AscendCythonKernelCache(_AscendDistributedCacheMixin, CythonKernelCache):
    """Cache the Bisheng device and combined launcher sources as AscendC."""

    _instance = None
    device_kernel_path = "device_kernel.asc"
    host_kernel_path = "host_kernel.asc"


class PTOTVMFFIKernelCache(TVMFFIKernelCache):
    """Use source suffixes that describe the exported PTO artifacts."""

    _instance = None
    device_kernel_path = "device_kernel.ptodsl.py"
    host_kernel_path = "host_kernel.c"
