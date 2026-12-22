from __future__ import annotations

import os

from tvm.target import Target

from tilelang.backend.target import (
    TargetLike,
    register_target_detector,
    register_target_execution_normalizer,
    register_target_normalizer,
)


A5_ARCH = "dav-3510"
A6_ARCH = "dav-920r1"


def _device_soc() -> str | None:
    """Read the active device without switching devices or managing ACL state."""
    try:
        import torch_npu

        from tilelang.carver.arch.driver.ascend_driver import get_device_name

        if torch_npu.npu.is_available():
            name = get_device_name(torch_npu.npu.current_device())
            if name:
                return name
    except (ImportError, RuntimeError, AttributeError, OSError):
        pass
    try:
        import acl

        return acl.get_soc_name()
    except (ImportError, RuntimeError, AttributeError, OSError):
        return None


def resolve_npu_arch(arch: str | None = None) -> str:
    """Map an explicit Bisheng architecture or a runtime SoC to a compiler target."""
    value = arch or os.environ.get("ASCEND_NPU_ARCH") or _device_soc()
    name = str(value or "").strip().lower()
    if not value:
        # Preserve the original A5 default for offline compilation.
        return A5_ARCH
    if name == "dav-9201":
        return A6_ARCH
    for soc, compiler_arch in (("ascend950", A5_ARCH), ("ascend960", A6_ARCH)):
        if name == compiler_arch or (name.startswith(soc) and not name[len(soc) : len(soc) + 1].isdigit()):
            return compiler_arch
    raise ValueError(f"Unknown Ascend device {value!r}. Specify Target arch or ASCEND_NPU_ARCH ({A5_ARCH}, {A6_ARCH} or dav-9201).")


def resolve_ascend_target(target: Target) -> Target:
    arch = resolve_npu_arch(target.attrs.get("arch") or target.attrs.get("mcpu"))
    if target.attrs.get("arch") == arch:
        return target
    return Target({**dict(target.export()), "arch": arch})


def current_aiv_count() -> int | None:
    """Unbound PrimFuncs defer the default count to RewriteDualCopy."""
    target = Target.current(allow_none=True)
    if target is None or not target_is_plain_ascend(target):
        return None
    arch = target.attrs.get("arch") or target.attrs.get("mcpu")
    if arch in (A6_ARCH, "dav-9201"):
        return 1
    return 2 if arch == A5_ARCH else None


def ss_capacity() -> int:
    # Unbound IR is checked again against the final target during lowering.
    return 2048 if current_aiv_count() == 1 else 3072


def _target_ffi_api():
    from tilelang import _ffi_api

    return _ffi_api


def _make_ascend_target(target_dict: dict | None = None) -> Target:
    target_dict = dict(target_dict or {})
    target_dict["kind"] = "ascend"
    return Target(target_dict)


def _with_pto_key(target: Target) -> Target:
    target_dict = dict(target.export())
    # The native kind supplies Ascend semantics; "pto" selects PTO codegen,
    # while "ascend" preserves the target kind's default feature key.
    target_dict["keys"] = list(dict.fromkeys(["pto", *target_dict.get("keys", ()), "ascend"]))
    return Target(target_dict)


def _make_pto_target() -> Target:
    return _with_pto_key(_make_ascend_target())


def target_is_ascend(target: Target) -> bool:
    """Return whether *target* uses the Ascend architecture."""
    return _target_ffi_api().TargetIsAscend(target)


def target_is_pto(target: Target) -> bool:
    """Return whether *target* selects PTO within the Ascend architecture."""
    return target_is_ascend(target) and "pto" in target.keys


def target_is_plain_ascend(target: Target) -> bool:
    """Return whether *target* selects AscendC rather than PTO codegen."""
    return target_is_ascend(target) and "pto" not in target.keys


def check_ascend_availability() -> bool:
    try:
        import torch

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def _detect_ascend_target() -> Target | None:
    if check_ascend_availability():
        return _make_ascend_target()
    return None


def normalize_ascend_target(target: TargetLike) -> Target | None:
    if not isinstance(target, str) or target.strip() != "ascend":
        return None

    try:
        return _make_ascend_target()
    except Exception:
        return None


def normalize_pto_target(target: TargetLike) -> Target | None:
    if not isinstance(target, str) or target.strip() != "pto":
        return None

    try:
        return _make_pto_target()
    except Exception:
        return None


def normalize_pto_execution_target(target: Target, execution_backend: str | None) -> Target | None:
    """Select the PTO target variant for an explicit PTO execution backend."""

    if execution_backend is None or str(execution_backend).lower() != "pto":
        return None
    if not target_is_ascend(target):
        return None
    if target_is_pto(target):
        return target
    return _with_pto_key(target)


def normalize_ascend_execution_target(target: Target, execution_backend: str | None) -> Target | None:
    if not target_is_plain_ascend(target):
        return None
    return resolve_ascend_target(target)


def normalize_asc_target(target: TargetLike) -> Target | None:
    """Accept ``asc`` as the concise name for the AscendC backend."""
    if isinstance(target, str) and target.strip() == "asc":
        return normalize_ascend_target("ascend")
    return None


register_target_detector("ascend", _detect_ascend_target, override=True)
register_target_normalizer("ascend", normalize_ascend_target, override=True)
register_target_normalizer("asc", normalize_asc_target, override=True)
register_target_normalizer("pto", normalize_pto_target, override=True)
register_target_execution_normalizer("pto", normalize_pto_execution_target, override=True)
register_target_execution_normalizer("ascend", normalize_ascend_execution_target, override=True)
