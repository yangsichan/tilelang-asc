import importlib
import io
import subprocess
from types import SimpleNamespace

import pytest

from tvm.target import Target

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend import target as ascend_target
from tilelang.backend.module import create_backend_context
from tilelang.contrib import bisheng
from tilelang.jit.adapter import libgen
from tilelang.jit import kernel as jit_kernel
from tilelang.transform import PassConfigKey


def test_target_npu_arch_priority(monkeypatch):
    monkeypatch.setattr(ascend_target, "_device_soc", lambda: "Ascend960")
    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-3510")
    for spec, expected in [
        ({"kind": "ascend", "arch": "dav-3510", "mcpu": "dav-920r1"}, "dav-3510"),
        ({"kind": "ascend", "mcpu": "dav-920r1"}, "dav-920r1"),
        ({"kind": "ascend", "arch": "dav-9201"}, "dav-920r1"),
        ({"kind": "ascend", "mcpu": "dav-9201"}, "dav-920r1"),
        ("ascend", "dav-3510"),
    ]:
        target = create_backend_context(spec).target
        assert target.attrs["arch"] == bisheng.get_target_npu_arch(target) == expected

    monkeypatch.delenv("ASCEND_NPU_ARCH")
    assert create_backend_context("ascend").target.attrs["arch"] == "dav-920r1"
    monkeypatch.setattr(ascend_target, "_device_soc", lambda: "Ascend950PR_9589")
    assert create_backend_context("ascend").target.attrs["arch"] == "dav-3510"


@pytest.mark.parametrize("attr, value, count", [("arch", "Ascend950", 2), ("arch", "Ascend960", 1), ("mcpu", "dav-9201", 1)])
def test_explicit_target_context_selects_aiv_count(monkeypatch, attr, value, count):
    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-3510" if count == 1 else "dav-920r1")
    with create_backend_context(Target({"kind": "ascend", attr: value})).target:
        assert ascend_target.current_aiv_count() == count
        assert ascend_target.ss_capacity() == (2048 if count == 1 else 3072)


@pytest.mark.parametrize("device", [None, "unknown"])
def test_offline_default_and_unrecognized_device(monkeypatch, device):
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    monkeypatch.setattr(ascend_target, "_device_soc", lambda: device)
    if device is None:
        assert create_backend_context("ascend").target.attrs["arch"] == "dav-3510"
    else:
        with pytest.raises(ValueError, match="ASCEND_NPU_ARCH"):
            create_backend_context("ascend")
    monkeypatch.setenv("ASCEND_NPU_ARCH", "unknown")
    with pytest.raises(ValueError, match="ASCEND_NPU_ARCH"):
        create_backend_context("ascend")
    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-9201")
    assert create_backend_context("ascend").target.attrs["arch"] == "dav-920r1"


@pytest.mark.parametrize("supported", ["dav-9201", "dav-920r1", None])
def test_a6_bisheng_arch_probe(monkeypatch, tmp_path, supported):
    compiler = str(tmp_path / "bisheng")
    calls = []

    def fake_run(command, **kwargs):
        assert command[0] == compiler and "--cce-aicore-only" in command
        arch = next(flag.split("=", 1)[1] for flag in command if flag.startswith("--npu-arch="))
        calls.append(arch)
        return subprocess.CompletedProcess(command, 0 if arch == supported else 1, stdout="unsupported")

    monkeypatch.setattr(bisheng, "find_bisheng_path", lambda: compiler)
    monkeypatch.setattr(bisheng.subprocess, "run", fake_run)
    assert "--npu-arch=dav-3510" in bisheng.get_bisheng_compile_options("dav-3510")
    assert calls == []

    if supported is None:
        with pytest.raises(RuntimeError, match="does not support the tested A6 architectures"):
            bisheng.get_bisheng_compile_options("dav-9201")
        assert calls == ["dav-9201", "dav-920r1"]
    else:
        flags = bisheng.get_bisheng_compile_options("dav-9201")
        assert f"--npu-arch={supported}" in flags
        assert "-D__BISHENG_CCEC__" in flags
        assert calls == (["dav-9201"] if supported == "dav-9201" else ["dav-9201", "dav-920r1"])
        before = list(calls)
        assert bisheng.get_bisheng_compile_options("dav-920r1") == flags
        assert calls == before


@pytest.mark.parametrize("autotune", [False, True])
def test_jit_reuses_kernels_only_for_the_resolved_arch(monkeypatch, autotune):
    compiled = []

    def compile_source(func, *, target, **kwargs):
        compiled.append(target.attrs["arch"])
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source

    monkeypatch.setattr(importlib.import_module("tilelang.jit"), "compile", compile_source)

    @tilelang.jit(target="ascend")
    def kernel(n):
        @T.prim_func
        def main(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
            with T.MixedKernel(1):
                ub = T.alloc_shared((n,), "float32")
                T.copy(A, ub)
                T.copy(ub, B)

        return main

    if autotune:
        from tilelang.autotuner.tuner import AutoTuneImpl, AutoTuner

        cache_keys = []

        def tune(self, *args, **kwargs):
            target = self.compile_args.target
            cache_keys.append(self.generate_cache_key({}, {}))
            count = 1 if target.attrs["arch"] == "dav-920r1" else 2
            with monkeypatch.context() as env:
                env.setenv("ASCEND_NPU_ARCH", "dav-3510" if count == 1 else "dav-920r1")
                func = self.jit_elaborate()
                assert f"__mix__(1, {count})" in tilelang.lower(func, target=target, enable_device_compile=False).kernel_source
                return SimpleNamespace(kernel=self.jit_compile(), config={})

        monkeypatch.setattr(AutoTuner, "run", tune)
        kernel = AutoTuneImpl(jit_impl=kernel, configs=[{}])

    for arch, count in [("dav-3510", 2), ("dav-9201", 1), ("dav-920r1", 1), ("dav-3510", 2)]:
        monkeypatch.setenv("ASCEND_NPU_ARCH", arch)
        assert f"__mix__(1, {count})" in kernel(64)
    assert compiled == ["dav-3510", "dav-920r1"]
    if autotune:
        assert len(cache_keys) == 2 and cache_keys[0] != cache_keys[1]


@pytest.mark.parametrize(
    "configured_flags",
    [None, "-mllvm -cce-aicore-dcpreload-args=false -include configured_header.h"],
    ids=["no-configured-flags", "configured-flags"],
)
@pytest.mark.parametrize(
    "compile_flags",
    [
        None,
        ["-mllvm", "-cce-aicore-dcpreload-args=true", "-mllvm", "-inline-threshold=128", "-include", "explicit_header.h"],
    ],
    ids=["no-explicit-flags", "explicit-flags"],
)
@pytest.mark.parametrize("via_jit", [False, True], ids=["direct", "jit"])
def test_cython_compile_preserves_target_and_options(monkeypatch, tmp_path, configured_flags, compile_flags, via_jit):
    source_path = tmp_path / "kernel.asc"
    captured_command = []

    class SourceFile(io.StringIO):
        name = str(source_path)

    source_file = SourceFile()

    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-3510")
    monkeypatch.setattr(bisheng, "find_bisheng_path", lambda: "bisheng")
    monkeypatch.setattr(bisheng, "_resolve_a6_bisheng_arch", lambda path: "dav-9201")
    monkeypatch.setattr(
        libgen.tempfile,
        "NamedTemporaryFile",
        lambda **kwargs: source_file,
    )

    def fake_run(command, **kwargs):
        captured_command.extend(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(libgen.subprocess, "run", fake_run)

    target = Target({"kind": "ascend", "arch": "dav-920r1"})
    pass_configs = {PassConfigKey.TL_DEVICE_COMPILE_FLAGS: configured_flags}
    source = 'extern "C" void kernel() {}'

    def compile_library(**kwargs):
        generator = libgen.LibraryGenerator(kwargs["target"])
        generator.assign_pass_configs(kwargs["pass_configs"])
        generator.assign_compile_flags(kwargs["compile_flags"])
        generator.update_lib_code(kwargs["device_kernel_source"])
        generator.compile_lib()
        return generator

    if via_jit:
        kernel = object.__new__(jit_kernel.JITKernel)
        kernel.target = target
        kernel.target_host = None
        kernel.execution_backend = "cython"
        kernel.verbose = False
        kernel.pass_configs = pass_configs
        kernel.compile_flags = compile_flags
        artifact = SimpleNamespace(params=[], host_mod=None, device_mod=None, kernel_source=source)
        monkeypatch.setattr(kernel, "_compile_artifact", lambda *args: artifact)
        monkeypatch.setattr(jit_kernel, "CythonKernelAdapter", compile_library)
        kernel._compile_and_create_adapter(SimpleNamespace(attrs={"global_symbol": "kernel"}), [])
    else:
        compile_library(target=target, pass_configs=pass_configs, compile_flags=compile_flags, device_kernel_source=source)

    assert [option for option in captured_command if option.startswith("--npu-arch=")] == ["--npu-arch=dav-9201"]

    expected_llvm_options = ["-cce-aicore-dcpreload-args=false"]
    if configured_flags is not None:
        expected_llvm_options.append("-cce-aicore-dcpreload-args=false")
    if compile_flags is not None:
        expected_llvm_options.extend(["-cce-aicore-dcpreload-args=true", "-inline-threshold=128"])
    llvm_pairs = [captured_command[index : index + 2] for index, option in enumerate(captured_command) if option == "-mllvm"]
    assert llvm_pairs == [["-mllvm", option] for option in expected_llvm_options]

    expected_headers = []
    if configured_flags is not None:
        expected_headers.append("configured_header.h")
    if compile_flags is not None:
        expected_headers.append("explicit_header.h")
    include_pairs = [captured_command[index : index + 2] for index, option in enumerate(captured_command) if option == "-include"]
    assert include_pairs == [["-include", header] for header in expected_headers]
