"""Ascend 950 JIT code generation for explicit AIV communication and MC2."""

from dataclasses import dataclass
from math import prod
from pathlib import Path

import tvm
from tvm import tirx

from tilelang.ascend.backend import _compile_aibin_with_cache
from tilelang.ascend.transform.distributed_mc2 import Mc2Task, describe_mc2_tasks, prepare_mc2_owner, verify_mc2_protocol
from tilelang.ascend.transform.distributed import _name, has_distributed_calls
from tilelang.ascend.transform.distributed_v3 import prepare_aiv_comm
from tilelang.backend.module import BackendContext, create_backend_context
from tilelang.contrib import bisheng
from tilelang.engine.lower import _prepare_device_codegen_mod, host_codegen, lower_to_host_device_ir
from tilelang.engine.param import CompiledArtifact
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.transform import PassConfigKey


@dataclass(frozen=True)
class DistributedSource:
    source: str
    symbol: str
    # Device parameter order, NOT the DSL/host function argument order.
    device_params: tuple[str, ...]
    window_params: tuple[int, ...]
    backend: str
    target_arch: str
    blocks: int = 1
    mesh_shape: tuple[int, ...] = ()
    remote_params: tuple[int, ...] = ()
    mixed: bool = False
    protocols: tuple[str, ...] = ("ub_mem",)
    plan: tuple[str, ...] = ()
    signal_params: tuple[int, ...] = ()
    zero_params: tuple[int, ...] = ()
    lanes: int = 1
    mc2_tasks: tuple[Mc2Task, ...] = ()
    aiv_plan: tuple[str, ...] = ()

    def dump_plan(self):
        """Summarize static AIV sites, including those in a kernel with MC2 tasks."""
        operations = self.aiv_plan if self.mc2_tasks else self.plan
        return dict(
            protocols=self.protocols,
            blocks=self.blocks,
            mixed=self.mixed,
            operations=operations,
            lanes=self.lanes if "ub_ctp" in self.protocols else 0,
            comm_workspace_bytes=512 if "ub_ctp" in self.protocols else 0,
            waits=tuple(op for op in operations if op in {"drain", "wait_until"}),
            explicit_commits=sum(op == "commit" for op in operations),
        )


@dataclass(kw_only=True)
class DistributedArtifact(CompiledArtifact):
    """Split IR plus the static communication plan. No group, stream or device buffers."""

    communication: DistributedSource


def export_source(func: tirx.PrimFunc, *, backend: str = "aiv_comm") -> DistributedSource:
    """Inspect JIT source and communication requirements without compiling a device image."""
    context = create_backend_context("ascend", None, "tvm_ffi")
    return lower_distributed(func, context, backend=backend).communication


def _assign_mc2_owner(kernel, owner):
    """Place the guarded logical block on HCCL's physical AIV 0."""
    kernel = kernel.with_attr("tl.distributed.mc2_single_issuer", 1)
    if owner == 0:
        return kernel

    def remap(node):
        if node.attr_key != "thread_extent" or node.node.thread_tag != "blockIdx.x":
            return None
        physical = node.node.var
        logical = tirx.Var("tl_logical_bx", physical.dtype)
        zero = tirx.const(0, physical.dtype)
        chosen = tirx.const(owner, physical.dtype)
        swap = tirx.Select(physical == zero, chosen, tirx.Select(physical == chosen, zero, physical))
        # Swap across the whole grid, including AIC, AIV, VF captures and SQ
        # lanes. The SDK still reads the unmodified hardware block index.
        body = tirx.stmt_functor.substitute(node.body, {physical: logical})
        body = tirx.SeqStmt([tirx.Bind(logical, swap), body])
        return tirx.AttrStmt(node.node, node.attr_key, node.value, body)

    return kernel.with_body(tirx.stmt_functor.ir_transform(kernel.body, None, remap, ["tirx.AttrStmt"]))


def lower_distributed(
    func: tirx.PrimFunc,
    context: BackendContext,
    *,
    backend: str,
    runtime_only: bool = False,
    enable_host_codegen: bool = False,
    enable_device_compile: bool = False,
) -> DistributedArtifact:
    """Lower once using the caller's target and pass context."""
    if not isinstance(func, tirx.PrimFunc):
        raise ValueError("Expected one distributed PrimFunc")
    mc2 = {"mc2_aicpu_ts": "aicpu_ts", "mc2_ccu": "ccu"}.get(backend)
    if not mc2 and backend != "aiv_comm":
        raise ValueError(f"Unknown distributed backend: {backend}")
    target_arch = bisheng.get_target_npu_arch(context.target)
    if target_arch != "dav-3510":
        raise ValueError("The distributed compiler currently targets dav-3510")
    shape = tuple(int(v) for v in (func.attrs.get("tl.distributed.mesh_shape", ()) if func.attrs else ()))
    world = prod(shape)
    if not 1 <= len(shape) <= 2 or min(shape) < 1 or not 2 <= world < 2**31:
        raise ValueError("Expected T.Kernel or T.MixedKernel with explicit mesh= and at least 2 ranks within int32 range")
    if not has_distributed_calls(func):
        raise ValueError("Expected a distributed kernel with communication operations")

    with context.target:
        host, device, params, target, target_host = lower_to_host_device_ir(func, context, runtime_only)
        device = _prepare_device_codegen_mod(device)
        if len(device.functions) != 1:
            raise ValueError("Distributed JIT requires one split device kernel")
        [(gvar, kernel)] = device.functions.items()
        owner = None
        if mc2:
            kernel, owner = prepare_mc2_owner(kernel)
        # The trailing launch record is internal, outside both user parameter tables.
        arguments = kernel.params[:-1]
        window_params, remote_params = set(), set()
        signals, zeros = set(), set()
        mc2_tasks = ()
        aiv_ops = set()

        indices = {param: i for i, param in enumerate(arguments)}

        def param_index(region):
            base = region.args[0]
            if base not in indices:
                raise ValueError("Mesh regions must use a kernel parameter")
            return indices[base]

        def visit(node):
            name = _name(node)
            if name.startswith("mc2_") and not mc2:
                raise ValueError("MC2 operations require an explicit MC2 backend")
            if name == "remote":
                remote_params.add(param_index(node.args[0]))
            if name.startswith("v3_"):
                aiv_ops.add(name)
                # MC2 arguments have their own GM table. Register only the
                # windows used by AIV, even when an operand serves both.
                window_params.update(param_index(arg) for arg in node.args if _name(arg) == "region")
            if name in {"v3_poll", "v3_read_signal"}:
                signals.add(param_index(node.args[0]))
            elif name == "v3_write_notify":
                signals.add(param_index(node.args[4].args[0]))
            elif name == "v3_write_value" and isinstance(node.args[3], tirx.IntImm) and int(node.args[3]) == 0:
                zeros.add(param_index(node.args[2].args[0]))

        tirx.stmt_functor.post_order_visit(kernel.body, visit)
        window_params.update(remote_params)
        if signals & zeros:
            raise ValueError("Signal epochs must be nonzero")
        protocols, aiv_plan, lanes = (), (), 1
        if aiv_ops or not mc2:
            kernel, protocols, aiv_plan, lanes = prepare_aiv_comm(kernel)
            if not aiv_plan:
                raise ValueError("Expected an explicit AIV communication operation")
        plan = aiv_plan
        if mc2:
            # Only collective tasks consume MC2 tiling records.
            prepares = verify_mc2_protocol(kernel.body, world)
            mc2_tasks = describe_mc2_tasks(
                prepares, indices, func, world=world, engine=mc2, cann_version=bisheng.get_cann_version(bisheng.get_cann_home())
            )
            plan = tuple(task.name for task in mc2_tasks)
            # AICPU SetCcTilingV2 searches only HCCL_ALG_SUPPORT_NUM offsets.
            if mc2 == "aicpu_ts" and len(plan) > 2:
                raise ValueError("MC2 AICPU supports up to 2 tiling records in one launch")
            if mc2 != "ccu" and "mc2_all_to_all_v_write" in plan:
                raise NotImplementedError("MC2 window writes require CCU on Ascend 950")
            if owner is not None:
                kernel = _assign_mc2_owner(kernel, owner)
            kernel = kernel.with_attr("tl.distributed.mc2", mc2)
            kernel = kernel.with_attr("tl.distributed.tasks", len(mc2_tasks))

        kernel = kernel.with_attr("tl.distributed.world_size", world)
        blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
        if "ub_ctp" in protocols:
            kernel = kernel.with_attr("tl.distributed.ctp_lanes", lanes)
        device = tvm.IRModule({gvar: kernel})
        # The MC2 runtime consumes a standalone AIBIN even for kernels with AIV communication.
        if enable_device_compile and not mc2:
            current = tvm.transform.PassContext.current()
            cfg = dict(current.config)
            flags = bisheng.normalize_options(cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS))
            cfg[PassConfigKey.TL_DEVICE_COMPILE_FLAGS] = [*compile_options(backend, protocols), *flags]
            with tvm.transform.PassContext(opt_level=current.opt_level, config=cfg):
                module = context.codegen_device(device, compile_device=True)
        else:
            module = context.codegen_device(device, compile_device=False)
        kernel_source = module.inspect_source()

    rt_mod = None
    if enable_host_codegen and not mc2:
        host = host_codegen(host, context)
        host.import_module(module)
        rt_mod = host
    source = DistributedSource(
        source=kernel_source,
        symbol=str(kernel.attrs["global_symbol"]),
        device_params=tuple(param.name for param in arguments),
        window_params=tuple(sorted(window_params)),
        backend=backend,
        target_arch=target_arch,
        blocks=blocks,
        mesh_shape=shape,
        remote_params=tuple(sorted(remote_params)),
        mixed="__mix__(1, 2)" in kernel_source,
        protocols=protocols,
        plan=plan,
        signal_params=tuple(sorted(signals)),
        zero_params=tuple(sorted(zeros)),
        lanes=lanes,
        mc2_tasks=mc2_tasks,
        aiv_plan=aiv_plan,
    )
    return DistributedArtifact(
        host, device, params, kernel_source, rt_mod=rt_mod, target=target, target_host=target_host, communication=source
    )


def compile_options(backend, protocols):
    """CANN options shared by TVM FFI, Cython and the MC2 runtime."""
    home = bisheng.get_cann_home()
    sdk = Path(home)
    headers = sdk / "asc" / "include"
    comm_headers = headers / "comm_api" / "aicore"
    version = bisheng.get_cann_version(home)
    if backend == "aiv_comm":
        # UB_MEM needs no CommRW headers. The framework's symmetric memory
        # provider also runs on the 9.3 SDK, whose CommRW ABI differs.
        supported = ("9.1.0", "9.2.1") if "ub_ctp" in protocols else ("9.1.0", "9.2.1", "9.3.0-beta.1")
        if not home or not any(version == v or version.startswith(v + ".") for v in supported):
            raise RuntimeError(f"Compiling {protocols} requires CANN {', '.join(supported)}")
    elif backend in {"mc2_aicpu_ts", "mc2_ccu"}:
        if not (headers / "adv_api" / "hccl" / "hccl.h").is_file():
            raise RuntimeError("MC2 requires the selected CANN SDK Hccl device API")
    else:
        raise ValueError(f"Unknown distributed backend: {backend}")
    compiler = Path(bisheng.find_bisheng_path()).resolve()
    # Relocatable shared CANN installations may symlink bin/bisheng to
    # a sibling tool directory. Match their explicit SDK entry point.
    sdk_compiler = sdk / "bin" / "bisheng"
    if not compiler.is_relative_to(sdk.resolve()) and not (
        backend in {"mc2_aicpu_ts", "mc2_ccu"} and sdk_compiler.is_file() and compiler == sdk_compiler.resolve()
    ):
        raise RuntimeError(f"Bisheng {compiler} does not belong to the selected CANN SDK {sdk}")
    includes = [
        headers,
        headers / "basic_api",
        headers / "tensor_api",
        headers / "utils",
        headers / "adv_api",
        sdk / "include",
        sdk / "include" / "hccl",
        sdk / "include" / "hcomm",
        sdk / "pkg_inc",
    ]
    if "ub_ctp" in protocols:
        if not (comm_headers / "hcomm/hcomm.h").is_file():
            raise RuntimeError("CommRW requires CANN Hcomm device headers")
        includes.insert(0, comm_headers)
    options = [f"-I{path}" for path in includes]
    if backend in {"mc2_aicpu_ts", "mc2_ccu"}:
        # The SDK reads the scalar tiling buffer through its internal types.
        # 9.3.T1 otherwise folds the CCU AllGather path into a loop in -O2.
        options.append("-fno-strict-aliasing")
    if version == "9.2.1" or version.startswith(("9.2.1.", "9.3.")):
        # These Bisheng/libstdc++ combinations reject constrained std::pair
        # assignment in CCE device compilation.
        # Disable the library feature test, not C++20 syntax.
        options.append("-U__cpp_concepts")
    return options


def compile_device(artifact: DistributedSource) -> bytearray:
    """Compile a device image for the MC2 runtime."""
    return _compile_aibin_with_cache(
        artifact.source,
        target_kind="ascend",
        target_arch=artifact.target_arch,
        options=["-I" + TILELANG_TEMPLATE_PATH, *compile_options(artifact.backend, artifact.protocols)],
    )
