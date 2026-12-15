"""Ascend950 distributed P0 AOT export, separate from the ordinary JIT ABI."""

import os
from dataclasses import dataclass
from math import prod
from pathlib import Path

import tvm
from tvm import tirx

from tilelang.ascend.transform.distributed_mc2 import verify_mc2_protocol
from tilelang.ascend.transform.distributed_p0 import has_distributed_calls
from tilelang.ascend.transform.distributed_jetty import lower_distributed_hcomm_to_jetty, lower_distributed_to_hcomm
from tilelang.backend.module import create_backend_context
from tilelang.contrib import bisheng
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir
from tilelang.env import TILELANG_TEMPLATE_PATH


@dataclass(frozen=True)
class P0Source:
    source: str
    symbol: str
    # Device parameter order, NOT the DSL/host function argument order.
    device_params: tuple[str, ...]
    window_params: tuple[int, ...]
    relaxed_polling: bool
    backend: str = "ain"
    blocks: int = 1
    mesh_shape: tuple[int, ...] = ()
    remote_params: tuple[int, ...] = ()
    mixed: bool = False
    jetty_requires_validation: bool = False
    protocols: tuple[str, ...] = ("ub_mem",)
    plan: tuple[str, ...] = ()
    signal_params: tuple[int, ...] = ()
    zero_params: tuple[int, ...] = ()


def export_source(func: tirx.PrimFunc, *, allow_relaxed_polling: bool = False, backend: str = "ain") -> P0Source:
    """Export one native kernel. RELAX polling is opt-in, for compilation only.

    No generic TileLang launcher may use the resulting ABI. Its final
    argument is a GM pointer to the selected backend's private Launch record.
    """
    if not isinstance(func, tirx.PrimFunc):
        raise ValueError("Expected one distributed P0 PrimFunc")
    ub_mem = backend in {"aiv_ub_mem", "aiv_ub_mem_mesh"}
    mesh = backend == "aiv_ub_mem_mesh"
    jetty = backend == "jetty"
    mc2 = {"mc2_aicpu_ts": "aicpu_ts", "mc2_ccu": "ccu"}.get(backend)
    if not ub_mem and not jetty and not mc2 and backend != "ain":
        raise ValueError(f"Unknown P0 backend: {backend}")
    if (jetty or mc2) and allow_relaxed_polling:
        raise ValueError("Jetty and MC2 cannot silently fall back to RELAX polling")
    if ub_mem and allow_relaxed_polling:
        raise ValueError("CANN 9.1 AIV UB_MEM P0 is Pull-only")
    shape = tuple(int(v) for v in (func.attrs.get("tl.distributed.mesh_shape", ()) if func.attrs else ()))
    if mesh:
        if not shape or len(shape) > 2 or any(v < 1 for v in shape) or not 2 <= prod(shape) <= 16:
            raise ValueError("Mesh export requires T.Kernel or T.MixedKernel with explicit mesh= and 2 to 16 ranks")
    elif mc2:
        if shape and not 2 <= prod(shape) <= 2**31 - 1:
            raise ValueError("MC2 requires at least two ranks")
    elif shape:
        raise ValueError("A launch with mesh= requires backend='aiv_ub_mem_mesh'")
    if not has_distributed_calls(func):
        raise ValueError("Expected a distributed kernel with communication operations")
    context = create_backend_context("ascend", None, "auto")
    with context.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, context)
        device = _prepare_device_codegen_mod(device)
        if len(device.functions) != 1:
            raise ValueError("Distributed P0 AOT requires one split device kernel")
        (kernel,) = device.functions.values()
        window_params = set()
        remote_params = set()
        signals, zeros = set(), set()
        unsupported = set()
        jetty_requires_validation = False

        def visit(node):
            if not isinstance(node, tirx.Call) or not isinstance(node.op, tvm.ir.Op):
                return
            name = node.op.name
            if name.startswith("tl.distributed.") and name.split(".")[-1] not in {"rank", "world_size", "region", "remote", "get", "wait"}:
                unsupported.add(name)
            if name.startswith("tl.distributed.mc2_") and not mc2:
                raise ValueError("MC2 operations require an explicit MC2 backend")
            if (
                mc2
                and name.startswith("tl.distributed.")
                and not (
                    name.startswith("tl.distributed.mc2_")
                    or name in {"tl.distributed.region", "tl.distributed.rank", "tl.distributed.world_size"}
                )
            ):
                raise ValueError("MC2 pilot cannot mix AIV communication and MC2 tasks")
            if not jetty and name.startswith("tl.distributed.jetty_"):
                raise ValueError("Explicit Jetty schedules require backend='jetty'")
            if not jetty and not mesh and name.startswith("tl.distributed.hcomm_"):
                raise ValueError("Hcomm channel operations require backend='jetty' in this pilot")
            if (mesh or jetty) and name == "tl.distributed.remote":
                region = node.args[0]
                for i, param in enumerate(kernel.params):
                    if region.args[0].same_as(param):
                        remote_params.add(i)
                        break
                else:
                    raise ValueError("Mesh remote regions must use a kernel parameter")
            if name in {"tl.distributed.v3_poll", "tl.distributed.v3_read_signal"}:
                signals.add(node.args[0].args[0])
            elif name == "tl.distributed.v3_write_notify":
                signals.add(node.args[3].args[0].args[0])
            elif name == "tl.distributed.v3_write_value" and isinstance(node.args[2], tirx.IntImm) and int(node.args[2]) == 0:
                zeros.add(node.args[1].args[0].args[0])
            if name == "tl.distributed.region":
                for i, param in enumerate(kernel.params):
                    if node.args[0].same_as(param):
                        window_params.add(i)
                        break

        tirx.stmt_functor.post_order_visit(kernel.body, visit)
        if signals & zeros:
            raise ValueError("Signal epochs must be nonzero")
        plan, protocols = (), ("ub_mem",)
        if any(n.startswith("tl.distributed.v3_") for n in unsupported):
            if not mesh:
                raise ValueError("V3 requires a mesh launch")
            from tilelang.ascend.transform.distributed_v3 import prepare_v3

            kernel, protocols, plan = prepare_v3(kernel)
            if "ub_ctp" in protocols and int(kernel.attrs["thread_extent"]["blockIdx.x"]) != 1:
                raise ValueError("CommRW requires a single SQ owner (one block)")

            def forbid_legacy(node):
                if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op):
                    n = node.op.name
                    if n.startswith("tl.distributed.hcomm_") or n in {"tl.distributed.get", "tl.distributed.wait"}:
                        raise ValueError("V3 cannot use legacy Mesh scratch UB or Jetty operations")

            tirx.stmt_functor.post_order_visit(kernel.body, forbid_legacy)
            unsupported = {n for n in unsupported if not n.startswith("tl.distributed.v3_")}
            [(gvar, _)] = device.functions.items()
            device = tvm.IRModule({gvar: kernel})
        if mc2:
            # Legacy standalone EP2 exports have no mesh. The host MC2
            # entry point always requires explicit geometry.
            world = prod(shape) if shape else 2
            plan = verify_mc2_protocol(kernel.body, world)
            if mc2 != "ccu" and "mc2_all_to_all_v_write" in plan:
                raise NotImplementedError("MC2 window writes require CCU on Ascend 950")
            protocols = ()
            [(gvar, _)] = device.functions.items()
            device = tvm.IRModule({gvar: kernel.with_attr("tl.distributed.mc2", mc2)})
        if ub_mem and unsupported:
            raise ValueError(f"CANN 9.1 AIV UB_MEM P0 is Pull-only; unsupported: {sorted(unsupported)}")
        blocks = 1
        if mesh:
            build = tvm.get_global_func("target.source.tilelang_ascend_distributed_mesh")
            source = str(build(device, prod(shape)))
            blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
        else:
            build = tvm.get_global_func("target.source.tilelang_ascend_distributed_p0")
            if jetty:
                device = lower_distributed_hcomm_to_jetty(lower_distributed_to_hcomm(device))
                (lowered_kernel,) = device.functions.values()

                def check_target_feature(node):
                    nonlocal jetty_requires_validation
                    if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op):
                        jetty_requires_validation |= node.op.name in {
                            "tl.distributed.jetty_read",
                            "tl.distributed.jetty_release",
                            "tl.distributed.jetty_acquire",
                            "tl.distributed.jetty_commit_batch",
                            "tl.distributed.jetty_wait_transport",
                        }

                tirx.stmt_functor.post_order_visit(lowered_kernel.body, check_target_feature)
            source = str(build(device, allow_relaxed_polling))
            if mc2:
                source = f"#define TL_MC2_WORLD {world}\n#define TL_MC2_TASKS {len(plan)}\n" + source
        if ub_mem:
            include = "<tl_templates/ascend/distributed_p0.h>"
            if source.count(include) != 1:
                raise RuntimeError("Cannot select the AIV UB_MEM launch ABI")
            header = "distributed_mesh_abi" if mesh else "distributed_p0_aiv_ub_mem"
            if plan:
                header = "distributed_v3"
                if "ub_ctp" in protocols:
                    source = "#define TL_V3_COMM_RW 1\n" + source
            source = source.replace(include, f"<tl_templates/ascend/{header}.h>")
            source = source.replace("ascend_gemm_l1<", "tl::dist_p0::GemmConservative<")
    return P0Source(
        source,
        str(kernel.attrs["global_symbol"]),
        tuple(param.name for param in kernel.params),
        tuple(sorted(window_params)),
        "tl_p0_context.PollRelaxed(" in source,
        backend,
        blocks,
        shape,
        tuple(sorted(remote_params)),
        mesh and "__mix__(1, 2)" in source,
        jetty and jetty_requires_validation,
        protocols,
        plan,
        tuple(i for i, param in enumerate(kernel.params) if param in signals),
        tuple(i for i, param in enumerate(kernel.params) if param in zeros),
    )


def compile_device(artifact: P0Source, *, path_target=None, jetty_include=None, experimental_jetty: bool = False) -> bytearray:
    """Build an actual dav-3510 AIBIN ELF against the selected backend SDK."""
    home = bisheng.get_cann_home()
    sdk = Path(home)
    headers = sdk / "asc" / "include"
    ain = headers / "comm_api" / "aicore"
    version = bisheng.get_cann_version(home)
    if artifact.backend in {"aiv_ub_mem", "aiv_ub_mem_mesh"}:
        if not home or not any(version == v or version.startswith(v + ".") for v in ("9.1.0", "9.2.1")):
            raise RuntimeError("AIV UB_MEM P0 requires CANN 9.1.0 or 9.2.1")
    elif artifact.backend == "jetty":
        if artifact.jetty_requires_validation and not experimental_jetty:
            raise RuntimeError("Jetty Get, ordered release, payload acquire and explicit schedules are hardware-validation only")
        if jetty_include is None:
            jetty_include = os.environ.get("TILELANG_ASCEND_JETTY_INCLUDE") or ain
        jetty_include = Path(jetty_include)
        if not (jetty_include / "jetty" / "hcomm_jetty.h").is_file():
            raise RuntimeError(
                f"Jetty requires matching asc-comm device headers; jetty/hcomm_jetty.h not found in {jetty_include}. "
                "Use the SDK headers or set TILELANG_ASCEND_JETTY_INCLUDE to a matching development include root."
            )
    elif artifact.backend in {"mc2_aicpu_ts", "mc2_ccu"}:
        if not (headers / "adv_api" / "hccl" / "hccl.h").is_file():
            raise RuntimeError("MC2 requires the selected CANN SDK Hccl device API")
    elif artifact.backend == "ain":
        if not home or not (version == "9.2.0" or version.startswith("9.2.0.")) or not (ain / "ain" / "ain.h").is_file():
            raise RuntimeError("Distributed P0 requires installed CANN 9.2.0 and its matching AIN device headers")
    else:
        raise ValueError(f"Unknown P0 backend: {artifact.backend}")
    compiler = Path(bisheng.find_bisheng_path()).resolve()
    # Relocatable shared CANN installations may symlink bin/bisheng to
    # a sibling tool directory. Match their explicit SDK entry point.
    sdk_compiler = sdk / "bin" / "bisheng"
    if not compiler.is_relative_to(sdk.resolve()) and not (
        artifact.backend in {"jetty", "mc2_aicpu_ts", "mc2_ccu"} and sdk_compiler.is_file() and compiler == sdk_compiler.resolve()
    ):
        raise RuntimeError(f"Bisheng {compiler} does not belong to the selected CANN SDK {sdk}")
    includes = [
        TILELANG_TEMPLATE_PATH,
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
    if artifact.plan and "ub_ctp" in artifact.protocols:
        if not (ain / "hcomm/hcomm.h").is_file():
            raise RuntimeError("CommRW requires CANN Hcomm device headers")
        includes.insert(0, ain)
    if artifact.backend == "ain":
        includes.insert(includes.index(sdk / "include"), ain)
    options = [f"-I{path}" for path in includes]
    if artifact.backend == "jetty":
        options.insert(0, f"-I{jetty_include}")
    if artifact.backend in {"mc2_aicpu_ts", "mc2_ccu"}:
        # The SDK reads the scalar tiling buffer through its internal types.
        # 9.3.T1 otherwise folds the CCU AllGather path into a loop in -O2.
        options.append("-fno-strict-aliasing")
    needs_921_workaround = (artifact.backend == "jetty" or bool(artifact.plan)) and (version == "9.2.1" or version.startswith("9.2.1."))
    if needs_921_workaround or (artifact.backend in {"jetty", "mc2_aicpu_ts", "mc2_ccu"} and version.startswith("9.3.")):
        # These Bisheng/libstdc++ combinations reject constrained std::pair
        # assignment in CCE device compilation.
        # Disable the library feature test, not C++20 syntax.
        options.append("-U__cpp_concepts")
    return bisheng.compile_ascend(
        artifact.source,
        npu_arch="dav-3510",
        options=options,
        path_target=path_target,
    )
