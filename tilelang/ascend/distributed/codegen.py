"""Ascend950 mesh and MC2 AOT export, separate from the ordinary JIT ABI."""

from dataclasses import dataclass
from math import prod
from pathlib import Path

import tvm
from tvm import tirx

from tilelang.ascend.transform.distributed_mc2 import verify_mc2_protocol
from tilelang.ascend.transform.distributed import has_distributed_calls
from tilelang.ascend.transform.distributed_v3 import prepare_v3
from tilelang.backend.module import create_backend_context
from tilelang.contrib import bisheng
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir
from tilelang.env import TILELANG_TEMPLATE_PATH


@dataclass(frozen=True)
class DistributedSource:
    source: str
    symbol: str
    # Device parameter order, NOT the DSL/host function argument order.
    device_params: tuple[str, ...]
    window_params: tuple[int, ...]
    backend: str
    blocks: int = 1
    mesh_shape: tuple[int, ...] = ()
    remote_params: tuple[int, ...] = ()
    mixed: bool = False
    protocols: tuple[str, ...] = ("ub_mem",)
    plan: tuple[str, ...] = ()
    signal_params: tuple[int, ...] = ()
    zero_params: tuple[int, ...] = ()
    lanes: int = 1


def export_source(func: tirx.PrimFunc, *, backend: str = "aiv_ub_mem_mesh") -> DistributedSource:
    """Export a V3 mesh or MC2 kernel with a backend-owned launch record."""
    if not isinstance(func, tirx.PrimFunc):
        raise ValueError("Expected one distributed PrimFunc")
    mc2 = {"mc2_aicpu_ts": "aicpu_ts", "mc2_ccu": "ccu"}.get(backend)
    if not mc2 and backend != "aiv_ub_mem_mesh":
        raise ValueError(f"Unknown distributed backend: {backend}")
    shape = tuple(int(v) for v in (func.attrs.get("tl.distributed.mesh_shape", ()) if func.attrs else ()))
    world = prod(shape)
    limit = 2**31 - 1 if mc2 else 16
    if not 1 <= len(shape) <= 2 or min(shape) < 1 or not 2 <= world <= limit:
        raise ValueError(f"Mesh export requires T.Kernel or T.MixedKernel with explicit mesh= and 2 to {limit} ranks")
    if not has_distributed_calls(func):
        raise ValueError("Expected a distributed kernel with communication operations")

    context = create_backend_context("ascend", None, "auto")
    with context.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, context)
        device = _prepare_device_codegen_mod(device)
        if len(device.functions) != 1:
            raise ValueError("Distributed AOT requires one split device kernel")
        [(gvar, kernel)] = device.functions.items()
        window_params, remote_params = set(), set()
        signals, zeros = set(), set()

        def visit(node):
            if not isinstance(node, tirx.Call) or not isinstance(node.op, tvm.ir.Op):
                return
            name = node.op.name
            if not name.startswith("tl.distributed."):
                return
            if name.startswith("tl.distributed.mc2_") and not mc2:
                raise ValueError("MC2 operations require an explicit MC2 backend")
            if mc2 and (name == "tl.distributed.remote" or name.startswith("tl.distributed.v3_")):
                raise ValueError("MC2 cannot mix AIV communication and MC2 tasks")
            if name == "tl.distributed.remote":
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
                signals.add(node.args[4].args[0].args[0])
            elif name == "tl.distributed.v3_write_value" and isinstance(node.args[3], tirx.IntImm) and int(node.args[3]) == 0:
                zeros.add(node.args[2].args[0].args[0])
            if name == "tl.distributed.region":
                for i, param in enumerate(kernel.params):
                    if node.args[0].same_as(param):
                        window_params.add(i)
                        break

        tirx.stmt_functor.post_order_visit(kernel.body, visit)
        if signals & zeros:
            raise ValueError("Signal epochs must be nonzero")
        if mc2:
            plan = verify_mc2_protocol(kernel.body, world)
            if mc2 != "ccu" and "mc2_all_to_all_v_write" in plan:
                raise NotImplementedError("MC2 window writes require CCU on Ascend 950")
            kernel = kernel.with_attr("tl.distributed.mc2", mc2)
            protocols, lanes = (), 1
        else:
            kernel, protocols, plan, lanes = prepare_v3(kernel)
            if not plan:
                raise ValueError("Expected a mesh communication operation")

        build = tvm.get_global_func("target.source.tilelang_ascend_distributed_mesh")
        source = str(build(tvm.IRModule({gvar: kernel}), world))
        blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
        if mc2:
            source = f"#define TL_MC2_WORLD {world}\n#define TL_MC2_TASKS {len(plan)}\n" + source
        else:
            if "ub_ctp" in protocols:
                source = f"#define TL_V3_COMM_RW 1\n#define TL_V3_CTP_LANES {lanes}\n" + source
            source = source.replace("ascend_gemm_l1<", "tl::dist_v3::GemmConservative<")
    return DistributedSource(
        source=source,
        symbol=str(kernel.attrs["global_symbol"]),
        device_params=tuple(param.name for param in kernel.params),
        window_params=tuple(sorted(window_params)),
        backend=backend,
        blocks=blocks,
        mesh_shape=shape,
        remote_params=tuple(sorted(remote_params)),
        mixed="__mix__(1, 2)" in source,
        protocols=protocols,
        plan=plan,
        signal_params=tuple(i for i, param in enumerate(kernel.params) if param in signals),
        zero_params=tuple(i for i, param in enumerate(kernel.params) if param in zeros),
        lanes=lanes,
    )


def compile_device(artifact: DistributedSource, *, path_target=None) -> bytearray:
    """Compile a dav-3510 AIBIN against the selected CANN SDK."""
    home = bisheng.get_cann_home()
    sdk = Path(home)
    headers = sdk / "asc" / "include"
    comm_headers = headers / "comm_api" / "aicore"
    version = bisheng.get_cann_version(home)
    if artifact.backend == "aiv_ub_mem_mesh":
        if not home or not any(version == v or version.startswith(v + ".") for v in ("9.1.0", "9.2.1")):
            raise RuntimeError("V3 mesh compilation requires CANN 9.1.0 or 9.2.1")
    elif artifact.backend in {"mc2_aicpu_ts", "mc2_ccu"}:
        if not (headers / "adv_api" / "hccl" / "hccl.h").is_file():
            raise RuntimeError("MC2 requires the selected CANN SDK Hccl device API")
    else:
        raise ValueError(f"Unknown distributed backend: {artifact.backend}")
    compiler = Path(bisheng.find_bisheng_path()).resolve()
    # Relocatable shared CANN installations may symlink bin/bisheng to
    # a sibling tool directory. Match their explicit SDK entry point.
    sdk_compiler = sdk / "bin" / "bisheng"
    if not compiler.is_relative_to(sdk.resolve()) and not (
        artifact.backend in {"mc2_aicpu_ts", "mc2_ccu"} and sdk_compiler.is_file() and compiler == sdk_compiler.resolve()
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
        if not (comm_headers / "hcomm/hcomm.h").is_file():
            raise RuntimeError("CommRW requires CANN Hcomm device headers")
        includes.insert(0, comm_headers)
    options = [f"-I{path}" for path in includes]
    if artifact.backend in {"mc2_aicpu_ts", "mc2_ccu"}:
        # The SDK reads the scalar tiling buffer through its internal types.
        # 9.3.T1 otherwise folds the CCU AllGather path into a loop in -O2.
        options.append("-fno-strict-aliasing")
    needs_921_workaround = version == "9.2.1" or version.startswith("9.2.1.")
    if needs_921_workaround or (artifact.backend in {"mc2_aicpu_ts", "mc2_ccu"} and version.startswith("9.3.")):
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
