"""P0 export, protocol and device binary checks for MC2 AllGather."""

import argparse
from dataclasses import replace
from pathlib import Path

import pytest
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.distributed import codegen
from tilelang.contrib import bisheng
from tvm import tirx

SEND = 256
MAX_SAMPLE_SEND_COUNT = 16_777_216
PAD = 8
SYMBOL = "mc2_all_gather_kernel"
BACKEND = "mc2_aicpu_ts"


def _wait_rounds(work, repeat):
    for _ in range(repeat):
        T.mc2_wait(work)


def make_kernel(world_size, *, repeat=1):
    """Gather a slice and read it again in the same kernel after all waits."""
    recv = SEND * world_size

    @T.prim_func
    def main(
        Input: T.Tensor((SEND + 2 * PAD,), "float32"),
        Output: T.Tensor((recv + 2 * PAD,), "float32"),
        Used: T.Tensor((recv,), "float32"),
    ):
        with T.Kernel(1):
            work = T.mc2_all_gather(
                Input[PAD : PAD + SEND], Output[PAD : PAD + recv], world_size=world_size, repeat=repeat, commit=True
            )
            _wait_rounds(work, repeat)
            for i in T.serial(recv):
                Used[i] = Output[PAD + i] + T.float32(1)

    return main.with_attr("global_symbol", "mc2_all_gather")


def validate_sample_shape(world_size, send_count):
    if type(world_size) is not int or not 2 <= world_size <= 8:
        raise ValueError("the upstream sample comparison uses 2 to 8 ranks")
    if type(send_count) is not int or not 1 <= send_count <= MAX_SAMPLE_SEND_COUNT:
        raise ValueError(f"--send-count must be between 1 and {MAX_SAMPLE_SEND_COUNT} FP32 elements per rank")


def make_sample_kernel(world_size, send_count=SEND):
    """Pure gather with the upstream sample's contiguous GM buffers."""

    validate_sample_shape(world_size, send_count)

    @T.prim_func
    def main(
        Input: T.Tensor((send_count,), "float32"),
        Output: T.Tensor((send_count * world_size,), "float32"),
    ):
        with T.Kernel(1):
            work = T.mc2_all_gather(Input, Output, world_size=world_size, commit=True)
            T.mc2_wait(work)

    return main.with_attr("global_symbol", "mc2_all_gather")


def make_split_kernel(world_size):
    """Send two 128-element rounds and a 44-element tail into 320-element slots."""

    @T.prim_func
    def main(Input: T.Tensor((300,), "float32"), Output: T.Tensor((320 * world_size,), "float32")):
        with T.Kernel(1):
            work = T.mc2_all_gather(Input, Output, world_size=world_size, send_count=128, stride_count=320, repeat=2)
            T.mc2_commit(work)
            T.mc2_commit(work)
            tail = T.mc2_all_gather(
                Input[256:300], Output[256 : 320 * world_size], world_size=world_size, stride_count=320, commit=True
            )
            T.mc2_wait(work)
            T.mc2_wait(work)
            T.mc2_wait(tail)

    return main.with_attr("global_symbol", "mc2_all_gather")


def make_deferred_kernel(world_size):
    """Prepare before filling the send buffer, then consume the result after Wait."""
    recv = SEND * world_size

    @T.prim_func
    def main(
        Input: T.Tensor((SEND + 2 * PAD,), "float32"),
        Output: T.Tensor((recv + 2 * PAD,), "float32"),
        Used: T.Tensor((recv,), "float32"),
    ):
        with T.Kernel(1):
            work = T.mc2_all_gather(Used[:SEND], Output[PAD : PAD + recv], world_size=world_size)
            for i in T.serial(SEND):
                Used[i] = Input[PAD + i]
            T.mc2_commit(work)
            T.mc2_wait(work)
            for i in T.serial(recv):
                Used[i] = Output[PAD + i] + T.float32(1)

    return main.with_attr("global_symbol", "mc2_all_gather")


def make_dynamic_kernel():
    @T.prim_func
    def main(
        Input: T.Tensor((300,), "float32"),
        Output: T.Tensor((960,), "float32"),
        send_count: T.int32,
        stride_count: T.int32,
        repeat: T.int32,
    ):
        with T.Kernel(1):
            work = T.mc2_all_gather(
                Input, Output, world_size=3, send_count=send_count, stride_count=stride_count, repeat=repeat, commit=True
            )
            for _ in T.serial(repeat):
                T.mc2_wait(work)

    return main.with_attr("global_symbol", "mc2_all_gather")


def compile_artifact(artifact, path):
    path.with_suffix(".asc").write_text(artifact.source, encoding="utf-8")
    return codegen.compile_device(artifact, path_target=path)


def compile_sample_pair(world_size, output, send_count=SEND):
    """Compile the P0 kernel and direct control with identical SDK options."""
    metadata = output / "sample.txt"
    metadata.unlink(missing_ok=True)
    artifact = codegen.export_source(make_sample_kernel(world_size, send_count), backend=BACKEND)
    reference = Path(__file__).with_name("mc2_all_gather_reference.asc").read_text(encoding="utf-8")
    if send_count != SEND:
        reference = f"#define MC2_SAMPLE_SEND_COUNT {send_count}\n" + reference
    generated = compile_artifact(artifact, output / "tilelang.aibin")
    direct = compile_artifact(replace(artifact, source=reference), output / "ascendc.aibin")
    metadata.write_text(f"{world_size} {send_count}\n", encoding="ascii")
    return generated, direct


def require_mc2_sdk():
    home = bisheng.get_cann_home()
    if not home or not Path(home, "asc/include/adv_api/hccl/hccl.h").is_file():
        pytest.skip("Requires an Ascend C SDK with the MC2 HCCL kernel API")


def mc2_calls(body):
    calls = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name.startswith("tl.distributed.mc2_"):
            assert len(node.args) == node.op.num_inputs
            assert node.op.get_attr("TCallEffectKind") == tirx.CallEffectKind.Opaque
            calls.append(node)

    tirx.stmt_functor.post_order_visit(body, visit)
    return calls


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
def test_mc2_all_gather_preserves_rank_count(world_size):
    func = make_kernel(world_size)
    call = mc2_calls(func.body)[0]
    assert call.op.same_as(tvm.ir.Op.get("tl.distributed.mc2_all_gather"))
    assert [arg.value for arg in call.args[2:]] == [world_size, SEND, 0, 1, 1]
    artifact = codegen.export_source(func, backend=BACKEND)
    assert artifact.device_params == ("Input", "Output", "Used")
    assert artifact.symbol == SYMBOL
    source = artifact.source
    assert source.count("tl_p0_context.AllGather<true>(") == 1
    after_wait = source[source.index(".Wait(") : source.index(".Finish()")]
    assert "Used" in after_wait and "Output" in after_wait


@pytest.mark.parametrize("dtype", ["int32", "float32"])
@pytest.mark.parametrize("capacity", [128, 129])
def test_two_argument_protocol_allows_extra_capacity(dtype, capacity):
    @T.prim_func
    def gather(src: T.Tensor((64,), dtype), dst: T.Tensor((capacity,), dtype)):
        with T.Kernel(1):
            work = T.mc2_all_gather(x=src, y=dst)
            T.mc2_commit(work)
            T.mc2_wait(work)

    calls = mc2_calls(gather.body)
    assert [c.op.name for c in calls] == [
        "tl.distributed.mc2_all_gather", "tl.distributed.mc2_commit", "tl.distributed.mc2_wait"
    ]
    assert f"HCCL_DATA_TYPE_{'FP32' if dtype == 'float32' else 'INT32'}" in codegen.export_source(gather, backend=BACKEND).source


@pytest.mark.parametrize(
    "count,stride,repeat,capacity",
    [(128, 320, 2, 896), (128, 0, 2, 768), (44, 320, 1, 684), (1, 0, 255, 765)],
)
def test_minimum_split_capacity(count, stride, repeat, capacity):
    @T.prim_func
    def gather(src: T.Tensor((count * repeat,), "float32"), dst: T.Tensor((capacity,), "float32")):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst, world_size=3, repeat=repeat, stride_count=stride, commit=True)
            _wait_rounds(work, repeat)

    assert [arg.value for arg in mc2_calls(gather.body)[0].args[2:]] == [3, count, stride, repeat, 1]
    src = tirx.decl_buffer((count * repeat,), "float32")
    short = tirx.decl_buffer((capacity - 1,), "float32")
    with pytest.raises(ValueError, match="output"):
        T.mc2_all_gather(src, short, world_size=3, repeat=repeat, stride_count=stride)


@pytest.mark.parametrize(
    "options",
    [
        {"world_size": 1}, {"send_count": 0}, {"stride_count": -1}, {"stride_count": 255},
        {"repeat": 0}, {"repeat": 256}, {"repeat": 3}, {"send_count": 129, "repeat": 2}, {"commit": 1},
    ],
)
def test_invalid_layout(options):
    src = tirx.decl_buffer((256,), "float32")
    dst = tirx.decl_buffer((512,), "float32")
    with pytest.raises((TypeError, ValueError)):
        T.mc2_all_gather(src, dst, **options)


def test_reject_invalid_buffers_and_work():
    src = tirx.decl_buffer((64,), "float32")
    with pytest.raises(TypeError):
        T.mc2_all_gather(src, tirx.decl_buffer((128,), "int32"))
    with pytest.raises(ValueError):
        T.mc2_all_gather(src, src)
    with pytest.raises(TypeError):
        T.mc2_wait(0)


def test_split_keeps_registered_ops_and_order(monkeypatch):
    func = make_split_kernel(3)
    before = mc2_calls(func.body)
    assert [call.op.name.split(".")[-1] for call in before] == [
        "mc2_all_gather", "mc2_commit", "mc2_commit", "mc2_all_gather", "mc2_wait", "mc2_wait", "mc2_wait"
    ]
    # Observe the real P0 device IR just before its protocol check.
    after = []
    verify = codegen.verify_mc2_protocol

    def capture(body):
        after.extend(mc2_calls(body))
        verify(body)

    monkeypatch.setattr(codegen, "verify_mc2_protocol", capture)
    artifact = codegen.export_source(func, backend=BACKEND)
    assert all(a.op.same_as(b.op) for a, b in zip(before, after, strict=True))
    assert artifact.device_params == ("Input", "Output")
    source = artifact.source
    assert "GatherLayout{(uint32_t)3, (uint64_t)128, (uint64_t)320, (uint64_t)2}" in source
    assert source.count("tl_p0_context(tl_p0_launch)") == source.count(".Finish()") == 1
    expected = [".AllGather(", ".Commit(", ".Commit(", ".AllGather<true>(", ".Wait(", ".Wait(", ".Wait(", ".Finish()"]
    cursor = 0
    for call in expected:
        cursor = source.index(call, cursor) + len(call)


def test_p0_rejects_unfinished_rounds():
    @T.prim_func
    def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst, repeat=2)
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="every round"):
        codegen.export_source(gather, backend=BACKEND)


def test_reject_conditional_request():
    @T.prim_func
    def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32"), enabled: T.int32):
        with T.Kernel(1):
            if enabled > 0:
                work = T.mc2_all_gather(src, dst, commit=True)
                T.mc2_wait(work)

    with pytest.raises(ValueError, match="unconditional"):
        codegen.export_source(gather, backend=BACKEND)


def test_reject_out_of_order_wait():
    @T.prim_func
    def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            first = T.mc2_all_gather(src[:32], dst[:64], commit=True)
            second = T.mc2_all_gather(src[32:64], dst[64:128], commit=True)
            T.mc2_wait(second)
            T.mc2_wait(first)

    with pytest.raises(ValueError, match="Prepare -> Commit -> Wait"):
        codegen.export_source(gather, backend=BACKEND)


def test_reject_mismatched_dynamic_wait_count():
    @T.prim_func
    def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32"), repeat: T.int32):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst, send_count=16, repeat=repeat, commit=True)
            for _ in T.serial(repeat + 1):
                T.mc2_wait(work)

    with pytest.raises(ValueError, match="match repeat"):
        codegen.export_source(gather, backend=BACKEND)


def test_reject_interleaved_wait_loops():
    @T.prim_func
    def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((256,), "float32"), repeat: T.int32):
        with T.Kernel(1):
            first = T.mc2_all_gather(src, dst[0:128], send_count=16, repeat=repeat, commit=True)
            second = T.mc2_all_gather(src, dst[128:256], send_count=16, repeat=repeat, commit=True)
            for _ in T.serial(repeat):
                T.mc2_wait(first)
                T.mc2_wait(second)

    with pytest.raises(ValueError, match="unconditional|request order"):
        codegen.export_source(gather, backend=BACKEND)


def test_deferred_dynamic_commit_wait_loop():
    @T.prim_func
    def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32"), repeat: T.int32):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst, send_count=16, repeat=repeat)
            for _ in T.serial(repeat):
                T.mc2_commit(work)
                T.mc2_wait(work)

    source = codegen.export_source(gather, backend=BACKEND).source
    assert source.index(".AllGather(") < source.index(".Commit(") < source.index(".Wait(")


def test_deferred_input_and_consumer_remain_in_order():
    artifact = codegen.export_source(make_deferred_kernel(3), backend=BACKEND)
    assert artifact.device_params == ("Input", "Output", "Used")
    source = artifact.source
    prepare = source.index(".AllGather(")
    commit = source.index(".Commit(")
    wait = source.index(".Wait(")
    assert prepare < commit < wait
    assert "Input[" in source[prepare:commit] and "Used" in source[prepare:commit]
    assert "Output[" in source[wait:] and "Used" in source[wait:]


def test_runtime_counts_reach_device_layout_before_narrowing():
    artifact = codegen.export_source(make_dynamic_kernel(), backend=BACKEND)
    assert artifact.device_params == ("Input", "Output", "repeat", "send_count", "stride_count")
    source = artifact.source
    layout = source.split("GatherLayout{", 1)[1].split("}", 1)[0]
    for parameter in ("send_count", "stride_count", "repeat"):
        assert f"((uint64_t){parameter})" in layout
    assert "static_cast<uint64_t>(300)" in source and "static_cast<uint64_t>(960)" in source
    assert source.index("AllGather<true>") < source.index("for (") < source.index(".Wait(")


@pytest.mark.parametrize(
    "kernel",
    [
        make_dynamic_kernel,
        lambda: make_split_kernel(3),
        lambda: make_kernel(3, repeat=2),
        lambda: make_deferred_kernel(3),
        lambda: make_kernel(4),
    ],
    ids=["runtime_counts", "split", "repeat", "deferred", "consumer"],
)
def test_extended_kernel_compiles_to_aibin(kernel, tmp_path):
    require_mc2_sdk()
    artifact = codegen.export_source(kernel(), backend=BACKEND)
    binary = compile_artifact(artifact, tmp_path / "kernel.aibin")
    assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"


@pytest.mark.parametrize("send_count", [SEND, 1024])
def test_upstream_sample_pair_compiles_to_aibin(tmp_path, send_count):
    require_mc2_sdk()
    for binary in compile_sample_pair(2, tmp_path, send_count):
        assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"
    assert (tmp_path / "sample.txt").read_text(encoding="ascii") == f"2 {send_count}\n"
    source = (tmp_path / "tilelang.asc").read_text(encoding="utf-8")
    assert source.count("tl_p0_context.AllGather<true>(") == 1
    assert "Used" not in source
    assert f"(uint64_t){send_count}," in source
    reference = (tmp_path / "ascendc.asc").read_text(encoding="utf-8")
    count_define = next(line for line in reference.splitlines() if line.startswith("#define MC2_SAMPLE_SEND_COUNT "))
    assert count_define == f"#define MC2_SAMPLE_SEND_COUNT {send_count}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world_size", type=int)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-sample", action="store_true", help="build both pure AllGather kernels")
    for mode in ("split", "repeat", "deferred", "dynamic"):
        modes.add_argument(f"--{mode}", action="store_const", const=mode, dest="mode")
    parser.add_argument("--send-count", type=int, help="FP32 elements per rank for --compare-sample (default 256)")
    options = parser.parse_args()
    if options.send_count is not None and not options.compare_sample:
        parser.error("--send-count requires --compare-sample")
    size = options.world_size
    if options.mode == "dynamic" and size != 3:
        parser.error("--dynamic requires three ranks")
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    if options.compare_sample:
        count = SEND if options.send_count is None else options.send_count
        compile_sample_pair(size, output, count)
        return
    cases = {
        None: lambda: make_kernel(size),
        "split": lambda: make_split_kernel(size),
        "repeat": lambda: make_kernel(size, repeat=2),
        "deferred": lambda: make_deferred_kernel(size),
        "dynamic": make_dynamic_kernel,
    }
    artifact = codegen.export_source(cases[options.mode](), backend=BACKEND)
    compile_artifact(artifact, output / f"{options.mode or SYMBOL}.aibin")


if __name__ == "__main__":
    main()
