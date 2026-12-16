"""Prepared and functional Compressor forward interfaces for Ascend 950."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
import tilelang

from examples.ascend.compressor.kernel import Config, prepare, fused
from examples.ascend.compressor.device_info import cube_core_count

INPUT_NAMES = ("x", "w_kv", "w_score", "ape", "cu_seqlens", "processed_lens", "kv_state", "score_state")
OUTPUT_NAMES = ("compressed", "out_cu_seqlens", "kv_state_out", "score_state_out", "processed_lens_out")


@lru_cache(maxsize=64)
def _compile_schedules(hidden, dim, ratio, overlap, sequences, blocks):
    """Cache two dynamic schedules without specializing total_token."""
    target = tilelang.tvm.target.Target({"kind": "ascend", "arch": "dav-3510"})
    configs = {
        "short": Config(max(128, sequences), sequences, hidden, dim, ratio, overlap, blocks, True),
        "long": Config(131072, sequences, hidden, dim, ratio, overlap, blocks, True),
    }
    with target:
        initialize = tilelang.compile(
            prepare(configs["short"]), target=target, pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}
        )
        compiled = {
            name: tilelang.compile(fused(cfg), target=target, pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
            for name, cfg in configs.items()
        }
    return initialize, compiled


def compile_compressor(config):
    initialize, compiled = _compile_schedules(config.hidden, config.dim, config.ratio, config.overlap, config.sequences, config.blocks)
    branch = "short" if ((config.tokens + 255) // 256) * config.dtiles < config.blocks else "long"
    return {"prepare": initialize, "fused": compiled[branch]}


@dataclass
class PreparedCompressor:
    config: Config
    outputs: dict[str, torch.Tensor]
    kernels: dict
    scratch_bytes: int
    _run: Callable[[], None]

    def __call__(self):
        self._run()
        return self.outputs


def prepare_compressor(x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state, *, r, c, D, outputs=None):
    """Compile and allocate once for repeated independent calls on the same buffers.

    The returned callable rereads metadata/state values on every invocation. Input
    states are read-only; chain calls by explicitly supplying the previous output
    state. Only compressed[:out_cu_seqlens[-1]] is defined. All computation is on
    the device; Python checks only shapes, dtype, strides, and device identity.
    """
    if x.ndim != 2 or processed_lens.ndim != 1:
        raise ValueError("x must have shape [T,H] and processed_lens [N]")
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError("Compressor requires an Ascend NPU")
    _, blocks = cube_core_count(x.device)
    cfg = Config(x.shape[0], processed_lens.shape[0], x.shape[1], D, r, c, blocks)
    shapes = (
        (cfg.tokens, cfg.hidden),
        (cfg.width, cfg.hidden),
        (cfg.width, cfg.hidden),
        (cfg.ratio, cfg.width),
        (cfg.sequences + 1,),
        (cfg.sequences,),
        (cfg.sequences, cfg.slots, cfg.width),
        (cfg.sequences, cfg.slots, cfg.width),
    )
    dtypes = (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32, torch.int32, torch.int64, torch.float32, torch.float32)
    inputs = (x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state)
    for name, value, shape, dtype in zip(INPUT_NAMES, inputs, shapes, dtypes):
        if tuple(value.shape) != shape or value.dtype != dtype or value.device != x.device or not value.is_contiguous():
            raise ValueError(f"{name}: expected contiguous {shape} {dtype} on {x.device}")
    out_shapes = ((cfg.capacity, D), (cfg.sequences + 1,), shapes[-2], shapes[-1], (cfg.sequences,))
    out_dtypes = (torch.float32, torch.int32, torch.float32, torch.float32, torch.int64)
    if outputs is None:
        outputs = {
            name: torch.empty(shape, dtype=dtype, device=x.device) for name, shape, dtype in zip(OUTPUT_NAMES, out_shapes, out_dtypes)
        }
    elif set(outputs) != set(OUTPUT_NAMES):
        raise ValueError(f"outputs must contain exactly {OUTPUT_NAMES}")
    for name, shape, dtype in zip(OUTPUT_NAMES, out_shapes, out_dtypes):
        value = outputs[name]
        if tuple(value.shape) != shape or value.dtype != dtype or value.device != x.device or not value.is_contiguous():
            raise ValueError(f"{name}: expected contiguous {shape} {dtype} on {x.device}")
    # The operator contract requires distinct output storage and read-only inputs.
    input_storage = {value.untyped_storage().data_ptr() for value in inputs}
    output_storage = [outputs[name].untyped_storage().data_ptr() for name in OUTPUT_NAMES]
    if len(set(output_storage)) != len(output_storage) or input_storage.intersection(output_storage):
        raise ValueError("output buffers must not alias inputs or each other")
    kernels = compile_compressor(cfg)
    ring = torch.empty(cfg.ring_shape, dtype=torch.float32, device=x.device)
    halo = torch.empty(cfg.halo_shape, dtype=torch.float32, device=x.device)
    compressed, outcu, kout, sout, pout = (outputs[name] for name in OUTPUT_NAMES)

    def run():
        kernels["prepare"](kv_state, score_state, cu_seqlens, processed_lens, kout, sout, outcu, pout)
        kernels["fused"](
            x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state, outcu, compressed, kout, sout, ring, halo
        )

    return PreparedCompressor(cfg, outputs, kernels, (ring.numel() + halo.numel()) * 4, run)


def compressor_fwd(x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state, *, r, c, D):
    """Allocate outputs/scratch and submit one full forward on the current NPU stream."""
    return prepare_compressor(x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state, r=r, c=c, D=D)()
