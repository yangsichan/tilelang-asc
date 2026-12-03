"""Prepared and functional Compressor forward interfaces for Ascend 950."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
import tilelang

from examples.ascend.compressor.kernel import Config, programs

INPUT_NAMES = ("x", "w_kv", "w_score", "ape", "cu_seqlens", "processed_lens", "kv_state", "score_state")
OUTPUT_NAMES = ("compressed", "out_cu_seqlens", "kv_state_out", "score_state_out", "processed_lens_out")


@lru_cache(maxsize=64)
def compile_compressor(config):
    """Cache shape-specialized programs, never runtime tensor contents."""
    target = tilelang.tvm.target.Target({"kind": "ascend", "arch": "dav-3510"})
    with target:
        return {name: tilelang.compile(program, target=target) for name, program in programs(config).items()}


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
    cfg = Config(x.shape[0], processed_lens.shape[0], x.shape[1], D, r, c)
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError("Compressor requires an Ascend NPU")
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
    pk, ps = [torch.empty((cfg.splits, cfg.tokens, cfg.width), dtype=torch.float32, device=x.device) for _ in range(2)]
    direct = cfg.splits == 1
    qk, qs = (
        [pk.view(cfg.tokens, cfg.width), ps.view(cfg.tokens, cfg.width)]
        if direct
        else [torch.empty((cfg.tokens, cfg.width), dtype=torch.float32, device=x.device) for _ in range(2)]
    )
    compressed, outcu, kout, sout, pout = (outputs[name] for name in OUTPUT_NAMES)

    def run():
        kernels["projection"](x, w_kv, w_score, pk, ps)
        kernels["reduce_state"](pk, ps, ape, cu_seqlens, processed_lens, kv_state, score_state, qk, qs, kout, sout, outcu, pout)
        if direct:
            kernels["pool"](qk, qs, ape, cu_seqlens, processed_lens, kv_state, score_state, outcu, compressed)
        else:
            kernels["pool"](qk, qs, cu_seqlens, processed_lens, kv_state, score_state, outcu, compressed)

    scratch = (pk, ps) if direct else (pk, ps, qk, qs)
    return PreparedCompressor(cfg, outputs, kernels, sum(value.numel() * value.element_size() for value in scratch), run)


def compressor_fwd(x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state, *, r, c, D):
    """Allocate outputs/scratch and submit one full forward on the current NPU stream."""
    return prepare_compressor(x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state, score_state, r=r, c=c, D=D)()
