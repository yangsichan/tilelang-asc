"""Dense FP8 & MXFP8 Lightning Indexer public entry points."""

from functools import lru_cache, partial

import tilelang
import torch

from .decode import decode_fused_kernel
from .prefill import prefill_kernel
from .prefill_scale_fp8 import prefill_scale_fp8_kernel

__all__ = [
    "prefill_fwd",
    "prefill_scale_fp8_fwd",
    "decode_fwd",
]


def _inputs(query, key, query_scale, key_scale, weights, ratio, *, scale_fp8=False):
    if query.ndim != 4 or key.ndim != 4 or type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("Expected rank-4 BSND query/key and ratio in (1, 2)")
    batch = query.shape[0]
    rows = query.shape[1]
    keys = key.shape[1]
    checks = [
        ("query", query, (batch, rows, 32, 128), torch.float8_e4m3fn),
        ("key", key, (batch, keys, 1, 128), torch.float8_e4m3fn),
        ("weights", weights, (batch, rows, 32), torch.float32),
    ]
    if not scale_fp8:
        checks.extend(
            [
                ("query_scale", query_scale, (batch, rows, 32), torch.float32),
                ("key_scale", key_scale, (batch, keys, 1), torch.float32),
            ]
        )
    for name, tensor, shape, dtype in checks:
        valid_device = tensor.device.type == "npu" and tensor.device == query.device
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous() or not valid_device:
            raise ValueError(f"{name} must be contiguous {dtype} {shape} on same Ascend NPU")
    if scale_fp8:
        qs = query_scale.view(torch.uint16).view(-1, 2)
        ks = key_scale.view(torch.uint16).view(-1, 2)
    else:
        qs = query_scale.view(-1, 32)
        ks = key_scale.view(-1)
    flat = (query.view(-1, 128), key.view(-1, 128), qs, ks, weights.view(-1, 32))
    return batch, rows, keys, flat


class _Forward:
    def __init__(self, output, kernels):
        self.output = output
        self.kernels = kernels

    def __call__(self):
        for launch in self.kernels:
            launch()
        return self.output


@lru_cache(maxsize=64)
def _compile(kind, *args):
    device = args[-1]
    with torch.npu.device(device):
        if kind == "decode":
            batch, keys, tile, top, stages, blocks = args[:-1]
            fn = decode_fused_kernel(
                batch,
                keys,
                top,
                launch_blocks=blocks,
                tile=tile,
                pipe_stages=stages,
            )
            return tilelang.compile(fn, target="ascend")
        batch, rows, keys, ratio, top, blocks = args[:-1]
        builders = {
            "prefill": prefill_kernel,
            "prefill_scale_fp8": prefill_scale_fp8_kernel,
        }
        fn = builders[kind](batch, rows, keys, ratio, top, blocks)
        return tilelang.compile(fn, target="ascend")


def _bind_prefill_impl(
    kind,
    query,
    key,
    query_scale,
    key_scale,
    weights,
    *,
    ratio,
    cube_cores=None,
):
    scale_fp8 = kind == "prefill_scale_fp8"
    batch, rows, keys, flat = _inputs(
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio,
        scale_fp8=scale_fp8,
    )
    if rows != keys * ratio or keys % 256 or not 256 <= keys <= 2048:
        raise ValueError("Prefill requires S = C * ratio with C in [256, 2048] aligned to 256")
    cores = cube_cores or torch.npu.get_device_properties(query.device).multi_processor_count // 2
    top = min(keys, 512)
    blocks = min(cores, batch * (rows // 8))
    kernel = _compile(kind, batch, rows, keys, ratio, top, blocks, query.device)
    output = torch.empty((batch, rows, 1, top), device=query.device, dtype=torch.int32)
    launch = partial(kernel, *flat, output.view(batch, rows // 8, 2, 4, top))
    return _Forward(output, (launch,))


def _bind_prefill(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    return _bind_prefill_impl(
        "prefill",
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio=ratio,
        cube_cores=cube_cores,
    )


def _bind_prefill_scale_fp8(
    query,
    key,
    query_scale,
    key_scale,
    weights,
    *,
    ratio,
    cube_cores=None,
):
    return _bind_prefill_impl(
        "prefill_scale_fp8",
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio=ratio,
        cube_cores=cube_cores,
    )


def _bind_decode(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    batch, rows, keys, (fq, fk, fqs, fks, fw) = _inputs(
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio,
    )
    if rows != 1 or keys % 512 or not 512 <= keys <= 32768:
        raise ValueError("Decode requires S = 1 with C in [512, 32768] aligned to 512")
    cores = cube_cores or torch.npu.get_device_properties(query.device).multi_processor_count // 2
    small_tile = keys < 2048 or batch * keys <= 4096
    tile = 256 if small_tile else 512
    stages = 2 if small_tile else 3
    top = 512
    par_shards = 8
    kernel = _compile("decode", batch, keys, tile, top, stages, cores, query.device)
    packed = torch.empty((batch, keys), device=query.device, dtype=torch.uint16)
    cand_v = torch.empty((batch, par_shards, top), device=query.device, dtype=torch.uint16)
    cand_i = torch.empty((batch, par_shards, top), device=query.device, dtype=torch.uint16)
    output = torch.empty((batch, 1, 1, top), device=query.device, dtype=torch.int32)
    launch = partial(
        kernel,
        fq,
        fk,
        fqs.view(batch, 32),
        fks,
        fw.view(batch, 32),
        packed,
        packed,
        cand_v,
        cand_v.view(batch, par_shards * top),
        cand_i,
        cand_i.view(batch, par_shards * top),
        output.view(batch, top),
    )
    return _Forward(output, (launch,))


def prefill_fwd(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    return _bind_prefill(
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio=ratio,
        cube_cores=cube_cores,
    )()


def prefill_scale_fp8_fwd(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    return _bind_prefill_scale_fp8(
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio=ratio,
        cube_cores=cube_cores,
    )()


def decode_fwd(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    return _bind_decode(
        query,
        key,
        query_scale,
        key_scale,
        weights,
        ratio=ratio,
        cube_cores=cube_cores,
    )()
