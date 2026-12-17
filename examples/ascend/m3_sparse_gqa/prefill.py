"""Compilation entry points and dynamic-shape runtime binding for M3 sparse GQA prefill."""

import math

import tilelang
import torch
from tvm.target import Target

from examples.ascend.m3_sparse_gqa.kernel import (
    DIM,
    FUSED_MAX_COLS,
    GROUP,
    KV_HEADS,
    SCALE,
    attention_qtile_program,
    qgroup_schedule_program,
)

PREFILL_MODES = ("auto", "tile-q4", "tile-q8")

_KERNEL_CACHE = {}


def clear_kernel_cache():
    """Clear compiled dynamic kernels cached by ``prepare_prefill``."""
    _KERNEL_CACHE.clear()


def compile_schedule(topk, cores=28, q_tile=4):
    """Compile the dynamic-shape compact schedule kernel."""
    with Target("ascend"):
        return tilelang.compile(
            qgroup_schedule_program(topk, cores, q_tile=q_tile),
            target="ascend",
        )


def compile_prefill(
    topk,
    k_strides,
    v_strides,
    cores=28,
    scale=SCALE,
    *,
    compute_dtype="bfloat16",
    out_dtype=None,
    q_tile=8,
    compact=False,
    qk_dtype=None,
):
    """Compile the dynamic-shape Q-tiled sparse GQA prefill kernel."""
    with Target("ascend"):
        return tilelang.compile(
            attention_qtile_program(
                topk,
                k_strides,
                v_strides,
                cores,
                scale,
                compute_dtype=compute_dtype,
                out_dtype=out_dtype,
                q_tile=q_tile,
                compact=compact,
                qk_dtype=qk_dtype,
            ),
            target="ascend",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )


def prepare_prefill(
    q,
    cache,
    idx,
    table,
    cu_q,
    seq_lens,
    prefix_lens,
    output,
    *,
    max_q,
    cores=28,
    scale=SCALE,
    prefill_mode="auto",
    fp8_mode="native",
):
    """Compile (or reuse cached dynamic kernel) and bind a launch callable for NPU tensors."""
    if prefill_mode not in PREFILL_MODES:
        raise ValueError(f"unknown prefill mode {prefill_mode!r}; expected one of {PREFILL_MODES}")

    batch, columns = table.shape
    pages = cache.shape[0]
    topk = idx.shape[2]
    compact = columns > FUSED_MAX_COLS
    resolved_mode = ("tile-q4" if compact else "tile-q8") if prefill_mode == "auto" else prefill_mode
    q_tile = 8 if resolved_mode == "tile-q8" else 4

    is_fp8_input = q.dtype == torch.float8_e4m3fn
    hybrid_fp8 = is_fp8_input and fp8_mode == "native"
    cast_all_bf16 = is_fp8_input and not hybrid_fp8
    cast_v_bf16 = hybrid_fp8

    token_major = not cache.is_contiguous()
    cache_storage = cache.transpose(1, 2) if token_major else cache

    if hybrid_fp8:
        qk_tl_dtype = "float8_e4m3fn"
        compute_tl_dtype = "bfloat16"
        out_tl_dtype = "float8_e4m3fn"
        q_b = q
        kv_b = cache[..., :DIM]
        kv_storage = None
        v_storage = torch.empty((*cache_storage.shape[:-1], DIM), dtype=torch.bfloat16, device=q.device)
        v_b = v_storage.transpose(1, 2) if token_major else v_storage
        o_b = output
    else:
        compute_torch_dtype = torch.bfloat16 if cast_all_bf16 else q.dtype
        compute_tl_dtype = "float16" if compute_torch_dtype == torch.float16 else "bfloat16"
        qk_tl_dtype = compute_tl_dtype
        out_tl_dtype = compute_tl_dtype
        q_b = torch.empty_like(q, dtype=compute_torch_dtype) if cast_all_bf16 else q
        kv_storage = torch.empty_like(cache_storage, dtype=compute_torch_dtype) if cast_all_bf16 else cache_storage
        kv_b = kv_storage.transpose(1, 2) if token_major else kv_storage
        v_storage = None
        v_b = kv_b[..., DIM:]
        o_b = torch.empty_like(output, dtype=compute_torch_dtype) if cast_all_bf16 else output

    dest = o_b.view(-1, GROUP, DIM)
    q_groups = (max_q + q_tile - 1) // q_tile
    total_groups = batch * KV_HEADS * q_groups
    max_u_pad = ((q_tile * topk + 7) // 8) * 8 if compact else FUSED_MAX_COLS

    logm_pad = ((topk + 1 + 7) // 8) * 8
    log_mult_vals = [0.0] + [math.log(m) for m in range(1, topk + 1)]
    log_mult_vals += [0.0] * (logm_pad - len(log_mult_vals))
    log_mult = torch.tensor(log_mult_vals, dtype=torch.float32, device=q.device)

    sched_rows, sched_cols = (total_groups, max_u_pad) if compact else (1, 8)
    g_pages = torch.empty((sched_rows, sched_cols), dtype=torch.int32, device=q.device)
    g_packed = torch.empty((sched_rows, sched_cols, q_tile), dtype=torch.int32, device=q.device)
    g_len = torch.empty((sched_rows, 8), dtype=torch.int32, device=q.device)
    safe_table = table.clamp(0, pages - 1)

    k_strides = tuple(int(s) for s in kv_b.stride())
    v_strides = tuple(int(s) for s in v_b.stride())
    cache_key = (
        resolved_mode,
        compact,
        qk_tl_dtype,
        compute_tl_dtype,
        out_tl_dtype,
        int(topk),
        k_strides,
        v_strides,
        int(cores),
        float(scale),
    )
    cached = _KERNEL_CACHE.get(cache_key)
    cache_hit = cached is not None
    if cache_hit:
        sched_kern, attn_kern = cached
    else:
        sched_kern = compile_schedule(topk, cores=cores, q_tile=q_tile) if compact else None
        attn_kern = compile_prefill(
            topk,
            k_strides,
            v_strides,
            cores=cores,
            scale=scale,
            compute_dtype=compute_tl_dtype,
            out_dtype=out_tl_dtype,
            q_tile=q_tile,
            compact=compact,
            qk_dtype=qk_tl_dtype,
        )
        _KERNEL_CACHE[cache_key] = (sched_kern, attn_kern)

    pages_i = int(pages)
    max_q_i = int(max_q)

    def sched_only():
        sched_kern(idx, table, cu_q, seq_lens, prefix_lens, g_pages, g_packed, g_len, pages_i, max_q_i)

    def launch():
        if cast_all_bf16:
            q_b.copy_(q)
            kv_storage.copy_(cache_storage)
        elif cast_v_bf16:
            v_storage.copy_(cache_storage[..., DIM:])
        if compact:
            sched_only()
        attn_kern(
            q_b,
            kv_b,
            v_b,
            idx,
            table,
            safe_table,
            cu_q,
            seq_lens,
            prefix_lens,
            log_mult,
            g_pages,
            g_packed,
            g_len,
            dest,
            max_q_i,
        )
        if cast_all_bf16:
            output.copy_(o_b)
        return output

    if compact:
        launch.sched_only = sched_only
    tag = "fp8-qk" if hybrid_fp8 else compute_tl_dtype
    sched_tag = "compact" if compact else "fused"
    hit_tag = "hit" if cache_hit else "miss"
    launch.resolved_mode = f"{resolved_mode}({tag},{sched_tag},dyn:{hit_tag})"
    return attn_kern, launch
