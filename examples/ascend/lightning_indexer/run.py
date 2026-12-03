"""Runnable example for DeepSeek-V4.1-Flash Lightning Indexer Sparse Backward on Ascend 950."""

from __future__ import annotations

import argparse
import math
import statistics

import torch

from examples.ascend.lightning_indexer.kernel import (
    STATIC_D,
    STATIC_H,
    STATIC_K,
    SUPPORTED_NUM_CORES,
    lightning_indexer_sparse_bwd,
)
from examples.ascend.lightning_indexer.reference import (
    SPEC_THRESHOLDS,
    compute_accuracy_metrics,
    make_causal_random_indices,
    make_random_indices,
    make_topk_realistic_indices,
    ref_lightning_indexer_sparse_bwd_analytical,
)


def _build_indices(B: int, S_q: int, S_k: int, pattern: str, seed: int) -> torch.Tensor:
    if pattern == "causal_random_sorted":
        return make_causal_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=seed)
    if pattern == "random_sorted":
        return make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=seed)
    if pattern == "random":
        return make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=False, seed=seed)
    if pattern == "topk_realistic":
        return make_topk_realistic_indices(B, S_q, S_k, STATIC_K, seed=seed)
    raise ValueError(f"Unsupported pattern={pattern!r}")


def run_case(
    B: int,
    S_q: int,
    S_k: int,
    *,
    pattern: str,
    num_cores: int,
    check_only: bool,
    warmup: int,
    repeat: int,
    seed: int = 42,
) -> None:
    import torch_npu  # noqa: F401

    assert torch.npu.is_available(), "Ascend NPU is required to run this example."
    scale = 1.0 / math.sqrt(STATIC_D)

    torch.manual_seed(seed)
    q_cpu = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k_cpu = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w_cpu = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI_cpu = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx_cpu = _build_indices(B, S_q, S_k, pattern, seed)

    q, k, w, idx, dI = (t.to("npu") for t in (q_cpu, k_cpu, w_cpu, idx_cpu, dI_cpu))
    dq, dk, dw = lightning_indexer_sparse_bwd(q, k, w, idx, dI, scale=scale, num_cores=num_cores)
    torch.npu.synchronize()

    dq_ref, dk_ref, dw_ref = ref_lightning_indexer_sparse_bwd_analytical(
        q_cpu, k_cpu, w_cpu, idx_cpu, dI_cpu, scale=scale
    )
    for name, act, ref in (("dq", dq.to("cpu"), dq_ref), ("dk", dk.to("cpu"), dk_ref), ("dw", dw.to("cpu"), dw_ref)):
        m = compute_accuracy_metrics(name, act, ref)
        thr = SPEC_THRESHOLDS[name]
        assert m.passes(min_cos=thr["min_cos"], max_rel_l2=thr["max_rel_l2"]), f"{name} failed: {m}"

    msg = f"[PASS] B={B} S_q={S_q} S_k={S_k} pattern={pattern} num_cores={num_cores}"
    if check_only:
        print(msg)
        return

    dq_buf = torch.empty_like(dq)
    dk_buf = torch.empty_like(dk)
    dw_buf = torch.empty_like(dw)
    ws = torch.empty((B, S_k, STATIC_D), dtype=torch.float32, device="npu")

    def _call() -> None:
        lightning_indexer_sparse_bwd(
            q, k, w, idx, dI,
            scale=scale,
            dk_workspace=ws,
            num_cores=num_cores,
            dq_out=dq_buf,
            dk_out=dk_buf,
            dw_out=dw_buf,
        )

    for _ in range(warmup):
        _call()
    torch.npu.synchronize()

    times_ms = []
    for _ in range(repeat):
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        _call()
        ev1.record()
        torch.npu.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))

    med_ms = statistics.median(times_ms)
    valid_ratio = float(((idx_cpu >= 0) & (idx_cpu < S_k)).float().mean().item())
    N_q = B * S_q
    total_bytes = (
        N_q * STATIC_H * STATIC_D * 4
        + N_q * STATIC_K * valid_ratio * STATIC_D * 6
        + N_q * (STATIC_H * 8 + STATIC_K * 8)
    )
    bw_tbs = total_bytes / (med_ms * 1e9)
    print(f"{msg} | full_op={med_ms:.3f} ms | eff_bw={bw_tbs:.2f} TB/s (informational)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run DeepSeek-V4.1-Flash Lightning Indexer Sparse Backward on Ascend 950.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-q", type=int, default=None)
    parser.add_argument("--seq-k", type=int, default=None)
    parser.add_argument(
        "--pattern",
        choices=("causal_random_sorted", "random_sorted", "random", "topk_realistic"),
        default="random_sorted",
    )
    parser.add_argument("--num-cores", type=int, choices=SUPPORTED_NUM_CORES, default=32)
    parser.add_argument("--check-only", action="store_true", help="Run correctness verification without timing.")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args(argv)

    if args.seq_q is not None:
        assert args.seq_k is not None, "--seq-k is required when --seq-q is specified"
        run_case(
            args.batch_size,
            args.seq_q,
            args.seq_k,
            pattern=args.pattern,
            num_cores=args.num_cores,
            check_only=args.check_only,
            warmup=args.warmup,
            repeat=args.repeat,
        )
        return

    run_case(1, 1024, 1024, pattern="causal_random_sorted", num_cores=args.num_cores, check_only=True, warmup=0, repeat=1)
    run_case(
        1, 32768, 16384,
        pattern="random_sorted",
        num_cores=args.num_cores,
        check_only=args.check_only,
        warmup=args.warmup,
        repeat=args.repeat,
    )


if __name__ == "__main__":
    main()
