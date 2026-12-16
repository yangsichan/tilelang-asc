"""DeepSeek-V4.1-Flash Lightning Indexer Sparse Backward on Ascend 950 (TileLang)."""

from .kernel import (
    SUPPORTED_NUM_CORES,
    build_cast_fp32_to_bf16_kernel,
    build_lightning_indexer_sparse_bwd_kernel,
    build_zero_fp32_kernel,
    get_compile_count,
    lightning_indexer_sparse_bwd,
    reset_compile_cache,
)

__all__ = [
    "SUPPORTED_NUM_CORES",
    "build_cast_fp32_to_bf16_kernel",
    "build_lightning_indexer_sparse_bwd_kernel",
    "build_zero_fp32_kernel",
    "get_compile_count",
    "lightning_indexer_sparse_bwd",
    "reset_compile_cache",
]
