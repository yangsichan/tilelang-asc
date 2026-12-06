"""Host launchers for BF16 RMSNorm and its gradients."""

import torch

_AIV_CORES = 64


def rms_norm_fwd(
    x: torch.Tensor,
    dim: int,
    gamma: torch.Tensor | None,
    *,
    aiv_cores: int = _AIV_CORES,
    fwd_tile_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 ``Y`` and FP32 ``RSTD`` for the rows of ``x``.

    ``x`` is a BF16 NPU tensor viewed as ``[rows, dim]``. ``gamma`` is a
    BF16 vector of length ``dim``, or ``None`` to skip scaling. ``Y`` has the
    shape of ``x`` and ``RSTD`` has one element per row. ``aiv_cores`` caps
    the forward launch size.
    """
    from .kernel import _LANES, _MAX_DIM, _rms_norm_fwd_kernel

    x = x.contiguous()
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or dim % _LANES or not 0 < dim <= _MAX_DIM:
        raise ValueError(f"expected an NPU BF16 tensor and dim a multiple of 64 in [64, {_MAX_DIM}]")
    batch_size = x.numel() // dim
    y = torch.empty_like(x)
    rstd = torch.empty((batch_size,), dtype=torch.float32, device=x.device)
    weight = gamma if gamma is not None else torch.empty((dim,), dtype=x.dtype, device=x.device)
    with torch.npu.device(x.device):
        _rms_norm_fwd_kernel(batch_size, dim, gamma is not None, aiv_cores, fwd_tile_rows)(
            x.view(batch_size, dim), weight, y.view(batch_size, dim), rstd
        )
    return y, rstd


def rms_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    dim: int,
    gamma: torch.Tensor | None,
    rstd: torch.Tensor,
    *,
    aiv_cores: int = _AIV_CORES,
    bwd_dma_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return BF16 ``DX`` and optionally the Gamma gradient.

    ``dy`` and ``x`` have the same BF16 shape. ``rstd`` is the FP32 inverse
    RMS from forward. When ``gamma`` is present, sum the per-core FP32
    partials and return a vector of length ``dim`` in the dtype of ``gamma``.
    Otherwise the second result is ``None``.
    """
    from .kernel import _rms_norm_bwd_kernel

    dy, x = dy.contiguous(), x.contiguous()
    batch_size = x.numel() // dim
    dx = torch.empty_like(x)
    has_gamma = gamma is not None
    dg_partial_shape = (aiv_cores, dim) if has_gamma else (dim,)
    # Each core writes one partial, including a zero vector when it has no tiles.
    dg_partial = torch.empty(dg_partial_shape, dtype=torch.float32, device=x.device)
    weight = gamma if has_gamma else torch.empty((dim,), dtype=x.dtype, device=x.device)
    with torch.npu.device(x.device):
        _rms_norm_bwd_kernel(batch_size, dim, has_gamma, aiv_cores, bwd_dma_rows)(
            dy.view(batch_size, dim), x.view(batch_size, dim), weight, rstd, dx.view(batch_size, dim), dg_partial
        )
        dgamma = dg_partial.sum(dim=0).to(gamma.dtype) if has_gamma else None
    return dx, dgamma
