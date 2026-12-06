"""PyTorch reference for RMSNorm with FP32 computation."""

import torch

_EPSILON = 1e-7


def torch_ref(x: torch.Tensor, dim: int, gamma: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the reference with FP32 intermediates and cast ``Y`` back to the input dtype."""
    out_dtype = x.dtype
    xf = x.to(torch.float32)
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + _EPSILON)
    y = xf * rstd
    if gamma is not None:
        y = y * gamma.to(torch.float32)
    return y.to(out_dtype), rstd.reshape(x.shape[:-1]).to(torch.float32)


def forward_backward_ref(
    dy: torch.Tensor,
    x: torch.Tensor,
    dim: int,
    gamma: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return ``Y``, ``RSTD``, ``DX`` and optional ``DG`` using PyTorch autograd."""
    with torch.enable_grad():
        x_req = x.detach().clone().requires_grad_(True)
        gamma_req = gamma.detach().clone().requires_grad_(True) if gamma is not None else None
        y, rstd = torch_ref(x_req, dim, gamma_req)
        inputs = (x_req,) if gamma_req is None else (x_req, gamma_req)
        gradients = torch.autograd.grad(y, inputs, dy)
    dx = gradients[0]
    dg = None if gamma_req is None else gradients[1]
    return y.detach(), rstd.detach(), dx, dg
