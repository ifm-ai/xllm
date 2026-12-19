from typing import Tuple

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx, once_differentiable

from .triton.triton_ihc_common import IHCCache
from .triton.triton_ihc_fwd import ihc_read_fwd, ihc_write_fwd
from .triton.triton_ihc_bwd import ihc_read_bwd, ihc_write_bwd

__all__ = ["ihc_read", "ihc_write"]


class IHCReadFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        streams: Tensor,
        weight: Tensor,
        bias: Tensor,
        scale: Tensor,
        eps: float,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        h, cache = ihc_read_fwd(streams, weight, bias, scale, eps)
        ctx.save_for_backward(streams, weight, scale, *cache)
        # Returning a view of streams lets IHCWriteFunc route its pass-through gradient (go)
        # straight into IHCReadFunc.backward, fusing dx_read + go into a single write.
        return h, cache.b, streams.view_as(streams)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: FunctionCtx,
        dh: Tensor,
        db: Tensor,
        go: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, None]:
        streams, weight, scale, *cache = ctx.saved_tensors
        dx, dw, dbias, dscale = ihc_read_bwd(dh, db, go, streams, weight, scale, IHCCache(*cache))
        return dx, dw, dbias, dscale, None


class IHCWriteFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx: FunctionCtx, streams: Tensor, b: Tensor, y: Tensor) -> Tensor:
        ctx.save_for_backward(b, y)
        return ihc_write_fwd(streams, b, y)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, go: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        b, y = ctx.saved_tensors
        return go, *ihc_write_bwd(go, b, y)


def _ihc_read_torch(
    streams: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, eps: float
) -> Tuple[Tensor, Tensor, Tensor]:
    x = streams.float()
    v = x.flatten(-2)
    rstd = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + eps)
    logits = torch.matmul(v, weight.float()) * rstd
    pre, post = logits.chunk(2, dim=-1)
    bias_pre, bias_post = bias.float().chunk(2)
    alpha_pre, alpha_post = scale.float()
    a = torch.sigmoid(alpha_pre * pre + bias_pre)
    b = 2.0 * torch.sigmoid(alpha_post * post + bias_post)
    h = torch.sum(a.unsqueeze(-1) * x, dim=-2).to(streams.dtype)
    return h, b, streams


def ihc_read(
    streams: Tensor,
    weight: Tensor,
    bias: Tensor,
    scale: Tensor,
    eps: float,
    backend: str = 'triton',
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return the sublayer input, write gates, and residual tensor to pass to ihc_write."""
    if backend == 'torch':
        return _ihc_read_torch(streams, weight, bias, scale, eps)
    if backend == 'triton':
        assert streams.is_cuda, "IHC Triton backend requires CUDA tensors"
        return IHCReadFunc.apply(*(t.contiguous() for t in (streams, weight, bias, scale)), eps)
    raise ValueError(f"Unknown iHC backend: {backend}")


def ihc_write(streams: Tensor, b: Tensor, y: Tensor, backend: str = 'triton') -> Tensor:
    """Add the gated update to every stream."""
    if backend == 'torch':
        return torch.addcmul(streams.float(), b.unsqueeze(-1), y.float().unsqueeze(-2)).to(streams.dtype)
    if backend == 'triton':
        assert streams.is_cuda, "IHC Triton backend requires CUDA tensors"
        return IHCWriteFunc.apply(*(t.contiguous() for t in (streams, b, y)))
    raise ValueError(f"Unknown iHC backend: {backend}")
