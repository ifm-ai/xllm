from typing import NamedTuple, Tuple

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx, once_differentiable

from .triton.triton_ihc_common import IHCCache, _gate_layout, _read_layout
from .triton.triton_ihc_fwd import ihc_read_fwd, ihc_write_fwd
from .triton.triton_ihc_bwd import ihc_read_bwd, ihc_write_bwd

__all__ = ["IHCWriteContext", "ihc_read", "ihc_write"]


class IHCWriteContext(NamedTuple):
    """What ihc_write needs from the ihc_read before it."""

    streams: Tensor
    b: Tensor  # the write gates
    backend: str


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
    heads, dim = _read_layout(streams, weight, bias, scale)
    # Each head projects only its slice of the four streams. The sublayer sees their concatenation.
    x = streams.float().unflatten(-1, (heads, dim)).transpose(-3, -2)
    v = x.flatten(-2)
    rstd = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + eps)
    logits = torch.einsum('...hi,hij->...hj', v, weight.float().reshape(heads, 4 * dim, 8)) * rstd
    pre, post = logits.chunk(2, dim=-1)
    bias_pre, bias_post = bias.float().chunk(2, dim=-1)
    alpha_pre, alpha_post = scale.float().chunk(2, dim=-1)
    a = torch.sigmoid(alpha_pre * pre + bias_pre)
    b = 2.0 * torch.sigmoid(alpha_post * post + bias_post)
    h = torch.sum(a.unsqueeze(-1) * x, dim=-2).flatten(-2).to(streams.dtype)
    return h, b.reshape(*streams.shape[:-2], *scale.shape[:-1], 4), streams


def ihc_read(
    streams: Tensor,
    weight: Tensor,
    bias: Tensor,
    scale: Tensor,
    eps: float,
    backend: str = 'triton',
) -> Tuple[Tensor, IHCWriteContext]:
    """Read [..., 4, D] streams using H independent projections stacked into [4D, 8].

    Bias [H, 8] and scale [H, 2] define H. With a single head the head axis may be omitted.
    """
    if backend == 'torch':
        h, b, streams = _ihc_read_torch(streams, weight, bias, scale, eps)
    elif backend == 'triton':
        assert streams.is_cuda, "IHC Triton backend requires CUDA tensors"
        h, b, streams = IHCReadFunc.apply(*(t.contiguous() for t in (streams, weight, bias, scale)), eps)
    else:
        raise ValueError(f"Unknown iHC backend: {backend}")
    return h, IHCWriteContext(streams, b, backend)


def ihc_write(y: Tensor, context: IHCWriteContext) -> Tensor:
    """Add the gated output of the attention or the FFN to every stream."""
    streams, b, backend = context
    if backend == 'torch':
        heads, dim = _gate_layout(y.shape, b)
        x = streams.float().unflatten(-1, (heads, dim))
        gates = b.reshape(*y.shape[:-1], heads, 4).transpose(-2, -1).unsqueeze(-1)
        update = y.float().unflatten(-1, (heads, dim)).unsqueeze(-3)
        return torch.addcmul(x, gates, update).flatten(-2).to(streams.dtype)
    if backend == 'triton':
        assert streams.is_cuda, "IHC Triton backend requires CUDA tensors"
        return IHCWriteFunc.apply(*(t.contiguous() for t in (streams, b, y)))
    raise ValueError(f"Unknown iHC backend: {backend}")
