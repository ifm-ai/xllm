from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx, once_differentiable

from .triton.triton_ihc_common import IHCCache
from .triton.triton_ihc_fwd import ihc_read_fwd_kernel_fn, ihc_write_fwd_kernel_fn
from .triton.triton_ihc_bwd import ihc_read_bwd_kernel_fn, ihc_write_bwd_kernel_fn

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
        h, cache = ihc_read_fwd_kernel_fn(streams, weight, bias, scale, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(streams, weight, bias, scale, *cache)
        # Returning a view of streams lets IHCWriteFunc route its pass-through gradient (go)
        # straight into IHCReadFunc.backward, fusing dx_read + go into a single write.
        return h, cache.b, streams.view_as(streams)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: FunctionCtx,
        dh: Optional[Tensor],
        db: Optional[Tensor],
        go: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, None]:
        streams, weight, bias, scale, *cache = ctx.saved_tensors
        dx, dw, dbias, dscale = ihc_read_bwd_kernel_fn(dh, db, go, streams, weight, bias, scale, IHCCache(*cache))
        return dx, dw, dbias, dscale, None


class IHCWriteFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx: FunctionCtx, streams: Tensor, b: Tensor, y: Tensor) -> Tensor:
        ctx.save_for_backward(b, y)
        return ihc_write_fwd_kernel_fn(streams, b, y)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, go: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        b, y = ctx.saved_tensors
        db, dy = ihc_write_bwd_kernel_fn(go, b, y)
        return go, db, dy


def ihc_read(
    streams: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, eps: float
) -> Tuple[Tensor, Tensor, Tensor]:
    streams = streams.contiguous()
    if torch.is_grad_enabled() and any(t.requires_grad for t in (streams, weight, bias, scale)):
        return IHCReadFunc.apply(streams, weight, bias, scale, eps)
    h, cache = ihc_read_fwd_kernel_fn(streams, weight, bias, scale, eps)
    return h, cache.b, streams


def ihc_write(streams: Tensor, b: Tensor, y: Tensor) -> Tensor:
    streams = streams.contiguous()
    b = b.contiguous()
    if torch.is_grad_enabled() and any(t.requires_grad for t in (streams, b, y)):
        return IHCWriteFunc.apply(streams, b, y)
    return ihc_write_fwd_kernel_fn(streams, b, y)
