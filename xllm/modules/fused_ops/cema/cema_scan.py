from typing import Optional, Tuple, Any
import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

from xllm_extension.ops import (
    cema_cub_scan_fwd,
    cema_cub_scan_bwd,
    cema_sequential_scan_fwd,
    cema_sequential_scan_bwd,
)


class CEMAScanFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x:Tensor,
        hx: Optional[Tensor],
        p: Tensor,
        q: Tensor,
        gamma: Tensor,
        bos_mask: Optional[Tensor],
        backend: str,
        residual: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # y = scan(x), plus x with residual (in the kernel for the sequential backend).
        y, h, states = cema_scan_fwd(
            x, hx, p, q, gamma, bos_mask, backend, residual
        )
        if states is None:
            states = ()

        ctx.backend = backend
        ctx.residual = residual
        # An unused h gets no gradient, so the kernels skip the h_grad terms.
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, hx, p, q, gamma, bos_mask, *states)
        return y, h

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        y_grad: Optional[torch.Tensor],
        h_grad: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor],
               torch.Tensor, torch.Tensor, torch.Tensor,
               None, None, None]:
        backend = ctx.backend
        residual = ctx.residual
        x, hx, p, q, gamma, bos_mask, *states = ctx.saved_tensors

        x_grad, hx_grad, p_grad, q_grad, gamma_grad = cema_scan_bwd(
            y_grad, h_grad, x, hx, p, q, gamma, bos_mask, states, backend, residual
        )
        return x_grad, hx_grad, p_grad, q_grad, gamma_grad, None, None, None


def cema_scan(
    x:torch.Tensor,
    hx: Optional[torch.Tensor],
    p: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    bos_mask: Optional[torch.Tensor],
    backend: str,
    residual: bool = True,
) -> Tuple[Tensor, Tensor]:
    """
    Args:
        x (Tensor): (batch, seqlen, dim)
        hx (Tensor: optional): (batch, dim, ndim)
        p (Tensor): (dim, ndim)
        q (Tensor): (dim, ndim)
        gamma (Tensor): (dim, ndim)
        bos_mask (Optional[Tensor]): (batch, seqlen)
        backend (str): backend name
        residual (bool): Whether apply residual in out

    Return:
        y (Tensor): (batch, seqlen, dim)
        h (Tensor: optional): (batch, dim, ndim)
    """
    return CEMAScanFunc.apply(
        x, hx, p, q, gamma, bos_mask, backend, residual
    )


def cema_scan_fwd(
    x:torch.Tensor,
    hx: Optional[torch.Tensor],
    p: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    bos_mask: Optional[torch.Tensor],
    backend: str,
    residual: bool = True,
) -> Tuple[Tensor, Tensor, Optional[Tuple[Any]]]:
    """
    Args:
        x (Tensor): (batch, seqlen, dim)
        hx (Tensor: optional): (batch, dim, ndim)
        p (Tensor): (dim, ndim)
        q (Tensor): (dim, ndim)
        gamma (Tensor): (dim, ndim)
        bos_mask (Optional[Tensor]): (batch, seqlen)
        backend (str): backend name
        residual (bool): Whether apply residual in out

    Return:
        y (Tensor): (batch, seqlen, dim)
        h (Tensor: optional): (batch, dim, ndim)
        states: states for backward
    """
    if backend == 'seq':
        # x is a B x D x L view of B x L x D memory; so is y.
        y, h = cema_sequential_scan_fwd(x, p, q, gamma, bos_mask, hx, residual)
        states = None
    elif backend == 'cub':
        # B x D x L
        x = x.transpose(1, 2)
        y, h, chunk_decay, chunk_gain = cema_cub_scan_fwd(x, p, q, gamma, bos_mask, hx)
        if residual:
            y = y + x
        # B x L x D
        y = y.transpose(1, 2)
        states = (chunk_decay, chunk_gain)
    else:
        raise ValueError(f"Unknown backend: {backend}.")

    return y, h, states


def cema_scan_bwd(
    y_grad: Tensor,
    h_grad: Optional[Tensor],
    x: Tensor,
    hx: Optional[torch.Tensor],
    p: Tensor,
    q: Tensor,
    gamma: Tensor,
    bos_mask: Optional[Tensor],
    states: Optional[Tuple[Any]],
    backend: str,
    residual: bool = True,
) -> Tuple[Tensor, Optional[Tensor], Tensor, Tensor, Tensor]:
    """
    Args:
        y_grad (Tensor): (batch, seqlen, dim)
        h_grad (Tensor: optional): (batch, dim, ndim)
        x (Tensor): (batch, seqlen, dim)
        hx (Tensor: optional): (batch, dim, ndim)
        p (Tensor): (dim, ndim)
        q (Tensor): (dim, ndim)
        gamma (Tensor): (dim, ndim)
        bos_mask (Optional[Tensor]): (batch, seqlen)
        states (optional): states for backward
        backend (str): backend name
        residual (bool): Whether apply residual in out

    Return:
        y (Tensor): (batch, seqlen, dim)
    """
    if y_grad is None:
        y_grad = torch.zeros_like(x)

    if backend == 'seq':
        assert states is None
        x_grad, p_grad, q_grad, gamma_grad, hx_grad = cema_sequential_scan_bwd(
            y_grad, h_grad, x, p, q, gamma, bos_mask, hx, residual
        )
    elif backend == 'cub':
        if h_grad is None:
            h_grad = torch.zeros(x.size(0), x.size(1), p.size(1), dtype=q.dtype, device=x.device)
        # B x D x L
        y_grad = y_grad.transpose(1, 2)
        x_grad, p_grad, q_grad, gamma_grad, hx_grad = cema_cub_scan_bwd(
            y_grad, h_grad, *states, x.transpose(1, 2), p, q, gamma, bos_mask
        )
        if residual:
            x_grad = x_grad + y_grad
        # B x L x D
        x_grad = x_grad.transpose(1, 2)
    else:
        raise ValueError(f"Unknown backend: {backend}.")

    hx_grad = None if hx is None else hx_grad
    return x_grad, hx_grad, p_grad, q_grad, gamma_grad
