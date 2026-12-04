from typing import Optional, Tuple
import torch
from torch.autograd.function import FunctionCtx

from xllm_extension.ops import (
    cema_blelloch_scan_fwd,
    cema_blelloch_scan_bwd,
    cema_cub_scan_fwd,
    cema_cub_scan_bwd,
    cema_sequential_scan_fwd,
    cema_sequential_scan_bwd,
)


class CEMABlellochScanFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x:torch.Tensor,
        hx: Optional[torch.Tensor],
        p: torch.Tensor,
        q: torch.Tensor,
        gamma: torch.Tensor,
        bos_mask: Optional[torch.Tensor],
        backend: str,
        residual: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # y = scan(x), plus x with residual (in the kernel for the sequential backend).
        if backend == 'sequential':
            # x is a B x D x L view of B x L x D memory; so is y.
            y, h = cema_sequential_scan_fwd(x.transpose(1, 2), p, q, gamma, bos_mask, hx, residual)
            y = y.transpose(1, 2)
            states = ()
        else:
            cema_scan_fwd = cema_cub_scan_fwd if backend == 'cub' else cema_blelloch_scan_fwd
            y, h, chunk_decay, chunk_gain = cema_scan_fwd(x, p, q, gamma, bos_mask, hx)
            states = (chunk_decay, chunk_gain)
            if residual:
                y = y + x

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
        if y_grad is None:
            y_grad = torch.zeros_like(x)

        if backend == 'sequential':
            x_grad, p_grad, q_grad, gamma_grad, hx_grad = cema_sequential_scan_bwd(
                y_grad.transpose(1, 2), h_grad, x.transpose(1, 2), p, q, gamma, bos_mask, hx, residual
            )
            x_grad = x_grad.transpose(1, 2)
        else:
            if h_grad is None:
                h_grad = torch.zeros(x.size(0), x.size(1), p.size(1), dtype=q.dtype, device=x.device)
            cema_scan_bwd = cema_cub_scan_bwd if backend == 'cub' else cema_blelloch_scan_bwd
            x_grad, p_grad, q_grad, gamma_grad, hx_grad = cema_scan_bwd(
                y_grad, h_grad, *states, x, p, q, gamma, bos_mask
            )
            if residual:
                x_grad = x_grad + y_grad
        hx_grad = None if hx is None else hx_grad

        return x_grad, hx_grad, p_grad, q_grad, gamma_grad, None, None, None


cema_blelloch_scan = CEMABlellochScanFunc.apply
