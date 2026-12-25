from typing import Optional, Tuple, Any
import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

from xllm_extension.ops import (
    cema_coeffs_fwd as coeffs_fwd,
    cema_coeffs_bwd as coeffs_bwd
)

_c2r = torch.view_as_real
_r2c = torch.view_as_complex


class CEMACoeffsFunc(torch.autograd.Function):
    """p and q from alpha, delta and theta, one kernel each way."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        alpha: Tensor,
        delta: Tensor,
        theta: Tensor,
        gamma: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        ctx.save_for_backward(alpha, delta, theta, gamma)
        return cema_coeffs_fwd(alpha, delta, theta, gamma)

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        p_grad: Tensor,
        q_grad: Tensor,
        gamma_grad: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        alpha, delta, theta, gamma = ctx.saved_tensors
        return cema_coeffs_bwd(p_grad, q_grad, gamma_grad, alpha, delta, theta)


def cema_coeffs(
    alpha: Tensor, delta: Tensor, theta: Tensor, gamma: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    return CEMACoeffsFunc.apply(alpha, delta, theta, gamma)


def cema_coeffs_fwd(
    alpha: Tensor,
    delta: Tensor,
    theta: Tensor,
    gamma: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    p, q = coeffs_fwd(alpha, delta, theta)
    # D x N
    gamma = _r2c(gamma)
    return p, q, gamma


def cema_coeffs_bwd(
    p_grad: Tensor,
    q_grad: Tensor,
    gamma_grad: Tensor,
    alpha: Tensor,
    delta: Tensor,
    theta: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    alpha_grad, delta_grad, theta_grad = coeffs_bwd(
        p_grad, q_grad, alpha, delta, theta
    )
    # grad of gamma
    gamma_grad = _c2r(gamma_grad)
    return alpha_grad, delta_grad, theta_grad, gamma_grad
