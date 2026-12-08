from typing import Optional, Tuple

import torch
from torch.autograd.function import FunctionCtx
from xllm_extension.ops import (
    group_timestep_decay_norm_cub_fwd,
    group_timestep_decay_norm_cub_bwd,
)


class _CausalEMAMeanFunc(torch.autograd.Function):
    """Differentiable causal EMA mean wrapper around xLLM's CUB TimeNorm op."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        bos_mask: Optional[torch.Tensor],
        prev_count: torch.Tensor,
        prev_mean: torch.Tensor,
        prev_var: torch.Tensor,
        num_groups: int,
        padding_mask: Optional[torch.Tensor],
        beta1: float,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        assert D % num_groups == 0, f"D={D} must be divisible by num_groups={num_groups}"
        with torch.no_grad():
            ones = torch.ones((D,), device=x.device, dtype=x.dtype)
            zeros = torch.zeros_like(ones)
            _, count, mean, var, cummean, _ = group_timestep_decay_norm_cub_fwd(
                x, bos_mask, prev_count, prev_mean, prev_var, ones, zeros,
                padding_mask, num_groups, beta1, 1e-6, eps,
            )
        assert cummean.shape == (B, num_groups, L), f"Unexpected cummean shape {cummean.shape}"
        mu_c = cummean.transpose(1, 2).contiguous()
        ctx.save_for_backward(bos_mask, prev_count, padding_mask)
        ctx.B = B
        ctx.L = L
        ctx.D = D
        ctx.num_groups = num_groups
        ctx.beta1 = beta1
        ctx.x_dtype = x.dtype
        ctx.stats_dtype = prev_mean.dtype
        ctx.var_dtype = prev_var.dtype
        ctx.mark_non_differentiable(count, var)
        return mu_c, count, mean, var

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        d_mu_c: Optional[torch.Tensor],
        _,
        mean_grad: Optional[torch.Tensor],
        __,
    ):
        bos_mask, prev_count, padding_mask = ctx.saved_tensors
        B, L, D = ctx.B, ctx.L, ctx.D
        G = ctx.num_groups
        Dg = D // G
        K_DUMMY = 8
        device = prev_count.device

        x_dummy = torch.zeros((B, L, G * K_DUMMY), device=device, dtype=torch.float32)
        g_mu = (
            d_mu_c.float()
            if d_mu_c is not None
            else torch.zeros((B, L, G), device=device, dtype=torch.float32)
        )
        dy_dummy = (
            (-g_mu.unsqueeze(-1) / float(K_DUMMY))
            .expand(B, L, G, K_DUMMY)
            .reshape(B, L, G * K_DUMMY)
            .contiguous()
        )
        ones_g = torch.ones((G * K_DUMMY,), device=device, dtype=torch.float32)
        zeros_cum = torch.zeros((B, G, L), device=device, dtype=torch.float32)
        ones_rstd = torch.ones((B, G, L), device=device, dtype=torch.float32)
        mg = (
            mean_grad.float().contiguous()
            if mean_grad is not None
            else torch.zeros((B, G), device=device, dtype=torch.float32)
        )
        vg = torch.zeros((B, G), device=device, dtype=torch.float32)

        dx_dummy, prev_mean_grad, _, _, _ = group_timestep_decay_norm_cub_bwd(
            dy_dummy, mg, vg, x_dummy, prev_count, bos_mask, zeros_cum, ones_rstd, ones_g,
            padding_mask, G, ctx.beta1, 1e-6,
        )
        du = (dx_dummy[:, :, ::K_DUMMY] - dy_dummy[:, :, ::K_DUMMY]) * float(K_DUMMY)
        dx = (du / float(Dg)).unsqueeze(-1).expand(B, L, G, Dg).reshape(B, L, D).to(ctx.x_dtype)
        prev_mean_grad = prev_mean_grad.to(ctx.stats_dtype)
        prev_var_grad = torch.zeros((B, G), device=device, dtype=ctx.var_dtype)
        return dx, None, None, prev_mean_grad, prev_var_grad, None, None, None, None


def _crms_and_log_rms_nopad(
    x: torch.Tensor,
    mu_c: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    num_groups: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, L, D = x.shape
    G = num_groups
    Dg = D // G
    xc = x.view(B, L, G, Dg).float() - mu_c.unsqueeze(-1)
    ms = (xc * xc).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(ms + eps)
    y = (xc * rstd * gamma.view(1, 1, G, Dg).float() + beta.view(1, 1, G, Dg).float()).to(x.dtype)
    e_db = (0.5 * torch.log((ms + eps).squeeze(-1))).detach()
    return y.view(B, L, D), e_db


def _crms_and_log_rms_pad(
    x: torch.Tensor,
    mu_c: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    padding_mask: torch.Tensor,
    num_groups: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, L, D = x.shape
    G = num_groups
    Dg = D // G
    xc = x.view(B, L, G, Dg).float() - mu_c.unsqueeze(-1)
    ms = (xc * xc).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(ms + eps)
    y = (xc * rstd * gamma.view(1, 1, G, Dg).float() + beta.view(1, 1, G, Dg).float()).to(x.dtype)
    y = y.masked_fill((padding_mask != 0).unsqueeze(-1).unsqueeze(-1), 0.0)
    e_db = (0.5 * torch.log((ms + eps).squeeze(-1))).detach()
    return y.view(B, L, D), e_db


_COMPILED_NOPAD = None
_COMPILED_PAD = None


def _get_compiled_fns():
    global _COMPILED_NOPAD, _COMPILED_PAD
    if _COMPILED_NOPAD is None:
        _COMPILED_NOPAD = torch.compile(_crms_and_log_rms_nopad)
        _COMPILED_PAD = torch.compile(_crms_and_log_rms_pad)
    return _COMPILED_NOPAD, _COMPILED_PAD


@torch.no_grad()
def _qkv_tanh_from_edb(
    e_db: torch.Tensor,
    bos_mask: Optional[torch.Tensor],
    prev_count: torch.Tensor,
    prev_e_ema: torch.Tensor,
    padding_mask: Optional[torch.Tensor],
    num_groups: int,
    beta2_slow: float,
    c_scale: float,
    eps: float,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, L, G = e_db.shape
    if padding_mask is not None:
        e_db = e_db.masked_fill((padding_mask != 0).unsqueeze(-1), 0.0)
    Dg_rep = 8
    e_rep = (
        e_db.float()
        .unsqueeze(-1)
        .expand(B, L, G, Dg_rep)
        .reshape(B, L, G * Dg_rep)
        .contiguous()
    )
    ones_r = torch.ones(G * Dg_rep, device=e_db.device, dtype=torch.float32)
    zeros_r = torch.zeros(G * Dg_rep, device=e_db.device, dtype=torch.float32)
    z_var = torch.zeros((B, G), device=e_db.device, dtype=torch.float32)
    _, _, e_mean, _, u_cum, _ = group_timestep_decay_norm_cub_fwd(
        e_rep, bos_mask, prev_count, prev_e_ema.float(), z_var, ones_r, zeros_r,
        padding_mask, G, beta2_slow, 1e-6, eps,
    )
    assert u_cum.shape == (B, G, L), f"Unexpected u_cum shape {u_cum.shape}"
    u_db = u_cum.transpose(1, 2).float()
    delta = (e_db - u_db).clamp(-10.0, 10.0)
    if padding_mask is not None:
        delta = delta.masked_fill((padding_mask != 0).unsqueeze(-1), 0.0)
    g_group = torch.exp(float(c_scale) * torch.tanh(delta))
    return g_group.unsqueeze(-1).to(out_dtype), e_mean.to(prev_e_ema.dtype)


def crms_and_qkv_tanh(
    x: torch.Tensor,
    bos_mask: Optional[torch.Tensor],
    prev_count: torch.Tensor,
    prev_mean: torch.Tensor,
    prev_var: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    num_groups: int,
    padding_mask: Optional[torch.Tensor] = None,
    beta1: float = 0.999,
    beta2_slow: float = 0.9999,
    c_scale: float = 0.0,
    eps: float = 1e-5,
    use_compile: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Centered-RMS TimeNorm plus optional detached bounded pre-QKV surprise gain."""
    mu_c, count, mean, var = _CausalEMAMeanFunc.apply(
        x, bos_mask, prev_count, prev_mean, prev_var, num_groups, padding_mask, beta1, eps,
    )
    if use_compile:
        fn_nopad, fn_pad = _get_compiled_fns()
        if padding_mask is None:
            y, e_db = fn_nopad(x, mu_c, gamma, beta, num_groups, eps)
        else:
            y, e_db = fn_pad(x, mu_c, gamma, beta, padding_mask, num_groups, eps)
    else:
        if padding_mask is None:
            y, e_db = _crms_and_log_rms_nopad(x, mu_c, gamma, beta, num_groups, eps)
        else:
            y, e_db = _crms_and_log_rms_pad(x, mu_c, gamma, beta, padding_mask, num_groups, eps)

    if c_scale == 0.0:
        return y, count, mean, var, None

    # Carry slow log-RMS EMA state in the unused prev_var slot for exact streaming/CP parity.
    g_qkv, e_mean = _qkv_tanh_from_edb(
        e_db, bos_mask, prev_count, prev_var, padding_mask,
        num_groups, beta2_slow, c_scale, eps, x.dtype,
    )
    return y, count, mean, e_mean, g_qkv
