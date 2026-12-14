import math
from functools import cache
from typing import Optional, Tuple

import torch
import torch.nn as nn

from torch.autograd.function import FunctionCtx
from torch.nn.parameter import Parameter

from xllm_extension.ops import (
    group_timestep_decay_norm_cub_fwd,
    group_timestep_decay_norm_lookback_fwd,
    group_timestep_decay_norm_cub_bwd,
    group_timestep_decay_norm_lookback_bwd,
)

from xllm.distributed import get_model_parallel_world_size
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.model_parallel.mappings import gather_from_model_parallel_region


class TimestepDecayNormFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: FunctionCtx,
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
        beta2: float = 0.9999,
        eps: float = 1e-5,
        memory_efficient: bool = False,
        backend: str = 'cub',
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if backend == 'cub':
            y, count, mean, var, cummean, cumrstd = group_timestep_decay_norm_cub_fwd(
                x, bos_mask, prev_count, prev_mean, prev_var, gamma, beta, padding_mask, num_groups, beta1, beta2, eps,
            )
            ctx.save_for_backward(x, bos_mask, prev_count, cummean, cumrstd, gamma, beta, padding_mask)
        else:
            y, count, mean, var, cummean, cumrstd = group_timestep_decay_norm_lookback_fwd(
                x, bos_mask, prev_count, prev_mean, prev_var, gamma, beta, padding_mask, num_groups, beta1, beta2, eps,
            )
            ctx.save_for_backward(x if not memory_efficient else y, bos_mask, prev_count, cummean, cumrstd, gamma, beta, padding_mask)
        ctx.num_groups = num_groups  # num_groups is not a torch.Tensor
        ctx.beta1 = beta1  # beta1 is not a torch.Tensor
        ctx.beta2 = beta2  # beta2 is not a torch.Tensor
        ctx.eps = eps  # eps is not a torch.Tensor
        ctx.memory_efficient = memory_efficient
        ctx.backend = backend
        return y, count, mean, var

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        y_grad: torch.Tensor,
        _,
        mean_grad: torch.Tensor,
        var_grad: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, None, None, None, None, None, None, None]:
        x_or_y, bos_mask, prev_count, cummean, cumrstd, gamma, beta, padding_mask = ctx.saved_tensors
        num_groups = ctx.num_groups
        beta1 = ctx.beta1
        beta2 = ctx.beta2
        eps = ctx.eps
        memory_efficient = ctx.memory_efficient
        backend = ctx.backend
        if backend == 'cub':
            x_grad, prev_mean_grad, prev_var_grad, gamma_grad, beta_grad = group_timestep_decay_norm_cub_bwd(
                y_grad, mean_grad, var_grad, x_or_y, prev_count, bos_mask, cummean, cumrstd, gamma,
                padding_mask, num_groups, beta1, beta2
            )
        else:
            x_grad, prev_mean_grad, prev_var_grad, gamma_grad, beta_grad = group_timestep_decay_norm_lookback_bwd(
                y_grad, mean_grad, var_grad, x_or_y, prev_count, bos_mask, cummean, cumrstd, gamma, beta,
                padding_mask, num_groups, beta1, beta2, eps, memory_efficient
            )
        return x_grad, None, None, prev_mean_grad, prev_var_grad, gamma_grad, beta_grad, None, None, None, None, None, None, None


timestep_decay_norm = TimestepDecayNormFunc.apply


@torch.no_grad()
def _ema_mean_fwd(
    x_g: torch.Tensor,
    bos_mask: Optional[torch.Tensor],
    prev_count: torch.Tensor,
    prev_mean: torch.Tensor,
    padding_mask: Optional[torch.Tensor],
    beta1: float,
    eps: float,
    backend: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, G = x_g.shape
    ones = torch.ones((G,), device=x_g.device, dtype=torch.float32)
    zeros = torch.zeros_like(ones)
    z_var = torch.zeros((B, G), device=x_g.device, dtype=torch.float32)
    fwd_op = group_timestep_decay_norm_cub_fwd if backend == 'cub' else group_timestep_decay_norm_lookback_fwd
    # Keep dummy beta2 > 0 (1e-6) so lookback never computes 0 * log(0) = NaN when count == 0.
    _, count, mean, _, cummean, _ = fwd_op(
        x_g, bos_mask, prev_count, prev_mean.float(), z_var, ones, zeros,
        padding_mask, G, beta1, 1e-6, eps,
    )
    return cummean.transpose(1, 2), count, mean


class _CausalGroupEMAMean(torch.autograd.Function):
    """Causal EMA of per-token group means using the scalar TimeNorm scan."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        bos_mask: Optional[torch.Tensor],
        prev_count: torch.Tensor,
        prev_mean: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        beta1: float,
        eps: float,
        backend: str,
        num_groups: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        grouped = x.unflatten(-1, (num_groups, -1))
        x_g = grouped.mean(dim=-1, dtype=torch.float32)
        mu_c, count, mean = _ema_mean_fwd(
            x_g, bos_mask, prev_count, prev_mean, padding_mask, beta1, eps, backend,
        )
        ctx.save_for_backward(bos_mask, prev_count, padding_mask)
        ctx.B, ctx.L, ctx.G, ctx.group_width = grouped.shape
        ctx.input_dtype = x.dtype
        ctx.beta1 = beta1
        ctx.eps = eps
        ctx.backend = backend
        ctx.stats_dtype = prev_mean.dtype
        ctx.mark_non_differentiable(count)
        return mu_c, count, mean

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        d_mu_c: Optional[torch.Tensor],
        _,
        mean_grad: Optional[torch.Tensor],
    ):
        bos_mask, prev_count, padding_mask = ctx.saved_tensors
        B, L, G = ctx.B, ctx.L, ctx.G
        device = prev_count.device

        g_mu = (
            d_mu_c.float()
            if d_mu_c is not None
            else torch.zeros((B, L, G), device=device, dtype=torch.float32)
        )
        if padding_mask is not None:
            g_mu = g_mu.masked_fill((padding_mask != 0).unsqueeze(-1), 0.0)

        x_dummy = torch.zeros((B, L, G), device=device, dtype=torch.float32)
        zeros_cum = x_dummy.view(B, G, L)
        dy_dummy = (-g_mu).contiguous()
        ones_g = torch.ones((G,), device=device, dtype=torch.float32)
        ones_rstd = torch.ones((B, G, L), device=device, dtype=torch.float32)
        mg = (
            mean_grad.float().contiguous()
            if mean_grad is not None
            else torch.zeros((B, G), device=device, dtype=torch.float32)
        )
        vg = torch.zeros((B, G), device=device, dtype=torch.float32)

        if ctx.backend == 'cub':
            dx_dummy, prev_mean_grad, _, _, _ = group_timestep_decay_norm_cub_bwd(
                dy_dummy, mg, vg, x_dummy, prev_count, bos_mask, zeros_cum, ones_rstd, ones_g,
                padding_mask, G, ctx.beta1, 1e-6,
            )
        else:
            zeros_g = torch.zeros((G,), device=device, dtype=torch.float32)
            dx_dummy, prev_mean_grad, _, _, _ = group_timestep_decay_norm_lookback_bwd(
                dy_dummy, mg, vg, x_dummy, prev_count, bos_mask, zeros_cum, ones_rstd, ones_g,
                zeros_g, padding_mask, G, ctx.beta1, 1e-6, ctx.eps, False,
            )
        # With zero input and unit inverse RMS, the native backward computes
        # dy + J_mean.T @ (-dy). Remove its direct input gradient.
        # Each feature receives the same gradient. Divide and cast before expanding.
        grad = ((dx_dummy - dy_dummy) / ctx.group_width).to(ctx.input_dtype)
        dx = grad.unsqueeze(-1).expand(B, L, G, ctx.group_width).reshape(B, L, -1)
        return dx, None, None, prev_mean_grad.to(ctx.stats_dtype), None, None, None, None, None


def _crms_and_log_rms(
    x: torch.Tensor,
    mu_c: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    padding_mask: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    compute_edb: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, L, D = x.shape
    G = num_groups
    Dg = D // G
    xc = x.reshape(B, L, G, Dg).float() - mu_c.unsqueeze(-1)
    ms = (xc * xc).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(ms + eps)
    y = (xc * rstd * gamma.view(1, 1, G, Dg).float() + beta.view(1, 1, G, Dg).float()).to(x.dtype)
    if padding_mask is not None:
        y = y.masked_fill((padding_mask != 0).unsqueeze(-1).unsqueeze(-1), 0.0)
    e_db = (0.5 * torch.log((ms + eps).squeeze(-1))).detach() if compute_edb else None
    return y.view(B, L, D), e_db


@cache
def _get_compiled_crms():
    return torch.compile(_crms_and_log_rms)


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
    beta2: float = 0.9999,
    c_scale: float = 0.0,
    eps: float = 1e-5,
    backend: str = 'cub',
    use_compile: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Centered-RMS TimeNorm plus optional detached bounded pre-QKV surprise gain."""
    assert x.size(-1) % num_groups == 0, f"D={x.size(-1)} must be divisible by num_groups={num_groups}"
    mu_c, count, mean = _CausalGroupEMAMean.apply(
        x, bos_mask, prev_count, prev_mean, padding_mask, beta1, eps, backend, num_groups,
    )
    compute_edb = c_scale != 0.0
    fn = _get_compiled_crms() if use_compile else _crms_and_log_rms
    y, e_db = fn(x, mu_c, gamma, beta, padding_mask, num_groups, eps, compute_edb)

    if not compute_edb:
        return y, count, mean, torch.zeros_like(prev_var), None

    with torch.no_grad():
        # Carry slow log-RMS EMA state in the unused prev_var slot for exact streaming/CP parity.
        u_db, _, e_mean = _ema_mean_fwd(
            e_db, bos_mask, prev_count, prev_var, padding_mask, beta2, eps, backend,
        )
        delta = e_db - u_db
        if padding_mask is not None:
            delta = delta.masked_fill((padding_mask != 0).unsqueeze(-1), 0.0)
        g_qkv = torch.exp(float(c_scale) * torch.tanh(delta)).to(x.dtype)
    return y, count, mean, e_mean.to(prev_var.dtype), g_qkv


class TimestepDecayNorm(nn.Module):

    def __init__(
        self,
        num_features: int,
        num_groups: int,
        beta1: float = 0.999,
        beta2: float = 0.9999,
        eps: float = 1e-5,
        memory_efficient: bool = False,
        backend: str = 'cub',
        centered_rms: bool = False,
        qkv_surprise_scale: float = 0.0,
        use_compile: bool = True,
    ) -> None:

        super().__init__()

        self.num_features = num_features
        self.num_groups = num_groups

        assert num_groups < num_features and num_features % num_groups == 0
        assert backend in ['cub', 'lookback'], backend
        assert math.isfinite(qkv_surprise_scale) and qkv_surprise_scale >= 0.0
        if qkv_surprise_scale > 0.0:
            assert centered_rms, 'qkv_surprise_scale requires centered_rms=True'
        if backend == 'cub' and not centered_rms:
            assert not memory_efficient, 'timestep decay norm cub backend does not support memory efficient backward'

        # Divide the weight matrix along the last dimension.
        world_size = get_model_parallel_world_size()
        self.features_per_partition = divide_and_check_no_remainder(num_features, world_size)
        self.groups_per_partition = divide_and_check_no_remainder(num_groups, world_size)

        self.register_buffer("prior_count", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("prior_mean", torch.zeros(self.groups_per_partition))
        self.register_buffer("prior_var", torch.zeros(self.groups_per_partition))

        self.register_parameter("weight", Parameter(torch.zeros(self.features_per_partition)))
        self.register_parameter("bias", Parameter(torch.zeros(self.features_per_partition)))

        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.memory_efficient = memory_efficient
        self.backend = backend
        self.centered_rms = centered_rms
        self.qkv_surprise_scale = qkv_surprise_scale
        self.use_compile = use_compile

    def forward(
        self,
        x: torch.Tensor,
        bos_mask: Optional[torch.Tensor] = None,
        prev_count: Optional[torch.Tensor] = None,
        prev_mean: Optional[torch.Tensor] = None,
        prev_var: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        return_gain: bool = False,
    ):

        batch_size = x.size(0)
        if prev_count is None:
            prev_count = self.prior_count.expand(batch_size).contiguous()
        # Initialize the running mean/variance in fp32.
        if prev_mean is None:
            prev_mean = self.prior_mean.expand(batch_size, -1).float().contiguous()
        if prev_var is None:
            prev_var = self.prior_var.expand(batch_size, -1).float().contiguous()

        if self.centered_rms:
            y, count, mean, var, g_qkv = crms_and_qkv_tanh(
                x, bos_mask, prev_count, prev_mean, prev_var,
                self.weight + 1.0, self.bias, self.groups_per_partition,
                padding_mask=padding_mask, beta1=self.beta1, beta2=self.beta2,
                c_scale=self.qkv_surprise_scale, eps=self.eps,
                backend=self.backend, use_compile=self.use_compile,
            )
            if return_gain:
                return y, count, mean, var, g_qkv
            assert g_qkv is None, 'Pass return_gain=True when qkv_surprise_scale > 0'
            return y, count, mean, var

        output = timestep_decay_norm(
            x, bos_mask, prev_count, prev_mean, prev_var, self.weight + 1.0, self.bias,
            self.groups_per_partition, padding_mask, self.beta1, self.beta2,
            self.eps, self.memory_efficient, self.backend
        )
        return (*output, None) if return_gain else output

    def apply_gain(self, x: torch.Tensor, g_qkv: Optional[torch.Tensor]) -> torch.Tensor:
        if g_qkv is None:
            return x
        if x.size(-1) == self.features_per_partition:
            num_groups, gain = self.groups_per_partition, g_qkv
        else:
            assert x.size(-1) == self.num_features, f"Unexpected feature dim {x.size(-1)}"
            with torch.no_grad():
                gain = gather_from_model_parallel_region(g_qkv)
            num_groups = self.num_groups
        return (x.view(x.size(0), x.size(1), num_groups, -1) * gain.unsqueeze(-1)).view_as(x)

    def token_gain(self, g_qkv: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if g_qkv is None:
            return None
        with torch.no_grad():
            gain = gather_from_model_parallel_region(g_qkv)
            return gain.float().mean(dim=-1, keepdim=True).to(g_qkv.dtype)

    def extra_repr(self) -> str:
        base = (
            'num_features={num_features} ({features_per_partition}), '
            'num_groups={num_groups} ({groups_per_partition}), '
            'betas=({beta1}, {beta2}), eps={eps}, backend={backend}, '
            'memory_efficient={memory_efficient}'
        ).format(**self.__dict__)
        if self.centered_rms:
            base += f', centered_rms={self.centered_rms}, qkv_surprise_scale={self.qkv_surprise_scale}'
        return base
