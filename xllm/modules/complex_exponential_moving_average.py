from typing import Optional, Tuple
import math
import torch
from torch import nn
import torch.distributed as dist

from .fused_ops import (
    cema_scan,
    cema_coeffs
)
from xllm.distributed import (
    get_model_parallel_rank,
    get_model_parallel_world_size,
)
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.optim.roles import register_role

_c2r = torch.view_as_real
_r2c = torch.view_as_complex


def _reset_parameters(alpha, delta, theta, gamma, embed_dim, ndim):
    # delta & alpha
    nn.init.normal_(alpha, mean=0.0, std=0.2)
    nn.init.normal_(delta, mean=0.0, std=0.2)
    # sync global permuted index
    idx = torch.randperm(embed_dim)
    idx_ = idx.cuda()
    dist.broadcast(idx_, src=0)
    idx = idx_.to(idx.device)
    # theta
    freqs = math.log(embed_dim) / embed_dim
    freqs = torch.exp(torch.arange(1, embed_dim + 1, requires_grad=False) * -freqs)
    freqs = freqs[idx]
    freqs = freqs.to(theta)
    freqs = torch.log(freqs / (1.0 - freqs))
    with torch.no_grad():
        theta.copy_(freqs)
    # gamma
    nn.init.normal_(gamma, mean=0.0, std=math.sqrt(1.0 / ndim))
    with torch.no_grad():
        gamma[:, :, 1] = 0.0


class MultiHeadComplexEMA(nn.Module):
    """Complex Exponential Moving Average Layer.

    See "" for more details.
    """

    def __init__(
        self,
        embed_dim: int,
        ndim: int = 16,
        backend: str = 'seq',
        residual: bool = True
    ):
        super().__init__()
        # 'sequential' runs on x given as a B x D x L view of B x L x D memory.
        assert backend in ['cub', 'seq'], backend
        self.embed_dim = embed_dim
        self.ndim = ndim
        self.backend = backend
        self.residual = residual

        # Divide the weight matrix along the last dimension.
        world_size = get_model_parallel_world_size()
        self.dim_per_partition = divide_and_check_no_remainder(embed_dim, world_size)

        self.alpha = nn.Parameter(torch.empty(self.dim_per_partition, ndim))
        self.delta = nn.Parameter(torch.empty(self.dim_per_partition, ndim))
        self.theta = nn.Parameter(torch.empty(self.dim_per_partition))
        self.gamma = nn.Parameter(torch.empty(self.dim_per_partition, ndim, 2))
        # init parameters
        self._init_parameters()
        for name in ("alpha", "delta", "theta", "gamma"):  # roles (xllm/optim/roles.py)
            register_role(self, name, "hidden_vector")

    def _init_parameters(self):
        world_size = get_model_parallel_world_size()
        if world_size == 1:
            _reset_parameters(self.alpha, self.delta, self.theta, self.gamma, self.embed_dim, self.ndim)
            return None

        master_alpha = torch.empty(self.embed_dim, self.ndim, dtype=self.alpha.dtype, requires_grad=False)
        master_delta = torch.empty(self.embed_dim, self.ndim, dtype=self.delta.dtype, requires_grad=False)
        master_theta = torch.empty(self.embed_dim, dtype=self.theta.dtype, requires_grad=False)
        master_gamma = torch.empty(self.embed_dim, self.ndim, 2, dtype=self.gamma.dtype, requires_grad=False)

        _reset_parameters(master_alpha, master_delta, master_theta, master_gamma, self.embed_dim, self.ndim)
        rank = get_model_parallel_rank()
        my_alpha = torch.split(master_alpha, self.dim_per_partition, dim=0)[rank]
        my_delta = torch.split(master_delta, self.dim_per_partition, dim=0)[rank]
        my_theta = torch.split(master_theta, self.dim_per_partition, dim=0)[rank]
        my_gamma = torch.split(master_gamma, self.dim_per_partition, dim=0)[rank]

        with torch.no_grad():
            self.alpha.copy_(my_alpha)
            self.delta.copy_(my_delta)
            self.theta.copy_(my_theta)
            self.gamma.copy_(my_gamma)

        del master_alpha
        del master_delta
        del master_theta
        del master_gamma
        return None

    def forward(
        self,
        x: torch.Tensor,
        hx: Optional[torch.Tensor],
        bos_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # calc coeffs
        # D x N: p = sigmoid(alpha), q = polar(1 - p * sigmoid(delta), wavelets * angle),
        # angle = sigmoid(theta) * 2 pi / N.
        p, q, gamma = cema_coeffs(
            self.alpha.float(), self.delta.float(), self.theta.float(), self.gamma.float()
        )

        # B x L x D
        output, h = cema_scan(x, hx, p, q, gamma, bos_mask, self.backend, self.residual)
        return output, h

    def extra_repr(self) -> str:
        return 'edim={} ({}), ndim={}, backend={}, residual={}'.format(
            self.embed_dim, self.dim_per_partition, self.ndim, self.backend, self.residual
        )
