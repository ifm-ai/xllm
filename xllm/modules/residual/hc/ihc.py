import torch
from torch import Tensor, nn

from xllm.optim.muon_spec import register_muon
from xllm.utils import get_init_fn
from .hc import (
    HyperConnectionRead,
    HyperConnectionWrite
)


def _ihc_gates(streams: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, eps: float) -> Tensor:
    # B x L x N x D (fp32) -> B x L x N (fp32)
    v = streams.flatten(-2)
    rstd = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + eps)
    logits = torch.matmul(v, weight.float()) * rstd
    return torch.sigmoid(scale.float() * logits + bias.float())


class IdentityHyperConnectionRead(HyperConnectionRead):
    """
    Read of hyper-connections without stream mixing. With v = flatten(X) over the N streams of a token:
        logits = (v @ weight) / rms(v)              # N
        a = sigmoid(scale * logits + bias)          # read gates, 0.5 at init
        x = sum_i a_i X_i
    """

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)
        assert num_heads == 1, "IHC gates whole tokens: requires residual_heads=1"
        self.weight = nn.Parameter(torch.empty(stream_width * model_dim, stream_width))
        self.bias = nn.Parameter(torch.zeros(stream_width))
        self.scale = nn.Parameter(torch.full((1,), 0.01))
        get_init_fn('gaussian', dim=stream_width * model_dim)(self.weight)

        register_muon(self, "weight", layout="i o")

    def forward(self, streams) -> Tensor:
        # B x L x N x D -> B x L x D, accumulated in fp32 and rounded once
        x = streams.float()
        a = _ihc_gates(x, self.weight, self.bias, self.scale, self.eps)
        return torch.sum(a.unsqueeze(-1) * x, dim=-2).to(streams.dtype)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.num_heads, self.n_local_heads, self.head_dim, self.eps
        )


class IdentityHyperConnectionWrite(HyperConnectionWrite):
    """
    Write of hyper-connections without stream mixing. With v = flatten(X) over the N streams of a token:
        logits = (v @ weight) / rms(v)              # N
        b = 2 * sigmoid(scale * logits + bias)      # write gates, 1 at init
        X_i = X_i + b_i y
    """

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)
        assert num_heads == 1, "IHC gates whole tokens: requires residual_heads=1"
        self.weight = nn.Parameter(torch.empty(stream_width * model_dim, stream_width))
        self.bias = nn.Parameter(torch.zeros(stream_width))
        self.scale = nn.Parameter(torch.full((1,), 0.01))
        get_init_fn('gaussian', dim=stream_width * model_dim)(self.weight)

        register_muon(self, "weight", layout="i o")

    def forward(self, y, streams=None) -> Tensor:
        # B x L x D, B x L x N x D -> B x L x N x D, accumulated in fp32 and rounded once
        x = streams.float()
        b = 2.0 * _ihc_gates(x, self.weight, self.bias, self.scale, self.eps)
        return torch.addcmul(x, b.unsqueeze(-1), y.float().unsqueeze(-2)).to(streams.dtype)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.num_heads, self.n_local_heads, self.head_dim, self.eps
        )
