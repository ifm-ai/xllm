import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from xllm.modules.fused_ops import rejection
from xllm.optim.muon_spec import register_muon
from xllm.utils import get_init_fn
from .hc import HyperConnectionRead, HyperConnectionWrite

ROTATION_SCALE = 0.01


def quaternion_rotation(logits: Tensor) -> Tensor:
    """[..., 8] -> [..., 4, 4] in SO(4): x -> q x conj(r), q and r the unit quaternions along
    (1 + l0, l1, l2, l3) and (1 + l4, l5, l6, l7). Zero logits give the identity."""
    one = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=logits.dtype, device=logits.device)
    (w, x, y, z), (a, b, c, d) = (F.normalize(v + one, dim=-1).unbind(-1) for v in logits.chunk(2, dim=-1))
    left = torch.stack([w, -x, -y, -z, x, w, -z, y, y, z, w, -x, z, -y, x, w], -1)
    right = torch.stack([a, b, c, d, -b, a, -d, c, -c, d, a, -b, -d, -c, b, a], -1)
    return left.unflatten(-1, (4, 4)) @ right.unflatten(-1, (4, 4))


class _Controller:
    """Each residual head projects its slice of all the streams to the logits of its gates."""

    def init_controller(self, num_logits: int):
        assert self.n_local_heads == self.n_heads, 'ohc does not support tensor parallelism yet'
        fan_in = self.width * self.head_dim
        self.weight = nn.Parameter(get_init_fn('gaussian', dim=fan_in)(torch.empty(self.n_heads * fan_in, num_logits)))
        self.bias = nn.Parameter(torch.zeros(self.n_heads, num_logits))
        self.scale = nn.Parameter(torch.full((self.n_heads, 1), 0.01))
        register_muon(self, "weight", layout="(h i) o", i=fan_in)

    def by_head(self, streams: Tensor) -> Tensor:
        """[B, L, N, D] -> [B, L, H, N, d], at least FP32."""
        x = streams.to(torch.promote_types(streams.dtype, torch.float32))
        return x.unflatten(-1, (self.n_heads, -1)).transpose(-3, -2)

    def logits(self, x: Tensor) -> Tensor:
        v = x.flatten(-2)
        v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps)
        return torch.einsum('...hi,hio->...ho', v, self.weight.to(v.dtype).unflatten(0, (self.n_heads, -1)))

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={}, head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.n_heads, self.head_dim, self.eps
        )


class OrthogonalHyperConnectionRead(_Controller, HyperConnectionRead):
    """h = sum_i a_i X_i per head, a = sigmoid in (0, 1)."""

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)
        self.init_controller(stream_width)
        nn.init.constant_(self.bias, -math.log(stream_width - 1))  # zero logits read the mean of the streams

    def forward(self, streams) -> Tensor:
        x = self.by_head(streams)
        a = torch.sigmoid(self.scale * self.logits(x) + self.bias)
        return (a.unsqueeze(-1) * x).sum(-2).flatten(-2).to(streams.dtype)


class OrthogonalHyperConnectionWrite(_Controller, HyperConnectionWrite):
    """X_i <- (R X)_i + b_i y per head, R in SO(4) (oHC, https://arxiv.org/abs/2609.02672), b = 2 sigmoid in (0, 2).

    With ortho_write, y first loses its part along sum_i b_i (R X)_i (https://arxiv.org/abs/2505.11881). R keeps the
    energy of a head's four streams and such a write only adds to it: |X'|^2 = |X|^2 + |b|^2 |y|^2.
    """

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float, ortho_write: bool = False):
        super().__init__(model_dim, stream_width, num_heads, eps)
        self.ortho_write = ortho_write
        self.init_controller(stream_width + 8)

    def forward(self, y, streams=None) -> Tensor:
        n = self.width
        x = self.by_head(streams)
        logits = self.logits(x)
        b = 2.0 * torch.sigmoid(self.scale * logits[..., :n] + self.bias[:, :n]).unsqueeze(-1)
        x = quaternion_rotation(ROTATION_SCALE * logits[..., n:] + self.bias[:, n:]) @ x
        y = y.to(x.dtype).unflatten(-1, (self.n_heads, -1))
        if self.ortho_write:
            k = (b * x).sum(-2)
            y = rejection(y, k * torch.rsqrt(k.square().mean(-1, keepdim=True) + self.eps))
        return torch.addcmul(x, b, y.unsqueeze(-2)).transpose(-3, -2).flatten(-2).to(streams.dtype)

    def extra_repr(self) -> str:
        return super().extra_repr() + ', ortho_write={}'.format(self.ortho_write)
