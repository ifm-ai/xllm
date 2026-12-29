import math

import torch
from torch import Tensor, nn

from xllm.modules.fused_ops import IHCWriteContext, ihc_read, ihc_write
from xllm.optim.muon_spec import register_muon
from xllm.optim.roles import register_role
from xllm.utils import get_init_fn
from .hc import HyperConnectionRead, HyperConnectionWrite

SPAN_RIDGE = 1e-4


def _separate_generator(device: torch.device) -> torch.Generator:
    """Seeded from the global random state, but leaves it alone: under the same seed, the other weights of the model
    start like those of a base model."""
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        seed = torch.randint(2 ** 62, (), device=device).item()
    return torch.Generator(device).manual_seed(seed)


class IdentityHyperConnectionRead(HyperConnectionRead):

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float, backend: str = 'triton'):
        super().__init__(model_dim, stream_width, num_heads, eps)
        self.backend = backend
        # Stack one projection per head so Muon can update the matrices independently.
        fan_in = stream_width * self.head_dim
        self.weight = nn.Parameter(torch.empty(self.n_local_heads * fan_in, 2 * stream_width))
        get_init_fn('gaussian', dim=fan_in)(self.weight, generator=_separate_generator(self.weight.device))

        # Keep the single-head checkpoint shapes. At zero logits read the mean and write the full update.
        head_shape = () if num_heads == 1 else (self.n_local_heads,)
        bias = torch.zeros(*head_shape, 2 * stream_width)
        bias[..., :stream_width] = -math.log(stream_width - 1)
        self.bias = nn.Parameter(bias)
        self.scale = nn.Parameter(torch.full((*head_shape, 2), 0.01))
        register_muon(self, "weight", layout="(h i) o", i=fan_in)
        register_role(self, "bias", "hidden_vector")
        register_role(self, "scale", "hidden_vector")

    def forward(self, streams: Tensor) -> tuple[Tensor, IHCWriteContext]:
        return ihc_read(streams, self.weight, self.bias, self.scale, self.eps, backend=self.backend)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}, backend={}'.format(
            self.model_dim, self.width, self.n_heads, self.n_local_heads, self.head_dim, self.eps, self.backend
        )


class IdentityHyperConnectionWrite(HyperConnectionWrite):

    def forward(self, y: Tensor, context: IHCWriteContext) -> Tensor:
        if not isinstance(context, IHCWriteContext):
            raise TypeError("iHC write requires the context returned by its read")
        return ihc_write(y, context)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.n_heads, self.n_local_heads, self.head_dim, self.eps
        )


def span_rejection(y: Tensor, streams: Tensor, heads: int, eps: float, ridge: float = SPAN_RIDGE) -> Tensor:
    """Remove from each head of y [..., D] its part in the span of that head's slices of the four streams [..., 4, D].

    The part along the mean stream goes entirely. The parts along the three contrasts between the streams go up to
    a ridge of `ridge` times the size of the mean stream, which keeps the solve well posed while the streams are close.
    """
    dtype = torch.promote_types(streams.dtype, torch.float32)
    a, b, c, d = streams.to(dtype).unflatten(-1, (heads, -1)).unbind(-3)
    mean = ((a + b) + (c + d)) / 4
    size = mean.square().sum(-1, keepdim=True) + eps * mean.shape[-1]
    u = y.to(dtype).unflatten(-1, (heads, -1))
    u = u - mean * ((u * mean).sum(-1, keepdim=True) / size)
    s = torch.stack([u, mean, ((a - b) + (c - d)) / 2, ((a + b) - (c + d)) / 2, ((a - b) - (c - d)) / 2], -2)
    gram = s @ s.mT
    along = gram[..., 1, 2:]
    system = gram[..., 2:, 2:] - along.unsqueeze(-1) * along.unsqueeze(-2) / size.unsqueeze(-1)
    system = system + ridge * size.unsqueeze(-1) * torch.eye(3, dtype=dtype, device=gram.device)
    coef = torch.linalg.solve(system, gram[..., 0, 2:])
    weights = torch.cat([torch.ones_like(size), (along * coef).sum(-1, keepdim=True) / size, -coef], -1)
    return (weights.unsqueeze(-2) @ s).squeeze(-2).flatten(-2).to(y.dtype)


class OrthoIdentityHyperConnectionWrite(IdentityHyperConnectionWrite):
    """iHC write of an output without its part in the span of the streams (https://arxiv.org/abs/2505.11881)."""

    def forward(self, y: Tensor, context: IHCWriteContext) -> Tensor:
        if not isinstance(context, IHCWriteContext):
            raise TypeError("iHC write requires the context returned by its read")
        return ihc_write(span_rejection(y, context.streams, self.n_local_heads, self.eps), context)
