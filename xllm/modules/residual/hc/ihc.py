import math

import torch
from torch import Tensor, nn

from xllm.distributed import get_model_parallel_rank
from xllm.modules.fused_ops import IHCWriteContext, ihc_read, ihc_write
from xllm.optim.muon_spec import register_muon
from xllm.utils import get_init_fn
from .hc import HyperConnectionRead, HyperConnectionWrite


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
        # Initialize in global head order so a fixed seed gives the same model at any TP size.
        weight = torch.empty(num_heads * fan_in, 2 * stream_width)
        get_init_fn('gaussian', dim=fan_in)(weight, generator=_separate_generator(weight.device))
        if self.n_local_heads < num_heads:
            weight = weight.split(self.n_local_heads * fan_in)[get_model_parallel_rank()].clone()
        self.weight = nn.Parameter(weight)

        # Keep the single-head checkpoint shapes. At zero logits read the mean and write the full update.
        head_shape = () if num_heads == 1 else (self.n_local_heads,)
        bias = torch.zeros(*head_shape, 2 * stream_width)
        bias[..., :stream_width] = -math.log(stream_width - 1)
        self.bias = nn.Parameter(bias)
        self.scale = nn.Parameter(torch.full((*head_shape, 2), 0.01))
        register_muon(self, "weight", layout="(h i) o", i=fan_in, tp_dim=0)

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
