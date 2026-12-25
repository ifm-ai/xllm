import torch
from torch import Tensor

from .hc import (
    HyperConnectionRead,
    HyperConnectionWrite
)


class IdentityHyperConnectionRead(HyperConnectionRead):
    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)

    def forward(self, streams) -> Tensor:
        raise NotImplemented

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.num_heads, self.n_local_heads, self.head_dim, self.eps
        )



class IdentityHyperConnectionWrite(HyperConnectionWrite):
    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)

    def forward(self, y, streams=None) -> Tensor:
        raise NotImplemented

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.num_heads, self.n_local_heads, self.head_dim, self.eps
        )
