import math
from typing import NamedTuple, Optional

import torch
from torch import Tensor, nn

from xllm.modules.fused_ops import ihc_read, ihc_write
from xllm.optim.muon_spec import register_muon
from xllm.utils import get_init_fn
from .hc import HyperConnectionRead, HyperConnectionWrite


class _ReadState(NamedTuple):
    """Keep the original input for pairing and the autograd view for the residual update."""

    read_streams: Tensor
    write_to: Tensor
    b: Tensor
    backend: str


class IdentityHyperConnectionRead(HyperConnectionRead):

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float, backend: str = 'triton'):
        super().__init__(model_dim, stream_width, num_heads, eps)
        assert num_heads == 1, "IHC gates whole tokens: requires residual_heads=1"
        self.backend = backend
        self.weight = nn.Parameter(torch.empty(stream_width * model_dim, 2 * stream_width))
        # At zero logits the read averages the streams and the write adds the full update.
        bias = torch.zeros(2 * stream_width)
        bias[:stream_width] = -math.log(stream_width - 1)
        self.bias = nn.Parameter(bias)
        self.scale = nn.Parameter(torch.full((2,), 0.01))
        get_init_fn('gaussian', dim=stream_width * model_dim)(self.weight)

        register_muon(self, "weight", layout="i o")
        self._write: Optional[IdentityHyperConnectionWrite] = None

    def pair(self, write: 'IdentityHyperConnectionWrite') -> None:
        # The block registers read and write as siblings. Avoid registering write twice.
        object.__setattr__(self, '_write', write)

    def forward(self, streams: Tensor) -> Tensor:
        write = self._write
        assert write is not None, "IHC read has no paired write: build them with build_residual"
        if write.read_state is not None:
            raise RuntimeError("IHC read again before the write of its previous read")
        h, b, write_to = ihc_read(streams, self.weight, self.bias, self.scale, self.eps, backend=self.backend)
        write.read_state = _ReadState(streams, write_to, b, self.backend)
        return h

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}, backend={}'.format(
            self.model_dim, self.width, self.n_heads, self.n_local_heads, self.head_dim, self.eps, self.backend
        )


class IdentityHyperConnectionWrite(HyperConnectionWrite):

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)
        assert num_heads == 1, "IHC gates whole tokens: requires residual_heads=1"
        self.read_state: Optional[_ReadState] = None

    def forward(
        self, y: Tensor, streams: Optional[Tensor] = None,
    ) -> Tensor:
        read_state, self.read_state = self.read_state, None
        if read_state is None or read_state.read_streams is not streams:
            raise RuntimeError("IHC write needs the gates of its read on the same streams")
        return ihc_write(read_state.write_to, read_state.b, y, backend=read_state.backend)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.n_heads, self.n_local_heads, self.head_dim, self.eps
        )
