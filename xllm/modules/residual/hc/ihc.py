import math
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor, nn

from xllm.modules.fused_ops import ihc_read, ihc_write
from xllm.optim.muon_spec import register_muon
from xllm.utils import get_init_fn
from .hc import (
    HyperConnectionRead,
    HyperConnectionWrite
)


def _ihc_gates(streams: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, eps: float) -> Tuple[Tensor, Tensor]:
    v = streams.flatten(-2)
    rstd = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + eps)
    logits = torch.matmul(v, weight.float()) * rstd
    pre, post = logits.chunk(2, dim=-1)
    bias_pre, bias_post = bias.float().chunk(2)
    alpha_pre, alpha_post = scale.float()
    return torch.sigmoid(alpha_pre * pre + bias_pre), 2.0 * torch.sigmoid(alpha_post * post + bias_post)


class _ReadState(NamedTuple):
    read_streams: Tensor
    write_to: Tensor
    b: Tensor
    fused: bool


class IdentityHyperConnectionRead(HyperConnectionRead):

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float, backend: str = 'triton'):
        super().__init__(model_dim, stream_width, num_heads, eps)
        assert num_heads == 1, "IHC gates whole tokens: requires residual_heads=1"
        assert backend in ('triton', 'eager'), f"Unknown backend: {backend}."
        self.backend = backend
        self.weight = nn.Parameter(torch.empty(stream_width * model_dim, 2 * stream_width))
        # At zero logits the read averages the streams and the write adds the full update.
        bias = torch.zeros(2 * stream_width)
        bias[:stream_width] = -math.log(stream_width - 1)
        self.bias = nn.Parameter(bias)
        self.scale = nn.Parameter(torch.full((2,), 0.01))
        get_init_fn('gaussian', dim=stream_width * model_dim)(self.weight)

        register_muon(self, "weight", layout="i o")
        self.__dict__['_write'] = None

    def pair(self, write: 'IdentityHyperConnectionWrite') -> None:
        assert isinstance(write, IdentityHyperConnectionWrite)
        self.__dict__['_write'] = write

    def forward(self, streams) -> Tensor:
        write = self._write
        assert write is not None, "IHC read has no paired write: build them with build_residual"
        if write.read_state is not None:
            raise RuntimeError("IHC read again before the write of its previous read")
        if self.backend == 'triton':
            assert streams.is_cuda, "IHC Triton backend requires CUDA tensors"
            h, b, write_to = ihc_read(streams, self.weight, self.bias, self.scale, self.eps)
            write.read_state = _ReadState(streams, write_to, b, fused=True)
            return h
        x = streams.float()
        a, b = _ihc_gates(x, self.weight, self.bias, self.scale, self.eps)
        write.read_state = _ReadState(streams, streams, b, fused=False)
        return torch.sum(a.unsqueeze(-1) * x, dim=-2).to(streams.dtype)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}, backend={}'.format(
            self.model_dim, self.width, self.n_heads, self.n_local_heads, self.head_dim, self.eps, self.backend
        )


class IdentityHyperConnectionWrite(HyperConnectionWrite):

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__(model_dim, stream_width, num_heads, eps)
        assert num_heads == 1, "IHC gates whole tokens: requires residual_heads=1"
        self.read_state: Optional[_ReadState] = None

    def forward(self, y, streams=None) -> Tensor:
        read_state, self.read_state = self.read_state, None
        if read_state is None or read_state.read_streams is not streams:
            raise RuntimeError("IHC write needs the gates of its read on the same streams")
        if read_state.fused:
            return ihc_write(read_state.write_to, read_state.b, y)
        x = read_state.write_to.float()
        return torch.addcmul(x, read_state.b.unsqueeze(-1), y.float().unsqueeze(-2)).to(streams.dtype)

    def extra_repr(self) -> str:
        return 'dim={}, width={}, heads={} ({}), head_dim={}, eps={}'.format(
            self.model_dim, self.width, self.n_heads, self.n_local_heads, self.head_dim, self.eps
        )
