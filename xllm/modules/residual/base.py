import abc
from abc import ABC
from functools import wraps
from typing import Any, Tuple

import torch
from torch import Tensor
from torch import nn
from einops import repeat


class ResidualRead(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def forward(self, streams) -> Tuple[Tensor, Any]:
        """Return the input of the attention or the FFN, and the context for the write of its output."""
        raise NotImplemented


class ResidualWrite(nn.Module, ABC):

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def forward(self, y: Tensor, context: Any) -> Tensor:
        """Write the sublayer output using the context returned by its read."""
        raise NotImplemented


def _accept_streams(forward):
    """Keep streams= as an alias for context= on writes that previously accepted it."""
    @wraps(forward)
    def wrapped(*args, **kwargs):
        if 'streams' in kwargs:
            streams = kwargs.pop('streams')
            return forward(*args, context=streams, **kwargs)
        return forward(*args, **kwargs)

    return wrapped


class BaseResidualRead(ResidualRead):
    """
    Base Residual Read in ResNet: Y = Stream
    Ref: https://arxiv.org/abs/1512.03385
    """
    def __init__(self, model_dim: int):
        super().__init__()
        self.model_dim = model_dim
        for name in ("weight", "bias", "scale"):  # what a fused block takes from any read
            self.register_parameter(name, None)

    def forward(self, streams) -> Tuple[Tensor, Tensor]:
        return streams, streams

    def extra_repr(self) -> str:
        return 'dim={}'.format(self.model_dim)


class PoolResidualRead(ResidualRead):
    """
    Pooling Read in LLM Head
    """
    def __init__(self, model_dim: int, ops='sum'):
        super().__init__()
        self.model_dim = model_dim
        assert ops in ['sum', 'avg']
        self.ops = ops

    def forward(self, streams) -> Tuple[Tensor, None]:
        # No write follows the last read.
        if streams.dim() == 3:
            return streams, None
        elif streams.dim() == 4:
            # B x L x N x D
            ops = torch.sum if self.ops == 'sum' else torch.mean
            return ops(streams, dim=2), None
        else:
            raise ValueError(f"Unsupported stream dim: {streams.shape}")

    def extra_repr(self) -> str:
        return 'dim={}, ops={}'.format(self.model_dim, self.ops)


class BaseResidualWrite(ResidualWrite):
    """
    Base Residual in ResNet: Stream = Y + Stream
    Ref: https://arxiv.org/abs/1512.03385
    """

    def __init__(self, model_dim: int):
        super().__init__()
        self.model_dim = model_dim

    @_accept_streams
    def forward(self, y: Tensor, context: Tensor) -> Tensor:
        return y + context

    def extra_repr(self) -> str:
        return 'dim={}'.format(self.model_dim)


class RepeatResidualWrite(ResidualWrite):
    """
    Repeat Write in Embedding Layer
    """
    def __init__(self, model_dim: int, stream_width: int):
        super().__init__()
        self.model_dim = model_dim
        self.width = stream_width

    @_accept_streams
    def forward(self, y: Tensor, context=None) -> Tensor:
        assert context is None
        if self.width == 1:
            return y
        else:
            return repeat(y, 'b l d -> b l n d', n=self.width)

    def extra_repr(self) -> str:
        return 'dim={}, width={}'.format(self.model_dim, self.width)
