import abc
from abc import ABC

import torch
from torch import Tensor
from torch import nn
from einops import repeat


class ResidualRead(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def forward(self, streams) -> Tensor:
        raise NotImplemented


class ResidualWrite(nn.Module, ABC):

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def forward(self, y, streams=None) -> Tensor:
        raise NotImplemented


class BaseResidualRead(ResidualRead):
    """
    Base Residual Read in ResNet: Y = Stream
    Ref: https://arxiv.org/abs/1512.03385
    """
    def __init__(self, model_dim: int):
        super().__init__()
        self.model_dim = model_dim

    def forward(self, streams) -> Tensor:
        return streams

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

    def forward(self, streams) -> Tensor:
        if streams.dim() == 3:
            return streams
        elif streams.dim() == 4:
            # B x L x N x D
            ops = torch.sum if self.ops == 'sum' else torch.mean
            return ops(streams, dim=2)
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

    def forward(
        self, y, streams=None
    ) -> Tensor:
        return y + streams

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

    def forward(
        self, y, streams=None
    ) -> Tensor:
        assert streams is None
        if self.width == 1:
            return y
        else:
            return repeat(y, 'b l d -> b l n d', n=self.width)

    def extra_repr(self) -> str:
        return 'dim={}, width={}'.format(self.model_dim, self.width)
