from abc import ABC, abstractmethod
from itertools import islice
from typing import Optional, Tuple

import torch
from torch import Tensor


class FusedResidual(ABC):
    """The residual connections of one block call. The block schedules the work, the residual decides what to save.

        forward                                        backward
        h1 = read_fwd(streams, *params)                load(saved)
        streams = write_fwd(y1)                        h2, dy2 = write_bwd(d_streams)
        h2 = read_fwd(streams, *params)                d_streams = read_bwd(dh2)
        streams = write_fwd(y2)                        h1, dy1 = write_bwd(d_streams)
        ctx.save_for_backward(..., *saved_tensors())   d_streams = read_bwd(dh1)
    """

    def __init__(self):
        self.saved: list[tuple[Tensor, ...]] = []  # one entry per sublayer, then any that a subclass adds

    @abstractmethod
    def read_fwd(self, streams: Tensor, *params: Tensor) -> Tensor:
        """Return the input of the sublayer. params are those of both reads."""

    @abstractmethod
    def write_fwd(self, y: Tensor) -> Tensor:
        """Add the output of the sublayer to the streams it read, and save what write_bwd needs. May overwrite y."""

    @abstractmethod
    def write_bwd(self, d_streams: Tensor) -> Tuple[Tensor, Tensor]:
        """Return the input of the sublayer and the gradient of its output."""

    @abstractmethod
    def read_bwd(self, dh: Tensor) -> Tensor:
        """Return the gradient of the streams that the sublayer read. May overwrite dh."""

    def early_input(self) -> Optional[Tensor]:
        """The input of the first sublayer, if it is known before the backward of the second one."""
        return None

    def param_grads(self) -> Tuple[Tensor, ...]:
        """The gradients of both reads' params, in their order."""
        return ()

    def saved_tensors(self) -> Tuple[Tensor, ...]:
        """Everything for ctx.save_for_backward, so that autograd can release it."""
        self.sizes = [len(group) for group in self.saved]
        saved = tuple(tensor for group in self.saved for tensor in group)
        self.saved.clear()
        return saved

    def load(self, saved: Tuple[Tensor, ...]) -> None:
        tensors = iter(saved)
        self.saved = [tuple(islice(tensors, size)) for size in self.sizes]


class BaseResidual(FusedResidual):
    """streams = streams + y"""

    def read_fwd(self, streams: Tensor) -> Tensor:
        self.x = streams
        return streams

    def write_fwd(self, y: Tensor) -> Tensor:
        x, self.x = self.x, None
        self.saved.append((x,))
        return torch.add(y, x, out=y)

    def early_input(self) -> Tensor:
        return self.saved[0][0]

    def write_bwd(self, d_streams: Tensor) -> Tuple[Tensor, Tensor]:
        x, = self.saved.pop()
        self.d_streams = d_streams
        return x, d_streams

    def read_bwd(self, dh: Tensor) -> Tensor:
        d_streams, self.d_streams = self.d_streams, None
        return torch.add(dh, d_streams, out=dh)
