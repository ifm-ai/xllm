from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor


class FusedResidual(ABC):
    """One residual connection of a fused block: around the attention, or around the FFN or MoE.

    Built once with the block. It holds no tensors: the block passes the contexts from call to call and gives what the
    writes return to ctx.save_for_backward.

        h, ctx = read_fwd(streams, weight, bias, scale, state)
        streams, saved = write_fwd(y, ctx)

        h, ctx = recover(saved, state)
        dy, ctx = write_bwd(d_streams, ctx)
        d_streams, dweight, dbias, dscale = read_bwd(dh, ctx)

    weight, bias and scale are the parameters of the residual read, None where it has none. state is what all layers of
    one model forward share, if anything. The backward of a block first recovers the input of the FFN, then that of the
    attention. This needs no gradient.
    """

    @abstractmethod
    def read_fwd(
        self, streams: Tensor, weight: Optional[Tensor], bias: Optional[Tensor], scale: Optional[Tensor], state: Any,
    ) -> Tuple[Tensor, Any]:
        """Return the input h of the attention or the FFN, and the context for write_fwd."""

    @abstractmethod
    def write_fwd(self, y: Tensor, ctx: Any) -> Tuple[Tensor, Tuple[Tensor, ...]]:
        """Add the output y to the streams. Return them, and what to save for recover. May overwrite y."""

    @abstractmethod
    def recover(self, saved: Sequence[Tensor], state: Any) -> Tuple[Tensor, Any]:
        """Return h, and the context for write_bwd."""

    @abstractmethod
    def write_bwd(self, d_streams: Tensor, ctx: Any) -> Tuple[Tensor, Any]:
        """Return the gradient of y, and the context for read_bwd."""

    @abstractmethod
    def read_bwd(self, dh: Tensor, ctx: Any) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Return the gradients of the streams, weight, bias and scale. May overwrite dh."""


class BaseResidual(FusedResidual):
    """streams = streams + y"""

    def read_fwd(self, streams: Tensor, weight: None, bias: None, scale: None, state: None) -> Tuple[Tensor, Tensor]:
        return streams, streams

    def write_fwd(self, y: Tensor, ctx: Tensor) -> Tuple[Tensor, Tuple[Tensor, ...]]:
        return torch.add(y, ctx, out=y), (ctx,)

    def recover(self, saved: Sequence[Tensor], state: None) -> Tuple[Tensor, None]:
        return saved[0], None

    def write_bwd(self, d_streams: Tensor, ctx: None) -> Tuple[Tensor, Tensor]:
        return d_streams, d_streams

    def read_bwd(self, dh: Tensor, ctx: Tensor) -> Tuple[Tensor, None, None, None]:
        return torch.add(dh, ctx, out=dh), None, None, None
