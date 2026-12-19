from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from xllm.modules.fused_ops import IHCCache, ihc_read_bwd, ihc_read_fwd, ihc_sublayer_bwd, ihc_write_fwd
from ..base import FusedResidual


class IHCState(ABC):
    """Shared by the layers of one model forward. Writes the streams, and recovers them in the backward."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.depth = 0  # layers written and not yet undone
        self.written: Optional[tuple] = None  # identifies the streams after the last write
        self.x: Optional[Tensor] = None  # (bsz, slen, 4, d), set by recover
        self.lo: Optional[Tensor] = None  # (bsz, slen, 4, d), the rounding error of the streams, for inversion

    def write(self, x: Tensor, b: Tensor, y: Tensor, out: Tensor) -> None:
        """Store x + b * y in out."""
        ihc_write_fwd(x, b, y, lo=self.lo, out=out)

    def recover(self, d_streams: Tensor, cache: IHCCache, y: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Set x to the streams that the last sublayer read. Return its input and the gradients of b and y."""
        return ihc_sublayer_bwd(d_streams, self.x, cache.a, cache.b, y, lo=self.lo)

    @abstractmethod
    def end_layer(self, out: Tensor) -> Tuple[Tensor, ...]:
        """Return what the layer saves for load. Empty if a later layer's load covers it."""

    @abstractmethod
    def load(self, saved: Tuple[Tensor, ...]) -> None:
        """Prepare recover for the layers since the previous end_layer that saved something."""


class ReplayState(IHCState):
    """Save the streams every `interval` layers and repeat the writes in between. Gives the bits of the forward."""

    def __init__(self, num_layers: int, interval: int):
        super().__init__(num_layers)
        self.interval = interval
        self.tensors: List[Tensor] = []  # the streams that the interval started from, then b and y of each write
        self.reads: List[Tensor] = []  # backward only, the streams of each read

    def write(self, x: Tensor, b: Tensor, y: Tensor, out: Tensor) -> None:
        if not self.tensors:
            self.tensors = [x]
        self.tensors += [b, y]
        super().write(x, b, y, out)

    def end_layer(self, out: Tensor) -> Tuple[Tensor, ...]:
        if self.depth % self.interval and self.depth < self.num_layers:
            return ()
        saved, self.tensors = self.tensors[:-2], []  # no read follows the last write
        return tuple(saved)

    def load(self, saved: Tuple[Tensor, ...]) -> None:
        self.reads = [saved[0]]
        for b, y in zip(saved[1::2], saved[2::2]):
            self.reads.append(ihc_write_fwd(self.reads[-1], b, y))

    def recover(self, d_streams: Tensor, cache: IHCCache, y: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        self.x = self.reads.pop()
        return super().recover(d_streams, cache, y)


class InversionState(IHCState):
    """Save only the final streams with their rounding error, and subtract the writes from them."""

    def __init__(self, num_layers: int, streams: Tensor):
        super().__init__(num_layers)
        # FP32: rounding the error as well would show in the gate gradients, which cancel over the tokens.
        self.lo = streams.new_zeros(streams.shape, dtype=torch.float32)

    def end_layer(self, out: Tensor) -> Tuple[Tensor, ...]:
        if self.depth < self.num_layers:
            return ()
        lo, self.lo = self.lo, None
        return out, lo

    def load(self, saved: Tuple[Tensor, ...]) -> None:
        self.x, self.lo = saved[0].clone(), saved[1]  # the caller keeps the model's output


def _identity(streams: Tensor) -> tuple:
    # FSDP passes a view of the output. The version changes with every in-place edit.
    return streams.data_ptr(), streams._version


class IHCResidual(FusedResidual):
    """Four gated streams. Saves the output and the gates of each sublayer, the state recovers the streams."""

    def __init__(self, eps: float, layer_id: int, state: IHCState):
        super().__init__()
        self.eps = eps
        self.layer_id = layer_id
        self.state = state
        self.grads: Tuple[Tensor, ...] = ()

    def read_fwd(self, streams: Tensor, *params: Tensor) -> Tensor:
        if self.state.depth != self.layer_id:
            raise RuntimeError("Fused iHC requires consecutive layers in forward order")
        if self.state.written is not None and _identity(streams) != self.state.written:
            raise RuntimeError("Fused iHC requires the previous block's unmodified output")
        x = streams.contiguous()
        weight, bias, scale = params[3 * len(self.saved):][:3]
        h, cache = ihc_read_fwd(x, weight, bias, scale, self.eps)
        self.read = x, weight, scale, cache
        return h

    def write_fwd(self, y: Tensor) -> Tensor:
        (x, weight, scale, cache), self.read = self.read, None
        y = y.contiguous()
        # The first write keeps the previous block's output. The second owns its input.
        out = x if self.saved else torch.empty_like(x)
        self.state.write(x, cache.b, y, out)
        self.state.written = _identity(out)
        self.saved.append((weight, scale, y, *cache))
        if len(self.saved) == 2:
            self.state.depth += 1
            self.saved.append(self.state.end_layer(out))
        return out

    def load(self, saved: Tuple[Tensor, ...]) -> None:
        if self.state.depth != self.layer_id + 1:
            raise RuntimeError("Fused iHC requires one backward pass from the last layer to the first")
        super().load(saved)
        shared = self.saved.pop()
        if shared:
            self.state.load(shared)
        self.state.depth -= 1

    def write_bwd(self, d_streams: Tensor) -> Tuple[Tensor, Tensor]:
        weight, scale, y, *cache = self.saved.pop()
        cache = IHCCache(*cache)
        h, db, dy = self.state.recover(d_streams, cache, y)
        self.write = db, d_streams, weight, scale, cache
        return h, dy

    def read_bwd(self, dh: Tensor) -> Tensor:
        (db, d_streams, weight, scale, cache), self.write = self.write, None
        # The first call receives a gradient that autograd owns, the second the result of the first.
        d_streams, *grads = ihc_read_bwd(
            dh, db, d_streams, self.state.x, weight, scale, cache, inplace=bool(self.grads)
        )
        self.grads = (*grads, *self.grads)
        if not self.saved and self.layer_id == 0:
            self.state.x = self.state.lo = None  # the graph keeps the state until it is freed
        return d_streams

    def param_grads(self) -> Tuple[Tensor, ...]:
        grads, self.grads = self.grads, ()
        return grads
