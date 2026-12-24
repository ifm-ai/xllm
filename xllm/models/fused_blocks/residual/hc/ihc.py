from abc import ABC, abstractmethod
from typing import List, NamedTuple, Optional, Sequence, Tuple

import torch
from torch import Tensor

from xllm.modules.fused_ops import (
    IHCCache, ihc_read_bwd, ihc_read_fwd, ihc_recompute_h, ihc_write_bwd, ihc_write_fwd
)
from ..base import FusedResidual


class IHCState(ABC):
    """Shared by the layers of one model forward. Writes the streams, and recovers them in the backward.

    Every layer writes twice, for the attention and for the FFN. The backward undoes the writes from the last to the
    first.
    """

    def __init__(self, num_layers: int):
        self.num_writes = 2 * num_layers
        self.depth = 0  # writes done and not yet undone
        self.lo: Optional[Tensor] = None  # (bsz, slen, 4, d), the rounding error of the streams, for inversion

    def check_order(self, index: int) -> None:
        if self.depth != index:
            raise RuntimeError("Fused iHC requires consecutive layers in forward order")

    def write(self, x: Tensor, b: Tensor, y: Tensor, out: Tensor) -> Tuple[Tensor, ...]:
        """Store x + b * y in out. Return what undo needs besides the write's own tensors."""
        ihc_write_fwd(x, b, y, lo=self.lo, out=out)
        self.depth += 1
        return self._save(out)

    def undo(self, index: int, b: Tensor, y: Tensor, saved: Sequence[Tensor]) -> Tensor:
        """Return the streams before write number index."""
        if self.depth != index + 1:
            raise RuntimeError("Fused iHC requires one backward pass from the last layer to the first")
        if saved:
            self._load(saved)
        self.depth -= 1
        return self._undo(b, y)

    @abstractmethod
    def _save(self, out: Tensor) -> Tuple[Tensor, ...]:
        """Return what the last write saves. Empty if what a later one saves covers it."""

    @abstractmethod
    def _load(self, saved: Sequence[Tensor]) -> None:
        """Prepare _undo for the writes since the previous one that saved something."""

    @abstractmethod
    def _undo(self, b: Tensor, y: Tensor) -> Tensor:
        """Return the streams before the last write that is not yet undone."""


class ReplayState(IHCState):
    """Save the streams every `interval` layers and repeat the writes in between. Gives the bits of the forward."""

    def __init__(self, num_layers: int, interval: int):
        super().__init__(num_layers)
        self.interval = 2 * interval  # in writes
        self.tensors: List[Tensor] = []  # the streams that the interval started from, then b and y of each write
        self.reads: List[Tensor] = []  # backward only, the streams of each read

    def write(self, x: Tensor, b: Tensor, y: Tensor, out: Tensor) -> Tuple[Tensor, ...]:
        if not self.tensors:
            self.tensors = [x.detach()]  # its graph holds this state: an interrupted forward would never be freed
        self.tensors += [b, y]
        return super().write(x, b, y, out)

    def _save(self, out: Tensor) -> Tuple[Tensor, ...]:
        if self.depth % self.interval and self.depth < self.num_writes:
            return ()
        saved, self.tensors = self.tensors[:-2], []  # no read follows the last write
        return tuple(saved)

    def _load(self, saved: Sequence[Tensor]) -> None:
        self.reads = [saved[0]]
        for b, y in zip(saved[1::2], saved[2::2]):
            self.reads.append(ihc_write_fwd(self.reads[-1], b, y))

    def _undo(self, b: Tensor, y: Tensor) -> Tensor:
        return self.reads.pop()


class InversionState(IHCState):
    """Save only the final streams with their rounding error, and subtract the writes from them."""

    def __init__(self, num_layers: int, streams: Tensor):
        super().__init__(num_layers)
        self.x: Optional[Tensor] = None  # backward only, (bsz, slen, 4, d)
        # FP32: rounding the error as well would show in the gate gradients, which cancel over the tokens.
        self.lo = streams.new_zeros(streams.shape, dtype=torch.float32)

    def _save(self, out: Tensor) -> Tuple[Tensor, ...]:
        if self.depth < self.num_writes:
            return ()
        lo, self.lo = self.lo, None
        return out, lo

    def _load(self, saved: Sequence[Tensor]) -> None:
        self.x, self.lo = saved[0].clone(), saved[1]  # the caller keeps the model's output

    def _undo(self, b: Tensor, y: Tensor) -> Tensor:
        # The backward of the FFN still needs its streams when those of the attention are recovered.
        out = self.x if self.depth % 2 else torch.empty_like(self.x)
        self.x = ihc_write_fwd(self.x, -b, y, lo=self.lo, out=out)
        if self.depth == 0:
            self.x = self.lo = None  # the graph keeps the state until it is freed
        return out


class _FwdContext(NamedTuple):
    x: Tensor
    weight: Tensor
    scale: Tensor
    cache: IHCCache
    state: IHCState


class _BwdContext(NamedTuple):
    x: Tensor
    weight: Tensor
    scale: Tensor
    cache: IHCCache
    y: Tensor
    d_streams: Optional[Tensor] = None  # from write_bwd on
    db: Optional[Tensor] = None


class IHCResidual(FusedResidual):
    """Four gated streams. Saves the gates and y, the state recovers the streams."""

    def __init__(self, eps: float, layer_id: int, is_ffn: bool):
        self.eps = eps
        self.index = 2 * layer_id + is_ffn  # of the write in the model
        self.is_ffn = is_ffn

    def read_fwd(
        self, streams: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, state: IHCState,
    ) -> Tuple[Tensor, _FwdContext]:
        state.check_order(self.index)
        x = streams.contiguous()
        h, cache = ihc_read_fwd(x, weight, bias, scale, self.eps)
        return h, _FwdContext(x, weight, scale, cache, state)

    def write_fwd(self, y: Tensor, ctx: _FwdContext) -> Tuple[Tensor, Tuple[Tensor, ...]]:
        x, weight, scale, cache, state = ctx
        y = y.contiguous()
        # The attention keeps the previous block's output. The FFN writes over the streams of the attention.
        out = x if self.is_ffn else torch.empty_like(x)
        shared = state.write(x, cache.b, y, out)
        return out, (weight, scale, y, *cache, *shared)

    def recover(self, saved: Sequence[Tensor], state: IHCState) -> Tuple[Tensor, _BwdContext]:
        weight, scale, y, *rest = saved
        n = len(IHCCache._fields)
        cache, shared = IHCCache(*rest[:n]), rest[n:]
        x = state.undo(self.index, cache.b, y, shared)
        return ihc_recompute_h(x, cache.a), _BwdContext(x, weight, scale, cache, y)

    def write_bwd(self, d_streams: Tensor, ctx: _BwdContext) -> Tuple[Tensor, _BwdContext]:
        db, dy = ihc_write_bwd(d_streams, ctx.cache.b, ctx.y)
        return dy, ctx._replace(d_streams=d_streams, db=db)

    def read_bwd(self, dh: Tensor, ctx: _BwdContext) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        x, weight, scale, cache, _, d_streams, db = ctx
        # Autograd owns the gradient that the FFN receives. The attention receives the result of the FFN.
        return ihc_read_bwd(dh, db, d_streams, x, weight, scale, cache, inplace=not self.is_ffn)
