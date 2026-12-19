from typing import Optional

from torch import Tensor, nn

from .base import BaseResidual
from .hc.ihc import IHCResidual, IHCState, InversionState, ReplayState


def build_residual_state(
    residual_func: str, num_layers: int, recompute_stream: int, streams: Tensor,
) -> Optional[IHCState]:
    """What the fused blocks of one training forward share."""
    if residual_func != 'ihc':
        return None
    if recompute_stream == -1:
        return InversionState(num_layers, streams)
    return ReplayState(num_layers, recompute_stream)


def build_fused_residual(
    residual_func: str, first: nn.Module, second: nn.Module, layer_id: int, state: Optional[IHCState],
) -> tuple:
    """Return the trailing arguments of a fused block: the residual, then the parameters of both reads."""
    # Fused blocks add ortho residuals plainly, see KNOWN_MISMATCH in tests/test_fused_block_grads.py.
    if residual_func in ('base', 'ortho'):
        return (BaseResidual(),)
    if residual_func == 'ihc':
        if state is None:
            raise ValueError("Fused iHC requires a shared state for this model forward")
        reads = (first.res_read, second.res_read)
        params = (p for read in reads for p in (read.weight, read.bias, read.scale))
        return (IHCResidual(first.res_read.eps, layer_id, state), *params)
    raise ValueError(f"Unknown residual function: {residual_func}")
