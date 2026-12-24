from typing import Optional, Tuple

from torch import Tensor

from xllm.config import ModelConf
from .base import BaseResidual, FusedResidual
from .hc.ihc import IHCResidual, IHCState, InversionState, ReplayState


def build_fused_residual(cfg: ModelConf, layer_id: int) -> Tuple[FusedResidual, FusedResidual]:
    """Return the residuals around the attention and around the FFN or MoE of a fused block."""
    # Fused blocks add ortho residuals plainly, see KNOWN_MISMATCH in tests/test_fused_block_grads.py.
    if cfg.residual_func in ('base', 'ortho'):
        return BaseResidual(), BaseResidual()
    if cfg.residual_func == 'ihc':
        eps = cfg.rmsnorm_eps * cfg.stream_eps_scale
        return IHCResidual(eps, layer_id, is_ffn=False), IHCResidual(eps, layer_id, is_ffn=True)
    raise ValueError(f"Unknown residual function: {cfg.residual_func}")


def build_residual_state(
    residual_func: str, num_layers: int, recompute_stream: int, streams: Tensor,
) -> Optional[IHCState]:
    """What the fused blocks of one training forward share."""
    if residual_func != 'ihc':
        return None
    if recompute_stream == -1:
        return InversionState(num_layers, streams)
    return ReplayState(num_layers, recompute_stream)
