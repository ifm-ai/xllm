from typing import Tuple

from xllm.config import ModelConf
from .base import BaseResidual, FusedResidual


def build_fused_residual(cfg: ModelConf, layer_id: int) -> Tuple[FusedResidual, FusedResidual]:
    """Return the residuals around the attention and around the FFN or MoE of a fused block."""
    # Fused blocks add ortho residuals plainly, see KNOWN_MISMATCH in tests/test_fused_block_grads.py.
    if cfg.residual_func in ('base', 'ortho'):
        return BaseResidual(), BaseResidual()
    raise ValueError(f"Unknown residual function: {cfg.residual_func}")
