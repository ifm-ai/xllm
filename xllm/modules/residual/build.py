from typing import Optional

from torch import nn

from .base import BaseResidual
from .delta import DeltaResidual
from .ortho import OrthoResidual
from .peri import PeriResidual


def build_residual(
    residual_func: str,
    rc_id: int,
    model_dim: int,
    num_heads: Optional[int],
    num_features: Optional[int] = None,
    eps: Optional[float] = None,
    init_std: Optional[float] = None
) -> nn.Module:
    if residual_func in ['base', 'add']:
        return BaseResidual(rc_id, model_dim)
    elif residual_func == 'ortho':
        assert num_heads is not None
        return OrthoResidual(rc_id, model_dim, num_heads, eps)
    elif residual_func == 'peri':
        num_groups = 1 if num_heads is None else num_heads
        return PeriResidual(rc_id, model_dim, num_groups, eps)
    else:
        raise ValueError(f"Unknown residual function: {residual_func}")


def num_params_in_residual(
    residual_func,
    model_dim: int,
    num_heads: Optional[int],
    num_features: Optional[int],
) -> int:
    if residual_func == 'delta':
        return num_features * num_heads + num_heads * 2
    elif residual_func == 'peri':
        return model_dim
    else:
        return 0
