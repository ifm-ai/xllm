from typing import Optional, Tuple

from torch import nn

from .base import (
    ResidualRead,
    ResidualWrite,
    BaseResidualRead,
    PoolResidualRead,
    BaseResidualWrite,
    RepeatResidualWrite
)
from .ortho import OrthoResidualWrite


def build_residual(
    residual_func: str,
    model_dim: int,
    num_heads: Optional[int],
    eps: Optional[float] = None,
    init_std: Optional[float] = None
) -> Tuple[ResidualRead, ResidualWrite]:
    pass


def build_residual_read(
    read_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    *args, **kwargs
) -> ResidualRead:
    if read_func == 'base':
        return BaseResidualRead(model_dim)
    elif read_func == 'pool':
        return PoolResidualRead(model_dim, ops='sum')
    else:
        raise ValueError(f"Unknown residual read function: {read_func}")


def build_residual_write(
    write_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    *args, **kwargs
):
    if write_func == 'base':
        return BaseResidualWrite(model_dim)
    elif write_func == 'repeat':
        return RepeatResidualWrite(model_dim, stream_width)
    else:
        raise ValueError(f"Unknown residual write function: {write_func}")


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
