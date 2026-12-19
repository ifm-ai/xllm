from typing import Optional, Tuple

from .base import (
    ResidualRead,
    ResidualWrite,
    BaseResidualRead,
    PoolResidualRead,
    BaseResidualWrite,
    RepeatResidualWrite
)
from .ortho import OrthoResidualWrite
from .hc import (
    IdentityHyperConnectionRead,
    IdentityHyperConnectionWrite
)


def build_residual(
    residual_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    eps: Optional[float] = None,
    *,
    backend: str = 'triton',
    **kwargs
) -> Tuple[ResidualRead, ResidualWrite]:
    read = build_residual_read(residual_func, model_dim, stream_width, num_heads, eps, backend=backend, **kwargs)
    write = build_residual_write(residual_func, model_dim, stream_width, num_heads, eps, **kwargs)
    if isinstance(read, IdentityHyperConnectionRead):
        read.pair(write)
    return read, write


def build_residual_read(
    read_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    eps: Optional[float],
    *,
    backend: str = 'triton',
    **kwargs
) -> ResidualRead:
    if read_func in ['base', 'ortho']:
        return BaseResidualRead(model_dim)
    elif read_func == 'pool':
        return PoolResidualRead(model_dim, ops='sum')
    elif read_func == 'ihc':
        return IdentityHyperConnectionRead(
            model_dim, stream_width, num_heads, eps, backend=backend, **kwargs
        )
    else:
        raise ValueError(f"Unknown residual read function: {read_func}")


def build_residual_write(
    write_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    eps: Optional[float],
    **kwargs
):
    if write_func == 'base':
        return BaseResidualWrite(model_dim)
    elif write_func == 'repeat':
        return RepeatResidualWrite(model_dim, stream_width)
    elif write_func == 'ortho':
        return OrthoResidualWrite(model_dim, num_heads, eps)
    elif write_func == 'ihc':
        return IdentityHyperConnectionWrite(
            model_dim, stream_width, num_heads, eps
        )
    else:
        raise ValueError(f"Unknown residual write function: {write_func}")


def num_params_in_residual(
    residual_func,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
) -> int:
    if residual_func == 'ihc':
        return (stream_width * model_dim + 1) * 2 * stream_width + 2
    return 0
