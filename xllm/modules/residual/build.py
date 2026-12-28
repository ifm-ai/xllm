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
    IdentityHyperConnectionWrite,
    OrthogonalHyperConnectionRead,
    OrthogonalHyperConnectionWrite
)


def build_residual(
    residual_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    eps: Optional[float] = None,
    **kwargs
) -> Tuple[ResidualRead, ResidualWrite]:
    read = build_residual_read(residual_func, model_dim, stream_width, num_heads, eps, **kwargs)
    write = build_residual_write(residual_func, model_dim, stream_width, num_heads, eps, **kwargs)
    return read, write


def build_residual_read(
    read_func: str,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
    eps: Optional[float],
    **kwargs
) -> ResidualRead:
    if read_func in ['base', 'ortho']:
        return BaseResidualRead(model_dim)
    elif read_func == 'pool':
        return PoolResidualRead(model_dim, ops='sum')
    elif read_func == 'ihc':
        return IdentityHyperConnectionRead(
            model_dim, stream_width, num_heads, eps
        )
    elif read_func in ['ohc', 'ohc_ortho']:
        return OrthogonalHyperConnectionRead(model_dim, stream_width, num_heads, eps)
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
    elif write_func in ['ohc', 'ohc_ortho']:
        return OrthogonalHyperConnectionWrite(
            model_dim, stream_width, num_heads, eps, ortho_write=write_func == 'ohc_ortho'
        )
    else:
        raise ValueError(f"Unknown residual write function: {write_func}")


def num_params_in_residual(
    residual_func,
    model_dim: int,
    stream_width: int,
    num_heads: Optional[int],
) -> int:
    if residual_func in ['ohc', 'ohc_ortho']:
        logits = 2 * stream_width + 8  # read gates, write gates, two quaternions
        return stream_width * model_dim * logits + num_heads * (logits + 2)
    # TODO
    return 0
