from .base import BaseResidual


def build_fused_residual(residual_func: str) -> tuple:
    """Return the trailing arguments of a fused block: the residual, then its parameters."""
    # Fused blocks add ortho residuals plainly, see KNOWN_MISMATCH in tests/test_fused_block_grads.py.
    if residual_func in ('base', 'ortho'):
        return (BaseResidual(),)
    raise ValueError(f"Unknown residual function: {residual_func}")
