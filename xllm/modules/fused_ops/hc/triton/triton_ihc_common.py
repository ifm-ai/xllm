from typing import NamedTuple

import torch
import triton
import triton.language as tl


def _tile(D: int, max_tile: int = 1024) -> int:
    if D <= max_tile:
        return triton.next_power_of_2(D)
    pow2 = D & -D
    return min(pow2, max_tile) if pow2 >= 256 else max_tile


class IHCCache(NamedTuple):
    """Per-token normalized projection, inverse RMS, and read and write gates."""

    logits: torch.Tensor
    rstd: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor


@triton.jit
def _load(ptr, off, mask):
    return tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _load_streams(ptr, t, d, mask, D: tl.constexpr, SHARED: tl.constexpr = False):
    if SHARED:
        x = _load(ptr, t * D + d, mask)
        return x, x, x, x
    off = t * (4 * D) + d
    return (
        _load(ptr, off, mask),
        _load(ptr, off + D, mask),
        _load(ptr, off + 2 * D, mask),
        _load(ptr, off + 3 * D, mask),
    )


@triton.jit
def _fma(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", constraints="=f,f,f,f", args=[a, b, c], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _weighted_sum(w, x):
    # Explicit FMAs, so that the backward repeats the sum of the forward with the same bits.
    return _fma(w[3], x[3], _fma(w[2], x[2], _fma(w[1], x[1], w[0] * x[0])))


@triton.jit
def _round_tf32(x):
    bits = tl.inline_asm_elementwise(
        "cvt.rna.tf32.f32 $0, $1;",
        constraints="=r,f",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _as_tf32(x, ptr):
    # BF16 and FP16 inputs already fit in TF32 after _load converts them to FP32.
    return _round_tf32(x) if ptr.dtype.element_ty == tl.float32 else x
