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
    """Normalized projection, inverse RMS and gates for each token and head."""

    logits: torch.Tensor
    rstd: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor


def _head_layout(width: int, shape: tuple[int, ...]) -> tuple[int, int]:
    # A single head can omit its axis in both the parameters and the saved gates.
    heads = shape[0] if shape else 1
    if len(shape) > 1 or heads < 1 or width < 1 or width % heads:
        raise ValueError(f"Invalid iHC head shape {shape} for width {width}")
    return heads, width // heads


def _read_layout(
    streams: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor,
) -> tuple[int, int]:
    if (streams.ndim < 2 or streams.shape[-2] != 4 or weight.shape != (4 * streams.shape[-1], 8)
            or scale.shape[-1:] != (2,) or bias.shape != (*scale.shape[:-1], 8)):
        raise ValueError(f"iHC shape mismatch: {[tuple(t.shape) for t in (streams, weight, bias, scale)]}")
    return _head_layout(streams.shape[-1], scale.shape[:-1])


def _gate_layout(shape: tuple[int, ...], gates: torch.Tensor) -> tuple[int, int]:
    # shape is the shape of the sublayer input or output, including the whole local width.
    prefix = shape[:-1]
    if gates.ndim <= len(prefix) or gates.shape[:len(prefix)] != prefix or gates.shape[-1:] != (4,):
        raise ValueError(f"iHC gate shape {gates.shape} does not match {shape}")
    return _head_layout(shape[-1], gates.shape[len(prefix):-1])


def _require_contiguous(*buffers: torch.Tensor | None) -> None:
    # The kernels use flat row-major offsets. Never silently copy a write target.
    if any(t is not None and not t.is_contiguous() for t in buffers):
        raise ValueError("iHC raw kernels require contiguous buffers")


@triton.jit
def _head_id(H: tl.constexpr):
    # TP may leave one local head. Keep its offsets constant in that case.
    if H == 1:
        return 0
    return tl.program_id(1)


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
