import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl


def _sizes(streams: torch.Tensor) -> tuple[int, int]:
    assert streams.shape[-2] == 4 and streams.is_contiguous(), \
        f"IHC Triton kernel expects dense [..., 4, D] streams, got {tuple(streams.shape)}"
    D = streams.shape[-1]
    return streams.numel() // (4 * D), D


def _stream_grad(go: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if go.stride(-2) == 0 and go.select(-2, 0).is_contiguous():
        return go.select(-2, 0), True
    return go.contiguous(), False


def _tile(D: int, max_tile: int = 1024) -> int:
    if D <= max_tile:
        return triton.next_power_of_2(D)
    pow2 = D & -D
    return min(pow2, max_tile) if pow2 >= 256 else max_tile


@functools.lru_cache(maxsize=None)
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _check_params(weight: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor, D: int):
    assert weight.shape == (4 * D, 8) and bias.shape == (8,) and scale.shape == (2,), \
        f"IHC expects weight [{4 * D}, 8], bias [8], scale [2], got {[tuple(t.shape) for t in (weight, bias, scale)]}"
    return weight.contiguous(), bias.contiguous(), scale.contiguous()


class IHCCache(NamedTuple):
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
def _weighted_sum(w, x):
    return w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3]


@triton.jit
def _unstack(x, BT: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (BT, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0[:, None], x1[:, None], x2[:, None], x3[:, None]


@triton.jit
def _stack(x0, x1, x2, x3, BT: tl.constexpr):
    return tl.reshape(tl.join(tl.join(x0, x2), tl.join(x1, x3)), (BT, 4))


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
