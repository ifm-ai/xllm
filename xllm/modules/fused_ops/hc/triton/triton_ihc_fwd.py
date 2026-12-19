import torch
import triton
import triton.language as tl

from .triton_ihc_common import (
    IHCCache,
    _as_tf32,
    _load,
    _load_streams,
    _tile,
    _weighted_sum,
)


def _read_fwd_config(T: int) -> tuple[int, int, int, int, bool]:
    if T <= 256:
        bt, bk, warps, bd = 2, 128, 8, 1024
    elif T <= 512:
        bt, bk, warps, bd = 4, 64, 8, 512
    elif T <= 2048:
        bt, bk, warps, bd = 16, 128, 8, 256
    elif T <= 4096:
        bt, bk, warps, bd = 32, 64, 8, 256
    elif T <= 8192:
        bt, bk, warps, bd = 32, 128, 4, 256
    elif T <= 16384:
        bt, bk, warps, bd = 64, 64, 4, 128
    else:
        bt, bk, warps, bd = 64, 64, 2, 128
    return bt, bk, warps, bd, T <= 512


@triton.jit
def _unstack(x, BT: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (BT, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0[:, None], x1[:, None], x2[:, None], x3[:, None]


@triton.jit
def _ihc_read_fwd_kernel(
    x_ptr, w_ptr, bias_ptr, scale_ptr, rstd_ptr, logits_ptr, a_ptr, b_ptr, h_ptr,
    T, D: tl.constexpr, eps, BT: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    BD: tl.constexpr, UNROLL: tl.constexpr,
):
    K: tl.constexpr = 4 * D
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    valid = t < T

    j = tl.arange(0, 8)
    warp = tl.arange(0, SPLIT_K)
    proj = tl.zeros([SPLIT_K, BT, 8], tl.float32)
    sq = tl.zeros([SPLIT_K, BT], tl.float32)
    for i in tl.range(tl.cdiv(K, BK * SPLIT_K), loop_unroll_factor=UNROLL):
        k = (i * SPLIT_K + warp[:, None]) * BK + tl.arange(0, BK)[None, :]
        x = _load(x_ptr, t[None, :, None] * K + k[:, None, :], valid[None, :, None] & (k < K)[:, None, :])
        w = _load(w_ptr, k[:, :, None] * 8 + j[None, None, :], (k < K)[:, :, None])
        proj = tl.dot(_as_tf32(x, x_ptr), _as_tf32(w, w_ptr), proj, input_precision='tf32')
        sq += tl.sum(x * x, axis=2)

    r = tl.rsqrt(tl.sum(sq, axis=0) / K + eps)
    tl.store(rstd_ptr + t, r, mask=valid)
    logits = tl.sum(proj, axis=0) * r[:, None]
    tl.store(logits_ptr + t[:, None] * 8 + j[None, :], logits, mask=valid[:, None])

    scale = tl.load(scale_ptr + j // 4).to(tl.float32)
    bias = tl.load(bias_ptr + j).to(tl.float32)
    gates = tl.sigmoid(logits * scale[None, :] + bias[None, :])
    a, b = tl.split(tl.permute(tl.reshape(gates, (BT, 2, 4)), (0, 2, 1)))
    gate_off = t[:, None] * 4 + tl.arange(0, 4)[None, :]
    tl.store(a_ptr + gate_off, a, mask=valid[:, None])
    tl.store(b_ptr + gate_off, 2.0 * b, mask=valid[:, None])

    a = _unstack(a, BT)
    for i in range(tl.cdiv(D, BD)):
        d = i * BD + tl.arange(0, BD)
        mask = valid[:, None] & (d < D)[None, :]
        x = _load_streams(x_ptr, t[:, None], d[None, :], mask, D)
        tl.store(h_ptr + t[:, None] * D + d[None, :], _weighted_sum(a, x), mask=mask)


@triton.jit
def _ihc_write_fwd_kernel(x_ptr, lo_ptr, b_ptr, y_ptr, out_ptr, T, D: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    valid = t < T
    b = _load_streams(b_ptr, t, 0, valid, D=1)
    for start in range(0, D, BD):
        d = start + tl.arange(0, BD)
        mask = valid & (d < D)
        y = _load(y_ptr, t * D + d, mask)
        for s in tl.static_range(4):
            off = (t * 4 + s) * D + d
            x = _load(x_ptr, off, mask)
            if lo_ptr is not None:
                x += _load(lo_ptr, off, mask)
            out = x + b[s] * y
            if lo_ptr is not None:
                # Keep what rounding to the stream dtype drops, for the backward to undo this write.
                hi = out.to(out_ptr.dtype.element_ty).to(tl.float32)
                tl.store(lo_ptr + off, out - hi, mask=mask)
                out = hi
            tl.store(out_ptr + off, out, mask=mask)


def ihc_read_fwd(
    streams: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, IHCCache]:
    D = streams.shape[-1]
    T = streams.numel() // (4 * D)
    assert streams.shape[-2] == 4 and weight.shape == (4 * D, 8) and bias.shape == (8,) and scale.shape == (2,), \
        f"IHC shape mismatch: {[tuple(t.shape) for t in (streams, weight, bias, scale)]}"

    h = streams.new_empty((*streams.shape[:-2], D))
    logits = streams.new_empty((T, 8), dtype=torch.float32)
    a, b = logits.new_empty(streams.shape[:-1]), logits.new_empty(streams.shape[:-1])
    cache = IHCCache(logits, logits.new_empty(T), a, b)

    bt, bk, warps, bd, short = _read_fwd_config(T)
    _ihc_read_fwd_kernel[(max(1, triton.cdiv(T, bt)),)](
        streams, weight, bias, scale, cache.rstd, logits, a, b, h, T, D, eps,
        BT=bt, BK=bk, SPLIT_K=warps, BD=bd, UNROLL=1 if short else 2,
        num_warps=warps, num_stages=3 if short else 1,
    )
    return h, cache


def ihc_write_fwd(
    x: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    lo: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return x + b * y, in out if given, which may be x. With lo, add x + lo and leave the new rounding error in lo."""
    T, D = b.numel() // 4, y.shape[-1]
    assert b.shape == (*y.shape[:-1], 4) and x.shape == (*b.shape, D), \
        f"IHC shape mismatch: {[tuple(t.shape) for t in (x, b, y)]}"
    out = torch.empty_like(x) if out is None else out
    _ihc_write_fwd_kernel[(max(1, T),)](x, lo, b, y, out, T, D, _tile(D), num_warps=4)
    return out
