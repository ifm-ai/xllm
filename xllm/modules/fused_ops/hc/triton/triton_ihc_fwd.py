import torch
import triton
import triton.language as tl

from .triton_ihc_common import (
    IHCCache,
    _as_tf32,
    _gate_layout,
    _head_id,
    _load,
    _load_streams,
    _read_layout,
    _require_contiguous,
    _tile,
    _weighted_sum,
)


def _read_fwd_config(T: int, H: int, D: int, dtype: torch.dtype) -> tuple[int, int, int, int, int]:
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

    # Keep the projection reduction order independent of the number of physical warps.
    split_k = warps
    if H > 1 and T > 2048:
        # Smaller tiles keep fewer values from the four streams live at once.
        if D <= 256:
            bd = 64
        # FP32 conversions and unaligned loads can spill registers across K iterations.
        if warps == 2 and 4 * D > bk * split_k and (dtype == torch.float32 or D % 8 != 0):
            bd, warps = 64, 4
    return bt, bk, split_k, bd, warps


@triton.jit
def _unstack(x, BT: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (BT, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0[:, None], x1[:, None], x2[:, None], x3[:, None]


@triton.jit
def _ihc_read_fwd_kernel(
    x_ptr, w_ptr, bias_ptr, scale_ptr, rstd_ptr, logits_ptr, a_ptr, b_ptr, h_ptr,
    T, H: tl.constexpr, D: tl.constexpr, eps, BT: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    BD: tl.constexpr, UNROLL: tl.constexpr,
):
    # Streams are [T, 4, H, D], projection weights [H, 4*D, 8] and gates [T, H, 4].
    K: tl.constexpr = 4 * D
    head = _head_id(H)
    w_ptr += head * K * 8
    bias_ptr += head * 8
    scale_ptr += head * 2
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    valid = t < T
    row = t * H + head

    j = tl.arange(0, 8)
    part = tl.arange(0, SPLIT_K)
    proj = tl.zeros([SPLIT_K, BT, 8], tl.float32)
    sq = tl.zeros([SPLIT_K, BT], tl.float32)
    for i in tl.range(tl.cdiv(K, BK * SPLIT_K), loop_unroll_factor=UNROLL):
        k = (i * SPLIT_K + part[:, None]) * BK + tl.arange(0, BK)[None, :]
        # k indexes one head across four streams. Each stream has stride H * D.
        col = k + (k // D) * ((H - 1) * D) + head * D
        x = _load(x_ptr, t[None, :, None] * (H * K) + col[:, None, :], valid[None, :, None] & (k < K)[:, None, :])
        w = _load(w_ptr, k[:, :, None] * 8 + j[None, None, :], (k < K)[:, :, None])
        proj = tl.dot(_as_tf32(x, x_ptr), _as_tf32(w, w_ptr), proj, input_precision='tf32')
        sq += tl.sum(x * x, axis=2)

    r = tl.rsqrt(tl.sum(sq, axis=0) / K + eps)
    tl.store(rstd_ptr + row, r, mask=valid)
    logits = tl.sum(proj, axis=0) * r[:, None]
    tl.store(logits_ptr + row[:, None] * 8 + j[None, :], logits, mask=valid[:, None])

    scale = tl.load(scale_ptr + j // 4).to(tl.float32)
    bias = tl.load(bias_ptr + j).to(tl.float32)
    gates = tl.sigmoid(logits * scale[None, :] + bias[None, :])
    a, b = tl.split(tl.permute(tl.reshape(gates, (BT, 2, 4)), (0, 2, 1)))
    gate_off = row[:, None] * 4 + tl.arange(0, 4)[None, :]
    tl.store(a_ptr + gate_off, a, mask=valid[:, None])
    tl.store(b_ptr + gate_off, 2.0 * b, mask=valid[:, None])

    a = _unstack(a, BT)
    for i in range(tl.cdiv(D, BD)):
        d = i * BD + tl.arange(0, BD)
        mask = valid[:, None] & (d < D)[None, :]
        x = _load_streams(x_ptr, t[:, None], head * D + d[None, :], mask, H * D)
        tl.store(h_ptr + row[:, None] * D + d[None, :], _weighted_sum(a, x), mask=mask)


@triton.jit
def _ihc_recompute_h_kernel(x_ptr, a_ptr, h_ptr, T, H: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    t, head = tl.program_id(0).to(tl.int64), _head_id(H)
    row = t * H + head
    valid = t < T
    a = _load_streams(a_ptr, row, 0, valid, D=1)
    for start in range(0, D, BD):
        d = start + tl.arange(0, BD)
        mask = valid & (d < D)
        x = _load_streams(x_ptr, t, head * D + d, mask, H * D)
        tl.store(h_ptr + row * D + d, _weighted_sum(a, x), mask=mask)


@triton.jit
def _ihc_write_fwd_kernel(
    x_ptr, lo_ptr, b_ptr, y_ptr, out_ptr, T, H: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, FLAT: tl.constexpr,
):
    if FLAT:
        # Neighboring programs write adjacent heads of the same token.
        row = tl.program_id(0).to(tl.int64)
        t, head = row // H, row % H
    else:
        t, head = tl.program_id(0).to(tl.int64), _head_id(H)
        row = t * H + head
    valid = t < T
    b = _load_streams(b_ptr, row, 0, valid, D=1)
    for start in range(0, D, BD):
        d = start + tl.arange(0, BD)
        mask = valid & (d < D)
        y = _load(y_ptr, row * D + d, mask)
        for s in tl.static_range(4):
            off = ((t * 4 + s) * H + head) * D + d
            x = _load(x_ptr, off, mask)
            if lo_ptr is not None:
                x += _load(lo_ptr, off, mask)
            out = x + b[s] * y
            if lo_ptr is not None:
                # Keep what rounding to the stream dtype drops. Writing -b * y then undoes this write.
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
    H, D = _read_layout(streams, weight, bias, scale)
    T = streams.numel() // (4 * H * D)
    _require_contiguous(streams, weight, bias, scale)
    h = streams.new_empty((*streams.shape[:-2], H * D))
    logits = streams.new_empty((T * H, 8), dtype=torch.float32)
    a = logits.new_empty((*streams.shape[:-2], *scale.shape[:-1], 4))
    b = torch.empty_like(a)
    cache = IHCCache(logits, logits.new_empty(T * H), a, b)

    bt, bk, split_k, bd, warps = _read_fwd_config(T, H, D, streams.dtype)
    short = T <= 512
    _ihc_read_fwd_kernel[(max(1, triton.cdiv(T, bt)), H)](
        streams, weight, bias, scale, cache.rstd, logits, a, b, h, T, H, D, eps,
        BT=bt, BK=bk, SPLIT_K=split_k, BD=bd, UNROLL=1 if short else 2,
        num_warps=warps, num_stages=3 if short else 1,
    )
    return h, cache


def ihc_recompute_h(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Return the h of ihc_read_fwd from the same streams and their read gates, with the same bits."""
    _require_contiguous(x, a)
    h = x.new_empty((*x.shape[:-2], x.shape[-1]))
    H, D = _gate_layout(h.shape, a)
    T = a.numel() // (4 * H)
    _ihc_recompute_h_kernel[(max(1, T), H)](x, a, h, T, H, D, _tile(D, 256), num_warps=1)
    return h


def ihc_write_fwd(
    x: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    lo: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return x + b * y, in out if given, which may be x. With lo, add x + lo and leave the new rounding error in lo."""
    H, D = _gate_layout(y.shape, b)
    T = b.numel() // (4 * H)
    if x.shape != (*y.shape[:-1], 4, H * D):
        raise ValueError(f"iHC stream shape {x.shape} does not match {y.shape}")
    _require_contiguous(x, b, y, lo, out)
    if lo is not None and (lo.shape != x.shape or lo.dtype != torch.float32 or lo.device != x.device):
        raise ValueError("iHC lo must be FP32 with the stream shape and device")
    if out is not None and (out.shape != x.shape or out.dtype != x.dtype or out.device != x.device):
        raise ValueError("iHC out must match the stream shape, dtype and device")
    out = torch.empty_like(x) if out is None else out
    flat = H > 1 and T > 2048
    grid = (T * H,) if flat else (max(1, T), H)
    warps = 2 if flat and D <= 512 else 4
    _ihc_write_fwd_kernel[grid](x, lo, b, y, out, T, H, D, _tile(D), FLAT=flat, num_warps=warps)
    return out
