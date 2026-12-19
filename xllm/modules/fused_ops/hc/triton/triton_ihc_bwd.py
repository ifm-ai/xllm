import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .triton_ihc_common import (
    IHCCache,
    _as_tf32,
    _load,
    _load_streams,
    _round_tf32,
    _tile,
    _weighted_sum,
)


@triton.jit
def _stack(x0, x1, x2, x3, BT: tl.constexpr):
    return tl.reshape(tl.join(tl.join(x0, x2), tl.join(x1, x3)), (BT, 4))


@triton.jit
def _read_bwd_gate_kernel(
    x_ptr, scale_ptr, logits_ptr, rstd_ptr, a_ptr, b_ptr, dh_ptr, db_ptr, dp_ptr, c_ptr, partial_ptr,
    T, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
):
    worker, workers = tl.program_id(0), tl.num_programs(0)
    scale_a = tl.load(scale_ptr).to(tl.float32)
    scale_b = tl.load(scale_ptr + 1).to(tl.float32)
    dbias_a = tl.zeros((4,), tl.float32)
    dbias_b = tl.zeros((4,), tl.float32)
    dscale_a = tl.full((), 0.0, tl.float32)
    dscale_b = tl.full((), 0.0, tl.float32)
    s = tl.arange(0, 4)
    for tile in range(worker, tl.cdiv(T, BT), workers):
        t = tile.to(tl.int64) * BT + tl.arange(0, BT)
        valid = t < T
        zero = tl.zeros((BT, BD), tl.float32)
        da = (zero, zero, zero, zero)
        for i in range(tl.cdiv(D, BD)):
            d = i * BD + tl.arange(0, BD)
            mask = valid[:, None] & (d < D)[None, :]
            dh = _load(dh_ptr, t[:, None] * D + d[None, :], mask)
            x = _load_streams(x_ptr, t[:, None], d[None, :], mask, D)
            da = (da[0] + dh * x[0], da[1] + dh * x[1], da[2] + dh * x[2], da[3] + dh * x[3])
        da = _stack(tl.sum(da[0], 1), tl.sum(da[1], 1), tl.sum(da[2], 1), tl.sum(da[3], 1), BT)
        gate_off = t[:, None] * 4 + s[None, :]
        db = _load(db_ptr, gate_off, valid[:, None])
        a = _load(a_ptr, gate_off, valid[:, None])
        b = _load(b_ptr, gate_off, valid[:, None])
        za = da * a * (1.0 - a)
        zb = db * b * (1.0 - b * 0.5)
        logit_off = t[:, None] * 8 + s[None, :]
        logits_a = _load(logits_ptr, logit_off, valid[:, None])
        logits_b = _load(logits_ptr, logit_off + 4, valid[:, None])
        dbias_a += tl.sum(za, axis=0)
        dbias_b += tl.sum(zb, axis=0)
        dscale_a += tl.sum(za * logits_a)
        dscale_b += tl.sum(zb * logits_b)

        dlogits_a = za * scale_a
        dlogits_b = zb * scale_b
        r = _load(rstd_ptr, t, valid)
        # For logits = (x @ W) * r, dp = dlogits * r and dx_proj = dp @ W.T - c * x.
        c = tl.sum(dlogits_a * logits_a + dlogits_b * logits_b, axis=1) * (r * r) / (4 * D)
        tl.store(c_ptr + t, c, mask=valid)
        tl.store(dp_ptr + logit_off, dlogits_a * r[:, None], mask=valid[:, None])
        tl.store(dp_ptr + logit_off + 4, dlogits_b * r[:, None], mask=valid[:, None])
    partial_ptr += worker * 10
    tl.store(partial_ptr + s, dbias_a)
    tl.store(partial_ptr + 4 + s, dbias_b)
    tl.store(partial_ptr + 8, dscale_a)
    tl.store(partial_ptr + 9, dscale_b)


@triton.jit
def _read_bwd_projection_kernel(
    x_ptr, w_ptr, a_ptr, dp_ptr, c_ptr, dh_ptr, go_ptr, dx_ptr, partial_ptr,
    T, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr, SPLIT_T: tl.constexpr, SHARED: tl.constexpr,
):
    K: tl.constexpr = 4 * D
    tiles = tl.cdiv(D, BD)
    j = tl.arange(0, 8)
    # Zero-pad the eight gate columns for the inner dimension of dp @ W.T.
    j16 = tl.arange(0, 16)
    for tile in range(tl.program_id(0), 4 * tiles * SPLIT_T, tl.num_programs(0)):
        part = tile // (4 * tiles)
        s = (tile // tiles) % 4
        d = (tile % tiles) * BD + tl.arange(0, BD)
        k = s * D + d
        w = _load(w_ptr, k[:, None] * 8 + j16[None, :], (d < D)[:, None] & (j16 < 8)[None, :])
        wt = tl.trans(_as_tf32(w, w_ptr))
        dw = tl.zeros((BD, 8), tl.float32)
        for i in range(tl.cdiv(T, SPLIT_T * BT)):
            t = (part + i * SPLIT_T).to(tl.int64) * BT + tl.arange(0, BT)
            valid = t < T
            mask = valid[:, None] & (d < D)[None, :]
            x_off = t[:, None] * K + k[None, :]
            h_off = t[:, None] * D + d[None, :]
            dp = _round_tf32(_load(dp_ptr, t[:, None] * 8 + j16[None, :], valid[:, None] & (j16 < 8)[None, :]))
            c = _load(c_ptr, t, valid)
            x = _load(x_ptr, x_off, mask)

            dp8, _ = tl.split(tl.permute(tl.reshape(dp, (BT, 2, 8)), (0, 2, 1)))
            dw = tl.dot(tl.trans(_as_tf32(x, x_ptr)), dp8, dw, input_precision='tf32')

            dx = tl.dot(dp, wt, input_precision='tf32')
            dh = _load(dh_ptr, h_off, mask)
            a = _load(a_ptr, t * 4 + s, valid)
            dx += a[:, None] * dh
            dx = dx - c[:, None] * x
            dx += _load(go_ptr, h_off if SHARED else x_off, mask)
            tl.store(dx_ptr + x_off, dx, mask=mask)
        tl.store(partial_ptr + (part * K + k[:, None]) * 8 + j[None, :], dw, mask=(d < D)[:, None])


@triton.jit
def _read_bwd_reduce_kernel(
    dw_partial_ptr, gate_partial_ptr, dw_ptr, dbias_ptr, dscale_ptr, num_gate_partials,
    D: tl.constexpr, SPLIT_T: tl.constexpr, MAX_GATE_PARTIALS: tl.constexpr,
):
    worker, workers = tl.program_id(0), tl.num_programs(0)
    SIZE: tl.constexpr = 4 * D * 8
    for tile in range(worker, tl.cdiv(SIZE, 128), workers):
        i = tile * 128 + tl.arange(0, 128)
        parts = _load(dw_partial_ptr, tl.arange(0, SPLIT_T)[:, None] * SIZE + i[None, :], (i < SIZE)[None, :])
        tl.store(dw_ptr + i, tl.sum(parts, axis=0), mask=i < SIZE)
    p = tl.arange(0, MAX_GATE_PARTIALS)
    for i in range(worker, 10, workers):
        total = tl.sum(_load(gate_partial_ptr, p * 10 + i, p < num_gate_partials), axis=0)
        if i < 8:
            tl.store(dbias_ptr + i, total)
        else:
            tl.store(dscale_ptr + i - 8, total)


@triton.jit
def _ihc_write_bwd_kernel(
    b_ptr, y_ptr, go_ptr, db_ptr, dy_ptr, x_ptr, lo_ptr, a_ptr, h_ptr,
    T, D: tl.constexpr, BD: tl.constexpr, SHARED: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    valid = t < T
    b = _load_streams(b_ptr, t, 0, valid, D=1)
    if x_ptr is not None:
        a = _load_streams(a_ptr, t, 0, valid, D=1)
    zero = tl.zeros((BD,), tl.float32)
    db = (zero, zero, zero, zero)
    for start in range(0, D, BD):
        d = start + tl.arange(0, BD)
        mask = valid & (d < D)
        go = _load_streams(go_ptr, t, d, mask, D, SHARED)
        y = _load(y_ptr, t * D + d, mask)
        db = (db[0] + go[0] * y, db[1] + go[1] * y, db[2] + go[2] * y, db[3] + go[3] * y)
        tl.store(dy_ptr + t * D + d, _weighted_sum(b, go), mask=mask)
        if lo_ptr is not None:
            # Undo the write, then repeat the read before it.
            h = zero
            for s in tl.static_range(4):
                off = (t * 4 + s) * D + d
                x = _load(x_ptr, off, mask) + _load(lo_ptr, off, mask) - b[s] * y
                hi = x.to(x_ptr.dtype.element_ty).to(tl.float32)
                tl.store(x_ptr + off, hi, mask=mask)
                tl.store(lo_ptr + off, x - hi, mask=mask)
                h += a[s] * hi
            tl.store(h_ptr + t * D + d, h, mask=mask)
        elif x_ptr is not None:
            h = _weighted_sum(a, _load_streams(x_ptr, t, d, mask, D))
            tl.store(h_ptr + t * D + d, h, mask=mask)
    for s in tl.static_range(4):
        tl.store(db_ptr + t * 4 + s, tl.sum(db[s], axis=0), mask=valid)


@functools.lru_cache(maxsize=None)
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class _ReadBwdConfig(NamedTuple):
    gate_bt: int
    gate_bd: int
    bt: int
    bd: int
    warps: int
    workers: int
    split_t: int


def _read_bwd_config(device: torch.device, T: int, D: int) -> _ReadBwdConfig:
    sms = _num_sms(device)
    bt, bd, warps, per_sm = (64, 64, 4, 2) if T <= 512 else (32, 128, 2, 6)
    workers = sms * per_sm
    # Partition tokens across workers. Each partition writes disjoint dx and a partial dW.
    split_t = max(triton.cdiv(T, 1024), triton.cdiv(workers, 4 * triton.cdiv(D, bd)))
    split_t = triton.next_power_of_2(max(1, min(64, triton.cdiv(T, 128), split_t)))

    # H200 measurements favor single-warp tiles for large, wide streams.
    # Keep the original split_t so the extra workers don't grow the dW workspace.
    if T > 512 and D >= 512 and T * D > 2**21:
        return _ReadBwdConfig(gate_bt=1, gate_bd=256, bt=16, bd=64, warps=1, workers=16 * sms, split_t=split_t)
    return _ReadBwdConfig(4, 128, bt, bd, warps, workers, split_t)


def _stream_grad(go: torch.Tensor) -> tuple[torch.Tensor, bool]:
    # Sum pooling broadcasts one gradient across all four streams.
    if go.stride(-2) == 0 and go.select(-2, 0).is_contiguous():
        return go.select(-2, 0), True
    return go.contiguous(), False


def ihc_read_bwd(
    dh: torch.Tensor,
    db: torch.Tensor,
    go: torch.Tensor,
    streams: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    cache: IHCCache,
    *,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the gradients of streams, weight, bias and scale. With inplace, the first one overwrites go."""
    T, D = cache.rstd.numel(), streams.shape[-1]
    dh, db = dh.contiguous(), db.contiguous()
    go, shared = _stream_grad(go)
    assert not (inplace and shared), "a gradient shared by the four streams cannot hold theirs"
    dx = go if inplace else streams.new_empty(streams.shape)
    dw, dbias, dscale = torch.empty_like(weight), scale.new_empty(8), torch.empty_like(scale)

    cfg = _read_bwd_config(streams.device, T, D)
    dp, c = torch.empty_like(cache.logits), torch.empty_like(cache.rstd)
    dw_partial = dp.new_empty((cfg.split_t, 4 * D, 8))
    gate_partial = dp.new_empty((cfg.workers, 10))  # Eight bias and two scale gradients per worker.
    grid = (cfg.workers,)
    _read_bwd_gate_kernel[grid](
        streams, scale, cache.logits, cache.rstd, cache.a, cache.b, dh, db, dp, c, gate_partial, T, D,
        BT=cfg.gate_bt, BD=cfg.gate_bd, num_warps=cfg.warps, num_stages=1,
    )
    _read_bwd_projection_kernel[grid](
        streams, weight, cache.a, dp, c, dh, go, dx, dw_partial, T, D,
        BT=cfg.bt, BD=cfg.bd, SPLIT_T=cfg.split_t, SHARED=shared, num_warps=cfg.warps, num_stages=1,
    )
    _read_bwd_reduce_kernel[grid](
        dw_partial, gate_partial, dw, dbias, dscale, cfg.workers, D,
        SPLIT_T=cfg.split_t, MAX_GATE_PARTIALS=triton.next_power_of_2(cfg.workers),
        num_warps=cfg.warps, num_stages=1,
    )
    return dx, dw, dbias, dscale


def ihc_write_bwd(go: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the gradients of b and y."""
    T, D = b.numel() // 4, y.shape[-1]
    go, shared = _stream_grad(go)
    db, dy = torch.empty_like(b), y.new_empty(y.shape)
    _ihc_write_bwd_kernel[(max(1, T),)](
        b, y, go, db, dy, None, None, None, None, T, D, _tile(D, 256), shared, num_warps=1,
    )
    return db, dy


def ihc_sublayer_bwd(
    go: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    lo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ihc_write_bwd that also returns, first, the sublayer input h = sum_i a_i x_i.

    Without lo, x holds the streams that the sublayer read, and h has the bits of ihc_read_fwd. With lo, x + lo are the
    streams after the write, and are replaced by those before it.
    """
    T, D = b.numel() // 4, y.shape[-1]
    go, shared = _stream_grad(go)
    h, db, dy = y.new_empty(y.shape), torch.empty_like(b), y.new_empty(y.shape)
    _ihc_write_bwd_kernel[(max(1, T),)](
        b, y, go, db, dy, x, lo, a, h, T, D, _tile(D, 256), shared, num_warps=2,
    )
    return h, db, dy
