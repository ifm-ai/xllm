from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .triton_ihc_common import (
    IHCCache,
    _check_params,
    _load,
    _num_sms,
    _load_streams,
    _round_tf32,
    _sizes,
    _stack,
    _stream_grad,
    _tile,
    _weighted_sum,
)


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
        da0 = tl.zeros((BT, BD), tl.float32)
        da1 = tl.zeros((BT, BD), tl.float32)
        da2 = tl.zeros((BT, BD), tl.float32)
        da3 = tl.zeros((BT, BD), tl.float32)
        if dh_ptr is not None:
            for i in range(tl.cdiv(D, BD)):
                d = i * BD + tl.arange(0, BD)
                mask = valid[:, None] & (d < D)[None, :]
                dh = _load(dh_ptr, t[:, None] * D + d[None, :], mask)
                x0, x1, x2, x3 = _load_streams(x_ptr, t[:, None], d[None, :], mask, D)
                da0 += dh * x0
                da1 += dh * x1
                da2 += dh * x2
                da3 += dh * x3
        da = _stack(tl.sum(da0, 1), tl.sum(da1, 1), tl.sum(da2, 1), tl.sum(da3, 1), BT)
        gate_off = t[:, None] * 4 + s[None, :]
        db = tl.zeros((BT, 4), tl.float32)
        if db_ptr is not None:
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
    j16 = tl.arange(0, 16)
    for tile in range(tl.program_id(0), 4 * tiles * SPLIT_T, tl.num_programs(0)):
        part = tile // (4 * tiles)
        s = (tile // tiles) % 4
        d = (tile % tiles) * BD + tl.arange(0, BD)
        k = s * D + d
        w = _load(w_ptr, k[:, None] * 8 + j16[None, :], (d < D)[:, None] & (j16 < 8)[None, :])
        wt = tl.trans(_round_tf32(w) if w_ptr.dtype.element_ty == tl.float32 else w)
        dw = tl.zeros((BD, 8), tl.float32)
        for i in range(tl.cdiv(T, SPLIT_T * BT)):
            t = (part + i * SPLIT_T).to(tl.int64) * BT + tl.arange(0, BT)
            valid = t < T
            mask = valid[:, None] & (d < D)[None, :]
            x_off = t[:, None] * K + k[None, :]
            h_off = t[:, None] * D + d[None, :]
            dp = _load(dp_ptr, t[:, None] * 8 + j16[None, :], valid[:, None] & (j16 < 8)[None, :])
            c = _load(c_ptr, t, valid)
            dp = _round_tf32(dp)
            x = _load(x_ptr, x_off, mask)

            dp8, _ = tl.split(tl.permute(tl.reshape(dp, (BT, 2, 8)), (0, 2, 1)))
            x32 = _round_tf32(x) if x_ptr.dtype.element_ty == tl.float32 else x
            dw = tl.dot(tl.trans(x32), dp8, dw, input_precision='tf32')

            dx = tl.dot(dp, wt, input_precision='tf32')
            if dh_ptr is not None:
                dh = _load(dh_ptr, h_off, mask)
                a = _load(a_ptr, t * 4 + s, valid)
                dx += a[:, None] * dh
            dx = dx - c[:, None] * x
            if go_ptr is not None:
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
def _ihc_write_bwd_kernel(b_ptr, y_ptr, go_ptr, db_ptr, dy_ptr, T, D: tl.constexpr, BD: tl.constexpr,
                          SHARED: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    valid = t < T
    b = (_load(b_ptr, t * 4, valid), _load(b_ptr, t * 4 + 1, valid),
         _load(b_ptr, t * 4 + 2, valid), _load(b_ptr, t * 4 + 3, valid))
    zero = tl.zeros((BD,), tl.float32)
    db = (zero, zero, zero, zero)
    for start in range(0, D, BD):
        d = start + tl.arange(0, BD)
        mask = valid & (d < D)
        go = _load_streams(go_ptr, t, d, mask, D, SHARED)
        y = _load(y_ptr, t * D + d, mask)
        db = (db[0] + go[0] * y, db[1] + go[1] * y, db[2] + go[2] * y, db[3] + go[3] * y)
        tl.store(dy_ptr + t * D + d, _weighted_sum(b, go), mask=mask)
    for s in tl.static_range(4):
        tl.store(db_ptr + t * 4 + s, tl.sum(db[s], axis=0), mask=valid)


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
    split_t = max(triton.cdiv(T, 1024), triton.cdiv(workers, 4 * triton.cdiv(D, bd)))
    split_t = triton.next_power_of_2(max(1, min(64, triton.cdiv(T, 128), split_t)))

    # H200 measurements favor single-warp tiles for large, wide streams.
    # Keep the original split_t so the extra workers don't grow the dW workspace.
    if T > 512 and D >= 512 and T * D > 2**21:
        return _ReadBwdConfig(gate_bt=1, gate_bd=256, bt=16, bd=64, warps=1, workers=16 * sms, split_t=split_t)
    return _ReadBwdConfig(4, 128, bt, bd, warps, workers, split_t)


def ihc_read_bwd_kernel_fn(
    dh: torch.Tensor | None,
    db: torch.Tensor | None,
    go: torch.Tensor | None,
    streams: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    scale: torch.Tensor,
    cache: IHCCache,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, D = _sizes(streams)
    weight, bias, scale = _check_params(weight, bias, scale, D)
    assert dh is None or dh.shape == (*streams.shape[:-2], D)
    assert db is None or db.shape == cache.b.shape
    assert go is None or go.shape == streams.shape
    dh, db = (None if g is None else g.contiguous() for g in (dh, db))
    go, shared = (None, False) if go is None else _stream_grad(go)
    dx = streams.new_empty(streams.shape)
    dw, dbias, dscale = torch.empty_like(weight), torch.empty_like(bias), torch.empty_like(scale)

    cfg = _read_bwd_config(streams.device, T, D)
    dp, c = torch.empty_like(cache.logits), torch.empty_like(cache.rstd)
    dw_partial, gate_partial = dp.new_empty((cfg.split_t, 4 * D, 8)), dp.new_empty((cfg.workers, 10))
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


def ihc_write_bwd_kernel_fn(go: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    D = go.shape[-1]
    T = go.numel() // (4 * D)
    assert b.shape == go.shape[:-1] and b.is_contiguous() and y.shape == (*go.shape[:-2], D)
    go, shared = _stream_grad(go)
    db, dy = torch.empty_like(b), y.new_empty(y.shape)
    _ihc_write_bwd_kernel[(max(1, T),)](b, y.contiguous(), go, db, dy, T, D, _tile(D, 256), shared, num_warps=1)
    return db, dy
