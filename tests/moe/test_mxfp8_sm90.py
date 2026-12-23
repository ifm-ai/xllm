"""Tests for Hopper SM90 (H200) exact B300 1x32 / 32x32 RCEIL UE8M0 MXFP8 fake-quant kernels.

Runs CPU gating/hook checks on 0-GPU hosts and full Triton exactness + parity + optional B300
silicon golden verification on CUDA CC >= 8 GPUs (Hopper H200 / Blackwell B300 / Ampere / Ada):
    pytest -v tests/moe/test_mxfp8_sm90.py
    B300_GOLDEN_PATH=/path/to/b300_golden.pt pytest -v tests/moe/test_mxfp8_sm90.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pytest
import torch
import torch.nn.functional as F

from xllm.modules.model_parallel import layers as mp_layers
from xllm.modules.moe import mxfp8_sm90 as sm90


def _is_supported_cuda_gpu() -> bool:
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) >= (8, 9)


def _parity_metrics(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, float]:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = float(bf.abs().max().item()) if bf.numel() > 0 else 0.0
    max_rel = max_abs / max(denom, 1e-12)
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    cos = float(torch.dot(af, bf).item() / (na * nb)) if (na > 0.0 and nb > 0.0) else (1.0 if na == nb else 0.0)
    return max_abs, max_rel, cos


def _assert_bit_exact_bf16_with_nan(got: torch.Tensor, ref: torch.Tensor, label: str = "") -> None:
    assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
    assert got.dtype == ref.dtype, f"{label}: dtype {got.dtype} != {ref.dtype}"
    nan_got = torch.isnan(got)
    nan_ref = torch.isnan(ref)
    assert torch.equal(nan_got, nan_ref), (
        f"{label}: NaN mask mismatch (got={nan_got.sum().item()}, ref={nan_ref.sum().item()})"
    )
    assert not torch.isinf(got).any(), f"{label}: unexpected Inf in got"
    fin = ~nan_ref
    if fin.any():
        max_diff = (got[fin].float() - ref[fin].float()).abs().max().item()
        assert max_diff == 0.0, f"{label}: non-zero diff on finite elements: max_diff={max_diff}"


# =============================================================================
# Pure-PyTorch Exact B300 RCEIL MXFP8 Reference Helpers (100% Self-Contained)
# =============================================================================


def _to_mx_rceil_ref(data_hp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = data_hp.shape
    blocks = data_hp.contiguous().reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    q_blocks, scale_u8 = sm90._quantize_blocks_f32_non_laundering(blocks.to(torch.float32), (-1,))
    return q_blocks.reshape(orig_shape), scale_u8.view(torch.float8_e8m0fnu).squeeze(-1)


def _to_mx_dim0_rceil_ref(data_hp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    m, k = data_hp.shape
    blocks = data_hp.contiguous().view(m // 32, 32, k).to(torch.float32)
    q_blocks, scale_u8 = sm90._quantize_blocks_f32_non_laundering(blocks, (1,))
    return q_blocks.view(m, k), scale_u8.view(torch.float8_e8m0fnu).squeeze(1)


def _quantize_mxfp8_ref(
    x: torch.Tensor, *, quant_dim: int = -1, pack_sf: bool = True, sf_pad_byte: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    norm_dim = quant_dim if quant_dim < 0 else quant_dim - x.ndim
    assert norm_dim in (-1, -2)
    if norm_dim == -1:
        q, sc = _to_mx_rceil_ref(x)
        if pack_sf:
            sc = sm90.pack_sf_128x4(sc, pad_byte=sf_pad_byte)
        return q, sc
    # quant_dim == -2
    xt = x.transpose(-1, -2).contiguous()
    qt, sct = _to_mx_rceil_ref(xt)
    q = qt.transpose(-1, -2).contiguous()
    if pack_sf:
        sc = sm90.pack_sf_128x4(sct, pad_byte=sf_pad_byte)
    else:
        sc = sct
    return q, sc


def _dequantize_mxfp8_ref(
    q: torch.Tensor,
    sf: torch.Tensor,
    *,
    quant_dim: int = -1,
    cu_seqlens: Optional[torch.Tensor] = None,
    varlen_axis: Optional[str] = None,
    out_dtype: torch.dtype = torch.float32,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    if varlen_axis == "m":
        assert cu_seqlens is not None
        cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
        num_e = len(cu_list) - 1
        dim = int(q.shape[1])
        sf_k = dim // 32
        out_parts = []
        sf6 = sf.unsqueeze(0) if sf.ndim == 5 else sf
        for e in range(num_e):
            s0, s1 = cu_list[e], cu_list[e + 1]
            m_e = s1 - s0
            if m_e == 0:
                continue
            off_t = s0 // 128 + e
            nt = sm90._ceil_div(m_e, 128)
            sc_e = sm90.unpack_sf_128x4(sf6[:, off_t : off_t + nt], m_e, sf_k).squeeze(0)
            sc_f32 = sm90._e8m0_u8_to_dequant_fp32(sc_e.view(torch.uint8)).repeat_interleave(32, dim=-1)
            out_parts.append((q[s0:s1].to(torch.float32) * sc_f32).to(out_dtype))
        return torch.cat(out_parts, dim=0) if out_parts else torch.empty((0, dim), dtype=out_dtype, device=q.device)

    if varlen_axis == "k":
        assert cu_seqlens is not None
        cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
        num_e = len(cu_list) - 1
        mn = int(q.shape[0])
        sf6 = sf.unsqueeze(0) if sf.ndim == 5 else sf
        parts: List[torch.Tensor] = []
        for e in range(num_e):
            s0, s1 = cu_list[e], cu_list[e + 1]
            k_e = s1 - s0
            if k_e == 0:
                parts.append(torch.empty((mn, 0), dtype=out_dtype, device=q.device))
                continue
            off_t = s0 // 128 + e
            sf_k_e = sm90._ceil_div(k_e, 32)
            nt = sm90._ceil_div(sf_k_e, 4)
            sc_e = sm90.unpack_sf_128x4(sf6[:, :, off_t : off_t + nt], mn, sf_k_e).squeeze(0)
            sc_f32 = sm90._e8m0_u8_to_dequant_fp32(sc_e.view(torch.uint8)).repeat_interleave(32, dim=-1)[:, :k_e]
            parts.append((q[:, s0:s1].to(torch.float32) * sc_f32).to(out_dtype))
        return parts

    norm_dim = quant_dim if quant_dim < 0 else quant_dim - q.ndim
    assert norm_dim in (-1, -2)
    q_f32 = q.to(torch.float32)
    if norm_dim == -1:
        mn, k = int(q.shape[-2]), int(q.shape[-1])
        sf_k = k // 32
        sc = sm90.unpack_sf_128x4(sf, mn, sf_k) if sf.ndim >= 5 else sf
        sc_f32 = sm90._e8m0_u8_to_dequant_fp32(sc.view(torch.uint8)).repeat_interleave(32, dim=-1)
        return (q_f32 * sc_f32).to(out_dtype)
    k, mn = int(q.shape[-2]), int(q.shape[-1])
    sf_k = k // 32
    sc = sm90.unpack_sf_128x4(sf, mn, sf_k) if sf.ndim >= 5 else sf
    sc_f32 = sm90._e8m0_u8_to_dequant_fp32(sc.view(torch.uint8)).transpose(-1, -2).repeat_interleave(32, dim=-2)
    return (q_f32 * sc_f32).to(out_dtype)


def _pack_varlen_m_from_flat_ref(
    sc_2d: torch.Tensor, cu_seqlens_m: torch.Tensor, dim: int, *, pad_byte: int = 0
) -> torch.Tensor:
    cu_list = [int(v) for v in cu_seqlens_m.detach().cpu().tolist()]
    num_e = len(cu_list) - 1
    total_m = cu_list[-1]
    sf_k = dim // 32
    rk = sm90._ceil_div(sf_k, 4)
    total_tiles = sm90._varlen_total_tiles_no_sync(total_m, num_e)
    sf_out = torch.full((1, total_tiles, rk, 32, 4, 4), int(pad_byte) & 0xFF, dtype=torch.uint8, device=sc_2d.device)
    for e in range(num_e):
        s0, s1 = cu_list[e], cu_list[e + 1]
        m_e = s1 - s0
        if m_e == 0:
            continue
        off_t = s0 // 128 + e
        packed_e = sm90.pack_sf_128x4(sc_2d[s0:s1], pad_byte=pad_byte).view(torch.uint8)
        nt = packed_e.shape[0]
        sf_out[0, off_t : off_t + nt] = packed_e
    return sf_out.view(torch.float8_e8m0fnu)


def _quantize_varlen_k_operand_ref(
    x_rows: torch.Tensor, cu_seqlens_k: torch.Tensor, *, sf_pad_byte: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    cu_list = [int(v) for v in cu_seqlens_k.detach().cpu().tolist()]
    num_e = len(cu_list) - 1
    total_k, mn = int(x_rows.shape[0]), int(x_rows.shape[1])
    total_tiles = sm90._varlen_total_tiles_no_sync(total_k, num_e)
    rm = sm90._ceil_div(mn, 128)
    q_row = torch.empty((total_k, mn), dtype=torch.uint8, device=x_rows.device)
    sf_out = torch.full((1, rm, total_tiles, 32, 4, 4), int(sf_pad_byte) & 0xFF, dtype=torch.uint8, device=x_rows.device)
    for e in range(num_e):
        s0, s1 = cu_list[e], cu_list[e + 1]
        k_e = s1 - s0
        if k_e == 0:
            continue
        k_pad = ((k_e + 31) // 32) * 32
        chunk = x_rows[s0:s1]
        chunk_pad = F.pad(chunk, (0, 0, 0, k_pad - k_e)) if k_pad != k_e else chunk
        q_e, sc_e = _to_mx_dim0_rceil_ref(chunk_pad)
        q_row[s0:s1] = q_e[:k_e].view(torch.uint8)
        packed_e = sm90.pack_sf_128x4(sc_e.t().contiguous(), pad_byte=sf_pad_byte).view(torch.uint8)
        off_t = s0 // 128 + e
        nt = packed_e.shape[1]
        sf_out[0, :, off_t : off_t + nt] = packed_e
    return q_row.view(torch.float8_e4m3fn).t(), sf_out.view(torch.float8_e8m0fnu)


def _varlen_m_dequant_gemm_ref(
    aq: torch.Tensor,
    asf: torch.Tensor,
    wq: torch.Tensor,
    wsf: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    b_quant_dim: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    a_deq = _dequantize_mxfp8_ref(aq, asf, quant_dim=-1, cu_seqlens=cu_seqlens_m, varlen_axis="m", out_dtype=torch.float32)
    assert isinstance(a_deq, torch.Tensor)
    w_deq = _dequantize_mxfp8_ref(wq, wsf, quant_dim=b_quant_dim, out_dtype=torch.float32)
    assert isinstance(w_deq, torch.Tensor)
    cu_list = [int(v) for v in cu_seqlens_m.detach().cpu().tolist()]
    n_out = int(w_deq.shape[1] if b_quant_dim == -1 else w_deq.shape[2])
    out = torch.empty((int(a_deq.shape[0]), n_out), dtype=out_dtype, device=a_deq.device)
    for e in range(len(cu_list) - 1):
        s0, s1 = cu_list[e], cu_list[e + 1]
        if s1 == s0:
            continue
        rhs = w_deq[e].t() if b_quant_dim == -1 else w_deq[e]
        out[s0:s1] = (a_deq[s0:s1] @ rhs).to(out_dtype)
    return out


def _varlen_k_dequant_gemm_ref(
    qa: torch.Tensor,
    sfa: torch.Tensor,
    qb: torch.Tensor,
    sfb: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    add_to_output: bool = False,
) -> torch.Tensor:
    pa = _dequantize_mxfp8_ref(qa, sfa, quant_dim=-2, cu_seqlens=cu_seqlens_k, varlen_axis="k", out_dtype=torch.float32)
    pb = _dequantize_mxfp8_ref(qb, sfb, quant_dim=-2, cu_seqlens=cu_seqlens_k, varlen_axis="k", out_dtype=torch.float32)
    assert isinstance(pa, list) and isinstance(pb, list)
    num_e = len(pa)
    m_out, n_out = int(qa.shape[0]), int(qb.shape[0])
    res = out if out is not None else torch.zeros((num_e, m_out, n_out), dtype=out_dtype, device=qa.device)
    if not add_to_output:
        res.zero_()
    for e in range(num_e):
        if pa[e].shape[1] == 0:
            continue
        contrib = (pa[e] @ pb[e].t()).to(out_dtype)
        if add_to_output:
            res[e] = res[e] + contrib
        else:
            res[e] = contrib
    return res


def _qd_1x32_row_ref(t: torch.Tensor) -> torch.Tensor:
    q, sf = _quantize_mxfp8_ref(t, quant_dim=-1, pack_sf=True)
    res = _dequantize_mxfp8_ref(q, sf, quant_dim=-1, out_dtype=torch.float32)
    assert isinstance(res, torch.Tensor)
    return res


def _qd_1x32_col_ref(t: torch.Tensor) -> torch.Tensor:
    m, n = t.shape
    if m == 0:
        return torch.empty((0, n), device=t.device, dtype=torch.float32)
    m_pad = ((m + 31) // 32) * 32
    tp = F.pad(t, (0, 0, 0, m_pad - m)) if m_pad != m else t
    q, sf = _quantize_mxfp8_ref(tp, quant_dim=-2, pack_sf=True)
    res = _dequantize_mxfp8_ref(q, sf, quant_dim=-2, out_dtype=torch.float32)
    assert isinstance(res, torch.Tensor)
    return res[:m]


def _qd_weight_ref(w3d: torch.Tensor, use_32x32: bool, quant_dim: int) -> torch.Tensor:
    if use_32x32:
        w32 = sm90.quantize_mxfp8_weight_32x32(w3d.cpu())
        return w32.dequantize(out_dtype=torch.float32).to(w3d.device)
    q, sf = _quantize_mxfp8_ref(w3d, quant_dim=quant_dim, pack_sf=True)
    res = _dequantize_mxfp8_ref(q, sf, quant_dim=quant_dim, out_dtype=torch.float32)
    assert isinstance(res, torch.Tensor)
    return res


def _moe_experts_k5_dual_fp32_ref(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    dy: torch.Tensor,
    gs: List[int],
    use_32x32: bool,
):
    """Exact B300 K5-dual reference (quantizing h_f32 and dg13_f32 directly from FP32)."""
    e = len(gs)
    total_m, d = x.shape
    h = w2.shape[1]
    w13_3d = w13.view(e, 2 * h, d)
    w2_3d = w2.view(e, d, h)

    w13_f = _qd_weight_ref(w13_3d, use_32x32, -1)
    w13_d = _qd_weight_ref(w13_3d, use_32x32, -2)
    w2_f = _qd_weight_ref(w2_3d, use_32x32, -1)
    w2_d = _qd_weight_ref(w2_3d, use_32x32, -2)

    y_out = torch.empty((total_m, d), dtype=torch.bfloat16)
    dx_out = torch.empty((total_m, d), dtype=torch.bfloat16)
    dw13_out = torch.zeros((e, 2 * h, d), dtype=torch.bfloat16)
    dw2_out = torch.zeros((e, d, h), dtype=torch.bfloat16)

    off = 0
    for idx, m_e in enumerate(gs):
        if m_e == 0:
            continue
        xe = x[off : off + m_e]
        dye = dy[off : off + m_e]
        xe_row = _qd_1x32_row_ref(xe)
        g13 = (xe_row @ w13_f[idx].t()).to(torch.bfloat16)
        gate_f = g13[:, 0::2].float()
        up_f = g13[:, 1::2].float()
        sig = torch.sigmoid(gate_f)
        silu = gate_f * sig
        h_f32 = silu * up_f
        h_row = _qd_1x32_row_ref(h_f32)
        y_out[off : off + m_e] = (h_row @ w2_f[idx].t()).to(torch.bfloat16)

        dye_row = _qd_1x32_row_ref(dye)
        dh = (dye_row @ w2_d[idx]).to(torch.bfloat16)
        dh_f = dh.float()
        dg = dh_f * up_f * (sig * (1.0 + gate_f * (1.0 - sig)))
        du = dh_f * silu
        dg13_f32 = torch.stack((dg, du), dim=-1).reshape(m_e, 2 * h)

        dg13_row = _qd_1x32_row_ref(dg13_f32)
        dx_out[off : off + m_e] = (dg13_row @ w13_d[idx]).to(torch.bfloat16)

        dw2_out[idx] = (_qd_1x32_col_ref(dye).t() @ _qd_1x32_col_ref(h_f32)).to(torch.bfloat16)
        dw13_out[idx] = (_qd_1x32_col_ref(dg13_f32).t() @ _qd_1x32_col_ref(xe)).to(torch.bfloat16)
        off += m_e

    return y_out, dx_out, dw13_out.reshape(e * 2 * h, d), dw2_out.reshape(e * d, h)


# =============================================================================
# 1. CPU-safe Gating, Opt-Out, allow_any_cuda, and WGMMA Hook Tests
# =============================================================================


def test_sm90_gating_opt_out_and_allow_any_cuda(monkeypatch):
    monkeypatch.delenv("XLLM_SM90_MXFP8", raising=False)
    monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)
    sm90._SM90_CAP_CACHE.clear()

    assert sm90.sm90_mxfp8_enabled() is True
    assert sm90.sm90_mxfp8_gemm_backend() == "bf16"

    # Mock Hopper SM90 (CC == 9.0)
    monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda device=None: (9, 0))
    if sm90.triton is not None:
        assert sm90.sm90_mxfp8_available() is True
        assert sm90.sm90_mxfp8_available(allow_any_cuda=True) is True
        assert mp_layers.mxfp8_fake_quant_linear_available() is True
        for off in ("0", "false", "no", "off"):
            monkeypatch.setenv("XLLM_SM90_MXFP8", off)
            assert sm90.sm90_mxfp8_enabled() is False
            assert sm90.sm90_mxfp8_available() is False
            assert sm90.sm90_mxfp8_available(allow_any_cuda=True) is False
            assert mp_layers.mxfp8_fake_quant_linear_available() is False
        monkeypatch.delenv("XLLM_SM90_MXFP8", raising=False)
        assert sm90.sm90_mxfp8_available() is True

    # Mock Blackwell (CC == 10.3): default sm90_mxfp8_available() is strictly SM90-only (False),
    # while explicit allow_any_cuda=True (flag-driven fake-quant) returns True!
    monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda device=None: (10, 3))
    assert sm90.sm90_mxfp8_available() is False
    if sm90.triton is not None:
        assert sm90.sm90_mxfp8_available(allow_any_cuda=True) is True
        assert mp_layers.mxfp8_fake_quant_linear_available() is True

    # Mock Ada (CC == 8.9): native fp8e4nv supported -> allow_any_cuda=True, quack (SM90+) gated off
    monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda device=None: (8, 9))
    assert sm90.sm90_mxfp8_available() is False
    if sm90.triton is not None:
        assert sm90.sm90_mxfp8_available(allow_any_cuda=True) is True
        assert mp_layers.mxfp8_fake_quant_linear_available() is True
    assert sm90._can_use_quack_sm90_bf16() is False

    # Mock Ampere SM80/SM86 and pre-Ampere SM70 -> unsupported (no native fp8e4nv conversion)
    for bad_cap in ((8, 0), (8, 6), (7, 0)):
        monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda device=None, c=bad_cap: c)
        assert sm90.sm90_mxfp8_available() is False
        assert sm90.sm90_mxfp8_available(allow_any_cuda=True) is False
        assert mp_layers.mxfp8_fake_quant_linear_available() is False
        assert sm90._can_use_quack_sm90_bf16() is False

    # WGMMA backend selector
    monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
    assert sm90.sm90_mxfp8_gemm_backend() == "wgmma"
    monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "bf16")
    assert sm90.sm90_mxfp8_gemm_backend() == "bf16"


def test_sm90_wgmma_hook_dispatch(monkeypatch):
    calls = []
    seen_devs = []

    def _fake_fwd(a_q, a_sf, w, cu, **kw):
        calls.append("fwd")
        if a_q.is_cuda:
            seen_devs.append(torch.cuda.current_device())
        return torch.full((a_q.shape[0], w.shape[1]), 3.0, dtype=kw["out_dtype"], device=a_q.device)

    def _fake_dg(dy_q, dy_sf, w, cu, **kw):
        calls.append("dgrad")
        if dy_q.is_cuda:
            seen_devs.append(torch.cuda.current_device())
        return torch.full((dy_q.shape[0], w.shape[2]), 4.0, dtype=kw["out_dtype"], device=dy_q.device)

    def _fake_wg(qa, a_sf, qb, b_sf, cu, **kw):
        calls.append("wgrad")
        if qa.is_cuda:
            seen_devs.append(torch.cuda.current_device())
        return torch.full((cu.numel() - 1, qa.shape[0], qb.shape[0]), 5.0, dtype=kw["out_dtype"], device=qa.device)

    monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
    old_hooks = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps = dict(sm90._WGMMA_BACKEND_CAPS)
    try:
        sm90.register_sm90_wgmma_backend(
            fwd=_fake_fwd,
            dgrad=_fake_dg,
            wgrad=_fake_wg,
            supports_capability=lambda cap: cap >= (9, 0),
        )
        # CPU operands must NOT dispatch native SM90 wgmma hooks and must fail capability check
        cu_cpu = torch.tensor([0, 32], dtype=torch.int32)
        aq_cpu = torch.zeros((32, 32), dtype=torch.uint8)
        asf_cpu = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
        w_cpu = torch.zeros((1, 32, 32), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="CUDA"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq_cpu, asf_cpu, w_cpu, cu_cpu)
        with pytest.raises(ValueError, match="CUDA"):
            sm90.sm90_mxfp8_grouped_gemm_dgrad(aq_cpu, asf_cpu, w_cpu, cu_cpu)
        with pytest.raises(ValueError, match="CUDA"):
            sm90.sm90_mxfp8_grouped_gemm_wgrad(aq_cpu, asf_cpu, aq_cpu, asf_cpu, cu_cpu)
        assert calls == []

        if torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) >= (9, 0):
            dev = torch.device("cuda:0")
            cu = cu_cpu.to(dev)
            aq = aq_cpu.to(dev)
            asf = asf_cpu.to(dev)
            w = w_cpu.to(dev)
            assert (sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w, cu) == 3.0).all()
            assert (sm90.sm90_mxfp8_grouped_gemm_dgrad(aq, asf, w, cu) == 4.0).all()
            assert (sm90.sm90_mxfp8_grouped_gemm_wgrad(aq, asf, aq, asf, cu) == 5.0).all()
            assert calls == ["fwd", "dgrad", "wgrad"]
            assert seen_devs == [0, 0, 0]
    finally:
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps)


# =============================================================================
# 2. CUDA Bit-Exact Quant-Dequant, Dequant, & Packed Quantizer Tests
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_quant_dequant_bit_exact_vs_packed_ref_cuda():
    dev = torch.device("cuda")
    torch.manual_seed(42)

    # Row-wise 1x32 including normal, zeros, subnormals (1e-35), 1000x outliers, NaN, +Inf, -Inf
    x = torch.randn((160, 256), device=dev, dtype=torch.bfloat16) * 2.5
    x[0, :32] = 0.0
    x[1, :32] = 1e-35
    x[2, 0] = 1000.0
    x[3, 5] = float("nan")
    x[4, 17] = float("inf")
    x[5, 31] = float("-inf")
    x[6, 64:96] = -0.0

    got_row = sm90.quant_dequant_1x32_row_bf16(x)
    q_ref, sc_ref = _to_mx_rceil_ref(x.cpu())
    ref_row = _dequantize_mxfp8_ref(q_ref, sc_ref, quant_dim=-1, out_dtype=torch.bfloat16).to(dev)
    _assert_bit_exact_bf16_with_nan(got_row, ref_row, "quant_dequant_1x32_row")

    # Col-wise 1x32 with non-32 M (M=137) and corners
    xc = torch.randn((137, 192), device=dev, dtype=torch.bfloat16) * 3.0
    xc[:32, 0] = 0.0
    xc[:32, 1] = 1e-35
    xc[0, 2] = 1000.0
    xc[3, 3] = float("nan")
    xc[135, 4] = float("inf")
    xc[136, 5] = float("-inf")

    got_col = sm90.quant_dequant_1x32_col_bf16(xc)
    m_pad = ((137 + 31) // 32) * 32
    xc_pad = torch.zeros((m_pad, 192), dtype=torch.bfloat16)
    xc_pad[:137] = xc.cpu()
    qc_ref, scc_ref = _to_mx_dim0_rceil_ref(xc_pad)
    ref_col = _dequantize_mxfp8_ref(qc_ref, scc_ref.t().contiguous(), quant_dim=-2, out_dtype=torch.bfloat16)[:137].to(dev)
    _assert_bit_exact_bf16_with_nan(got_col, ref_col, "quant_dequant_1x32_col_non32")

    # 32x32 tile-constant weight (3D) with corners
    w3 = torch.randn((4, 128, 192), device=dev, dtype=torch.bfloat16)
    w3[0, :32, :32] = 0.0
    w3[0, 32:64, :32] = 1e-35
    w3[1, 10, 10] = 1000.0
    w3[2, 5, 7] = float("nan")
    w3[3, 99, 100] = float("-inf")
    got_w3 = sm90.quant_dequant_32x32_bf16(w3)
    w32_ref = sm90.quantize_mxfp8_weight_32x32(w3.cpu())
    ref_w3 = w32_ref.dequantize(out_dtype=torch.bfloat16).to(dev)
    _assert_bit_exact_bf16_with_nan(got_w3, ref_w3, "quant_dequant_32x32_3d")

    # Per-expert isolated varlen_k with empty experts & non-32 sizes
    gs = [37, 0, 128, 1, 65, 0, 31, 96]
    cu = torch.tensor([0] + list(torch.tensor(gs).cumsum(0).tolist()), device=dev, dtype=torch.int32)
    xv = torch.randn((sum(gs), 160), device=dev, dtype=torch.bfloat16)
    xv[0, 0] = 1000.0  # expert 0 outlier must NOT bleed into expert 2
    xv[37, 0] = 0.0
    xv[37 + 128, 1] = float("inf")  # 1-row expert 3 Inf must NOT bleed into expert 4!
    got_vk = sm90.quant_dequant_varlen_k_bf16(xv, cu)
    q_vk_ref, sf_vk_ref = _quantize_varlen_k_operand_ref(xv.cpu(), cu.cpu(), sf_pad_byte=0xFF)
    parts_ref = _dequantize_mxfp8_ref(
        q_vk_ref, sf_vk_ref, quant_dim=-2, cu_seqlens=cu.cpu(), varlen_axis="k", out_dtype=torch.bfloat16
    )
    assert isinstance(parts_ref, list)
    ref_vk = torch.cat([p.t() for p in parts_ref], dim=0).to(dev)
    _assert_bit_exact_bf16_with_nan(got_vk, ref_vk, "quant_dequant_varlen_k")


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_dequant_and_packed_quant_kernels_bit_exact_canary_cuda():
    dev = torch.device("cuda")
    torch.manual_seed(77)

    gs = [37, 0, 128, 1, 65, 0, 31, 96]
    total_m = sum(gs)
    cu = torch.tensor([0] + list(torch.tensor(gs).cumsum(0).tolist()), device=dev, dtype=torch.int32)

    # Packed varlen_m quant + dequant with 0xFF canary padding
    x = torch.randn((total_m, 256), device=dev, dtype=torch.bfloat16)
    x[10, 5] = float("nan")
    x[38, 12] = float("inf")
    q_sm90, sf_sm90 = sm90.quantize_varlen_m_packed_sm90(x, cu, sf_pad_byte=0xFF)
    q_ref, sc_ref = _quantize_mxfp8_ref(x.cpu(), quant_dim=-1, pack_sf=False)
    sf_ref = _pack_varlen_m_from_flat_ref(sc_ref, cu.cpu(), 256, pad_byte=0xFF)
    assert torch.equal(q_sm90.cpu().view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(sf_sm90.cpu().view(torch.uint8), sf_ref.view(torch.uint8))

    deq_sm90 = sm90.dequant_varlen_m_bf16(q_sm90, sf_sm90, cu, out_dtype=torch.bfloat16)
    deq_ref = _dequantize_mxfp8_ref(
        q_ref, sf_ref, quant_dim=-1, cu_seqlens=cu.cpu(), varlen_axis="m", out_dtype=torch.bfloat16
    )
    assert isinstance(deq_ref, torch.Tensor)
    _assert_bit_exact_bf16_with_nan(deq_sm90, deq_ref.to(dev), "dequant_varlen_m_canary")

    # Packed varlen_k quant + dequant with 0xFF canary padding
    q_vk_sm90, sf_vk_sm90 = sm90.quantize_varlen_k_packed_sm90(x, cu, sf_pad_byte=0xFF)
    q_vk_ref, sf_vk_ref = _quantize_varlen_k_operand_ref(x.cpu(), cu.cpu(), sf_pad_byte=0xFF)
    assert q_vk_sm90.stride() == (1, 256)
    assert torch.equal(q_vk_sm90.cpu().t().contiguous().view(torch.uint8), q_vk_ref.t().contiguous().view(torch.uint8))
    assert torch.equal(sf_vk_sm90.cpu().view(torch.uint8), sf_vk_ref.view(torch.uint8))

    deq_vk_sm90 = sm90.dequant_varlen_k_bf16(q_vk_sm90, sf_vk_sm90, cu, out_dtype=torch.bfloat16)
    parts_ref = _dequantize_mxfp8_ref(
        q_vk_ref, sf_vk_ref, quant_dim=-2, cu_seqlens=cu.cpu(), varlen_axis="k", out_dtype=torch.bfloat16
    )
    assert isinstance(parts_ref, list)
    deq_vk_ref = torch.cat([p.t() for p in parts_ref], dim=0).to(dev)
    _assert_bit_exact_bf16_with_nan(deq_vk_sm90, deq_vk_ref, "dequant_varlen_k_canary")

    # Packed 3D dense weight dequant (quant_dim=-1 and quant_dim=-2) with 0xFF canary
    w = torch.randn((4, 160, 192), device=dev, dtype=torch.bfloat16)
    w32_cuda = sm90.quantize_mxfp8_weight_32x32(w, sf_pad_byte=0xFF)
    w32_ref = sm90.quantize_mxfp8_weight_32x32(w.cpu(), sf_pad_byte=0xFF)
    assert torch.equal(w32_cuda.qdata.cpu().view(torch.uint8), w32_ref.qdata.view(torch.uint8))
    assert torch.equal(w32_cuda.tile_scales.cpu().view(torch.uint8), w32_ref.tile_scales.view(torch.uint8))
    sf_fp = w32_ref.fprop_scale(sf_pad_byte=0xFF).to(dev)
    sf_dg = w32_ref.dgrad_scale(sf_pad_byte=0xFF).to(dev)
    q_w = w32_ref.qdata.to(dev)
    ref_w = w32_ref.dequantize(out_dtype=torch.bfloat16).to(dev)
    _assert_bit_exact_bf16_with_nan(sm90.dequant_dense_3d_bf16(q_w, sf_fp, quant_dim=-1), ref_w, "dequant_3d_dimm1")
    _assert_bit_exact_bf16_with_nan(sm90.dequant_dense_3d_bf16(q_w, sf_dg, quant_dim=-2), ref_w, "dequant_3d_dimm2")
    _assert_bit_exact_bf16_with_nan(
        sm90.dequant_weight_32x32_bf16(q_w, w32_ref.tile_scales.to(dev)), ref_w, "dequant_32x32_direct"
    )


# =============================================================================
# 3. Grouped GEMM, Dense Linear, MoE, MoVA, tanh-GELU MLP Parity vs Reference
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
@pytest.mark.parametrize("weight_mode", ["32x32", "1x32"])
@pytest.mark.parametrize("disable_quack", [False, True])
def test_sm90_grouped_gemm_parity_vs_ref_cuda(weight_mode, disable_quack, monkeypatch):
    if disable_quack:
        monkeypatch.setattr(sm90, "_QUACK_SM90_BF16_IMPORTABLE", False)
    dev = torch.device("cuda")
    torch.manual_seed(101)
    gs = [37, 0, 256, 1, 256, 0, 512, 538]
    cu = torch.tensor([0] + list(torch.tensor(gs).cumsum(0).tolist()), device=dev, dtype=torch.int32)
    e, total_m, k, n = len(gs), sum(gs), 512, 384

    a = torch.randn((total_m, k), device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn((e, n, k), device=dev, dtype=torch.bfloat16) * 0.25
    dy = torch.randn((total_m, n), device=dev, dtype=torch.bfloat16) * 0.5
    init_buf = torch.randn((e, n, k), device=dev, dtype=torch.bfloat16)

    aq, asf = sm90.quantize_varlen_m_packed_sm90(a, cu, sf_pad_byte=0xFF)
    dyq, dysf = sm90.quantize_varlen_m_packed_sm90(dy, cu, sf_pad_byte=0xFF)

    if weight_mode == "32x32":
        w_op = sm90.quantize_mxfp8_weight_32x32(w, sf_pad_byte=0xFF)
        wq_ref = w_op.qdata.cpu()
        wf_sf_ref = w_op.fprop_scale(sf_pad_byte=0xFF).cpu()
        wd_sf_ref = w_op.dgrad_scale(sf_pad_byte=0xFF).cpu()
        b_dg_dim = -2
        w_dg_q_ref = wq_ref
    else:
        w_op = w
        wq_ref, wf_sf_ref = _quantize_mxfp8_ref(w.cpu(), quant_dim=-1, pack_sf=True, sf_pad_byte=0xFF)
        w_dg_q_ref, wd_sf_ref = _quantize_mxfp8_ref(w.cpu(), quant_dim=-2, pack_sf=True, sf_pad_byte=0xFF)
        b_dg_dim = -2

    out_fwd = sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w_op, cu, out_dtype=torch.bfloat16, sf_pad_byte=0xFF)
    ref_fwd = _varlen_m_dequant_gemm_ref(
        aq.cpu(), asf.cpu(), wq_ref, wf_sf_ref, cu.cpu(), b_quant_dim=-1, out_dtype=torch.bfloat16
    ).to(dev)
    _, rel, cos = _parity_metrics(out_fwd, ref_fwd)
    assert cos > 0.99999 and rel < 0.015, f"fwd {weight_mode} no_quack={disable_quack}: rel={rel}, cos={cos}"

    out_dg = sm90.sm90_mxfp8_grouped_gemm_dgrad(dyq, dysf, w_op, cu, out_dtype=torch.bfloat16, sf_pad_byte=0xFF)
    ref_dg = _varlen_m_dequant_gemm_ref(
        dyq.cpu(), dysf.cpu(), w_dg_q_ref, wd_sf_ref, cu.cpu(), b_quant_dim=b_dg_dim, out_dtype=torch.bfloat16
    ).to(dev)
    _, rel, cos = _parity_metrics(out_dg, ref_dg)
    assert cos > 0.99999 and rel < 0.015, f"dgrad {weight_mode} no_quack={disable_quack}: rel={rel}, cos={cos}"

    # wgrad add_to_output=False (poisoned buffer must zero empty groups!)
    poisoned = torch.full((e, n, k), float("nan"), device=dev, dtype=torch.bfloat16)
    out_wg = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(dy, a, cu, out_dtype=torch.bfloat16, out=poisoned, add_to_output=False)
    q_dy_ref, sf_dy_ref = _quantize_varlen_k_operand_ref(dy.cpu(), cu.cpu())
    q_a_ref, sf_a_ref = _quantize_varlen_k_operand_ref(a.cpu(), cu.cpu())
    ref_wg = _varlen_k_dequant_gemm_ref(
        q_dy_ref, sf_dy_ref, q_a_ref, sf_a_ref, cu.cpu(), out_dtype=torch.bfloat16
    ).to(dev)
    for idx, cnt in enumerate(gs):
        if cnt == 0:
            assert (out_wg[idx].view(torch.uint16) == 0).all(), f"empty group {idx} not exact +0.0"
    _, rel, cos = _parity_metrics(out_wg, ref_wg)
    assert cos > 0.99999 and rel < 0.015, f"wgrad {weight_mode} no_quack={disable_quack}: rel={rel}, cos={cos}"

    # wgrad add_to_output=True (empty groups MUST stay untouched!)
    out_add = init_buf.clone()
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(dy, a, cu, out_dtype=torch.bfloat16, out=out_add, add_to_output=True)
    ref_add = _varlen_k_dequant_gemm_ref(
        q_dy_ref, sf_dy_ref, q_a_ref, sf_a_ref, cu.cpu(), out_dtype=torch.bfloat16, out=init_buf.cpu().clone(), add_to_output=True
    ).to(dev)
    for idx, cnt in enumerate(gs):
        if cnt == 0:
            assert torch.equal(out_add[idx], init_buf[idx]), f"empty group {idx} modified under add_to_output=True"
    _, rel, cos = _parity_metrics(out_add, ref_add)
    assert cos > 0.99999 and rel < 0.015, f"wgrad add {weight_mode} no_quack={disable_quack}: rel={rel}, cos={cos}"


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
@pytest.mark.parametrize("use_32x32", [True, False])
@pytest.mark.parametrize("shape", [(256, 512, 512), (421, 512, 1536), (128, 1536, 512)])
def test_dense_linear_cache_and_parity_cuda(use_32x32, shape):
    dev = torch.device("cuda")
    torch.manual_seed(202)
    m, k, n = shape
    x0 = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.25
    dy = torch.randn((m, n), device=dev, dtype=torch.bfloat16) * 0.5

    # Cached vs uncached must be bit-identical
    x1, w1 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y1 = sm90.sm90_mxfp8_linear_fn(x1, w1, use_32x32_weights=use_32x32, cache_mxfp8_weights=True)
    y1.backward(dy)

    x2, w2 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y2 = sm90.sm90_mxfp8_linear_fn(x2, w2, use_32x32_weights=use_32x32, cache_mxfp8_weights=False)
    y2.backward(dy)

    assert torch.equal(y1, y2)
    assert torch.equal(x1.grad, x2.grad)
    assert torch.equal(w1.grad, w2.grad)

    # Compare vs pure-PyTorch reference
    x_row = _qd_1x32_row_ref(x0.cpu())
    dy_row = _qd_1x32_row_ref(dy.cpu())
    w_fwd = _qd_weight_ref(w0.cpu().unsqueeze(0), use_32x32, -1).squeeze(0)
    w_dg = _qd_weight_ref(w0.cpu().unsqueeze(0), use_32x32, -2).squeeze(0)
    y_ref = (x_row @ w_fwd.t()).to(torch.bfloat16).to(dev)
    dx_ref = (dy_row @ w_dg).to(torch.bfloat16).to(dev)
    dw_ref = (_qd_1x32_col_ref(dy.cpu()).t() @ _qd_1x32_col_ref(x0.cpu())).to(torch.bfloat16).to(dev)

    for lbl, g, r in (("y", y1, y_ref), ("dx", x1.grad, dx_ref), ("dw", w1.grad, dw_ref)):
        _, rel, cos = _parity_metrics(g, r)
        assert cos > 0.99999 and rel < 0.015, f"32x32={use_32x32} {shape} {lbl}: rel={rel}, cos={cos}"


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
@pytest.mark.parametrize("use_32x32", [True, False])
@pytest.mark.parametrize("interleaved", [True, False])
def test_moe_experts_interleaved_and_separate_cuda(use_32x32, interleaved):
    dev = torch.device("cuda")
    torch.manual_seed(303)
    gs = [64, 0, 129, 31, 0, 96]
    e, d, h = len(gs), 256, 128
    total_m = sum(gs)

    x0 = torch.randn((total_m, d), device=dev, dtype=torch.bfloat16) * 0.5
    w1_0 = torch.randn((e * h, d), device=dev, dtype=torch.bfloat16) * 0.25
    w3_0 = torch.randn((e * h, d), device=dev, dtype=torch.bfloat16) * 0.25
    w13_0 = torch.stack((w1_0, w3_0), dim=1).reshape(e * 2 * h, d).contiguous()
    w2_0 = torch.randn((e * d, h), device=dev, dtype=torch.bfloat16) * 0.25
    dy = torch.randn((total_m, d), device=dev, dtype=torch.bfloat16) * 0.5

    x = x0.clone().requires_grad_(True)
    w2 = w2_0.clone().requires_grad_(True)
    if interleaved:
        w13 = w13_0.clone().requires_grad_(True)
        y = sm90.sm90_mxfp8_grouped_experts_fn(x, gs, e, w2, w13=w13, use_32x32_weights=use_32x32, cache_mxfp8_weights=True)
        y.backward(dy)
        dw13_got = w13.grad
    else:
        w1 = w1_0.clone().requires_grad_(True)
        w3 = w3_0.clone().requires_grad_(True)
        y = sm90.sm90_mxfp8_grouped_experts_fn(x, gs, e, w2, w1=w1, w3=w3, use_32x32_weights=use_32x32, cache_mxfp8_weights=True)
        y.backward(dy)
        dw13_got = torch.stack((w1.grad, w3.grad), dim=1).reshape(e * 2 * h, d)

        # Assert separate (w1, w3) matches interleaved w13 bit-for-bit
        xi = x0.clone().requires_grad_(True)
        w13i = w13_0.clone().requires_grad_(True)
        w2i = w2_0.clone().requires_grad_(True)
        yi = sm90.sm90_mxfp8_grouped_experts_fn(xi, gs, e, w2i, w13=w13i, use_32x32_weights=use_32x32, cache_mxfp8_weights=True)
        yi.backward(dy)
        assert torch.equal(y, yi)
        assert torch.equal(x.grad, xi.grad)
        assert torch.equal(dw13_got, w13i.grad)
        assert torch.equal(w2.grad, w2i.grad)

    # Exact parity against B300 K5-dual FP32-direct reference
    y_k5, dx_k5, dw13_k5, dw2_k5 = _moe_experts_k5_dual_fp32_ref(
        x0.cpu(), w13_0.cpu(), w2_0.cpu(), dy.cpu(), gs, use_32x32
    )
    for lbl, g, r in (
        ("y", y, y_k5.to(dev)),
        ("dx", x.grad, dx_k5.to(dev)),
        ("dw13", dw13_got, dw13_k5.to(dev)),
        ("dw2", w2.grad, dw2_k5.to(dev)),
    ):
        _, rel, cos = _parity_metrics(g, r)
        assert cos > 0.99999 and rel < 0.015, f"moe K5-ref 32x32={use_32x32} inter={interleaved} {lbl}: rel={rel}, cos={cos}"


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
@pytest.mark.parametrize("use_32x32", [True, False])
def test_mova_grouped_and_tanh_gelu_mlp_and_edge_cases_cuda(use_32x32):
    dev = torch.device("cuda")
    torch.manual_seed(404)

    # MoVA E=16 grouped linear
    gs = [64, 0, 33, 95, 0, 128, 17, 47, 64, 0, 32, 80, 15, 65, 96, 32]
    e, d, v = len(gs), 512, 128
    x0 = torch.randn((sum(gs), d), device=dev, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn((e, v, d), device=dev, dtype=torch.bfloat16) * 0.25
    dy = torch.randn((sum(gs), v), device=dev, dtype=torch.bfloat16) * 0.5

    x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y = sm90.sm90_mxfp8_grouped_linear_fn(x, w, gs, use_32x32_weights=use_32x32, cache_mxfp8_weights=True)
    y.backward(dy)

    # Exact pure-PyTorch grouped reference
    w_fwd = _qd_weight_ref(w0.cpu(), use_32x32, -1)
    w_dg = _qd_weight_ref(w0.cpu(), use_32x32, -2)
    y_ref = torch.empty((sum(gs), v), dtype=torch.bfloat16)
    dx_ref = torch.empty((sum(gs), d), dtype=torch.bfloat16)
    dw_ref = torch.zeros((e, v, d), dtype=torch.bfloat16)
    off = 0
    for idx, m_e in enumerate(gs):
        if m_e == 0:
            continue
        xe, dye = x0.cpu()[off : off + m_e], dy.cpu()[off : off + m_e]
        y_ref[off : off + m_e] = (_qd_1x32_row_ref(xe) @ w_fwd[idx].t()).to(torch.bfloat16)
        dx_ref[off : off + m_e] = (_qd_1x32_row_ref(dye) @ w_dg[idx]).to(torch.bfloat16)
        dw_ref[idx] = (_qd_1x32_col_ref(dye).t() @ _qd_1x32_col_ref(xe)).to(torch.bfloat16)
        off += m_e
    for lbl, g, r in (("y", y, y_ref.to(dev)), ("dx", x.grad, dx_ref.to(dev)), ("dw", w.grad, dw_ref.to(dev))):
        _, rel, cos = _parity_metrics(g, r)
        assert cos > 0.99999 and rel < 0.015, f"mova 32x32={use_32x32} {lbl}: rel={rel}, cos={cos}"

    # tanh-GELU MLP (train + no_grad)
    vx0 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16) * 0.5
    vw0 = torch.randn((512, 256), device=dev, dtype=torch.bfloat16) * 0.25
    vw1 = torch.randn((256, 512), device=dev, dtype=torch.bfloat16) * 0.25
    vdy = torch.randn((256, 256), device=dev, dtype=torch.bfloat16) * 0.5
    vx, w0p, w1p = vx0.clone().requires_grad_(True), vw0.clone().requires_grad_(True), vw1.clone().requires_grad_(True)
    vy = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(vx, w0p, w1p, cache_mxfp8_weights=True)
    vy.backward(vdy)
    with torch.no_grad():
        vy_ng = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(vx0, vw0, vw1)
    assert torch.equal(vy.detach(), vy_ng)

    # Edge cases: NaN / +Inf / -Inf / 0 / 1e-35 / 1000x spike
    ex = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
    ex[0, :] = 0.0
    ex[1, :] = 1e-35
    ex[2, 0] = 1000.0
    ex[3, 1] = float("nan")
    ex[4, 2] = float("inf")
    ex[5, 3] = float("-inf")
    ew = torch.randn((64, 128), device=dev, dtype=torch.bfloat16) * 0.25
    ey = sm90.sm90_mxfp8_linear_fn(ex, ew, use_32x32_weights=use_32x32)
    assert (ey[0] == 0.0).all()
    assert torch.isnan(ey[3]).all()
    assert torch.isnan(ey[4]).all()
    assert torch.isnan(ey[5]).all()
    assert not torch.isinf(ey).any()
    assert torch.isfinite(ey[1]).all() and torch.isfinite(ey[2]).all() and torch.isfinite(ey[6:]).all()


# =============================================================================
# 4. Optional Live B300 Silicon Golden Fixture Verification (B300_GOLDEN_PATH)
# =============================================================================


def _golden_path() -> Optional[Path]:
    raw = os.environ.get("B300_GOLDEN_PATH", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_file() else None


@pytest.mark.skipif(
    not (_is_supported_cuda_gpu() and _golden_path() is not None),
    reason="requires CUDA CC >= 8 GPU and B300_GOLDEN_PATH pointing to b300_golden.pt",
)
def test_b300_golden_silicon_parity_cuda():
    golden = _golden_path()
    assert golden is not None
    dev = torch.device("cuda")
    g = torch.load(str(golden), map_location="cpu", weights_only=False)

    # 1. dense_linear (all 5 shapes: packed byte-exactness + fwd/dgrad/wgrad parity)
    for name, item in g["dense_linear"].items():
        x = item["x"].to(dev).requires_grad_(True)
        w = item["w"].to(dev).requires_grad_(True)
        dy = item["dy"].to(dev)
        cu = torch.tensor([0, x.shape[0]], device=dev, dtype=torch.int32)
        xq, xsf = sm90.quantize_varlen_m_packed_sm90(item["x"].to(dev), cu)
        w32 = sm90.quantize_mxfp8_weight_32x32(item["w"].to(dev))
        assert torch.equal(xq.cpu().view(torch.uint8), item["x_q"]["u8"]), f"dense[{name}] x_q byte diff vs B300"
        assert torch.equal(xsf.squeeze(0).cpu().view(torch.uint8), item["x_sf"]["u8"]), f"dense[{name}] x_sf byte diff vs B300"
        assert torch.equal(w32.qdata.cpu().view(torch.uint8), item["w32_q"]["u8"]), f"dense[{name}] w32_q byte diff vs B300"
        assert torch.equal(w32.fprop_scale().cpu().view(torch.uint8), item["w32_fprop_sf"]["u8"]), f"dense[{name}] w32_fprop_sf byte diff vs B300"
        assert torch.equal(w32.dgrad_scale().cpu().view(torch.uint8), item["w32_dgrad_sf"]["u8"]), f"dense[{name}] w32_dgrad_sf byte diff vs B300"
        y = sm90.sm90_mxfp8_linear_fn(x, w, use_32x32_weights=True, cache_mxfp8_weights=True)
        y.backward(dy)
        for lbl, got, ref in (
            ("y", y, item["y"].to(dev)),
            ("dx", x.grad, item["dx"].to(dev)),
            ("dw", w.grad, item["dw"].to(dev)),
        ):
            max_abs, max_rel, cos = _parity_metrics(got, ref)
            assert cos > 0.9999 and max_rel < 0.02, f"dense[{name}].{lbl}: max_abs={max_abs} rel={max_rel} cos={cos}"

    # 2. grouped_gemm (32x32 & 1x32)
    for mode in ("32x32", "1x32"):
        item = g["grouped_gemm"][mode]
        cu = item["cu"].to(dev)
        a_hp = item["a_hp"].to(dev)
        w_hp = item["w_hp"].to(dev)
        dy_hp = item["dy_hp"].to(dev)
        init_buf = item["init_buf"].to(dev)
        aq, asf = sm90.quantize_varlen_m_packed_sm90(a_hp, cu)
        dyq, dysf = sm90.quantize_varlen_m_packed_sm90(dy_hp, cu)
        w_op = sm90.quantize_mxfp8_weight_32x32(w_hp) if mode == "32x32" else w_hp
        out_fwd = sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w_op, cu, out_dtype=torch.bfloat16)
        out_dg = sm90.sm90_mxfp8_grouped_gemm_dgrad(dyq, dysf, w_op, cu, out_dtype=torch.bfloat16)
        out_wg = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(dy_hp, a_hp, cu, out_dtype=torch.bfloat16)
        out_wg_add = init_buf.clone()
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(dy_hp, a_hp, cu, out_dtype=torch.bfloat16, out=out_wg_add, add_to_output=True)
        for lbl, got, ref in (
            ("out_fwd", out_fwd, item["out_fwd"].to(dev)),
            ("out_dg", out_dg, item["out_dg"].to(dev)),
            ("out_wg", out_wg, item["out_wg"].to(dev)),
            ("out_wg_add", out_wg_add, item["out_wg_add"].to(dev)),
        ):
            max_abs, max_rel, cos = _parity_metrics(got, ref)
            assert cos > 0.9999 and max_rel < 0.02, f"grouped[{mode}].{lbl}: max_abs={max_abs} rel={max_rel} cos={cos}"

    # 3. moe_experts (32x32 & 1x32)
    for mode in ("32x32", "1x32"):
        item = g["moe_experts"][mode]
        gs = item["group_sizes"]
        x = item["x"].to(dev).requires_grad_(True)
        w13 = item["w13"].to(dev).requires_grad_(True)
        w2 = item["w2"].to(dev).requires_grad_(True)
        dy = item["dy"].to(dev)
        y = sm90.sm90_mxfp8_grouped_experts_fn(x, gs, len(gs), w2, w13=w13, use_32x32_weights=(mode == "32x32"))
        y.backward(dy)
        for lbl, got, ref in (
            ("y", y, item["y"].to(dev)),
            ("dx", x.grad, item["dx"].to(dev)),
            ("dw13", w13.grad, item["dw13"].to(dev)),
            ("dw2", w2.grad, item["dw2"].to(dev)),
        ):
            max_abs, max_rel, cos = _parity_metrics(got, ref)
            assert cos > 0.9999 and max_rel < 0.025, f"moe[{mode}].{lbl}: max_abs={max_abs} rel={max_rel} cos={cos}"

    # 4. mova_grouped
    mv_g = g["mova_grouped"]
    mx = mv_g["x"].to(dev).requires_grad_(True)
    mw = mv_g["w"].to(dev).requires_grad_(True)
    my = sm90.sm90_mxfp8_grouped_linear_fn(mx, mw, mv_g["group_sizes"], use_32x32_weights=True)
    my.backward(mv_g["dy"].to(dev))
    for lbl, got, ref in (
        ("y", my, mv_g["y"].to(dev)),
        ("dx", mx.grad, mv_g["dx"].to(dev)),
        ("dw", mw.grad, mv_g["dw"].to(dev)),
    ):
        max_abs, max_rel, cos = _parity_metrics(got, ref)
        assert cos > 0.9999 and max_rel < 0.02, f"mova.{lbl}: max_abs={max_abs} rel={max_rel} cos={cos}"

    # 5. vision_mlp (2-layer tanh-GELU MLP)
    vg = g["vision_mlp"]
    vx = vg["x"].to(dev).requires_grad_(True)
    vw0 = vg["w0"].to(dev).requires_grad_(True)
    vw1 = vg["w1"].to(dev).requires_grad_(True)
    vy = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(vx, vw0, vw1)
    vy.backward(vg["dy"].to(dev))
    # Cross-check against B300 golden fixture (captured with BF16 post/dpre intermediates in
    # mxfp8_vision.py; FP32-direct bwd quant avoids double-rounding flips on E4M3 midpoints /
    # power-of-2 scale thresholds, so dx/dw0 allow max_rel < 0.05 vs legacy BF16 fixture while
    # maintaining strict cos > 0.9999, and we additionally assert cos > 0.99999 & rel < 0.02 vs FP32 ref).
    for lbl, got, ref, rel_lim in (
        ("y", vy, vg["y"].to(dev), 0.02),
        ("dx", vx.grad, vg["dx"].to(dev), 0.05),
        ("dw0", vw0.grad, vg["dw0"].to(dev), 0.05),
        ("dw1", vw1.grad, vg["dw1"].to(dev), 0.02),
    ):
        max_abs, max_rel, cos = _parity_metrics(got, ref)
        assert cos > 0.9999 and max_rel < rel_lim, f"vision_mlp.{lbl}: max_abs={max_abs} rel={max_rel} cos={cos}"
    # Exact FP32-direct reference parity on the same vision_mlp fixture tensors
    w0_q = _qd_weight_ref(vg["w0"].unsqueeze(0), True, -1).squeeze(0)
    w1_q = _qd_weight_ref(vg["w1"].unsqueeze(0), True, -1).squeeze(0)
    pre_ref = (_qd_1x32_row_ref(vg["x"]) @ w0_q.t()).to(torch.bfloat16)
    pre_f = pre_ref.float().detach().requires_grad_(True)
    post_f = F.gelu(pre_f, approximate="tanh")
    y_ref_v = (_qd_1x32_row_ref(post_f.detach()) @ w1_q.t()).to(torch.bfloat16)
    dpost_ref = (_qd_1x32_row_ref(vg["dy"]) @ w1_q).to(torch.bfloat16)
    post_f.backward(dpost_ref.float())
    dpre_f = pre_f.grad.detach()
    dx_ref_v = (_qd_1x32_row_ref(dpre_f) @ w0_q).to(torch.bfloat16)
    dw1_ref_v = (_qd_1x32_col_ref(vg["dy"]).t() @ _qd_1x32_col_ref(post_f.detach())).to(torch.bfloat16)
    dw0_ref_v = (_qd_1x32_col_ref(dpre_f).t() @ _qd_1x32_col_ref(vg["x"])).to(torch.bfloat16)
    for lbl, got, ref in (
        ("y", vy, y_ref_v.to(dev)),
        ("dx", vx.grad, dx_ref_v.to(dev)),
        ("dw0", vw0.grad, dw0_ref_v.to(dev)),
        ("dw1", vw1.grad, dw1_ref_v.to(dev)),
    ):
        max_abs, max_rel, cos = _parity_metrics(got, ref)
        assert cos > 0.99999 and max_rel < 0.02, f"vision_mlp_fp32ref.{lbl}: max_abs={max_abs} rel={max_rel} cos={cos}"

    # 6. edge_cases
    ec = g["edge_cases"]
    ey = sm90.sm90_mxfp8_linear_fn(ec["x"].to(dev), ec["w"].to(dev), use_32x32_weights=True)
    ey_ref = ec["y"].to(dev)
    assert torch.equal(torch.isnan(ey), torch.isnan(ey_ref)), "edge_cases NaN mask mismatch vs B300"
    assert not torch.isinf(ey).any(), "edge_cases Inf laundering detected"
    fin = ~torch.isnan(ey_ref)
    _, rel, cos = _parity_metrics(ey[fin], ey_ref[fin])
    assert cos > 0.9999 and rel < 0.02, f"edge_cases finite: rel={rel}, cos={cos}"

    # 7. mini_train_10step (Attn projs MXFP8 + wo BF16 + Dense SwiGLU FFN MXFP8 + MoE MXFP8, AdamW 10 steps)
    mt = g["mini_train_10step"]
    ps = {k: torch.nn.Parameter(v.to(dev).clone()) for k, v in mt["init_sd"].items()}
    opt = torch.optim.AdamW(list(ps.values()), lr=1e-3, weight_decay=0.01)
    losses = []
    gnorms = []
    for s in mt["steps_data"]:
        opt.zero_grad()
        sx = s["x"].to(dev)
        tgt = s["tgt"].to(dev)
        gs_s = s["gs"]
        q = sm90.sm90_mxfp8_linear_fn(sx, ps["wq"], use_32x32_weights=True)
        k = sm90.sm90_mxfp8_linear_fn(sx, ps["wk"], use_32x32_weights=True)
        v = sm90.sm90_mxfp8_linear_fn(sx, ps["wv"], use_32x32_weights=True)
        h = sx + F.linear(F.silu(q) * k + v, ps["wo"])
        h = h + sm90.sm90_mxfp8_linear_fn(
            F.silu(sm90.sm90_mxfp8_linear_fn(h, ps["fc1"], use_32x32_weights=True))
            * sm90.sm90_mxfp8_linear_fn(h, ps["fc3"], use_32x32_weights=True),
            ps["fc2"],
            use_32x32_weights=True,
        )
        out = h + sm90.sm90_mxfp8_grouped_experts_fn(h, gs_s, 8, ps["w2"], w13=ps["w13"], use_32x32_weights=True)
        loss = F.mse_loss(out.float(), tgt.float())
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(list(ps.values()), 1.0).item()
        losses.append(float(loss.item()))
        gnorms.append(float(gn))
        opt.step()
    max_loss_diff = max(abs(a - b) for a, b in zip(losses, mt["losses"]))
    max_gnorm_diff = max(abs(a - b) for a, b in zip(gnorms, mt["gnorms"]))
    assert max_loss_diff < 1e-4, f"mini_train_10step max_loss_diff={max_loss_diff}"
    assert max_gnorm_diff < 1e-3, f"mini_train_10step max_gnorm_diff={max_gnorm_diff}"
    for k, ref_w in mt["final_sd"].items():
        _, rel, cos = _parity_metrics(ps[k].detach(), ref_w.to(dev))
        assert cos > 0.9999, f"mini_train_10step final_sd[{k}]: rel={rel}, cos={cos}"
