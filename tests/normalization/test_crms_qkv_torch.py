import math
import pytest
import torch

from xllm.config import ModelConf
from xllm.distributed import initialize_model_parallel, model_parallel_is_initialized
from xllm.modules import RotaryEmbedding
from xllm.modules.crms_qkv_torch import crms_and_qkv_tanh
from xllm.modules.gated_chunk_attention import GatedChunkAttention
from xllm.modules.moving_average_gated_attention import MovingAverageGatedAttention


def _ref_fp64(x, bos_mask, prev_count, prev_mean, prev_e_ema, gamma, beta, G, pad_mask, beta1, beta2_slow, c_scale, eps):
    B, L, D = x.shape
    Dg = D // G
    x64 = x.detach().double().requires_grad_(True)
    pm64 = prev_mean.detach().double().requires_grad_(True)
    g64 = gamma.detach().double().requires_grad_(True)
    b64 = beta.detach().double().requires_grad_(True)

    xv = x64.view(B, L, G, Dg)
    y_out = torch.zeros_like(xv)
    e_db = torch.zeros((B, L, G), device=x.device, dtype=torch.float64)
    for bi in range(B):
        c = prev_count[bi].double().clone()
        m = pm64[bi].clone()
        for ti in range(L):
            if pad_mask is not None and pad_mask[bi, ti]:
                continue
            if bos_mask is not None and bos_mask[bi, ti]:
                c = torch.zeros_like(c)
                m = torch.zeros_like(m)
            c = c + 1.0
            m = beta1 * m + (1.0 - beta1) * xv[bi, ti].mean(dim=-1)
            mu_c = m / (1.0 - (beta1 ** c))
            xc = xv[bi, ti] - mu_c.unsqueeze(-1)
            ms = (xc * xc).mean(dim=-1, keepdim=True)
            rstd = torch.rsqrt(ms + eps)
            y_out[bi, ti] = xc * rstd * g64.view(G, Dg) + b64.view(G, Dg)
            e_db[bi, ti] = 0.5 * torch.log(ms.squeeze(-1) + eps)

    if c_scale == 0.0:
        return y_out.view(B, L, D), None, x64, g64, b64, pm64

    g_out = torch.ones((B, L, G, 1), device=x.device, dtype=torch.float64)
    for bi in range(B):
        zc = prev_count[bi].double().clone()
        zm = prev_e_ema[bi].double().clone()
        for ti in range(L):
            if pad_mask is not None and pad_mask[bi, ti]:
                continue
            if bos_mask is not None and bos_mask[bi, ti]:
                zc = torch.zeros_like(zc)
                zm = torch.zeros_like(zm)
            zc = zc + 1.0
            zm = beta2_slow * zm + (1.0 - beta2_slow) * e_db[bi, ti]
            u_c = zm / (1.0 - (beta2_slow ** zc))
            delta = (e_db[bi, ti] - u_c).clamp(-10.0, 10.0)
            g_out[bi, ti, :, 0] = torch.exp(c_scale * torch.tanh(delta))

    return y_out.view(B, L, D), g_out.detach(), x64, g64, b64, pm64


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("c_scale", [0.0, math.log(2.0)])
def test_crms_qkv_parity_l_eq_g(dtype, use_compile, c_scale):
    device = torch.device("cuda")
    torch.manual_seed(123)
    B, L, D, G = 2, 16, 256, 16  # L == G edge case
    x = torch.randn(B, L, D, device=device, dtype=dtype, requires_grad=True)
    bos = torch.zeros(B, L, device=device, dtype=torch.bool)
    bos[:, 0] = True
    bos[0, 8] = True
    pad = torch.zeros(B, L, device=device, dtype=torch.bool)
    pad[0, :2] = True
    pc = torch.tensor([5, 0], device=device, dtype=torch.int64)
    pm = (torch.randn(B, G, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
    pe = torch.randn(B, G, device=device, dtype=torch.float32) * 0.1
    gamma = (torch.randn(D, device=device, dtype=dtype) * 0.2 + 1.0).requires_grad_(True)
    beta = (torch.randn(D, device=device, dtype=dtype) * 0.1).requires_grad_(True)
    dy = torch.randn(B, L, D, device=device, dtype=dtype)

    y, _, _, _, gq = crms_and_qkv_tanh(
        x, bos, pc, pm, pe, gamma, beta, G, pad,
        beta1=0.99, beta2_slow=0.999, c_scale=c_scale, eps=1e-5, use_compile=use_compile,
    )
    (y * dy).sum().backward()

    y64, g64_qkv, x64, g64, b64, pm64 = _ref_fp64(
        x, bos, pc, pm, pe, gamma, beta, G, pad, 0.99, 0.999, c_scale, 1e-5
    )
    (y64 * dy.double()).sum().backward()

    tol = 1e-1 if dtype == torch.bfloat16 else 5e-4
    assert (y.double() - y64).abs().max().item() < tol
    if c_scale == 0.0:
        assert gq is None
    else:
        assert (gq.double() - g64_qkv).abs().max().item() < tol
    assert (x.grad.double() - x64.grad).abs().max().item() < tol
    assert (gamma.grad.double() - g64.grad).abs().max().item() < tol
    assert (beta.grad.double() - b64.grad).abs().max().item() < tol
    assert (pm.grad.double() - pm64.grad).abs().max().item() < tol


@pytest.mark.parametrize("use_compile", [False, True])
def test_crms_qkv_causality(use_compile):
    device = torch.device("cuda")
    torch.manual_seed(7)
    B, L, D, G = 1, 128, 256, 8
    x0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16)
    x1 = x0.clone()
    x1[:, 41:, :] += 100.0
    bos = torch.zeros(B, L, device=device, dtype=torch.bool)
    pc = torch.zeros(B, device=device, dtype=torch.int64)
    pm = torch.zeros(B, G, device=device, dtype=torch.float32)
    pv = torch.zeros(B, G, device=device, dtype=torch.float32)
    gamma = torch.ones(D, device=device, dtype=torch.bfloat16)
    beta = torch.zeros(D, device=device, dtype=torch.bfloat16)

    y0, _, _, _, g0 = crms_and_qkv_tanh(x0, bos, pc, pm, pv, gamma, beta, G, c_scale=math.log(2.0), use_compile=use_compile)
    y1, _, _, _, g1 = crms_and_qkv_tanh(x1, bos, pc, pm, pv, gamma, beta, G, c_scale=math.log(2.0), use_compile=use_compile)
    assert (y1[:, :41] - y0[:, :41]).abs().max().item() == 0.0
    assert (g1[:, :41] - g0[:, :41]).abs().max().item() == 0.0


def test_crms_qkv_streaming_cache_parity():
    device = torch.device("cuda")
    torch.manual_seed(99)
    B, L, D, G = 2, 32, 256, 8
    x = torch.randn(B, L, D, device=device, dtype=torch.float32)
    bos = torch.zeros(B, L, device=device, dtype=torch.bool)
    bos[:, 0] = True
    bos[0, 20] = True  # segment reset inside streamed tail
    pc0 = torch.zeros(B, device=device, dtype=torch.int64)
    pm0 = torch.zeros(B, G, device=device, dtype=torch.float32)
    pv0 = torch.zeros(B, G, device=device, dtype=torch.float32)
    gamma = torch.randn(D, device=device, dtype=torch.float32) * 0.2 + 1.0
    beta = torch.randn(D, device=device, dtype=torch.float32) * 0.1

    y_full, c_full, m_full, v_full, g_full = crms_and_qkv_tanh(
        x, bos, pc0, pm0, pv0, gamma, beta, G, beta1=0.99, beta2_slow=0.999, c_scale=math.log(2.0), use_compile=False
    )

    # 16 + 16 chunked streaming
    y1, c1, m1, v1, g1 = crms_and_qkv_tanh(
        x[:, :16], bos[:, :16], pc0, pm0, pv0, gamma, beta, G, beta1=0.99, beta2_slow=0.999, c_scale=math.log(2.0), use_compile=False
    )
    y2, c2, m2, v2, g2 = crms_and_qkv_tanh(
        x[:, 16:], bos[:, 16:], c1, m1, v1, gamma, beta, G, beta1=0.99, beta2_slow=0.999, c_scale=math.log(2.0), use_compile=False
    )
    assert (torch.cat([y1, y2], dim=1) - y_full).abs().max().item() < 1e-5
    assert (torch.cat([g1, g2], dim=1) - g_full).abs().max().item() < 1e-5
    assert torch.equal(c2, c_full)
    assert (m2 - m_full).abs().max().item() < 1e-5
    assert (v2 - v_full).abs().max().item() < 1e-5

    # 16 + 1-by-1 token decode
    ys, gs = [y1], [g1]
    c_t, m_t, v_t = c1, m1, v1
    for t in range(16, L):
        yt, c_t, m_t, v_t, gt = crms_and_qkv_tanh(
            x[:, t:t + 1], bos[:, t:t + 1], c_t, m_t, v_t, gamma, beta, G,
            beta1=0.99, beta2_slow=0.999, c_scale=math.log(2.0), use_compile=False,
        )
        ys.append(yt)
        gs.append(gt)
    assert (torch.cat(ys, dim=1) - y_full).abs().max().item() < 1e-5
    assert (torch.cat(gs, dim=1) - g_full).abs().max().item() < 1e-5


def test_clean_wiring_and_config_validation():
    device = torch.device("cuda")
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            "nccl", rank=0, world_size=1, store=torch.distributed.HashStore()
        )
    if not model_parallel_is_initialized():
        initialize_model_parallel(1, 1, 60)

    # Config validation
    with pytest.raises(AssertionError):
        ModelConf(timenorm_qkv_surprise_scale=0.5, timenorm_centered_rms=False, timenorm_backend="cub")
    with pytest.raises(AssertionError):
        ModelConf(timenorm_centered_rms=True, timenorm_backend="lookback")
    with pytest.raises(AssertionError):
        ModelConf(timenorm_centered_rms=True, timenorm_backend="cub", fused_block=True)

    # Mega wiring: cema & wr untouched, wq/wk/wv scaled once
    mega = MovingAverageGatedAttention(
        layer_id=0, mdim=128, n_heads=2, n_kv_heads=1, head_dim=64, v_head_dim=64,
        rope_head_dim=32, ndim=4, chunk_size=16, attn_act_func="softmax",
        attn_gate_func="silu", awm_forget_gate=False, awm_orthogonal_update=False,
        timenorm_num_groups=4, sca_backend="flash", timenorm_backend="cub",
        timenorm_centered_rms=True, timenorm_qkv_surprise_scale=math.log(2.0),
        timenorm_compile=False,
    ).to(device=device, dtype=torch.bfloat16)
    seen = {}
    for attr in ("cema", "wq", "wk", "wv", "wr"):
        mod = getattr(mega, attr)
        mod.register_forward_pre_hook(lambda m, inp, k=attr: seen.__setitem__(k, inp[0].detach().clone()))
    xm = torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16)
    xm[:, 8:, :] *= 5.0
    bos = torch.zeros(1, 16, device=device, dtype=torch.bool)
    bos[:, 0] = True
    freqs = RotaryEmbedding(32, 32, base=500000).get_freqs_cis(0, 16, device)
    mega(xm, freqs_cis=freqs, bos_mask=bos, segment_idx=torch.zeros(1, 16, device=device, dtype=torch.int32))
    assert (seen["wq"] - seen["wk"]).abs().max().item() == 0.0
    assert (seen["wq"] - seen["wr"]).abs().max().item() > 1e-3

    # GCA wiring: wr untouched, wq/wk/wv scaled equally
    gca = GatedChunkAttention(
        layer_id=0, mdim=128, n_heads=2, n_kv_heads=1, head_dim=64, v_head_dim=64,
        rope_head_dim=32, chunk_size=16, attn_act_func="softmax",
        attn_gate_func="silu", awm_forget_gate=False, awm_orthogonal_update=False,
        timenorm_num_groups=4, sca_backend="flash", timenorm_backend="cub",
        timenorm_centered_rms=True, timenorm_qkv_surprise_scale=math.log(2.0),
        timenorm_compile=False,
    ).to(device=device, dtype=torch.bfloat16)
    gseen = {}
    for attr in ("wq", "wk", "wv", "wr"):
        mod = getattr(gca, attr)
        mod.register_forward_pre_hook(lambda m, inp, k=attr: gseen.__setitem__(k, inp[0].detach().clone()))
    gca(xm, freqs_cis=freqs, bos_mask=bos, segment_idx=torch.zeros(1, 16, device=device, dtype=torch.int32))
    assert (gseen["wq"] - gseen["wk"]).abs().max().item() == 0.0
    assert (gseen["wq"] - gseen["wv"]).abs().max().item() == 0.0
    assert (gseen["wq"] - gseen["wr"]).abs().max().item() > 1e-3
