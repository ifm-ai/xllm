import math
import pytest
import torch
import torch.distributed as dist

from xllm.config import ModelConf
from xllm.distributed import (
    destroy_model_parallel,
    initialize_model_parallel,
    model_parallel_is_initialized,
)
from xllm.modules import RotaryEmbedding
from xllm.modules.gated_chunk_attention import GatedChunkAttention
from xllm.modules.moe.mova_mega import MovingAverageGatedMoVAttention
from xllm.modules.moving_average_gated_attention import MovingAverageGatedAttention
from xllm.modules.timestep_decay_norm import TimestepDecayNorm, crms_and_qkv_tanh

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_fp64(x, bos_mask, prev_count, prev_mean, prev_e_ema, gamma, beta, G, pad_mask, beta1, beta2, c_scale, eps):
    B, L, D = x.shape
    Dg = D // G
    x64 = x.detach().double().requires_grad_(True)
    pm64 = prev_mean.detach().double().requires_grad_(True)
    g64 = gamma.detach().double().requires_grad_(True)
    b64 = beta.detach().double().requires_grad_(True)

    xv = x64.view(B, L, G, Dg)
    y_out = torch.zeros_like(xv)
    g_out = torch.ones((B, L, G), device=x.device, dtype=torch.float64)
    c = prev_count.double().unsqueeze(-1).clone()
    m = pm64.clone()
    zm = prev_e_ema.double().clone()
    for t in range(L):
        valid = torch.ones((B, 1), device=x.device, dtype=torch.bool) if pad_mask is None else ~pad_mask[:, t:t + 1]
        if bos_mask is not None:
            reset = bos_mask[:, t:t + 1] & valid
            c = torch.where(reset, torch.zeros_like(c), c)
            m = torch.where(reset, torch.zeros_like(m), m)
            zm = torch.where(reset, torch.zeros_like(zm), zm)
        c_next = c + 1.0
        m_next = beta1 * m + (1.0 - beta1) * xv[:, t].mean(dim=-1)
        c = torch.where(valid, c_next, c)
        m = torch.where(valid, m_next, m)
        mu_c = m / (1.0 - (beta1 ** c.clamp_min(1.0)))
        xc = xv[:, t] - mu_c.unsqueeze(-1)
        ms = (xc * xc).mean(dim=-1, keepdim=True)
        yt = xc * torch.rsqrt(ms + eps) * g64.view(1, G, Dg) + b64.view(1, G, Dg)
        y_out[:, t] = torch.where(valid.unsqueeze(-1), yt, torch.zeros_like(yt))
        if c_scale != 0.0:
            e_t = 0.5 * torch.log(ms.squeeze(-1) + eps)
            zm_next = beta2 * zm + (1.0 - beta2) * e_t
            zm = torch.where(valid, zm_next, zm)
            u_c = zm / (1.0 - (beta2 ** c.clamp_min(1.0)))
            gt = torch.exp(c_scale * torch.tanh(e_t - u_c))
            g_out[:, t] = torch.where(valid, gt, torch.ones_like(gt))

    return y_out.view(B, L, D), m, (g_out.detach() if c_scale != 0.0 else None), x64, g64, b64, pm64


def test_config_and_module_validation():
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(AssertionError):
            ModelConf(timenorm_centered_rms=True, timenorm_qkv_surprise_scale=bad)
    with pytest.raises(AssertionError):
        ModelConf(timenorm_qkv_surprise_scale=0.5, timenorm_centered_rms=False)
    with pytest.raises(AssertionError):
        ModelConf(timenorm_centered_rms=True, fused_block=True)
    for backend in ("cub", "lookback"):
        cfg = ModelConf(timenorm_centered_rms=True, timenorm_qkv_surprise_scale=0.5, timenorm_backend=backend)
        assert cfg.timenorm_backend == backend
    with pytest.raises(AssertionError):
        TimestepDecayNorm(64, 4, centered_rms=False, qkv_surprise_scale=0.5)
    with pytest.raises(AssertionError):
        TimestepDecayNorm(64, 4, centered_rms=True, qkv_surprise_scale=-0.1)


@requires_cuda
@pytest.mark.parametrize("backend", ["cub", "lookback"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("c_scale", [0.0, math.log(2.0)])
@pytest.mark.parametrize("use_pad", [False, True])
def test_crms_qkv_parity(backend, dtype, c_scale, use_pad):
    device = torch.device("cuda")
    torch.manual_seed(123)
    B, L, D, G = 2, 16, 256, 16  # L == G edge case
    x = torch.randn(B, L, D, device=device, dtype=dtype, requires_grad=True)
    bos = torch.zeros(B, L, device=device, dtype=torch.bool)
    bos[:, 0] = True
    bos[0, 8] = True
    pad = None
    if use_pad:
        pad = torch.zeros(B, L, device=device, dtype=torch.bool)
        pad[0, :2] = True
    pc = torch.tensor([5, 0], device=device, dtype=torch.int64)
    pm = (torch.randn(B, G, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
    pe = torch.randn(B, G, device=device, dtype=torch.float32) * 0.5 - 1.0  # negative prev_e_ema
    gamma = (torch.randn(D, device=device, dtype=dtype) * 0.2 + 1.0).requires_grad_(True)
    beta = (torch.randn(D, device=device, dtype=dtype) * 0.1).requires_grad_(True)
    dy = torch.randn(B, L, D, device=device, dtype=dtype)
    dm = torch.randn(B, G, device=device, dtype=torch.float32) * 0.1

    y, _, mean, _, gq = crms_and_qkv_tanh(
        x, bos, pc, pm, pe, gamma, beta, G, pad,
        beta1=0.99, beta2=0.999, c_scale=c_scale, eps=1e-5, backend=backend, use_compile=False,
    )
    ((y * dy).sum() + (mean * dm).sum()).backward()

    y64, m64, g64_qkv, x64, g64, b64, pm64 = _ref_fp64(
        x, bos, pc, pm, pe, gamma, beta, G, pad, 0.99, 0.999, c_scale, 1e-5
    )
    ((y64 * dy.double()).sum() + (m64 * dm.double()).sum()).backward()

    rtol, atol = (5e-2, 5e-2) if dtype == torch.bfloat16 else (5e-4, 5e-4)
    torch.testing.assert_close(y.double(), y64, rtol=rtol, atol=atol)
    torch.testing.assert_close(mean.double(), m64, rtol=1e-4, atol=1e-4)
    if c_scale == 0.0:
        assert gq is None
    else:
        assert gq.shape == (B, L, G) and not gq.requires_grad
        torch.testing.assert_close(gq.double(), g64_qkv, rtol=rtol, atol=atol)
    for actual, ref in ((x.grad, x64.grad), (gamma.grad, g64.grad), (beta.grad, b64.grad), (pm.grad, pm64.grad)):
        torch.testing.assert_close(actual.double(), ref, rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("c_scale", [0.0, math.log(2.0)])
@pytest.mark.parametrize("use_pad", [False, True])
def test_crms_qkv_compile_matches_eager(c_scale, use_pad):
    device = torch.device("cuda")
    torch.manual_seed(42)
    B, L, D, G = 2, 32, 256, 8
    x = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    bos = torch.zeros(B, L, device=device, dtype=torch.bool)
    bos[:, 0] = True
    pad = torch.zeros(B, L, device=device, dtype=torch.bool) if use_pad else None
    if pad is not None:
        pad[1, -3:] = True
    pc = torch.zeros(B, device=device, dtype=torch.int64)
    pm = torch.zeros(B, G, device=device, dtype=torch.float32)
    pe = torch.zeros(B, G, device=device, dtype=torch.float32)
    gamma = torch.ones(D, device=device, dtype=torch.bfloat16, requires_grad=True)
    beta = torch.zeros(D, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(B, L, D, device=device, dtype=torch.bfloat16)

    ye, _, _, _, ge = crms_and_qkv_tanh(x, bos, pc, pm, pe, gamma, beta, G, pad, c_scale=c_scale, use_compile=False)
    (ye * dy).sum().backward()
    g_eager = (x.grad.clone(), gamma.grad.clone(), beta.grad.clone())
    x.grad = gamma.grad = beta.grad = None

    yc, _, _, _, gc = crms_and_qkv_tanh(x, bos, pc, pm, pe, gamma, beta, G, pad, c_scale=c_scale, use_compile=True)
    (yc * dy).sum().backward()

    torch.testing.assert_close(yc, ye, rtol=1e-2, atol=1e-2)
    if c_scale != 0.0:
        torch.testing.assert_close(gc, ge, rtol=1e-2, atol=1e-2)
    for g_c, g_e in zip((x.grad, gamma.grad, beta.grad), g_eager):
        torch.testing.assert_close(g_c, g_e, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("backend", ["cub", "lookback"])
def test_crms_qkv_causality(backend):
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

    y0, _, _, _, g0 = crms_and_qkv_tanh(x0, bos, pc, pm, pv, gamma, beta, G, c_scale=math.log(2.0), backend=backend, use_compile=False)
    y1, _, _, _, g1 = crms_and_qkv_tanh(x1, bos, pc, pm, pv, gamma, beta, G, c_scale=math.log(2.0), backend=backend, use_compile=False)
    assert torch.equal(y1[:, :41], y0[:, :41])
    assert torch.equal(g1[:, :41], g0[:, :41])


@requires_cuda
@pytest.mark.parametrize("backend", ["cub", "lookback"])
@pytest.mark.parametrize("c_scale", [0.0, math.log(2.0)])
def test_crms_qkv_streaming_cache_parity(backend, c_scale):
    device = torch.device("cuda")
    torch.manual_seed(99)
    B, L, D, G = 2, 32, 256, 8
    x = torch.randn(B, L, D, device=device, dtype=torch.float32) * 0.05  # negative log-RMS
    bos = torch.zeros(B, L, device=device, dtype=torch.bool)
    bos[:, 0] = True
    bos[0, 20] = True
    pc0 = torch.zeros(B, device=device, dtype=torch.int64)
    pm0 = torch.zeros(B, G, device=device, dtype=torch.float32)
    pv0 = torch.full((B, G), -3.0, device=device, dtype=torch.float32)
    gamma = torch.randn(D, device=device, dtype=torch.float32) * 0.2 + 1.0
    beta = torch.randn(D, device=device, dtype=torch.float32) * 0.1
    kw = dict(beta1=0.99, beta2=0.999, c_scale=c_scale, backend=backend, use_compile=False)

    y_full, c_full, m_full, v_full, g_full = crms_and_qkv_tanh(x, bos, pc0, pm0, pv0, gamma, beta, G, **kw)
    if c_scale == 0.0:
        y_zero, _, _, _, _ = crms_and_qkv_tanh(x, bos, pc0, pm0, torch.zeros_like(pv0), gamma, beta, G, **kw)
        assert torch.equal(y_full, y_zero)

    y1, c1, m1, v1, g1 = crms_and_qkv_tanh(x[:, :16], bos[:, :16], pc0, pm0, pv0, gamma, beta, G, **kw)
    y2, c2, m2, v2, g2 = crms_and_qkv_tanh(x[:, 16:], bos[:, 16:], c1, m1, v1, gamma, beta, G, **kw)
    torch.testing.assert_close(torch.cat([y1, y2], dim=1), y_full, rtol=1e-5, atol=1e-5)
    assert torch.equal(c2, c_full)
    torch.testing.assert_close(m2, m_full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v2, v_full, rtol=1e-5, atol=1e-5)
    if c_scale != 0.0:
        assert torch.isfinite(y2).all() and torch.isfinite(g2).all()
        torch.testing.assert_close(torch.cat([g1, g2], dim=1), g_full, rtol=1e-5, atol=1e-5)

    ys, gs = [y1], [g1]
    ct, mt, vt = c1, m1, v1
    for t in range(16, L):
        yt, ct, mt, vt, gt = crms_and_qkv_tanh(x[:, t:t + 1], bos[:, t:t + 1], ct, mt, vt, gamma, beta, G, **kw)
        ys.append(yt)
        gs.append(gt)
    torch.testing.assert_close(torch.cat(ys, dim=1), y_full, rtol=1e-4, atol=1e-4)
    if c_scale != 0.0:
        torch.testing.assert_close(torch.cat(gs, dim=1), g_full, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_clean_wiring():
    device = torch.device("cuda")
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    created_mp = not model_parallel_is_initialized()
    if created_mp:
        initialize_model_parallel(1, 1, 60)

    try:
        xm = torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16)
        xm[:, 8:, :] *= 5.0
        bos = torch.zeros(1, 16, device=device, dtype=torch.bool)
        bos[:, 0] = True
        freqs = RotaryEmbedding(32, 32, base=500000).get_freqs_cis(0, 16, device)
        seg = torch.zeros(1, 16, device=device, dtype=torch.int32)

        def run_hooks(mod, attrs):
            seen = {}
            hooks = [getattr(mod, a).register_forward_pre_hook(lambda m, inp, k=a: seen.__setitem__(k, inp[0].detach().clone())) for a in attrs]
            mod(xm, freqs_cis=freqs, bos_mask=bos, segment_idx=seg)
            for h in hooks:
                h.remove()
            return seen

        common = dict(
            layer_id=0, mdim=128, n_heads=2, n_kv_heads=1, head_dim=64, v_head_dim=64,
            rope_head_dim=32, chunk_size=16, attn_act_func="softmax", attn_gate_func="silu",
            awm_forget_gate=False, awm_orthogonal_update=False, timenorm_num_groups=4,
            sca_backend="flash", timenorm_backend="lookback", timenorm_centered_rms=True,
            timenorm_qkv_surprise_scale=math.log(2.0),
        )
        mega = MovingAverageGatedAttention(ndim=4, **common).to(device=device, dtype=torch.bfloat16)
        s_mega = run_hooks(mega, ("cema", "wq", "wk", "wv", "wr"))
        assert torch.equal(s_mega["wq"], s_mega["wk"])
        assert not torch.allclose(s_mega["wq"], s_mega["wr"], atol=1e-3, rtol=0)
        assert not torch.allclose(s_mega["wv"], s_mega["cema"].transpose(1, 2), atol=1e-3, rtol=0)

        gca = GatedChunkAttention(**common).to(device=device, dtype=torch.bfloat16)
        s_gca = run_hooks(gca, ("wq", "wk", "wv", "wr"))
        assert torch.equal(s_gca["wq"], s_gca["wk"]) and torch.equal(s_gca["wq"], s_gca["wv"])
        assert not torch.allclose(s_gca["wq"], s_gca["wr"], atol=1e-3, rtol=0)

        mova = MovingAverageGatedMoVAttention(ndim=4, num_values=4, num_activated_values=2, **common).to(device=device, dtype=torch.bfloat16)
        s_mova = run_hooks(mova, ("cema", "router", "wq", "wk", "wr"))
        assert torch.equal(s_mova["wq"], s_mova["wk"])
        assert torch.equal(s_mova["router"], s_mova["cema"].transpose(1, 2))
        assert not torch.allclose(s_mova["wq"], s_mova["wr"], atol=1e-3, rtol=0)
    finally:
        if created_mp:
            destroy_model_parallel()
        if created_pg:
            dist.destroy_process_group()
