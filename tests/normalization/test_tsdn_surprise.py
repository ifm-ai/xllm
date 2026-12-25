import math

import fire
import numpy as np
import torch

import xllm_extension.ops as xllm_ops
from xllm.modules.timestep_decay_norm import TimestepDecayNorm


def manual_surprise_normalize(
    x, bos_mask, padding_mask, prev_count, prev_mean, prev_log_rms, weight, bias, num_groups, beta1, beta2,
    control, eps,
):
    """In float64, the gain held constant: y = (x - m) * rstd * gain * weight + bias."""
    # The kernels take beta1, beta2, control and eps in float32.
    beta1, beta2, control, eps = (float(np.float32(v)) for v in (beta1, beta2, control, eps))
    B, L, H = x.shape
    G = num_groups
    count = prev_count.double()
    mean = prev_mean.double()
    log_rms = prev_log_rms.double()
    ys, cummean, cumscale, cumrstd = [], [], [], []
    for t in range(L):
        valid = torch.ones_like(bos_mask[:, t]) if padding_mask is None else ~padding_mask[:, t]
        reset = (bos_mask[:, t] & valid).view(B, 1)
        count = count.masked_fill(reset.view(B), 0)
        mean = mean.masked_fill(reset, 0.0)
        log_rms = log_rms.masked_fill(reset, 0.0)
        xt = x[:, t].view(B, G, -1)
        mean = torch.where(valid.view(B, 1), beta1 * mean + (1.0 - beta1) * xt.mean(-1), mean)
        count = torch.where(valid, count + 1, count)
        m = mean / (1.0 - beta1 ** count).clamp_min(1e-300).view(B, 1)
        xc = xt - m.unsqueeze(-1)
        ms = (xc * xc).mean(-1) + eps
        rstd = ms.rsqrt()
        e = 0.5 * torch.log(ms.detach())
        log_rms = torch.where(valid.view(B, 1), beta2 * log_rms + (1.0 - beta2) * e, log_rms)
        u = log_rms / (1.0 - beta2 ** count).clamp_min(1e-300).view(B, 1)
        scale = rstd * torch.exp(control * torch.tanh(e - u))
        yt = (xc * scale.unsqueeze(-1)).view(B, H) * weight + bias
        ys.append(torch.where(valid.view(B, 1), yt, torch.zeros_like(yt)))
        cummean.append(m)
        cumscale.append(scale)
        cumrstd.append(rstd)
    stats = [torch.stack(s, dim=2) for s in (cummean, cumscale, cumrstd)]
    return torch.stack(ys, dim=1), *stats, mean, log_rms


def test(B: int, L: int, H: int, num_groups: int, dtype: torch.dtype, padding: bool):
    """Forward and both backward modes against the reference, and in two segments."""
    beta1, beta2, control, eps = 0.99, 0.999, math.log(2.0), 1e-5
    G = num_groups
    with torch.no_grad():
        # Some loud tokens.
        x = torch.randn(B, L, H, device="cuda") * 0.7 + 0.3
        x = (x * torch.where(torch.rand(B, L, 1, device="cuda") < 0.05, 4.0, 1.0)).to(dtype)
        weight = (torch.randn(H, device="cuda") * 0.2 + 1.0).to(dtype)
        bias = (torch.randn(H, device="cuda") * 0.1).to(dtype)
        bos_mask = torch.rand(B, L, device="cuda") < 0.01
        padding_mask = (torch.rand(B, L, device="cuda") < 0.05) if padding else None
        prev_count = torch.full((B,), 7, dtype=torch.int64, device="cuda")
        prev_mean = torch.randn(B, G, device="cuda") * 0.2
        prev_log_rms = torch.randn(B, G, device="cuda") * 0.3 - 0.5
        y_grad = torch.randn(B, L, H, device="cuda").to(dtype)
        mean_grad = torch.randn(B, G, device="cuda") * 0.1

    x_ref = x.double().requires_grad_(True)
    weight_ref = weight.double().requires_grad_(True)
    bias_ref = bias.double().requires_grad_(True)
    prev_mean_ref = prev_mean.double().requires_grad_(True)
    y_ref, cummean_ref, cumscale_ref, cumrstd_ref, mean_ref, log_rms_ref = manual_surprise_normalize(
        x_ref, bos_mask, padding_mask, prev_count, prev_mean_ref, prev_log_rms, weight_ref, bias_ref, G,
        beta1, beta2, control, eps,
    )
    ((y_ref * y_grad.double()).sum() + (mean_ref * mean_grad.double()).sum()).backward()

    tol = dict(rtol=1e-3, atol=1e-4) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    y, count, mean, log_rms, cummean, cumscale, cumrstd = xllm_ops.group_timestep_decay_norm_surprise_fwd(
        x, bos_mask, prev_count, prev_mean, prev_log_rms, weight, bias, padding_mask, G, beta1, beta2, control, eps,
    )
    valid = slice(None) if padding_mask is None else ~padding_mask.unsqueeze(1).expand(-1, G, -1)
    torch.testing.assert_close(y, y_ref.to(dtype), **tol)
    torch.testing.assert_close(mean, mean_ref.float(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(log_rms, log_rms_ref.float(), rtol=1e-4, atol=1e-5)
    for actual, ref in [(cummean, cummean_ref), (cumscale, cumscale_ref), (cumrstd, cumrstd_ref)]:
        torch.testing.assert_close(actual[valid], ref.float()[valid], rtol=1e-4, atol=1e-5)
    print(f"B={B}, L={L}, H={H}, num_groups={G}, dtype={dtype}, padding={padding}: pass fwd test")

    # Memory efficient in float32 only.
    for memory_efficient in [False, True] if dtype == torch.float32 else [False]:
        x_grad, prev_mean_grad, weight_grad, bias_grad = xllm_ops.group_timestep_decay_norm_surprise_bwd(
            y_grad, mean_grad, y if memory_efficient else x, prev_count, bos_mask, cummean, cumscale, cumrstd,
            weight, bias, padding_mask, G, beta1, eps, memory_efficient,
        )
        torch.testing.assert_close(x_grad, x_ref.grad.to(dtype), **tol)
        torch.testing.assert_close(prev_mean_grad, prev_mean_ref.grad.float(), **tol)
        torch.testing.assert_close(weight_grad, weight_ref.grad.to(dtype), **tol)
        torch.testing.assert_close(bias_grad, bias_ref.grad.to(dtype), **tol)
        print(f"B={B}, L={L}, H={H}, num_groups={G}, dtype={dtype}, padding={padding}: "
              f"pass bwd test (mem_effn={memory_efficient})")

    # Two segments, the second starting from the state of the first.
    L1 = L // 2 + 1
    seg = lambda t, s: None if t is None else t[:, s].contiguous()
    first = xllm_ops.group_timestep_decay_norm_surprise_fwd(
        seg(x, slice(None, L1)), seg(bos_mask, slice(None, L1)), prev_count, prev_mean, prev_log_rms, weight, bias,
        seg(padding_mask, slice(None, L1)), G, beta1, beta2, control, eps,
    )
    second = xllm_ops.group_timestep_decay_norm_surprise_fwd(
        seg(x, slice(L1, None)), seg(bos_mask, slice(L1, None)), first[1], first[2], first[3], weight, bias,
        seg(padding_mask, slice(L1, None)), G, beta1, beta2, control, eps,
    )
    torch.testing.assert_close(torch.cat([first[0], second[0]], dim=1), y, **tol)
    torch.testing.assert_close(second[1], count)
    torch.testing.assert_close(second[2], mean, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(second[3], log_rms, rtol=1e-4, atol=1e-6)
    print(f"B={B}, L={L}, H={H}, num_groups={G}, dtype={dtype}, padding={padding}: pass 2-seg fwd test")


def test_deterministic(B: int, L: int, H: int, num_groups: int, dtype: torch.dtype):
    G = num_groups
    x = torch.randn(B, L, H, device="cuda").to(dtype)
    bos_mask = torch.rand(B, L, device="cuda") < 0.01
    prev_count = torch.zeros(B, dtype=torch.int64, device="cuda")
    zeros = torch.zeros(B, G, device="cuda")
    weight = (torch.randn(H, device="cuda") + 1.0).to(dtype)
    bias = torch.randn(H, device="cuda").to(dtype)
    y_grad = torch.randn(B, L, H, device="cuda").to(dtype)

    def run():
        outs = xllm_ops.group_timestep_decay_norm_surprise_fwd(
            x, bos_mask, prev_count, zeros, zeros, weight, bias, None, G, 0.999, 0.9999, math.log(2.0), 1e-5)
        grads = xllm_ops.group_timestep_decay_norm_surprise_bwd(
            y_grad, zeros, x, prev_count, bos_mask, outs[4], outs[5], outs[6], weight, bias, None, G, 0.999, 1e-5,
            False)
        return list(outs) + list(grads)

    first = run()
    for _ in range(3):
        for a, b in zip(first, run()):
            assert torch.equal(a, b)
    print(f"B={B}, L={L}, H={H}, num_groups={G}, dtype={dtype}: pass determinism test")


def test_module(B: int, L: int, H: int, num_groups: int, memory_efficient: bool):
    """TimestepDecayNorm with surprise_gain_control: the op, the gain held constant."""
    control = math.log(2.0)
    norm = TimestepDecayNorm(H, num_groups, beta1=0.99, beta2=0.999, memory_efficient=memory_efficient,
                             backend='lookback', surprise_gain_control=control).cuda()
    with torch.no_grad():
        norm.weight.normal_(0.0, 0.2)
        norm.bias.normal_(0.0, 0.1)
    x = torch.randn(B, L, H, device="cuda", requires_grad=True)
    bos_mask = torch.rand(B, L, device="cuda") < 0.01
    # The running mean of the log RMS is carried in the variance state.
    y, count, mean, log_rms = norm(x, bos_mask)
    y_grad = torch.randn_like(y)
    y.backward(y_grad)

    prev_count = torch.zeros(B, dtype=torch.int64, device="cuda")
    zeros = torch.zeros(B, num_groups, device="cuda")
    weight = (norm.weight + 1.0).detach()
    outs = xllm_ops.group_timestep_decay_norm_surprise_fwd(
        x.detach(), bos_mask, prev_count, zeros, zeros, weight, norm.bias.detach(), None, num_groups, 0.99, 0.999,
        control, 1e-5)
    grads = xllm_ops.group_timestep_decay_norm_surprise_bwd(
        y_grad, zeros, x.detach(), prev_count, bos_mask, outs[4], outs[5], outs[6], weight, norm.bias.detach(), None,
        num_groups, 0.99, 1e-5, False)
    for actual, expected in [(y, outs[0]), (count, outs[1]), (mean, outs[2]), (log_rms, outs[3])]:
        torch.testing.assert_close(actual, expected)
    for actual, expected in [(x.grad, grads[0]), (norm.weight.grad, grads[2]), (norm.bias.grad, grads[3])]:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    print(f"B={B}, L={L}, H={H}, num_groups={num_groups}, mem_effn={memory_efficient}: pass module test")


def main(seed: int):
    print(f"Initializing random seed to {seed}")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # TMA, TMA forward with the fused backward, fused (padding), multi-kernel (groups of 24 and 3).
    for B, L, H, num_groups, dtype, padding in [
        [4, 1024, 2048, 32, torch.float32, False],
        [1, 2048, 4096, 32, torch.bfloat16, False],
        [2, 777, 512, 8, torch.float32, True],
        [3, 333, 192, 8, torch.float32, False],
        [2, 3, 6, 2, torch.float32, False],
    ]:
        test(B, L, H, num_groups, dtype, padding)
    test_deterministic(4, 8192, 4096, 64, torch.bfloat16)
    test_deterministic(3, 1000, 6, 2, torch.float32)
    for memory_efficient in [False, True]:
        test_module(2, 1024, 1024, 16, memory_efficient)


if __name__ == "__main__":
    fire.Fire(main)
