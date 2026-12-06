from timeit import default_timer as timer
import math
import numpy as np
import torch
import fire

import xllm_extension.ops as xllm_ops


def test_scan_cema(
    x, hx, p, q, gamma, y_grad, h_grad, bos_mask, epochs, backend
):
    if backend == 'sequential':
        # With the residual and no gradient of h (zero), as in the module; the
        # backward takes h0. x, y and their gradients are B x L x D.
        x = x.transpose(1, 2).contiguous()
        y_grad = y_grad.transpose(1, 2).contiguous()
        cema_scan_fwd = lambda x, p, q, gamma, bos_mask, hx: xllm_ops.cema_sequential_scan_fwd(
            x, p, q, gamma, bos_mask, hx, True
        )
        cema_scan_bwd = lambda y_grad, h_grad, x, p, q, gamma, bos_mask: xllm_ops.cema_sequential_scan_bwd(
            y_grad, None, x, p, q, gamma, bos_mask, hx, True
        )
    else:
        cema_scan_fwd = getattr(xllm_ops, f'cema_{backend}_scan_fwd')
        cema_scan_bwd = getattr(xllm_ops, f'cema_{backend}_scan_bwd')
    with torch.no_grad():
        # warm up
        for _ in range(100):
            y, h, *states = cema_scan_fwd(x, p, q, gamma, bos_mask, hx)
            if backend == 'cub':
                y, h = xllm_ops.cema_cub_scan_fwd_recalc(x, p, q, gamma, bos_mask, *states)

            x_grad, p_grad, q_grad, gamma_grad, hx_grad = cema_scan_bwd(
                y_grad, h_grad, *states, x, p, q, gamma, bos_mask
            )

        torch.cuda.synchronize()

        start = timer()
        for _ in range(epochs):
            y, h, *states = cema_scan_fwd(x, p, q, gamma, bos_mask, hx)

        torch.cuda.synchronize()

        delta = timer() - start
        print(f'{backend} scan cema fwd: {delta:.2f}s')

        # if backend =='cub':
        #     start = timer()
        #     for _ in range(epochs):
        #         y, h = xllm_ops.cema_cub_scan_fwd_recalc(x, p, q, gamma, bos_mask, *states)
        #
        #     torch.cuda.synchronize()
        #
        #     delta = timer() - start
        #     print(f'{backend} scan cema recalc: {delta:.2f}s')

        start = timer()
        for _ in range(epochs):
            x_grad, p_grad, q_grad, gamma_grad, hx_grad = cema_scan_bwd(
                y_grad, h_grad, *states, x, p, q, gamma, bos_mask
            )

        torch.cuda.synchronize()

        delta = timer() - start
        print(f'{backend} scan cema bwd: {delta:.2f}s')


def test(B: int, L: int, D: int, N: int, dtype: str):
    bos_ratio = 0.1
    pt_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    with torch.no_grad():
        x = torch.randn(B, D, L, requires_grad=False, dtype=pt_dtype, device="cuda")
        hx = torch.randn(B, D, N, requires_grad=False, dtype=torch.complex64, device="cuda")
        alpha = torch.randn(D, N, requires_grad=False, dtype=torch.float32, device="cuda")
        delta = torch.randn(D, N, requires_grad=False, dtype=torch.float32, device="cuda")
        theta = torch.randn(D, N, requires_grad=False, dtype=torch.float32, device="cuda")
        gamma = torch.randn(D, N, requires_grad=False, dtype=torch.complex64, device="cuda")
        # D x N
        alpha = torch.sigmoid(alpha)
        delta = torch.sigmoid(delta)
        # coeffs
        p = alpha
        q = torch.polar(1.0 - alpha * delta, theta)
        scale = math.sqrt(1.0 / N)
        gamma = gamma * scale

    x = x.detach()
    hx = hx.detach()
    bos_mask = (torch.rand(B, L) < bos_ratio).to("cuda")
    p = p.detach()
    q = q.detach()
    gamma = gamma.detach()

    y_grad = torch.randn(B, D, L, requires_grad=False, dtype=pt_dtype, device="cuda")
    h_grad = torch.zeros(B, D, N, requires_grad=False, dtype=torch.complex64, device="cuda")

    epochs = 1000
    print(f"B={B}, L={L}, D={D}, N={N}, dtype={dtype}:")

    test_scan_cema(x, hx, p, q, gamma, y_grad, h_grad, bos_mask, epochs, 'cub')
    test_scan_cema(x, hx, p, q, gamma, y_grad, h_grad, bos_mask, epochs, 'sequential')
    print("*" * 70)


def main(seed: int, dtype: str):
    print(f"Initializing random seed to {seed}")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    for L in [8192, 16384, 32768, 65536]:
        for D in [1024, 2048, 4096]:
            for B, N in [
                [1, 4],
                [1, 8],
                [2, 8],
                [4, 8],
                [8, 8],
                [1, 16],
                [2, 16],
                [4, 16],
                [8, 16],
            ]:
                test(B, L, D, N, dtype)


if __name__ == "__main__":
    fire.Fire(main)
