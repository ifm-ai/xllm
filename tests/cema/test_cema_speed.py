from timeit import default_timer as timer
import math
import numpy as np
import torch
import fire

from xllm.modules.fused_ops import (
    cema_scan_fwd,
    cema_scan_bwd
)


def test_scan_cema(
    x, hx, p, q, gamma, y_grad, h_grad, bos_mask, epochs, backend
):
    with torch.no_grad():
        # warm up
        for _ in range(100):
            y, h, states = cema_scan_fwd(x, hx, p, q, gamma, bos_mask, backend, True)

            cema_scan_bwd(
                y_grad, h_grad, x, hx, p, q, gamma, bos_mask, states, backend, True
            )

        torch.cuda.synchronize()

        start = timer()
        for _ in range(epochs):
            y, h, states = cema_scan_fwd(x, hx, p, q, gamma, bos_mask, backend, True)

        torch.cuda.synchronize()

        delta = timer() - start
        print(f'{backend} scan cema fwd: {delta:.2f}s')

        start = timer()
        for _ in range(epochs):
            cema_scan_bwd(
                y_grad, h_grad, x, hx, p, q, gamma, bos_mask, states, backend, True
            )

        torch.cuda.synchronize()

        delta = timer() - start
        print(f'{backend} scan cema bwd: {delta:.2f}s')


def test(B: int, L: int, D: int, N: int, dtype: str):
    bos_ratio = 0.1
    pt_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    with torch.no_grad():
        x = torch.randn(B, L, D, requires_grad=False, dtype=pt_dtype, device="cuda")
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
    test_scan_cema(x, hx, p, q, gamma, y_grad, h_grad, bos_mask, epochs, 'seq')
    print("*" * 70)


def main(seed: int, dtype: str):
    print(f"Initializing random seed to {seed}")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    for L in [8192, 16384, 32768, 65536, 131072]:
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
