import math
from typing import Tuple
import numpy as np
import torch
from torch import Tensor
import fire

from xllm.modules.fused_ops import (
    cema_scan_fwd,
    cema_scan_bwd
)

_c2r = torch.view_as_real
_r2c = torch.view_as_complex


def manual_cema(
    x: Tensor,  # B x L x D
    hx: Tensor,  # B x D x N
    p: Tensor,  # D x N
    q: Tensor,  # D x N
    gamma: Tensor,  # D x N
    bos_mask: Tensor,  # B x L
    residual: bool,
):
    bsz, length, dim = x.size()

    y = []
    h = hx
    for t in range(length):
        if bos_mask is None:
            hx = h
        else:
            curr_mask = bos_mask[:, t]
            hx = h.masked_fill(curr_mask.view(bsz, 1, 1), 0 + 0j)

        # B x D
        xt = x[:, t]
        # (D x N) x (B x D x 1) -> B x D x N
        h = p * xt.unsqueeze(2) + q * hx
        # B x D
        yt = torch.einsum('bdn,dn->bd', h, gamma).real
        if residual:
            yt = yt + xt
        y.append(yt)

    # B x L x D
    return torch.stack(y, dim=1), h


def test(B: int, L: int, D: int, N: int, multi_segment: bool, residual: bool, dtype: str):
    bos_ratio = 0.2
    pt_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    with torch.no_grad():
        x = torch.randn(B, L, D, requires_grad=False, dtype=pt_dtype, device="cuda")
        hx = torch.randn(B, D, N, requires_grad=False, dtype=torch.complex64, device="cuda")
        alpha = torch.randn(D, N, requires_grad=False, dtype=pt_dtype, device="cuda")
        delta = torch.randn(D, N, requires_grad=False, dtype=pt_dtype, device="cuda")
        theta = torch.randn(D, N, requires_grad=False, dtype=pt_dtype, device="cuda")
        gamma = torch.randn(D, N, 2, requires_grad=False, dtype=pt_dtype, device="cuda")
        # D x N
        alpha = torch.sigmoid(alpha.float())
        delta = torch.sigmoid(delta.float())
        # coeffs
        p = alpha
        q = torch.polar(1.0 - alpha * delta, theta.float())
        scale = math.sqrt(1.0 / N)
        gamma = _r2c(gamma.float()) * scale

    x = x.clone().detach().requires_grad_(True)
    hx = hx.clone().detach().requires_grad_(True)
    bos_mask = (torch.rand(B, L) < bos_ratio).to("cuda") if multi_segment else None
    p = p.clone().detach().requires_grad_(True)
    q = q.clone().detach().requires_grad_(True)
    gamma = gamma.clone().detach().requires_grad_(True)

    y_manual, h_manual = manual_cema(
        x.double(), hx.cdouble(), p.double(), q.cdouble(), gamma.cdouble(), bos_mask, residual
    )

    num_elem_y = y_manual.numel()
    weight_y = torch.randn(num_elem_y, 1, requires_grad=False, dtype=torch.double, device="cuda") / math.sqrt(B * L)
    # The reference gradients back-propagate the same rounded y_grad the kernels get.
    y_grad = weight_y.view_as(y_manual).to(pt_dtype)
    y_manual.backward(y_grad.double())
    h_grad = torch.zeros(B, D, N, dtype=torch.complex64, device="cuda")
    x_grad = x.grad
    hx_grad = _c2r(hx.grad)
    p_grad = p.grad
    q_grad = _c2r(q.grad)
    gamma_grad = _c2r(gamma.grad)

    with torch.no_grad():
        L2 = L // 2
        L1 = L - L2

        for backend in ['cub', 'seq']:
            # scan forward
            y1_scan, h1_scan, states_1 = cema_scan_fwd(
                x[:, :L1], hx, p, q, gamma, bos_mask[:, :L1] if multi_segment else None, backend, residual
            )

            y2_scan, h2_scan, states_2 = cema_scan_fwd(
                x[:, L1:], h1_scan, p, q, gamma, bos_mask[:, L1:] if multi_segment else None, backend, residual
            )

            atol = {"fp32": 1e-4, "bf16": 5e-3, "fp16": 5e-4}[dtype]
            rtol = {"fp32": 1e-4, "bf16": 1e-2, "fp16": 1e-3}[dtype]
            torch.testing.assert_close(torch.cat([y1_scan, y2_scan], dim=1), y_manual.to(pt_dtype), rtol=rtol, atol=atol)
            torch.testing.assert_close(h2_scan, h_manual.to(torch.complex64), rtol=rtol, atol=atol)
            print(f"B={B}, L={L}, D={D}, N={N}, multiseg={multi_segment}, residual={residual}, dtype={dtype}: pass {backend} scan fwd test")

            # scan backward
            x2_scan_grad, h1_scan_grad, p2_scan_grad, q2_scan_grad, gamma2_scan_grad = cema_scan_bwd(
                y_grad[:, L1:], h_grad, x[:, L1:], h1_scan, p, q, gamma,
                bos_mask[:, L1:] if multi_segment else None, states_2, backend, residual
            )

            x1_scan_grad, hx_scan_grad, p1_scan_grad, q1_scan_grad, gamma1_scan_grad = cema_scan_bwd(
                y_grad[:, :L1], h1_scan_grad, x[:, :L1], hx, p, q, gamma,
                bos_mask[:, :L1] if multi_segment else None, states_1, backend, residual
            )

            x_scan_grad = torch.cat([x1_scan_grad, x2_scan_grad], dim=1)
            hx_scan_grad = _c2r(hx_scan_grad)
            p_scan_grad = p1_scan_grad + p2_scan_grad
            gamma_scan_grad = _c2r(gamma1_scan_grad + gamma2_scan_grad)
            q_scan_grad = _c2r(q1_scan_grad + q2_scan_grad)

            atol = {"fp32": 1e-4, "bf16": 6e-3, "fp16": 6e-4}[dtype]
            rtol = {"fp32": 1e-4, "bf16": 1e-2, "fp16": 1e-3}[dtype]
            torch.testing.assert_close(x_scan_grad, x_grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(hx_scan_grad, hx_grad, rtol=rtol, atol=atol)

            atol = {"fp32": 1e-4, "bf16": 4e-2, "fp16": 4e-3}[dtype]
            rtol = {"fp32": 1e-4, "bf16": 1e-2, "fp16": 1e-3}[dtype]
            torch.testing.assert_close(p_scan_grad, p_grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(gamma_scan_grad, gamma_grad, rtol=rtol, atol=atol)

            atol = {"fp32": 2e-4, "bf16": 2e-1, "fp16": 4e-2}[dtype]
            rtol = {"fp32": 2e-4, "bf16": 1e-1, "fp16": 2e-2}[dtype]
            torch.testing.assert_close(q_scan_grad, q_grad, rtol=rtol, atol=atol)
            print(f"B={B}, L={L}, D={D}, N={N}, multiseg={multi_segment}, residual={residual}, dtype={dtype}: pass {backend} scan bwd test")


def main(seed: int, dtype: str):
    print(f"Initializing random seed to {seed}")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    for B in [1, 2, 3, 4, 5, 8]:
        for L in [3, 4, 11, 32, 128, 255, 512, 733, 1024, 4096, 8192, 16384, 32768, 65536]:
            for D in [8, 64, 123, 256, 1024]:
                for N in [1, 2, 4, 8, 16]:
                    if B * L * D * N > 65536 * 1024 * 16:
                        continue
                    for multi_seg in [False, True]:
                        test(B, L, D, N, multi_seg, True, dtype)
                        test(B, L, D, N, multi_seg, False, dtype)


if __name__ == "__main__":
    fire.Fire(main)
