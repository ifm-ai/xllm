import math
import torch
import fire

from xllm.modules.fused_ops import (
    cema_coeffs_fwd,
    cema_coeffs_bwd
)


def reference(alpha, delta, theta):
    # p = sigmoid(alpha), q = polar(1 - p * sigmoid(delta), (n + 1) * sigmoid(theta) * 2 pi / N)
    N = alpha.size(1)
    angle = torch.sigmoid(theta) * (2 * math.pi / N)
    wavelets = torch.arange(1, N + 1, dtype=angle.dtype, device=angle.device)
    p = torch.sigmoid(alpha)
    q = torch.polar(1.0 - p * torch.sigmoid(delta), wavelets * angle.unsqueeze(1))
    return p, q


def test(D: int, N: int):
    alpha = torch.randn(D, N, device="cuda")
    delta = torch.randn(D, N, device="cuda")
    theta = torch.randn(D, device="cuda")
    gamma = torch.randn(D, N, 2, device="cuda")
    p_grad = torch.randn(D, N, device="cuda")
    q_grad = torch.randn(D, N, dtype=torch.complex64, device="cuda")
    gamma_grad = torch.randn(D, N, dtype=torch.complex64, device="cuda")

    p, q, _ = cema_coeffs_fwd(alpha, delta, theta, gamma)
    alpha_grad, delta_grad, theta_grad, _ = cema_coeffs_bwd(p_grad, q_grad, gamma_grad, alpha, delta, theta)

    params = [t.double().requires_grad_() for t in (alpha, delta, theta)]
    p_ref, q_ref = reference(*params)
    torch.autograd.backward((p_ref, q_ref), (p_grad.double(), q_grad.cdouble()))
    outputs = [("p", p, p_ref), ("q", q, q_ref), ("alpha_grad", alpha_grad, params[0].grad),
               ("delta_grad", delta_grad, params[1].grad), ("theta_grad", theta_grad, params[2].grad)]
    for name, out, ref in outputs:
        torch.testing.assert_close(out.to(ref.dtype), ref.detach(), rtol=1e-6, atol=1e-6, msg=name)
    print(f"D={D} N={N} passed")


def main(seed: int = 0):
    torch.manual_seed(seed)
    for D in [1, 100, 4096]:
        for N in [1, 4, 16, 32]:
            test(D, N)


if __name__ == "__main__":
    fire.Fire(main)
