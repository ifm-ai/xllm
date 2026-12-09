import pytest
import torch

from xllm.modules.moe.permute import (
    permute_ops,
    fused_y_segment_fwd,
    fused_y_segment_bwd,
    fused_y_segment_bwd_y_grad,
    fused_y_segment_bwd_weights_grad,
    fused_segment_y,
)
from xllm.modules.moe.router import DynamicQBRouter

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton kernels require CUDA')

SHAPES = [
    # tokens, experts, dim, share of the token-expert pairs that are routes
    (3, 3, 17, 0.6),
    (512, 8, 256, 0.25),
    (2048, 16, 512, 0.2),
    (159, 5, 141, 0.5),
    (4096, 32, 1034, 0.1),
    (4096, 32, 1024, 0.15),
    (8192, 64, 2048, 0.05),
    (2048, 8, 2500, 0.3),
]
ATOL = {torch.bfloat16: 1e-3, torch.float16: 1e-4, torch.float32: 1e-6}
RTOL = {torch.bfloat16: 1e-2, torch.float16: 1e-3, torch.float32: 1e-5}
# gradient of a weight: a dot product over D terms of the output dtype
W_TOL = {torch.bfloat16: 2e-2, torch.float32: 1e-4}


def _routes(num_tokens, num_experts, dim, density, dtype, seed, device='cuda'):
    # routes grouped by expert, as the routers dispatch them; some tokens have no route
    gen = torch.Generator(device=device).manual_seed(seed)
    mask = torch.rand(num_experts, num_tokens, device=device, generator=gen) < density
    token_indices = torch.nonzero(mask, as_tuple=True)[1]
    num_routes = token_indices.numel()
    y = torch.randn(num_routes, dim, device=device, generator=gen).to(dtype)
    weights = torch.rand(num_routes, device=device, generator=gen)
    return token_indices, y, weights


def _baseline(token_indices, y, weights, num_tokens):
    out = torch.zeros(num_tokens, y.shape[1], device=y.device, dtype=torch.float64)
    return out.index_add(0, token_indices, y.double() * weights.double().unsqueeze(1))


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("seed", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("T,N,D,density", SHAPES)
def test_fused_y_segment_correctness(dtype, T, N, D, density, seed, backend):
    with torch.no_grad():
        token_indices, y, weights = _routes(T, N, D, density, dtype, seed)

        baseline = _baseline(token_indices, y, weights, T).to(dtype)
        result = fused_segment_y(token_indices, y, weights, T, backend)

        assert result.dtype == dtype and result.shape == (T, D)
        torch.testing.assert_close(result, baseline, rtol=RTOL[dtype], atol=ATOL[dtype])
        if backend == 'triton':
            assert torch.equal(result, fused_y_segment_fwd(token_indices, y, weights, T))


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("T,N,D,density", SHAPES)
def test_fused_y_segment_backward(dtype, T, N, D, density, seed, backend):
    token_indices, y, weights = _routes(T, N, D, density, dtype, seed)
    grad_out = torch.randn(T, D, device='cuda', generator=torch.Generator(device='cuda').manual_seed(seed)).to(dtype)

    # reference path, in fp64
    y_ref = y.double().requires_grad_(True)
    w_ref = weights.double().requires_grad_(True)
    out_ref = _baseline(token_indices, y_ref, w_ref, T)
    out_ref.backward(grad_out.double())

    y_fused = y.clone().requires_grad_(True)
    w_fused = weights.clone().requires_grad_(True)
    out = fused_segment_y(token_indices, y_fused, w_fused, T, backend)
    out.backward(grad_out)

    assert y_fused.grad.dtype == dtype and w_fused.grad.dtype == torch.float32
    torch.testing.assert_close(out, out_ref.to(dtype), rtol=RTOL[dtype], atol=ATOL[dtype])
    torch.testing.assert_close(y_fused.grad, y_ref.grad.to(dtype), rtol=RTOL[dtype], atol=ATOL[dtype])
    scale = w_ref.grad.abs().max().item()
    torch.testing.assert_close(w_fused.grad, w_ref.grad.float(), rtol=W_TOL[dtype], atol=W_TOL[dtype] * scale)

    if backend == 'triton':
        # the functional form returns the same gradients
        grad_y, grad_weights = fused_y_segment_bwd(grad_out, token_indices, y, weights)
        assert torch.equal(grad_y, y_fused.grad) and torch.equal(grad_weights, w_fused.grad)
        # and so do its two halves, which the fused blocks call at different points of their backward
        assert torch.equal(fused_y_segment_bwd_y_grad(grad_out, token_indices, weights), grad_y)
        assert torch.equal(fused_y_segment_bwd_weights_grad(grad_out, token_indices, y), grad_weights)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_y_segment_backends_agree(dtype):
    T, N, D = 4096, 32, 1024
    token_indices, y, weights = _routes(T, N, D, 0.125, dtype, 0)
    grad_out = torch.randn(T, D, device='cuda').to(dtype)
    results = {}
    for backend in ('torch', 'triton'):
        y_, w_ = y.clone().requires_grad_(True), weights.clone().requires_grad_(True)
        out = fused_segment_y(token_indices, y_, w_, T, backend)
        out.backward(grad_out)
        results[backend] = (out.detach().float(), y_.grad.float(), w_.grad)
    for a, b in zip(results['triton'][:2], results['torch'][:2]):
        torch.testing.assert_close(a, b, rtol=RTOL[dtype], atol=ATOL[dtype])
    scale = results['torch'][2].abs().max().item()
    torch.testing.assert_close(results['triton'][2], results['torch'][2], rtol=W_TOL[dtype], atol=W_TOL[dtype] * scale)


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
def test_fused_y_segment_tokens_without_routes_get_zeros(backend):
    T, D = 64, 48
    # only the even tokens before the last two have routes
    token_indices = torch.arange(0, T - 2, 2, device='cuda').repeat(3)
    y = torch.randn(token_indices.numel(), D, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(token_indices.numel(), device='cuda', requires_grad=True)
    out = fused_segment_y(token_indices, y, weights, T, backend)
    assert torch.all(out[1::2] == 0) and torch.all(out[T - 2:] == 0)
    assert torch.all(out[0:T - 2:2].float().abs().sum(dim=1) > 0)
    out.backward(torch.ones_like(out))
    assert torch.isfinite(y.grad.float()).all() and torch.isfinite(weights.grad).all()


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
def test_fused_y_segment_accepts_strided_inputs(backend):
    # every other entry of the inputs: the kernels index them as contiguous arrays
    T, N, D = 512, 8, 96
    token_indices, y, weights = _routes(T, N, D, 0.5, torch.bfloat16, 0)
    grad_out = torch.randn(T, D, device='cuda', dtype=torch.bfloat16)
    results = []
    for strided in (False, True):
        t_, y_, w_ = token_indices[::2], y[::2], weights[::2]
        if not strided:
            t_, y_, w_ = t_.contiguous(), y_.contiguous(), w_.contiguous()
        assert t_.is_contiguous() != strided
        y_, w_ = y_.detach().requires_grad_(True), w_.detach().requires_grad_(True)
        out = fused_segment_y(t_, y_, w_, T, backend)
        out.backward(grad_out)
        results.append((out.detach(), y_.grad, w_.grad))
    for a, b in zip(*results):
        assert torch.equal(a, b)


@requires_cuda
def test_fused_y_segment_without_any_route():
    T, D = 16, 32
    token_indices = torch.empty(0, device='cuda', dtype=torch.int64)
    y = torch.empty(0, D, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    weights = torch.empty(0, device='cuda', requires_grad=True)
    out = fused_segment_y(token_indices, y, weights, T, 'triton')
    assert out.shape == (T, D) and torch.all(out == 0)
    out.backward(torch.ones_like(out))
    assert y.grad.shape == (0, D) and weights.grad.shape == (0,)


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
def test_fused_y_segment_sums_in_fp32(backend):
    # 257 routes of 1/256 for one token: a sum in bf16 stops growing long before 257/256
    T, D, R = 2, 8, 257
    token_indices = torch.zeros(R, device='cuda', dtype=torch.int64)
    y = torch.full((R, D), 1.0, device='cuda', dtype=torch.bfloat16)
    weights = torch.full((R,), 1.0 / 256, device='cuda')
    out = fused_segment_y(token_indices, y, weights, T, backend)
    expected = torch.tensor(R / 256, dtype=torch.float32).to(torch.bfloat16)
    assert torch.all(out[0] == expected.cuda()) and torch.all(out[1] == 0)


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
def test_fused_y_segment_is_deterministic(backend):
    # index_add_ accumulates with atomics, in a different order every run
    T, N, D = 8192, 64, 1536
    token_indices, y, weights = _routes(T, N, D, 0.1, torch.bfloat16, 0)
    grad_out = torch.randn(T, D, device='cuda', dtype=torch.bfloat16)
    outs, grads = [], []
    for _ in range(5):
        y_, w_ = y.clone().requires_grad_(True), weights.clone().requires_grad_(True)
        out = fused_segment_y(token_indices, y_, w_, T, backend)
        outs.append(out.detach())
        if backend == 'triton':
            out.backward(grad_out)
            grads.append((y_.grad, w_.grad))
    assert all(torch.equal(outs[0], out) for out in outs[1:])
    assert all(torch.equal(grads[0][0], g[0]) and torch.equal(grads[0][1], g[1]) for g in grads[1:])


def test_fused_segment_y_torch_backend_sums_in_chunks(monkeypatch):
    num_tokens, dim = 200, 8
    token_indices, y, weights = _routes(num_tokens, 8, dim, 0.5, torch.bfloat16, 0, device='cpu')
    # 300 routes per chunk, so the ~800 routes are split at token boundaries
    monkeypatch.setattr(permute_ops, '_SEGMENT_CHUNK_NUMEL', 300 * dim)
    lengths = torch.bincount(token_indices, minlength=num_tokens)
    chunks = permute_ops._token_chunks(lengths, token_indices.numel(), 300)
    assert len(chunks) > 1
    assert [c[0] for c in chunks[1:]] == [c[1] for c in chunks[:-1]]
    assert [c[2] for c in chunks[1:]] == [c[3] for c in chunks[:-1]]
    assert (chunks[0][0], chunks[-1][1], chunks[0][2], chunks[-1][3]) == (0, num_tokens, 0, token_indices.numel())

    out = fused_segment_y(token_indices, y, weights, num_tokens, 'torch')
    reference = _baseline(token_indices, y, weights, num_tokens)
    assert out.dtype == torch.bfloat16
    # fp32 accumulation: only the final bf16 rounding remains
    assert torch.all((out.double() - reference).abs() <= reference.abs() * 2 ** -8 + 1e-6)


def test_fused_segment_y_rejects_unknown_backends():
    token_indices, y, weights = _routes(16, 8, 32, 0.25, torch.bfloat16, 0, device='cpu')
    with pytest.raises(ValueError, match="Unknown backend"):
        fused_segment_y(token_indices, y, weights, 16, 'sequential')


@requires_cuda
@pytest.mark.parametrize("backend", ['torch', 'triton'])
def test_dynamic_qb_router_combines_with_either_backend(backend):
    bsz, seq_len, dim, num_experts = 2, 64, 96, 16
    router = DynamicQBRouter(dim, num_experts, 4).cuda()
    token_indices, y, weights = _routes(bsz * seq_len, num_experts, dim, 0.25, torch.bfloat16, 0)
    out = router.combine(y, weights, token_indices, bsz, seq_len, backend)
    assert out.shape == (bsz, seq_len, dim)
    baseline = _baseline(token_indices, y, weights, bsz * seq_len).to(torch.bfloat16).view(bsz, seq_len, dim)
    torch.testing.assert_close(out, baseline, rtol=1e-2, atol=1e-3)


@requires_cuda
@pytest.mark.parametrize("latent", [False, True])
def test_unfused_moe_backends_agree(latent):
    from xllm.modules import NormalizedMoE, NormalizedLatentMoE

    dim, results = 128, {}
    x = torch.randn(2, 256, dim, device='cuda', generator=torch.Generator(device='cuda').manual_seed(0))
    for backend in ('torch', 'triton'):
        torch.manual_seed(0)
        kwargs = dict(
            layer_id=0, model_dim=dim, expert_inter_dim=64, num_experts=16, num_activated_experts=4,
            num_shared_experts=1, expert_backend='torch', permutation_backend=backend,
            router_type='dynamic_qb', router_scaling_factor=2.5, apply_rmsnorm=True, init_mode='gaussian', init_std=0.02,
        )
        moe = (NormalizedLatentMoE(latent_dim=dim // 2, **kwargs) if latent else NormalizedMoE(**kwargs)).cuda()
        xi = x.clone().requires_grad_(True)
        out, aux_loss = moe(xi, None)
        assert aux_loss is None
        out.square().mean().backward()
        results[backend] = (out.detach(), xi.grad, moe.router.weight.grad, moe.router.bias.clone())
    for a, b in zip(results['triton'], results['torch']):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
