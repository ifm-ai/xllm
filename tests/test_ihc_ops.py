"""Exercise iHC operators directly, without building a model or residual module."""
import pytest
import torch

from tests.ihc_utils import assert_grads_close, rel_err, requires_cuda
from xllm.modules.fused_ops import (
    IHCWriteContext, ihc_read, ihc_recompute_h, ihc_read_bwd, ihc_read_fwd, ihc_write, ihc_write_bwd, ihc_write_fwd
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_operator_backend():
    args = (torch.randn(2, 5, 4, 16), torch.randn(64, 8), torch.randn(8), torch.randn(2), 1e-6)
    h, ctx = ihc_read(*args, backend='torch')
    assert ctx.streams is args[0]
    with pytest.raises(AssertionError, match='CUDA'):
        ihc_read(*args)
    with pytest.raises(ValueError, match='backend'):
        ihc_read(*args, backend='unknown')
    with pytest.raises(ValueError, match='backend'):
        ihc_write(h, ctx._replace(backend='unknown'))


@pytest.mark.parametrize('backend, B, S, D, dtype', [
    ('torch', 2, 16, 128, torch.float32),
    *(pytest.param('triton', *shape, dtype, marks=requires_cuda)
      for shape in ((2, 16, 128), (2, 1000, 300), (1, 32768, 512)) for dtype in (torch.float32, torch.bfloat16)),
])
def test_read_write_gradients(backend, B, S, D, dtype):
    """Both the gates and y depend on the same input streams."""
    device = 'cuda' if backend == 'triton' else 'cpu'
    streams = torch.randn(B, S, 4, D, device=device).to(dtype).requires_grad_()
    weight = torch.empty(4 * D, 8, device=device).normal_(std=(4 * D) ** -0.5).requires_grad_()
    bias = torch.randn(8, device=device, requires_grad=True)
    scale = torch.tensor([1.0, -0.5], device=device, requires_grad=True)
    inputs = (streams, weight, bias, scale)
    h, ctx = ihc_read(*inputs, eps=1e-6, backend=backend)
    out = ihc_write(h.sin(), ctx)

    # Normalizing before the projection changes the FP32 rounding order.
    ref_inputs = tuple(t.detach().double().requires_grad_() for t in inputs)
    x, w, offset, alpha = ref_inputs
    normalized = torch.nn.functional.rms_norm(x.flatten(-2), (4 * D,), eps=1e-6)
    gates = (normalized @ w).unflatten(-1, (2, 4))
    a, b_ref = (gates * alpha[:, None] + offset.view(2, 4)).sigmoid().unbind(-2)
    h_ref = torch.einsum('blm,blmd->bld', a, x)
    ref = x + 2 * b_ref.unsqueeze(-1) * h_ref.sin().unsqueeze(-2)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, inputs, grad)
    expected = torch.autograd.grad(ref, ref_inputs, grad.double())
    if backend == 'torch':
        limit, param_limit = 1e-5, 1e-5
    elif dtype == torch.float32:
        limit, param_limit = 1e-3, 2e-2  # without its normalization term dX would be off by 0.3% to 1%
    else:
        limit, param_limit = 1e-2, 5e-2  # the bias and scale gradients cancel over the tokens
    assert rel_err(out, ref) < limit
    assert rel_err(actual[0], expected[0]) < limit
    assert_grads_close(actual[1:], expected[1:], rtol=param_limit)


@pytest.mark.parametrize('backend', ['torch', pytest.param('triton', marks=requires_cuda)])
@pytest.mark.parametrize('heads, dim, dtype, length', [
    (1, 32, torch.float32, 53), (3, 37, torch.float32, 53), (4, 128, torch.bfloat16, 53),
    # Partial token tiles with full and partial head tiles.
    (3, 160, torch.bfloat16, 2049), (4, 192, torch.bfloat16, 8193),
    (2, 128, torch.float32, 8193), (2, 257, torch.float32, 8193),
])
def test_independent_heads(backend, heads, dim, dtype, length):
    """Each head is one single-head iHC. The sublayer mixes features across the head boundaries."""
    device = 'cuda' if backend == 'triton' else 'cpu'
    x = torch.randn(2, length, 4, heads * dim, device=device, dtype=dtype, requires_grad=True)
    w = torch.empty(heads * 4 * dim, 8, device=device).normal_(std=(4 * dim) ** -0.5).requires_grad_()
    bias = torch.randn(heads, 8, device=device, requires_grad=True)
    scale = torch.randn(heads, 2, device=device, requires_grad=True)
    inputs = (x, w, bias, scale)

    h, ctx = ihc_read(*inputs, eps=1e-6, backend=backend)
    assert ctx.b.shape == (2, length, heads, 4)
    out = ihc_write(h.roll(dim, -1), ctx)

    reads = [ihc_read(xi, wi, bi, si, eps=1e-6, backend=backend)
             for xi, wi, bi, si in zip(x.chunk(heads, -1), w.chunk(heads), bias, scale, strict=True)]
    ref_h = torch.cat([hi for hi, _ in reads], -1)
    ref_y = ref_h.roll(dim, -1).chunk(heads, -1)
    ref = torch.cat([ihc_write(yi, ci) for yi, (_, ci) in zip(ref_y, reads, strict=True)], -1)
    torch.testing.assert_close(h, ref_h)
    torch.testing.assert_close(out, ref)
    go = torch.randn_like(out)
    actual = torch.autograd.grad(out, inputs, go)
    expected = torch.autograd.grad(ref, inputs, go)
    assert_grads_close(actual, expected, rtol=1e-5)


@pytest.mark.parametrize('heads, scales', [(3, 3), (2, 4), (0, 0)])
def test_invalid_head_layout(heads, scales):
    with pytest.raises(ValueError, match='iHC'):
        ihc_read(torch.randn(7, 4, 16), torch.randn(64, 8), torch.randn(heads, 8),
                 torch.randn(scales, 2), 1e-6, backend='torch')


@requires_cuda
def test_ihc_write_noncontiguous():
    base = torch.randn(2, 16, 1, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    streams = base.expand(2, 16, 4, 128)
    b = torch.randn(2, 4, 16, device='cuda').transpose(1, 2).requires_grad_()
    y = torch.randn(2, 128, 16, device='cuda', dtype=base.dtype).transpose(1, 2).requires_grad_()
    assert all(not t.is_contiguous() for t in (streams, b, y))

    out = ihc_write(y, IHCWriteContext(streams, b, 'triton'))
    ref = (streams.float() + b.unsqueeze(-1) * y.float().unsqueeze(-2)).to(streams.dtype)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    go = torch.randn_like(out)
    inputs = (base, b, y)
    assert_grads_close(torch.autograd.grad(out, inputs, go), torch.autograd.grad(ref, inputs, go))


@requires_cuda
@pytest.mark.parametrize('T, D', [(64, 128), (150, 300), (2048, 1536)])
@pytest.mark.parametrize('shared', [False, True])
def test_write_and_undo_round_trip(T, D, shared):
    """x + lo carries the write in about FP32, and undoing it recovers the streams before it."""
    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device='cuda').to(dtype)

    original = rand(T, 4, D, dtype=torch.float32)
    x = original.bfloat16()
    lo = original - x.float()
    y = rand(T, D)
    a, b = rand(T, 4, dtype=torch.float32).sigmoid(), 2 * rand(T, 4, dtype=torch.float32).sigmoid()
    go = rand(T, 1 if shared else 4, D).expand(T, 4, D)
    expected_h = (a.unsqueeze(-1) * x.float()).sum(1)
    after = original + b.unsqueeze(-1) * y.float().unsqueeze(-2)

    ihc_write_fwd(x, b, y, lo=lo, out=x)
    assert rel_err(x, after.bfloat16()) < 1e-4 and rel_err(x.float() + lo, after) < 3e-5

    before = ihc_write_fwd(x, -b, y, lo=lo)
    h, (db, dy) = ihc_recompute_h(before, a), ihc_write_bwd(go, b, y)
    x = before
    assert rel_err(x.float() + lo, original) < 3e-5
    assert rel_err(h, expected_h) < 3e-3
    assert rel_err(db, (go.float() * y.float().unsqueeze(1)).sum(-1)) < 1e-5
    # Different FP32 summation orders can round to adjacent BF16 values.
    # Bound the final rounding and the four products' accumulation error separately.
    terms = b.unsqueeze(-1) * go.float()
    expected_dy = terms.sum(1)
    error = 0.5 * torch.finfo(y.dtype).eps * expected_dy.abs()
    error += 8 * torch.finfo(terms.dtype).eps * terms.abs().sum(1)
    assert ((dy.float() - expected_dy).abs() <= error).all()


@requires_cuda
@pytest.mark.parametrize('T, D, heads', [(64, 128, 1), (2048, 1536, 1), (513, 300, 3), (16386, 514, 2)])
def test_recompute_h_and_inplace_backward(T, D, heads):
    """ihc_recompute_h repeats the bits of the read's h. The read backward gives the same bits in place."""
    x, go = torch.randn(2, T, 4, D, device='cuda', dtype=torch.bfloat16)
    y, dh = torch.randn(2, T, D, device='cuda', dtype=torch.bfloat16)
    weight = torch.empty(4 * D, 8, device='cuda').normal_(std=(4 * D // heads) ** -0.5)
    shape = () if heads == 1 else (heads,)
    scale = torch.tensor([1.0, -0.5], device='cuda').expand(*shape, 2).contiguous()
    h, cache = ihc_read_fwd(x, weight, torch.randn(*shape, 8, device='cuda'), scale, 1e-6)
    assert torch.equal(ihc_recompute_h(x, cache.a), h)
    if heads > 1:
        # A different stream stride can round the RMS reduction differently. Compare writes with the same gates.
        parts = zip(x.chunk(heads, -1), cache.b.unbind(-2), y.chunk(heads, -1), strict=True)
        writes = [ihc_write_fwd(xi.contiguous(), bi.contiguous(), yi.contiguous()) for xi, bi, yi in parts]
        assert torch.equal(ihc_write_fwd(x, cache.b, y), torch.cat(writes, -1))
    db, _ = ihc_write_bwd(go, cache.b, y)

    expected = ihc_read_bwd(dh, db, go, x, weight, scale, cache)
    dx, *grads = ihc_read_bwd(dh, db, go, x, weight, scale, cache, inplace=True)
    assert dx is go
    assert all(torch.equal(*pair) for pair in zip((dx, *grads), expected, strict=True))
    with pytest.raises(ValueError, match='contiguous'):
        ihc_read_bwd(dh, db, y.unsqueeze(1).expand(T, 4, D), x, weight, scale, cache, inplace=True)


@requires_cuda
def test_raw_ihc_strides():
    # Slicing the feature dimension leaves the full stream stride on each rank.
    view = torch.randn(32, 4, 256, device='cuda').chunk(2, dim=-1)[0]
    x = view.contiguous()
    w = torch.randn(512, 8, device='cuda') / 512 ** 0.5
    args = w, torch.zeros(8, device='cuda'), torch.ones(2, device='cuda'), 1e-6
    h, cache = ihc_read_fwd(x, *args)
    assert torch.equal(h, ihc_read(view, *args)[0])
    y = torch.randn(128, 32, device='cuda').t()
    with pytest.raises(ValueError, match='contiguous'):
        ihc_read_fwd(view, *args)
    with pytest.raises(ValueError, match='contiguous'):
        ihc_recompute_h(view, cache.a)
    with pytest.raises(ValueError, match='contiguous'):
        ihc_write_fwd(x, cache.b, y)
    for name in ('lo', 'out'):
        with pytest.raises(ValueError, match='contiguous'):
            ihc_write_fwd(x, cache.b, h, **{name: view})
        with pytest.raises(ValueError, match=name):
            ihc_write_fwd(x, cache.b, h, **{name: h})
    with pytest.raises(ValueError, match='contiguous'):
        ihc_write_bwd(x, cache.b, y)
    with pytest.raises(ValueError, match='contiguous'):
        ihc_read_bwd(h, cache.b, view, x, w, args[2], cache, inplace=True)
    # Noncontiguous incoming gradients are still supported out of place.
    got = ihc_read_bwd(h, cache.b, view, x, w, args[2], cache)
    ref = ihc_read_bwd(h, cache.b, x, x, w, args[2], cache)
    assert all(torch.equal(a, b) for a, b in zip(got, ref, strict=True))
