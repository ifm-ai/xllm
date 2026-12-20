"""Check the residuals of a fused block against plain addition and autograd."""
from types import SimpleNamespace

import pytest
import torch

from tests.ihc_utils import assert_grads_close, rel_err, requires_cuda
from xllm.models.fused_blocks.residual import build_fused_residual, build_residual_state
from xllm.modules.residual import build_residual


@pytest.mark.parametrize('kind', ['base', 'ortho'])
def test_fused_residual_addition(kind):
    # The existing fused Ortho path also uses plain addition.
    attn_res, ffn_res = build_fused_residual(SimpleNamespace(residual_func=kind), layer_id=0)
    x = torch.linspace(-1, 1, 24).reshape(2, 3, 4).requires_grad_()
    mid = x + x.square()
    expected = mid + mid.sin()
    grad = torch.linspace(1, 2, x.numel()).reshape_as(x)
    dx, = torch.autograd.grad(expected, x, grad)

    with torch.no_grad():
        h, ctx = attn_res.read_fwd(x, None, None, None, None)
        streams, attn_saved = attn_res.write_fwd(h.square(), ctx)
        h, ctx = ffn_res.read_fwd(streams, None, None, None, None)
        out, ffn_saved = ffn_res.write_fwd(h.sin(), ctx)
        torch.testing.assert_close(out, expected)

        ffn_h, ffn_ctx = ffn_res.recover(ffn_saved, None)
        torch.testing.assert_close(ffn_h, mid)
        attn_h, attn_ctx = attn_res.recover(attn_saved, None)
        torch.testing.assert_close(attn_h, x)
        dy, ffn_ctx = ffn_res.write_bwd(grad, ffn_ctx)
        dmid, *param_grads = ffn_res.read_bwd(dy * ffn_h.cos(), ffn_ctx)
        assert param_grads == [None, None, None]
        dy, attn_ctx = attn_res.write_bwd(dmid, attn_ctx)
        actual, *param_grads = attn_res.read_bwd(dy * (2 * attn_h), attn_ctx)
        torch.testing.assert_close(actual, dx)
        assert param_grads == [None, None, None]


def test_fused_ihc_layer_order():
    cfg = SimpleNamespace(residual_func='ihc', rmsnorm_eps=1e-6, stream_eps_scale=1)
    streams = torch.zeros(1, 2, 4, 8)
    state = build_residual_state('ihc', 2, 1, streams)
    for skipped in (build_fused_residual(cfg, layer_id=0)[1], build_fused_residual(cfg, layer_id=1)[0]):
        with pytest.raises(RuntimeError, match='consecutive layers'):
            skipped.read_fwd(streams, None, None, None, state)


@requires_cuda
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('recompute_stream', [1, 2, 8, -1])
@pytest.mark.parametrize('heads', [1, 4])
def test_fused_ihc(recompute_stream, dtype, heads):
    """Five layers of sines against the ordinary modules. Replay gives every h back bit for bit."""
    torch.manual_seed(0)
    x, grad = torch.randn(2, 2, 64, 4, 128, device='cuda', dtype=dtype)
    reads, writes = zip(*(build_residual('ihc', 128, 4, heads, 1e-6) for _ in range(10)))
    for read in reads:
        read.cuda()
        torch.nn.init.normal_(read.bias)
        torch.nn.init.normal_(read.scale)

    source = x.clone().requires_grad_()
    expected = source
    for read, write in zip(reads, writes):
        h, ctx = read(expected)
        expected = write(h.sin(), ctx)
    params = [p for read in reads for p in read.parameters()]
    expected_grads = torch.autograd.grad(expected, (source, *params), grad)

    replay = recompute_stream >= 1
    cfg = SimpleNamespace(residual_func='ihc', rmsnorm_eps=1e-6, stream_eps_scale=1)
    residuals = [residual for i in range(5) for residual in build_fused_residual(cfg, layer_id=i)]
    inputs, saved, grads = [], [], []
    with torch.no_grad():
        state = build_residual_state('ihc', 5, recompute_stream, x)
        streams = x
        for residual, read in zip(residuals, reads):
            h, ctx = residual.read_fwd(streams, read.weight, read.bias, read.scale, state)
            inputs.append(h)
            streams, tensors = residual.write_fwd(h.sin(), ctx)
            saved.append(tensors)
        while residuals:
            pair = [residuals.pop(), residuals.pop()]  # the FFN and the attention of a block
            recovered = [residual.recover(saved.pop(), state) for residual in pair]
            for residual, (h, ctx) in zip(pair, recovered):
                assert rel_err(h, inputs.pop()) <= (0 if replay else 1e-3)
                dy, ctx = residual.write_bwd(grad, ctx)
                grad, *param_grads = residual.read_bwd(dy * h.cos(), ctx)
                grads = [*param_grads, *grads]
    # Inversion carries the rounding error of BF16 streams into the next write, so its forward is another one.
    if replay or dtype == torch.float32:
        assert torch.equal(streams, expected)
        assert_grads_close((grad, *grads), expected_grads, rtol=1e-3)
