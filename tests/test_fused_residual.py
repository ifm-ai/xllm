"""Check the residuals of a fused block against plain addition and autograd."""
from types import SimpleNamespace

import pytest
import torch

from xllm.models.fused_blocks.residual import build_fused_residual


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
