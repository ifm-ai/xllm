"""iHC with an orthogonal write, residual_func ihc_ortho. The GPU-only packages are stood in for on CPU."""
import itertools

import pytest
import torch

import tests.health.helpers as helpers  # before any other xllm import
from xllm.modules.fused_ops import ihc_write
from xllm.modules.residual import build_residual, num_params_in_residual
from xllm.modules.residual.hc import IdentityHyperConnectionRead, OrthoIdentityHyperConnectionWrite
from xllm.modules.residual.hc.ihc import SPAN_RIDGE, span_rejection
from xllm.modules.residual.ortho import OrthoResidualWrite
from xllm.modules.rms_norm import GroupRMSNorm

EPS = 1e-6
DIM = 24


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def by_head(y, streams, heads):
    """(token, head, the head's slice of y [d], its slices of the streams [N, d]) for every token and head."""
    cols = torch.arange(y.shape[-1]).chunk(heads)
    for token, (head, c) in itertools.product(range(len(y)), enumerate(cols)):
        yield token, c, y[token, c], streams[token][:, c]


@pytest.mark.parametrize('heads', [1, 4])
def test_matches_the_ridge_projection(heads):
    streams = torch.randn(6, 4, DIM, dtype=torch.float64) + 2.0 * torch.randn(6, 1, DIM, dtype=torch.float64)
    y = torch.randn(6, DIM, dtype=torch.float64)
    expected = torch.empty_like(y)
    for token, cols, u, x in by_head(y, streams, heads):
        mean = x.mean(0)
        u = u - mean * (u @ mean) / (mean @ mean)
        dev = x - mean
        dev = dev - torch.outer(dev @ mean, mean) / (mean @ mean)
        basis, s, _ = torch.linalg.svd(dev.T, full_matrices=False)
        expected[token, cols] = u - basis @ (s ** 2 / (s ** 2 + SPAN_RIDGE * (mean @ mean)) * (basis.T @ u))
    torch.testing.assert_close(span_rejection(y, streams, heads, eps=0.0), expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize('heads', [1, 4])
def test_nothing_in_the_streams_is_rescaled(heads):
    """Without the ridge every stream, and every read of them, grows by exactly what is added to it."""
    streams = torch.randn(6, 4, DIM, dtype=torch.float64) + 2.0 * torch.randn(6, 1, DIM, dtype=torch.float64)
    y = torch.randn(6, DIM, dtype=torch.float64) + streams[:, 0] - 3.0 * streams[:, 2]
    a, b = torch.rand(2, 4, dtype=torch.float64)
    out = span_rejection(y, streams, heads, eps=0.0, ridge=1e-12)
    for _, _, u, x in by_head(out, streams, heads):
        new = x + torch.outer(b, u)
        torch.testing.assert_close(new.square().sum(-1), x.square().sum(-1) + b ** 2 * (u @ u), rtol=1e-10, atol=0)
        torch.testing.assert_close((a @ new).square().sum(), (a @ x).square().sum() + (a @ b) ** 2 * (u @ u), rtol=1e-10, atol=0)


@pytest.mark.parametrize('heads', [1, 4])
def test_equal_streams_give_the_ortho_residual(heads, monkeypatch):
    monkeypatch.setattr(GroupRMSNorm, 'forward', helpers.cpu_rms_norm_forward)
    stream, y = torch.randn(2, 3, DIM), torch.randn(2, 3, DIM)
    out = span_rejection(y, stream.unsqueeze(-2).expand(-1, -1, 4, -1), heads, EPS)
    s, u = stream.unflatten(-1, (heads, -1)), y.unflatten(-1, (heads, -1))
    size = s.square().sum(-1, keepdim=True) + EPS * s.shape[-1]
    assert torch.equal(out, (u - s * ((u * s).sum(-1, keepdim=True) / size)).flatten(-2))
    torch.testing.assert_close(out, OrthoResidualWrite(DIM, heads, EPS)(y, stream) - stream, rtol=0, atol=1e-6)  # FP32


def test_zero_streams_pass_the_output_through():
    y = torch.randn(2, 3, DIM)
    assert torch.equal(span_rejection(y, torch.zeros(2, 3, 4, DIM), 4, EPS), y)


def test_gradients():
    y = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    streams = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda y, streams: span_rejection(y, streams, 2, EPS), (y, streams))


@pytest.mark.parametrize('heads', [1, 4])
def test_write(heads):
    read, write = build_residual('ihc_ortho', DIM, 4, heads, EPS, backend='torch')
    assert isinstance(read, IdentityHyperConnectionRead) and isinstance(write, OrthoIdentityHyperConnectionWrite)
    assert not list(write.parameters())
    assert num_params_in_residual('ihc_ortho', DIM, 4, heads) == sum(p.numel() for p in read.parameters())
    with torch.no_grad():
        read.bias.normal_()
    streams, y = torch.randn(2, 3, 4, DIM), torch.randn(2, 3, DIM)
    _, ctx = read(streams)
    assert torch.equal(write(y, ctx), ihc_write(span_rejection(y, streams, heads, EPS), ctx))
    with pytest.raises(TypeError, match='context returned by its read'):
        write(y, streams)
