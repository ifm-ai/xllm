"""iHC with an orthogonal write, residual_func ihc_ortho. The GPU-only packages are stood in for on CPU."""
import itertools
from dataclasses import fields, is_dataclass

import pytest
import torch

import tests.health.helpers as helpers  # before any other xllm import
from tests.ihc_utils import requires_cuda
from tests.test_ihc import BLOCKS, block_id, conf, loss_and_grads, one_rank  # noqa: F401 (fixture)
from xllm.config import SlurmConf, TrainerConf
from xllm.modules.fused_ops import ihc_write
from xllm.modules.residual import build_residual, num_params_in_residual
from xllm.modules.residual.hc import (
    IdentityHyperConnectionRead, IdentityHyperConnectionWrite, OrthoIdentityHyperConnectionWrite
)
from xllm.modules.residual.hc.ihc import SPAN_RIDGE, span_rejection
from xllm.modules.residual.ortho import OrthoResidualWrite
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.optim.muon_spec import split_muon_params
from xllm.optim.roles import param_roles

EPS = 1e-6
DIM = 24
BRANCH_OUT = ('.wo.weight', '.fc2.weight')
MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=0)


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


@pytest.mark.parametrize('kwargs', [
    dict(residual_stream_width=1), dict(residual_heads=None), dict(residual_heads=3), dict(ddp_backend='fsdp1'),
    dict(fused_block=True)])
def test_config_refuses(kwargs):
    conf(residual_func='ihc_ortho')
    with pytest.raises(AssertionError):
        conf(residual_func='ihc_ortho', **kwargs)


def test_config_refuses_model_parallel():
    args = {f.name: f.type() for f in fields(TrainerConf) if is_dataclass(f.type)}
    args.update(slurm=SlurmConf(), model=conf(residual_func='ihc_ortho'))
    TrainerConf(**args)
    with pytest.raises(AssertionError, match='ihc does not support model parallel'):
        TrainerConf(**args, model_parallel_size=2)


@pytest.mark.parametrize('routing', [{}, MOE, dict(MOE, num_values=4, num_activated_values=2)], ids=['dense', 'moe', 'mova'])
def test_gates_get_gradients_on_cpu(routing, monkeypatch):
    monkeypatch.setattr(GroupRMSNorm, 'forward', helpers.cpu_rms_norm_forward)
    model = helpers.tiny_transformer(
        2, residual_func='ihc_ortho', residual_stream_width=4, residual_heads=2, hc_backend='torch', **routing)
    model.eval()(helpers.TOKENS, multi_segments=False)[0].float().square().mean().backward()
    gates = [p.grad for n, p in model.named_parameters() if '.res_read.' in n]
    assert len(gates) == 2 * 2 * 3
    assert all(g is not None and g.isfinite().all() and g.any() for g in gates)


def eval_loss_and_grads(branch_scale=1.0, residual_eps=None, **kwargs):
    """Loss of the eval logits and its gradients, with the gates moved off their start. The gradients of the scaled
    branch outputs are returned as those of the unscaled weights."""
    model = helpers.tiny_transformer(2, residual_stream_width=4, residual_heads=2, hc_backend='torch', **kwargs)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, IdentityHyperConnectionRead):
                m.bias.normal_()
                m.scale.fill_(1.0)
        for n, p in model.named_parameters():
            if n.endswith(BRANCH_OUT):
                p.mul_(branch_scale)
    for m in model.modules():
        if residual_eps is not None and isinstance(m, (IdentityHyperConnectionRead, IdentityHyperConnectionWrite)):
            m.eps = residual_eps
    logits = model.eval()(helpers.TOKENS, multi_segments=False)[0].float()
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), helpers.TARGETS.flatten())
    loss.backward()
    return loss, {n: p.grad * (branch_scale if n.endswith(BRANCH_OUT) else 1.0) for n, p in model.named_parameters()}


@pytest.mark.parametrize('residual_func', ['ihc', 'ihc_ortho'])
def test_embed_multiplier_is_the_branch_scale(residual_func, monkeypatch):
    """Complete(d)P's depth factor c as model.embed_multiplier = 1 / c: bit for bit the model whose branch outputs
    are scaled by c, because the read and the orthogonal write take the eps of the norms that read the streams."""
    monkeypatch.setattr(GroupRMSNorm, 'forward', helpers.cpu_rms_norm_forward)
    want_loss, want = eval_loss_and_grads(branch_scale=0.5, residual_func=residual_func)
    loss, grads = eval_loss_and_grads(residual_func=residual_func, embed_multiplier=2.0)
    assert torch.equal(loss, want_loss)
    assert [n for n in want if not torch.equal(grads[n], want[n])] == []
    _, grads = eval_loss_and_grads(residual_func=residual_func, embed_multiplier=2.0, residual_eps=EPS)
    assert any(not torch.equal(grads[n], want[n]) for n in want)


@pytest.mark.parametrize('residual_func', ['ihc', 'ihc_ortho'])
def test_only_muon_matrices_have_no_role(residual_func):
    model = helpers.tiny_transformer(2, residual_func=residual_func, residual_stream_width=4, residual_heads=2)
    muon = {id(p) for p in split_muon_params(model)[0]}
    roles = param_roles(model)
    assert {n for n, p in model.named_parameters() if roles[id(p)] is None} == \
        {n for n, p in model.named_parameters() if id(p) in muon}
    gates = [roles[id(p)] for n, p in model.named_parameters() if n.endswith(('res_read.bias', 'res_read.scale'))]
    assert gates == ['hidden_vector'] * 8


@requires_cuda
@pytest.mark.usefixtures('one_rank')
@pytest.mark.parametrize('kwargs', [*BLOCKS, pytest.param(dict(residual_heads=4), id='multi-head')], ids=block_id)
def test_blocks(kwargs):
    model, _, loss, grads = loss_and_grads(conf(residual_func='ihc_ortho', **kwargs))
    assert any(isinstance(m, OrthoIdentityHyperConnectionWrite) for m in model.modules())
    assert model.num_parameters()[0] == sum(p.numel() for p in model.parameters())
    gates = [g for n, g in grads.items() if '.res_read.' in n]
    assert len(gates) == 2 * 2 * 3
    assert loss == loss and all(g is not None and g.isfinite().all() and g.any() for g in gates)
