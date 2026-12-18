import contextlib
import datetime
import time
import types
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from xllm.config import ModelConf
from xllm.distributed import destroy_model_parallel, initialize_model_parallel
from xllm.models.build import build_model_fsdp2, get_model_cls, init_cache
from xllm.modules.residual import build_residual, build_residual_read, build_residual_write, num_params_in_residual
from xllm.modules.residual.hc import IdentityHyperConnectionRead
from xllm.optim.muon_spec import split_muon_params
from xllm.utils import create_on_gpu

EPS = 1e-6
TOK = types.SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=64, num_dense_layers=0)
MOVA = dict(MOE, num_values=4, num_activated_values=2)
GEKKO = dict(arch='hybrid', efficient_attention_layer='gekko')
HARE = dict(arch='hybrid', efficient_attention_layer='hare')


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def ihc(dim, width, backend='eager'):
    with mock.patch('xllm.modules.residual.hc.hc.get_model_parallel_world_size', return_value=1), \
            mock.patch('xllm.distributed.get_model_parallel_world_size', return_value=1):
        read, write = build_residual('ihc', dim, width, 1, EPS, backend=backend)
    assert read.backend == backend
    return read, write


def randomize(read, write):
    with torch.no_grad():
        read.bias.normal_()
        read.scale.copy_(read.scale.new_tensor([1.0, -0.5]))


@pytest.mark.parametrize('width', [2, 4])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_forward_and_backward(width, dtype):
    read, write = ihc(16, width)
    read.to(dtype)
    write.to(dtype)
    randomize(read, write)
    streams = torch.randn(2, 5, width, 16, dtype=dtype, requires_grad=True)
    y = torch.randn(2, 5, 16, dtype=dtype, requires_grad=True)

    x = read(streams)
    out = write(y, streams)
    assert x.shape == (2, 5, 16) and x.dtype == dtype
    assert out.shape == (2, 5, width, 16) and out.dtype == dtype
    assert x.isfinite().all() and out.isfinite().all()

    (x.float().sum() + out.float().sum()).backward()
    for tensor in (streams, y, *read.parameters(), *write.parameters()):
        assert tensor.grad is not None and tensor.grad.isfinite().all() and tensor.grad.any()


def test_known_gates():
    width = 4
    read, write = ihc(16, width)
    with torch.no_grad():
        read.weight.zero_()
        read.bias.copy_(torch.tensor([-1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0]))
    streams = torch.randn(2, 5, width, 16)
    y = torch.randn(2, 5, 16)

    a = torch.sigmoid(read.bias[:width])
    b = 2.0 * torch.sigmoid(read.bias[width:])
    torch.testing.assert_close(read(streams), (a.view(1, 1, width, 1) * streams).sum(dim=-2))
    torch.testing.assert_close(write(y, streams), streams + b.view(1, 1, width, 1) * y.unsqueeze(-2))


@pytest.mark.parametrize('branch', ['read', 'write', 'both'])
def test_ihc_gates_and_gradients(branch):
    read, write = ihc(16, 4)
    randomize(read, write)
    streams = torch.randn(2, 5, 4, 16, requires_grad=True)
    y = torch.randn(2, 5, 16, requires_grad=True)
    actual = read(streams), write(y, streams)

    # Reference with separate read and write projections and independent scales.
    v = torch.nn.functional.rms_norm(streams.flatten(-2), (64,), eps=EPS)
    pre = torch.sigmoid(read.scale[0] * (v @ read.weight[:, :4]) + read.bias[:4])
    post = torch.sigmoid(read.scale[1] * (v @ read.weight[:, 4:]) + read.bias[4:])
    expected = (torch.einsum('blm,blmd->bld', pre, streams),
                streams + 2 * post.unsqueeze(-1) * y.unsqueeze(-2))
    torch.testing.assert_close(actual, expected)
    inputs = (streams, y, read.weight, read.bias, read.scale)
    if branch == 'read':
        actual, expected = actual[:1], expected[:1]
        inputs = (streams, read.weight, read.bias, read.scale)
    elif branch == 'write':
        actual, expected = actual[1:], expected[1:]
    grads = tuple(torch.randn_like(t) for t in actual)
    actual_grads = torch.autograd.grad(actual, inputs, grads)
    torch.testing.assert_close(actual_grads, torch.autograd.grad(expected, inputs, grads))
    assert actual_grads[-1].ne(0).tolist() == [branch != 'write', branch != 'read']


def test_starts_near_a_plain_residual():
    read, write = ihc(64, 4)
    torch.testing.assert_close(read.bias[:4].sigmoid(), torch.full((4,), 0.25))
    torch.testing.assert_close(read.bias[4:], torch.zeros(4))
    x = torch.randn(2, 8, 64)
    streams = build_residual_write('repeat', 64, 4, None, None)(x)
    torch.testing.assert_close(read(streams), x, rtol=0.05, atol=0.05)
    torch.testing.assert_close(write(x, streams), 2 * streams, rtol=0.05, atol=0.05)


def test_embedding_and_output_streams():
    expand = build_residual_write('repeat', 16, 4, None, None)
    pool = build_residual_read('pool', 16, 4, None, None)
    emb = torch.randn(2, 5, 16)
    streams = expand(emb)
    torch.testing.assert_close(streams, emb.unsqueeze(-2).expand(-1, -1, 4, -1))
    torch.testing.assert_close(pool(streams), 4 * emb)


def test_registration():
    dim, width = 16, 4
    modules = torch.nn.ModuleList(ihc(dim, width))
    read, write = modules
    shapes = {k: tuple(v.shape) for k, v in modules.state_dict().items()}
    assert shapes == {'0.weight': (width * dim, 2 * width), '0.bias': (2 * width,), '0.scale': (2,)}
    assert sum(p.numel() for p in modules.parameters()) == num_params_in_residual('ihc', dim, width, 1)

    muon, specs, _, adamw = split_muon_params(modules)
    assert len(muon) == 1 and muon[0] is read.weight
    assert specs[0].fans((width * dim, 2 * width), per_block=True) == (2 * width, width * dim)
    assert len(adamw) == 2
    assert 'width=4' in repr(modules)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('length, D, dtype', [
    (64, 128, torch.float32), (64, 768, torch.float32),
    (64, 128, torch.bfloat16), (64, 768, torch.bfloat16),
    (150, 300, torch.bfloat16),  # 256 < T <= 512 and non-power-of-2 T, D.
    (500, 300, torch.float32),   # 512 < T <= 2048 and non-power-of-2 T, D.
    (2048, 1024, torch.bfloat16),  # Exercise the long-sequence backward tiles.
])
@pytest.mark.parametrize('expanded', [False, True])
def test_triton_matches_eager(length, D, dtype, expanded):
    read, write = ihc(D, 4)
    read, write = read.cuda().to(dtype), write.cuda().to(dtype)
    randomize(read, write)
    shape = (2, length, 1 if expanded else 4, D)
    streams = torch.randn(shape, device='cuda', dtype=dtype)
    go = torch.randn(shape, device='cuda', dtype=dtype).expand(2, length, 4, D)
    y = torch.randn(2, length, D, device='cuda', dtype=dtype)
    gx = torch.randn_like(y)

    def run(backend):
        s = streams.clone().requires_grad_(True)
        si = s.expand(2, length, 4, D) if expanded else s
        yi = y.detach().clone().requires_grad_(True)
        read.backend = backend
        x = read(si)
        assert write.read_state is not None
        out = write(yi, si)
        assert write.read_state is None
        grads = torch.autograd.grad([x, out], (s, yi, *read.parameters(), *write.parameters()), [gx, go])
        return x, out, grads

    tx, tout, tgrads = run('triton')
    ex, eout, egrads = run('eager')
    rtol, atol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(tx.float(), ex.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(tout.float(), eout.float(), rtol=rtol, atol=atol)
    for tg, eg in zip(tgrads, egrads):
        rel_err = (tg.float() - eg.float()).norm() / eg.float().norm().clamp_min(1e-12)
        assert rel_err < 1e-2, f"rel_err={rel_err:.6f} >= 1e-2"


@pytest.mark.parametrize('backend', ['eager', 'triton'])
def test_write_needs_its_read(backend):
    if backend == 'triton' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    device = 'cuda' if backend == 'triton' else 'cpu'
    read, write = ihc(128, 4, backend=backend)
    read, write = read.to(device), write.to(device)
    streams, other = torch.randn(2, 2, 16, 4, 128, device=device)
    y = torch.randn(2, 16, 128, device=device)
    with pytest.raises(RuntimeError, match='needs the gates'):
        write(y, streams)
    read(streams)
    with pytest.raises(RuntimeError, match='needs the gates'):
        write(y, other)


@pytest.mark.parametrize('backend', ['eager', 'triton'])
def test_read_twice_without_its_write_raises(backend):
    if backend == 'triton' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    device = 'cuda' if backend == 'triton' else 'cpu'
    read, write = ihc(128, 4, backend=backend)
    read, write = read.to(device), write.to(device)
    streams = torch.randn(2, 16, 4, 128, device=device)
    read(streams)
    with pytest.raises(RuntimeError, match='read again'):
        read(streams)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('branch', ['read', 'write', 'both'])
def test_triton_partial_branch_grads(branch):
    read, write = ihc(300, 4, backend='triton')
    read, write = read.cuda(), write.cuda()
    randomize(read, write)
    streams = torch.randn(2, 150, 4, 300, device='cuda')
    y = torch.randn(2, 150, 300, device='cuda')
    gx, go = torch.randn_like(y), torch.randn_like(streams)

    def run(backend):
        s = streams.clone().requires_grad_(True)
        yi = y.clone().requires_grad_(True)
        read.backend = backend
        h = read(s)
        out = write(yi, s)
        if branch == 'read':
            outs, grads, inputs = (h,), (gx,), (s, *read.parameters())
        elif branch == 'write':
            outs, grads, inputs = (out,), (go,), (s, yi, *read.parameters())
        else:
            outs, grads, inputs = (h, out), (gx, go), (s, yi, *read.parameters())
        return torch.autograd.grad(outs, inputs, grads)

    tgrads = run('triton')
    egrads = run('eager')
    for tg, eg in zip(tgrads, egrads):
        rel_err = (tg.float() - eg.float()).norm() / eg.float().norm().clamp_min(1e-12)
        assert rel_err < 1e-2, f"rel_err={rel_err:.6f} >= 1e-2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_ihc_write_noncontiguous():
    from xllm.modules.fused_ops import ihc_write
    base = torch.randn(2, 16, 1, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    streams = base.expand(2, 16, 4, 128)
    b_noncontig = torch.randn(2, 4, 16, device='cuda', dtype=torch.float32).transpose(1, 2).requires_grad_(True)
    y = torch.randn(2, 16, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    out = ihc_write(streams, b_noncontig, y)
    ref = (streams.float() + b_noncontig.unsqueeze(-1) * y.float().unsqueeze(-2)).to(streams.dtype)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)
    out.float().sum().backward()
    assert base.grad is not None and b_noncontig.grad is not None and y.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_backward_runs_beside_other_kernels():
    read, write = ihc(1024, 4, backend='triton')
    read, write = read.cuda(), write.cuda()
    streams = torch.randn(2, 4096, 4, 1024, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn(2, 4096, 1024, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    # Warm up Triton JIT compilation before timing concurrency against the side stream.
    h = read(streams)
    out = write(y, streams)
    torch.autograd.backward([h, out], [torch.ones_like(h), torch.ones_like(out)])
    streams.grad = y.grad = None
    for p in read.parameters():
        p.grad = None

    h = read(streams)
    out = write(y, streams)
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side_done = torch.cuda.Event()
    with torch.cuda.stream(side):
        torch.cuda._sleep(int(2e9))
        side_done.record()
    time.sleep(0.1)
    start = time.time()
    torch.autograd.backward([h, out], [torch.ones_like(h), torch.ones_like(out)])
    done = torch.cuda.Event()
    done.record()
    while not done.query() and time.time() - start < 10:
        time.sleep(0.001)
    elapsed = time.time() - start
    other_still_running = not side_done.query()
    torch.cuda.synchronize()
    assert elapsed < 0.5, f"backward waited {elapsed:.2f} s for a kernel on another stream"
    assert other_still_running, "side stream finished before backward completed"


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_double_backward_raises():
    read, write = ihc(128, 4, backend='triton')
    read, write = read.cuda(), write.cuda()
    streams = torch.randn(2, 16, 4, 128, device='cuda', requires_grad=True)
    y = torch.randn(2, 16, 128, device='cuda', requires_grad=True)
    read(streams)
    out = write(y, streams)
    grad, = torch.autograd.grad(out.sum(), read.weight, create_graph=True)
    with pytest.raises(RuntimeError):
        grad.sum().backward()


def conf(**kwargs):
    return ModelConf(**{**dict(
        arch='transformer', num_layers=2, model_dim=128, num_heads=4, num_kv_heads=2, head_dim=32, chunk_size=32,
        ffn_hidden_dim=256, swiglu=True, apply_rmsnorm=True, vocab_size=256, causal_attn_backend='flash',
        residual_func='ihc', residual_stream_width=4, residual_heads=1), **kwargs})


@pytest.mark.parametrize('kwargs', [
    dict(residual_stream_width=1), dict(residual_stream_width=2), dict(residual_heads=None), dict(residual_heads=4), dict(fused_block=True),
    dict(residual_func='base')])
def test_config_refuses(kwargs):
    conf()
    with pytest.raises(AssertionError):
        conf(**kwargs)


@pytest.fixture(scope='module')
def single_process():
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', store=dist.HashStore(), world_size=1, rank=0, timeout=datetime.timedelta(seconds=600))
    initialize_model_parallel(1, 1, 600)
    yield
    destroy_model_parallel()
    dist.destroy_process_group()


def loss_and_grads(cfg, backend='triton'):
    torch.manual_seed(0)
    with create_on_gpu():
        model = get_model_cls(cfg.arch)(cfg, TOK)
    model = model.cuda().bfloat16().train()
    for m in model.modules():
        if isinstance(m, IdentityHyperConnectionRead):
            m.backend = backend
    tokens = torch.randint(3, 256, (2, 64), device='cuda', generator=torch.Generator('cuda').manual_seed(1))
    no_fallback = mock.patch('xllm.modules.residual.hc.ihc._ihc_gates', side_effect=AssertionError('fallback'))
    with no_fallback if backend == 'triton' else contextlib.nullcontext():
        loss, aux_loss, _ = model(tokens, multi_segments=False, targets=tokens.roll(-1, 1))
    loss = loss.float().mean()
    (loss if aux_loss is None else loss + aux_loss).backward()
    return model, tokens, loss.item(), {n: p.grad for n, p in model.named_parameters()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.usefixtures('single_process')
@pytest.mark.parametrize('kwargs', [{**a, **e} for a in ({}, GEKKO, HARE) for e in ({}, MOE, MOVA)], ids=lambda kw: '-'.join(
    [kw.get('efficient_attention_layer', 'transformer'), 'mova' if 'num_values' in kw else 'moe' if 'num_experts' in kw else 'dense']))
def test_blocks(kwargs):
    model, tokens, loss, grads = loss_and_grads(conf(**kwargs))
    assert model.num_parameters()[0] == sum(p.numel() for p in model.parameters())
    gates = {n: g for n, g in grads.items() if '.res_read.' in n or '.res_write.' in n}
    assert len(gates) == 2 * 2 * 3
    assert all(g is not None and g.isfinite().all() and g.any() for g in gates.values())

    _, _, eager_loss, eager_grads = loss_and_grads(conf(**kwargs), backend='eager')
    assert eager_loss == pytest.approx(loss, rel=1e-3)
    for n, g in gates.items():
        if n.endswith('weight'):
            torch.testing.assert_close(eager_grads[n].float(), g.float(), rtol=0.05, atol=1e-2)

    _, _, ckpt_loss, ckpt_grads = loss_and_grads(conf(layerwise_ckpt=True, **kwargs))
    assert ckpt_loss == pytest.approx(loss, rel=1e-3)
    for n, g in gates.items():
        if n.endswith('weight'):
            torch.testing.assert_close(ckpt_grads[n].float(), g.float(), rtol=0.05, atol=1e-2)

    model.eval()
    with torch.no_grad():
        plain = model(tokens, multi_segments=False)[0].float()
        cached = model(tokens, multi_segments=False, cache=init_cache(model))[0].float()
    torch.testing.assert_close(cached, plain, rtol=0.02, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.usefixtures('single_process')
@pytest.mark.parametrize('kwargs', [{}, GEKKO, MOE], ids=['mha', 'gca', 'moe'])
def test_fsdp2_projection(kwargs):
    from torch.distributed.tensor import DTensor
    cfg = conf(layerwise_ckpt=True, **kwargs)
    model = build_model_fsdp2(cfg, 'bf16', 1, True, True, False, TOK)
    with create_on_gpu():
        plain = get_model_cls(cfg.arch)(cfg, TOK)
    assert model.state_dict().keys() == plain.state_dict().keys()
    del plain

    reads = [m for m in model.modules() if isinstance(m, IdentityHyperConnectionRead)]
    assert len(reads) == 2 * 2
    ihc_params = {p for r in reads for p in (*r.parameters(), *r._write.parameters())}
    layer_params = {p.sharded_param for layer in model.layers for p in layer._get_fsdp_state()._fsdp_param_group.fsdp_params}
    assert ihc_params <= layer_params
    assert all(isinstance(p, DTensor) and p.dtype == torch.float32 for p in ihc_params)

    seen = []

    def check(read, args):
        assert all(p.dtype == torch.bfloat16 and not isinstance(p, DTensor)
                   for p in (*read.parameters(), *read._write.parameters()))
        seen.append(read)

    for read in reads:
        read.register_forward_pre_hook(check)
    tokens = torch.randint(3, 256, (1, 64), device='cuda')
    with mock.patch('xllm.modules.residual.hc.ihc._ihc_gates', side_effect=AssertionError('fallback')):
        model(tokens, multi_segments=False, targets=tokens.roll(-1, 1))[0].float().mean().backward()
    assert len(seen) == 2 * len(reads)
    for p in ihc_params:
        grad = p.grad.to_local()
        assert grad.dtype == torch.float32 and torch.isfinite(grad).all() and grad.norm() > 0
