import time
from dataclasses import fields, is_dataclass

import pytest
import torch

from tests.test_fused_block_grads import TOK, one_rank  # noqa: F401 (fixture)
from xllm.config import ModelConf, SlurmConf, TrainerConf
from xllm.models.build import build_model_fsdp2, get_model_cls, init_cache
from xllm.modules.fused_ops import ihc_read, ihc_sublayer_bwd, ihc_write, ihc_write_bwd, ihc_write_fwd
from xllm.modules.residual import build_residual, build_residual_read, build_residual_write, num_params_in_residual
from xllm.modules.residual.hc import IdentityHyperConnectionRead
from xllm.optim.muon_spec import split_muon_params
from xllm.utils import create_on_gpu

EPS = 1e-6
MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=64, num_dense_layers=0)
MOVA = dict(MOE, num_values=4, num_activated_values=2)
GEKKO = dict(arch='hybrid', efficient_attention_layer='gekko')
HARE = dict(arch='hybrid', efficient_attention_layer='hare')
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def ihc(dim, width, backend='torch'):
    read, write = build_residual('ihc', dim, width, 1, EPS, backend=backend)
    return read.to('cuda' if backend == 'triton' else 'cpu'), write


def torch_reference(read):
    ref, write = ihc(read.model_dim, read.width, backend='torch')
    ref.to(read.weight)
    ref.load_state_dict(read.state_dict())
    return ref, write


@torch.no_grad()
def randomize_gates(read):
    read.bias.normal_()
    read.scale.copy_(read.scale.new_tensor([1.0, -0.5]))


def rel_err(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def assert_grads_close(actual, expected):
    for grad, ref in zip(actual, expected, strict=True):
        err = rel_err(grad, ref)
        assert err < 1e-2, f"err={err:.6f}"


def assert_param_grads_close(grads, refs):
    assert grads.keys() == refs.keys()
    for name, ref in refs.items():
        assert (grads[name].float() - ref.float()).norm() <= 0.05 * ref.float().norm() + 1e-7, name


@pytest.mark.parametrize('branch', ['read', 'write', 'both'])
def test_ihc_gates_and_gradients(branch):
    read, write = ihc(16, 4)
    randomize_gates(read)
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
    assert not list(write.parameters())
    assert write not in read.modules()
    shapes = {k: tuple(v.shape) for k, v in modules.state_dict().items()}
    assert shapes == {'0.weight': (width * dim, 2 * width), '0.bias': (2 * width,), '0.scale': (2,)}
    assert sum(p.numel() for p in modules.parameters()) == num_params_in_residual('ihc', dim, width, 1)

    muon, specs, _, adamw = split_muon_params(modules)
    assert len(muon) == 1 and muon[0] is read.weight
    assert specs[0].fans((width * dim, 2 * width), per_block=True) == (2 * width, width * dim)
    assert len(adamw) == 2
    assert 'width=4' in repr(modules)


@requires_cuda
@pytest.mark.parametrize('length, D, dtype', [
    (64, 128, torch.float32), (64, 768, torch.float32),
    (64, 128, torch.bfloat16), (64, 768, torch.bfloat16),
    (150, 300, torch.bfloat16),  # 256 < T <= 512 and non-power-of-2 T, D.
    (500, 300, torch.float32),   # 512 < T <= 2048 and non-power-of-2 T, D.
    (2048, 1024, torch.bfloat16),  # Exercise the long-sequence backward tiles.
])
@pytest.mark.parametrize('expanded', [False, True])
def test_triton_matches_torch(length, D, dtype, expanded):
    read, write = ihc(D, 4, backend='triton')
    read.to(dtype)
    randomize_gates(read)
    shape = (2, length, 1 if expanded else 4, D)
    streams = torch.randn(shape, device='cuda', dtype=dtype)
    go = torch.randn(shape, device='cuda', dtype=dtype).expand(2, length, 4, D)
    y = torch.randn(2, length, D, device='cuda', dtype=dtype)
    gx = torch.randn_like(y)

    def run(read, write):
        s = streams.clone().requires_grad_(True)
        si = s.expand(2, length, 4, D) if expanded else s
        yi = y.detach().clone().requires_grad_(True)
        x = read(si)
        assert write.read_state is not None
        out = write(yi, si)
        assert write.read_state is None
        grads = torch.autograd.grad([x, out], (s, yi, *read.parameters()), [gx, go])
        return x, out, grads

    tx, tout, tgrads = run(read, write)
    ex, eout, egrads = run(*torch_reference(read))
    rtol, atol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(tx.float(), ex.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(tout.float(), eout.float(), rtol=rtol, atol=atol)
    assert_grads_close(tgrads, egrads)


@pytest.mark.parametrize('backend', ['torch', pytest.param('triton', marks=requires_cuda)])
def test_read_and_write_must_alternate(backend):
    read, write = ihc(128, 4, backend=backend)
    streams, other = torch.randn(2, 2, 16, 4, 128, device=read.weight.device)
    y = torch.randn(2, 16, 128, device=read.weight.device)
    with pytest.raises(RuntimeError, match='needs the gates'):
        write(y, streams)
    read(streams)
    with pytest.raises(RuntimeError, match='read again'):
        read(streams)
    with pytest.raises(RuntimeError, match='needs the gates'):
        write(y, other)


@requires_cuda
@pytest.mark.parametrize('branch', ['read', 'write'])
def test_triton_partial_branch_grads(branch):
    read, write = ihc(300, 4, backend='triton')
    randomize_gates(read)
    streams = torch.randn(2, 150, 4, 300, device='cuda')
    y = torch.randn(2, 150, 300, device='cuda')
    gx, go = torch.randn_like(y), torch.randn_like(streams)

    def run(read, write):
        s = streams.clone().requires_grad_(True)
        yi = y.clone().requires_grad_(True)
        h, out = read(s), write(yi, s)
        if branch == 'read':
            return torch.autograd.grad(h, (s, *read.parameters()), gx)
        return torch.autograd.grad(out, (s, yi, *read.parameters()), go)

    assert_grads_close(run(read, write), run(*torch_reference(read)))


@requires_cuda
def test_ihc_write_noncontiguous():
    base = torch.randn(2, 16, 1, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    streams = base.expand(2, 16, 4, 128)
    b = torch.randn(2, 4, 16, device='cuda').transpose(1, 2).requires_grad_()
    y = torch.randn(2, 128, 16, device='cuda', dtype=base.dtype).transpose(1, 2).requires_grad_()
    assert all(not t.is_contiguous() for t in (streams, b, y))

    out = ihc_write(streams, b, y)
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

    h, db, dy = ihc_sublayer_bwd(go, x, a, b, y, lo=lo)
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
    assert torch.equal(dy, ihc_write_bwd(go, b, y)[1])


@requires_cuda
def test_backward_runs_beside_other_kernels():
    read, write = ihc(1024, 4, backend='triton')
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


@requires_cuda
def test_double_backward_raises():
    read, write = ihc(128, 4, backend='triton')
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


def test_hc_backend():
    assert conf().hc_backend == 'triton'
    assert conf(hc_backend='torch').hc_backend == 'torch'
    with pytest.raises(AssertionError, match='hc_backend'):
        conf(hc_backend='unknown')

    read, _ = ihc(16, 4)
    streams = torch.randn(2, 5, 4, 16)
    args = (streams, read.weight, read.bias, read.scale, read.eps)
    h, b, write_to = ihc_read(*args, backend='torch')
    assert write_to is streams
    with pytest.raises(AssertionError, match='CUDA'):
        ihc_read(*args)
    with pytest.raises(ValueError, match='backend'):
        ihc_read(*args, backend='unknown')
    with pytest.raises(ValueError, match='backend'):
        ihc_write(write_to, b, h, backend='unknown')


@pytest.mark.parametrize('kwargs', [
    dict(residual_stream_width=1), dict(residual_stream_width=2), dict(residual_heads=None), dict(residual_heads=4),
    dict(residual_func='base'), dict(ddp_backend='fsdp1'), dict(recompute_stream=0), dict(recompute_stream=-2)])
def test_config_refuses(kwargs):
    conf()
    with pytest.raises(AssertionError):
        conf(**kwargs)


@pytest.mark.parametrize('kwargs', [dict(hc_backend='torch'), dict(GEKKO, **MOE), dict(GEKKO, **MOVA), HARE])
def test_config_refuses_fused_ihc(kwargs):
    with pytest.raises(AssertionError, match='Fused iHC'):
        conf(fused_block=True, **kwargs)


def test_config_refuses_model_parallel():
    args = {f.name: f.type() for f in fields(TrainerConf) if is_dataclass(f.type)}
    args.update(slurm=SlurmConf(), model=conf())
    TrainerConf(**args)
    with pytest.raises(AssertionError, match='ihc does not support model parallel'):
        TrainerConf(**args, model_parallel_size=2)


def loss_and_grads(cfg, noise=0.0, shape=(2, 64)):
    torch.manual_seed(0)
    with create_on_gpu():
        model = get_model_cls(cfg.arch)(cfg, TOK)
    model = model.cuda().bfloat16().train()
    for m in model.modules():
        if isinstance(m, IdentityHyperConnectionRead):
            assert m.backend == cfg.hc_backend
    if noise:
        model.embed.register_forward_hook(
            lambda module, args, out: (out.float() * (1 + noise * torch.randn_like(out.float()).sign())).to(out.dtype))
    tokens = torch.randint(3, 256, shape, device='cuda', generator=torch.Generator('cuda').manual_seed(1))
    loss = model(tokens, multi_segments=False, targets=tokens.roll(-1, 1))[0].float().mean()
    loss.backward()
    return model, tokens, loss.item(), {n: p.grad for n, p in model.named_parameters()}


def assert_same_up_to_rounding(grads, ref_grads, noisy_grads):
    """The bias and scale gradients cancel over the tokens. Compare them with how far one BF16 rounding of the
    embedding moves them."""
    assert grads.keys() == ref_grads.keys()
    for name, ref in ref_grads.items():
        err, floor = (rel_err(g[name], ref) for g in (grads, noisy_grads))
        limit = max(0.05, 3 * floor) if name.endswith(('res_read.bias', 'res_read.scale')) else 0.05
        assert err < limit, f"{name}: err={err:.4f} floor={floor:.4f}"


@requires_cuda
@pytest.mark.usefixtures('one_rank')
@pytest.mark.parametrize('kwargs', [{**a, **e} for a in ({}, GEKKO, HARE) for e in ({}, MOE, MOVA)], ids=lambda kw: '-'.join(
    [kw.get('efficient_attention_layer', 'transformer'), 'mova' if 'num_values' in kw else 'moe' if 'num_experts' in kw else 'dense']))
def test_blocks(kwargs):
    model, tokens, loss, grads = loss_and_grads(conf(**kwargs))
    assert model.num_parameters()[0] == sum(p.numel() for p in model.parameters())
    gates = {n: g for n, g in grads.items() if '.res_read.' in n or '.res_write.' in n}
    assert len(gates) == 2 * 2 * 3
    assert all(g is not None and g.isfinite().all() and g.any() for g in gates.values())

    _, _, _, noisy_grads = loss_and_grads(conf(**kwargs), noise=2 ** -8)
    for extra in (dict(hc_backend='torch'), dict(layerwise_ckpt=True)):
        _, _, other_loss, other_grads = loss_and_grads(conf(**kwargs, **extra))
        assert other_loss == pytest.approx(loss, rel=1e-3)
        assert_same_up_to_rounding({n: other_grads[n] for n in gates}, gates, noisy_grads)

    model.eval()
    with torch.no_grad():
        plain = model(tokens, multi_segments=False)[0].float()
        cached = model(tokens, multi_segments=False, cache=init_cache(model))[0].float()
    torch.testing.assert_close(cached, plain, rtol=0.02, atol=1e-2)


@requires_cuda
@pytest.mark.usefixtures('one_rank')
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
    ihc_params = {p for read in reads for p in read.parameters()}
    layer_params = {p.sharded_param for layer in model.layers for p in layer._get_fsdp_state()._fsdp_param_group.fsdp_params}
    assert ihc_params <= layer_params
    assert all(isinstance(p, DTensor) and p.dtype == torch.float32 for p in ihc_params)

    seen = []

    def check(read, args):
        assert all(p.dtype == torch.bfloat16 and not isinstance(p, DTensor) for p in read.parameters())
        seen.append(read)

    for read in reads:
        read.register_forward_pre_hook(check)
    tokens = torch.randint(3, 256, (1, 64), device='cuda')
    model(tokens, multi_segments=False, targets=tokens.roll(-1, 1))[0].float().mean().backward()
    assert len(seen) == 2 * len(reads)
    for p in ihc_params:
        grad = p.grad.to_local()
        assert grad.dtype == torch.float32 and torch.isfinite(grad).all() and grad.norm() > 0
