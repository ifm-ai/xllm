import itertools
import time
import weakref
from dataclasses import fields, is_dataclass

import pytest
import torch

from tests.ihc_utils import assert_grads_close, rel_err, requires_cuda
from tests.test_fused_block_grads import TOK, one_rank  # noqa: F401 (fixture)
from xllm.config import ModelConf, SlurmConf, TrainerConf
from xllm.models.build import build_model_fsdp2, get_model_cls, init_cache
from xllm.modules.residual import build_residual, build_residual_read, build_residual_write, num_params_in_residual
from xllm.modules.residual.hc import IdentityHyperConnectionRead
from xllm.optim.muon_spec import split_muon_params
from xllm.utils import create_on_gpu

EPS = 1e-6
MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=64, num_dense_layers=0)
MOVA = dict(MOE, num_values=4, num_activated_values=2)
GEKKO = dict(arch='hybrid', efficient_attention_layer='gekko')
HARE = dict(arch='hybrid', efficient_attention_layer='hare')
BLOCKS = [{**a, **e} for a in ({}, GEKKO, HARE) for e in ({}, MOE, MOVA)]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def block_id(kw):
    ffn = 'mova' if 'num_values' in kw else 'moe' if 'num_experts' in kw else 'dense'
    return f"{kw.get('efficient_attention_layer', 'transformer')}-{ffn}"


def ihc(dim, width, backend='torch', heads=1):
    read, write = build_residual('ihc', dim, width, heads, EPS, backend=backend)
    return read.to('cuda' if backend == 'triton' else 'cpu'), write


def torch_reference(read):
    ref, write = ihc(read.model_dim, read.width, backend='torch', heads=read.n_heads)
    ref.to(read.weight)
    ref.load_state_dict(read.state_dict())
    return ref, write


@torch.no_grad()
def randomize_gates(read):
    read.bias.normal_()
    read.scale.copy_(read.scale.new_tensor([1.0, -0.5]))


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
    h, ctx = read(streams)
    actual = h, write(y, context=ctx)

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
    h, ctx = read(streams)
    torch.testing.assert_close(h, x, rtol=0.05, atol=0.05)
    torch.testing.assert_close(write(x, ctx), 2 * streams, rtol=0.05, atol=0.05)


def test_embedding_and_output_streams():
    expand = build_residual_write('repeat', 16, 4, None, None)
    pool = build_residual_read('pool', 16, 4, None, None)
    emb = torch.randn(2, 5, 16)
    streams = expand(emb)
    torch.testing.assert_close(expand(emb, context=None), streams)
    torch.testing.assert_close(expand(emb, streams=None), streams)
    torch.testing.assert_close(streams, emb.unsqueeze(-2).expand(-1, -1, 4, -1))
    torch.testing.assert_close(pool(streams), (4 * emb, None))


@pytest.mark.parametrize('heads', [1, 4])
def test_registration(heads):
    dim, width = 16, 4
    modules = torch.nn.ModuleList(ihc(dim, width, heads=heads))
    read, write = modules
    assert not list(write.parameters())
    assert write not in read.modules()
    shapes = {k: tuple(v.shape) for k, v in modules.state_dict().items()}
    axis = () if heads == 1 else (heads,)
    assert shapes == {'0.weight': (width * dim, 2 * width), '0.bias': (*axis, 2 * width), '0.scale': (*axis, 2)}
    assert sum(p.numel() for p in modules.parameters()) == num_params_in_residual('ihc', dim, width, heads)
    assert read.n_heads == write.n_heads == heads
    assert read.head_dim == write.head_dim == dim // heads
    torch.testing.assert_close(read.bias.reshape(-1, 8)[:, :4].sigmoid(), torch.full((heads, 4), 0.25))

    muon, specs, _, adamw = split_muon_params(modules)
    assert len(muon) == 1 and muon[0] is read.weight
    assert len(specs[0].blocks(read.weight.shape)) == heads
    assert specs[0].fans(read.weight.shape, per_block=True) == (2 * width, width * dim // heads)
    assert len(adamw) == 2
    assert 'width=4' in repr(modules)


@requires_cuda
@pytest.mark.parametrize('length, D, dtype, heads', [
    (64, 128, torch.float32, 1), (64, 768, torch.float32, 1),
    (64, 128, torch.bfloat16, 1), (64, 768, torch.bfloat16, 1),
    (150, 300, torch.bfloat16, 1),  # 256 < T <= 512 and non-power-of-2 T, D.
    (500, 300, torch.float32, 1),   # 512 < T <= 2048 and non-power-of-2 T, D.
    (2048, 1024, torch.bfloat16, 1),  # Exercise the long-sequence backward tiles.
    (64, 128, torch.float32, 4), (150, 300, torch.bfloat16, 3),
])
@pytest.mark.parametrize('expanded', [False, True])
def test_triton_matches_torch(length, D, dtype, heads, expanded):
    read, write = ihc(D, 4, backend='triton', heads=heads)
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
        x, ctx = read(si)
        out = write(yi, ctx)
        grads = torch.autograd.grad([x, out], (s, yi, *read.parameters()), [gx, go])
        return x, out, grads

    tx, tout, tgrads = run(read, write)
    ex, eout, egrads = run(*torch_reference(read))
    rtol, atol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(tx.float(), ex.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(tout.float(), eout.float(), rtol=rtol, atol=atol)
    assert_grads_close(tgrads, egrads)


@pytest.mark.parametrize('kind', ['base', 'ortho'])
def test_plain_reads_keep_the_original_streams(kind):
    read, write = build_residual(kind, 16, 1, 1, EPS)
    streams = torch.randn(2, 5, 16)
    h, ctx = read(streams)
    assert h is ctx is streams
    if kind == 'base':
        torch.testing.assert_close(write(h, ctx), 2 * streams)


@pytest.mark.parametrize('kind, device', [('base', 'cpu'), pytest.param('ortho', 'cuda', marks=requires_cuda)])
def test_plain_write_keywords(kind, device):
    write = build_residual_write(kind, 64, 1, 1, EPS)
    y, ctx = torch.randn(2, 2, 5, 64, device=device)
    expected = write(y, ctx)
    torch.testing.assert_close(write(y, context=ctx), expected)
    torch.testing.assert_close(write(y, streams=ctx), expected)
    with pytest.raises(TypeError, match='context'):
        write(y, context=ctx, streams=ctx)


def test_abandoned_context():
    read = build_residual_read('ihc', 16, 4, 1, EPS, backend='torch')
    write = build_residual_write('ihc', 16, 4, 1, EPS)
    streams = torch.randn(2, 5, 4, 16)
    ref = weakref.ref(streams)
    h, ctx = read(streams)
    with pytest.raises(TypeError, match='context returned by its read'):
        write(h, streams)
    del streams, h, ctx
    assert ref() is None


@pytest.mark.parametrize('backend', ['torch', pytest.param('triton', marks=requires_cuda)])
def test_interleaved_residual_writes(backend):
    read, write = ihc(128, 4, backend=backend)
    randomize_gates(read)
    first, second = torch.randn(2, 2, 16, 4, 128, device=read.weight.device)
    h1, ctx1 = read(first)
    h2, ctx2 = read(second)
    out2 = write(h2, ctx2)
    out1 = write(h1, ctx1)
    for streams, out in ((first, out1), (second, out2)):
        h, ctx = read(streams)
        torch.testing.assert_close(out, write(h, ctx))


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
        h, ctx = read(s)
        out = write(yi, ctx)
        if branch == 'read':
            return torch.autograd.grad(h, (s, *read.parameters()), gx)
        return torch.autograd.grad(out, (s, yi, *read.parameters()), go)

    assert_grads_close(run(read, write), run(*torch_reference(read)))


@requires_cuda
def test_backward_runs_beside_other_kernels():
    read, write = ihc(1024, 4, backend='triton')
    streams = torch.randn(2, 4096, 4, 1024, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn(2, 4096, 1024, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    # Warm up Triton JIT compilation before timing concurrency against the side stream.
    h, ctx = read(streams)
    out = write(y, ctx)
    torch.autograd.backward([h, out], [torch.ones_like(h), torch.ones_like(out)])
    streams.grad = y.grad = None
    for p in read.parameters():
        p.grad = None

    h, ctx = read(streams)
    out = write(y, ctx)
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
    _, ctx = read(streams)
    out = write(y, ctx)
    grad, = torch.autograd.grad(out.sum(), read.weight, create_graph=True)
    with pytest.raises(RuntimeError):
        grad.sum().backward()


def conf(**kwargs):
    return ModelConf(**{**dict(
        arch='transformer', num_layers=2, model_dim=128, num_heads=4, num_kv_heads=2, head_dim=32, chunk_size=32,
        ffn_hidden_dim=256, swiglu=True, apply_rmsnorm=True, vocab_size=256, causal_attn_backend='flash',
        residual_func='ihc', residual_stream_width=4, residual_heads=1), **kwargs})


@requires_cuda
@pytest.mark.usefixtures('one_rank')
@torch.no_grad()
def test_retry_after_invalid_kv_cache():
    cfg = conf()
    with create_on_gpu():
        model = get_model_cls(cfg.arch)(cfg, TOK)
    model.cuda().bfloat16().eval()
    tokens = torch.randint(3, 256, (1, 64), device='cuda')
    expected = model(tokens, multi_segments=False)[0]
    _, _, cache = model(tokens, multi_segments=False, cache=init_cache(model))
    # Attention fails between the residual read and write when the batch size changes.
    with pytest.raises(RuntimeError, match='Sizes of tensors must match'):
        model(tokens.repeat(2, 1), multi_segments=False, cache=cache)
    actual = model(tokens, multi_segments=False)[0]
    torch.testing.assert_close(actual, expected)


def test_residual_heads_are_independent_of_attention_heads():
    cfg = conf(residual_heads=8, hc_backend='torch')
    model = get_model_cls(cfg.arch)(cfg, TOK)
    reads = [m for m in model.modules() if isinstance(m, IdentityHyperConnectionRead)]
    assert len(reads) == 2 * cfg.num_layers
    assert all(m.n_heads == 8 and m.head_dim == 16 for m in reads)
    assert model.num_parameters()[0] == sum(p.numel() for p in model.parameters())


def test_hc_backend():
    assert conf().hc_backend == 'triton'
    assert conf(hc_backend='torch').hc_backend == 'torch'
    with pytest.raises(AssertionError, match='hc_backend'):
        conf(hc_backend='unknown')


@pytest.mark.parametrize('kwargs', [
    dict(residual_stream_width=1), dict(residual_stream_width=2),
    dict(residual_heads=None), dict(residual_heads=0), dict(residual_heads=-1), dict(residual_heads=3),
    dict(residual_func='base'), dict(ddp_backend='fsdp1'), dict(recompute_stream=0), dict(recompute_stream=-2)])
def test_config_refuses(kwargs):
    conf()
    with pytest.raises(AssertionError):
        conf(**kwargs)


@pytest.mark.parametrize('kwargs', [dict(hc_backend='torch'), dict(GEKKO, **MOE), dict(GEKKO, **MOVA), HARE])
def test_config_refuses_fused_ihc(kwargs):
    with pytest.raises(AssertionError, match='Fused iHC'):
        conf(fused_block=True, **kwargs)


def test_tensor_parallel_heads():
    args = {f.name: f.type() for f in fields(TrainerConf) if is_dataclass(f.type)}
    args.update(slurm=SlurmConf(), model_parallel_size=4)
    for heads in (1, 2):
        with pytest.raises(AssertionError, match='residual_heads'):
            TrainerConf(**{**args, 'model': conf(residual_heads=heads)})
    for heads in (4, 8):
        TrainerConf(**{**args, 'model': conf(residual_heads=heads, num_kv_heads=4)})


def test_config_refuses_fused_gekko_model_parallel():
    args = {f.name: f.type() for f in fields(TrainerConf) if is_dataclass(f.type)}
    args.update(slurm=SlurmConf(), model_parallel_size=2)
    groups = dict(layernorm_num_groups=4, residual_heads=4)
    for kwargs in (GEKKO, dict(fused_block=True), dict(GEKKO, fused_block=True, full_attn_layer_list='0,1')):
        TrainerConf(**{**args, 'model': conf(**groups, **kwargs)})
    with pytest.raises(AssertionError, match='Gekko'):
        TrainerConf(**{**args, 'model': conf(**groups, **GEKKO, fused_block=True)})


def loss_and_grads(cfg, noise=0.0, shape=(2, 64), dtype=torch.bfloat16, noise_seed=0):
    torch.manual_seed(0)
    with create_on_gpu():
        model = get_model_cls(cfg.arch)(cfg, TOK)
    model = model.to('cuda', dtype).train()
    for m in model.modules():
        if isinstance(m, IdentityHyperConnectionRead):
            assert m.backend == cfg.hc_backend
    if noise:
        torch.manual_seed(noise_seed)
        model.embed.register_forward_hook(
            lambda module, args, out: (out.float() * (1 + noise * torch.randn_like(out.float()).sign())).to(out.dtype))
    tokens = torch.randint(3, 256, shape, device='cuda', generator=torch.Generator('cuda').manual_seed(1))
    loss = model(tokens, multi_segments=False, targets=tokens.roll(-1, 1))[0].float().mean()
    loss.backward()
    return model, tokens, loss.item(), {n: p.grad for n, p in model.named_parameters()}


@requires_cuda
@pytest.mark.usefixtures('one_rank')
@pytest.mark.parametrize('kwargs', BLOCKS, ids=block_id)
def test_same_seed_gives_the_weights_of_a_base_model(kwargs):
    states = []
    for residual in (dict(residual_func='base', residual_stream_width=1, residual_heads=None), {}):
        cfg = conf(**kwargs, **residual)
        torch.manual_seed(0)
        with create_on_gpu():
            states.append(get_model_cls(cfg.arch)(cfg, TOK).state_dict())
    base, state = states
    for name, value in base.items():
        assert torch.equal(state[name], value), name
    gates = [value for name, value in state.items() if name.endswith('res_read.weight')]
    assert len(gates) == 2 * 2
    assert not any(torch.equal(a, b) for a, b in itertools.combinations(gates, 2))


def assert_same_up_to_rounding(grads, ref_grads, *noisy_grads, limit=0.05):
    """Allow the limit, or three times as far as a rounding of the embedding moves the gradient, at most over several
    draws. Gradients that cancel over the tokens need the second limit."""
    assert grads.keys() == ref_grads.keys()
    for name, ref in ref_grads.items():
        err, *floors = (rel_err(g[name], ref) for g in (grads, *noisy_grads))
        floor = max(floors)
        assert err < max(limit, 3 * floor), f"{name}: err={err:.4f} floor={floor:.4f}"


@requires_cuda
@pytest.mark.usefixtures('one_rank')
@pytest.mark.parametrize('kwargs', [*BLOCKS, pytest.param(dict(residual_heads=4), id='multi-head')], ids=block_id)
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
