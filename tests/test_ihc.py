"""Identity hyper-connections (xllm/modules/residual/hc/ihc.py): read/write behavior, registration, and block integration."""

import datetime
import types
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from xllm.config import ModelConf
from xllm.distributed import destroy_model_parallel, initialize_model_parallel
from xllm.models.build import get_model_cls, init_cache
from xllm.modules.residual import build_residual, build_residual_write, num_params_in_residual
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


def ihc(dim, width):
    # no process group here, so the tensor-parallel size is mocked
    with mock.patch('xllm.modules.residual.hc.hc.get_model_parallel_world_size', return_value=1), \
            mock.patch('xllm.distributed.get_model_parallel_world_size', return_value=1):
        return build_residual('ihc', dim, width, 1, EPS)


def randomize(read, write):
    """Move the gates off their constant start."""
    with torch.no_grad():
        read.bias.normal_()
        read.scale.fill_(1.0)
        write.bias.normal_()
        write.scale.fill_(-0.5)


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
    """With zero weight, gates reduce to sigmoid(read.bias) and 2 * sigmoid(write.bias)."""
    width = 4
    read, write = ihc(16, width)
    with torch.no_grad():
        read.weight.zero_()
        write.weight.zero_()
        read.bias.copy_(torch.tensor([-1.0, 0.0, 1.0, 2.0]))
        write.bias.copy_(torch.tensor([-2.0, -1.0, 0.0, 1.0]))
    streams = torch.randn(2, 5, width, 16)
    y = torch.randn(2, 5, 16)

    a = torch.sigmoid(read.bias)
    b = 2.0 * torch.sigmoid(write.bias)
    torch.testing.assert_close(read(streams), (a.view(1, 1, width, 1) * streams).sum(dim=-2))
    torch.testing.assert_close(write(y, streams), streams + b.view(1, 1, width, 1) * y.unsqueeze(-2))


def test_starts_near_a_plain_residual():
    read, write = ihc(64, 4)
    x = torch.randn(2, 8, 64)
    streams = build_residual_write('repeat', 64, 4, None, None)(x)
    torch.testing.assert_close(read(streams), 2 * x, rtol=0.05, atol=0.05)  # a = 0.5
    torch.testing.assert_close(write(x, streams), 2 * streams, rtol=0.05, atol=0.05)  # b = 1


def test_registration():
    dim, width = 16, 4
    modules = torch.nn.ModuleList(ihc(dim, width))
    read, write = modules
    shapes = {k: tuple(v.shape) for k, v in modules.state_dict().items()}
    assert shapes == {
        '0.weight': (width * dim, width), '0.bias': (width,), '0.scale': (1,),
        '1.weight': (width * dim, width), '1.bias': (width,), '1.scale': (1,),
    }
    assert sum(p.numel() for p in modules.parameters()) == num_params_in_residual('ihc', dim, width, 1)

    muon, specs, _, adamw = split_muon_params(modules)
    assert len(muon) == 2 and muon[0] is read.weight and muon[1] is write.weight
    assert all(s.fans((width * dim, width), per_block=True) == (width, width * dim) for s in specs)
    assert len(adamw) == 4
    assert 'width=4' in repr(modules)


def conf(**kwargs):
    return ModelConf(**{**dict(
        arch='transformer', num_layers=2, model_dim=128, num_heads=4, num_kv_heads=2, head_dim=32, chunk_size=32,
        ffn_hidden_dim=256, swiglu=True, apply_rmsnorm=True, vocab_size=256, causal_attn_backend='flash',
        residual_func='ihc', residual_stream_width=4, residual_heads=1), **kwargs})


@pytest.mark.parametrize('kwargs', [
    dict(residual_stream_width=1), dict(residual_heads=None), dict(residual_heads=4), dict(fused_block=True),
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


def loss_and_grads(cfg):
    torch.manual_seed(0)
    with create_on_gpu():
        model = get_model_cls(cfg.arch)(cfg, TOK)
    model = model.cuda().bfloat16().train()
    tokens = torch.randint(3, 256, (2, 64), device='cuda', generator=torch.Generator('cuda').manual_seed(1))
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
    assert len(gates) == 2 * 2 * 2 * 3  # layers, sublayers, read/write, parameters
    assert all(g is not None and g.isfinite().all() and g.any() for g in gates.values())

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
