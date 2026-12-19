"""IHC under data, sharded, context and tensor parallelism: same loss and gradients as one GPU on the whole batch.

    PYTHONPATH=. torchrun --nproc_per_node=4 -m pytest -q tests/test_ihc_parallel.py
"""
import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import distribute_tensor

from tests.test_fused_block_grads import TOK
from tests.test_ihc import GEKKO, MOE, MOVA, assert_same_up_to_rounding, conf, loss_and_grads
from xllm.distributed import (
    destroy_model_parallel,
    get_context_parallel_world_size,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_model_parallel_rank,
    get_model_parallel_world_size,
    get_parallel_region,
    initialize_model_parallel,
)
from xllm.distributed.utils import reduce_scalar
from xllm.models.build import build_model
from xllm.modules.fused_ops import ihc_read, ihc_write
from xllm.modules.model_parallel import gather_from_model_parallel_region
from xllm.modules.residual.hc import IdentityHyperConnectionRead

WORLD = int(os.environ.get('WORLD_SIZE', '1'))
pytestmark = pytest.mark.skipif(WORLD != 4, reason='run with torchrun --nproc_per_node=4')

LAYOUTS = {  # name: (tensor parallel size, context parallel size, fully sharded size, reshard after forward)
    'fsdp': (1, 1, 4, True),
    'keep-params': (1, 1, 4, False),
    'hybrid-shard': (1, 1, 2, True),
    'cp2': (1, 2, 2, True),
    'tp2': (2, 1, 2, True),
    'tp4': (4, 1, 1, True),
}
MODES = {
    'checkpoint': dict(layerwise_ckpt=True),
    'torch': dict(hc_backend='torch'),
    'replay': dict(fused_block=True, recompute_stream=2),
    'inversion': dict(fused_block=True, recompute_stream=-1),
}
# With every expert active, rounding cannot change the routing and make the loss jump.
MOE_ALL = dict(MOE, num_activated_experts=4)
MOVA_ALL = dict(MOVA, num_activated_experts=4, num_activated_values=4, apply_attn_gate=True)
BASE = dict(residual_func='base', residual_stream_width=1, residual_heads=None)
GROUPS = dict(layernorm_num_groups=4)  # no gather for the norms, which MoVA and Gekko require


@pytest.fixture(scope='module', autouse=True)
def process_group():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    yield
    dist.destroy_process_group()


def release_parallel_groups():
    """destroy_model_parallel only forgets the groups. Over this many tests their NCCL resources would run out."""
    for region in ('data', 'model', 'context', 'hybrid_shard'):
        group = get_parallel_region(region)[2]
        if group is not None:
            dist.destroy_process_group(group)
    destroy_model_parallel()


def run_one_gpu(dtype=torch.bfloat16, **kwargs):
    cfg = conf(num_layers=3, num_kv_heads=4, **{'residual_heads': 4, **kwargs})
    model, tokens, loss, grads = loss_and_grads(cfg, shape=(4, 256), dtype=dtype)
    noise = 2 ** -8 if dtype == torch.bfloat16 else 2 ** -23
    noisy_grads = [loss_and_grads(cfg, shape=(4, 256), dtype=dtype, noise=noise, noise_seed=seed)[3]
                   for seed in range(4)]
    destroy_model_parallel()  # Clear the single-rank world sizes before setting up each layout.
    return cfg, {name: p.detach() for name, p in model.named_parameters()}, tokens, loss, grads, noisy_grads


@pytest.fixture(scope='module', params=MODES)
def reference(process_group, request):
    return run_one_gpu(**MODES[request.param])


def loss_and_backward(model, tokens):
    """The loss scaling of train.py. Returns the mean loss over the whole batch."""
    cp, dp = get_context_parallel_world_size(), get_data_parallel_world_size()
    local = tokens.chunk(dp)[get_data_parallel_rank()]
    token_loss = model(local, multi_segments=False, targets=local.roll(-1, 1))[0].float()
    (token_loss.sum() / (token_loss.numel() / cp)).backward()
    return reduce_scalar(token_loss.mean().item(), op='mean')


def tp_dim(full, shape):
    """Each weight is replicated or split along one dimension."""
    return next((i for i, size in enumerate(shape) if size != full.shape[i]), None)


def tp_part(full, shape):
    dim = tp_dim(full, shape)
    if dim is None:
        return full
    return full.chunk(get_model_parallel_world_size(), dim)[get_model_parallel_rank()]


def check_layout(layout, cfg, weights, tokens, ref_loss, ref_grads, noisy_grads):
    """The reference and the model must agree up to the rounding of the dtype they both run in."""
    fp32 = next(iter(weights.values())).dtype == torch.float32
    tp, cp, sharded_size, reshard = LAYOUTS[layout]
    initialize_model_parallel(tp, cp, timeout=600)
    assert (get_model_parallel_world_size(), get_context_parallel_world_size()) == (tp, cp)
    try:
        model = build_model(cfg, 'fp32' if fp32 else 'bf16', sharded_size, True, reshard, False, TOK)
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, p in params.items():
                part = tp_part(weights[name], p.shape).to(p.dtype).contiguous()
                p.copy_(distribute_tensor(part, p.device_mesh, p.placements))
        loss = loss_and_backward(model, tokens)
        grads = {name: p.grad.full_tensor() for name, p in params.items()}
        # Compare BF16 error on each whole parameter, as on one GPU. The norm of a single
        # head's gate gradient can be small through cancellation and depends on the TP split.
        if not fp32:
            for name, grad in grads.items():
                dim = tp_dim(ref_grads[name], grad.shape)
                if dim is not None:
                    grads[name] = gather_from_model_parallel_region(grad, dim)
        # FP32 checks each shard separately against its slice of the reference.
        refs, *noisy = ({n: tp_part(g[n], grad.shape) for n, grad in grads.items()}
                        for g in (ref_grads, *noisy_grads))
        # Finish all collectives before any rank can fail a local comparison.
        norm = model.clip_grad_norm_(1e9)
    finally:
        release_parallel_groups()

    assert loss == pytest.approx(ref_loss, rel=1e-6 if fp32 else 3e-4)
    assert_same_up_to_rounding(grads, refs, *noisy, limit=2e-3 if fp32 else 0.05)
    expected = sum(g.double().square().sum().item() for g in ref_grads.values()) ** 0.5
    assert norm == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_matches_one_gpu(layout, reference):
    check_layout(layout, *reference)


@pytest.mark.parametrize('tp, heads', [(2, 4), (4, 4), (4, 8)])
def test_initial_weights(tp, heads):
    """TP preserves the initial weights and the exact BF16 operator on each local head."""
    cfg, weights, *_ = run_one_gpu(torch.float32, causal_attn_backend='swift', residual_heads=heads)
    initialize_model_parallel(tp, 1, timeout=600)
    try:
        torch.manual_seed(0)
        model = build_model(cfg, 'fp32', None, True, True, False, TOK)
        reads = {n: m for n, m in model.named_modules() if isinstance(m, IdentityHyperConnectionRead)}
        local = {n: p.detach().full_tensor() for n, p in model.named_parameters()}

        local_heads = cfg.residual_heads // tp
        assert len(reads) == 2 * cfg.num_layers
        for read in reads.values():
            assert read.n_local_heads == local_heads
            assert read.weight.shape == (local_heads * 4 * read.head_dim, 8)
            assert read.bias.shape == (local_heads, 8)
            assert read.scale.shape == (local_heads, 2)
            spec = read.muon_specs['weight']
            assert spec.tp_dim == 0
            assert len(spec.blocks(spec.global_shape(read.weight.shape, tp))) == cfg.residual_heads
        for name, part in local.items():
            assert torch.equal(part, tp_part(weights[name], part.shape)), name
        name, read = next(iter(reads.items()))
        check_local_heads_bf16(name, read, weights, local)
    finally:
        release_parallel_groups()


def check_local_heads_bf16(name, read, weights, local):
    """With identical inputs and upstream gradients each Triton shard must match TP1 bit for bit."""
    tp, rank = get_model_parallel_world_size(), get_model_parallel_rank()

    def run(state, x, y, dh, go):
        params = [state[f'{name}.{key}'].to(x).requires_grad_() for key in ('weight', 'bias', 'scale')]
        h, ctx = ihc_read(x.requires_grad_(), *params, eps=read.eps)
        out = ihc_write(y.requires_grad_(), ctx)
        dx, dy, dw, db, ds = torch.autograd.grad((h, out), (x, y, *params), (dh, go))
        return h, out, dx, dy, dw, db, ds

    torch.manual_seed(1)
    x = torch.randn(2, 143, 4, read.model_dim, dtype=torch.bfloat16, device='cuda')
    y = torch.randn_like(x[..., 0, :])
    inputs = x, y, torch.randn_like(y), torch.randn_like(x)
    full = run(weights, *inputs)
    shard = run(local, *(v.detach().chunk(tp, -1)[rank] for v in inputs))
    # Split stream features on the last axis and stacked parameters on the first.
    for actual, ref, dim in zip(shard, full, (-1, -1, -1, -1, 0, 0, 0), strict=True):
        torch.testing.assert_close(actual, ref.chunk(tp, dim)[rank], rtol=0, atol=0)


@pytest.mark.parametrize('layout', ['tp2', 'tp4'])
@pytest.mark.parametrize('backend', ['triton', 'torch'])
@pytest.mark.parametrize('kwargs', [
    {}, GROUPS, MOE, dict(MOVA, apply_attn_gate=True, **GROUPS),
    dict(GEKKO, full_attn_layer_list='1', sca_backend='swift', **GROUPS),
], ids=['dense-gather', 'dense', 'moe', 'mova', 'hybrid'])
def test_tensor_parallel_fp32(kwargs, backend, layout):
    check_layout(layout, *run_one_gpu(torch.float32, causal_attn_backend='swift', hc_backend=backend, **kwargs))


@pytest.mark.parametrize('layout', ['cp2', 'tp2', 'tp4'])
@pytest.mark.parametrize('residual', [{}, BASE], ids=['ihc', 'base'])
@pytest.mark.parametrize('kwargs', [
    GROUPS, MOE_ALL, dict(MOE_ALL, **GROUPS), dict(MOVA_ALL, **GROUPS), dict(GEKKO, **GROUPS),
    dict(GEKKO, full_attn_layer_list='1', **GROUPS),
], ids=['dense', 'moe-gather', 'moe', 'mova', 'gca', 'hybrid'])
def test_block_types(kwargs, residual, layout):
    # The fused Gekko block does not support tensor parallelism, with any residual.
    fused = layout == 'cp2' or 'efficient_attention_layer' not in kwargs
    check_layout(layout, *run_one_gpu(fused_block=fused, **{**kwargs, **residual}))
