"""Dynamic QB in the fused blocks against the unfused modules.

The fused MoE (moe_fwd / moe_bwd) and the unfused NormalizedMoE get the same weights and the same input in fp32,
so they route the same tokens: the output, every gradient and the updated thresholds must agree closely. The whole
fused blocks, with the attention and the MoVA values, are compared with the unfused ones in
tests/test_fused_block_grads.py; here the models built there are also checked for the thresholds after a step.

Needs a GPU (fused kernels): pytest tests/moe/test_fused_dynamic_qb.py
"""
import pytest
import torch
import torch.distributed as dist

from xllm.distributed import (
    destroy_model_parallel,
    get_model_parallel_rank,
    get_model_parallel_world_size,
    initialize_model_parallel,
)
from xllm.models.fused_blocks.moe import moe_fwd, moe_bwd
from xllm.modules.moe import DynamicQBRouter, NormalizedMoE
from tests.test_fused_block_grads import BASE, MOE, MOVA, QB, build

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='fused blocks need a GPU')

MODEL_DIM, INTER_DIM, N_EXPERTS, TOPK = 64, 48, 8, 2
ROUTERS = {  # name: (router settings, shared experts)
    'globalnorm': (dict(), 1),
    'globalnorm no shared experts': (dict(), 0),
    'globalnorm scaled': (dict(router_scaling_factor=2.5), 1),
    'globalnorm softmax': (dict(router_score_func='softmax'), 1),
    'local norm': (dict(router_qb_globalnorm=False), 1),
    'local norm scaled': (dict(router_qb_globalnorm=False, router_scaling_factor=2.5), 0),
    'histogram': (dict(router_qb_estimator='histogram'), 1),
    'binary search': (dict(router_qb_estimator='binary_search', router_qb_decay=0.9), 1),
}


@pytest.fixture(scope='module')
def one_rank():
    dist.init_process_group('nccl', rank=0, world_size=1, store=dist.HashStore())
    initialize_model_parallel(1, 1, timeout=600)
    yield
    destroy_model_parallel()
    dist.destroy_process_group()


def _moe(router_kwargs, n_shared, topk=TOPK, seed=0):
    torch.manual_seed(seed)
    moe = NormalizedMoE(
        0, MODEL_DIM, INTER_DIM, N_EXPERTS, topk, n_shared, expert_backend='sequential',
        apply_rmsnorm=True, **(dict(router_type='dynamic_qb') | router_kwargs),
    ).cuda()
    # the MoE is under test: feed it the layer input as is
    moe.norm = torch.nn.Identity()
    moe.norm.gather_input = False
    return moe


def _run_unfused(moe, x, out_grad, backend):
    moe.permutation_backend = backend
    moe.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    out, aux_loss = moe(x)
    assert aux_loss is None
    out.backward(out_grad)
    grads = {name: param.grad.clone() for name, param in moe.named_parameters()}
    # without the residual connection
    return (out - x).detach(), x.grad - out_grad, grads


@torch.no_grad()
def _run_fused(moe, x, out_grad, backend, recompute=False):
    # the fused forward and backward of a NormalizedMoE or a NormalizedLatentMoE, on its weights; with recompute, the
    # backward recomputes the router scores and the hidden states of the shared experts instead of getting them
    router, experts = moe.router, moe.experts
    dynamic_qb = router.routing_type == 'dynamic_qb'
    fcs = [fc.weight if fc is not None else None for fc in (moe.fc1, moe.fc2, moe.fc3)]
    if hasattr(moe, 'w_down'):
        norm = moe.latent_norm
        latent = [
            moe.w_down.weight, moe.w_up.weight, norm.weight if norm is not None else None, norm is not None,
            norm.eps if norm is not None else 1e-6,
        ]
    else:
        latent = [None, None, None, False, 1e-6]
    out, aux_loss, routing_out, shared_hiddens, routing_state, rng_states, latent_out = moe_fwd(
        x, router.weight, router.bias, router.score_func, router.scaling_factor, None,
        *fcs, *latent, moe.n_experts, moe.n_local_experts, moe.expert_start_idx, moe.expert_end_idx, moe.topk,
        router.routing_type, router.globalnorm if dynamic_qb else None,
        experts.weight1, experts.weight2, experts.weight3, experts.backend, backend, 0.0, recompute, recompute,
    )
    assert aux_loss is None
    out = out.clone()
    original_scores, *routes = routing_out
    x_grad, ew1, ew2, ew3, fc1, fc2, fc3, router_w, w_down, w_up, latent_norm_w = moe_bwd(
        out_grad.clone(), None, x, x.flatten(end_dim=-2), None if recompute else original_scores, *routes,
        router.weight, router.bias, None if dynamic_qb else router.bias_update_rate,
        router.score_func, router.scaling_factor, None,
        *shared_hiddens, latent_out, *fcs, *latent, moe.n_experts, moe.n_local_experts, moe.topk,
        router.routing_type, *((router.estimator, router.decay, router.globalnorm) if dynamic_qb else (None, None, None)),
        experts.weight1, experts.weight2, experts.weight3, experts.backend, backend, 0.0,
        *routing_state, *rng_states, False,
    )
    grads = {
        'router.weight': router_w, 'experts.weight1': ew1, 'experts.weight2': ew2, 'experts.weight3': ew3,
        'fc1.weight': fc1, 'fc2.weight': fc2, 'fc3.weight': fc3,
        'w_down.weight': w_down, 'w_up.weight': w_up, 'latent_norm.weight': latent_norm_w,
    }
    return out, x_grad, {name: grad for name, grad in grads.items() if grad is not None}, routing_out


def _compare(moe, backend, bsz=4, seq_len=96, seed=1, rtol=1e-4, recompute=False):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    x = torch.randn(bsz, seq_len, moe.model_dim, device='cuda', generator=gen)
    out_grad = torch.randn(bsz, seq_len, moe.model_dim, device='cuda', generator=gen)
    # the shard of this TP rank
    rank, world_size = get_model_parallel_rank(), get_model_parallel_world_size()
    x, out_grad = (t.chunk(world_size, dim=-1)[rank].contiguous() for t in (x, out_grad))
    # the thresholds of dynamic QB, or the selection bias of top-k
    bias = moe.router.bias.clone() if moe.router.bias is not None else None

    out_u, x_grad_u, grads_u = _run_unfused(moe, x, out_grad, backend)
    if bias is not None:
        bias_u = moe.router.bias.clone()
        with torch.no_grad():  # both passes start from the same thresholds
            moe.router.bias.copy_(bias)
    out_f, x_grad_f, grads_f, routing_out = _run_fused(moe, x, out_grad, backend, recompute)

    torch.testing.assert_close(out_f, out_u, rtol=rtol, atol=rtol * 0.1 * out_u.abs().max().item())
    torch.testing.assert_close(x_grad_f, x_grad_u, rtol=rtol, atol=rtol * 0.1 * x_grad_u.abs().max().item())
    assert grads_f.keys() == grads_u.keys()
    for name, grad in grads_u.items():
        torch.testing.assert_close(grads_f[name], grad, rtol=rtol, atol=rtol * 0.1 * grad.abs().max().item(), msg=name)
    if bias is not None:
        torch.testing.assert_close(moe.router.bias, bias_u, rtol=1e-6, atol=0.0)
        assert not torch.equal(moe.router.bias, bias)
    return routing_out


@pytest.mark.parametrize('backend', ['torch', 'triton'])
@pytest.mark.parametrize('name', list(ROUTERS))
def test_fused_moe_matches_the_unfused_moe(one_rank, name, backend):
    router_kwargs, n_shared = ROUTERS[name]
    moe = _moe(router_kwargs, n_shared)
    _, token_indices, _, tokens_per_expert = _compare(moe, backend)

    # a varying number of routes per token, about topk on average
    routes_per_token = torch.bincount(token_indices, minlength=4 * 96)
    assert routes_per_token.min() < routes_per_token.max()
    assert 0.5 * TOPK < routes_per_token.float().mean() < 2 * TOPK
    assert tokens_per_expert.sum() == token_indices.numel()


@pytest.mark.parametrize('backend', ['torch', 'triton'])
def test_fused_moe_with_one_target_expert(one_rank, backend):
    # topk = 1 keeps the scores of the routes as they are, also without the global normalization
    _compare(_moe(dict(router_qb_globalnorm=False), 1, topk=1), backend)


@pytest.mark.parametrize('router_kwargs', [dict(), dict(router_qb_globalnorm=False, router_scaling_factor=2.5)])
def test_fused_moe_with_recomputed_router_scores(one_rank, router_kwargs):
    _compare(_moe(router_kwargs, 1), 'triton', recompute=True)


@pytest.mark.parametrize('backend', ['torch', 'triton'])
def test_fused_moe_follows_the_thresholds_over_steps(one_rank, backend):
    moe = _moe(dict(), 1)
    for step in range(4):
        _compare(moe, backend, seed=step)


@pytest.mark.parametrize('backend', ['torch', 'triton'])
def test_fused_moe_without_any_route(one_rank, backend):
    moe = _moe(dict(), 1)
    with torch.no_grad():
        moe.router.bias.fill_(2.0)  # above every score
    gen = torch.Generator(device='cuda').manual_seed(0)
    x = torch.randn(2, 32, MODEL_DIM, device='cuda', generator=gen)
    out_grad = torch.randn(2, 32, MODEL_DIM, device='cuda', generator=gen)

    out, x_grad, grads, routing_out = _run_fused(moe, x, out_grad, backend)

    assert routing_out[1].numel() == 0 and routing_out[3].sum() == 0
    # only the shared experts answer, and only they and the input get a gradient
    with torch.no_grad():
        shared = moe.fc2(torch.nn.functional.silu(moe.fc1(x)) * moe.fc3(x))
    torch.testing.assert_close(out, shared, rtol=1e-4, atol=1e-5)
    for name in ('router.weight', 'experts.weight1', 'experts.weight2', 'experts.weight3'):
        assert torch.count_nonzero(grads[name]) == 0
    assert torch.count_nonzero(grads['fc2.weight']) > 0 and torch.count_nonzero(x_grad) > 0
    # the thresholds come back down
    assert (moe.router.bias < 2.0).all()


def _thresholds(model):
    return {name: m.bias.clone() for name, m in model.named_modules() if isinstance(m, DynamicQBRouter)}


def _thresholds_after_a_step(overrides, lb_type, fused):
    model = build(overrides, fused)
    g = torch.Generator().manual_seed(1)
    tokens = torch.randint(3, BASE['vocab_size'], (2, 256), generator=g).cuda()
    targets = torch.roll(tokens, -1, 1)
    before = _thresholds(model)
    out, aux, _ = model(tokens, True, targets, None, lb_type, 0, True)
    loss = out.float().mean() if aux is None else out.float().mean() + aux.float()
    loss.backward()
    return before, _thresholds(model)


@pytest.mark.parametrize('name,overrides,lb_type', [
    ('moe', MOE | QB, None),
    ('mova values', MOVA | dict(mova_value_router_type='dynamic_qb'), 'dot'),
    ('mova experts', MOVA | dict(moe_router_type='dynamic_qb'), 'dot'),
    ('mova', MOVA | QB | dict(mova_value_router_type='dynamic_qb'), None),
])
def test_fused_blocks_update_the_thresholds_like_the_unfused_blocks(one_rank, name, overrides, lb_type):
    before_u, after_u = _thresholds_after_a_step(overrides, lb_type, fused=False)
    before_f, after_f = _thresholds_after_a_step(overrides, lb_type, fused=True)

    assert before_u.keys() == before_f.keys() and len(before_u) > 0
    for key in before_u:
        assert torch.equal(before_u[key], before_f[key])
        assert not torch.equal(after_f[key], before_f[key]), f"{key} was not updated"
        # the models differ by the rounding of their kernels in bf16
        torch.testing.assert_close(after_f[key], after_u[key], rtol=2e-2, atol=1e-4, msg=key)
