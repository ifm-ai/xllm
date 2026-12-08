"""LatentMoE in the fused blocks against the unfused module.

The fused MoE (moe_fwd / moe_bwd) and the unfused NormalizedLatentMoE get the same weights and the same input in
fp32, with either router and with or without the RMSNorm of the routed mixture: the output and every gradient,
those of the latent projections and of the norm included, must agree closely. The whole fused blocks are compared
with the unfused ones in tests/test_fused_block_grads.py.

Needs a GPU (fused kernels): pytest tests/moe/test_fused_latent_moe.py
"""
import pytest
import torch

from xllm.modules.moe import NormalizedLatentMoE
from tests.moe.test_fused_dynamic_qb import one_rank, _compare, _run_fused  # noqa: F401  (one_rank is a fixture)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='fused blocks need a GPU')

MODEL_DIM, LATENT_DIM, INTER_DIM, N_EXPERTS, TOPK = 64, 16, 24, 8, 2
NORMS = {  # name: (latent_post_rmsnorm, norm_affine)
    'no norm': (False, True),
    'weightless norm': (True, False),
    'norm': (True, True),
}


def _latent_moe(router_type, norm, n_shared, seed=0, **router_kwargs):
    latent_post_rmsnorm, norm_affine = NORMS[norm]
    torch.manual_seed(seed)
    moe = NormalizedLatentMoE(
        0, MODEL_DIM, LATENT_DIM, INTER_DIM, N_EXPERTS, TOPK, n_shared, latent_post_rmsnorm=latent_post_rmsnorm,
        expert_backend='sequential', router_type=router_type, norm_affine=norm_affine, apply_rmsnorm=True,
        **router_kwargs,
    ).cuda()
    # the MoE is under test: feed it the layer input as is
    moe.norm = torch.nn.Identity()
    moe.norm.gather_input = False
    if moe.latent_norm is not None and moe.latent_norm.weight is not None:
        with torch.no_grad():  # away from its initial value, an all-ones scale
            moe.latent_norm.weight.normal_(std=0.2)
    return moe


@pytest.mark.parametrize('backend', ['torch', 'triton'])
@pytest.mark.parametrize('n_shared', [0, 1])
@pytest.mark.parametrize('norm', list(NORMS))
@pytest.mark.parametrize('router_type', ['topk', 'dynamic_qb'])
def test_fused_latent_moe_matches_the_unfused_latent_moe(one_rank, router_type, norm, n_shared, backend):
    moe = _latent_moe(router_type, norm, n_shared)
    _compare(moe, backend)


@pytest.mark.parametrize('router_kwargs', [
    dict(router_type='topk', router_bias=True, router_bias_update_rate=1e-2, router_scaling_factor=2.5),
    dict(router_type='topk', router_score_func='softmax'),
    dict(router_type='dynamic_qb', router_qb_globalnorm=False, router_scaling_factor=2.5),
    dict(router_type='dynamic_qb', router_qb_estimator='histogram'),
])
def test_fused_latent_moe_with_router_settings(one_rank, router_kwargs):
    moe = _latent_moe(norm='norm', n_shared=1, **router_kwargs)
    _compare(moe, 'triton')


@pytest.mark.parametrize('router_type', ['topk', 'dynamic_qb'])
def test_fused_latent_moe_with_recomputed_router_scores(one_rank, router_type):
    _compare(_latent_moe(router_type, 'norm', 1), 'triton', recompute=True)


def test_fused_latent_moe_routes_in_the_latent_space(one_rank):
    moe = _latent_moe('topk', 'no norm', 1)
    gen = torch.Generator(device='cuda').manual_seed(0)
    x = torch.randn(2, 32, MODEL_DIM, device='cuda', generator=gen)
    out_grad = torch.randn(2, 32, MODEL_DIM, device='cuda', generator=gen)

    out, x_grad, grads, _ = _run_fused(moe, x, out_grad, 'triton')

    assert out.shape == x.shape and x_grad.shape == x.shape
    assert grads['w_down.weight'].shape == (LATENT_DIM, MODEL_DIM)
    assert grads['w_up.weight'].shape == (MODEL_DIM, LATENT_DIM)
    assert grads['experts.weight1'].shape == (N_EXPERTS * INTER_DIM, LATENT_DIM)
    assert grads['experts.weight2'].shape == (N_EXPERTS * LATENT_DIM, INTER_DIM)
    # the router and the shared experts stay in the residual stream
    assert grads['router.weight'].shape == (N_EXPERTS, MODEL_DIM)
    assert grads['fc1.weight'].shape[1] == MODEL_DIM
    assert 'latent_norm.weight' not in grads
