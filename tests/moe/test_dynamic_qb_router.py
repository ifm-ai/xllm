import pytest
import torch
import torch.nn.functional as F
import torch.nn.init as init

import tests.health.helpers  # noqa: F401  (installs the CPU stubs before any xllm import)
from xllm.config import ModelConf
from xllm.modules.moe.router import build_router, dynamic_qb as router, DynamicQBRouter, TopKRouter


@pytest.fixture(autouse=True)
def single_process_hybrid_shard(monkeypatch):
    monkeypatch.setattr(router, 'get_hybrid_shard_data_parallel_world_size', lambda: 1)
    monkeypatch.setattr(router, 'get_hybrid_shard_data_parallel_group', lambda: None)


def _expected_routes(flat_scores, bias):
    # Routes above the threshold, grouped by expert (the grouped-experts dispatch order).
    expert_indices, token_indices = torch.nonzero(flat_scores.t() > bias.view(-1, 1), as_tuple=True)
    return token_indices, expert_indices


def test_dynamic_qb_quantile_uses_target_plus_one_largest_score():
    scores = torch.tensor(
        [
            [[0.9, 0.2, 0.6], [0.8, 0.7, 0.1], [0.4, 0.6, 0.3]],
            [[0.7, 0.1, 0.8], [0.3, 0.9, 0.5], [0.2, 0.8, 0.4]],
        ]
    )

    # Six tokens and target_k=1 give two selected tokens per expert.
    expected = torch.tensor([0.7, 0.7, 0.5])
    torch.testing.assert_close(router.dynamic_qb_quantile(scores, topk=1), expected)


def test_dynamic_qb_binary_search_matches_exact_quantile():
    scores = torch.tensor(
        [
            [[0.10, 0.25, 0.31, 0.93], [0.77, 0.12, 0.44, 0.02], [0.49, 0.87, 0.19, 0.60]],
            [[0.33, 0.55, 0.81, 0.71], [0.91, 0.43, 0.08, 0.36], [0.66, 0.74, 0.52, 0.15]],
        ]
    )

    expected = router.dynamic_qb_quantile(scores, topk=2)
    actual = router.dynamic_qb_binary_search(
        scores, topk=2, world_size=1, group=None, num_iters=32
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0.0)


def test_dynamic_qb_histogram_tracks_exact_quantile():
    scores = torch.tensor(
        [
            [[0.11, 0.21, 0.41, 0.91], [0.73, 0.18, 0.49, 0.04], [0.47, 0.84, 0.16, 0.62]],
            [[0.36, 0.57, 0.79, 0.69], [0.94, 0.46, 0.09, 0.34], [0.64, 0.76, 0.54, 0.13]],
        ]
    )
    num_bins = 4096

    expected = router.dynamic_qb_quantile(scores, topk=2)
    actual = router.dynamic_qb_histogram(
        scores, topk=2, world_size=1, group=None, num_bins=num_bins
    )
    flat_scores = scores.flatten(end_dim=-2)
    bin_width = (flat_scores.max(dim=0).values - flat_scores.min(dim=0).values) / num_bins
    assert torch.all((actual - expected).abs() <= bin_width + 1e-6)


@pytest.mark.parametrize('estimator', ['average', 'histogram', 'binary_search'])
def test_dynamic_qb_threshold_estimators(estimator):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, requires_grad=True)
    weight = torch.randn(5, 4, requires_grad=True)
    bias = torch.full((5,), 0.5)

    with torch.no_grad():
        original_scores = torch.sigmoid(F.linear(x, weight).float())
        if estimator == 'average':
            expected = router.dynamic_qb_quantile(original_scores, topk=2)
        elif estimator == 'histogram':
            expected = router.dynamic_qb_histogram(original_scores, topk=2, world_size=1, group=None)
        else:
            expected = router.dynamic_qb_binary_search(original_scores, topk=2, world_size=1, group=None)

    scores, _, _ = router.dynamic_qb_routing(
        x, weight, 5, 2, 'sigmoid', bias, estimator, 0.0, False, None
    )
    scores.sum().backward()
    torch.testing.assert_close(bias, expected)


def test_dynamic_qb_uses_topk_normalized_scores_and_updates_after_forward():
    x = torch.randn(2, 3, 4, requires_grad=True)
    weight = torch.randn(5, 4, requires_grad=True)
    bias = torch.full((5,), 0.5)

    with torch.no_grad():
        original_scores = torch.sigmoid(F.linear(x, weight).float())
        old_bias = bias.clone()
        flat_scores = original_scores.view(-1, 5)
        expected_token_indices, expected_expert_indices = _expected_routes(flat_scores, old_bias)
        expected_scores = flat_scores[expected_token_indices, expected_expert_indices]
        routes_per_token = torch.bincount(
            expected_token_indices, minlength=flat_scores.shape[0]
        )
        normalize_mask = routes_per_token[expected_token_indices] > 1
        denom = torch.zeros(flat_scores.shape[0])
        denom.index_add_(0, expected_token_indices, expected_scores)
        normalized_scores = expected_scores / denom[expected_token_indices]
        expected_scores = torch.where(normalize_mask, normalized_scores, expected_scores)
        expected_next_bias = router.dynamic_qb_quantile(original_scores, topk=2)

    scores, token_indices, tokens_per_expert = router.dynamic_qb_routing(
        x, weight, 5, 2, 'sigmoid', bias, 'average', 0.0, False, None
    )

    torch.testing.assert_close(bias, old_bias)
    torch.testing.assert_close(scores, expected_scores)
    # routes are grouped by expert
    torch.testing.assert_close(token_indices, expected_token_indices)
    torch.testing.assert_close(tokens_per_expert, torch.bincount(expected_expert_indices, minlength=5))

    scores.sum().backward()
    torch.testing.assert_close(bias, expected_next_bias)


def test_dynamic_qb_allows_two_forwards_before_backward():
    # Backward updates the threshold in place; that must not invalidate a pending backward.
    weight = torch.randn(5, 4, requires_grad=True)
    bias = torch.full((5,), 0.5)
    outputs = [
        router.dynamic_qb_routing(
            torch.randn(2, 3, 4), weight, 5, 2, 'sigmoid', bias, 'average', 0.5, False, None
        )[0]
        for _ in range(2)
    ]
    for scores in outputs:
        scores.sum().backward()
    assert weight.grad is not None


def test_dynamic_qb_globalnorm_matches_autograd():
    x = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]], requires_grad=True)
    weight = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
        requires_grad=True,
    )
    bias = torch.full((4,), 0.2)

    scores, token_indices, tokens_per_expert = router.dynamic_qb_routing(
        x, weight, 4, 2, 'sigmoid', bias, 'average', 0.0, True, None
    )

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    original_scores = torch.sigmoid(F.linear(x_ref, weight_ref).float())
    normalized_scores = original_scores / original_scores.sum(dim=-1, keepdim=True)
    flat_scores = normalized_scores.view(-1, 4)
    expected_token_indices, expected_expert_indices = _expected_routes(flat_scores, bias)
    expected_scores = flat_scores[expected_token_indices, expected_expert_indices]

    torch.testing.assert_close(token_indices, expected_token_indices)
    torch.testing.assert_close(tokens_per_expert, torch.bincount(expected_expert_indices, minlength=4))
    torch.testing.assert_close(scores, expected_scores)

    score_weights = torch.arange(1, scores.numel() + 1, dtype=scores.dtype)
    (scores * score_weights).sum().backward()
    (expected_scores * score_weights).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(weight.grad, weight_ref.grad)
    torch.testing.assert_close(
        bias, router.dynamic_qb_quantile(normalized_scores.detach(), topk=2)
    )


def test_dynamic_qb_topk_normalization_matches_autograd():
    x = torch.tensor(
        [[[2.0, 2.0], [2.0, 0.0], [-2.0, -2.0], [0.0, 0.0]]],
        requires_grad=True,
    )
    weight = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
        requires_grad=True,
    )
    bias = torch.full((4,), 0.5)

    scores, token_indices, tokens_per_expert = router.dynamic_qb_routing(
        x, weight, 4, 2, 'sigmoid', bias, 'average', 0.9, False, None
    )

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    flat_scores = torch.sigmoid(F.linear(x_ref, weight_ref).float()).view(-1, 4)
    expected_token_indices, expected_expert_indices = _expected_routes(flat_scores, bias)
    expected_scores = flat_scores[expected_token_indices, expected_expert_indices]
    routes_per_token = torch.bincount(expected_token_indices, minlength=4)
    normalize_mask = routes_per_token[expected_token_indices] > 1
    denom = torch.zeros(4)
    denom.index_add_(0, expected_token_indices, expected_scores)
    normalized_scores = expected_scores / denom[expected_token_indices]
    expected_scores = torch.where(normalize_mask, normalized_scores, expected_scores)

    torch.testing.assert_close(token_indices, expected_token_indices)
    torch.testing.assert_close(tokens_per_expert, torch.bincount(expected_expert_indices, minlength=4))
    torch.testing.assert_close(scores, expected_scores)

    score_weights = torch.arange(1, scores.numel() + 1, dtype=scores.dtype)
    (scores * score_weights).sum().backward()
    (expected_scores * score_weights).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(weight.grad, weight_ref.grad)


def test_dynamic_qb_globalnorm_scales_initial_sigmoid_bias():
    kwargs = dict(
        weight_std=0.02,
        in_features=64,
        num_experts=128,
        topk=4,
        score_func='sigmoid',
        device=torch.device('cpu'),
        dtype=torch.float32,
    )
    raw_bias = router.dynamic_qb_initial_bias(globalnorm=False, **kwargs)
    normalized_bias = router.dynamic_qb_initial_bias(globalnorm=True, **kwargs)
    torch.testing.assert_close(normalized_bias, raw_bias * (2.0 / 128))


def test_dynamic_qb_single_route_keeps_router_gradient():
    x = torch.ones(2, 3, 4, requires_grad=True)
    weight = torch.zeros(3, 4, requires_grad=True)
    with torch.no_grad():
        weight[0].fill_(0.1)
    bias = torch.tensor([0.5, 0.99, 0.99])

    scores, token_indices, tokens_per_expert = router.dynamic_qb_routing(
        x, weight, 3, 2, 'sigmoid', bias, 'average', 0.9, False, None
    )

    num_tokens = x.shape[0] * x.shape[1]
    torch.testing.assert_close(token_indices, torch.arange(num_tokens))
    torch.testing.assert_close(tokens_per_expert, torch.tensor([num_tokens, 0, 0]))
    assert not torch.allclose(scores, torch.ones_like(scores))

    scores.sum().backward()
    assert weight.grad is not None
    assert weight.grad[0].abs().sum() > 0


def test_dynamic_qb_allows_zero_routes():
    x = torch.randn(2, 3, 4, requires_grad=True)
    weight = torch.zeros(5, 4, requires_grad=True)
    bias = torch.full((5,), 0.9)

    scores, token_indices, tokens_per_expert = router.dynamic_qb_routing(
        x, weight, 5, 2, 'sigmoid', bias, 'average', 0.9, False, None
    )

    assert scores.numel() == 0
    assert token_indices.numel() == 0
    torch.testing.assert_close(tokens_per_expert, torch.zeros(5, dtype=torch.long))

    scores.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_dynamic_qb_scaling_preserves_normalized_score_sum():
    x = torch.ones(1, 2, 3, requires_grad=True)
    weight = torch.full((4, 3), 0.1, requires_grad=True)
    bias = torch.zeros(4)
    scaling_factor = 2.5

    scores, token_indices, _ = router.dynamic_qb_routing(
        x, weight, 4, 2, 'sigmoid', bias, 'average', 0.9, False, scaling_factor
    )

    expected = torch.tensor(scaling_factor / 4)
    torch.testing.assert_close(scores, torch.full_like(scores, expected))
    per_token = torch.zeros(2)
    per_token.index_add_(0, token_indices, scores.detach())
    torch.testing.assert_close(per_token, torch.full((2,), scaling_factor))


def _combine_inputs(num_experts, num_tokens, dim, device):
    # routes grouped by expert, as dynamic_qb_select returns them; token 7 gets no route
    generator = torch.Generator(device=device).manual_seed(0)
    mask = torch.rand(num_experts, num_tokens, generator=generator, device=device) < 0.5
    mask[:, 7] = False
    _, token_indices = torch.nonzero(mask, as_tuple=True)
    num_routes = token_indices.numel()
    values = torch.randn(num_routes, dim, generator=generator, device=device).to(torch.bfloat16)
    weights = torch.rand(num_routes, generator=generator, device=device)
    return token_indices, values, weights


@pytest.mark.parametrize('weighted', [False, True])
def test_dynamic_qb_combine_sums_routes_in_fp32(monkeypatch, weighted):
    num_tokens, dim = 200, 8
    token_indices, values, weights = _combine_inputs(8, num_tokens, dim, 'cpu')
    # 300 routes per chunk, so the ~800 routes are split at token boundaries
    monkeypatch.setattr(router, '_COMBINE_CHUNK_NUMEL', 300 * dim)
    lengths = torch.bincount(token_indices, minlength=num_tokens)
    chunks = router._token_chunks(lengths, token_indices.numel(), 300)
    assert len(chunks) > 1
    assert [c[0] for c in chunks[1:]] == [c[1] for c in chunks[:-1]]
    assert [c[2] for c in chunks[1:]] == [c[3] for c in chunks[:-1]]
    assert (chunks[0][0], chunks[-1][1], chunks[0][2], chunks[-1][3]) == (0, num_tokens, 0, token_indices.numel())

    out = router.dynamic_qb_combine(values, token_indices, num_tokens, weights if weighted else None)
    reference = torch.zeros(num_tokens, dim, dtype=torch.float64).index_add_(
        0, token_indices, values.double() * (weights.double().unsqueeze(1) if weighted else 1.0)
    )
    assert out.dtype == torch.bfloat16
    # fp32 accumulation: only the final bf16 rounding remains
    assert torch.all((out.double() - reference).abs() <= reference.abs() * 2 ** -8 + 1e-6)
    assert torch.all(out[7] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_dynamic_qb_combine_is_deterministic():
    # index_add_ accumulates with atomics, in a different order every run
    token_indices, values, weights = _combine_inputs(64, 4096, 256, 'cuda')
    outs = [router.dynamic_qb_combine(values, token_indices, 4096, weights) for _ in range(5)]
    assert all(torch.equal(outs[0], out) for out in outs[1:])


def test_dynamic_qb_router_has_no_auxiliary_loss():
    # the thresholds balance the load: a load balancing type meant for the top-k routers of the model is ignored
    dynamic_router = DynamicQBRouter(4, 8, 2)
    x = torch.randn(1, 2, 4)

    for load_balancing_type in [None, 'dot', 'entropy']:
        assert dynamic_router(x, load_balancing_type)[3] is None


def test_dynamic_qb_config_rejects_fused_blocks():
    with pytest.raises(AssertionError, match='not supported by fused blocks'):
        ModelConf(
            num_experts=4,
            num_activated_experts=2,
            expert_inter_dim=8,
            moe_router_type='dynamic_qb',
            fused_block=True,
            causal_attn_backend='flash',
        )


def test_routers_of_the_experts_and_of_the_values_are_configured_separately():
    moe = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=8)
    mova = moe | dict(num_values=4, num_activated_values=2)

    assert ModelConf().router_types == []
    assert ModelConf(**moe, moe_router_type='dynamic_qb').router_types == ['dynamic_qb']
    assert ModelConf(**mova).router_types == ['topk', 'topk']
    assert ModelConf(**mova, moe_router_type='dynamic_qb').router_types == ['dynamic_qb', 'topk']
    assert ModelConf(**mova, mova_value_router_type='dynamic_qb').router_types == ['topk', 'dynamic_qb']
    with pytest.raises(AssertionError):
        ModelConf(**mova, mova_value_router_type='expert_choice')

    # dynamic QB on either router keeps the fused blocks off
    for router in ['moe_router_type', 'mova_value_router_type']:
        with pytest.raises(AssertionError, match='not supported by fused blocks'):
            ModelConf(**mova, **{router: 'dynamic_qb'}, fused_block=True, causal_attn_backend='flash')

    # the selection bias needs a top-k router to act on
    bias = dict(moe_router_bias=True, moe_router_bias_update_rate=1e-3)
    ModelConf(**mova, **bias, moe_router_type='dynamic_qb')
    ModelConf(**mova, **bias, mova_value_router_type='dynamic_qb')
    for cfg in [moe | dict(moe_router_type='dynamic_qb'),
                mova | dict(moe_router_type='dynamic_qb', mova_value_router_type='dynamic_qb')]:
        with pytest.raises(AssertionError, match="top-k's"):
            ModelConf(**cfg, **bias)


def test_dynamic_qb_config_estimators():
    config = ModelConf(
        num_experts=4,
        num_activated_experts=2,
        expert_inter_dim=8,
        moe_router_type='dynamic_qb',
    )
    assert config.moe_router_qb_estimator == 'average'
    assert config.moe_router_qb_globalnorm

    for estimator in ['average', 'histogram', 'binary_search']:
        ModelConf(
            num_experts=4,
            num_activated_experts=2,
            expert_inter_dim=8,
            moe_router_type='dynamic_qb',
            moe_router_qb_estimator=estimator,
        )
    with pytest.raises(AssertionError):
        ModelConf(
            num_experts=4,
            num_activated_experts=2,
            expert_inter_dim=8,
            moe_router_type='dynamic_qb',
            moe_router_qb_estimator='quantile',
        )


def test_build_router_types():
    assert type(build_router('topk', 8, 4, 2)) is TopKRouter
    assert type(build_router('dynamic_qb', 8, 4, 2)) is DynamicQBRouter
    # the selection bias is top-k's: dynamic QB keeps its thresholds in the bias buffer
    torch.manual_seed(0)
    thresholds = build_router('dynamic_qb', 8, 4, 2).bias
    torch.manual_seed(0)
    torch.testing.assert_close(build_router('dynamic_qb', 8, 4, 2, bias=True, bias_update_rate=1e-3).bias, thresholds)
    assert thresholds.abs().sum() > 0
    with pytest.raises(ValueError, match='Unknown router type'):
        build_router('expert_choice', 8, 4, 2)


def test_routers_share_weight_initialization():
    torch.manual_seed(0)
    topk_router = TopKRouter(8, 4, 2, bias=True, bias_update_rate=1e-3)
    torch.manual_seed(0)
    dynamic_router = DynamicQBRouter(8, 4, 2)
    torch.manual_seed(0)
    expected = torch.empty(4, 8)
    init.xavier_normal_(expected)

    torch.testing.assert_close(topk_router.weight.data, expected, rtol=0, atol=0)
    torch.testing.assert_close(dynamic_router.weight.data, expected, rtol=0, atol=0)
    torch.testing.assert_close(topk_router.bias, torch.zeros(4))
    assert list(topk_router.state_dict()) == ['weight', 'bias']
    assert list(dynamic_router.state_dict()) == ['weight', 'bias']


@pytest.mark.parametrize('router_type', ['topk', 'dynamic_qb'])
def test_dispatch_and_combine_match_the_dense_mixture(router_type):
    # The modules that use a router only see dispatch and combine: together they must mix the expert
    # outputs of every token with its routing weights, whichever way the router selects experts.
    torch.manual_seed(0)
    bsz, seq_len, dim, num_experts, topk = 2, 5, 8, 6, 2
    router_module = build_router(router_type, dim, num_experts, topk)
    x = torch.randn(bsz, seq_len, dim)

    scores, indices, tokens_per_expert, aux_loss = router_module(x)
    permute_indices, state = router_module.dispatch(indices)
    assert aux_loss is None
    assert permute_indices.numel() == tokens_per_expert.sum()

    # the routes are grouped by expert; expert e scales its tokens by e + 1
    route_experts = torch.repeat_interleave(torch.arange(num_experts), tokens_per_expert)
    routes = x.view(-1, dim)[permute_indices] * (route_experts + 1).unsqueeze(1)
    out = router_module.combine(routes, scores, state, bsz, seq_len)

    weights = torch.zeros(bsz * seq_len, num_experts)
    if router_type == 'topk':
        weights.scatter_(1, indices.view(-1, topk), scores.view(-1, topk))
    else:
        weights[indices, route_experts] = scores
    expected = (weights * torch.arange(1, num_experts + 1)).sum(dim=1, keepdim=True) * x.view(-1, dim)
    torch.testing.assert_close(out, expected.view(bsz, seq_len, dim), rtol=1e-5, atol=1e-6)
