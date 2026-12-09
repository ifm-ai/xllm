"""LatentMoE and the routers in the unfused blocks.

NormalizedLatentMoE runs the routed experts in a latent space of the residual stream; the blocks pick it or
NormalizedMoE from the config, and either one builds its router (top-k or dynamic QB) from the config too. The
modules are checked against a plain-torch reference, and every MoE block (Transformer or Gekko, MoE or MoVA) is
run forward and backward with each router and with and without the latent space.

The config, shape and accounting tests run on CPU; the forward tests need a GPU (norm and attention kernels).
"""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import tests.health.helpers  # noqa: F401  (installs the CPU stubs before any xllm import)
from xllm.config import ModelConf
from xllm.distributed import destroy_model_parallel, initialize_model_parallel
from xllm.models.blocks import GekkoMoEBlock, GekkoMoVABlock, TransformerMoEBlock, TransformerMoVABlock
from xllm.models.blocks.mha_moe import moe_num_params
from xllm.modules.moe import NormalizedLatentMoE, NormalizedMoE
from xllm.modules.moe.moe import moe_layer_ids

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='MoE kernels require CUDA')

MOE = dict(model_dim=16, num_heads=2, num_experts=8, num_activated_experts=2, num_shared_experts=1, expert_inter_dim=12)
MOVA = MOE | dict(num_values=4, num_activated_values=2)
BLOCKS = {
    'transformer moe': (TransformerMoEBlock, MOE),
    'transformer mova': (TransformerMoVABlock, MOVA),
    'gekko moe': (GekkoMoEBlock, MOE | dict(arch='gekko', timenorm_num_groups=4)),
    'gekko mova': (GekkoMoVABlock, MOVA | dict(arch='gekko', timenorm_num_groups=4)),
}


@pytest.fixture(scope='module')
def one_rank():
    dist.init_process_group('nccl', rank=0, world_size=1, store=dist.HashStore())
    initialize_model_parallel(1, 1, timeout=600)
    yield
    destroy_model_parallel()
    dist.destroy_process_group()


@pytest.fixture
def block(request):
    # builds a block: the Gekko attention initializes its parameters on the GPU and broadcasts them
    def build(block_cls, cfg, layer_id=0):
        if block_cls in (GekkoMoEBlock, GekkoMoVABlock):
            request.getfixturevalue('one_rank')
        return block_cls(cfg, layer_id=layer_id)
    return build


def _reference_moe(
    x,
    router_w,
    expert_w1,
    expert_w2,
    expert_w3,
    topk,
    routing_type,
    qb_bias=None,
    qb_globalnorm=False,
    w_down=None,
    w_up=None,
    latent_norm_w=None,
    post_rmsnorm=False,
    norm_eps=1e-6,
):
    # the routed experts of a (latent) MoE on the normalized tokens x: T x D
    logits = F.linear(x, router_w)
    if routing_type == 'topk':
        scores = F.softmax(logits, dim=-1, dtype=torch.float32)
        selected_experts = torch.topk(scores, topk, dim=-1)[1]
        routing_scores = torch.gather(scores, dim=-1, index=selected_experts)
        if topk > 1:
            routing_scores = routing_scores / routing_scores.sum(dim=-1, keepdim=True)
        token_indices = torch.arange(x.shape[0], device=x.device).repeat_interleave(topk)
        expert_indices = selected_experts.flatten()
        routing_scores = routing_scores.flatten()
    else:
        assert routing_type == 'dynamic_qb'
        scores = torch.sigmoid(logits.to(torch.float32))
        if qb_globalnorm:
            scores = scores / scores.sum(dim=-1, keepdim=True)
        active_mask = scores > qb_bias.view(1, -1)
        token_indices, expert_indices = torch.nonzero(active_mask, as_tuple=True)
        routing_scores = scores[token_indices, expert_indices]
        if topk > 1 and not qb_globalnorm:
            routes_per_token = torch.bincount(token_indices, minlength=x.shape[0])
            normalize_mask = routes_per_token[token_indices] > 1
            score_mass = torch.zeros(x.shape[0], device=x.device, dtype=routing_scores.dtype)
            score_mass.index_add_(0, token_indices, routing_scores)
            normalized_scores = routing_scores / score_mass[token_indices]
            routing_scores = torch.where(normalize_mask, normalized_scores, routing_scores)
    routing_scores = routing_scores.to(x)

    routed_x = x if w_down is None else F.linear(x, w_down)
    routed_out = torch.zeros_like(routed_x)
    for expert_id in range(expert_w1.shape[0]):
        selected = torch.nonzero(expert_indices == expert_id, as_tuple=True)[0]
        if selected.numel() == 0:
            continue
        expert_tokens = token_indices[selected]
        expert_x = routed_x[expert_tokens]
        hidden = F.silu(F.linear(expert_x, expert_w1[expert_id]))
        hidden = hidden * F.linear(expert_x, expert_w3[expert_id])
        expert_out = F.linear(hidden, expert_w2[expert_id])
        expert_out = expert_out * routing_scores[selected].unsqueeze(1)
        routed_out.index_add_(0, expert_tokens, expert_out)

    if post_rmsnorm:
        routed_out = routed_out * torch.rsqrt(routed_out.square().mean(dim=-1, keepdim=True) + norm_eps)
        if latent_norm_w is not None:
            routed_out = routed_out * (latent_norm_w + 1.0)
    return routed_out if w_up is None else F.linear(routed_out, w_up)


def test_latent_moe_config_validation():
    cfg = ModelConf(**MOE, moe_latent_alpha=4)
    assert cfg.moe_latent_dim == 4
    assert cfg.effective_num_experts == 32
    assert cfg.effective_num_activated_experts == 8

    cfg = ModelConf(**MOE)
    assert cfg.moe_latent_dim is None
    assert cfg.effective_num_experts == 8
    assert cfg.effective_num_activated_experts == 2

    # every architecture and MoVA take the latent space
    for arch in ['transformer', 'gekko']:
        ModelConf(**MOVA, arch=arch, moe_latent_alpha=4, moe_latent_post_rmsnorm=True)

    for alpha in [1, 3]:  # alpha must be above 1 and divide model_dim
        with pytest.raises(AssertionError):
            ModelConf(**MOE, moe_latent_alpha=alpha)

    with pytest.raises(AssertionError, match='requires routed experts'):
        ModelConf(model_dim=16, num_heads=2, moe_latent_alpha=4)

    with pytest.raises(AssertionError, match='requires moe_latent_alpha'):
        ModelConf(**MOE, moe_latent_post_rmsnorm=True)

    with pytest.raises(AssertionError, match='not supported by fused blocks'):
        ModelConf(**MOE, moe_latent_alpha=4, fused_block=True, causal_attn_backend='flash')


def test_latent_moe_keeps_the_router_and_shared_experts_in_the_residual_stream():
    moe = NormalizedLatentMoE(
        layer_id=0,
        model_dim=16,
        latent_dim=4,
        expert_inter_dim=12,
        num_experts=8,
        num_activated_experts=2,
        num_shared_experts=1,
        expert_backend='sequential',
        router_score_func='softmax',
    )

    assert moe.router.weight.shape == (8, 16)
    assert moe.w_down.weight.shape == (4, 16)
    assert moe.w_up.weight.shape == (16, 4)
    assert moe.experts.weight1.shape == (8 * 12, 4)
    assert moe.experts.weight2.shape == (8 * 4, 12)
    assert moe.fc1.weight.shape == (12, 16)
    assert moe.fc2.weight.shape == (16, 12)
    assert moe.latent_norm is None

    with pytest.raises(AssertionError, match='Invalid latent dim'):
        NormalizedLatentMoE(
            layer_id=0, model_dim=16, latent_dim=16, expert_inter_dim=12,
            num_experts=8, num_activated_experts=2, num_shared_experts=1,
        )


def test_latent_post_rmsnorm_is_explicit():
    moe = NormalizedLatentMoE(
        layer_id=0,
        model_dim=16,
        latent_dim=4,
        latent_post_rmsnorm=True,
        expert_inter_dim=12,
        num_experts=8,
        num_activated_experts=2,
        num_shared_experts=1,
        rmsnorm_eps=1e-6,
        stream_eps_scale=4.0,
    )
    assert moe.latent_norm.weight.shape == (4,)
    assert torch.count_nonzero(moe.latent_norm.weight) == 0
    # the latent space is not the residual stream: its eps is not scaled
    assert moe.latent_norm.eps == 1e-6


def test_latent_projections_are_muon_weights():
    moe = NormalizedLatentMoE(
        layer_id=0, model_dim=16, latent_dim=4, expert_inter_dim=12,
        num_experts=8, num_activated_experts=2, num_shared_experts=1,
    )
    # row-parallel weights [out, in / TP], each one Newton-Schulz matrix
    for proj in (moe.w_down, moe.w_up):
        spec = vars(proj)['muon_specs']['weight']
        assert spec.tp_dim == 1
        assert len(spec.blocks(tuple(proj.weight.shape))) == 1
    assert set(vars(moe.experts)['muon_specs']) == {'weight1', 'weight2', 'weight3'}


@pytest.mark.parametrize('name', [pytest.param(n, marks=requires_cuda) if n.startswith('gekko') else n for n in BLOCKS])
@pytest.mark.parametrize('router_type', ['topk', 'dynamic_qb'])
@pytest.mark.parametrize('latent', [None, 'latent', 'latent post rmsnorm'])
def test_blocks_build_the_configured_moe(block, name, router_type, latent):
    block_cls, overrides = BLOCKS[name]
    cfg = ModelConf(
        **overrides,
        apply_rmsnorm=True,
        moe_router_type=router_type,
        moe_latent_alpha=4 if latent else None,
        moe_latent_post_rmsnorm=latent == 'latent post rmsnorm',
    )
    blk = block(block_cls, cfg)
    moe = blk.moe

    assert type(moe) is (NormalizedLatentMoE if latent else NormalizedMoE)
    assert moe.router.routing_type == router_type
    assert moe.n_experts == cfg.effective_num_experts == (32 if latent else 8)
    assert moe.topk == cfg.effective_num_activated_experts == (8 if latent else 2)
    assert moe.router.weight.shape == (moe.n_experts, 16)
    assert moe.experts.weight1.shape == (moe.n_experts * 12, 4 if latent else 16)
    assert moe_layer_ids(blk) == [0]

    # the accounting counts the parameters the MoE holds
    moe_params, activated_moe_params = moe_num_params(
        16, 12, moe.n_experts, moe.topk, 1, True, cfg.residual_func, cfg.residual_heads,
        cfg.moe_latent_dim, cfg.moe_latent_post_rmsnorm and cfg.norm_affine,
    )
    assert moe_params == sum(p.numel() for p in moe.parameters())
    assert moe_params - activated_moe_params == (4 if latent else 16) * 12 * 3 * (moe.n_experts - moe.topk)
    # and the block adds them to what it counts for its attention
    plain_block = block(block_cls, ModelConf(**overrides, apply_rmsnorm=True))
    plain_moe_params = sum(p.numel() for p in plain_block.moe.parameters())
    assert blk.num_parameters()[0] - moe_params == plain_block.num_parameters()[0] - plain_moe_params


@pytest.mark.parametrize('name', [pytest.param(n, marks=requires_cuda) if n.startswith('gekko') else n
                                  for n in BLOCKS if n.endswith('mova')])
@pytest.mark.parametrize('moe_router_type', ['topk', 'dynamic_qb'])
@pytest.mark.parametrize('mova_value_router_type', ['topk', 'dynamic_qb'])
def test_mova_blocks_build_the_configured_value_router(block, name, moe_router_type, mova_value_router_type):
    block_cls, overrides = BLOCKS[name]
    cfg = ModelConf(**overrides, moe_router_type=moe_router_type, mova_value_router_type=mova_value_router_type,
                    moe_router_qb_decay=0.5)
    blk = block(block_cls, cfg)
    values = blk.mova if name.startswith('transformer') else blk.mega

    assert blk.moe.router.routing_type == moe_router_type
    assert values.router.routing_type == mova_value_router_type
    assert values.router.weight.shape == (4, 16)
    assert values.router.topk == 2
    if mova_value_router_type == 'dynamic_qb':
        assert values.router.decay == 0.5


def test_blocks_pass_the_router_settings():
    cfg = ModelConf(
        **MOE,
        moe_router_type='dynamic_qb',
        moe_router_qb_estimator='histogram',
        moe_router_qb_decay=0.5,
        moe_router_qb_globalnorm=False,
        moe_router_scaling_factor=2.5,
        moe_latent_alpha=2,
    )
    router = TransformerMoEBlock(cfg, layer_id=3).moe.router
    assert (router.estimator, router.decay, router.globalnorm) == ('histogram', 0.5, False)
    assert router.scaling_factor == 2.5
    assert router.topk == 4 and router.num_experts == 16


@requires_cuda
@pytest.mark.parametrize('latent', [None, 'latent', 'latent post rmsnorm'])
@pytest.mark.parametrize('routing', ['topk', 'dynamic_qb', 'dynamic_qb globalnorm'])
def test_unfused_moe_matches_reference(routing, latent):
    torch.manual_seed(2)
    routing_type = routing.split()[0]
    globalnorm = routing.endswith('globalnorm')
    post_rmsnorm = latent == 'latent post rmsnorm'
    # The CUDA RMSNorm kernel needs at least 128 features.
    model_dim, routed_dim = 256, 128 if latent else 256
    kwargs = dict(
        layer_id=0,
        model_dim=model_dim,
        expert_inter_dim=32,
        num_experts=4,
        num_activated_experts=2,
        num_shared_experts=0,
        expert_backend='sequential',
        router_type=routing_type,
        router_score_func='softmax' if routing_type == 'topk' else 'sigmoid',
        router_qb_globalnorm=globalnorm,
        apply_rmsnorm=True,
        norm_affine=post_rmsnorm,
    )
    if latent:
        moe = NormalizedLatentMoE(latent_dim=routed_dim, latent_post_rmsnorm=post_rmsnorm, **kwargs).cuda()
    else:
        moe = NormalizedMoE(**kwargs).cuda()
    if post_rmsnorm:
        with torch.no_grad():
            moe.latent_norm.weight.normal_()
    x = torch.randn(2, 3, model_dim, device='cuda')

    with torch.no_grad():
        normalized_x = moe.norm(x).view(-1, model_dim)
        reference_out = _reference_moe(
            normalized_x,
            moe.router.weight,
            moe.experts.weight1.view(4, 32, routed_dim),
            moe.experts.weight2.view(4, routed_dim, 32),
            moe.experts.weight3.view(4, 32, routed_dim),
            moe.topk,
            routing_type,
            qb_bias=moe.router.bias.clone() if routing_type == 'dynamic_qb' else None,
            qb_globalnorm=globalnorm,
            w_down=moe.w_down.weight if latent else None,
            w_up=moe.w_up.weight if latent else None,
            latent_norm_w=moe.latent_norm.weight if post_rmsnorm else None,
            post_rmsnorm=post_rmsnorm,
        )
    out, aux_loss = moe(x)

    assert aux_loss is None
    assert reference_out.abs().sum() > 0
    # the module adds the residual
    torch.testing.assert_close((out - x).view_as(reference_out), reference_out, rtol=1e-4, atol=1e-4)


TOK = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
MODEL = dict(model_dim=256, num_layers=3, num_heads=4, ffn_hidden_dim=512, vocab_size=512, swiglu=True,
             init_mode='gaussian', init_std=0.02, chunk_size=64, causal_attn_backend='flash',
             apply_rmsnorm=True, num_dense_layers=1, num_experts=4, num_activated_experts=2, num_shared_experts=1,
             expert_inter_dim=128, moe_router_score_func='sigmoid', moe_router_scaling_factor=2.5)
ARCHS = {
    'transformer': dict(),
    'gekko': dict(arch='gekko', init_mode='he', init_std=None, sca_backend='swift'),
}


def _build_model(arch, cfg):
    if arch == 'gekko':
        from xllm.models.gekko import Gekko as cls
    else:
        from xllm.models.transformer import Transformer as cls
    torch.manual_seed(0)
    return cls(ModelConf(**cfg), TOK).cuda().to(torch.bfloat16).train()


def _value_routers(model):
    # the MoVA attention is `mova` in the Transformer blocks and `mega` in the Gekko ones
    return [(layer.mova if hasattr(layer, 'mova') else layer.mega).router for layer in model.layers[1:]]


def _tokens():
    g = torch.Generator().manual_seed(1)
    tokens = torch.randint(3, MODEL['vocab_size'], (2, 256), generator=g).cuda()
    tokens[:, 100] = TOK.eos_id  # two segments
    return tokens, torch.roll(tokens, -1, 1)


@requires_cuda
@pytest.mark.parametrize('latent', [None, 'latent', 'latent post rmsnorm'])
@pytest.mark.parametrize('router_type', ['topk', 'dynamic_qb'])
@pytest.mark.parametrize('mova', [None, 'topk', 'dynamic_qb'])
@pytest.mark.parametrize('arch', ARCHS)
def test_unfused_models_train_with_every_moe(one_rank, arch, mova, router_type, latent):
    cfg = MODEL | ARCHS[arch] | dict(
        moe_router_type=router_type,
        moe_latent_alpha=2 if latent else None,
        moe_latent_post_rmsnorm=latent == 'latent post rmsnorm',
    )
    if mova:
        cfg |= dict(num_values=4, num_activated_values=2, apply_attn_gate=True, mova_value_router_type=mova)
    model = _build_model(arch, cfg)

    moes = [layer.moe for layer in model.layers[1:]]
    assert all(type(moe) is (NormalizedLatentMoE if latent else NormalizedMoE) for moe in moes)
    assert all(moe.router.routing_type == router_type for moe in moes)
    routers = [moe.router for moe in moes] + (_value_routers(model) if mova else [])
    assert [router.routing_type for router in routers] == [router_type] * len(moes) + ([mova] * len(moes) if mova else [])
    thresholds = [(router, router.bias.clone()) for router in routers if router.routing_type == 'dynamic_qb']

    tokens, targets = _tokens()
    out, aux_loss, _ = model(tokens, True, targets, None, None, 0, True)
    loss = out.float().mean()
    loss.backward()

    assert aux_loss is None
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None, f'{name} has no gradient'
        assert torch.isfinite(p.grad).all(), f'{name} has a non-finite gradient'
    for router in routers:
        assert router.weight.grad.abs().sum() > 0
    for moe in moes:
        if latent:
            assert moe.w_down.weight.grad.abs().sum() > 0
            assert moe.w_up.weight.grad.abs().sum() > 0
    # backward moves the thresholds towards the score quantiles
    assert all(not torch.equal(router.bias, before) for router, before in thresholds)


@requires_cuda
@pytest.mark.parametrize('routers', ['topk topk', 'dynamic_qb topk', 'topk dynamic_qb'])
@pytest.mark.parametrize('arch', ARCHS)
def test_auxiliary_loss_comes_from_the_topk_routers(one_rank, arch, routers):
    # A MoVA block has a router of the experts and a router of the values. The load-balancing loss is the mean
    # over the top-k ones: a dynamic QB router balances with its thresholds and has no loss.
    moe_router_type, mova_value_router_type = routers.split()
    model = _build_model(arch, MODEL | ARCHS[arch] | dict(
        num_values=4, num_activated_values=2, apply_attn_gate=True,
        moe_router_type=moe_router_type, mova_value_router_type=mova_value_router_type,
    ))
    tokens, targets = _tokens()
    out, aux_loss, _ = model(tokens, True, targets, None, 'dot', 0, True)

    assert aux_loss is not None and torch.isfinite(aux_loss)
    (0 * out.float().mean() + aux_loss.float()).backward()
    last = model.layers[-1]
    last_routers = {'moe': last.moe.router, 'mova': _value_routers(model)[-1]}
    for name, router in last_routers.items():
        grad = router.weight.grad
        if router.routing_type == 'topk':
            assert grad is not None and grad.abs().sum() > 0, f'{name} router has no auxiliary gradient'
    # nothing follows the MoE of the last layer: its dynamic QB router is not on the path of any auxiliary loss
    if moe_router_type == 'dynamic_qb':
        assert last.moe.router.weight.grad is None or last.moe.router.weight.grad.abs().sum() == 0
