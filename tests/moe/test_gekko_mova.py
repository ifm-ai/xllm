"""Gekko blocks with mixture-of-value attention and an MoE (GekkoMoVABlock).

The CPU tests check block selection, parameter counting, and the routed value projection against a
plain-torch reference. The GPU tests run the whole block, whose GDA kernels need CUDA:

    pytest tests/moe/test_gekko_mova.py             # CPU tests run anywhere, GPU tests skip without CUDA
"""
import pytest
import torch
import torch.nn.functional as F

from tests.moe.test_gekko_moe import (  # also installs the CPU stubs before any xllm import
    GEKKO, GPU, MOE, TOKENIZER, DTYPE, TOL, conf, cuda, gpu_conf, numel, to_gpu,
)
from xllm.models.blocks import GekkoBlock, GekkoMoVABlock, TransformerMoVABlock
from xllm.models.gekko import Gekko
from xllm.models.hybrid import HybridGekko
from xllm.modules.moe.mova import mova_layer_ids

MOVA = MOE | dict(num_values=4, num_activated_values=2, mova_backend="sequential")  # MoVA requires MoE


# Which block each layer gets

def test_gekko_layers_after_the_dense_ones_get_mova():
    model = Gekko(conf(**MOVA), TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, GekkoMoVABlock, GekkoMoVABlock]
    assert mova_layer_ids(model) == [1, 2]


def test_hybrid_gekko_layers_get_mova_like_its_attention_layers():
    cfg = conf(**MOVA, arch="hybrid", num_layers=4, full_attn_layer_list="1,3")
    model = HybridGekko(cfg, TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, TransformerMoVABlock, GekkoMoVABlock, TransformerMoVABlock]
    assert mova_layer_ids(model) == [1, 2, 3]


def test_fused_block_is_rejected_for_gekko_mova_in_training():
    block = GekkoMoVABlock(conf(**MOVA, fused_block=True), layer_id=1).train()
    x = torch.randn(2, 8, GEKKO["model_dim"])
    with pytest.raises(NotImplementedError, match="fused_block"):
        block(x, None)


# Parameter counting

COUNT_CASES = {
    "rmsnorm": {},
    "layernorm": dict(apply_rmsnorm=False),
    "softdelta": dict(attn_act_func="softdelta"),
    "bias_term": dict(apply_bias_term=True),
    "awm_gate": dict(apply_awm_gate=True),
    "v_head_dim": dict(v_head_dim=4),
    "shared_expert": dict(num_shared_experts=1),
    "router_bias": dict(moe_router_bias=True, moe_router_bias_update_rate=1e-3),  # buffers, not parameters
    "one_value": dict(num_values=1, num_activated_values=1),
}


@pytest.mark.parametrize("overrides", COUNT_CASES.values(), ids=COUNT_CASES.keys())
def test_gekko_mova_counts_every_parameter(overrides):
    block = GekkoMoVABlock(conf(**(MOVA | overrides)), layer_id=1)
    total, activated = block.num_parameters()
    assert total == numel(block)
    gda, experts = block.gda, block.moe.experts
    inactive_values = (gda.n_values - gda.topk) * gda.mdim * gda.num_kv_heads * gda.v_head_dim
    inactive_experts = (experts.n_experts - block.moe.topk) * 3 * experts.model_dim * experts.inter_dim
    assert activated == total - inactive_values - inactive_experts


def test_dense_value_projection_is_gone():
    gda = GekkoMoVABlock(conf(**MOVA), layer_id=1).gda
    names = {name for name, _ in gda.named_parameters()}
    assert "wv.bias" not in names and "v_bias" not in names and {"wv.weight", "router.weight"} <= names
    assert gda.wv.weight.shape == (MOVA["num_values"] * gda.num_kv_heads * gda.v_head_dim, gda.mdim)
    # silu once, per value projection: the MoVA value conv drops the silu the dense one has
    assert gda.v_conv.activation is None and GekkoBlock(conf(), layer_id=1).gda.v_conv.activation == "silu"


# The routed value projection against plain torch

@pytest.mark.parametrize("overrides", [{}, dict(moe_router_score_func="softmax"), dict(v_head_dim=4),
                                       dict(moe_router_scaling_factor=2.5)],
                         ids=["sigmoid", "softmax", "v_head_dim", "scaling"])
def test_routed_value_is_the_score_weighted_sum_of_the_chosen_projections(overrides):
    torch.manual_seed(0)
    gda = GekkoMoVABlock(conf(**(MOVA | overrides)), layer_id=1).gda
    x = torch.randn(2, 8, GEKKO["model_dim"], requires_grad=True)
    x_ = x.detach().clone().requires_grad_()

    out, aux_loss = gda._project_value(x, x, None)  # TP = 1: the gathered input is the input
    assert aux_loss is None

    # reference: the router's own choice, then each chosen projection's silu output weighted by its score
    scores, indices, _, _ = gda.router(x_, None)
    w = gda.wv.weight.view(gda.n_values, gda.num_kv_heads * gda.v_head_dim, gda.mdim)
    chosen = F.silu(torch.einsum("bld,blkvd->blkv", x_, w[indices]))
    expected = (scores.unsqueeze(-1).to(chosen) * chosen).sum(dim=2)
    torch.testing.assert_close(out, expected)

    params = [gda.wv.weight, gda.router.weight]
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, [x] + params, grad)
    want = torch.autograd.grad(expected, [x_] + params, grad)
    for name, g, w_ in zip(["x", "wv", "router"], got, want):
        torch.testing.assert_close(g, w_, msg=name)


def test_routed_value_returns_the_router_aux_loss():
    torch.manual_seed(0)
    gda = GekkoMoVABlock(conf(**MOVA), layer_id=1).gda
    x = torch.randn(2, 8, GEKKO["model_dim"])
    _, aux_loss = gda._project_value(x, x, "dot")
    _, _, _, expected = gda.router(x, "dot")
    torch.testing.assert_close(aux_loss, expected)


# The whole block (GDA kernels need CUDA)

GPU_MOVA = MOVA | dict(mova_backend="torch")


@cuda
@pytest.mark.parametrize("load_balancing_type", [None, "dot", "entropy"])
def test_gekko_mova_block_trains(load_balancing_type):
    torch.manual_seed(0)
    block = to_gpu(GekkoMoVABlock(gpu_conf(**(GPU_MOVA | dict(num_shared_experts=1))), layer_id=1)).train()
    x = torch.randn(2, 2 * GPU["chunk_size"], GPU["model_dim"], device="cuda", dtype=DTYPE, requires_grad=True)
    out, aux_loss, cache = block(x, None, moe_router_load_balancing_type=load_balancing_type)
    assert out.shape == x.shape and cache is None
    assert (aux_loss is None) == (load_balancing_type is None)
    loss = out.float().square().mean() + (0 if aux_loss is None else aux_loss)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for name, p in block.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@cuda
def test_gekko_mova_inference_with_cache_matches_one_pass():
    from xllm.models import init_cache

    torch.manual_seed(0)
    model = to_gpu(Gekko(gpu_conf(**GPU_MOVA), TOKENIZER)).eval()
    chunk = GPU["chunk_size"]
    tokens = torch.randint(3, GEKKO["vocab_size"], (2, 2 * chunk), device="cuda")

    with torch.no_grad():
        full, _, _ = model(tokens, multi_segments=False, cache=init_cache(model))
        cache = init_cache(model)
        first, _, cache = model(tokens[:, :chunk], multi_segments=False, cache=cache)
        second, _, _ = model(tokens[:, chunk:], multi_segments=False, cache=cache)
    torch.testing.assert_close(torch.cat([first, second], dim=1), full, **TOL)
