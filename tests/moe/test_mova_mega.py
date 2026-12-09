"""Gekko blocks with mixture-of-value Mega attention and an MoE (GekkoMoVABlock).

The CPU tests check block selection, parameter counting and the Muon blocks of the routed value projection.
The GPU tests run the Mega kernels (timestep norm, CEMA, SCA, AWM), which need CUDA: the routed value
projection against a plain-torch reference (read out of the real forward with hooks), training, and
cached inference:

    PYTHONPATH=. pytest tests/moe/test_mova_mega.py     # CPU tests run anywhere, GPU tests skip without CUDA
"""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import tests.health.helpers  # noqa: F401  installs the CPU stubs before any xllm import
from xllm.config import ModelConf
from xllm.models.blocks import GekkoBlock, GekkoMoEBlock, GekkoMoVABlock, TransformerMoVABlock
from xllm.models.gekko import Gekko
from xllm.models.hybrid import HybridGekko
from xllm.modules.moe import mova_layer_ids
from xllm.modules.rotary_positional_embedding import RotaryEmbedding

TOKENIZER = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
GEKKO = dict(
    arch="gekko", num_layers=3, model_dim=16, num_heads=2, num_kv_heads=1, head_dim=8, cema_ndim=2,
    ffn_hidden_dim=32, apply_rmsnorm=True, swiglu=True, vocab_size=11, chunk_size=4, timenorm_num_groups=2,
)
# torch backends so the MoE and the routed values run on CPU; MoVA requires MoE
MOVA = dict(
    num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1,
    moe_expert_backend="sequential", moe_permutation_backend="torch",
    num_values=4, num_activated_values=2, mova_backend="sequential",
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Mega kernels need CUDA")


def conf(**overrides):
    return ModelConf(**(GEKKO | MOVA | overrides))


def numel(module):
    return sum(p.numel() for p in module.parameters())


@pytest.fixture(autouse=True)
def cpu_cema_init(monkeypatch):
    # MultiHeadComplexEMA's init moves a random permutation to CUDA and broadcasts it; on CPU keep it local.
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    if not dist.is_initialized():
        monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)


# Which block each layer gets

def test_gekko_layers_after_the_dense_ones_get_mova():
    model = Gekko(conf(), TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, GekkoMoVABlock, GekkoMoVABlock]
    assert mova_layer_ids(model) == [1, 2]


def test_gekko_without_values_gets_moe():
    model = Gekko(conf(num_values=0), TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, GekkoMoEBlock, GekkoMoEBlock]
    assert mova_layer_ids(model) == []


def test_hybrid_gekko_layers_get_mova_like_its_attention_layers():
    model = HybridGekko(conf(arch="hybrid", num_layers=4, full_attn_layer_list="1,3"), TOKENIZER)
    assert [type(layer) for layer in model.layers] == [
        GekkoBlock, TransformerMoVABlock, GekkoMoVABlock, TransformerMoVABlock
    ]
    assert mova_layer_ids(model) == [1, 2, 3]


def test_fused_block_is_rejected_for_gekko_mova_in_training():
    block = GekkoMoVABlock(conf(fused_block=True), layer_id=1).train()
    with pytest.raises(NotImplementedError):
        block(torch.randn(2, 8, GEKKO["model_dim"]), None)


# Parameter counting

COUNT_CASES = {
    "base": {},
    "softdelta": dict(attn_act_func="softdelta"),
    "bias_term": dict(apply_bias_term=True),
    "awm_gate": dict(apply_awm_gate=True),
    "conv": dict(apply_conv_in_sca=True),
    "v_head_dim": dict(v_head_dim=4),
    "kv_heads": dict(num_kv_heads=2),
    "shared_expert": dict(num_shared_experts=1),
    "router_bias": dict(moe_router_bias=True, moe_router_bias_update_rate=1e-3),  # buffers, not parameters
    "one_value": dict(num_values=1, num_activated_values=1),
}


@pytest.mark.parametrize("overrides", COUNT_CASES.values(), ids=COUNT_CASES.keys())
def test_gekko_mova_counts_every_parameter(overrides):
    block = GekkoMoVABlock(conf(**overrides), layer_id=1)
    total, activated = block.num_parameters()
    assert total == numel(block)
    mega, moe = block.mega, block.moe
    inactive_values = (mega.n_values - mega.topk) * mega.mdim * mega.num_kv_heads * mega.v_head_dim
    inactive_experts = (moe.n_experts - moe.topk) * 3 * mega.mdim * moe.inter_dim
    assert activated == total - inactive_values - inactive_experts


@pytest.mark.parametrize("overrides", COUNT_CASES.values(), ids=COUNT_CASES.keys())
def test_gekko_moe_still_counts_every_parameter(overrides):
    block = GekkoMoEBlock(conf(**(overrides | dict(num_values=0))), layer_id=1)
    assert block.num_parameters()[0] == numel(block)


def test_value_projection_is_routed():
    mega = GekkoMoVABlock(conf(apply_conv_in_sca=True), layer_id=1).mega
    names = {name for name, _ in mega.named_parameters()}
    assert {"wv.weight", "router.weight"} <= names and "wv.bias" not in names
    assert mega.wv.weight.shape == (MOVA["num_values"] * mega.num_kv_heads * mega.v_head_dim, mega.mdim)
    # silu once per value projection, so the value conv is linear (the dense Mega one ends in a silu)
    assert mega.v_conv.activation is None


# Muon: one Newton-Schulz block per value projection and kv head

@pytest.mark.parametrize("overrides", [{}, dict(v_head_dim=4), dict(num_kv_heads=2, v_head_dim=4)],
                         ids=["same_dims", "v_head_dim", "kv_heads_v_head_dim"])
def test_routed_value_muon_blocks(overrides):
    mega = GekkoMoVABlock(conf(**overrides), layer_id=1).mega
    blocks = mega.wv.muon_specs["weight"].blocks(tuple(mega.wv.weight.shape))
    assert len(blocks) == mega.n_values * mega.num_kv_heads
    assert {b.shape for b in blocks} == {(mega.v_head_dim, mega.mdim)}


# The whole block (Mega kernels need CUDA)

GPU = dict(model_dim=256, num_heads=4, num_kv_heads=2, head_dim=64, chunk_size=64, timenorm_num_groups=4,
           mova_backend="torch")
DTYPE = torch.bfloat16
TOL = dict(atol=2e-2, rtol=2e-2)


def gpu_conf(**overrides):
    return conf(**(GPU | overrides))


def to_gpu(module):
    return module.to(device="cuda", dtype=DTYPE)


def gpu_freqs_cis(seq_len):
    # the Mega SCA applies RoPE over the full head_dim (rope_head_dim=None); Gekko.forward builds the same freqs
    cfg = gpu_conf()
    return RotaryEmbedding(cfg.head_dim, cfg.chunk_size * 16, base=cfg.rope_base).get_freqs_cis(0, seq_len, "cuda")


def rel_err(got, want):
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


# The routed value projection against plain torch, read out of the real forward: the router's input (the
# timenorm output) and the value SCA gets, which with the value conv off is the routed value itself.

@cuda
@pytest.mark.parametrize("overrides", [{}, dict(moe_router_score_func="softmax"), dict(moe_router_scaling_factor=2.5),
                                       dict(num_kv_heads=4)],
                         ids=["sigmoid", "softmax", "scaling", "kv_heads"])
@pytest.mark.parametrize("load_balancing_type", [None, "dot"])
def test_routed_value_is_the_score_weighted_sum_of_the_chosen_projections(overrides, load_balancing_type):
    torch.manual_seed(0)
    mega = to_gpu(GekkoMoVABlock(gpu_conf(**overrides), layer_id=1)).train().mega
    assert not mega.causal_conv
    x = torch.randn(2, 2 * GPU["chunk_size"], GPU["model_dim"], device="cuda", dtype=DTYPE, requires_grad=True)

    # the hooks must return None: a pre-hook's return value replaces the module's inputs
    seen = {}
    hooks = [
        mega.router.register_forward_pre_hook(lambda m, args: seen.update(sx=args[0])),
        mega.sliding_chunk_attention.register_forward_pre_hook(lambda m, args: seen.update(v=args[2])),
    ]
    try:
        _, aux_loss, _ = mega(x, gpu_freqs_cis(x.shape[1]), load_balancing_type=load_balancing_type)
    finally:
        for hook in hooks:
            hook.remove()
    sx, v = seen["sx"], seen["v"]

    # reference: the router's own choice, then each chosen projection's silu output weighted by its score.
    # In fp32: in bf16 the backward of w[indices] scatter-adds every token's wv gradient in bf16 (~1.3% error).
    scores, indices, _, want_aux_loss = mega.router(sx, load_balancing_type)
    w = mega.wv.weight.float().view(mega.n_values, mega.num_kv_heads * mega.v_head_dim, mega.mdim)
    chosen = F.silu(torch.einsum("bld,blkvd->blkv", sx.float(), w[indices]))
    expected = (scores.unsqueeze(-1).to(chosen) * chosen).sum(dim=2)
    assert v.shape == expected.shape
    assert rel_err(v, expected) < 1e-2
    if load_balancing_type is None:
        assert aux_loss is None
    else:
        torch.testing.assert_close(aux_loss, want_aux_loss)

    params = [mega.wv.weight, mega.router.weight]
    grad = torch.randn_like(v)
    got = torch.autograd.grad(v, [sx] + params, grad, retain_graph=True)
    want = torch.autograd.grad(expected, [sx] + params, grad, retain_graph=True)
    for name, g, w_ in zip(["sx", "wv", "router"], got, want):
        assert rel_err(g, w_) < 1e-2, name


@cuda
@pytest.mark.parametrize("load_balancing_type", [None, "dot", "entropy"])
@pytest.mark.parametrize("overrides", [{}, dict(apply_conv_in_sca=True, apply_awm_gate=True)], ids=["plain", "conv_gate"])
def test_gekko_mova_block_trains(load_balancing_type, overrides):
    torch.manual_seed(0)
    block = to_gpu(GekkoMoVABlock(gpu_conf(num_shared_experts=1, **overrides), layer_id=1)).train()
    x = torch.randn(2, 2 * GPU["chunk_size"], GPU["model_dim"], device="cuda", dtype=DTYPE, requires_grad=True)
    freqs_cis = gpu_freqs_cis(x.shape[1])
    out, aux_loss, cache = block(x, freqs_cis, moe_router_load_balancing_type=load_balancing_type)
    assert out.shape == x.shape and cache is None
    assert (aux_loss is None) == (load_balancing_type is None)
    loss = out.float().square().mean() + (0 if aux_loss is None else aux_loss)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for name, p in block.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@cuda
@pytest.mark.parametrize("overrides", [{}, dict(apply_conv_in_sca=True, apply_awm_gate=True)], ids=["plain", "conv_gate"])
def test_gekko_mova_inference_with_cache_matches_one_pass(overrides):
    from xllm.models.build import init_cache

    torch.manual_seed(0)
    model = to_gpu(Gekko(gpu_conf(**overrides), TOKENIZER)).eval()
    chunk = GPU["chunk_size"]
    tokens = torch.randint(3, GEKKO["vocab_size"], (2, 2 * chunk), device="cuda")

    with torch.no_grad():
        full, _, _ = model(tokens, multi_segments=False, cache=init_cache(model))
        cache = init_cache(model)
        first, _, cache = model(tokens[:, :chunk], multi_segments=False, cache=cache)
        second, _, _ = model(tokens[:, chunk:], multi_segments=False, cache=cache)
    torch.testing.assert_close(torch.cat([first, second], dim=1), full, **TOL)
