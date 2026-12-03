"""Gekko blocks with an MoE in place of the dense FFN (GekkoMoEBlock).

The CPU tests check how the models pick their blocks, the fused_block guard, parameter counting, and that an
MoE with one expert computes the dense FFN it was copied from. The GPU tests run the whole block, whose
GDA kernels (timestep norm, causal conv, SCA, AWM) need CUDA:

    pytest tests/moe/test_gekko_moe.py              # CPU tests run anywhere, GPU tests skip without CUDA
"""
from types import SimpleNamespace

import pytest
import torch

import tests.health.helpers as helpers  # installs the CPU stubs before any xllm import
from xllm.config import ModelConf
from xllm.models.blocks import GekkoBlock, GekkoMoEBlock, TransformerBlock, TransformerMoEBlock
from xllm.models.gekko import Gekko
from xllm.models.hybrid import HybridGekko
from xllm.modules import NormalizedFeedForwardNetwork, NormalizedMoE
from xllm.modules.rms_norm import GroupRMSNorm

TOKENIZER = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
GEKKO = dict(
    arch="gekko", num_layers=3, model_dim=16, num_heads=2, num_kv_heads=1, head_dim=8, ffn_hidden_dim=32,
    apply_rmsnorm=True, swiglu=True, vocab_size=11, chunk_size=4, timenorm_num_groups=2,
)
# torch backends so the MoE runs on CPU
MOE = dict(
    num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1,
    moe_expert_backend="sequential", moe_permutation_backend="torch",
)


def conf(**overrides):
    return ModelConf(**(GEKKO | overrides))


def numel(module):
    return sum(p.numel() for p in module.parameters())


@pytest.fixture
def cpu_norms(monkeypatch):
    monkeypatch.setattr(GroupRMSNorm, "forward", helpers.cpu_rms_norm_forward)


# Which block each layer gets

def test_gekko_layers_after_the_dense_ones_get_an_moe():
    model = Gekko(conf(**MOE), TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, GekkoMoEBlock, GekkoMoEBlock]


def test_gekko_without_experts_stays_dense():
    model = Gekko(conf(), TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock] * 3


def test_hybrid_gekko_layers_get_an_moe_like_its_attention_layers():
    cfg = conf(**MOE, arch="hybrid", num_layers=4, full_attn_layer_list="1,3")
    model = HybridGekko(cfg, TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, TransformerMoEBlock, GekkoMoEBlock, TransformerMoEBlock]


def test_hybrid_dense_layers_cover_both_kinds():
    cfg = conf(**(MOE | dict(num_dense_layers=2)), arch="hybrid", num_layers=4, full_attn_layer_list="1,3")
    model = HybridGekko(cfg, TOKENIZER)
    assert [type(layer) for layer in model.layers] == [GekkoBlock, TransformerBlock, GekkoMoEBlock, TransformerMoEBlock]


@pytest.mark.parametrize("arch", ["gekko", "hybrid"])
def test_mova_in_gekko_layers_is_not_there_yet(arch):
    extra = dict(full_attn_layer_list="1") if arch == "hybrid" else {}
    cfg = conf(**MOE, arch=arch, num_values=4, num_activated_values=2, **extra)
    model_cls = Gekko if arch == "gekko" else HybridGekko
    with pytest.raises(NotImplementedError, match="MoVA"):
        model_cls(cfg, TOKENIZER)


def test_fused_block_is_rejected_for_gekko_moe_in_training():
    block = GekkoMoEBlock(conf(**MOE, fused_block=True), layer_id=1).train()
    x = torch.randn(2, 8, GEKKO["model_dim"])
    with pytest.raises(NotImplementedError, match="fused_block"):
        block(x, None)


def test_fused_block_still_allowed_for_dense_gekko():
    assert conf(fused_block=True).fused_block


# Parameter counting

COUNT_CASES = {
    "rmsnorm": {},
    "layernorm": dict(apply_rmsnorm=False),
    "softdelta": dict(attn_act_func="softdelta"),
    "bias_term": dict(apply_bias_term=True),
    "awm_gate": dict(apply_awm_gate=True),
    "v_head_dim": dict(v_head_dim=4),
    "shared_expert": dict(num_shared_experts=1),
    "router_bias": dict(moe_router_bias=True, moe_router_bias_update_rate=1e-3),  # a buffer, not a parameter
}


@pytest.mark.parametrize("overrides", COUNT_CASES.values(), ids=COUNT_CASES.keys())
def test_gekko_moe_counts_every_parameter(overrides):
    block = GekkoMoEBlock(conf(**MOE, **overrides), layer_id=1)
    total, activated = block.num_parameters()
    assert total == numel(block)
    experts = block.moe.experts
    inactive = (experts.n_experts - block.moe.topk) * 3 * experts.model_dim * experts.inter_dim
    assert activated == total - inactive


@pytest.mark.parametrize("overrides", COUNT_CASES.values(), ids=COUNT_CASES.keys())
def test_dense_gekko_still_counts_every_parameter(overrides):
    overrides = {k: v for k, v in overrides.items() if not k.startswith(("num_shared", "moe_"))}
    block = GekkoBlock(conf(**overrides), layer_id=0)
    assert block.num_parameters() == (numel(block), numel(block))


def test_one_expert_costs_what_the_dense_ffn_costs_plus_its_router():
    dense = GekkoBlock(conf(), layer_id=0)
    moe = GekkoMoEBlock(conf(**single_expert()), layer_id=0)
    router = GEKKO["model_dim"]  # one router row
    assert moe.num_parameters()[1] == dense.num_parameters()[1] + router
    assert moe.tflops_per_token(4096) == dense.tflops_per_token(4096) + router


# An MoE with one expert computes the dense FFN

def single_expert(**overrides):
    # softmax over one expert scores it exactly 1, and with no scaling the MoE is that expert's SwiGLU
    return MOE | dict(
        num_experts=1, num_activated_experts=1, expert_inter_dim=GEKKO["ffn_hidden_dim"], num_dense_layers=0,
        moe_router_score_func="softmax",
    ) | overrides


def copy_ffn_into_moe(nffn: NormalizedFeedForwardNetwork, moe: NormalizedMoE):
    """Give a one-expert MoE the dense FFN's weights: fc1 / fc3 / fc2 are the expert's weight1 / weight3 / weight2."""
    assert moe.n_experts == 1 and moe.fc1 is None
    with torch.no_grad():
        moe.norm.weight.copy_(nffn.norm.weight)
        if nffn.norm.bias is not None:
            moe.norm.bias.copy_(nffn.norm.bias)
        moe.experts.weight1.copy_(nffn.fc1.weight)
        moe.experts.weight3.copy_(nffn.fc3.weight)
        moe.experts.weight2.copy_(nffn.fc2.weight)


def gekko_moe_like(dense: GekkoBlock, cfg: ModelConf) -> GekkoMoEBlock:
    block = GekkoMoEBlock(cfg, layer_id=dense.layer_id)
    block.gda.load_state_dict(dense.gda.state_dict())
    copy_ffn_into_moe(dense.nffn, block.moe)
    return block


def test_one_expert_moe_computes_the_dense_ffn(cpu_norms):
    torch.manual_seed(0)
    dense = GekkoBlock(conf(), layer_id=0)
    block = gekko_moe_like(dense, conf(**single_expert()))
    x = torch.randn(2, 8, GEKKO["model_dim"], requires_grad=True)
    x_ = x.detach().clone().requires_grad_()

    expected = dense.nffn(x)
    out, _ = block.moe(x_, None)
    torch.testing.assert_close(out, expected)

    expected.square().sum().backward()
    out.square().sum().backward()
    torch.testing.assert_close(x_.grad, x.grad)
    torch.testing.assert_close(block.moe.experts.weight1.grad, dense.nffn.fc1.weight.grad)
    torch.testing.assert_close(block.moe.experts.weight2.grad, dense.nffn.fc2.weight.grad)
    torch.testing.assert_close(block.moe.experts.weight3.grad, dense.nffn.fc3.weight.grad)


# The whole block (GDA kernels need CUDA)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the GDA kernels need CUDA")
GPU = dict(
    model_dim=256, num_heads=4, num_kv_heads=2, head_dim=64, ffn_hidden_dim=512, chunk_size=64,
    timenorm_num_groups=8, rope_head_dim=0,
)
GPU_BACKENDS = dict(moe_expert_backend="torch", moe_permutation_backend="triton")
DTYPE = torch.bfloat16
TOL = dict(atol=2e-2, rtol=2e-2)  # bf16; the grouped matmul and F.linear round differently


def gpu_conf(**overrides):
    return conf(**(GPU | overrides | GPU_BACKENDS))


def to_gpu(module):
    """Like the FSDP mixed-precision setup: bf16 parameters, fp32 buffers (the timenorm priors)."""
    module.cuda()
    for p in module.parameters():
        p.data = p.data.to(DTYPE)
    return module


@cuda
def test_gekko_moe_block_with_one_expert_is_the_dense_gekko_block():
    torch.manual_seed(0)
    dense = GekkoBlock(gpu_conf(), layer_id=0)
    block = gekko_moe_like(dense, gpu_conf(**single_expert(expert_inter_dim=GPU["ffn_hidden_dim"])))
    dense, block = to_gpu(dense).train(), to_gpu(block).train()
    x = torch.randn(2, 4 * GPU["chunk_size"], GPU["model_dim"], device="cuda", dtype=DTYPE)
    x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()

    expected, aux_none, _ = dense(x1, None)
    out, aux_loss, _ = block(x2, None, moe_router_load_balancing_type="dot")
    assert aux_none is None and aux_loss is not None
    torch.testing.assert_close(out, expected, **TOL)

    grad = torch.randn_like(out)
    expected.backward(grad)
    out.backward(grad)
    torch.testing.assert_close(x2.grad, x1.grad, **TOL)
    for name, p in dense.gda.named_parameters():
        torch.testing.assert_close(block.gda.get_parameter(name).grad, p.grad, **TOL, msg=name)


@cuda
@pytest.mark.parametrize("load_balancing_type", [None, "dot", "entropy"])
def test_gekko_moe_block_trains(load_balancing_type):
    torch.manual_seed(0)
    block = to_gpu(GekkoMoEBlock(gpu_conf(**MOE, num_shared_experts=1), layer_id=1)).train()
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
def test_gekko_moe_inference_with_cache_matches_one_pass():
    from xllm.models import init_cache

    torch.manual_seed(0)
    model = to_gpu(Gekko(gpu_conf(**MOE), TOKENIZER)).eval()
    chunk = GPU["chunk_size"]
    tokens = torch.randint(3, GEKKO["vocab_size"], (2, 2 * chunk), device="cuda")

    with torch.no_grad():
        full, _, _ = model(tokens, multi_segments=False, cache=init_cache(model))
        cache = init_cache(model)
        first, _, cache = model(tokens[:, :chunk], multi_segments=False, cache=cache)
        second, _, _ = model(tokens[:, chunk:], multi_segments=False, cache=cache)
    torch.testing.assert_close(torch.cat([first, second], dim=1), full, **TOL)
