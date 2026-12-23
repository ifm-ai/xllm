"""Verify GCABlockFunction fused vs unfused forward/backward parity under TP and CP.

Run on 1 GPU, TP=2, or TP=2 x CP=2:
    pytest -q tests/models/test_gca_fused_tp.py
    torchrun --standalone --nproc_per_node=2 -m pytest -q tests/models/test_gca_fused_tp.py
    GCA_TP_CP=2 torchrun --standalone --nproc_per_node=4 -m pytest -q tests/models/test_gca_fused_tp.py
"""
import os
from dataclasses import replace

import pytest
import torch

from xllm.config import ModelConf
from xllm.modules.rotary_positional_embedding import RotaryEmbedding

WORLD = int(os.environ.get("WORLD_SIZE", "1"))
CP = int(os.environ.get("GCA_TP_CP", "1"))
TP = WORLD // CP

CHUNK = 128
SEQ = CHUNK * 2


def _has_xattn():
    try:
        import xattn.ops  # noqa: F401
        return True
    except ImportError:
        return False


gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)


@pytest.fixture(scope="module", autouse=True)
def parallel_env():
    if WORLD > 1:
        from xllm.distributed import destroy_model_parallel, initialize_model_parallel

        assert WORLD % CP == 0, f"WORLD_SIZE={WORLD} must be divisible by GCA_TP_CP={CP}"
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl")
        initialize_model_parallel(TP, CP, timeout=600)
        yield
        destroy_model_parallel()
        torch.distributed.destroy_process_group()
    else:
        yield


BASE_CFG = ModelConf(
    arch="hybrid",
    efficient_attention_layer="gekko",
    num_layers=1,
    model_dim=256,
    num_heads=4,
    num_kv_heads=4,
    head_dim=64,
    v_head_dim=64,
    rope_head_dim=32,
    ffn_hidden_dim=512,
    chunk_size=CHUNK,
    dropout=0.0,
    attention_dropout=0.0,
    hidden_dropout=0.0,
    apply_awm_gate=False,
    apply_rmsnorm=True,
    swiglu=True,
    causal_attn_backend="flash",
    sca_backend="xattn" if _has_xattn() else "swift",
    causal_conv_backend="triton",
    timenorm_backend="lookback",
    layernorm_num_groups=2,
    timenorm_num_groups=4,
)


@gpu
@pytest.mark.parametrize("recompute_v", [False, True], ids=["save_kv", "recompute_kv"])
@pytest.mark.parametrize("apply_rmsnorm", [True, False], ids=["rmsnorm", "layernorm"])
def test_gca_fused_matches_unfused_forward_and_backward(recompute_v, apply_rmsnorm):
    """Fused GCABlockFunction must match unfused GekkoBlock outputs and all parameter grads."""
    from xllm.models.blocks.gca_ffn import GekkoBlock

    cfg_unfused = replace(BASE_CFG, fused_block=False, recompute_v=recompute_v, apply_rmsnorm=apply_rmsnorm)
    cfg_fused = replace(BASE_CFG, fused_block=True, recompute_v=recompute_v, apply_rmsnorm=apply_rmsnorm)

    torch.manual_seed(42)
    unfused = GekkoBlock(cfg_unfused, layer_id=0).cuda().to(torch.bfloat16).train()
    fused = GekkoBlock(cfg_fused, layer_id=0).cuda().to(torch.bfloat16).train()
    fused.load_state_dict(unfused.state_dict())

    rank = torch.distributed.get_rank() if WORLD > 1 else 0
    if WORLD > 1:
        from xllm.distributed import get_context_parallel_rank
        cp_rank = get_context_parallel_rank()
    else:
        cp_rank = 0
    g_in = torch.Generator(device="cuda").manual_seed(100 + rank)
    x_base = torch.randn((2, SEQ, cfg_unfused.model_dim // TP), device="cuda", dtype=torch.bfloat16, generator=g_in)
    dy = torch.randn_like(x_base) * 0.1
    rope = RotaryEmbedding(cfg_unfused.rope_head_dim, cfg_unfused.chunk_size * 16, base=cfg_unfused.rope_base)
    freqs_cis = rope.get_freqs_cis(cp_rank * SEQ, (cp_rank + 1) * SEQ, x_base.device)

    x_u = x_base.detach().clone().requires_grad_(True)
    y_u, _, _ = unfused(x_u, freqs_cis, deterministic=True)
    y_u.backward(dy)

    x_f = x_base.detach().clone().requires_grad_(True)
    y_f, _, _ = fused(x_f, freqs_cis, deterministic=True)
    y_f.backward(dy)

    torch.testing.assert_close(y_f, y_u, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_f.grad, x_u.grad, rtol=3e-2, atol=3e-2)

    unfused_params = dict(unfused.named_parameters())
    fused_params = dict(fused.named_parameters())
    assert set(unfused_params) == set(fused_params)
    for name in sorted(unfused_params):
        p_u = unfused_params[name]
        p_f = fused_params[name]
        assert p_u.grad is not None and p_f.grad is not None, f"Missing grad for {name}"
        assert p_f.grad.shape == p_u.grad.shape, f"Grad shape mismatch for {name}"
        rel_l2 = (p_f.grad - p_u.grad).float().norm() / p_u.grad.float().norm().clamp_min(1e-6)
        assert rel_l2 < 1e-2, f"Relative L2 grad mismatch for {name}: {rel_l2.item():.4e} (TP={TP}, CP={CP})"
        torch.testing.assert_close(
            p_f.grad,
            p_u.grad,
            rtol=5e-2,
            atol=2e-2,
            msg=lambda m: f"Grad mismatch for {name} (TP={TP}, CP={CP}, recompute_v={recompute_v}):\n{m}",
        )


@gpu
@pytest.mark.parametrize("recompute_v", [False, True], ids=["save_kv", "recompute_kv"])
def test_gca_fused_matches_unfused_with_wv_bias(recompute_v):
    """Also verify RowParallelLinear wv with bias=True (local bv and bv_grad under TP)."""
    from xllm.models.blocks.gca_ffn import GekkoBlock

    cfg_unfused = replace(BASE_CFG, fused_block=False, recompute_v=recompute_v)
    cfg_fused = replace(BASE_CFG, fused_block=True, recompute_v=recompute_v)

    torch.manual_seed(7)
    unfused = GekkoBlock(cfg_unfused, layer_id=0).cuda().to(torch.bfloat16).train()
    fused = GekkoBlock(cfg_fused, layer_id=0).cuda().to(torch.bfloat16).train()
    fused.load_state_dict(unfused.state_dict())

    v_local = unfused.gca.local_kv_heads * unfused.gca.v_head_dim
    rank = torch.distributed.get_rank() if WORLD > 1 else 0
    g_b = torch.Generator(device="cuda").manual_seed(200 + rank)
    bv_init = torch.randn((v_local,), device="cuda", dtype=torch.bfloat16, generator=g_b) * 0.1
    unfused.gca.wv.bias = torch.nn.Parameter(bv_init.clone())
    fused.gca.wv.bias = torch.nn.Parameter(bv_init.clone())

    if WORLD > 1:
        from xllm.distributed import get_context_parallel_rank
        cp_rank = get_context_parallel_rank()
    else:
        cp_rank = 0
    g_in = torch.Generator(device="cuda").manual_seed(300 + rank)
    x_base = torch.randn((2, SEQ, cfg_unfused.model_dim // TP), device="cuda", dtype=torch.bfloat16, generator=g_in)
    dy = torch.randn_like(x_base) * 0.1
    rope = RotaryEmbedding(cfg_unfused.rope_head_dim, cfg_unfused.chunk_size * 16, base=cfg_unfused.rope_base)
    freqs_cis = rope.get_freqs_cis(cp_rank * SEQ, (cp_rank + 1) * SEQ, x_base.device)

    x_u = x_base.detach().clone().requires_grad_(True)
    y_u, _, _ = unfused(x_u, freqs_cis, deterministic=True)
    y_u.backward(dy)

    x_f = x_base.detach().clone().requires_grad_(True)
    y_f, _, _ = fused(x_f, freqs_cis, deterministic=True)
    y_f.backward(dy)

    torch.testing.assert_close(y_f, y_u, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_f.grad, x_u.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(fused.gca.wv.weight.grad, unfused.gca.wv.weight.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(fused.gca.wv.bias.grad, unfused.gca.wv.bias.grad, rtol=3e-2, atol=3e-2)
