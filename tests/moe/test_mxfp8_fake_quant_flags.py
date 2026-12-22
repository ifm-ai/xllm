"""End-to-end tests for MXFP8 fake-quant ModelConf flags and upstream Transformer / Hybrid wiring."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from xllm.config import (
    DataLoaderConfig,
    HealthConf,
    ModelConf,
    OptimConf,
    SlurmConf,
    TokenizerConf,
    TrainerConf,
    ValidConf,
)
from xllm.configuration import ConfStore
from xllm.models.hybrid import HybridModel
from xllm.models.transformer import Transformer
from xllm.modules.model_parallel import ColumnParallelLinear, GroupRowParallelLinear, RowParallelLinear
from xllm.modules.moe import mxfp8_sm90 as sm90
from xllm.modules.moe.expert import Expert


def _is_supported_cuda_gpu() -> bool:
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) >= (8, 9)


def _dummy_tokenizer():
    return SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)


def _dense_transformer_cfg(**overrides) -> ModelConf:
    kw = dict(
        arch="transformer",
        num_layers=3,
        model_dim=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        ffn_hidden_dim=256,
        swiglu=True,
        chunk_size=32,
        vocab_size=256,
        apply_rmsnorm=True,
        qknorm=True,
        apply_attn_gate=True,
        attn_gate_func="softplus",
        layernorm_num_groups=1,
        causal_attn_backend=None,
    )
    kw.update(overrides)
    return ModelConf(**kw)


def _hybrid_moe_mova_cfg(**overrides) -> ModelConf:
    kw = dict(
        arch="hybrid",
        efficient_attention_layer="gekko",
        num_layers=3,
        num_dense_layers=1,
        full_attn_layer_list="2",
        model_dim=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        v_head_dim=32,
        rope_head_dim=32,
        ffn_hidden_dim=256,
        swiglu=True,
        chunk_size=32,
        vocab_size=256,
        num_experts=4,
        num_activated_experts=2,
        num_shared_experts=1,
        expert_inter_dim=64,
        num_values=4,
        num_activated_values=2,
        moe_router_score_func="sigmoid",
        moe_router_bias=False,
        moe_router_scaling_factor=2.5,
        apply_rmsnorm=True,
        qknorm=True,
        apply_attn_gate=True,
        attn_gate_func="softplus",
        layernorm_num_groups=1,
        timenorm_num_groups=4,
        causal_attn_backend=None,
        sca_backend="xattn",
    )
    kw.update(overrides)
    return ModelConf(**kw)


# =============================================================================
# 1. CPU Config & CLI Flag Resolution + Validation Tests
# =============================================================================


def test_model_conf_mxfp8_defaults_and_preset_resolution():
    # Default OFF -> all flags resolve to False
    cfg_off = _dense_transformer_cfg()
    assert cfg_off.mxfp8_fake_quant is False
    assert cfg_off.mxfp8_fake_quant_active is False
    assert cfg_off.mxfp8_dense_ffn_enabled is False
    assert cfg_off.mxfp8_attn_proj_enabled is False
    assert cfg_off.mxfp8_moe_enabled is False
    assert cfg_off.mxfp8_shared_expert_enabled is False
    assert cfg_off.mxfp8_mova_enabled is False

    # Master preset ON on dense model -> dense_ffn + attn_proj ON, moe/shared/mova OFF
    cfg_dense = _dense_transformer_cfg(mxfp8_fake_quant=True)
    assert cfg_dense.mxfp8_fake_quant_active is True
    assert cfg_dense.mxfp8_dense_ffn_enabled is True
    assert cfg_dense.mxfp8_attn_proj_enabled is True
    assert cfg_dense.mxfp8_moe_enabled is False
    assert cfg_dense.mxfp8_shared_expert_enabled is False
    assert cfg_dense.mxfp8_mova_enabled is False
    assert cfg_dense.mxfp8_weight_scale == "1x32"
    assert cfg_dense.use_mxfp8_weight_cache is True
    assert cfg_dense.mxfp8_attn_proj_keep_wo_bf16 is True
    assert cfg_dense.mxfp8_attn_proj_skip_layer_ids == {0}

    # Master preset ON on Hybrid MoE + MoVA -> dense_ffn + attn_proj + moe + mova ON, shared OFF
    cfg_hyb = _hybrid_moe_mova_cfg(mxfp8_fake_quant=True)
    assert cfg_hyb.mxfp8_dense_ffn_enabled is True
    assert cfg_hyb.mxfp8_attn_proj_enabled is True
    assert cfg_hyb.mxfp8_moe_enabled is True
    assert cfg_hyb.mxfp8_shared_expert_enabled is False
    assert cfg_hyb.mxfp8_mova_enabled is True

    # Granular overrides win over master preset
    cfg_ov = _hybrid_moe_mova_cfg(
        mxfp8_fake_quant=True,
        use_mxfp8_attn_proj=False,
        use_mxfp8_shared_expert=True,
        use_mxfp8_mova=False,
        mxfp8_weight_scale="32x32",
    )
    assert cfg_ov.mxfp8_dense_ffn_enabled is True
    assert cfg_ov.mxfp8_attn_proj_enabled is False
    assert cfg_ov.mxfp8_moe_enabled is True
    assert cfg_ov.mxfp8_shared_expert_enabled is True
    assert cfg_ov.mxfp8_mova_enabled is False
    assert cfg_ov.mxfp8_weight_scale == "32x32"

    # Explicit backend selection works even when mxfp8_fake_quant=False
    cfg_be = _hybrid_moe_mova_cfg(moe_expert_backend="mxfp8_sm90", mova_backend="mxfp8_sm90")
    assert cfg_be.mxfp8_moe_enabled is True
    assert cfg_be.mxfp8_mova_enabled is True
    assert cfg_be.mxfp8_dense_ffn_enabled is False
    assert cfg_be.mxfp8_attn_proj_enabled is False


def test_cli_confstore_replace_and_json_roundtrip():
    parser = ModelConf.to_cli()
    args = vars(
        parser.parse_args([
            "--mxfp8_fake_quant", "true",
            "--use_mxfp8_attn_proj", "false",
            "--mxfp8_weight_scale", "32x32",
            "--mxfp8_attn_proj_keep_wo_bf16", "false",
            "--mxfp8_attn_proj_skip_layers", "0,2",
        ])
    )
    cfg = ModelConf.from_cli(args, default_instance=ConfStore["hybrid-gekko-mova-28B-a3B"])
    assert cfg.mxfp8_fake_quant is True
    assert cfg.mxfp8_dense_ffn_enabled is True
    assert cfg.mxfp8_attn_proj_enabled is False
    assert cfg.mxfp8_moe_enabled is True
    assert cfg.mxfp8_shared_expert_enabled is False
    assert cfg.mxfp8_mova_enabled is True
    assert cfg.mxfp8_weight_scale == "32x32"
    assert cfg.mxfp8_attn_proj_keep_wo_bf16 is False
    assert cfg.mxfp8_attn_proj_skip_layer_ids == {0, 2}

    # Nested TrainerConf CLI path matching train.py (--model <preset> --model.mxfp8_fake_quant true)
    default_trainer = TrainerConf(
        tokenizer=TokenizerConf(),
        slurm=SlurmConf(),
        model=ModelConf(),
        optim=OptimConf(),
        valid=ValidConf(),
        dataloader=DataLoaderConfig(),
        health=HealthConf(),
    )
    t_parser = TrainerConf.to_cli()
    t_args = vars(
        t_parser.parse_args([
            "--model", "llama3-7B",
            "--model.mxfp8_fake_quant", "true",
            "--model.use_mxfp8_dense_ffn", "false",
        ])
    )
    t_cfg = TrainerConf.from_cli(t_args, default_instance=default_trainer)
    assert t_cfg.model.mxfp8_fake_quant is True
    assert t_cfg.model.mxfp8_dense_ffn_enabled is False
    assert t_cfg.model.mxfp8_attn_proj_enabled is True
    assert t_cfg.model.mxfp8_moe_enabled is False

    # dataclasses.replace on ConfStore preset + JSON serialization roundtrip
    replaced = dataclasses.replace(ConfStore["llama3-7B"], mxfp8_fake_quant=True)
    assert replaced.mxfp8_dense_ffn_enabled is True
    assert replaced.mxfp8_attn_proj_enabled is True
    reloaded = ModelConf.from_json(replaced.to_json())
    assert reloaded.mxfp8_dense_ffn_enabled is True
    assert reloaded.mxfp8_attn_proj_enabled is True


def test_model_conf_mxfp8_validation_guards():
    with pytest.raises(AssertionError):
        _dense_transformer_cfg(mxfp8_weight_scale="bad")
    with pytest.raises(AssertionError):
        _dense_transformer_cfg(mxfp8_fake_quant=True, fused_block=True, causal_attn_backend="xattn")
    with pytest.raises(AssertionError):
        _dense_transformer_cfg(use_mxfp8_moe=True)
    with pytest.raises(AssertionError):
        _dense_transformer_cfg(moe_expert_backend="mxfp8_sm90")
    with pytest.raises(AssertionError):
        _hybrid_moe_mova_cfg(moe_expert_backend="mxfp8_sm90", use_mxfp8_moe=False)
    with pytest.raises(AssertionError):
        _dense_transformer_cfg(use_mxfp8_mova=True)
    with pytest.raises(AssertionError):
        _hybrid_moe_mova_cfg(mova_backend="mxfp8_sm90", use_mxfp8_mova=False)
    with pytest.raises(AssertionError):
        _dense_transformer_cfg(use_mxfp8_shared_expert=True)
    with pytest.raises(AssertionError):
        _hybrid_moe_mova_cfg(mxfp8_fake_quant=True, hidden_dropout=0.1)
    with pytest.raises(ValueError):
        _dense_transformer_cfg(mxfp8_attn_proj_skip_layers="not_an_int")


# =============================================================================
# 2. Module Flag Wiring Verification (CPU + GPU)
# =============================================================================


def test_hybrid_module_wiring_guardrails(monkeypatch):
    # Default OFF: every linear/group/expert module has use_mxfp8 == False
    m_off = HybridModel(_hybrid_moe_mova_cfg(mxfp8_fake_quant=False), _dummy_tokenizer())
    for mod in m_off.modules():
        if isinstance(mod, (ColumnParallelLinear, RowParallelLinear, GroupRowParallelLinear, Expert)):
            assert mod.use_mxfp8 is False

    # Preset ON: check exact B300 recipe guardrails
    monkeypatch.delenv("XLLM_SHARED_FC2_BF16", raising=False)
    m_on = HybridModel(_hybrid_moe_mova_cfg(mxfp8_fake_quant=True), _dummy_tokenizer())
    # Embeddings & LM head stay BF16
    assert m_on.output.output.use_mxfp8 is False

    # Layer 0 (GekkoBlock, dense FFN): attn projs SKIPPED by mxfp8_attn_proj_skip_layers="0", dense FFN ON
    l0 = m_on.layers[0]
    for proj in (l0.gca.wq, l0.gca.wk, l0.gca.wv, l0.gca.wr, l0.gca.wo):
        assert proj.use_mxfp8 is False
    for fc in (l0.nffn.fc1, l0.nffn.fc2, l0.nffn.fc3):
        assert fc.use_mxfp8 is True

    # Layer 1 (GekkoMoVABlock): wq/wk/wr ON, wv (MoVA) ON, wo BF16, routed Expert ON, shared experts OFF
    l1 = m_on.layers[1]
    assert l1.gca.wq.use_mxfp8 is True
    assert l1.gca.wk.use_mxfp8 is True
    assert l1.gca.wr.use_mxfp8 is True
    assert l1.gca.wv.use_mxfp8 is True
    assert l1.gca.wo.use_mxfp8 is False
    assert l1.moe.experts.use_mxfp8 is True
    assert l1.moe.fc1.use_mxfp8 is False
    assert l1.moe.fc2.use_mxfp8 is False
    assert l1.moe.fc3.use_mxfp8 is False

    # Layer 2 (TransformerMoVABlock, full attn): wq/wk/wr ON, wv (MoVA) ON, wo BF16, routed Expert ON
    l2 = m_on.layers[2]
    assert l2.mova.wq.use_mxfp8 is True
    assert l2.mova.wk.use_mxfp8 is True
    assert l2.mova.wr.use_mxfp8 is True
    assert l2.mova.wv.use_mxfp8 is True
    assert l2.mova.wo.use_mxfp8 is False
    assert l2.moe.experts.use_mxfp8 is True

    # Shared expert ON with default XLLM_SHARED_FC2_BF16=1 keeps fc2 BF16; =0 enables fc2
    m_sh_guard = HybridModel(
        _hybrid_moe_mova_cfg(
            mxfp8_fake_quant=True,
            use_mxfp8_shared_expert=True,
            mxfp8_attn_proj_keep_wo_bf16=False,
            mxfp8_attn_proj_skip_layers="",
        ),
        _dummy_tokenizer(),
    )
    assert m_sh_guard.layers[0].gca.wq.use_mxfp8 is True
    assert m_sh_guard.layers[0].gca.wo.use_mxfp8 is True
    assert m_sh_guard.layers[1].moe.fc1.use_mxfp8 is True
    assert m_sh_guard.layers[1].moe.fc3.use_mxfp8 is True
    assert m_sh_guard.layers[1].moe.fc2.use_mxfp8 is False

    monkeypatch.setenv("XLLM_SHARED_FC2_BF16", "0")
    m_sh_all = HybridModel(
        _hybrid_moe_mova_cfg(mxfp8_fake_quant=True, use_mxfp8_shared_expert=True),
        _dummy_tokenizer(),
    )
    assert m_sh_all.layers[1].moe.fc2.use_mxfp8 is True


# =============================================================================
# 3. Live CUDA End-to-End Parity, Dispatch, 3-Step Training & Fallback Tests
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_flags_off_zero_mxfp8_dispatch_and_bit_identical_cuda(monkeypatch):
    dev = torch.device("cuda")
    torch.manual_seed(11)
    cfg = _dense_transformer_cfg(mxfp8_fake_quant=False)
    m1 = Transformer(cfg, _dummy_tokenizer()).to(device=dev, dtype=torch.bfloat16)
    torch.manual_seed(11)
    m2 = Transformer(cfg, _dummy_tokenizer()).to(device=dev, dtype=torch.bfloat16)
    m2.load_state_dict(m1.state_dict())

    tokens = torch.randint(3, 250, (2, 64), device=dev)
    targets = torch.randint(3, 250, (2, 64), device=dev)

    # First run baseline
    loss1, _, _ = m1(tokens, multi_segments=False, targets=targets)
    loss1.mean().backward()

    # Poison all MXFP8 entrypoints: flags OFF must NEVER touch them!
    def _boom(*args, **kwargs):
        raise AssertionError("mxfp8_sm90 must not be called when flags are OFF")

    monkeypatch.setattr(sm90, "sm90_mxfp8_linear_fn", _boom)
    monkeypatch.setattr(sm90, "sm90_mxfp8_grouped_linear_fn", _boom)
    monkeypatch.setattr(sm90, "sm90_mxfp8_grouped_experts_fn", _boom)

    loss2, _, _ = m2(tokens, multi_segments=False, targets=targets)
    loss2.mean().backward()

    assert torch.equal(loss1, loss2)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1.grad, p2.grad), f"grad mismatch on {n1}"


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
@pytest.mark.parametrize("weight_scale", ["1x32", "32x32"])
def test_dense_transformer_and_hybrid_3step_training_cuda(weight_scale, monkeypatch):
    dev = torch.device("cuda")
    counts = {"linear": 0, "grouped_linear": 0, "grouped_experts": 0}
    orig_lin = sm90.sm90_mxfp8_linear_fn
    orig_gl = sm90.sm90_mxfp8_grouped_linear_fn
    orig_ge = sm90.sm90_mxfp8_grouped_experts_fn

    def _spy_lin(*a, **kw):
        counts["linear"] += 1
        return orig_lin(*a, **kw)

    def _spy_gl(*a, **kw):
        counts["grouped_linear"] += 1
        return orig_gl(*a, **kw)

    def _spy_ge(*a, **kw):
        counts["grouped_experts"] += 1
        return orig_ge(*a, **kw)

    monkeypatch.setattr(sm90, "sm90_mxfp8_linear_fn", _spy_lin)
    monkeypatch.setattr(sm90, "sm90_mxfp8_grouped_linear_fn", _spy_gl)
    monkeypatch.setattr(sm90, "sm90_mxfp8_grouped_experts_fn", _spy_ge)

    # 1. Dense Transformer (3 steps AdamW)
    torch.manual_seed(100)
    t_cfg = _dense_transformer_cfg(mxfp8_fake_quant=True, mxfp8_weight_scale=weight_scale)
    t_model = Transformer(t_cfg, _dummy_tokenizer()).to(device=dev, dtype=torch.bfloat16)
    t_opt = torch.optim.AdamW(t_model.parameters(), lr=1e-3)
    for step in range(3):
        t_opt.zero_grad(set_to_none=True)
        tok = torch.randint(3, 250, (2, 64), device=dev)
        tgt = torch.randint(3, 250, (2, 64), device=dev)
        loss, _, _ = t_model(tok, multi_segments=False, targets=tgt)
        mean_loss = loss.mean()
        assert torch.isfinite(mean_loss), f"Transformer {weight_scale} step {step} non-finite loss"
        mean_loss.backward()
        for name, p in t_model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        t_opt.step()
    assert counts["linear"] > 0

    # 2. Hybrid Gekko + Full-Attn + MoE + MoVA + Shared Experts (3 steps AdamW)
    counts = {"linear": 0, "grouped_linear": 0, "grouped_experts": 0}
    torch.manual_seed(200)
    h_cfg = _hybrid_moe_mova_cfg(
        mxfp8_fake_quant=True,
        use_mxfp8_shared_expert=True,
        mxfp8_weight_scale=weight_scale,
    )
    h_model = HybridModel(h_cfg, _dummy_tokenizer()).to(device=dev, dtype=torch.bfloat16)
    h_opt = torch.optim.AdamW(h_model.parameters(), lr=1e-3)
    for step in range(3):
        h_opt.zero_grad(set_to_none=True)
        tok = torch.randint(3, 250, (2, 64), device=dev)
        tgt = torch.randint(3, 250, (2, 64), device=dev)
        loss, aux, _ = h_model(tok, multi_segments=False, targets=tgt, moe_router_load_balancing_type="dot")
        total_loss = loss.mean() + (0.01 * aux if aux is not None else 0.0)
        assert torch.isfinite(total_loss), f"Hybrid {weight_scale} step {step} non-finite loss"
        total_loss.backward()
        for name, p in h_model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        h_opt.step()
    assert counts["linear"] > 0
    assert counts["grouped_linear"] > 0
    assert counts["grouped_experts"] > 0


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_hybrid_quack_available_vs_torch_fallback_parity_cuda(monkeypatch):
    dev = torch.device("cuda")
    torch.manual_seed(300)
    cfg = _hybrid_moe_mova_cfg(mxfp8_fake_quant=True, mxfp8_weight_scale="1x32")
    m_quack = HybridModel(cfg, _dummy_tokenizer()).to(device=dev, dtype=torch.bfloat16)
    m_fb = HybridModel(cfg, _dummy_tokenizer()).to(device=dev, dtype=torch.bfloat16)
    m_fb.load_state_dict(m_quack.state_dict())

    tok = torch.randint(3, 250, (2, 64), device=dev)
    tgt = torch.randint(3, 250, (2, 64), device=dev)

    # Run with default (uses quack if installed, else torch grouped_mm)
    loss_a, _, _ = m_quack(tok, multi_segments=False, targets=tgt)
    loss_a.mean().backward()

    # Force quack unavailable -> must cleanly fall back to F.grouped_mm / torch._grouped_mm
    monkeypatch.setattr(sm90, "_QUACK_SM90_BF16_IMPORTABLE", False)
    loss_b, _, _ = m_fb(tok, multi_segments=False, targets=tgt)
    loss_b.mean().backward()

    assert torch.isfinite(loss_a).all() and torch.isfinite(loss_b).all()
    diff = (loss_a.float() - loss_b.float()).abs().max().item()
    assert diff < 5e-2, f"quack vs torch fallback loss max_diff={diff}"
    for (n1, p1), (n2, p2) in zip(m_quack.named_parameters(), m_fb.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        g1, g2 = p1.grad.double().reshape(-1), p2.grad.double().reshape(-1)
        nrm = float(g1.norm().item() * g2.norm().item())
        if nrm > 1e-12:
            cos = float(torch.dot(g1, g2).item() / nrm)
            assert cos > 0.999, f"quack vs fallback grad cos={cos} on {n1}"
