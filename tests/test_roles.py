"""Per-role AdamW values, with Muon or standalone AdamW (AdamWConf's role fields, xllm/optim/roles.py). CPU.

    PYTHONPATH=. pytest -q tests/test_roles.py

Expected values are written out by hand.
"""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import xllm.optim.muon as muon
from xllm.config import AdamWConf, AdamWRoleConf, ModelConf, MuonConf, OptimConf
from xllm.optim import build_optimizer, restore_optimizer_config
from xllm.optim import roles as roles_lib
from xllm.optim.muon_spec import register_muon
from xllm.utils import get_sharded_optimizer_state, set_sharded_optimizer_state
from tests.test_muon_missing_grad import LocalMesh, cpu_transport  # noqa: F401 (fixture)

MODEL = dict(model_dim=64, num_layers=2, num_heads=4, ffn_hidden_dim=128, vocab_size=32, init_mode="gaussian",
             swiglu=True)
# a recipe at one size: embedding, readout and block vectors without decay, the final norm at the plain values.
# The Muon matrices are optim.muon's, not a role.
PLAIN = AdamWConf(lr=2e-3, epsilon=1e-8, weight_decay=0.1)
CFG = OptimConf(optimizer="muon", muon=MuonConf(lr=8e-3, weight_decay=0.05),
                adamw=AdamWConf(lr=2e-3, epsilon=1e-8, weight_decay=0.1,
                                embed=AdamWRoleConf(lr=6.4e-2, weight_decay=0.0),
                                hidden_vector=AdamWRoleConf(lr=1.6e-2, epsilon=2.5e-9, weight_decay=0.0),
                                readout=AdamWRoleConf(lr=2.75e-3, weight_decay=0.0)))
CFG_PLAIN = OptimConf(optimizer="muon", muon=MuonConf(lr=8e-3, weight_decay=0.05), adamw=PLAIN)
WANT = {  # group: (lr, eps, weight_decay)
    "muon": (8e-3, 1e-8, 0.05),  # optim.muon's lr and weight decay; Newton-Schulz eps is adamw.epsilon
    "embed": (6.4e-2, 1e-8, 0.0),
    "hidden_vector": (1.6e-2, 2.5e-9, 0.0),
    "final_norm": (2e-3, 1e-8, 0.1),  # unset: the configured optim.adamw values
    "readout": (2.75e-3, 1e-8, 0.0),
}


def build(arch):
    torch.manual_seed(0)
    if arch in ("gekko", "hybrid"):
        from xllm.models.hybrid import HybridModel as cls
        options = dict(arch="hybrid", efficient_attention_layer="gekko", init_mode="he")
        if arch == "hybrid":
            options.update(full_attn_layer_list="1", apply_conv_in_causal_attn=True, apply_attn_gate=True, qknorm=True)
        cfg = ModelConf(**(MODEL | options))
    else:
        from xllm.models.transformer import Transformer as cls
        cfg = ModelConf(**MODEL)
    return cls(cfg, SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))


class OneRankMesh(LocalMesh):
    ndim = 1


def sharded(arch):
    """build(arch) with each parameter on a one-rank mesh, where build_muon looks for FSDP2's (p.device_mesh)."""
    model, mesh = build(arch), OneRankMesh()
    for p in model.parameters():
        p.device_mesh = mesh
    return model


def groups(opt):
    return {g.get("role", g["algorithm"]): g for g in opt.param_groups}


def assert_values(opt, lr_key="lr", want=WANT):
    g = groups(opt)
    assert set(g) == set(want)
    for name, (lr, eps, wd) in want.items():
        assert math.isclose(g[name][lr_key], lr, rel_tol=1e-12), (name, g[name][lr_key])
        assert math.isclose(g[name]["eps"], eps, rel_tol=1e-12), (name, g[name]["eps"])
        assert g[name]["weight_decay"] == wd, (name, g[name]["weight_decay"])


@pytest.mark.parametrize("arch", ["transformer", "gekko", "hybrid"])
def test_only_muon_matrices_have_no_role(arch):
    """Every parameter AdamW steps carries a role; Muon's matrices carry none, and take optim.muon's values."""
    from xllm.optim.muon_spec import split_muon_params
    model = build(arch)
    muon_params, _, _, _ = split_muon_params(model)
    muon_ids = {id(p) for p in muon_params}
    tags = roles_lib.param_roles(model)
    untagged = {n for n, p in model.named_parameters() if tags[id(p)] is None}
    assert untagged == {n for n, p in model.named_parameters() if id(p) in muon_ids}


@pytest.mark.parametrize("bias", [False, True])
def test_causal_conv_uses_hidden_vector(bias):
    from xllm.modules.causal_conv import CausalConv1d

    conv = CausalConv1d(16, 4, bias=bias)
    assert roles_lib.param_roles(conv) == {id(p): "hidden_vector" for p in conv.parameters()}


@pytest.mark.parametrize("bias", [False, True])
def test_topk_router_uses_router_role(bias, monkeypatch):
    from xllm.modules.moe import router as router_mod

    monkeypatch.setattr(router_mod, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(router_mod, "get_model_parallel_world_size", lambda: 1)
    router = router_mod.TopKRouter(
        in_features=16,
        num_experts=4,
        topk=2,
        bias=bias,
        bias_update_rate=1e-3 if bias else None,
    )
    assert roles_lib.param_roles(router) == {id(router.weight): "router"}
    cfg = OptimConf(
        optimizer="adamw",
        warmup=0,
        adamw=AdamWConf(
            lr=2e-3,
            epsilon=1e-8,
            weight_decay=0.1,
            router=AdamWRoleConf(lr=1e-3, epsilon=4e-9, weight_decay=0.0),
        ),
    )
    opt, _ = build_optimizer(router, cfg, 10, "fp32")
    want = {"router": (1e-3, 4e-9, 0.0)}
    assert_values(opt, want=want)
    opt.param_groups[0].update(initial_lr=1.0, eps=1.0, weight_decay=1.0)
    restore_optimizer_config(opt, cfg)
    assert_values(opt, "initial_lr", want)


def test_roles_are_the_adamw_config_fields():
    """ROLES and AdamWConf's role fields must not drift apart; Muon is not among them."""
    assert roles_lib.ROLES == tuple(AdamWConf().roles())
    assert "hidden_matrix" not in roles_lib.ROLES and "other" not in roles_lib.ROLES


def test_a_muon_weight_with_a_role_is_rejected(cpu_transport):
    """register_muon and register_role are written separately, so they can disagree: a tagged weight handed to
    Muon would silently step at optim.muon's values instead of its role's."""
    model = sharded("transformer")
    tags = roles_lib.param_roles(model)
    readout = next(m for m in model.modules()
                   if getattr(m, "weight", None) is not None and tags.get(id(m.weight)) == "readout")
    register_muon(readout, tp_dim=None)
    with pytest.raises(ValueError, match="must carry no role"):
        muon.build_muon(model, CFG)


@pytest.mark.parametrize("arch", ["transformer", "gekko", "hybrid"])
def test_optimizer_groups(cpu_transport, arch):
    """Muon steps at optim.muon's values, AdamW one group per role; unset values are the configured ones, and a
    resume applies them again whatever the checkpoint held."""
    model = sharded(arch)
    opt = muon.build_muon(model, CFG)
    cpu_transport(opt)
    assert_values(opt)
    for group in opt.param_groups:
        group.update(initial_lr=1.0, eps=1.0, weight_decay=1.0)
    restore_optimizer_config(opt, CFG)  # cfg carries the roles: nothing extra to pass
    assert_values(opt, lr_key="initial_lr")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()


def test_without_roles_the_groups_are_unchanged(cpu_transport):
    opt = muon.build_muon(sharded("transformer"), CFG_PLAIN)
    assert [g["algorithm"] for g in opt.param_groups] == ["muon", "adamw"]
    assert "role" not in opt.param_groups[1]
    restore_optimizer_config(opt, CFG_PLAIN)
    assert opt.param_groups[0]["lr"] == 8e-3 and opt.param_groups[1]["lr"] == 2e-3


@pytest.mark.parametrize("role, match", [
    (dict(readout=AdamWRoleConf(lr=-1.0)), "optim.adamw.readout.lr must be finite and >= 0"),
    (dict(embed=AdamWRoleConf(epsilon=0.0)), "optim.adamw.embed.epsilon must be finite and > 0"),
    (dict(final_norm=AdamWRoleConf(weight_decay=float("nan"))), "optim.adamw.final_norm.weight_decay"),
    (dict(router=AdamWRoleConf(lr=-1.0)), "optim.adamw.router.lr must be finite and >= 0"),
])
def test_invalid_values(role, match):
    with pytest.raises(ValueError, match=match):
        AdamWConf(**role)


def test_untagged_adamw_params_use_default_adamw_group(cpu_transport):
    """Untagged AdamW parameters go in one plain adamw group without a role key, at optim.adamw's values."""
    model = sharded("transformer")
    extra = torch.nn.Parameter(torch.zeros(4))
    extra.device_mesh = OneRankMesh()
    model.extra = extra
    opt = muon.build_muon(model, CFG)
    g = groups(opt)
    assert "adamw" in g and "role" not in g["adamw"]
    assert g["adamw"]["params"] == [extra]
    assert math.isclose(g["adamw"]["lr"], CFG.adamw.lr, rel_tol=1e-12)
    assert math.isclose(g["adamw"]["eps"], CFG.adamw.epsilon, rel_tol=1e-12)
    assert g["adamw"]["weight_decay"] == CFG.adamw.weight_decay
    g["adamw"].update(initial_lr=1.0, eps=1.0, weight_decay=1.0)
    restore_optimizer_config(opt, CFG)
    assert math.isclose(g["adamw"]["initial_lr"], CFG.adamw.lr, rel_tol=1e-12)
    assert math.isclose(g["adamw"]["eps"], CFG.adamw.epsilon, rel_tol=1e-12)
    assert g["adamw"]["weight_decay"] == CFG.adamw.weight_decay


# Standalone AdamW, and the roles no model registers yet: a small module that registers its own.
ADAMW = OptimConf(optimizer="adamw", warmup=0, adamw=AdamWConf(
    lr=2e-3, epsilon=1e-8, weight_decay=0.1,
    embed=AdamWRoleConf(lr=6.4e-2, weight_decay=0.0),
    affine_vector=AdamWRoleConf(lr=1.6e-2, epsilon=2.5e-9),
    bias_vector=AdamWRoleConf(weight_decay=0.02),
    hidden_vector=AdamWRoleConf(weight_decay=0.0)))
ADAMW_PLAIN = OptimConf(optimizer="adamw", adamw=PLAIN)
ADAMW_WANT = {  # as WANT
    "embed": (6.4e-2, 1e-8, 0.0),
    "affine_vector": (1.6e-2, 2.5e-9, 0.1),
    "bias_vector": (2e-3, 1e-8, 0.02),
    "hidden_vector": (2e-3, 1e-8, 0.0),
    "adamw": (2e-3, 1e-8, 0.1),  # the matrices
}


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        for name, shape in dict(embed=(8, 4), w1=(4, 4), scale=(4,), bias=(4,), kernel=(4, 3), w2=(4, 4)).items():
            setattr(self, name, nn.Parameter(torch.randn(shape)))
        for name in ("w1", "w2"):
            register_muon(self, name)
        for name, role in dict(embed="embed", scale="affine_vector", bias="bias_vector", kernel="hidden_vector").items():
            roles_lib.register_role(self, name, role)


def test_standalone_adamw_groups():
    """One group per role, and the default group with the matrices; a resume applies the configured values again."""
    model = Tiny()
    opt, _ = build_optimizer(model, ADAMW, 10, "fp32")
    assert [[id(p) for p in g["params"]] for g in opt.param_groups] == [
        [id(p) for p in params] for params in ([model.embed], [model.scale], [model.bias], [model.kernel], [model.w1, model.w2])]
    assert_values(opt, want=ADAMW_WANT)
    for group in opt.param_groups:
        group.update(initial_lr=1.0, eps=1.0, weight_decay=1.0)
    restore_optimizer_config(opt, ADAMW)
    assert_values(opt, "initial_lr", ADAMW_WANT)


def test_standalone_adamw_without_roles_is_unchanged():
    """One plain group, and a resume keeps the checkpoint's values."""
    opt, _ = build_optimizer(Tiny(), ADAMW_PLAIN, 10, "fp32")
    assert len(opt.param_groups) == 1 and "role" not in opt.param_groups[0]
    opt.param_groups[0]["eps"] = 1.0
    restore_optimizer_config(opt, ADAMW_PLAIN)
    assert opt.param_groups[0]["eps"] == 1.0


def test_resume_with_roles():
    """The groups and the moments round-trip through a DCP state dict."""
    model = Tiny()
    old, _ = build_optimizer(model, ADAMW, 10, "fp32")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    old.step()
    new, _ = build_optimizer(model, ADAMW, 10, "fp32")
    set_sharded_optimizer_state(model, new, get_sharded_optimizer_state(model, old, dcp=True), dcp=True)
    assert_values(new, want=ADAMW_WANT)
    for p in model.parameters():
        assert torch.equal(new.state[p]["exp_avg"], old.state[p]["exp_avg"])


def test_warnings(caplog):
    """A role that is set but has no parameter, and a parameter without a role (the matrices are not one)."""
    model = Tiny()
    build_optimizer(model, ADAMW, 10, "fp32")
    assert "does nothing" not in caplog.text and "have no role" not in caplog.text
    model.extra = nn.Parameter(torch.zeros(4))
    cfg = OptimConf(optimizer="adamw", adamw=AdamWConf(readout=AdamWRoleConf(weight_decay=0.0)))
    build_optimizer(model, cfg, 10, "fp32")
    assert "--optim.adamw.readout.* is set but no parameter has this role" in caplog.text
    assert "final_norm" not in caplog.text  # unset and empty: nothing to say
    assert "1 AdamW parameters have no role" in caplog.text and "extra" in caplog.text


def test_roles_require_fsdp2():
    """FSDP1 flattens the parameters, so the roles' tags would not find them."""
    from xllm.config import DataLoaderConfig, HealthConf, SlurmConf, TokenizerConf, TrainerConf, ValidConf

    def trainer(optim, ddp_backend):
        return TrainerConf(slurm=SlurmConf(), model=ModelConf(**MODEL, ddp_backend=ddp_backend), optim=optim,
                           valid=ValidConf(), tokenizer=TokenizerConf(), dataloader=DataLoaderConfig(),
                           health=HealthConf())
    with pytest.raises(AssertionError, match="require FSDP2"):
        trainer(ADAMW, "fsdp1")
    trainer(ADAMW, "fsdp2")
    trainer(ADAMW_PLAIN, "fsdp1")
