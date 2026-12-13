"""Per-role Muon groups (MuonConf's role fields, register_muon(role=...)) and the routers in Muon
(optim.router_optimizer=muon). CPU; tests/test_muon.py checks the role groups' steps against the dense reference on
GPUs, and a router-shaped weight under tensor parallelism.

    PYTHONPATH=. pytest -q tests/test_muon_roles.py
"""
import copy
import math
from dataclasses import replace

import pytest
import torch

import xllm.optim.muon as muon
from xllm.config import AdamWConf, AdamWRoleConf, MuonConf, MuonRoleConf, OptimConf
from xllm.modules.moe.expert import Expert
from xllm.modules.moe.mova_mega import MovingAverageGatedMoVAttention
from xllm.modules.moe.mova_mha import MoVAttention
from xllm.modules.moe.router import TopKRouter
from xllm.optim import restore_optimizer_config
from xllm.optim.muon_spec import MUON_ROLES, muon_roles
from xllm.optim.roles import logged_lrs
from xllm.utils import set_sharded_optimizer_state
from tests.test_muon_missing_grad import cpu_transport  # noqa: F401 (fixture)
from tests.test_roles import build, sharded

PLAIN = OptimConf(optimizer="muon", muon=MuonConf(lr=8e-3, weight_decay=0.05), adamw=AdamWConf(lr=2e-3))
ROLES = replace(PLAIN, muon=replace(PLAIN.muon, routed_expert=MuonRoleConf(lr=4e-3, weight_decay=0.0),
                                    mova_expert=MuonRoleConf(weight_decay=0.02, adjust_lr="spectral_norm")))
ROUTER = replace(ROLES, router_optimizer="muon",
                 muon=replace(ROLES.muon, router=MuonRoleConf(lr=3e-3, weight_decay=0.0, adjust_lr="spectral_norm")))
WANT = {  # Muon group: (lr, weight_decay, adjust_lr); unset values are optim.muon's
    None: (8e-3, 0.05, "rms_norm"),
    "routed_expert": (4e-3, 0.0, "rms_norm"),
    "mova_expert": (8e-3, 0.02, "spectral_norm"),
    "router": (3e-3, 0.0, "spectral_norm"),
}
SPARSE = ["moe", "mova", "gekko_moe", "gekko_mova"]


def muon_groups(opt):
    return {g.get("role"): g for g in opt.param_groups if g["algorithm"] == "muon"}


def assert_values(opt, lr_key="lr"):
    for role, g in muon_groups(opt).items():
        lr, wd, adjust = WANT[role]
        assert math.isclose(g[lr_key], lr, rel_tol=1e-12) and g["weight_decay"] == wd and g["adjust_lr"] == adjust, role


def test_muon_roles_are_the_config_fields():
    assert MUON_ROLES == tuple(MuonConf().roles())


@pytest.mark.parametrize("arch", ["transformer", "gekko"] + SPARSE)
def test_muon_roles_by_module(arch):
    """The routed experts' weight1/2/3 are routed_expert, MoVA's value experts (wv) mova_expert; nothing else (the
    shared experts, Gekko's plain wv) has a Muon role."""
    model = build(arch)
    want = {}
    for m in model.modules():
        if isinstance(m, Expert):
            want |= {id(getattr(m, w)): "routed_expert" for w in ("weight1", "weight2", "weight3")}
        if isinstance(m, (MoVAttention, MovingAverageGatedMoVAttention)):
            want[id(m.wv.weight)] = "mova_expert"
    assert muon_roles(model) == want
    assert bool(want) == (arch in SPARSE)
    assert ("mova_expert" in want.values()) == arch.endswith("mova")


@pytest.mark.parametrize("arch", ["transformer"] + SPARSE)
def test_muon_role_groups(cpu_transport, arch):
    """One Muon group per role with weights, at its values (unset: optim.muon's), the base group first; a resume
    applies them again; the step runs over the shared plan."""
    model = sharded(arch)
    opt = muon.build_muon(model, ROLES)
    groups = muon_groups(opt)
    assert opt.param_groups[0]["algorithm"] == "muon" and "role" not in opt.param_groups[0]
    tags = muon_roles(model)
    assert set(groups) == {None} | set(tags.values())  # no empty role group (dense, MoE without MoVA)
    for role, g in groups.items():
        assert all(tags.get(id(p)) == role for p in g["params"]), role
    assert_values(opt)
    for g in opt.param_groups:
        g.update(initial_lr=1.0, weight_decay=1.0, adjust_lr="none")
    restore_optimizer_config(opt, ROLES)
    assert_values(opt, lr_key="initial_lr")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()


def test_adamw_roles_alone_keep_one_muon_group(cpu_transport):
    """--optim.adamw.<role>.* without --optim.muon.<role>.*: the routed experts stay in the one Muon group."""
    cfg = replace(PLAIN, adamw=replace(PLAIN.adamw, embed=AdamWRoleConf(lr=1e-2)))
    opt = muon.build_muon(sharded("mova"), cfg)
    assert list(muon_groups(opt)) == [None]


def test_role_groups_at_the_base_values_step_like_one_group(cpu_transport):
    """Split into role groups with the base values, Muon takes the same step as with its one group."""
    roles = replace(PLAIN, muon=replace(PLAIN.muon, routed_expert=MuonRoleConf(lr=PLAIN.muon.lr)))
    params = []
    for cfg in (PLAIN, roles):
        model = sharded("moe")
        opt = muon.build_muon(model, cfg)
        assert len(muon_groups(opt)) == (1 if cfg is PLAIN else 2)
        torch.manual_seed(1)
        for _ in range(2):
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            opt.step()
        params.append([p.detach().clone() for p in model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*params))


@pytest.mark.parametrize("arch", ["moe", "mova", "gekko_mova"])
def test_routers_in_muon(cpu_transport, arch):
    """optim.router_optimizer=muon: the routers leave AdamW for the router Muon group, one [E, d] matrix each."""
    model = sharded(arch)
    routers = [m.weight for m in model.modules() if isinstance(m, TopKRouter)]
    assert routers
    opt = muon.build_muon(model, ROUTER)
    groups = muon_groups(opt)
    assert {id(p) for p in groups["router"]["params"]} == {id(p) for p in routers}
    adamw_ids = {id(p) for g in opt.param_groups if g["algorithm"] == "adamw" for p in g["params"]}
    assert not adamw_ids & {id(p) for p in routers}
    assert "router" not in {g.get("role") for g in opt.param_groups if g["algorithm"] == "adamw"}
    for p in routers:
        assert opt.fans["block"][opt.index[id(p)]] == tuple(p.shape)  # [E, d]: fan_out E, fan_in d
    assert_values(opt)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    before = [p.detach().clone() for p in routers]
    opt.step()
    assert all(not torch.equal(a, p) for a, p in zip(before, routers))
    lr, others = logged_lrs(opt, ROUTER)
    assert lr == 8e-3 and others["router_lr"] == 3e-3 and others["routed_expert_lr"] == 4e-3
    assert others["adamw_lr"] == 2e-3


def test_routers_in_muon_need_a_router(cpu_transport):
    with pytest.raises(ValueError, match="has no router"):
        muon.build_muon(sharded("transformer"), ROUTER)


def test_role_groups_state_roundtrip(cpu_transport):
    """Saved and loaded into a fresh optimizer, the role groups keep their roles and values, the momenta follow the
    params across the groups, and the next step is the same."""
    model = sharded("gekko_mova")
    opt = muon.build_muon(model, ROUTER)
    torch.manual_seed(2)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    weights = [p.detach().clone() for p in model.parameters()]
    grads = [torch.randn_like(p) for p in model.parameters()]

    def next_step(optimizer):
        for p, g in zip(model.parameters(), grads):
            p.grad = g.clone()
        optimizer.step()
        return [p.detach().clone() for p in model.parameters()]

    want = next_step(opt)
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights):
            p.copy_(w)
    new = muon.build_muon(model, ROUTER)
    set_sharded_optimizer_state(model, new, saved, dcp=False)
    assert [g.get("role") for g in new.param_groups] == [g.get("role") for g in opt.param_groups]
    assert_values(new)
    assert all(torch.equal(a, b) for a, b in zip(want, next_step(new)))


def test_a_plain_muon_checkpoint_is_rejected_by_role_groups(cpu_transport):
    model = sharded("moe")
    plain = muon.build_muon(model, PLAIN)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    plain.step()
    roles = muon.build_muon(model, ROLES)
    with pytest.raises(ValueError):
        set_sharded_optimizer_state(model, roles, plain.state_dict(), dcp=False)


@pytest.mark.parametrize("kw, match", [
    (dict(optimizer="adamw", muon=MuonConf(routed_expert=MuonRoleConf(lr=1e-3))), "require optim.optimizer=muon"),
    (dict(optimizer="adamw", router_optimizer="muon"), "require optim.optimizer=muon"),
    (dict(optimizer="muon", muon=MuonConf(router=MuonRoleConf(lr=1e-3))), "needs optim.router_optimizer=muon"),
    (dict(optimizer="muon", router_optimizer="muon", adamw=AdamWConf(router=AdamWRoleConf(lr=1e-3))),
     "needs optim.router_optimizer=adamw"),
])
def test_conflicting_flags(kw, match):
    with pytest.raises(ValueError, match=match):
        OptimConf(**kw)


@pytest.mark.parametrize("role, match", [
    (dict(routed_expert=MuonRoleConf(lr=-1.0)), "optim.muon.routed_expert.lr must be finite and >= 0"),
    (dict(mova_expert=MuonRoleConf(weight_decay=float("inf"))), "optim.muon.mova_expert.weight_decay"),
    (dict(router=MuonRoleConf(adjust_lr="spectral")), "optim.muon.router.adjust_lr must be"),
])
def test_invalid_values(role, match):
    with pytest.raises(ValueError, match=match):
        MuonConf(**role)
