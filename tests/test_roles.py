"""Per-role AdamW values with Muon or standalone AdamW (AdamWConf's role fields, xllm/optim/roles.py). CPU.

    PYTHONPATH=. pytest -q tests/test_roles.py

Expected values are written out by hand.
"""
import math
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

import xllm.optim.muon as muon
from xllm.config import AdamWConf, AdamWRoleConf, ModelConf, MuonConf, OptimConf
from xllm.optim import restore_optimizer_config
from xllm.optim import roles as roles_lib
from tests.test_muon_missing_grad import LocalMesh, cpu_transport  # noqa: F401 (fixture)

MODEL = dict(model_dim=64, num_layers=2, num_heads=4, ffn_hidden_dim=128, vocab_size=32, init_mode="gaussian",
             swiglu=True)
# a recipe at one size: embedding, readout, router, norm scales and biases without decay; the other block vectors
# decay, and the final norm is at the plain values. The Muon matrices are optim.muon's, not a role.
PLAIN = AdamWConf(lr=2e-3, epsilon=1e-8, weight_decay=0.1)
CFG = OptimConf(optimizer="muon", muon=MuonConf(lr=8e-3, weight_decay=0.05),
                adamw=AdamWConf(lr=2e-3, epsilon=1e-8, weight_decay=0.1,
                                embed=AdamWRoleConf(lr=6.4e-2, weight_decay=0.0),
                                router=AdamWRoleConf(lr=1e-3, epsilon=4e-9, weight_decay=0.0),
                                affine_vector=AdamWRoleConf(lr=1.6e-2, epsilon=2.5e-9, weight_decay=0.0),
                                bias_vector=AdamWRoleConf(lr=8e-3, weight_decay=0.0),
                                hidden_vector=AdamWRoleConf(lr=4e-3, epsilon=5e-9),
                                readout=AdamWRoleConf(lr=2.75e-3, weight_decay=0.0)))
CFG_PLAIN = OptimConf(optimizer="muon", muon=MuonConf(lr=8e-3, weight_decay=0.05), adamw=PLAIN)
WANT = {  # group: (lr, eps, weight_decay)
    "muon": (8e-3, 1e-8, 0.05),  # optim.muon's lr and weight decay; Newton-Schulz eps is adamw.epsilon
    "embed": (6.4e-2, 1e-8, 0.0),
    "router": (1e-3, 4e-9, 0.0),  # MoE / MoVA only
    "affine_vector": (1.6e-2, 2.5e-9, 0.0),
    "bias_vector": (8e-3, 1e-8, 0.0),
    "hidden_vector": (4e-3, 5e-9, 0.1),  # weight decay unset: optim.adamw's
    "final_norm": (2e-3, 1e-8, 0.1),  # unset: the configured optim.adamw values
    "readout": (2.75e-3, 1e-8, 0.0),
}


def build(arch):
    torch.manual_seed(0)
    if not dist.is_initialized():  # one process: Gekko's CEMA init broadcasts a permutation from rank 0
        with mock.patch.object(dist, "broadcast", lambda *args, **kwargs: None):
            return _build(arch)
    return _build(arch)


MOE = dict(num_experts=4, num_activated_experts=2, num_shared_experts=1, expert_inter_dim=32, num_dense_layers=1)
MOVA = MOE | dict(num_values=4, num_activated_values=2)
# dense, Gekko and the hybrid, and MoE / MoVA on Transformer and Gekko blocks
ARCHS = ["transformer", "gekko", "hybrid", "moe", "mova", "gekko_moe", "gekko_mova"]


def _build(arch):
    base, _, sparse = arch.rpartition("_") if arch.startswith("gekko_") else ("transformer", "", arch)
    if arch in ("transformer", "gekko", "hybrid"):
        base, sparse = arch, ""
    extra = {"moe": MOE, "mova": MOVA}.get(sparse, {})
    if base == "gekko":
        from xllm.models.gekko import Gekko as cls
        cfg = ModelConf(**(MODEL | extra | dict(arch="gekko", init_mode="he")))
    elif base == "hybrid":
        from xllm.models.hybrid import HybridGekko as cls
        cfg = ModelConf(**(MODEL | dict(arch="hybrid", init_mode="he", full_attn_layer_list="1",
                                        apply_conv_in_causal_attn=True, apply_attn_gate=True, qknorm=True)))
    else:
        from xllm.models.transformer import Transformer as cls
        cfg = ModelConf(**(MODEL | extra))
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


def assert_values(opt, lr_key="lr"):
    g = groups(opt)
    assert {"muon", "embed", "affine_vector", "final_norm", "readout"} <= set(g) <= set(WANT), set(g)
    assert "adamw" not in g, "an AdamW parameter without a role"
    for name, (lr, eps, wd) in WANT.items():
        if name not in g:  # e.g. no hidden_vector in a Transformer
            continue
        assert math.isclose(g[name][lr_key], lr, rel_tol=1e-12), (name, g[name][lr_key])
        assert math.isclose(g[name]["eps"], eps, rel_tol=1e-12), (name, g[name]["eps"])
        assert g[name]["weight_decay"] == wd, (name, g[name]["weight_decay"])


@pytest.mark.parametrize("arch", ARCHS)
def test_only_muon_matrices_have_no_role(arch):
    """Every parameter AdamW steps carries a role; Muon's matrices carry none, and take optim.muon's values."""
    from xllm.optim.muon_spec import split_muon_params
    model = build(arch)
    muon_params, _, _, _ = split_muon_params(model)
    muon_ids = {id(p) for p in muon_params}
    tags = roles_lib.param_roles(model)
    untagged = {n for n, p in model.named_parameters() if tags[id(p)] is None}
    assert untagged == {n for n, p in model.named_parameters() if id(p) in muon_ids}


def test_roles_are_the_adamw_config_fields():
    """ROLES and AdamWConf's role fields must not drift apart; Muon is not among them."""
    assert roles_lib.ROLES == tuple(AdamWConf().roles())
    assert "hidden_matrix" not in roles_lib.ROLES and "other" not in roles_lib.ROLES


def test_a_muon_weight_with_a_role_is_rejected(cpu_transport):
    """register_muon and register_role are written separately, so they can disagree: a tagged weight handed to
    Muon would silently step at optim.muon's values instead of its role's."""
    from xllm.optim.muon_spec import register_muon
    model = sharded("transformer")
    tags = roles_lib.param_roles(model)
    readout = next(m for m in model.modules()
                   if getattr(m, "weight", None) is not None and tags.get(id(m.weight)) == "readout")
    register_muon(readout, tp_dim=None)
    with pytest.raises(ValueError, match="must carry no AdamW role"):
        muon.build_muon(model, CFG)


@pytest.mark.parametrize("arch", ARCHS)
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
])
def test_invalid_values(role, match):
    with pytest.raises(ValueError, match=match):
        AdamWConf(**role)


ADAMW = OptimConf(optimizer="adamw", adamw=CFG.adamw)  # the same roles, without Muon


@pytest.mark.parametrize("arch", ARCHS)
def test_standalone_adamw_groups(arch, caplog):
    """optim.optimizer=adamw with roles: one AdamW group per role, and the default group, at the base optim.adamw
    values, holding exactly the matrices register_muon declares (no hidden_matrix role, no warning for them). A
    resume applies the configured values again."""
    from xllm.optim import build_optimizer
    from xllm.optim.muon_spec import split_muon_params
    model = build(arch)
    opt, _ = build_optimizer(model, ADAMW, 10, "fp32")
    assert type(opt) is torch.optim.AdamW
    assert "have no role" not in caplog.text
    want = {name: values for name, values in WANT.items() if name != "muon"} | {"adamw": (2e-3, 1e-8, 0.1)}

    def check(lr_key):
        g = groups(opt)
        assert {"adamw", "embed", "affine_vector", "final_norm", "readout"} <= set(g) <= set(want), set(g)
        for name in g:
            lr, eps, wd = want[name]
            assert math.isclose(g[name][lr_key], lr, rel_tol=1e-12), (name, g[name][lr_key])
            assert math.isclose(g[name]["eps"], eps, rel_tol=1e-12) and g[name]["weight_decay"] == wd, (name, g[name])
            assert g[name]["betas"] == (ADAMW.adamw.beta1, ADAMW.adamw.beta2)
        assert "role" not in g["adamw"]
        assert {id(p) for p in g["adamw"]["params"]} == {id(p) for p in split_muon_params(model)[0]}
        assert sum(len(group["params"]) for group in opt.param_groups) == len(list(model.parameters()))

    check("initial_lr")
    for group in opt.param_groups:
        group.update(initial_lr=1.0, eps=1.0, weight_decay=1.0)
    restore_optimizer_config(opt, ADAMW)
    check("initial_lr")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()


def test_standalone_adamw_without_roles_is_unchanged():
    """No role set: one plain group, and a resume keeps the checkpoint's values (upstream's AdamW resume)."""
    from xllm.optim import build_optimizer
    plain = OptimConf(optimizer="adamw", adamw=PLAIN)
    opt, _ = build_optimizer(build("transformer"), plain, 10, "fp32")
    assert len(opt.param_groups) == 1 and "role" not in opt.param_groups[0]
    opt.param_groups[0]["eps"] = 1.0
    restore_optimizer_config(opt, plain)
    assert opt.param_groups[0]["eps"] == 1.0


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


@pytest.mark.parametrize("arch", ["moe", "mova", "gekko_mova"])
def test_router_init_std(arch, monkeypatch):
    """model.init_router_std: a gaussian std for the routers alone; the other matrices keep their init."""
    def routers_and_experts(std):
        monkeypatch.setitem(MODEL, "init_router_std", std)
        model = build(arch)
        tags = roles_lib.param_roles(model)
        routers = [p for p in model.parameters() if tags[id(p)] == "router"]
        experts = [p for n, p in model.named_parameters() if n.endswith("experts.weight1")]
        return routers, experts
    routers, experts = routers_and_experts(2e-3)
    assert routers and all(abs(w.std().item() / 2e-3 - 1) < 0.15 for w in routers), [w.std().item() for w in routers]
    default_routers, default_experts = routers_and_experts(None)
    for a, b in zip(experts, default_experts):  # the experts keep their init scale
        assert abs(a.std().item() / b.std().item() - 1) < 0.1
    assert all(abs(w.std().item() / 2e-3 - 1) > 0.5 for w in default_routers)  # unset: the plain init
    with pytest.raises(AssertionError, match="init_router_std"):
        ModelConf(**(MODEL | dict(init_router_std=0.0)))


def trainer(optim, **model):
    from xllm.config import DataLoaderConfig, SlurmConf, TokenizerConf, TrainerConf, ValidConf
    return TrainerConf(slurm=SlurmConf(), model=ModelConf(**(MODEL | model)), optim=optim, valid=ValidConf(),
                       tokenizer=TokenizerConf(), dataloader=DataLoaderConfig())


def test_roles_require_fsdp2():
    """FSDP1 flattens the parameters, so the roles' tags would not find them."""
    with pytest.raises(AssertionError, match="require FSDP2"):
        trainer(ADAMW, ddp_backend="fsdp1")
    trainer(ADAMW)
    trainer(OptimConf(optimizer="adamw", adamw=PLAIN), ddp_backend="fsdp1")  # no roles: FSDP1 is fine


def test_logged_lrs(cpu_transport):
    """train.py logs the base group's lr as lr: Muon's, or standalone AdamW's default group (not param_groups[0],
    the embedding's), and each other group's as <role>_lr."""
    from xllm.optim import build_optimizer
    from xllm.optim.roles import logged_lrs
    opt, _ = build_optimizer(build("moe"), ADAMW, 10, "fp32")
    for group in opt.param_groups:
        group["lr"] = group["initial_lr"]
    lr, others = logged_lrs(opt, ADAMW)
    assert opt.param_groups[0]["role"] == "embed" and lr == 2e-3
    assert others == {"embed_lr": 6.4e-2, "router_lr": 1e-3, "affine_vector_lr": 1.6e-2, "bias_vector_lr": 8e-3,
                      "final_norm_lr": 2e-3, "readout_lr": 2.75e-3}
    opt = muon.build_muon(sharded("transformer"), CFG)
    lr, others = logged_lrs(opt, CFG)
    assert lr == 8e-3 and "muon_lr" not in others and others["embed_lr"] == 6.4e-2
    opt, _ = build_optimizer(build("transformer"), OptimConf(optimizer="adamw", adamw=PLAIN), 10, "fp32")
    assert logged_lrs(opt, OptimConf(optimizer="adamw", adamw=PLAIN))[1] == {}


def test_resume_standalone_adamw_roles(tmp_path):
    """A checkpoint written with roles resumes: the moments are kept and the configured values replace the saved
    ones. One written with other roles (or without) is rejected, not silently relabelled."""
    from xllm.optim import build_optimizer
    from xllm.utils import set_sharded_optimizer_state
    model = build("transformer")
    opt, _ = build_optimizer(model, ADAMW, 10, "fp32")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    torch.save(opt.state_dict(), tmp_path / "optim.pt")
    saved = torch.load(tmp_path / "optim.pt", weights_only=False)

    new = OptimConf(optimizer="adamw", adamw=replace(CFG.adamw, embed=AdamWRoleConf(lr=1e-2)))
    opt2, _ = build_optimizer(model, new, 10, "fp32")
    set_sharded_optimizer_state(model, opt2, saved, dcp=False)
    restore_optimizer_config(opt2, new)
    assert groups(opt2)["embed"]["initial_lr"] == 1e-2
    assert torch.equal(opt2.state[model.embed.weight]["exp_avg"], opt.state[model.embed.weight]["exp_avg"])

    plain, _ = build_optimizer(model, OptimConf(optimizer="adamw", adamw=PLAIN), 10, "fp32")
    with pytest.raises(ValueError, match="number of parameter groups|the roles differ"):  # torch counts them first
        set_sharded_optimizer_state(model, plain, torch.load(tmp_path / "optim.pt", weights_only=False), dcp=False)
    other = OptimConf(optimizer="adamw", adamw=replace(CFG.adamw, router=AdamWRoleConf(lr=1e-2)))
    moe = build("moe")
    opt3, _ = build_optimizer(moe, ADAMW, 10, "fp32")
    relabelled = opt3.state_dict()
    relabelled["param_groups"][1]["role"] = "hidden_vector"  # same groups, another role: a checkpoint from before a rename
    opt4, _ = build_optimizer(moe, other, 10, "fp32")
    with pytest.raises(ValueError, match="the roles differ"):
        set_sharded_optimizer_state(moe, opt4, relabelled, dcp=False)


@pytest.fixture
def one_process_group():
    if dist.is_initialized():
        yield
        return
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_dcp_reload_of_a_plain_optimizer_into_roles_is_rejected(one_process_group):
    """The distributed-checkpoint path (base-model reload, reload_base_optim_state) does not count the groups: a plain
    AdamW optimizer state loaded into a run with roles left the role groups without their values (KeyError later)."""
    from xllm.optim import build_optimizer
    from xllm.utils import get_sharded_optimizer_state, set_sharded_optimizer_state
    model = build("transformer")
    plain, _ = build_optimizer(model, OptimConf(optimizer="adamw", adamw=PLAIN), 10, "fp32")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    plain.step()
    saved = get_sharded_optimizer_state(model, plain, dcp=True)
    opt, _ = build_optimizer(model, ADAMW, 10, "fp32")
    with pytest.raises(ValueError, match="the roles differ"):
        set_sharded_optimizer_state(model, opt, saved, dcp=True)
    roles, _ = build_optimizer(model, ADAMW, 10, "fp32")  # the same roles round-trip
    roles.step()
    same, _ = build_optimizer(model, ADAMW, 10, "fp32")
    set_sharded_optimizer_state(model, same, get_sharded_optimizer_state(model, roles, dcp=True), dcp=True)
    assert [g.get("role") for g in same.param_groups] == [g.get("role") for g in roles.param_groups]


def test_standalone_adamw_warns_on_untagged_vectors(caplog):
    """A parameter no module tags (and register_muon does not declare) is named in a warning."""
    from xllm.optim import build_optimizer
    model = build("transformer")
    model.extra = torch.nn.Parameter(torch.zeros(4))
    build_optimizer(model, ADAMW, 10, "fp32")
    assert "have no role" in caplog.text and "extra" in caplog.text


# each parameter's role by its name (issue #157's table); the first matching pattern wins, None: a Muon matrix
BY_NAME = [
    (r"^embed\.weight$", "embed"),
    (r"^output\.final_norm\.", "final_norm"),
    (r"^output\.output\.weight$", "readout"),
    (r"\.router\.weight$", "router"),
    (r"(^|\.)(norm|timenorm|query_norm|key_norm)\.weight$", "affine_vector"),
    (r"(^|\.)(norm|timenorm)\.bias$|\.(wr|wv)\.bias$|_conv\.bias$", "bias_vector"),
    (r"_conv\.weight$|\.cema\.(alpha|delta|gamma|theta)$|\.alphabet$", "hidden_vector"),
]
# the switches that add parameters: the AWM forget gate (alphabet) and the bias of wr
GATED = dict(apply_awm_gate=True, apply_bias_term=True)


def expected_role(name):
    import re
    return next((role for pattern, role in BY_NAME if re.search(pattern, name)), None)


@pytest.mark.parametrize("gated", [False, True], ids=["plain", "gated"])
@pytest.mark.parametrize("arch", ARCHS)
def test_each_role_by_name(arch, gated, monkeypatch):
    if gated:
        if arch == "transformer" or arch in ("moe", "mova"):
            pytest.skip("Gekko blocks only")
        for key, value in GATED.items():
            monkeypatch.setitem(MODEL, key, value)
    model = build(arch)
    tags = roles_lib.param_roles(model)
    got = {n: tags[id(p)] for n, p in model.named_parameters()}
    assert got == {n: expected_role(n) for n in got}
    if gated:
        assert any(n.endswith(".alphabet") for n in got) and any(n.endswith(".wr.bias") for n in got)


def test_gca_roles():
    """GatedChunkAttention is not in a model yet: its block, built alone, has the same roles (wv's bias included)."""
    from xllm.models.blocks import GCABlock
    cfg = ModelConf(**(MODEL | GATED | dict(arch="gekko", init_mode="he", chunk_size=4, timenorm_num_groups=2)))
    torch.manual_seed(0)
    block = GCABlock(cfg, layer_id=0)
    tags = roles_lib.param_roles(block)
    got = {n: tags[id(p)] for n, p in block.named_parameters()}
    assert got == {n: expected_role("layers.0." + n) for n in got}
    assert got["gca.wv.bias"] == "bias_vector"
