"""Issue 269: attention/expert Muon groups without changing legacy Muon behavior."""
import ast
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from tests.test_muon_missing_grad import LocalMesh, cpu_transport  # noqa: F401
from tests.test_roles import CFG as ADAMW_ROLES_CFG
from tests.test_roles import CFG_PLAIN as ADAMW_PLAIN_CFG
from tests.test_roles import build as build_transformer
from tests.test_roles import sharded
from xllm.config import MuonConf, MuonRoleConf, OptimConf
from xllm.optim import build_lr_scheduler, restore_optimizer_config
from xllm.optim import muon
from xllm.optim.muon_spec import muon_spec, split_muon_params


class TwoRoles(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(4, 4, bias=False)
        self.expert = nn.Linear(4, 4, bias=False)
        self.other = nn.Linear(4, 4, bias=False)
        from xllm.optim.muon_spec import register_muon
        register_muon(self.attn, group="attn", tp_dim=None)
        register_muon(self.expert, group="expert", tp_dim=None)
        register_muon(self.other, group="expert", tp_dim=None)


def role_cfg(attn_lr=0.01, expert_lr=0.02, attn_wd=0.03, expert_wd=0.04):
    return OptimConf(
        optimizer="muon",
        muon=MuonConf(
            lr=0.005,
            weight_decay=0.01,
            momentum=0.9,
            attn=MuonRoleConf(lr=attn_lr, weight_decay=attn_wd),
            expert=MuonRoleConf(lr=expert_lr, weight_decay=expert_wd),
        ),
    )


def sharded_roles(seed=123):
    torch.manual_seed(seed)
    model = TwoRoles()
    mesh = OneRankMesh()
    for p in model.parameters():
        p.device_mesh = mesh
    return model


class OneRankMesh(LocalMesh):
    ndim = 1


def by_name(opt):
    return {g.get("role", g["algorithm"]): g for g in opt.param_groups}


def train_lr_metrics(param_groups):
    path = Path(__file__).resolve().parents[1] / "train.py"
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "muon_lr_metrics")
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["muon_lr_metrics"](param_groups)


def optim_snapshot(opt):
    snapshots = []
    for group in opt.param_groups:
        if group["algorithm"] != "muon":
            continue
        ids = {id(p) for p in group["params"]}
        snapshots.append({k: v for k, v in group.items() if k not in ("params", "initial_lr")}
                         | {"params": [i for i, p in enumerate(opt._muon_params) if id(p) in ids]})
    return snapshots


def test_role_schema_validation_and_optimizer_guard():
    cfg = MuonConf()
    assert cfg.attn == MuonRoleConf() and cfg.expert == MuonRoleConf()
    assert cfg.roles() == {"attn": cfg.attn, "expert": cfg.expert}
    assert not cfg.roles_set()
    for field in ("lr", "weight_decay"):
        for value in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=f"optim.muon.attn.{field}"):
                MuonConf(attn=MuonRoleConf(**{field: value}))
    with pytest.raises(AssertionError, match="optim.optimizer=muon"):
        OptimConf(optimizer="adamw", muon=MuonConf(attn=MuonRoleConf(lr=0.01)))


def test_specs_default_legacy_and_registered_roles_follow_canonical_order():
    assert muon_spec().group is None
    assert muon_spec(group="attn").merge_axis("h").group == "attn"
    model = TwoRoles()
    params, specs, names, _ = split_muon_params(model)
    assert [name for name, _ in model.named_parameters()] == ["attn.weight", "expert.weight", "other.weight"]
    assert params == [model.attn.weight, model.expert.weight, model.other.weight]
    assert [s.group for s in specs] == ["attn", "expert", "expert"]
    assert names == ["attn.weight", "expert.weight", "other.weight"]


@pytest.mark.parametrize("adamw_roles", [False, True])
def test_unset_muon_roles_preserve_legacy_groups_and_updates(cpu_transport, adamw_roles):
    model = sharded_roles()
    cfg = copy.deepcopy(ADAMW_ROLES_CFG if adamw_roles else ADAMW_PLAIN_CFG)
    cfg.muon.attn = MuonRoleConf()
    cfg.muon.expert = MuonRoleConf()
    cfg.muon.expert = MuonRoleConf()
    cfg.muon.attn = MuonRoleConf()
    cfg.muon.expert = MuonRoleConf()
    opt = muon.build_muon(model, cfg)
    expected = [("muon", None)] + ([] if adamw_roles else [("adamw", None)])
    assert [(g["algorithm"], g.get("role")) for g in opt.param_groups] == expected
    assert len(opt.param_groups[0]["params"]) == 3


@pytest.mark.parametrize("adamw_roles", [False, True])
def test_legacy_commit_ece57c67_parity(cpu_transport, tmp_path, adamw_roles):
    """Execute the pinned optimizer itself; defaults and #241's AdamW roles leave Muon untouched."""
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "-C", str(root), "show", "ece57c6778d9ae67abb0097a4b65429ba50ff468:xllm/optim/muon.py"])
    path = tmp_path / "legacy_muon.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("xllm.optim.legacy_muon_269", path)
    legacy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = legacy
    spec.loader.exec_module(legacy)
    cfg = copy.deepcopy(ADAMW_ROLES_CFG if adamw_roles else ADAMW_PLAIN_CFG)
    cfg.muon.attn = MuonRoleConf()
    cfg.muon.expert = MuonRoleConf()
    models = [sharded("transformer"), sharded("transformer")]
    opts = [legacy.build_muon(models[0], cfg), muon.build_muon(models[1], cfg)]
    torch.manual_seed(13)
    for _ in range(10):
        losses = []
        for model, opt in zip(models, opts):
            loss = sum(p.square().sum() for p in model.parameters())
            loss.backward()
            losses.append(loss.detach())
            opt.step()
            opt.zero_grad()
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    names = [[n for n, _ in model.named_parameters()] for model in models]
    assert names[0] == names[1]
    for old, new in zip(opts[0].param_groups, opts[1].param_groups):
        old_params = [names[0][[id(p) for p in models[0].parameters()].index(id(p))] for p in old["params"]]
        new_params = [names[1][[id(p) for p in models[1].parameters()].index(id(p))] for p in new["params"]]
        assert old_params == new_params
        assert {k: v for k, v in old.items() if k != "params"} == {k: v for k, v in new.items() if k != "params"}
    for (name, old), (new_name, new) in zip(models[0].state_dict().items(), models[1].state_dict().items()):
        assert name == new_name
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    for p1, p2 in zip(opts[0].param_groups[0]["params"], opts[1].param_groups[0]["params"]):
        for key, before in opts[0].state[p1].items():
            torch.testing.assert_close(before, opts[1].state[p2][key], rtol=0, atol=0)
    expected_keys = {"lr", "adamw_lr"} if not adamw_roles else {
        "lr", "embed_lr", "hidden_vector_lr", "final_norm_lr", "readout_lr",
    }
    assert set(train_lr_metrics(opts[1].param_groups)[0]) == expected_keys


def test_uniform_split_is_bit_identical_and_uses_one_fused_pass(cpu_transport):
    cfg = role_cfg(attn_lr=0.005, expert_lr=0.005, attn_wd=0.01, expert_wd=0.01)
    single_model, split_model = sharded_roles(), sharded_roles()
    single_cfg = copy.deepcopy(cfg)
    single_cfg.muon.attn = single_cfg.muon.expert = MuonRoleConf()
    single = muon.build_muon(single_model, single_cfg)
    split = muon.build_muon(split_model, cfg)
    assert optim_snapshot(single)[0]["params"] == [0, 1, 2]
    assert [(g["role"], g["lr"], g["weight_decay"]) for g in split.param_groups[:2]] == [
        ("muon_attn", 0.005, 0.01), ("muon_expert", 0.005, 0.01),
    ]
    fused_calls = []
    original = split._orthogonalize
    def counted():
        fused_calls.append(1)
        original()
    split._orthogonalize = counted
    torch.manual_seed(7)
    for _ in range(20):
        grads = [torch.randn_like(p) for p in single_model.parameters()]
        for p1, p2, g in zip(single_model.parameters(), split_model.parameters(), grads):
            p1.grad = p2.grad = g
        single.step()
        split.step()
    assert len(fused_calls) == 20
    for p1, p2 in zip(single_model.parameters(), split_model.parameters()):
        torch.testing.assert_close(p1, p2, rtol=0, atol=0)

    # A missing gradient zeroes that direction once per step, not after an earlier role's fused update.
    for grad in (torch.randn_like(single_model.attn.weight), torch.randn_like(single_model.expert.weight)):
        for one, two in zip((single_model.attn.weight, single_model.expert.weight),
                            (split_model.attn.weight, split_model.expert.weight)):
            one.grad = two.grad = grad.clone()
        single.step()
        split.step()
    for p1, p2 in zip(single_model.parameters(), split_model.parameters()):
        torch.testing.assert_close(p1, p2, rtol=0, atol=0)
    for p1, p2 in zip(single._muon_params, split._muon_params):
        torch.testing.assert_close(single.state[p1]["momentum"], split.state[p2]["momentum"], rtol=0, atol=0)


def test_role_updates_are_decoupled_and_wsd_applies_to_each_group(cpu_transport):
    model = sharded_roles()
    before = [p.detach().clone() for p in model.parameters()]
    cfg = OptimConf(
        optimizer="muon", warmup=0, scheduler="wsd", wsd_decay_duration_steps=10,
        wsd_decay_style="linear", lr_end_ratio=0.0,
        muon=MuonConf(
            lr=0.001, weight_decay=0.002, adjust_lr="none",
            attn=MuonRoleConf(lr=0.02, weight_decay=0.03),
            expert=MuonRoleConf(lr=0.005, weight_decay=0.07),
        ),
    )
    opt = muon.build_muon(model, cfg)
    sched = build_lr_scheduler(opt, cfg, 10)
    groups = by_name(opt)
    assert [g["role"] for g in opt.param_groups[:2]] == ["muon_attn", "muon_expert"]
    assert opt._muon_params == [model.attn.weight, model.expert.weight, model.other.weight]
    assert groups["muon_expert"]["params"] == [model.expert.weight, model.other.weight]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    assert groups["muon_attn"]["lr"] == 0.02
    assert groups["muon_expert"]["lr"] == 0.005
    opt.step()
    torch.testing.assert_close(opt.u[0], torch.full_like(opt.u[0], 0.25))
    torch.testing.assert_close(opt.u[1], torch.full_like(opt.u[1], 0.25))
    sched.step()
    assert groups["muon_attn"]["lr"] == pytest.approx(0.018)
    assert groups["muon_expert"]["lr"] == pytest.approx(0.0045)
    for _ in range(9):
        sched.step()
    assert groups["muon_attn"]["lr"] == pytest.approx(0)
    assert groups["muon_expert"]["lr"] == pytest.approx(0)
    torch.testing.assert_close(opt.state[model.attn.weight]["momentum"], torch.ones(4, 4))
    torch.testing.assert_close(opt.state[model.expert.weight]["momentum"], torch.ones(4, 4))
    torch.testing.assert_close(before[0] * (1 - 0.02 * 0.03) - 0.02 * 0.25, model.attn.weight)
    torch.testing.assert_close(before[1] * (1 - 0.005 * 0.07) - 0.005 * 0.25, model.expert.weight)


def test_empty_role_fails_closed_before_optimizer_step(cpu_transport):
    model = sharded("transformer")
    specs = split_muon_params(model)[1]
    assert any(spec.group == "attn" for spec in specs)
    assert all(spec.group != "expert" for spec in specs)
    with pytest.raises(ValueError, match="expert.*0 parameters"):
        muon.build_muon(model, role_cfg())
    empty = nn.Linear(4, 4)
    from xllm.optim.muon_spec import register_muon
    register_muon(empty, tp_dim=None)
    with pytest.raises(ValueError, match="attn.*expert.*0 parameters"):
        empty.weight.device_mesh = OneRankMesh()
        empty.bias.device_mesh = OneRankMesh()
        muon.build_muon(empty, role_cfg())


def test_split_state_roundtrip_rebinds_every_momentum_and_restores_role_config(cpu_transport):
    model = sharded_roles()
    cfg = role_cfg()
    opt = muon.build_muon(model, cfg)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    resumed_model = sharded_roles()
    resumed_model.load_state_dict(model.state_dict())
    resumed = muon.build_muon(resumed_model, role_cfg(0.5, 0.6, 0.7, 0.8))
    resumed.load_state_dict(saved)
    restore_optimizer_config(resumed, cfg)
    assert resumed._muon_fqns == opt._muon_fqns
    assert all(resumed.m[i] is not None for i in range(len(resumed._muon_params)))
    assert [(g["role"], g["initial_lr"], g["weight_decay"]) for g in resumed.param_groups[:2]] == [
        ("muon_attn", 0.01, 0.03), ("muon_expert", 0.02, 0.04),
    ]
    for p, q in zip(model.parameters(), resumed_model.parameters()):
        p.grad = q.grad = torch.ones_like(q)
    opt.step()
    resumed.step()
    for p, q in zip(model.parameters(), resumed_model.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_cross_rank_canonical_name_hash_is_sha256(monkeypatch):
    from xllm.optim.muon import canonical_muon_fqn_hash
    assert canonical_muon_fqn_hash(TwoRoles()) == canonical_muon_fqn_hash(TwoRoles())
    assert len(canonical_muon_fqn_hash(TwoRoles())) == 64


def test_lr_logging_is_role_aware_and_legacy_keys_are_unchanged():
    log = train_lr_metrics
    assert log([{"algorithm": "muon", "lr": 0.01}, {"algorithm": "adamw", "lr": 0.02}]) == (
        {"lr": 0.01, "adamw_lr": 0.02}, 0.01
    )
    assert log([
        {"algorithm": "muon", "role": "muon_attn", "lr": 0.01},
        {"algorithm": "muon", "role": "muon_expert", "lr": 0.02},
    ]) == ({"lr/muon_attn": 0.01, "lr/muon_expert": 0.02, "lr/muon_min": 0.01, "lr/muon_max": 0.02}, 0.015)
    assert log([
        {"algorithm": "muon", "role": "muon_attn", "lr": 0.01},
        {"algorithm": "muon", "role": "muon_expert", "lr": 0.02},
        {"algorithm": "adamw", "role": "embed", "lr": 0.03},
    ])[0]["embed_lr"] == 0.03
    with pytest.raises(ValueError, match="Muon"):
        log([{"algorithm": "adamw", "lr": 0.02}])


def test_telemetry_accepts_only_supported_muon_roles():
    from xllm.telemetry_192 import validate_optimizer_groups
    attn, expert = object(), object()
    assert validate_optimizer_groups([
        {"algorithm": "muon", "role": "muon_attn", "params": [attn]},
        {"algorithm": "muon", "role": "muon_expert", "params": [expert]},
    ]) == {id(attn): "muonw_body", id(expert): "muonw_body"}
    with pytest.raises(ValueError, match="incompatible role"):
        validate_optimizer_groups([{"algorithm": "muon", "role": "expert", "params": [attn]}])
