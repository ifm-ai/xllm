"""Sealed-entrypoint boundaries for Issue 269's optional Muon role knobs."""
from pathlib import Path

import pytest

import scripts.v2_train_entrypoint as ep


KNOBS = {
    "muon_attn_lr": 0.003951,
    "muon_attn_wd": 0.012288,
    "muon_expert_lr": 0.002253,
    "muon_expert_wd": 0.007008,
}
FLAGS = {
    "muon_attn_lr": "--optim.muon.attn.lr",
    "muon_attn_wd": "--optim.muon.attn.weight_decay",
    "muon_expert_lr": "--optim.muon.expert.lr",
    "muon_expert_wd": "--optim.muon.expert.weight_decay",
}


def resolve(knobs):
    return ep.resolve_train_config(
        {"train_steps": 10, **knobs}, nproc=8, nnodes=1, dump_dir=Path("/tmp/d269"),
        wandb_entity="mbzuai-llm", wandb_project="test", wandb_name="test",
    )


def test_muon_role_knobs_are_absent_by_default_and_exact_when_supplied():
    meta, args = resolve({})
    for name, flag in FLAGS.items():
        assert flag not in args
        assert meta[name] is None

    meta, args = resolve(KNOBS)
    for name, value in KNOBS.items():
        assert meta[name] == value
        flag = FLAGS[name]
        assert args[args.index(flag) + 1] == f"{value:.8g}"


@pytest.mark.parametrize("name", list(KNOBS))
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True, "0.01", None])
def test_muon_role_knobs_reject_invalid_values(name, value):
    with pytest.raises(ValueError, match=name):
        resolve({name: value})


@pytest.mark.parametrize("name,value,limit", [
    ("muon_attn_lr", 1.01, 1.0),
    ("muon_expert_lr", 1.01, 1.0),
    ("muon_attn_wd", 10.01, 10.0),
    ("muon_expert_wd", 10.01, 10.0),
])
def test_muon_role_knob_upper_bounds(name, value, limit):
    with pytest.raises(ValueError, match=name):
        resolve({name: value})


@pytest.mark.parametrize("name", list(KNOBS))
def test_muon_role_knobs_fail_closed_with_adamw(name):
    with pytest.raises(ValueError, match=name):
        resolve({"optimizer": "adamw", "lr": 0.001, name: KNOBS[name]})
