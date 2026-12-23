"""torchrun --nproc-per-node=2 tests/test_muon_groups_dist_269.py

FSDP2/Gloo transport replacement and cross-rank FQN agreement are exercised with the production DCP helpers.
"""
import copy
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from tests.test_muon_groups_269 import role_cfg, TwoRoles
from xllm.optim import build_lr_scheduler, restore_optimizer_config
from xllm.optim.muon import build_muon
from xllm.utils import get_model_state, get_sharded_optimizer_state, set_model_state, set_sharded_optimizer_state


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    torch.set_num_threads(1)
    checkpoint = Path(os.environ["MUON_269_DCP_DIR"])
    real_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    def build(seed, cfg, mesh):
        torch.manual_seed(seed)
        model = TwoRoles()
        fully_shard(model, mesh=mesh)
        opt = build_muon(model, cfg)
        return model, opt, build_lr_scheduler(opt, cfg, 100)

    def train(model, opt, sched, steps):
        # Explicit gradients avoid restarting a DTensor CPU RNG on fresh process-local mesh construction.
        for step in steps:
            for i, p in enumerate(model.parameters()):
                p.grad = torch.full_like(p, 0.01 * (step + 1) * (i + 1 + rank))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

    def snapshot(model, opt, sched):
        names = {id(p): name for name, p in model.named_parameters()}
        params = {name: p.detach().to_local().clone().cpu() for name, p in model.named_parameters()}
        state = {(names[id(p)], key): (value.to_local() if hasattr(value, "to_local") else value).detach().clone().cpu()
                 for p, values in opt.state.items() for key, value in values.items() if torch.is_tensor(value)}
        groups = [(g.get("role"), g["lr"], g["weight_decay"]) for g in opt.param_groups]
        return params, state, groups, copy.deepcopy(sched.state_dict())

    cfg = role_cfg(attn_lr=0.02, expert_lr=0.005, attn_wd=0.03, expert_wd=0.07)
    cfg.scheduler = "wsd"
    cfg.wsd_decay_duration_steps = 20
    cfg.wsd_decay_style = "linear"
    cfg.warmup = 2
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
    dist.barrier()
    with patch.object(torch, "empty", cpu_empty):
        reference = build(17, cfg, mesh)
        train(*reference, range(6))
        expected = snapshot(*reference)
        if rank == 0:
            print("DCP269: reference complete", flush=True)

        first = build(17, cfg, mesh)
        train(*first, range(3))
        dcp.save(get_model_state(first[0]), checkpoint_id=checkpoint / "model")
        dcp.save(get_sharded_optimizer_state(first[0], first[1], dcp=True), checkpoint_id=checkpoint / "optimizer")
        torch.save(first[2].state_dict(), checkpoint / f"scheduler-{rank}.pt")
        before = snapshot(*first)
        if rank == 0:
            print("DCP269: checkpoint saved", flush=True)
        dist.barrier()

        _resumed_model, _resumed_optimizer, _ = build(29, role_cfg(0.5, 0.6, 0.7, 0.8), mesh)
        resumed = (_resumed_model, _resumed_optimizer, build_lr_scheduler(_resumed_optimizer, cfg, 100))
        model_state = get_model_state(resumed[0])
        dcp.load(model_state, checkpoint_id=checkpoint / "model")
        set_model_state(resumed[0], model_state)
        optim_state = get_sharded_optimizer_state(resumed[0], resumed[1], dcp=True)
        dcp.load(optim_state, checkpoint_id=checkpoint / "optimizer")
        set_sharded_optimizer_state(resumed[0], resumed[1], optim_state, dcp=True)
        restore_optimizer_config(resumed[1], cfg)
        resumed[2].load_state_dict(torch.load(checkpoint / f"scheduler-{rank}.pt", weights_only=False))
        resumed_snapshot = snapshot(*resumed)
        torch.testing.assert_close(resumed_snapshot[0], before[0], rtol=0, atol=0)
        torch.testing.assert_close(resumed_snapshot[1], before[1], rtol=0, atol=0)
        assert resumed_snapshot[2] == before[2]
        assert resumed[1]._muon_fqns == first[1]._muon_fqns
        grouped_lr = {role: (group["lr"], group["initial_lr"], group["weight_decay"])
                      for group in resumed[1].param_groups for role in [group["role"]]}
        assert grouped_lr == {"muon_attn": (cfg.muon.attn.lr, cfg.muon.attn.lr, cfg.muon.attn.weight_decay),
                              "muon_expert": (cfg.muon.expert.lr, cfg.muon.expert.lr, cfg.muon.expert.weight_decay)}
        assert all(m is not None for m in resumed[1].m)
        if rank == 0:
            print("DCP269: restored boundary matches", flush=True)
        train(*resumed, range(3, 6))
        actual = snapshot(*resumed)
        if rank == 0:
            print("DCP269: resumed training complete", flush=True)
        assert actual[2:] == expected[2:], (actual[2:], expected[2:])
        for key in expected[1]:
            torch.testing.assert_close(actual[1][key], expected[1][key], rtol=0, atol=0)
        for name in expected[0]:
            torch.testing.assert_close(actual[0][name], expected[0][name], rtol=0, atol=0)
        assert actual[3] == expected[3]

        # Replay the constructor with a deliberately different rank-1 FQN order.
        mismatch = [None]
        fqns = [name for name, _ in first[0].named_parameters() if name.endswith("weight")]
        with patch("xllm.optim.muon.canonical_muon_fqns",
                   side_effect=lambda model: list(reversed(fqns)) if rank == 1 else fqns):
            try:
                build(31, cfg, mesh)
            except ValueError as exc:
                mismatch[0] = str(exc)
        all_mismatches = [None] * dist.get_world_size()
        dist.all_gather_object(all_mismatches, mismatch[0])
        assert all(message and "canonical FQN order differs" in message for message in all_mismatches), all_mismatches
    dist.barrier()
    if rank == 0:
        print("MUON_GROUPS_DIST_269_OK: bitwise DCP resume, role LR/WD, momentum and canonical FQN SHA-256")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
