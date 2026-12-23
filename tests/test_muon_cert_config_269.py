"""Lightweight configuration and parity checks for the Issue 269 replicated-state harness."""
import copy

import pytest
import torch

from xllm.distributed.replicated_state_test import MUON_ARMS, _build_optim_cfg, _pairwise_bit_mismatches, main


def test_certificate_arms_and_legacy_reference_settings():
    for arm, (attn_lr, attn_wd, expert_lr, expert_wd) in MUON_ARMS.items():
        cfg = _build_optim_cfg(arm)
        assert (cfg.muon.attn.lr, cfg.muon.attn.weight_decay) == (attn_lr, attn_wd)
        assert (cfg.muon.expert.lr, cfg.muon.expert.weight_decay) == (expert_lr, expert_wd)
        reference = _build_optim_cfg(arm, split_roles=False)
        assert (reference.muon.lr, reference.muon.weight_decay) == (attn_lr, attn_wd)
        assert not reference.muon.roles_set()
    assert not _build_optim_cfg().muon.roles_set()


def test_local_only_fused_plans_need_no_all_to_all_calls():
    from types import SimpleNamespace
    from xllm.distributed.replicated_state_test import _expected_all_to_all_calls

    local = SimpleNamespace(has_remote=False)
    remote = SimpleNamespace(has_remote=True)
    assert _expected_all_to_all_calls(local, None, 20) == 0
    assert _expected_all_to_all_calls(remote, None, 20) == 40
    assert _expected_all_to_all_calls(local, (None, local, None), 20) == 0
    assert _expected_all_to_all_calls(remote, (None, remote, None), 20) == 80


def test_transport_counter_counts_only_muon_orthogonalization(monkeypatch):
    from types import SimpleNamespace
    import xllm.distributed.replicated_state_test as harness

    calls = []
    monkeypatch.setattr(harness.dist, "all_to_all_single", lambda *args, **kwargs: calls.append(args))
    optimizer = SimpleNamespace(_orthogonalize=lambda: harness.dist.all_to_all_single())
    reference = (None, SimpleNamespace(_orthogonalize=lambda: harness.dist.all_to_all_single()), None)
    counts, transport = harness._count_muon_transport(optimizer, reference)
    monkeypatch.setattr(harness.dist, "all_to_all_single", transport)
    harness.dist.all_to_all_single()  # An unrelated EP/model collective is not Muon transport.
    optimizer._orthogonalize()
    reference[1]._orthogonalize()
    harness.dist.all_to_all_single()
    assert counts == {"orthogonalize": 1, "all_to_all": 2}
    assert len(calls) == 4


def test_pairwise_bit_mismatches_detect_weight_drift():
    model = torch.nn.Linear(2, 1, bias=False)
    reference = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9)
    model.weight.grad = reference.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    ref_optimizer.step()
    loss = model.weight.square().sum()
    assert _pairwise_bit_mismatches(model, reference, optimizer, ref_optimizer, loss, loss) == 0
    with torch.no_grad():
        reference.weight[0, 0] = torch.nextafter(reference.weight[0, 0], torch.tensor(2.0))
    assert _pairwise_bit_mismatches(model, reference, optimizer, ref_optimizer, loss, loss) == 1


def test_certificate_parser_rejects_inadequate_smoke_and_mixed_whole_run():
    with pytest.raises(SystemExit) as smoke:
        main(["--subtest", "A", "--muon-arm", "A1_proB", "--steps-a", "49"])
    with pytest.raises(SystemExit) as whole:
        main(["--subtest", "all", "--muon-arm", "A3_rho_ctrl"])
    assert smoke.value.code == whole.value.code == 2
