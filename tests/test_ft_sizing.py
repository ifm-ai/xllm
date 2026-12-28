import pytest
import torch
from torch import nn

from tests.optim_conf import optim_conf
from xllm.ft.node import NodeResources
from xllm.ft.sizing import (
    GPU_COPY_BYTES, SLOTS_PER_RANK, STEP_BYTES, USABLE_FRACTION, RankState, check_gpu, check_host, rank_state,
)

GB = 10**9


def node(shm_gb, ram_gb, gpus=8, shm_free_gb=None, ram_available_gb=None, ours_gb=0):
    return NodeResources(
        gpus=gpus, shm_bytes=shm_gb * GB, ram_bytes=ram_gb * GB, slot_dir_bytes=ours_gb * GB,
        shm_free_bytes=(shm_gb if shm_free_gb is None else shm_free_gb) * GB,
        ram_available_bytes=(ram_gb if ram_available_gb is None else ram_available_gb) * GB,
    )


class Net(nn.Module):
    """An fp32 and a bf16 layer, a frozen weight, a persistent and a non-persistent buffer."""

    def __init__(self):
        super().__init__()
        self.fp32 = nn.Linear(16, 8)  # 136 params
        self.bf16 = nn.Linear(8, 4, bias=False).to(torch.bfloat16)  # 32 params
        self.frozen = nn.Parameter(torch.zeros(10), requires_grad=False)
        self.register_buffer("kept", torch.zeros(5, dtype=torch.float64))
        self.register_buffer("rebuilt", torch.zeros(1000), persistent=False)


def test_state_of_adamw_from_the_parameters():
    model = Net()
    state = rank_state(model, torch.optim.AdamW(model.parameters()))
    assert state.params == 136 * 4 + 32 * 2 + 10 * 4
    assert state.buffers == 5 * 8  # the non-persistent buffer is not state
    # exp_avg and exp_avg_sq in the parameter's dtype, an fp32 step per tensor; none for the frozen weight
    assert state.optim == 2 * (136 * 4 + 32 * 2) + 3 * STEP_BYTES
    amsgrad = rank_state(model, torch.optim.AdamW(model.parameters(), amsgrad=True))
    assert amsgrad.optim == 3 * (136 * 4 + 32 * 2) + 3 * STEP_BYTES
    # Standalone torch.optim.AdamW with per-role param groups (which carry algorithm="adamw")
    # still stores moments in each parameter's dtype, not Muon's fp32 AdamW state.
    role_groups = [
        {"params": [model.fp32.weight, model.fp32.bias], "algorithm": "adamw", "role": "readout"},
        {"params": [model.bf16.weight], "algorithm": "adamw"},
    ]
    with_roles = rank_state(model, torch.optim.AdamW(role_groups))
    assert with_roles.optim == state.optim


def test_state_of_muon_from_its_groups():
    from xllm.optim.muon import adamw_group, muon_group

    model = Net()
    cfg = optim_conf(optimizer="muon")
    # Muon's groups as build_muon makes them: its matrices, then AdamW for the rest
    groups = [muon_group(cfg, [model.fp32.weight, model.bf16.weight]), adamw_group(cfg, [model.fp32.bias])]
    state = rank_state(model, torch.optim.Optimizer(groups, {}))
    # an fp32 momentum per Muon matrix, whatever its dtype; fp32 exp_avg, exp_avg_sq and step for AdamW
    assert state.optim == 4 * (128 + 32) + 2 * 4 * 8 + STEP_BYTES


def test_unknown_optimizer_is_refused():
    model = Net()
    with pytest.raises(ValueError):
        rank_state(model, torch.optim.SGD(model.parameters(), lr=0.1))


def test_slots_and_staging():
    state = RankState(params=4 * GB, optim=8 * GB, buffers=1)
    assert state.slot == 12 * GB + 1
    assert state.staging(dcp_for_optimizer=True) - state.staging(dcp_for_optimizer=False) == 8 * GB


def test_8b_on_16_gpus_fits_both_clusters():
    # 8B over 16 GPUs with AdamW: 0.5e9 fp32 local params, 6 GB of state; 4 slots * 8 GPUs = 192 GB of /dev/shm
    assert SLOTS_PER_RANK == 4
    for shm in (504, 1008):
        shm_check, ram_check = check_host(6 * GB, 2 * GB, node(shm, 2 * shm))
        assert shm_check.needed == 192 * GB and shm_check.ok
        assert ram_check.needed == 192 * GB + 16 * GB and ram_check.ok  # no pinned staging, only the checkpoint's


def test_shortfall_is_reported():
    shm_check, _ = check_host(int(23.4 * GB), 0, node(504, 1000))  # 1T on 512 GPUs on the first cluster
    assert not shm_check.ok
    assert shm_check.available == int(USABLE_FRACTION * 504 * GB)
    assert "SHORT by" in str(shm_check)


def test_free_space_not_total():
    # 192 GB of slots fit in a 504 GB /dev/shm, but not when other jobs' files left only 200 GB of it free
    assert check_host(6 * GB, 0, node(504, 2000))[0].ok
    shm_check, ram_check = check_host(6 * GB, 0, node(504, 2000, shm_free_gb=200))
    assert not shm_check.ok and shm_check.available == int(USABLE_FRACTION * 200 * GB)
    assert ram_check.ok
    # our own slots from before a restart are reused: they count as free
    assert check_host(6 * GB, 0, node(504, 2000, shm_free_gb=200, ours_gb=192))[0].ok


def test_available_ram_not_total():
    _, ram_check = check_host(6 * GB, 2 * GB, node(504, 2000, ram_available_gb=250))
    assert not ram_check.ok and ram_check.available == int(USABLE_FRACTION * 250 * GB)
    _, ram_check = check_host(6 * GB, 2 * GB, node(504, 2000, ram_available_gb=250, ours_gb=192))
    assert ram_check.ok  # our tmpfs slots are out of MemAvailable, and are reused


def test_gpu_check_adds_small_copy_buffers():
    assert check_gpu(50 * GB, 80 * GB).needed == 50 * GB + GPU_COPY_BYTES
    assert not check_gpu(80 * GB - GPU_COPY_BYTES // 2, 80 * GB).ok


class FakeCuda:
    def __init__(self, monkeypatch, peaks, total, outside=0, reserved=0):
        """outside: memory outside the caching allocator (context, NCCL); reserved: what the allocator holds now."""
        self.peaks = iter(peaks)
        monkeypatch.setattr("torch.cuda.max_memory_reserved", lambda: next(self.peaks))
        monkeypatch.setattr("torch.cuda.memory_reserved", lambda: reserved)
        monkeypatch.setattr("torch.cuda.mem_get_info", lambda: (total - outside - reserved, total))


def test_gpu_peak_counts_steps_not_iterations(monkeypatch):
    from xllm.ft.sizing import GpuPeakRecorder

    FakeCuda(monkeypatch, peaks=[10 * GB] * 20, total=80 * GB)
    rec = GpuPeakRecorder(steps=3)
    rec.record(0)  # model build: not a step sample
    assert rec.peaks == []
    rec.record(1)
    rec.record(1)  # an iteration that skipped the step (overflow)
    rec.record(2)
    assert len(rec.peaks) == 2 and not rec.copies_allowed
    rec.record(3)
    assert rec.copies_allowed and rec.verdict.needed == 10 * GB + GPU_COPY_BYTES
    rec.record(4)  # no-op after the verdict
    assert len(rec.peaks) == 3


def test_gpu_shortfall_keeps_copies_off(monkeypatch):
    from xllm.ft.sizing import GpuPeakRecorder

    FakeCuda(monkeypatch, peaks=[80 * GB] * 5, total=80 * GB)
    rec = GpuPeakRecorder(steps=2)
    for step in range(4):
        rec.record(step)
    assert rec.verdict is not None and not rec.verdict.ok and not rec.copies_allowed


def test_gpu_memory_outside_the_allocator_is_not_available(monkeypatch):
    from xllm.ft.sizing import GpuPeakRecorder

    # the peak fits in the GPU with the copy buffers, but not once the context and NCCL take 2 GB of it
    FakeCuda(monkeypatch, peaks=[78 * GB] * 5, total=80 * GB, outside=2 * GB, reserved=70 * GB)
    rec = GpuPeakRecorder(steps=2)
    for step in range(4):
        rec.record(step)
    assert rec.verdict.available == 78 * GB and not rec.verdict.ok
