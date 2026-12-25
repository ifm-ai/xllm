"""
Sizing gate for the in-memory copies. Each rank copies its state (parameters, optimizer state, persistent
buffers) by D2H straight into its own slot file in slot_dir (RAM-backed, registered with cudaHostRegister), and a
background thread sends that slot over UCC to the same GPU index on the next node, which receives it straight into
its peer slot file. So each rank needs SLOTS_PER_RANK slots of its state size in slot_dir, no host staging buffer,
and only small GPU buffers.

The gate runs in two stages: /dev/shm and RAM at startup, from the state size of the actual model and optimizer;
GPU after the first steps, from the measured peak. A shortfall is printed with the numbers that caused it.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

import torch

from xllm.ft.node import NodeResources, discover_node

logger = logging.getLogger()

SLOTS_PER_RANK = 4  # own A/B + peer A/B, each the size of the rank's state
GPU_COPY_BYTES = 256 * 2**20  # small GPU buffers of the copy path (the slots are written by D2H, no GPU snapshot)
STEP_BYTES = 4  # AdamW's step count: one fp32 scalar per tensor
USABLE_FRACTION = 0.8  # share of /dev/shm and RAM the copies may use
GPU_PEAK_STEPS = 10  # steps whose memory peak is measured before the GPU check


@dataclass
class SizingCheck:
    what: str
    needed: int
    available: int

    @property
    def ok(self) -> bool:
        return self.needed <= self.available

    def __str__(self) -> str:
        verdict = "ok" if self.ok else f"SHORT by {(self.needed - self.available) / 1e9:.1f} GB"
        return f"ft sizing {self.what}: need {self.needed / 1e9:.1f} GB, have {self.available / 1e9:.1f} GB -> {verdict}"


@dataclass
class RankState:
    """Bytes of one rank's state, which one slot holds: local shards, in their dtypes."""
    params: int
    optim: int
    buffers: int

    @property
    def slot(self) -> int:
        return self.params + self.optim + self.buffers

    def staging(self, dcp_for_optimizer: bool) -> int:
        """Host memory a checkpoint stages on the CPU: the model state, and the optimizer state with DCP."""
        return self.params + self.buffers + (self.optim if dcp_for_optimizer else 0)

    def __str__(self) -> str:
        return (f"params {self.params / 1e9:.2f} + optimizer {self.optim / 1e9:.2f} + buffers "
                f"{self.buffers / 1e9:.2f} = {self.slot / 1e9:.2f} GB")


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t  # FSDP2 DTensor; FSDP1 flat params are already local


def _nbytes(t: torch.Tensor) -> int:
    t = _local(t)
    return t.numel() * t.element_size()


def param_bytes(model: torch.nn.Module) -> int:
    return sum(_nbytes(p) for p in model.parameters())


def buffer_bytes(model: torch.nn.Module) -> int:
    """Persistent buffers only: the non-persistent ones are rebuilt by the model and are not part of its state."""
    seen, total = set(), 0
    for module in model.modules():
        for name, b in module.named_buffers(recurse=False):
            if b is None or name in module._non_persistent_buffers_set or id(b) in seen:
                continue
            seen.add(id(b))
            total += _nbytes(b)
    return total


def optimizer_bytes(optimizer: torch.optim.Optimizer) -> int:
    """
    The state each parameter will get from the optimizer, from its param group: the state is created lazily on the
    first step, so it may not exist yet. Muon's groups say which algorithm steps their params (build_muon puts the
    registered matrices in the "muon" group): one fp32 momentum, or AdamW's fp32 exp_avg and exp_avg_sq and a step.
    torch.optim.AdamW keeps exp_avg and exp_avg_sq in the parameter's dtype (and max_exp_avg_sq with amsgrad).
    A parameter that never gets a gradient gets no state; those that do not require one are left out.
    """
    total = 0
    is_torch_adamw = isinstance(optimizer, torch.optim.AdamW)
    for group in optimizer.param_groups:
        algorithm = group.get("algorithm")
        if algorithm is None and not is_torch_adamw:
            raise ValueError(f"ft sizing: unknown optimizer state for {type(optimizer).__name__}")
        for p in group["params"]:
            if not p.requires_grad:
                continue
            n = _local(p).numel()
            if is_torch_adamw:
                moments = 3 if group.get("amsgrad") else 2
                total += moments * n * _local(p).element_size() + STEP_BYTES
            elif algorithm == "muon":
                total += 4 * n
            elif algorithm == "adamw":
                total += 2 * 4 * n + STEP_BYTES
            else:
                raise ValueError(f"ft sizing: unknown optimizer algorithm {algorithm!r}")
    return total


def rank_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> RankState:
    return RankState(param_bytes(model), optimizer_bytes(optimizer), buffer_bytes(model))


def check_host(slot_bytes: int, staging_bytes: int, node: NodeResources) -> List[SizingCheck]:
    """
    Per-node checks at startup. slot_bytes / staging_bytes are the largest over all ranks: the peer slots hold
    the state of another node's ranks. The slots are RAM (tmpfs) and registered in place, so RAM only adds the
    checkpoint staging. Both checks are against what is free now, not the totals: other jobs' files may hold
    much of /dev/shm. The files already in slot_dir are our slots from before a restart, which the copies reuse.
    """
    g, ours = node.gpus, node.slot_dir_bytes
    shm = SLOTS_PER_RANK * slot_bytes * g
    return [
        SizingCheck("/dev/shm", shm, int(USABLE_FRACTION * (node.shm_free_bytes + ours))),
        SizingCheck("RAM", shm + staging_bytes * g, int(USABLE_FRACTION * (node.ram_available_bytes + ours))),
    ]


def check_gpu(peak_reserved: int, gpu_bytes: int) -> SizingCheck:
    """gpu_bytes: what the caching allocator can have, i.e. the GPU less the memory outside it (context, NCCL)."""
    return SizingCheck("GPU", peak_reserved + GPU_COPY_BYTES, gpu_bytes)


class GpuPeakRecorder:
    """
    Records the reserved-memory peak of the first steps. Call record(step) just before
    the loop resets the peak statistics, so each call sees the previous iteration's peak.
    A sample is taken only when the step advanced since the last call: the first call
    (the model build) and iterations that skipped the step (loss-scale overflow) do not count.
    """

    def __init__(self, steps: int = GPU_PEAK_STEPS):
        self.steps = steps
        self.peaks: List[int] = []
        self.last_step: Optional[int] = None
        self.verdict: Optional[SizingCheck] = None
        self.allowed = False

    @property
    def copies_allowed(self) -> bool:
        return self.allowed

    def record(self, step: int):
        if self.verdict is not None:
            return
        advanced = self.last_step is not None and step != self.last_step
        self.last_step = step
        if not advanced:
            return
        self.peaks.append(torch.cuda.max_memory_reserved())
        if len(self.peaks) == self.steps:
            # the memory outside the caching allocator (CUDA context, NCCL buffers) is not available to it
            free, total = torch.cuda.mem_get_info()
            outside = total - free - torch.cuda.memory_reserved()
            self.verdict = check_gpu(max(self.peaks), total - outside)
            # copies are collective: they go on only if every rank fits
            nccl = torch.distributed.is_initialized() and torch.distributed.get_backend() == "nccl"
            ok = torch.tensor([int(self.verdict.ok)], device="cuda" if nccl else "cpu")  # the backend's, on every rank
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
            self.allowed = bool(ok.item())
            log = logger.info if self.allowed else logger.error
            note = "" if self.allowed else "; in-memory copies stay off" + ("" if not self.verdict.ok else " (another rank is short)")
            log(f"{self.verdict}{note}")


SIZING_EXIT = 78  # ft refused at startup (sizing gate, or UCC on no node): never retried or requeued


class SizingRefused(RuntimeError):
    pass


def startup_gate(model: torch.nn.Module, optimizer: torch.optim.Optimizer, slot_dir: str,
                 dcp_for_optimizer: bool) -> GpuPeakRecorder:
    """Stage 1: refuse ft before training if the copies cannot fit on this node. Collective."""
    state = rank_state(model, optimizer)
    sizes = torch.tensor([state.slot, state.staging(dcp_for_optimizer)], dtype=torch.int64, device="cuda")
    torch.distributed.all_reduce(sizes, op=torch.distributed.ReduceOp.MAX)
    slot_bytes, staging_bytes = sizes.tolist()
    node = discover_node(slot_dir)
    logger.info(f"ft sizing: this rank's state {state}; largest slot {slot_bytes / 1e9:.2f} GB, "
                f"{SLOTS_PER_RANK} slots x {node.gpus} GPUs; {slot_dir}: {node.shm_free_bytes / 1e9:.1f} GB free of "
                f"{node.shm_bytes / 1e9:.1f} GB, {node.slot_dir_bytes / 1e9:.1f} GB already ours; RAM "
                f"{node.ram_available_bytes / 1e9:.1f} GB available of {node.ram_bytes / 1e9:.1f} GB")
    checks = check_host(slot_bytes, staging_bytes, node)
    for check in checks:
        logger.info(str(check))
    short = [str(c) for c in checks if not c.ok]
    # every rank must take the same decision, or the ranks that go on hang in their next collective
    any_short = torch.tensor([int(bool(short))], device="cuda")
    torch.distributed.all_reduce(any_short, op=torch.distributed.ReduceOp.MAX)
    if any_short.item():
        raise SizingRefused("ft sizing gate refused ft: " + ("; ".join(short) if short else "another node is short"))
    return GpuPeakRecorder()
