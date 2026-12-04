"""
The trainer side of ft, kept out of train.py: train.py builds one FtTrainer when ft.enabled and calls its hooks
at fixed points of the run; with ft off none of this is created or called.
"""

import logging
import os
import shutil
import signal
import socket
import sys
from pathlib import Path
from typing import Any, Dict

from xllm.data.buffer_assembler.refill_cache import RefillCache
from xllm.distributed.slurm import get_local_rank
from xllm.ft.node import gpus_per_node
from xllm.ft.progress import Progress
from xllm.ft.rail import is_rail, pin_ucx_rail, rail_nic
from xllm.ft.replica import (DUMP_LOAD_EXIT, NO_COMMON_STEP_EXIT, NODE_FAULT_EXIT, PEER_FAULT_EXIT, CopyTransportError,
                              Replica, job_slot_dir, restore, restore_from_dump, run_epoch)
from xllm.ft.sizing import SIZING_EXIT, SizingRefused, startup_gate

logger = logging.getLogger()


def memory_restart(cfg) -> bool:
    """An ft restart that restores from the in-memory copies: it must not wait on the shared filesystem."""
    return cfg.ft.enabled and os.environ.get("FT_RESTORE") == "memory"


def dump_restart(cfg) -> bool:
    """An ft restart from disk for which the leader chose one of the agent dumps (FT_DUMP)."""
    return cfg.ft.enabled and os.environ.get("FT_RESTORE") == "disk" and bool(os.environ.get("FT_DUMP"))


def prepare_log_dir(cfg):
    """
    With ft on, logs and metrics go to a per-host local dir, so a shared-FS outage cannot block a restart;
    every host creates its own dirs, as xLLM's mkdir() only creates them on global rank 0.
    """
    for sub in ("restarts", "cluster_checks/jsonl"):
        Path(cfg.log_dir, sub).mkdir(parents=True, exist_ok=True)
    logger.info(f"ft: logs and metrics of this host are in {cfg.log_dir}")


def training_state(optimizer, scheduler, state, data_iterator) -> Dict[str, Any]:
    """The rank's non-tensor training state for an ft copy (the tensors are copied byte for byte)."""
    return {
        "scheduler": scheduler.state_dict(),
        "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups],
        "step": state.step,
        "scale": state.scale,
        "scale_updates": state.scale_updates,
        "clip_cumulative": state.clip_cumulative,
        "data_state": data_iterator.get_state(),
    }


def pin_copy_rail(cfg):
    """Before torch.distributed starts: the copies of this rank go through the NIC closest to its GPU."""
    pin_ucx_rail(get_local_rank(), cfg.ft.ucx_net_devices)


def ignore_requeue_signal():
    """The sbatch script owns the requeue: xLLM's SIGUSR1 handler (rank 0 requeues and exits) must not run."""
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def exit_now(code: int):
    """Exits with this code at once, the logs flushed: an interpreter shutdown would tear down the UCC groups, and a
    UCC thread still waiting on a peer can crash the process (SIGSEGV) and lose the code."""
    for handler in logging.getLogger().handlers:
        handler.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


class FtTrainer:
    def __init__(self, cfg, model, optimizer):
        ignore_requeue_signal()  # already done at startup by train.py; also for a trainer built another way
        # sizing gate: host memory now, GPU memory after the first steps
        try:
            self.gpu_peak = startup_gate(model, optimizer, str(job_slot_dir(cfg.ft.slot_dir)), cfg.dcp_for_optimizer)
        except SizingRefused as e:  # every rank takes this decision: the agents end the job, no retry
            logger.error(str(e))
            sys.exit(SIZING_EXIT)
        if memory_restart(cfg):
            # the copies a memory restart restores from passed the GPU check in an earlier generation of this run,
            # with this model on these GPUs: copy from the first step (the check of the first steps still runs)
            self.gpu_peak.allowed = True
        self.send_window = cfg.ft.send_window
        nic = rail_nic(get_local_rank(), cfg.ft.ucx_net_devices)
        # a send through the GPU's NCCL rail competes with NCCL: pace it; through a NIC NCCL does not use, it goes
        # as fast as it can (measured: no cost to the training)
        send_fraction = cfg.ft.copy_send_fraction if is_rail(get_local_rank(), nic) else 0.0
        # UCC on this node alone is tested by the first local rank of each NIC (the test starts two processes), once
        # per node and job: a restart on a node whose test passed skips it (about 10 s); a new node has no marker
        local = get_local_rank()
        first = local == min(i for i in range(gpus_per_node()) if rail_nic(i, cfg.ft.ucx_net_devices) == nic)
        passed = job_slot_dir(cfg.ft.slot_dir) / f"ucc_ok_{nic}_{run_epoch()[1]}"  # [1]: this requeue of the job
        try:
            self.replica = Replica(model, optimizer, cfg.ft.slot_dir, cfg.ft.k, cfg.ft.mtbf_sys, gpus_per_node(),
                                   self.gpu_peak, send_fraction, first and not passed.exists())
        except CopyTransportError as e:  # every rank raises it: the node at fault is replaced, like one with a bad GPU
            logger.error(str(e))
            if e.faulty_nodes:
                mine = int(os.environ["RANK"]) // gpus_per_node() in e.faulty_nodes
                exit_now(NODE_FAULT_EXIT if mine else PEER_FAULT_EXIT)
            exit_now(SIZING_EXIT)  # no node to blame (no UCC in this torch, every node): no retry or swap fixes it
        if first:
            passed.parent.mkdir(parents=True, exist_ok=True)
            passed.touch()
        self.progress = Progress.for_trainer()  # None when ft runs without the agent

    def restore(self, cfg) -> Dict[str, Any]:
        """The training state of a memory or agent-dump restart; exits with the code the agent acts on if none."""
        if memory_restart(cfg):
            restored = restore(self.replica)
            if restored is None:
                sys.exit(NO_COMMON_STEP_EXIT)  # the agent restarts this generation from disk
            return restored
        try:
            return restore_from_dump(self.replica, Path(os.environ["FT_DUMP"]))
        except Exception as e:
            logger.error(f"ft: the agent dump {os.environ['FT_DUMP']} cannot be loaded: {e}")
            sys.exit(DUMP_LOAD_EXIT)  # the agent marks it bad and uses the next candidate

    def step_start(self, step: int):
        self.gpu_peak.record(step)
        if self.progress is not None:
            self.progress.pause(False)  # the save or eval of the previous step is over
        self.replica.hold_send(False)
        if self.send_window:
            self.replica.send_window(False)

    def cache_data_refills(self, data_iterator, data_parallel_rank: int):
        """The data loader's refills are kept in this node's memory: a restart reuses them instead of recomputing
        them (minutes at a large buffer_size). One directory per data stream; the ranks reading it share its files."""
        root = job_slot_dir(self.replica.slot_dir) / "data" / f"dp{data_parallel_rank}"
        data_iterator.assembler.refill_cache = RefillCache(root)

    def after_backward(self):
        """ft.send_window: the neighbour send may run until the next step starts."""
        if self.send_window:
            self.replica.send_window(True)

    def before_optimizer_step(self):
        """The optimizer step waits for the in-memory copy still reading the parameters and optimizer state."""
        self.replica.wait_copy()

    def step_end(self, optimizer, scheduler, state, data_iterator):
        """After the optimizer and scheduler steps: the in-memory copy every k steps, progress for the agent."""
        self.replica.maybe_copy(state.step, lambda: training_state(optimizer, scheduler, state, data_iterator))
        if self.progress is not None:
            self.progress.step(state.step)

    def pause(self, paused: bool):
        """A long save, eval or the shutdown is not a hang. The neighbour send waits meanwhile: a save writes through
        the NIC it uses."""
        if self.progress is not None:
            self.progress.pause(paused)
        self.replica.hold_send(paused)

    def close(self, cfg):
        self.replica.close()
        if os.environ.get("LOCAL_RANK", "0") == "0":
            # bring this host's local logs and metrics back to the shared dump dir (one copy per host, by its local
            # rank 0); a shared-FS problem must not fail the run. One folder per run, so a requeue keeps the old ones.
            run = f"{os.environ.get('SLURM_JOB_ID', 'local')}.{os.environ.get('SLURM_RESTART_COUNT', '0')}"
            try:
                shutil.copytree(cfg.log_dir, Path(cfg.dump_dir) / "ft_logs" / socket.gethostname() / run,
                                dirs_exist_ok=True)
            except OSError as e:
                logger.warning(f"ft: could not copy the local logs back ({e}); they stay in {cfg.log_dir}")
