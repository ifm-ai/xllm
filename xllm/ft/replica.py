"""
In-memory copies of the training state for in-allocation recovery (ft).

Every k steps each rank copies its local training state byte for byte into a RAM-backed slot on its own node: the
persistent buffers at once (some change during the next backward, e.g. the MoE router bias), the parameters and
optimizer state straight from the live tensors on a side CUDA stream, queued in pieces by a background thread.
Those only change in the optimizer step, so
the copy overlaps the next forward and backward, and the next optimizer step waits for it. The slot files are
mapped and registered with CUDA once, so no staging buffer exists on the GPU or the host. A background thread then
sends the slot host to host (UCC, RDMA) to the rank G places ahead (the same GPU on the next node), which
receives it straight into the slot it holds for this rank. Each kind of copy alternates between two slots, A and
B, overwriting the older one. A slot's metadata file is removed before the slot is overwritten and written last,
so a copy cut off halfway never hides the previous one. When any rank is still sending the previous copy, all
ranks skip this one.
"""

import collections
import datetime
import logging
import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from timeit import default_timer as timer
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist

from xllm.ft.sender import Sender
from xllm.ft.sizing import GpuPeakRecorder

logger = logging.getLogger()

PROBE_TRIES = 3  # failed probe copies (auto k) before copies are turned off
COPY_PIECE_BYTES = 16 * 2**20  # the D2H of a copy is queued one piece of this size at a time (see _queue_d2h)
COPY_SEND_MIN_RATE = 0.25e9  # B/s: a paced send never goes slower than this
HOST_GROUP_WARMUP_S = 120.0  # UCC that does not move 8 bytes in this time is broken


def run_epoch() -> Tuple[str, str]:
    """
    Identifies one run of the job: slots of another epoch (an earlier run before a requeue) are never used.
    Under the agent FT_EPOCH carries the main job's id and restart count, also into refill-spare jobs.
    """
    if os.environ.get("FT_EPOCH"):
        job, restart = os.environ["FT_EPOCH"].split(":")
        return job, restart
    return os.environ.get("SLURM_JOB_ID", "local"), os.environ.get("SLURM_RESTART_COUNT", "0")


def job_slot_dir(slot_dir: str) -> Path:
    """This job's slots, in their own subdirectory: other jobs' files in slot_dir are never taken for ours."""
    job, _ = run_epoch()
    return Path(slot_dir) / f"job_{job}"


def slot_path(slot_dir: str, kind: str, rank: int, slot: int) -> Path:
    """kind is "own" (this rank's state) or "peer" (the state held for another rank); rank is the state's owner."""
    return job_slot_dir(slot_dir) / f"ft_{kind}_r{rank:06d}_s{slot}"


def meta_path(path: Path) -> Path:
    return path.with_suffix(".meta")


LEASE_MAX_S = 600.0  # a lease older than this was left by a dumper that died: ignored


def lease_path(path: Path) -> Path:
    """Set by the agent's dumper while it reads a slot: the trainer does not overwrite a leased slot."""
    return path.with_suffix(".lease")


def leased(path: Path) -> bool:
    lease = lease_path(path)
    try:
        return time.time() - lease.stat().st_mtime < LEASE_MAX_S
    except FileNotFoundError:
        return False


def local_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def state_parts(model: torch.nn.Module,
                optimizer: torch.optim.Optimizer) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """The local tensors that make up a rank's training state, in a fixed order: the parameters, each followed by
    its optimizer state (both change only in the optimizer step), then the persistent buffers."""
    params = []
    for p in model.parameters():
        params.append(local_tensor(p))
        state = optimizer.state.get(p, {})
        params += [local_tensor(state[k]) for k in sorted(state) if isinstance(state[k], torch.Tensor)]
    buffers = []
    for module in model.modules():
        for name, buf in module.named_buffers(recurse=False):
            if buf is not None and name not in module._non_persistent_buffers_set:
                buffers.append(local_tensor(buf))
    return params, buffers


def state_tensors(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> List[torch.Tensor]:
    params, buffers = state_parts(model, optimizer)
    return params + buffers


def copy_to_host(tensors: List[torch.Tensor], out: torch.Tensor, off: int = 0) -> int:
    """
    Copies the tensors' bytes one after the other into the host buffer out, from offset off; returns the end offset.
    CPU tensors (e.g. AdamW's per-parameter step) are copied at once; CUDA tensors are queued on the current stream,
    asynchronously when out is pinned or registered, a non-contiguous one through a contiguous copy on its device.
    """
    for t in tensors:
        t = t.detach()
        n = nbytes(t)
        if not t.is_contiguous():
            t = t.contiguous()
        out[off:off + n].copy_(t.reshape(-1).view(torch.uint8), non_blocking=t.is_cuda)
        off += n
    return off


class CopyCost:
    """
    Training time a copy costs, for the auto k: not only the time it holds the loop, but also what the device-to-host
    copy and the neighbour send take from the steps they overlap (PCIe, the NIC NCCL uses). A copy's cost is the sum,
    over the steps from its start to the end of its send, of the step time minus the median step time without a copy
    in flight; the cost used is the median over the last copies (one stretched by an eval or a save does not count).
    """

    MIN_BASE = 3  # step times without a copy needed for a cost

    def __init__(self, keep: int = 5, base_keep: int = 20):
        self.copies: collections.deque = collections.deque(maxlen=keep)  # step times of each finished copy
        self.base: collections.deque = collections.deque(maxlen=base_keep)  # step times without a copy in flight
        self.overlap: List[float] = []  # step times of the copy in flight
        self.last: Optional[float] = None

    def step(self, now: float, in_flight: bool, finished: bool):
        """Call once per step. in_flight: a copy was in flight during the step that just ended; finished: it is
        over now."""
        if self.last is not None:
            dt = now - self.last
            (self.overlap if in_flight else self.base).append(dt)
            if in_flight and finished:
                self.copies.append(self.overlap)
                self.overlap = []
        self.last = now

    def cost(self) -> Optional[float]:
        t = self.step_time()
        if t is None or not self.copies:
            return None
        costs = sorted(max(0.0, sum(d - t for d in steps)) for steps in self.copies)
        return costs[len(costs) // 2]

    def step_time(self) -> Optional[float]:
        if len(self.base) < self.MIN_BASE:
            return None
        return sorted(self.base)[len(self.base) // 2]


def auto_k(cost_s: float, step_s: float, mtbf_s: float) -> int:
    """Young's interval in steps: sqrt(2 C MTBF) / t."""
    return max(1, int(math.sqrt(2 * cost_s * mtbf_s) / step_s))


def send_rate(nbytes: int, interval_s: Optional[float], fraction: float,
              floor: float = COPY_SEND_MIN_RATE) -> Optional[float]:
    """
    Bytes per second that spread the neighbour copy of nbytes over `fraction` of the measured interval between
    two copies, at least `floor`. None: unpaced, as fast as the network goes (fraction 0, or no interval yet).
    """
    if fraction <= 0 or interval_s is None or interval_s <= 0:
        return None
    return max(nbytes / (fraction * interval_s), floor)


def invalidate(path: Path):
    meta_path(path).unlink(missing_ok=True)  # the slot is invalid from here until publish()


def publish(path: Path, meta: bytes):
    """Marks a slot complete: its metadata is written last, atomically."""
    mp = meta_path(path)
    tmp = mp.with_suffix(".tmp")
    tmp.write_bytes(meta)
    os.replace(tmp, mp)


def reserve_slot(path: Path, size: int) -> torch.Tensor:
    """The slot file mapped in memory (writes go to the file), created with its space reserved if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != size:
        invalidate(path)
        with open(path, "wb") as f:
            # reserve the space: on tmpfs a truncate does not, and a full /dev/shm would then kill the trainer with
            # SIGBUS in a later copy instead of failing here
            os.posix_fallocate(f.fileno(), 0, size)
    return torch.from_file(str(path), shared=True, size=size, dtype=torch.uint8)


def register(t: torch.Tensor):
    """Pins host memory for asynchronous device-to-host copies (measured: about 0.25 s per GiB)."""
    err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel(), 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister failed with {err}")


class CopyTransportError(RuntimeError):
    """
    UCC did not start on every rank: no in-memory copies. faulty_nodes are the logical nodes found at fault (their
    copies cannot work there: replace them); empty when no node can be blamed (no UCC in this torch, or a fault the
    check cannot place), which no node swap fixes.
    """

    def __init__(self, message: str, faulty_nodes: Set[int] = frozenset()):
        super().__init__(message)
        self.faulty_nodes = sorted(faulty_nodes)


def faulty_nodes(checks: List[List[int]], gpus_per_node: int) -> Optional[Set[int]]:
    """
    The nodes at fault from each rank's UCC check, [local error, received from the previous node, received from the
    next node]: a rank that could not start UCC, or received from neither neighbour, puts its node at fault (its
    neighbours each miss one direction only). None when ranks failed but no node can be blamed: with two nodes the
    previous and the next are the same node, a broken link between two working nodes fails one direction on each
    side, and every node at fault is a cause no swap fixes (e.g. no UCC in this torch).
    """
    nodes = len(checks) // gpus_per_node
    failed, bad = False, set()
    for rank, (error, from_prev, from_next) in enumerate(checks):
        if error or not (from_prev and from_next):
            failed = True
        if error or (nodes > 2 and not from_prev and not from_next):
            bad.add(rank // gpus_per_node)
    if not failed:
        return set()
    return bad if bad and len(bad) < nodes else None


UCC_PAIR_CHILD = (
    "import datetime, sys, torch, torch.distributed as d; r = int(sys.argv[1]); "
    "s = d.TCPStore('127.0.0.1', int(sys.argv[2]), 2, False, timeout=datetime.timedelta(seconds=60)); "
    "d.init_process_group('ucc', rank=r, world_size=2, store=s); "
    "w = [d.isend(torch.zeros(1, dtype=torch.int64), 1 - r), d.irecv(torch.zeros(1, dtype=torch.int64), 1 - r)]; "
    "[x.wait() for x in w]; d.destroy_process_group()"
)


def ucc_alone(timeout: float) -> str:
    """
    UCC on this node alone, with this rank's UCX settings (its NIC, UCX_NET_DEVICES): two child processes exchange
    8 bytes over UCC, through the NIC (shared memory excluded unless UCX_TLS is set). '' when it works, else why not.
    A node whose UCX cannot start fails here without its peers. In children, because torch shares one UCC context
    among a process's UCC groups, created with the first one, and a crash there (measured: SIGSEGV for a NIC that is
    missing) cannot take this rank down. A one-rank group does not do: UCC then needs no network and passes.
    The store is served here, on a port it holds from the start: a port found free and bound again by a child could
    be taken in between by another process's outgoing connection (measured at 16 nodes: the child serving it died,
    the other one hung, and a healthy node was blamed). A child that fails ends the test at once.
    """
    store = dist.TCPStore("127.0.0.1", 0, 2, True, timeout=datetime.timedelta(seconds=timeout), wait_for_workers=False)
    env = dict(os.environ)
    env.setdefault("UCX_TLS", "^sm")
    errs = [tempfile.TemporaryFile("w+") for _ in (0, 1)]  # files, not pipes: a full pipe would block the child
    procs = [subprocess.Popen([sys.executable, "-c", UCC_PAIR_CHILD, str(r), str(store.port)], env=env,
                              stdout=subprocess.DEVNULL, stderr=errs[r], text=True) for r in (0, 1)]
    try:
        deadline = timer() + timeout
        codes = [p.poll() for p in procs]
        while timer() < deadline and not any(codes) and None in codes:
            time.sleep(0.1)
            codes = [p.poll() for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        del store
    if codes == [0, 0]:
        return ""
    if not any(codes):
        return f"UCC on this node alone did not finish in {timeout:.0f} s"
    lines = []
    for f in errs:
        f.seek(0)
        lines += [line for line in f.read().splitlines() if line.strip()]
        f.close()
    return f"UCC on this node alone failed (exit codes {codes}): {lines[-1] if lines else ''}"


def host_group(peer_of: int, peer_src: int, gpus_per_node: int, self_test: bool = True):
    """
    The neighbour copies, over host memory: UCC, RDMA through the rank's NIC (see xllm/ft/rail.py), without the GPU,
    from a helper process (xllm/ft/sender.py); returns this rank's Sender. Collective over all ranks: when UCC does
    not work on some rank, every rank raises CopyTransportError, with the nodes at fault (no slower transport is
    substituted).
    """
    found = {"error": 1, "from_prev": 0, "from_next": 0, "group": None, "why": "this torch has no UCC"}

    def check():  # in a thread: a UCC that blocks inside setup (a peer that never joins) must not hang this rank
        found["group"] = sender = Sender(dist.get_rank(), dist.get_world_size(), peer_of, peer_src, "ft_sender")
        # UCC connects lazily: the helper exchanges 8 bytes with both neighbours now, so a broken transport shows
        # here, and where (both directions fail only on the node at fault)
        got = sender.request({"cmd": "check", "timeout": HOST_GROUP_WARMUP_S})
        found.update(error=0, from_prev=got["from_prev"], from_next=got["from_next"])

    def in_thread(fn, timeout: float) -> str:
        """Runs fn with a deadline: '' when it worked, else why not."""
        out = [f"did not finish in {timeout:.0f} s"]

        def run():
            try:
                fn()
                out[0] = ""
            except Exception as e:
                out[0] = repr(e)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout)
        return out[0]

    if dist.is_ucc_available():
        # first UCC on each rank alone, agreed over NCCL: a cross-node UCC setup with a peer whose UCC fails
        # crashed the healthy ranks (SIGSEGV in ProcessGroupUCC::initComm when the peer's store connection reset)
        found["why"] = ucc_alone(HOST_GROUP_WARMUP_S) if self_test else ""  # one rank per NIC and node tests it
        found["error"] = int(bool(found["why"]))
        local = torch.tensor([found["error"]], device="cuda", dtype=torch.int32)
        every = torch.empty(dist.get_world_size(), device="cuda", dtype=torch.int32)
        dist.all_gather_into_tensor(every, local)
        if not every.any().item():
            found["why"] = in_thread(check, HOST_GROUP_WARMUP_S + 30)
            if found["why"]:
                found.update(error=0, from_prev=0, from_next=0)
        elif not found["error"]:  # UCC works alone here: not at fault, the cross-node check is skipped
            found.update(from_prev=1, from_next=1)
    error, from_prev, from_next, group, why = (found[k] for k in ("error", "from_prev", "from_next", "group", "why"))
    if not why and not (from_prev and from_next):
        why = (f"8 bytes from the {'previous' if not from_prev else 'next'} node"
               f"{' and the next' if not from_prev and not from_next else ''} did not arrive in "
               f"{HOST_GROUP_WARMUP_S:.0f} s")
    if why:
        logger.error(f"ft: UCC does not work for the in-memory copies of this rank: {why}")
    mine = torch.tensor([error, from_prev, from_next], device="cuda", dtype=torch.int32)
    every = torch.empty(3 * dist.get_world_size(), device="cuda", dtype=torch.int32)
    dist.all_gather_into_tensor(every, mine)
    bad = faulty_nodes(every.view(-1, 3).tolist(), gpus_per_node)
    if bad == set():
        logger.info("ft: neighbour copies over UCC, from a helper process")
        return group
    if group is not None:
        group.close()
    if bad is None:
        raise CopyTransportError("ft: UCC does not work for the in-memory copies and no node can be blamed (see the "
                                 "trainers' log)")
    raise CopyTransportError(f"ft: UCC does not work for the in-memory copies on logical node(s) {sorted(bad)}", bad)


class Replica:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        slot_dir: str,
        k: int,
        mtbf_sys: float,
        gpus_per_node: int,
        gpu_peak: GpuPeakRecorder,
        send_fraction: float = 0.0,
        ucc_self_test: bool = True,
    ):
        self.model, self.optimizer = model, optimizer
        self.send_fraction = send_fraction  # pace of the neighbour copy, see send_rate()
        self.last_copy: Optional[Tuple[float, int]] = None  # time and step of the last copy taken
        self.slot_dir = slot_dir
        self.k, self.mtbf_sys, self.gpu_peak = k, mtbf_sys, gpu_peak
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        sizes = torch.tensor([gpus_per_node, -gpus_per_node], device="cuda")
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        if sizes[0].item() != -sizes[1].item():
            raise RuntimeError(f"ft: ranks disagree on the GPUs per node ({-sizes[1].item()}..{sizes[0].item()})")
        multi_node = self.world > gpus_per_node
        self.gpus_per_node = gpus_per_node
        self.peer_of = (self.rank + gpus_per_node) % self.world if multi_node else None
        self.peer_src = (self.rank - gpus_per_node) % self.world if multi_node else None
        self.sender: Optional[Sender] = None  # the neighbour copies, over host memory, from a helper process
        if multi_node:
            self.sender = host_group(self.peer_of, self.peer_src, gpus_per_node, ucc_self_test)
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.Stream()
        # the slot each kind of copy wrote last (the next copy overwrites the other one)
        self.own_newest = newest_slot(lambda s: slot_path(slot_dir, "own", self.rank, s), self.rank)
        self.peer_newest = None
        if multi_node:
            self.peer_newest = newest_slot(lambda s: slot_path(slot_dir, "peer", self.peer_src, s), self.peer_src)
        self.nbytes = 0
        self.own: List[torch.Tensor] = []  # the mapped slot files, own ones registered with CUDA
        self.peer: List[torch.Tensor] = []
        self.registered: List[torch.Tensor] = []
        self.setup: Optional[threading.Thread] = None
        self.ready = self.setup_failed = False
        self.busy = False  # a device-to-host copy is in progress
        # the neighbour send runs on its own: the own copies go on every k steps meanwhile (into the other slot); a copy
        # is sent only when no rank is still sending, agreed with the copy
        self.sending = False
        self.sending_slot: Optional[int] = None  # the own slot being sent: no copy overwrites it meanwhile
        self.paused = False  # a save, an eval or the shutdown holds the send
        self.window_closed = False  # forward and backward hold the send when ft.send_window is on
        self.threads: List[threading.Thread] = []
        self.agreed: Optional[List[float]] = None  # the copy flags all ranks agreed on before this step's optimizer step
        self.may_send = threading.Event()  # cleared while the training loop saves or evaluates: the send waits
        self.may_send.set()
        self.pending: Optional[Tuple[threading.Event, Dict[str, Any]]] = None  # the next optimizer step waits for it
        self.force_copy = False  # set by a memory restore: copy at the first allowed step
        self.thread: Optional[threading.Thread] = None
        self.timings: List[Dict[str, Any]] = []  # one per copy: step, host_s, queue_wait_s, stall_s, d2h_s, send_s
        self.auto = k == 0  # auto k: self.k is 0 until the first copy's cost is known, then follows the measured cost
        self.cost = CopyCost()
        self.in_flight = False  # a copy was in flight at the end of the last call of maybe_copy
        self.probe: Optional[int] = None  # auto k: the step of the first copy, until its cost is known
        self.probe_failures = 0

    # ------------------------------------------------------------------ slots
    def _start_setup(self):
        """Maps the slot files and registers the own ones in the background (seconds per GiB); copies wait for it."""
        self.nbytes = sum(nbytes(t) for t in state_tensors(self.model, self.optimizer))
        self.setup = threading.Thread(target=self._setup, daemon=True)
        self.setup.start()

    def _setup(self):
        t0 = timer()
        try:
            torch.cuda.set_device(self.device)
            recv_nbytes = 0
            if self.peer_of is not None:
                # shards can differ in size between ranks: learn the size of the state this rank will hold
                recv_nbytes = self.sender.request({"cmd": "sizes", "nbytes": self.nbytes})["recv_nbytes"]
            for s in (0, 1):
                t = reserve_slot(slot_path(self.slot_dir, "own", self.rank, s), self.nbytes)
                register(t)
                self.registered.append(t)
                self.own.append(t)
            if self.peer_of is not None:
                self.peer = [reserve_slot(slot_path(self.slot_dir, "peer", self.peer_src, s), recv_nbytes)
                             for s in (0, 1)]
            self.ready = True
            if self.rank == 0:
                logger.info(f"ft: copy slots of {self.nbytes / 2**30:.2f} GiB set up in {timer() - t0:.1f} s")
        except Exception as e:  # e.g. /dev/shm full: the sizing gate should have refused ft
            self.setup_failed = True
            logger.error(f"ft: the copy slots could not be set up, in-memory copies stay off: {e!r}")

    # ------------------------------------------------------------------ copies
    def maybe_copy(self, step: int, training_state: Callable[[], Dict[str, Any]]):
        """Call after the optimizer and scheduler steps. Collective over all ranks."""
        busy = self.busy  # read once: the send thread clears it
        self.cost.step(timer(), self.in_flight, not busy)
        agreed, self.agreed = self.agreed, None  # by wait_copy, for this step only
        try:
            self._maybe_copy(step, training_state, agreed)
        finally:
            self.in_flight = self.busy or self.pending is not None

    def _maybe_copy(self, step: int, training_state: Callable[[], Dict[str, Any]], agreed: Optional[List[float]] = None):
        if self.setup is None:
            self._start_setup()
        if not self.gpu_peak.copies_allowed or self.k < 0:
            return
        forced = self.force_copy  # pending until the copy starts: the GPU gate, a busy or leased slot only defer it
        if not forced:
            if self.auto and self.k == 0:
                if self.probe is not None:  # the first copy was taken: wait for its cost, then copy every k steps
                    self._set_auto_k()
                    return
            elif self.auto and step - self.last_copy[1] < self.k:
                return
            elif not self.auto and step % self.k != 0:
                return
        busy, unready, dumping, cost, t, sending = agreed if agreed is not None else self._agree()
        slot, unavailable = self._free_slot()
        if self.auto and self.k > 0 and cost >= 0 and t > 0:
            self._update_k(cost, t)
        if busy or unready or dumping:
            why = ("the previous copy is still being copied to the host" if busy else "the slots are not set up" if unready
                   else "both own slots are leased by the agent's dumps")
            # with a copy after every step, one that takes longer than a step skips the next: expected, not a warning
            (logger.info if busy and self.k == 1 else logger.warning)(f"ft: copy at step {step} skipped, {why}")
            return
        self.force_copy = False
        if self.auto and self.k == 0:
            self.probe = step  # this copy (also a forced one) gives the first cost
        # a slot leased since the agreement: no own copy this time, but the neighbour exchange, agreed, still runs
        self._start_copy(step, training_state(), None if unavailable else slot,
                         send=self.peer_of is not None and not sending)

    def _free_slot(self) -> Tuple[int, bool]:
        """The own slot to copy into, and whether none is free (a dump reads them, a dead dumper left a lease, or one
        is leased while the other is being sent)."""
        slot = 0 if self.own_newest is None else 1 - self.own_newest
        if leased(slot_path(self.slot_dir, "own", self.rank, slot)) or slot == self.sending_slot:
            # the agent is dumping the older copy (a dump can take longer than k steps): overwrite the newer one
            # meanwhile, so the copies, and the step a memory restore reaches, do not stall for the whole dump
            slot = 1 - slot
        return slot, leased(slot_path(self.slot_dir, "own", self.rank, slot)) or slot == self.sending_slot

    def _agree(self) -> List[float]:
        """
        Every rank must take the same branch: the copy, the send, and the auto k from the measured cost, are agreed
        here, with an all-reduce read on the host. wait_copy agrees right before the optimizer step, when the GPU has
        nothing else queued (train.py reads the gradient norm just before). Agreeing after the optimizer step made
        every host wait there for the slowest rank's optimizer step, and only then do its logging, instead of doing it
        meanwhile (measured at 16 nodes, k 1: 0.3 s per step, 2.4 %).
        """
        unavailable = self._free_slot()[1]
        cost, t = self.cost.cost(), self.cost.step_time()
        flags = torch.tensor([float(self.busy), float(not self.ready), float(unavailable), -1.0 if cost is None else cost,
                              -1.0 if t is None else t, float(self.sending)], device="cuda", dtype=torch.float64)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        return flags.tolist()

    def _set_auto_k(self) -> bool:
        """Auto k, after the first copy: once every rank knows its cost, k* = sqrt(2 C MTBF) / t. False while some
        rank does not (one all-reduce per step until then). A first copy that failed on some rank is taken again, at
        most PROBE_TRIES times; then copies are off for the run."""
        cost, t = self.cost.cost(), self.cost.step_time()
        copy = next((c for c in reversed(self.timings) if c["step"] == self.probe), None)
        failed = copy is not None and not self.busy and not copy.get("published")
        known = torch.tensor([float(cost is None or t is None), cost or 0.0, t or 0.0, float(failed)], device="cuda",
                             dtype=torch.float64)
        dist.all_reduce(known, op=dist.ReduceOp.MAX)
        missing, cost, t, failed = known.tolist()
        if failed:
            self.probe_failures += 1
            self.probe = None
            if self.probe_failures >= PROBE_TRIES:
                self.k = -1
                logger.error(f"ft: {PROBE_TRIES} copies failed in a row; in-memory copies are off for this run")
            return False
        if missing:
            return False
        self._update_k(cost, t)
        self.probe = None
        return True

    def _update_k(self, cost: float, t: float):
        k = auto_k(cost, t, self.mtbf_sys)
        if k != self.k:
            logger.info(f"ft: a copy costs the training {cost:.3f} s, step {t:.3f} s, MTBF {self.mtbf_sys:.0f} s -> "
                        f"copy every {k} steps")
        self.k = k

    def _hold(self, copy: Dict[str, Any]) -> Optional[float]:
        """Seconds the copy held the training loop: issuing it, plus the wait at the next optimizer step, on the host
        and on the GPU (known once that step ran on the GPU: call where the stream is drained)."""
        if copy["stall_s"] is None and copy.get("stall") is not None:
            start, end = copy.pop("stall")
            end.synchronize()
            copy["stall_s"] = start.elapsed_time(end) / 1e3
        return None if copy["stall_s"] is None else copy["host_s"] + copy["queue_wait_s"] + copy["stall_s"]

    def _start_copy(self, step: int, training_state: Dict[str, Any], slot: Optional[int], send: bool = True):
        """slot None: no own copy (none is free); the thread only takes part in the neighbour exchange."""
        t0 = timer()
        if self.timings and self.rank == 0 and self._hold(self.timings[-1]) is not None:
            last = self.timings[-1]
            logger.info(f"ft: copy of step {last['step']} held the training loop {self._hold(last):.3f} s "
                        f"({last['queue_wait_s'] + last['stall_s']:.3f} s at the optimizer step)")
        params, buffers = state_parts(self.model, self.optimizer)
        assert sum(nbytes(t) for t in params + buffers) == self.nbytes, "the training state changed size"
        meta = pickle.dumps({"step": step, "epoch": run_epoch(), "rank": self.rank, "nbytes": self.nbytes,
                             "training_state": training_state})
        out = None if slot is None else self.own[slot]
        if out is not None:
            invalidate(slot_path(self.slot_dir, "own", self.rank, slot))
            # the buffers now (they come last): some change during the next backward. Queued on the training stream,
            # ahead of that backward, and not waited for here: waiting would also wait for the optimizer step on the
            # GPU. The side stream waits for them below, so the copy's last event covers them.
            copy_to_host(buffers, out, sum(nbytes(t) for t in params))
            # parameters and optimizer state change only in the optimizer step: copy them while the next step runs
            ready = torch.cuda.Event()
            ready.record()
            self.stream.wait_event(ready)
        record = {"step": step, "host_s": timer() - t0, "queue_wait_s": 0.0, "stall_s": None, "d2h_s": None,
                  "send_s": None, "done": None, "send": send}
        self.timings.append(record)
        # the neighbour copy is paced over a share of the time to the next copy, so it does not compete in a burst
        # with the training traffic (the median step time without a copy: an eval or a save does not slow it down)
        t = self.cost.step_time()
        interval = t * self.k if t is not None and self.k > 0 else None
        self.last_copy = (t0, step)
        record["send_rate"] = send_rate(self.nbytes, interval, self.send_fraction)
        queued = threading.Event()
        self.pending = (queued, record)
        self.busy = True
        if send:
            self.sending, self.sending_slot = True, slot  # slot None: nothing of this rank's is read meanwhile
        self.threads = [t for t in self.threads if t.is_alive()]
        self.thread = threading.Thread(target=self._copy, args=(slot, meta, params, out, queued, t0, record),
                                       daemon=True)
        self.threads.append(self.thread)
        self.thread.start()

    def _queue_d2h(self, tensors: List[torch.Tensor], out: torch.Tensor) -> torch.cuda.Event:
        """
        Queues the device-to-host copy of the tensors into out on the side stream, one piece of about
        COPY_PIECE_BYTES at a time. While the side stream has device-to-host copies queued, a small one of the
        training loop on another stream (loss.item(), the MoE split sizes) does not get through (measured: item()
        waited for all of a 4 GiB copy queued in 32 pieces, 68 ms, even with one piece always queued ahead); with
        a gap between pieces it waits for the piece in flight. At 16 nodes (10.9 GB per GPU, a copy after every step)
        those waits added up to 0.2 s per step with 128 MiB pieces (the MoE split sizes, the logged losses), and
        vanished with 16 MiB pieces; the copy then takes ~4.7 s instead of ~2.2 s, still well within a step.
        Returns the event of the last piece. CPU tensors (e.g. AdamW's step) are copied on the host.
        """
        off, since_event = 0, 0
        with torch.cuda.stream(self.stream):
            for t in tensors:
                t, n = t.detach(), nbytes(t)
                if not t.is_cuda:
                    out[off:off + n].copy_(t.reshape(-1).view(torch.uint8))
                    off += n
                    continue
                flat = (t if t.is_contiguous() else t.contiguous()).reshape(-1).view(torch.uint8)
                for a in range(0, n, COPY_PIECE_BYTES):
                    b = min(n, a + COPY_PIECE_BYTES)
                    out[off + a:off + b].copy_(flat[a:b], non_blocking=True)
                    since_event += b - a
                    if since_event >= COPY_PIECE_BYTES:
                        piece = torch.cuda.Event()
                        piece.record()
                        while not piece.query():  # not synchronize(): it would hold the GIL
                            time.sleep(0.0002)
                        since_event = 0
                off += n
            done = torch.cuda.Event()
            done.record()
        return done

    def wait_copy(self):
        """Call right before the optimizer step: it must not change the tensors while they are being copied. The host
        only waits if the copy is not fully queued yet (it is slower than forward and backward); the stream then
        waits on the GPU for the rest. Both waits are timed for the auto k. Then the ranks agree on the copy after this
        optimizer step (see _agree)."""
        self._wait_copy()
        if self.gpu_peak.copies_allowed and self.k >= 0:
            self.agreed = self._agree()

    def _wait_copy(self):
        if self.pending is None:
            return
        queued, record = self.pending
        t0 = timer()
        queued.wait()
        record["queue_wait_s"] = timer() - t0
        if record["done"] is not None:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            torch.cuda.current_stream().wait_event(record["done"])
            end.record()
            record["stall"] = (start, end)
        else:
            record["stall_s"] = 0.0
        self.pending = None

    def _copy(self, slot: Optional[int], meta: bytes, params: List[torch.Tensor], out: Optional[torch.Tensor],
              queued: threading.Event, t0: float, record: Dict[str, Any]):
        copied = None
        try:
            torch.cuda.set_device(self.device)
            if out is not None:
                record["done"] = self._queue_d2h(params, out)
            record["queue_s"] = timer() - t0
        except Exception as e:
            logger.error(f"ft: own copy of step {record['step']} could not be queued: {e!r}")
        finally:
            queued.set()
        try:
            done = record["done"]
            if done is not None:
                while not done.query():  # not done.synchronize(): it holds the GIL until the copy is done
                    time.sleep(0.002)
                record["d2h_s"] = timer() - t0
                copied = meta
                publish(slot_path(self.slot_dir, "own", self.rank, slot), meta)
                self.own_newest = slot
                record["published"] = True
        except Exception as e:  # e.g. /dev/shm full: this copy is lost (its meta was removed first), the next one retries
            logger.error(f"ft: own copy of step {record['step']} failed: {e!r}")
        finally:
            self.busy = False  # the next copy may start; this one's send (if any) goes on
        if not record["send"]:
            return
        try:
            if self.peer_of is not None:
                t1 = timer()
                self._exchange(slot, copied, record["send_rate"])
                record["send_s"] = timer() - t1
            if self.rank == 0 and copied is not None:
                pace = "" if record["send_rate"] is None else f" (paced to {record['send_rate'] / 1e9:.1f} GB/s)"
                logger.info(f"ft: copy of step {record['step']}: device to host in {record['d2h_s']:.2f} s, "
                            f"sent in {record['send_s'] or 0:.2f} s{pace}")
        except Exception as e:
            logger.error(f"ft: neighbour copy of step {record['step']} failed: {e!r}")
        finally:
            self.sending_slot = None
            self.sending = False

    def _exchange(self, slot: Optional[int], meta: Optional[bytes], rate: Optional[float] = None):
        """The helper sends this rank's copy to peer_of (meta None: its device-to-host copy failed, send nothing), at
        `rate` bytes/s if given, and receives peer_src's into the peer slot it holds for that rank."""
        pslot = 0 if self.peer_newest is None else 1 - self.peer_newest
        got = self.sender.request({
            "cmd": "exchange", "nbytes": self.nbytes, "rate": rate,
            "own": None if meta is None else str(slot_path(self.slot_dir, "own", self.rank, slot)),
            "peer": str(slot_path(self.slot_dir, "peer", self.peer_src, pslot)), "peer_nbytes": self.peer[pslot].numel()})
        if got["received"]:
            self.peer_newest = pslot

    def hold_send(self, hold: bool):
        """Holds the neighbour send between chunks (a checkpoint save or an eval runs), or lets it go on."""
        self.paused = hold
        self._apply_hold()

    def send_window(self, open_: bool):
        """ft.send_window: the send runs only from the end of a backward to the next step's start (MoE all-to-alls and
        FSDP traffic fill forward and backward; a send overlapping them slows them)."""
        self.window_closed = not open_
        self._apply_hold()

    def _apply_hold(self):
        hold = self.paused or self.window_closed
        self.may_send.clear() if hold else self.may_send.set()
        if self.sender is not None:
            self.sender.hold(hold)

    def close(self):
        # release the hold of a save or of the shutdown in the helper too: a send held there never ends, and the join
        # below would wait for it forever (nor does the send window hold it any more)
        self.paused = self.window_closed = False
        self._apply_hold()
        for thread in [self.setup] + self.threads:
            if thread is not None:
                thread.join()
        if self.sender is not None:
            self.sender.close()
        for t in self.registered:
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
        self.registered, self.own, self.peer = [], [], []


def read_meta(path: Path) -> Optional[Dict[str, Any]]:
    mp = meta_path(path)
    if not mp.exists():
        return None
    return pickle.loads(mp.read_bytes())


NO_COMMON_STEP_EXIT = 76  # a memory restore found no step that every rank holds: the agent restarts from disk
NODE_FAULT_EXIT = 79  # UCC does not work for the copies on this rank's node: its agent has the node replaced
PEER_FAULT_EXIT = 80  # ... on another node: this rank's agent leaves the restart to that node's agent


def replaced_nodes() -> List[int]:
    """Logical nodes whose state was lost this generation (set by the agent; their ranks restore from the holder)."""
    return [int(n) for n in os.environ.get("FT_REPLACED", "").split(",") if n]


def valid_steps(path_of_slot: Callable[[int], Path], rank: int) -> Dict[int, int]:
    """step -> slot index, for the slots whose metadata is complete and belongs to this run and this rank."""
    out = {}
    for slot in (0, 1):
        meta = read_meta(path_of_slot(slot))
        if meta is not None and meta["epoch"] == run_epoch() and meta["rank"] == rank:
            out[meta["step"]] = slot
    return out


def newest_slot(path_of_slot: Callable[[int], Path], rank: int) -> Optional[int]:
    steps = valid_steps(path_of_slot, rank)
    return steps[max(steps)] if steps else None


def drop_newer(path_of_slot: Callable[[int], Path], rank: int, step: int):
    for s, slot in valid_steps(path_of_slot, rank).items():
        if s > step:
            invalidate(path_of_slot(slot))


@torch.no_grad()
def init_optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """Creates the optimizer state with its real shapes, sharding and devices (it is overwritten right after).
    Only trainable parameters get a gradient, so the state set matches the one copied."""
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    optimizer.step()
    optimizer.zero_grad()


@torch.no_grad()
def unpack(tensors: List[torch.Tensor], buf: torch.Tensor):
    off = 0
    for t in tensors:
        n = t.numel() * t.element_size()
        src = buf[off:off + n].to(t.device)
        if t.is_contiguous():
            t.view(-1).view(torch.uint8).copy_(src)
        else:  # through a contiguous buffer, in the order copy_to_host() wrote it (src may be misaligned for t's dtype)
            tmp = torch.empty(t.shape, dtype=t.dtype, device=t.device)
            tmp.view(-1).view(torch.uint8).copy_(src)
            t.copy_(tmp)
        off += n
    assert off == buf.numel(), "the copy does not match the training state"


ANY_STEP = 2**62  # offered by a rank whose state comes from its holder: it takes whatever step the others agree on


def agree_step(candidates: Optional[Set[int]], reduce_min: Callable[[int], int]) -> int:
    """
    The newest step every rank holds, or -1. candidates: this rank's steps (None: any step). reduce_min: an
    all-reduce MIN over all ranks. A failed copy write can leave ranks with different steps, so a step counts only
    once every rank confirmed it holds it; else the ranks agree again below it. Collective.
    """
    bound = ANY_STEP + 1
    while True:
        mine = None if candidates is None else [s for s in candidates if s < bound]
        step = reduce_min(ANY_STEP if mine is None else max(mine, default=-1))
        if step < 0 or step == ANY_STEP:
            return -1
        if reduce_min(int(candidates is None or step in candidates)) == 1:
            return step
        bound = step


def restore(replica: Replica) -> Optional[Dict[str, Any]]:
    """
    After the process groups are rebuilt: agree on the newest step every rank holds, then load it into the
    model, optimizer and buffers. Returns this rank's non-tensor training state, or None when no common
    step exists (the caller exits with NO_COMMON_STEP_EXIT). Collective over all ranks.
    """
    rank, gpus = replica.rank, replica.gpus_per_node
    node_replaced = (rank // gpus) in replaced_nodes()
    own = valid_steps(lambda s: slot_path(replica.slot_dir, "own", rank, s), rank)
    candidates = set(own) if not node_replaced else None  # None: this rank's state comes from its holder
    holder_of = replica.peer_src is not None and (replica.peer_src // gpus) in replaced_nodes()
    if holder_of:  # this rank holds the copy of a rank whose node was replaced
        held = valid_steps(lambda s: slot_path(replica.slot_dir, "peer", replica.peer_src, s), replica.peer_src)
        candidates = set(held) if candidates is None else candidates & set(held)

    def reduce_min(value: int) -> int:
        t = torch.tensor([value], device="cuda", dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item())

    step = agree_step(candidates, reduce_min)
    if step < 0:
        logger.error(f"ft: no in-memory step held by every rank (this rank holds {sorted(candidates or [])})")
        return None

    # copies newer than the agreed step belong to a run that is abandoned now: never offer them again
    drop_newer(lambda s: slot_path(replica.slot_dir, "own", rank, s), rank, step)
    if replica.peer_src is not None:
        drop_newer(lambda s: slot_path(replica.slot_dir, "peer", replica.peer_src, s), replica.peer_src, step)

    init_optimizer_state(replica.model, replica.optimizer)
    tensors = state_tensors(replica.model, replica.optimizer)
    nbytes = sum(t.numel() * t.element_size() for t in tensors)
    if holder_of:  # the helper sends the held copy and its metadata, host to host, to the rank that now owns it
        path = slot_path(replica.slot_dir, "peer", replica.peer_src, held[step])
        replica.sender.request({"cmd": "restore_send", "path": str(path)})
    if node_replaced:  # its helper receives it straight into an own slot: this rank has its own copy again
        replica.sender.request({"cmd": "restore_recv", "path": str(slot_path(replica.slot_dir, "own", rank, 0)),
                                "nbytes": nbytes})
        own = {step: 0}
    path = slot_path(replica.slot_dir, "own", rank, own[step])
    payload = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
    meta = read_meta(path)
    assert meta["step"] == step and meta["rank"] == rank and meta["nbytes"] == nbytes == payload.numel()
    unpack(tensors, payload)  # tensor by tensor from the host: no full-size buffer on the GPU
    replica.own_newest = own[step]  # the next copies keep the restored ones
    if replica.peer_src is not None:
        replica.peer_newest = newest_slot(lambda s: slot_path(replica.slot_dir, "peer", replica.peer_src, s),
                                          replica.peer_src)
    replica.force_copy = True  # after the first good step, copy at once: fresh copies everywhere
    logger.info(f"ft: restored step {step} from memory{' (state received from its holder)' if node_replaced else ''}")
    return meta["training_state"]


# ---------------------------------------------------------------------- agent dumps on disk
DUMP_LOAD_EXIT = 77  # loading the chosen agent dump failed: the agent marks it bad and the next candidate is used


def dump_files(dump_dir: Path, rank: int) -> Tuple[Path, Path, Path]:
    """A rank's payload, metadata and completion marker inside an agent dump."""
    return dump_dir / f"rank{rank:06d}.slot", dump_dir / f"rank{rank:06d}.meta", dump_dir / f"rank{rank:06d}.ok"


def restore_from_dump(replica: Replica, dump_dir: Path) -> Dict[str, Any]:
    """
    Loads this rank's state from a committed agent dump (the slot payload byte for byte, written by the agent
    from the in-memory copies) with the same unpack as a memory restore, after checking its size and crc32.
    Raises on any mismatch; the caller exits with DUMP_LOAD_EXIT.
    """
    import json
    import zlib

    payload_path, meta_file, ok_file = dump_files(dump_dir, replica.rank)
    ok = json.loads(ok_file.read_text())
    data = payload_path.read_bytes()
    if len(data) != ok["bytes"] or zlib.crc32(data) != ok["crc32"]:
        raise RuntimeError(f"ft dump {payload_path} is damaged (size or crc32 does not match its marker)")
    meta_bytes = meta_file.read_bytes()
    if zlib.crc32(meta_bytes) != ok["meta_crc32"]:
        raise RuntimeError(f"ft dump {meta_file} is damaged (crc32 does not match its marker)")
    meta = pickle.loads(meta_bytes)
    if meta["step"] != ok["step"]:
        raise RuntimeError(f"ft dump {dump_dir}: metadata of step {meta['step']}, marker of step {ok['step']}")
    init_optimizer_state(replica.model, replica.optimizer)
    tensors = state_tensors(replica.model, replica.optimizer)
    nbytes = sum(t.numel() * t.element_size() for t in tensors)
    if meta["rank"] != replica.rank or meta["nbytes"] != nbytes or len(data) != nbytes:
        raise RuntimeError(f"ft dump {dump_dir} does not match this run's training state")
    unpack(tensors, torch.frombuffer(bytearray(data), dtype=torch.uint8))  # tensor by tensor from the host
    # copies newer than the dump belong to a run that is abandoned now (as after a memory restore)
    drop_newer(lambda s: slot_path(replica.slot_dir, "own", replica.rank, s), replica.rank, meta["step"])
    replica.own_newest = newest_slot(lambda s: slot_path(replica.slot_dir, "own", replica.rank, s), replica.rank)
    if replica.peer_src is not None:
        path_of = lambda s: slot_path(replica.slot_dir, "peer", replica.peer_src, s)  # noqa: E731
        drop_newer(path_of, replica.peer_src, meta["step"])
        replica.peer_newest = newest_slot(path_of, replica.peer_src)
    replica.force_copy = True
    logger.info(f"ft: restored step {meta['step']} from the agent dump {dump_dir}")
    return meta["training_state"]
