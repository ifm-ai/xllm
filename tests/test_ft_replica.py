import pickle
import threading

import pytest
import torch

from xllm.ft.replica import (CopyCost, copy_to_host, invalidate, meta_path, publish, read_meta, reserve_slot, run_epoch,
                             slot_path, unpack, valid_steps)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def raw(t: torch.Tensor) -> bytes:
    return bytes(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def test_copy_to_host_lays_tensors_out_back_to_back_byte_exact():
    step = torch.tensor(12.0)  # AdamW's per-parameter step: a 0-dim CPU tensor
    src = [torch.randn(6, 4).t(), torch.randn(5, 3), torch.randn(7).to(torch.bfloat16), step,  # non-contiguous
           torch.arange(4, dtype=torch.int64)]
    total = sum(t.numel() * t.element_size() for t in src)
    buf = torch.zeros(total + 8, dtype=torch.uint8)
    assert copy_to_host(src, buf, 8) == total + 8
    assert bytes(buf[8:].numpy()) == b"".join(raw(t) for t in src)
    dst = [torch.zeros(6, 4).t()] + [torch.zeros_like(t) for t in src[1:]]
    unpack(dst, buf[8:])
    for a, b in zip(src, dst):
        assert a.dtype == b.dtype and raw(a) == raw(b)


def test_valid_steps_ignore_other_runs_ranks_and_torn_slots(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "9")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    good = {"step": 30, "epoch": run_epoch(), "rank": 3, "nbytes": 8, "training_state": {}}
    reserve_slot(slot_path(str(tmp_path), "own", 3, 0), 8)
    publish(slot_path(str(tmp_path), "own", 3, 0), pickle.dumps(good))
    stale = dict(good, step=40, epoch=("9", "0"))  # written before the requeue
    reserve_slot(slot_path(str(tmp_path), "own", 3, 1), 8)
    publish(slot_path(str(tmp_path), "own", 3, 1), pickle.dumps(stale))
    assert valid_steps(lambda s: slot_path(str(tmp_path), "own", 3, s), 3) == {30: 0}
    assert valid_steps(lambda s: slot_path(str(tmp_path), "own", 3, s), 4) == {}  # not this rank's state
    invalidate(slot_path(str(tmp_path), "own", 3, 0))  # a copy cut off halfway has no metadata
    assert valid_steps(lambda s: slot_path(str(tmp_path), "own", 3, s), 3) == {}


def test_a_slot_is_mapped_shared_and_kept_while_its_size_holds(tmp_path):
    path = tmp_path / "ft_x_own_r000000_s0"
    slot = reserve_slot(path, 16)
    slot.copy_(torch.arange(16, dtype=torch.uint8))  # writes reach the file
    publish(path, pickle.dumps({"step": 1}))
    assert path.read_bytes() == bytes(range(16)) and not meta_path(path).with_suffix(".tmp").exists()
    reserve_slot(path, 16)  # a new generation maps it again: the copy stays valid
    assert read_meta(path) == {"step": 1} and path.read_bytes() == bytes(range(16))
    reserve_slot(path, 32)  # the state changed size: the old copy is gone
    assert read_meta(path) is None and path.stat().st_size == 32


def test_unpack_into_a_non_contiguous_tensor_after_an_odd_sized_one():
    src = [torch.randn(7).to(torch.bfloat16), torch.randn(6, 4).t()]  # the second starts at byte 14
    buf = torch.empty(14 + 96, dtype=torch.uint8)
    copy_to_host(src, buf)
    dst = [torch.zeros(7, dtype=torch.bfloat16), torch.zeros(6, 4).t()]
    unpack(dst, buf)
    assert torch.equal(dst[0], src[0]) and torch.equal(dst[1], src[1])


def test_unpack_into_non_contiguous_tensors():
    src = [torch.randn(4, 6)]
    buf = torch.empty(4 * 6 * 4, dtype=torch.uint8)
    copy_to_host(src, buf)
    dst = torch.zeros(6, 4).t()  # non-contiguous view
    unpack([dst], buf)
    assert torch.equal(dst, src[0])


def test_close_releases_a_held_send_before_waiting_for_it():
    import types

    from xllm.ft.replica import Replica

    replica = Replica.__new__(Replica)
    replica.may_send, replica.registered, replica.setup, replica.threads = threading.Event(), [], None, []
    replica.paused = replica.window_closed = False
    calls = []
    replica.sender = types.SimpleNamespace(hold=lambda hold: calls.append(("hold", hold)),
                                           close=lambda: calls.append(("close",)))
    replica.hold_send(True)  # the shutdown pauses the trainer, which holds the send
    # the copy thread's send ends only once the helper may send again
    replica.threads = [types.SimpleNamespace(join=lambda: calls.append(("join", replica.may_send.is_set())))]
    replica.close()
    assert calls == [("hold", True), ("hold", False), ("join", True), ("close",)]


def test_a_failed_copy_is_logged_and_does_not_stop_later_copies(tmp_path):
    from xllm.ft.replica import Replica

    replica = Replica.__new__(Replica)
    replica.busy, replica.peer_of, replica.rank, replica.slot_dir, replica.own_newest = True, None, 0, str(tmp_path), 1
    replica.device = 0

    def failing(*args):
        raise RuntimeError("device-to-host copy failed")

    replica._queue_d2h = failing
    queued = threading.Event()
    replica._copy(0, pickle.dumps({"step": 7}), [], None, queued, 0.0, {"step": 7, "done": None, "send": False})
    assert queued.is_set()  # the optimizer step does not wait forever
    assert replica.busy is False and replica.own_newest == 1  # the slot it wrote last is unchanged


def test_the_send_rate_spreads_a_copy_over_a_share_of_the_copy_interval():
    from xllm.ft.replica import send_rate

    gib = 2**30
    assert send_rate(10 * gib, 10.0, 0.5) == 10 * gib / 5.0  # 10 GiB over half of a 10 s interval
    assert send_rate(10 * gib, None, 0.5) is None  # the first copy: no interval measured yet, unpaced
    assert send_rate(10 * gib, 60.0, 0.0) is None  # pacing off
    assert send_rate(10 * gib, 3600.0, 0.5, floor=2e9) == 2e9  # never slower than the floor
    assert send_rate(gib, 0.0, 0.5) is None


def test_a_forced_copy_stays_pending_while_the_slot_is_busy(monkeypatch, tmp_path):
    import types

    import xllm.ft.replica as rep

    replica = rep.Replica.__new__(rep.Replica)
    replica.gpu_peak = types.SimpleNamespace(copies_allowed=True)
    replica.k, replica.force_copy, replica.busy, replica.ready, replica.own_newest = 10, True, True, True, 0
    replica.slot_dir, replica.rank, replica.setup = str(tmp_path), 0, object()
    replica.auto, replica.cost, replica.in_flight, replica.pending = False, rep.CopyCost(), False, None
    replica.peer_of, replica.sending, replica.sending_slot, replica.agreed = None, False, None, None
    started = []
    replica._start_copy = lambda step, state, slot, send=True: started.append((step, slot))
    monkeypatch.setattr(rep.torch, "tensor", lambda v, **kw: types.SimpleNamespace(tolist=lambda: v))
    monkeypatch.setattr(rep.dist, "all_reduce", lambda t, op=None, group=None: None)
    replica.maybe_copy(3, dict)
    assert started == [] and replica.force_copy  # busy: deferred, not dropped
    replica.busy = False
    lease = [rep.lease_path(rep.slot_path(str(tmp_path), "own", 0, s)) for s in (0, 1)]
    lease[0].parent.mkdir(parents=True)
    lease[0].touch()
    lease[1].touch()
    replica.maybe_copy(4, dict)
    assert started == [] and replica.force_copy  # both slots leased (a stale lease): deferred
    lease[0].unlink()
    replica.maybe_copy(5, dict)
    assert started == [(5, 0)] and not replica.force_copy  # the older slot is being dumped: into the newer one
    lease[1].unlink()
    replica.force_copy = True
    replica.maybe_copy(6, dict)
    assert started[-1] == (6, 1)  # no dump: into the slot not written last, as usual


def test_the_copy_is_agreed_before_the_optimizer_step_and_used_once(monkeypatch, tmp_path):
    import types

    import xllm.ft.replica as rep

    replica = rep.Replica.__new__(rep.Replica)
    replica.gpu_peak = types.SimpleNamespace(copies_allowed=True)
    replica.k, replica.force_copy, replica.busy, replica.ready, replica.own_newest = 1, False, False, True, 0
    replica.slot_dir, replica.rank, replica.setup = str(tmp_path), 0, object()
    replica.auto, replica.cost, replica.in_flight, replica.pending, replica.agreed = False, rep.CopyCost(), False, None, None
    replica.peer_of, replica.sending, replica.sending_slot = None, False, None
    started, reduced = [], []
    replica._start_copy = lambda step, state, slot, send=True: started.append((step, slot))
    monkeypatch.setattr(rep.torch, "tensor", lambda v, **kw: types.SimpleNamespace(tolist=lambda: v))
    monkeypatch.setattr(rep.dist, "all_reduce", lambda t, op=None, group=None: reduced.append(1))
    replica.wait_copy()  # before the optimizer step: the one all-reduce of this step
    replica.maybe_copy(1, dict)
    assert reduced == [1] and started == [(1, 1)]
    lease = [rep.lease_path(rep.slot_path(str(tmp_path), "own", 0, s)) for s in (0, 1)]
    lease[0].parent.mkdir(parents=True)
    replica.wait_copy()
    for p in lease:  # a dump leases both slots after the agreement: the step copies nothing of its own
        p.touch()
    replica.maybe_copy(2, dict)
    assert reduced == [1, 1] and started[-1] == (2, None)
    replica.maybe_copy(3, dict)  # no agreement for this step: agreed here, and both slots are leased
    assert reduced == [1, 1, 1] and started[-1] == (2, None)


def test_copies_go_on_while_a_copy_is_sent_and_never_overwrite_it(monkeypatch, tmp_path):
    import types

    import xllm.ft.replica as rep

    replica = rep.Replica.__new__(rep.Replica)
    replica.gpu_peak = types.SimpleNamespace(copies_allowed=True)
    replica.k, replica.force_copy, replica.busy, replica.ready, replica.own_newest = 1, False, False, True, 0
    replica.slot_dir, replica.rank, replica.setup = str(tmp_path), 0, object()
    replica.auto, replica.cost, replica.in_flight, replica.pending = False, rep.CopyCost(), False, None
    replica.peer_of, replica.sending, replica.sending_slot, replica.agreed = 8, False, None, None
    started = []
    replica._start_copy = lambda step, state, slot, send=True: started.append((step, slot, send))
    agreed = {"sending": 0.0}  # what the other ranks report, MAX-reduced
    monkeypatch.setattr(rep.torch, "tensor", lambda v, **kw: types.SimpleNamespace(
        tolist=lambda: v[:5] + [max(v[5], agreed["sending"])]))
    monkeypatch.setattr(rep.dist, "all_reduce", lambda t, op=None, group=None: None)
    replica.maybe_copy(1, dict)
    assert started[-1] == (1, 1, True)  # nothing in flight: copied and sent
    replica.own_newest, replica.sending, replica.sending_slot = 1, True, 1
    replica.maybe_copy(2, dict)
    assert started[-1] == (2, 0, False)  # slot 1 is being sent: copied into slot 0, not sent
    replica.own_newest = 0
    replica.maybe_copy(3, dict)
    assert started[-1] == (3, 0, False)  # slot 1 is still being sent: slot 0 again
    replica.sending, replica.sending_slot, agreed["sending"] = False, None, 1.0
    replica.maybe_copy(4, dict)
    assert started[-1] == (4, 1, False)  # this rank is done, another still sends: not sent, so the ranks stay paired
    agreed["sending"] = 0.0
    replica.own_newest = 1
    replica.maybe_copy(5, dict)
    assert started[-1] == (5, 0, True)


def run_ranks(candidates):
    """agree_step on every rank at once, with an all-reduce MIN over threads."""
    from xllm.ft.replica import agree_step

    n, values, results = len(candidates), [None] * len(candidates), [None] * len(candidates)
    barrier = threading.Barrier(n)

    def rank(i):
        def reduce_min(v):
            values[i] = v
            barrier.wait()
            out = min(values)
            barrier.wait()
            return out

        results[i] = agree_step(candidates[i], reduce_min)

    threads = [threading.Thread(target=rank, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    return results


def test_a_copy_costs_the_step_time_it_adds_to_the_steps_it_overlaps():
    from xllm.ft.replica import CopyCost

    c, now = CopyCost(), 0.0
    for dt, in_flight, finished in [(None, False, True)] + [(10.0, False, True)] * 3 + [(10.75, True, False),
                                                                                        (10.25, True, True)]:
        now += dt or 0.0
        c.step(now, in_flight, finished)
    assert c.step_time() == 10.0 and c.cost() == pytest.approx(1.0)  # 0.75 + 0.25 over two steps
    for dt in (10.0, 30.0):  # a copy overlapping an eval: the median over the copies ignores it
        now += 10.0
        c.step(now, False, True)
        now += dt
        c.step(now, True, True)
    assert c.cost() == pytest.approx(1.0)


def test_no_cost_before_enough_steps_without_a_copy():
    from xllm.ft.replica import CopyCost

    c = CopyCost()
    c.step(0.0, False, True)
    c.step(11.0, True, True)  # a copy from the first step (after a restore): no step to compare with yet
    assert c.cost() is None
    for i in range(3):
        c.step(21.0 + 10 * i, False, True)
    assert c.step_time() == 10.0 and c.cost() == pytest.approx(1.0)  # computed once the steps without a copy exist


def test_auto_k_is_youngs_interval_in_steps():
    from xllm.ft.replica import auto_k

    assert auto_k(0.75, 11.0, 6 * 3600) == int((2 * 0.75 * 6 * 3600) ** 0.5 / 11.0)  # 16
    assert auto_k(0.0, 11.0, 3600) == 1


@cuda
def test_ft_stops_on_every_rank_without_ucc(monkeypatch):
    import xllm.ft.replica as rep

    monkeypatch.setattr(rep.dist, "is_ucc_available", lambda: False)
    monkeypatch.setattr(rep.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(rep.dist, "all_gather_into_tensor", lambda out, t, group=None: out.copy_(t))
    with pytest.raises(rep.CopyTransportError, match="no node can be blamed") as e:
        rep.host_group(0, 0, 1)  # no slower transport is substituted
    assert e.value.faulty_nodes == []  # no UCC anywhere: no node swap fixes it


def test_ucc_alone_tells_a_broken_ucx_apart(monkeypatch):
    import torch.distributed as dist

    from xllm.ft.replica import ucc_alone

    if not dist.is_ucc_available():
        pytest.skip("torch built without UCC")
    assert ucc_alone(120) == ""
    monkeypatch.setenv("UCX_TLS", "ft_test_no_such_transport")
    assert "failed" in ucc_alone(120)


def test_ucc_alone_serves_the_store_and_stops_at_the_first_failure(monkeypatch):
    import time

    import xllm.ft.replica as rep

    # both children are clients of a store that already listens: no child has to bind a port found free earlier
    client = ("import datetime, sys, torch.distributed as d; "
              "d.TCPStore('127.0.0.1', int(sys.argv[2]), 2, False, timeout=datetime.timedelta(seconds=30)).set(sys.argv[1], 'x')")
    monkeypatch.setattr(rep, "UCC_PAIR_CHILD", client)
    assert rep.ucc_alone(60) == ""
    # a child that fails ends the test at once, with its error, while the other one still runs
    monkeypatch.setattr(rep, "UCC_PAIR_CHILD", "import sys, time\nif sys.argv[1] == '0': sys.exit('broken')\ntime.sleep(300)")
    t0 = time.time()
    why = rep.ucc_alone(120)
    assert "failed (exit codes [1, None]): broken" in why and time.time() - t0 < 30


def test_the_node_whose_ucc_fails_is_found():
    from xllm.ft.replica import faulty_nodes

    ok, g = [0, 1, 1], 2
    assert faulty_nodes([ok] * 8, g) == set()  # 4 nodes of 2 ranks, all fine
    # node 2's NIC is down: its ranks receive from neither neighbour, nodes 1 and 3 each miss one direction
    checks = [ok] * 2 + [[0, 1, 0]] * 2 + [[0, 0, 0]] * 2 + [[0, 0, 1]] * 2
    assert faulty_nodes(checks, g) == {2}
    assert faulty_nodes([ok] * 6 + [[1, 0, 0], ok], g) == {3}  # UCC failed to start on one rank of node 3
    assert faulty_nodes([ok] * 2 + [[0, 1, 0]] * 2 + [[0, 0, 1]] * 2 + [ok] * 2, g) is None  # a link, not a node
    assert faulty_nodes([[0, 0, 0]] * 4, g) is None  # two nodes: the previous and the next are the same node
    assert faulty_nodes([[1, 0, 0]] * 8, g) is None  # every node: no swap fixes it


def test_ranks_agree_on_the_newest_step_they_all_hold():
    assert run_ranks([{10, 20}, {10, 20}]) == [20, 20]
    assert run_ranks([{10, 30}, {10, 15, 20}]) == [10, 10]  # a failed copy write: the min offer (20) is not held by all
    assert run_ranks([{20, 30}, None]) == [30, 30]  # a replaced node takes the step its holder has
    assert run_ranks([{30}, {20}]) == [-1, -1]  # nothing in common: the agent restarts from disk


def test_a_full_slot_dir_fails_the_setup_with_an_error_and_leaves_the_slot_invalid(tmp_path, monkeypatch):
    import errno

    path = slot_path(str(tmp_path), "own", 3, 0)
    reserve_slot(path, 16)
    publish(path, pickle.dumps({"step": 10, "rank": 3, "nbytes": 16}))

    def full(fd, offset, length):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("xllm.ft.replica.os.posix_fallocate", full)
    with pytest.raises(OSError):  # an error the setup thread catches, not a SIGBUS inside a later copy
        reserve_slot(path, 32)
    assert not meta_path(path).exists()  # the old copy is invalid: never read half-written


# ---------------------------------------------------------------- the neighbour copy, two CPU processes


def chunked_rank(rank, port, slot_dir, out):
    """One exchange of many small chunks, more of them on rank 1, held for a while in the middle."""
    import os
    import threading

    import torch.distributed as dist

    from xllm.ft.replica import Replica, publish
    from xllm.ft.sender import Sender

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), SLURM_JOB_ID="5", GLOO_SOCKET_IFNAME="lo",
                      FT_SEND_CHUNK_BYTES="4096")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    r = Replica.__new__(Replica)
    try:
        size = [40000, 47000]
        r.rank, r.slot_dir, r.peer_of, r.peer_src, r.nbytes = rank, slot_dir, 1 - rank, 1 - rank, size[rank]
        r.sender = Sender(rank, 2, 1 - rank, 1 - rank, "ft_sender")
        assert r.sender.request({"cmd": "check", "timeout": 30.0}) == {"from_prev": 1, "from_next": 1}
        r.own = [reserve_slot(slot_path(slot_dir, "own", rank, s), size[rank]) for s in (0, 1)]
        r.peer = [reserve_slot(slot_path(slot_dir, "peer", 1 - rank, s), size[1 - rank]) for s in (0, 1)]
        r.peer_newest, r.may_send, r.paused, r.window_closed = None, threading.Event(), False, False
        r.may_send.set()
        r.own[0].copy_(torch.arange(size[rank], dtype=torch.int64).remainder(251 - rank).to(torch.uint8))
        meta = pickle.dumps({"step": 9, "rank": rank})
        publish(slot_path(slot_dir, "own", rank, 0), meta)
        r.hold_send(True)  # a save holds the send: chunks 0 and 1 may be in flight, the rest waits
        threading.Timer(0.3, r.hold_send, (False,)).start()
        r._exchange(0, meta)
        out.put((rank, r.peer_newest))
    finally:
        r.sender.close()
        dist.destroy_process_group()


def exchange_rank(rank, port, slot_dir, out):
    import os

    import threading
    import time

    import torch.distributed as dist

    from xllm.ft.replica import Replica, publish
    from xllm.ft.sender import Sender

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), SLURM_JOB_ID="5", GLOO_SOCKET_IFNAME="lo")
    dist.init_process_group("gloo", rank=rank, world_size=2)  # the trainers' group and store (NCCL's in training)
    r = Replica.__new__(Replica)
    try:
        r.rank, r.slot_dir, r.peer_of, r.peer_src, r.nbytes = rank, slot_dir, 1 - rank, 1 - rank, 4 + rank
        r.sender = Sender(rank, 2, 1 - rank, 1 - rank, "ft_sender")
        assert r.sender.request({"cmd": "check", "timeout": 30.0}) == {"from_prev": 1, "from_next": 1}
        assert r.sender.request({"cmd": "sizes", "nbytes": r.nbytes}) == {"recv_nbytes": 5 - rank}
        r.own = [reserve_slot(slot_path(slot_dir, "own", rank, s), 4 + rank) for s in (0, 1)]
        r.peer = [reserve_slot(slot_path(slot_dir, "peer", 1 - rank, s), 5 - rank) for s in (0, 1)]
        r.peer_newest, r.may_send, r.paused, r.window_closed = None, __import__("threading").Event(), False, False
        r.may_send.set()
        r.own[1].copy_(torch.arange(4 + rank, dtype=torch.uint8) + 10 * (rank + 1))
        meta = pickle.dumps({"step": 3, "rank": rank})
        publish(slot_path(slot_dir, "own", rank, 1), meta)  # the trainer publishes its copy, then the helper sends it
        t0 = time.monotonic()
        r._exchange(1, meta, rate=100.0)  # into peer slot 0, paced
        assert time.monotonic() - t0 >= 0.03  # the metadata waits for the 4-5 byte payload paced at 100 B/s
        r.hold_send(True)  # a checkpoint save: the send waits for it
        threading.Timer(0.3, r.hold_send, (False,)).start()
        meta = None if rank == 1 else pickle.dumps({"step": 4, "rank": rank})  # rank 1's copy failed
        if meta is not None:
            publish(slot_path(slot_dir, "own", rank, 1), meta)
        t0 = time.monotonic()
        r._exchange(1, meta)
        assert time.monotonic() - t0 >= 0.3
        out.put((rank, r.peer_newest))
    finally:
        r.sender.close()
        dist.destroy_process_group()


@cuda
def test_the_neighbour_copy_lands_in_the_peer_slot_and_a_failed_one_keeps_the_previous(tmp_path, monkeypatch):
    import socket

    import torch.distributed as dist

    if not dist.is_ucc_available():
        pytest.skip("torch built without UCC")

    monkeypatch.setenv("SLURM_JOB_ID", "5")

    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=exchange_rank, args=(r, port, str(tmp_path), out)) for r in (0, 1)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(90)
        assert p.exitcode == 0
    newest = dict(out.get() for _ in procs)
    peer = lambda owner, s: slot_path(str(tmp_path), "peer", owner, s)  # noqa: E731
    # rank 1 holds rank 0's copies: step 3 in slot 0, then step 4 in slot 1
    assert read_meta(peer(0, 0))["step"] == 3 and read_meta(peer(0, 1))["step"] == 4 and newest[1] == 1
    assert peer(0, 1).read_bytes() == bytes(range(10, 14))
    # rank 0 holds rank 1's: step 3 in slot 0; rank 1's second copy failed, so nothing was overwritten
    assert read_meta(peer(1, 0)) == {"step": 3, "rank": 1} and read_meta(peer(1, 1)) is None and newest[0] == 0
    assert peer(1, 0).read_bytes() == bytes(range(20, 25))


@cuda
def test_an_exchange_of_many_chunks_of_different_counts_arrives_whole(tmp_path, monkeypatch):
    import socket

    import torch.distributed as dist

    if not dist.is_ucc_available():
        pytest.skip("torch built without UCC")
    monkeypatch.setenv("SLURM_JOB_ID", "5")
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=chunked_rank, args=(r, port, str(tmp_path), out)) for r in (0, 1)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(90)
        assert p.exitcode == 0  # a deadlock in the exchange ends in a UCC timeout: the helper aborts
    assert dict(out.get() for _ in procs) == {0: 0, 1: 0}
    for owner, size in ((0, 40000), (1, 47000)):  # 10 and 12 chunks of 4096 bytes
        got = slot_path(str(tmp_path), "peer", owner, 0).read_bytes()
        assert got == bytes(torch.arange(size, dtype=torch.int64).remainder(251 - owner).to(torch.uint8).tolist())


# ---------------------------------------------------------------- the own copy, on a GPU


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(64, 32)
        self.extra = torch.nn.Parameter(torch.randn(16, 8).t())  # non-contiguous
        self.register_buffer("bias", torch.zeros(32))  # changes in backward, as the MoE router bias
        self.register_buffer("scratch", torch.ones(3), persistent=False)


def bare_replica(tmp_path, model, optimizer):
    from xllm.ft.replica import Replica, register, state_tensors

    r = Replica.__new__(Replica)
    r.model, r.optimizer, r.rank, r.slot_dir, r.peer_of, r.device = model, optimizer, 0, str(tmp_path), None, 0
    r.nbytes = sum(t.numel() * t.element_size() for t in state_tensors(model, optimizer))
    r.own = [reserve_slot(slot_path(str(tmp_path), "own", 0, s), r.nbytes) for s in (0, 1)]
    for t in r.own:
        register(t)
    r.registered, r.own_newest, r.stream, r.timings, r.probe = list(r.own), None, torch.cuda.Stream(), [], None
    r.pending, r.busy, r.setup, r.thread, r.may_send = None, False, None, None, __import__("threading").Event()
    r.may_send.set()
    r.last_copy, r.send_fraction, r.k, r.auto, r.cost = None, 0.0, 5, False, CopyCost()
    r.sender, r.gpu_peak, r.agreed = None, __import__("types").SimpleNamespace(copies_allowed=False), None
    r.sending, r.sending_slot, r.threads, r.paused, r.window_closed = False, None, [], False, False
    return r


@cuda
def test_the_copy_holds_the_state_of_the_copy_step_and_publishes_its_metadata_last(tmp_path, monkeypatch):
    import xllm.ft.replica as replica_mod
    from xllm.ft.replica import state_tensors

    torch.manual_seed(0)
    model = Recorder().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    model.lin(torch.randn(4, 64, device="cuda")).sum().backward()
    model.extra.grad = torch.ones_like(model.extra)
    optimizer.step()  # creates the state; the step counters stay on the CPU
    assert optimizer.state[model.lin.weight]["step"].device.type == "cpu"
    r = bare_replica(tmp_path, model, optimizer)
    monkeypatch.setattr(replica_mod, "COPY_PIECE_BYTES", 1024)  # the 8 KiB weight goes in pieces
    events = []
    monkeypatch.setattr(replica_mod, "invalidate", lambda p: events.append(("invalidate", p.name)))
    monkeypatch.setattr(replica_mod, "publish",
                        lambda p, meta: events.append(("publish", p.name, raw(r.own[0]))))
    expected = b"".join(raw(t) for t in state_tensors(model, optimizer))
    big = torch.randn(4096, 4096, device="cuda")
    for _ in range(20):  # keep the GPU busy, so the copy is still in flight below
        big = big @ big / 4096
    r._start_copy(5, {"step": 5}, 0)
    model.bias.add_(1.0)  # the next backward
    r.wait_copy()
    with torch.no_grad():
        for p in model.parameters():  # the next optimizer step: queued after the wait
            p.add_(1.0)
    r.thread.join()
    name = slot_path(str(tmp_path), "own", 0, 0).name
    assert events == [("invalidate", name), ("publish", name, expected)]
    assert r.own_newest == 0 and r.timings[0]["d2h_s"] is not None
    r._start_copy(6, {"step": 6}, 1)  # the next copy goes to the other slot
    r.wait_copy()
    r.thread.join()
    assert events[-1][1] == slot_path(str(tmp_path), "own", 0, 1).name and r.own_newest == 1
    assert r._hold(r.timings[0]) >= r.timings[0]["host_s"]
    r.close()


def test_a_restore_drops_the_copies_newer_than_the_agreed_step(tmp_path):
    from xllm.ft.replica import drop_newer

    path = lambda s: slot_path(str(tmp_path), "own", 2, s)  # noqa: E731
    for slot, step in ((0, 30), (1, 40)):
        reserve_slot(path(slot), 8)
        publish(path(slot), pickle.dumps({"step": step, "epoch": run_epoch(), "rank": 2}))
    drop_newer(path, 2, 30)  # another rank lacked step 40
    assert valid_steps(path, 2) == {30: 0}


def test_slots_live_in_a_per_job_subdirectory(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert str(slot_path("/dev/shm/xllm_ft", "peer", 7, 1)) == "/dev/shm/xllm_ft/job_123/ft_peer_r000007_s1"
