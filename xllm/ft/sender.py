"""
The neighbour copies, from a helper process next to each trainer (ft).

A trainer writes its copy into its own slot (a file in /dev/shm); its helper sends that file to the neighbour's helper,
which writes it into the peer slot, over UCC (RDMA through the rank's NIC, see xllm/ft/rail.py). UCC runs in the
helper only: with the sends inside the trainer, the training steps slowed down while a send was in flight (measured at
16 nodes, k 1: +0.7 s per step, the same paced over half a step or unpaced; +0.2 s with the sends off). The helpers form
their own process group, through the trainers' store under a prefix.

The trainer talks to its helper over a pipe, one JSON line per request and per reply, one request at a time; "hold" and
"go" (a save or an eval holds the send between chunks) need no reply and pass while a request runs.
"""

import json
import os
import subprocess
import sys
import threading
import time
from datetime import timedelta
from queue import Queue
from timeit import default_timer as timer
from typing import Any, Dict, List, Optional

# the neighbour copy is sent in chunks of this size (both sides cut it alike; the tests set a small one)
COPY_SEND_CHUNK_BYTES = int(os.environ.get("FT_SEND_CHUNK_BYTES", 256 * 2**20))
SEND_AHEAD = 2  # chunks in flight at most: a hold stops the send within about this many chunks


class SenderGone(RuntimeError):
    """The helper process ended: no neighbour copies from here on."""


class Sender:
    """The trainer's end: starts the helper and sends it requests."""

    def __init__(self, rank: int, world: int, peer_of: int, peer_src: int, store_prefix: str):
        args = json.dumps({"rank": rank, "world": world, "peer_of": peer_of, "peer_src": peer_src,
                           "prefix": store_prefix})
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")  # host memory only: the helper never touches a GPU
        self.proc = subprocess.Popen([sys.executable, "-m", "xllm.ft.sender", args], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=env, text=True, bufsize=1)
        self.replies: Queue = Queue()
        self.lock = threading.Lock()  # one request at a time
        self.write_lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.replies.put(json.loads(line))
        self.replies.put(None)  # the helper is gone

    def _write(self, msg: Dict[str, Any]):
        with self.write_lock:
            try:
                self.proc.stdin.write(json.dumps(msg) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError) as e:
                raise SenderGone(f"the copy helper is gone ({e!r})")

    def request(self, msg: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        with self.lock:
            self._write(msg)
            reply = self.replies.get(timeout=timeout)
        if reply is None:
            raise SenderGone(f"the copy helper ended (exit code {self.proc.poll()})")
        if reply.get("error"):
            raise RuntimeError(f"copy helper: {reply['error']}")
        return reply

    def hold(self, hold: bool):
        try:
            self._write({"cmd": "hold" if hold else "go"})
        except SenderGone:
            pass

    def close(self):
        try:
            self._write({"cmd": "exit"})
            self.proc.wait(timeout=30)
        except (SenderGone, subprocess.TimeoutExpired):
            self.proc.kill()


# ---------------------------------------------------------------------- the helper process
def _helper(cfg: Dict[str, Any]):
    proto = os.fdopen(os.dup(1), "w", buffering=1)  # the replies; anything else printed goes to stderr
    os.dup2(2, 1)
    import torch
    import torch.distributed as dist

    from xllm.ft.replica import invalidate, meta_path, publish, reserve_slot

    rank, world, peer_of, peer_src = cfg["rank"], cfg["world"], cfg["peer_of"], cfg["peer_src"]
    may_send = threading.Event()
    may_send.set()
    out_lock = threading.Lock()
    maps: Dict[str, torch.Tensor] = {}

    def reply(msg: Dict[str, Any]):
        with out_lock:
            proto.write(json.dumps(msg) + "\n")
            proto.flush()

    def mapped(path: str, size: int) -> torch.Tensor:
        t = maps.get(path)
        if t is None or t.numel() != size:
            maps[path] = t = reserve_slot(__import__("pathlib").Path(path), size)
        return t

    def chunks(t: torch.Tensor) -> List[torch.Tensor]:
        return [t[i:i + COPY_SEND_CHUNK_BYTES] for i in range(0, t.numel(), COPY_SEND_CHUNK_BYTES)]

    def pair(sends: List[torch.Tensor], recvs: List[torch.Tensor], rate: Optional[float] = None):
        """Sends to peer_of and receives from peer_src at once; tag i pairs the i-th tensors. UCC completes a group's
        requests in posting order, so receive i is posted together with send i (all receives first would put every
        send behind the last receive, which needs the neighbour's last send), and chunk i is posted only once chunk
        i - SEND_AHEAD completed (polled): at most SEND_AHEAD chunks in flight, so a hold stops the send quickly
        instead of after every chunk already posted."""
        works: List[List[Any]] = []
        t0, sent = timer(), 0
        for i in range(max(len(sends), len(recvs))):
            while i >= SEND_AHEAD and not all(w.is_completed() for w in works[i - SEND_AHEAD]):
                time.sleep(0.001)
            if not may_send.is_set():
                held = timer()
                may_send.wait()
                t0 += timer() - held
            if rate is not None and i < len(sends):
                ahead = t0 + sent / rate - timer()
                if ahead > 0:
                    time.sleep(ahead)
            group = []
            if i < len(recvs):
                group.append(dist.irecv(recvs[i], peer_src, tag=i))
            if i < len(sends):
                group.append(dist.isend(sends[i], peer_of, tag=i))
                sent += sends[i].numel()
            works.append(group)
        for group in works:
            for w in group:
                w.wait()

    def check(msg):
        store = dist.PrefixStore(cfg["prefix"], dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
                                                               is_master=False, timeout=timedelta(seconds=msg["timeout"])))
        dist.init_process_group("ucc", store=store, rank=rank, world_size=world,
                                timeout=timedelta(seconds=msg["timeout"]))
        # UCC connects lazily: 8 bytes with both neighbours now, so a broken transport shows here, and where
        got = [torch.zeros(1, dtype=torch.int64) for _ in range(2)]
        recvs = [dist.irecv(got[0], peer_src, tag=0), dist.irecv(got[1], peer_of, tag=1)]
        sends = [dist.isend(torch.zeros(1, dtype=torch.int64), peer_of, tag=0),
                 dist.isend(torch.zeros(1, dtype=torch.int64), peer_src, tag=1)]
        deadline = timer() + msg["timeout"]
        while not all(w.is_completed() for w in recvs + sends) and timer() < deadline:
            time.sleep(0.01)
        return {"from_prev": int(recvs[0].is_completed()), "from_next": int(recvs[1].is_completed())}

    def sizes(msg):
        t = torch.tensor([msg["nbytes"], 0], dtype=torch.int64)
        pair([t[:1]], [t[1:]])
        return {"recv_nbytes": int(t[1])}

    def exchange(msg):
        """Sends the own slot (own None: nothing, its device-to-host copy failed) and receives the peer's copy into
        the peer slot given; returns whether one arrived."""
        own = msg["own"]
        meta = None if own is None else meta_path(__import__("pathlib").Path(own)).read_bytes()
        head = torch.tensor([-1 if meta is None else len(meta), 0], dtype=torch.int64)
        pair([head[:1]], [head[1:]])
        sends = [] if meta is None else (chunks(mapped(own, msg["nbytes"]))
                                         + [torch.frombuffer(bytearray(meta), dtype=torch.uint8)])
        recvs, path, meta_in = [], None, None
        if int(head[1]) >= 0:
            path = __import__("pathlib").Path(msg["peer"])
            invalidate(path)
            meta_in = torch.empty(int(head[1]), dtype=torch.uint8)
            recvs = chunks(mapped(msg["peer"], msg["peer_nbytes"])) + [meta_in]
        pair(sends, recvs, msg.get("rate"))
        if path is not None:
            publish(path, bytes(meta_in.numpy()))
        return {"received": path is not None}

    def restore_send(msg):
        """Sends a held copy and its metadata to the rank whose node was replaced (peer_src)."""
        path = __import__("pathlib").Path(msg["path"])
        payload = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
        meta_t = torch.frombuffer(bytearray(meta_path(path).read_bytes()), dtype=torch.uint8)
        dist.send(torch.tensor([payload.numel(), meta_t.numel()]), peer_src, tag=0)
        dist.send(payload, peer_src, tag=1)
        dist.send(meta_t, peer_src, tag=2)
        return {}

    def restore_recv(msg):
        """Receives this rank's copy from its holder (peer_of) straight into the own slot given."""
        size = torch.empty(2, dtype=torch.int64)
        dist.recv(size, peer_of, tag=0)
        if int(size[0]) != msg["nbytes"]:
            return {"error": f"the held copy has {int(size[0])} bytes, the training state {msg['nbytes']}"}
        path = __import__("pathlib").Path(msg["path"])
        buf = reserve_slot(path, msg["nbytes"])
        invalidate(path)
        meta_t = torch.empty(int(size[1]), dtype=torch.uint8)
        dist.recv(buf, peer_of, tag=1)
        dist.recv(meta_t, peer_of, tag=2)
        publish(path, bytes(meta_t.numpy()))
        return {}

    handlers = {"check": check, "sizes": sizes, "exchange": exchange, "restore_send": restore_send,
                "restore_recv": restore_recv}

    def run(msg):
        try:
            reply(handlers[msg["cmd"]](msg))
        except Exception as e:
            reply({"error": repr(e)})

    worker = None
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["cmd"] == "hold":
            may_send.clear()
        elif msg["cmd"] == "go":
            may_send.set()
        elif msg["cmd"] == "exit":
            break
        else:  # in a thread, so hold and go get through while it runs
            worker = threading.Thread(target=run, args=(msg,), daemon=True)
            worker.start()
    # stdin closed (the trainer is gone) or exit: end at once, a UCC teardown with a dead peer can hang
    proto.flush()
    os._exit(0)


if __name__ == "__main__":
    _helper(json.loads(sys.argv[1]))
