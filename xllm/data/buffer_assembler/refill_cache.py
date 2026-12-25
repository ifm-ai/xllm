"""
A cache of buffer refills, kept in node memory across restarts of the training processes.

A refill is a function of the streamers' positions, the packer's pending chunks, the per-source token credits and the
RNG state: from these it reads, tokenizes, packs and shuffles about buffer_size * seq_len tokens (minutes at a large
buffer_size). A restart that resumes inside a buffer refills it again from the same state, and then prefetches the next
one. The cache stores each refill's result (the packed sequences and the four states after it) under a hash of the
four states before it, so a restart on the same node reuses the result instead of recomputing it. A miss (another node,
or a state never seen) refills as before; a hit returns exactly what the refill computed from that state.
"""

import hashlib
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger()


def _feed(h, obj: Any):
    if isinstance(obj, dict):
        h.update(b"{%d" % len(obj))
        for k in sorted(obj, key=repr):
            _feed(h, k)
            _feed(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(b"[%d" % len(obj) if isinstance(obj, list) else b"(%d" % len(obj))
        for x in obj:
            _feed(h, x)
    elif isinstance(obj, np.ndarray):
        h.update(f"a{obj.dtype.str}{obj.shape}".encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, (bytes, bytearray)):
        h.update(b"b%d:" % len(obj) + bytes(obj))
    elif obj is None or isinstance(obj, (bool, int, float, str, np.generic)):
        h.update(f"{type(obj).__name__}:{obj!r};".encode())
    else:  # anything else by its pickle (no sharing to tell apart in a leaf object)
        h.update(b"p" + pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


class RefillCache:
    def __init__(self, root: Path, keep: int = 4):
        self.root = Path(root)
        self.keep = keep  # the active and the prefetched refill, and the ones before them
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(state_before: Dict[str, Any]) -> str:
        """A hash of the values, not of their pickle: pickle encodes an object met twice as a reference, so equal
        states built differently (a live loader, or one restored from a saved state) pickle differently."""
        h = hashlib.sha256()
        _feed(h, state_before)
        return h.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / f"refill_{key}.pkl"

    def load(self, key: str) -> Optional[Dict[str, Any]]:
        try:
            with open(self._path(key), "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            return None
        except Exception as e:  # a torn or foreign file is a miss: the refill is computed
            logger.warning(f"data refill cache: {self._path(key)} unreadable ({e!r}); refilling")
            return None

    def save(self, key: str, result: Dict[str, Any]):
        """Written once per state (the ranks sharing a data stream compute the same refill), then renamed into place."""
        path = self._path(key)
        if path.exists():
            return
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        try:
            with open(tmp, "wb") as f:
                pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except OSError as e:  # a full /dev/shm only costs the reuse
            logger.warning(f"data refill cache: could not write {path} ({e!r})")
            tmp.unlink(missing_ok=True)
            return
        files = []
        for p in self.root.glob("refill_*.pkl"):
            try:
                files.append((p.stat().st_mtime, p))
            except FileNotFoundError:  # dropped meanwhile by another rank
                pass
        for _, old in sorted(files, reverse=True)[self.keep:]:
            old.unlink(missing_ok=True)
