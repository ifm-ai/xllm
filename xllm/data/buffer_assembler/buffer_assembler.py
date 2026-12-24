from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import copy
import threading
import numpy as np
from logging import getLogger

from xllm.data.dataset_streamer.dataset_streamer import DatasetStreamer
from xllm.data.buffer_assembler.packer.packer import Packer, untrained_chunks, untrained_spans
from xllm.metrics.data import refill_stats
from xllm.data.data_types import Instance, PackedSeq

logger = getLogger()

# dataset -> (filename, line_num, repetition) -> token spans [start, end) of that line
ConsumedSpans = Dict[str, Dict[Tuple[str, int, int], List[Tuple[int, int]]]]

_INT32 = np.iinfo(np.int32)


def _compact(a: np.ndarray) -> np.ndarray:
    # int64 tokens as int32 when they fit (any vocabulary below 2**31): half the bytes, decoded back exactly
    if a.dtype == np.int64 and a.size and _INT32.min <= a.min() and a.max() <= _INT32.max:
        return a.astype(np.int32)
    return a


def encode_packed_seqs(seqs: List[PackedSeq]) -> Dict[str, Any]:
    """Packed sequences as a few arrays (and their source infos), for a checkpoint."""
    lengths = np.array([len(s.x) for s in seqs], dtype=np.int64)
    has_mask = np.array([s.mask is not None for s in seqs], dtype=bool)
    cat = lambda arrays, dtype: np.concatenate(arrays) if arrays else np.zeros(0, dtype=dtype)
    x = cat([s.x for s in seqs], np.int64)
    y = cat([s.y for s in seqs], np.int64)
    return {
        "lengths": lengths,
        "y_lengths": np.array([len(s.y) for s in seqs], dtype=np.int64),
        "x": _compact(x), "x_dtype": x.dtype.str,
        "y": _compact(y), "y_dtype": y.dtype.str,
        "has_mask": has_mask,
        "mask": cat([s.mask for s in seqs if s.mask is not None], bool),
        "padding_count": np.array([s.padding_count for s in seqs], dtype=np.int64),
        "has_truncation": np.array([s.has_truncation for s in seqs], dtype=bool),
        "src_infos": [s.src_infos for s in seqs],
    }


def decode_packed_seqs(enc: Dict[str, Any]) -> List[PackedSeq]:
    """The inverse of encode_packed_seqs."""
    x = enc["x"].astype(np.dtype(enc["x_dtype"]))
    y = enc["y"].astype(np.dtype(enc["y_dtype"]))
    xs = np.split(x, np.cumsum(enc["lengths"])[:-1]) if len(enc["lengths"]) else []
    ys = np.split(y, np.cumsum(enc["y_lengths"])[:-1]) if len(enc["y_lengths"]) else []
    mask_lengths = enc["lengths"][enc["has_mask"]]
    masks = iter(np.split(enc["mask"], np.cumsum(mask_lengths)[:-1]) if len(mask_lengths) else [])
    return [
        PackedSeq(
            x=xs[i].copy(), y=ys[i].copy(), mask=next(masks).copy() if enc["has_mask"][i] else None,
            src_infos=enc["src_infos"][i], padding_count=int(enc["padding_count"][i]),
            has_truncation=bool(enc["has_truncation"][i]),
        )
        for i in range(len(xs))
    ]


class BufferAssembler:
    """
    Coordinates DatasetStreamers and a Packer to yield packed sequences.

    Owns the double buffer and prefetch thread. Enforces dataset mixing
    ratios via per-dataset token budgets. The Packer is responsible only
    for the packing logic itself.

    Checkpoint design (minimal storage):
      - active_start_state  : streamer positions at the START of the current
                              active slot's prefill — the rewind point.
      - active_rng_state    : numpy RNG state captured just before the shuffle
                              that produced the active slot's popping order.
      - active_packer_state : tokenized pending chunks captured BEFORE the
                              active slot's pack cycle.
      - active_token_credits_state: per-source over-read credits captured
                              BEFORE the active slot's prefill.
      - popping_idx         : how far into the active slot we've consumed.
      - popped_spans        : token spans of the sequences before popping_idx.
                              Used only when the data mix changed.
      - active_consumed_state: spans trained before a mix change that the streamers
                              will still read again, captured BEFORE the active
                              slot's prefill. Empty unless the mix changed.
      - ds_budgets          : per-source budgets, in refill order, the slot was
                              built with; different ones mean the mix changed.
      On reload we re-run one prefill+pack+shuffle synchronously (using the
      saved RNG state) to rebuild the active slot, then restore popping_idx.
      When the data mix changed the rebuilt slot is a different one: its trained
      spans are filtered out instead of skipped by position (_adapt_to_mix).

    The state also holds, once a refill was started (fast restore, which skips that rebuild):
      - active_seqs         : the active slot's packed sequences from popping_idx on
                              (encode_packed_seqs)
      - next_refill_state   : the streamer, packer, token-credit, consumed-span and RNG states
                              the next refill starts from, captured when it was started
      - fast_restore_key    : the sequence length, source budgets (in refill order) and packer
                              they were packed with
      A reload with these and the same key puts them back instead of re-reading and
      re-tokenizing the active slot's data; it reaches the same state, so the batches that
      follow are the same. A state without them (older checkpoints), or saved by a loader
      configured differently (e.g. another seq_len or data mix), is reloaded by the rebuild.
    """

    def __init__(
        self,
        dataset_streamers: Dict[str, DatasetStreamer],
        dataset_weights: Dict[str, float],
        packer: Packer,
        seq_len: int,
        num_buffered_seq: int,
        num_tokenizer_workers: int = 1,
        max_consecutive_skips: int = 10000,
        world_rank: int = 0,
        world_size: int = 1,
        drop_datasets: Sequence[str] = (),
        save_active_seqs: bool = False,
    ):
        self.streamers = dataset_streamers
        self.drop_datasets = set(drop_datasets)
        self.save_active_seqs = bool(save_active_seqs)
        in_mix = sorted(self.drop_datasets & set(self.streamers))
        if in_mix:
            raise ValueError(f"Datasets in both --data and --dataloader.drop_datasets: {in_mix}")
        self.streamer_iters = {ds: st.iter_raw() for ds, st in self.streamers.items()}
        self.packer = packer
        self.seq_len = int(seq_len)
        self.world_rank = int(world_rank)
        self.world_size = int(world_size)
        if num_tokenizer_workers < 1:
            raise ValueError(f"num_tokenizer_workers must be >= 1, got {num_tokenizer_workers}")
        if max_consecutive_skips < 1:
            raise ValueError(f"max_consecutive_skips must be >= 1, got {max_consecutive_skips}")
        self.num_tokenizer_workers = int(num_tokenizer_workers)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self._tokenizer_executor: Optional[ThreadPoolExecutor] = None
        if self.num_tokenizer_workers > 1:
            self._tokenizer_executor = ThreadPoolExecutor(
                max_workers=self.num_tokenizer_workers,
                thread_name_prefix="xllm-tokenizer",
            )
        self.refill_token_budget = seq_len * num_buffered_seq
        self.num_buffered_seq = int(num_buffered_seq)
        self.ds_budgets: Dict[str, float] = {
            ds: w * self.refill_token_budget
            for ds, w in dataset_weights.items()
        }
        self._refill_order = list(self.streamers)
        # Positive credit means previous buffers over-read this source by that
        # many tokens. Future buffers subtract the credit from that source's
        # target before reading more records.
        self._token_credits: Dict[str, float] = {ds: 0.0 for ds in self.streamers}
        # Trained spans to filter out when their line is read again; entries leave as they are met.
        self._consumed: ConsumedSpans = {}

        # Double buffer owned here; Packer knows nothing about it.
        self._buffers: List[List[PackedSeq]] = [[], []]
        self._idxs: List[int] = [0, 0]
        self._active: int = 0
        # refill_stats() of each slot, computed when it was packed
        self._stats: List[Dict[str, float]] = [{}, {}]
        # records dropped while reading, by reason, since the last refill started; tokenizer threads add to it
        self._skipped: Dict[str, int] = {"invalid": 0}
        self._skipped_lock = threading.Lock()

        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_pending = False
        self._prefetch_error: Optional[BaseException] = None
        self._close_event = threading.Event()
        self._rng = np.random.RandomState((self.world_rank, self.world_size))
        self._state_lock = threading.Lock()

        # Snapshots captured before each prefill cycle.
        self._active_start_state: Dict[str, Any] = {}
        self._inactive_start_state: Dict[str, Any] = {}
        self._active_rng_state: Optional[Tuple] = None
        self._inactive_rng_state: Optional[Tuple] = None
        self._active_packer_state: Dict[str, Any] = {}
        self._inactive_packer_state: Dict[str, Any] = {}
        self._active_token_credits_state: Dict[str, float] = {}
        self._inactive_token_credits_state: Dict[str, float] = {}
        self._active_consumed_state: ConsumedSpans = {}
        self._inactive_consumed_state: ConsumedSpans = {}
        # RNG state the pending refill starts from, captured when it is started (fast restore); None before
        self._next_rng_state: Optional[Tuple] = None
        # Trained spans from sequences popped before a fast restore (placeholders before popping_idx are None)
        self._base_popped_spans: ConsumedSpans = {}

        self._timing_enabled = os.environ.get("XLLM_LOG_DATALOADER_TIMING", "0").lower() in {
            "1", "true", "yes", "on",
        }
        self._timing_fh = None
        self._first_refill_timed = False
        if self._timing_enabled:
            rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
            log_dir = Path(os.environ.get("XLLM_DATALOADER_TIMING_DIR", "data_timing_logs"))
            log_dir.mkdir(parents=True, exist_ok=True)
            self._timing_fh = (log_dir / f"rank_{rank:05d}.jsonl").open("a", buffering=1)
        self._sync_refill = os.environ.get("XLLM_DATALOADER_SYNC_REFILL", "0").lower() in {
            "1", "true", "yes", "on",
        }

    def _write_first_refill_timing(self, total_seconds: float) -> None:
        if self._timing_fh is None:
            return
        record = {
            "event": "first_refill",
            "loader": "dataloader2",
            "total_seconds": float(total_seconds),
            "num_tokenizer_workers": int(self.num_tokenizer_workers),
            "world_rank": int(self.world_rank),
            "world_size": int(self.world_size),
        }
        self._timing_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Prefetch internals
    # ------------------------------------------------------------------

    def _tokenize_source_to_budget(
        self, ds: str, target_tokens: float
    ) -> Tuple[List[Instance], int]:
        streamer = self.streamers[ds]
        streamer_iter = self.streamer_iters[ds]
        consumed = self._consumed.get(ds, {})

        instances: List[Instance] = []
        tokens_pushed = 0
        consecutive_skips = 0
        while tokens_pushed < target_tokens:
            if self._close_event.is_set():
                raise RuntimeError("Dataloader is closing")
            raw = next(streamer_iter)
            if self._close_event.is_set():
                raise RuntimeError("Dataloader is closing")
            ex = streamer.build_features(raw)
            if ex is None:
                with self._skipped_lock:
                    self._skipped["invalid"] += 1
                consecutive_skips += 1
                if consecutive_skips >= self.max_consecutive_skips:
                    raise RuntimeError(
                        f"Dataset {ds!r} produced no tokenized features for "
                        f"{consecutive_skips} consecutive records; last record was "
                        f"{raw.filename}:{raw.line_num}"
                    )
                continue
            consecutive_skips = 0
            if ex.tokens is None:
                raise RuntimeError(f"Dataset {ds!r} produced an instance without tokens")
            trained = consumed.pop((ex.filename, ex.line_num, ex.repetition), None) if consumed else None
            if trained is None:
                instances.append(ex)
                tokens_pushed += len(ex.tokens)
                continue
            for a, b in untrained_spans(0, len(ex.tokens), trained):
                mask = None if ex.target_mask is None else ex.target_mask[a:b]
                instances.append(replace(ex, tokens=ex.tokens[a:b], target_mask=mask, token_start=a))
                tokens_pushed += b - a

        return instances, tokens_pushed

    def _tokenize_sources_to_budget_parallel(
        self,
        source_targets: List[Tuple[str, float, float, float]],
    ) -> List[Tuple[str, Instance]]:
        assert self._tokenizer_executor is not None

        futures: Dict[Future, Tuple[str, float, float, float]] = {}
        results: Dict[str, Tuple[List[Instance], int]] = {}

        for ds, target_tokens, budget, credit in source_targets:
            future = self._tokenizer_executor.submit(
                self._tokenize_source_to_budget,
                ds,
                target_tokens,
            )
            futures[future] = (ds, target_tokens, budget, credit)

        while futures:
            done, _pending = wait(futures.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                ds, _target_tokens, _budget, _credit = futures.pop(future)
                results[ds] = future.result()

        prefill_items: List[Tuple[str, Instance]] = []
        for ds, target_tokens, _budget, _credit in source_targets:
            instances_list, tokens = results[ds]
            prefill_items.extend((ds, instance) for instance in instances_list)
            self._token_credits[ds] = int(tokens) - float(target_tokens)
        return prefill_items

    def _refill(self, rng_state: Optional[Tuple] = None) -> None:
        """
        Core prefill+pack+shuffle.  If *rng_state* is provided it is restored
        before the shuffle so the popping order is exactly reproducible.
        Always updates self._inactive_rng_state with the pre-shuffle state.
        """
        measure_first_refill = self._timing_fh is not None and not self._first_refill_timed
        refill_start = time.perf_counter() if measure_first_refill else None
        stats_start = time.perf_counter()
        with self._skipped_lock:
            self._skipped = {reason: 0 for reason in self._skipped}
        if self._close_event.is_set():
            raise RuntimeError("Dataloader is closing")
        if rng_state is not None:
            self._rng.set_state(rng_state)
        self._inactive_rng_state = self._rng.get_state()

        source_targets: List[Tuple[str, float, float, float]] = []
        prefill_items: List[Tuple[str, Instance]] = []

        for ds in self._refill_order:
            if self._close_event.is_set():
                raise RuntimeError("Dataloader is closing")
            budget = self.ds_budgets[ds]
            credit = self._token_credits.get(ds, 0.0)
            target_tokens = budget - credit

            if target_tokens <= 0:
                self._token_credits[ds] = credit - budget
                continue

            if self._tokenizer_executor is None:
                instances, tokens_pushed = self._tokenize_source_to_budget(ds, target_tokens)
                prefill_items.extend((ds, instance) for instance in instances)
                self._token_credits[ds] = tokens_pushed - target_tokens
            else:
                source_targets.append((ds, target_tokens, budget, credit))

        if source_targets:
            prefill_items.extend(self._tokenize_sources_to_budget_parallel(source_targets))

        self._rng.shuffle(prefill_items)
        doc_lengths = [len(instance.tokens) for _, instance in prefill_items]
        for ds, instance in prefill_items:
            self.packer.prefill(ds, instance)

        inactive = 1 - self._active
        long_before = self.packer.skipped_long_docs
        seqs = self.packer.pack()
        with self._skipped_lock:
            skipped = dict(self._skipped)
        skipped["long"] = self.packer.skipped_long_docs - long_before
        stats = refill_stats(
            doc_lengths, skipped, seqs, self.packer.pending_lengths(), self.ds_budgets,
            self.seq_len, self.num_buffered_seq, time.perf_counter() - stats_start,
        )

        self._rng.shuffle(seqs)

        self._buffers[inactive] = seqs
        self._idxs[inactive] = 0
        self._stats[inactive] = stats

        if measure_first_refill:
            assert refill_start is not None
            self._first_refill_timed = True
            self._write_first_refill_timing(time.perf_counter() - refill_start)

    def _do_refill(self) -> None:
        """Background wrapper: catches exceptions for the prefetch thread."""
        try:
            self._refill()
        except BaseException as e:
            if not self._close_event.is_set():
                self._prefetch_error = e

    def _kick_prefetch(self) -> None:
        if self._prefetch_pending:
            raise RuntimeError("Dataloader prefetch is already pending")
        self._prefetch_error = None
        # Snapshot packer and streamer state BEFORE the prefill thread starts.
        self._inactive_packer_state = self.packer.get_state()
        self._inactive_start_state = {ds: st.get_state() for ds, st in self.streamers.items()}
        self._inactive_token_credits_state = dict(self._token_credits)
        self._inactive_consumed_state = copy.deepcopy(self._consumed)
        # the refill sets _inactive_rng_state to this when it starts, possibly after a get_state
        self._next_rng_state = self._rng.get_state()
        self._prefetch_pending = True
        if self._sync_refill:
            self._do_refill()
            return
        t = threading.Thread(target=self._do_refill, daemon=True)
        t.start()
        self._prefetch_thread = t

    def _wait_prefetch(self) -> None:
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
        self._prefetch_pending = False
        if self._prefetch_error is not None:
            raise RuntimeError("Prefetch thread failed") from self._prefetch_error

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def buffer_stats(self) -> Dict[str, float]:
        """refill_stats() of the buffer sequences are popped from; empty before the first refill."""
        with self._state_lock:
            return dict(self._stats[self._active])

    def pop_packed(self) -> PackedSeq:
        with self._state_lock:
            active = self._active
            idx = self._idxs[active]
            buf = self._buffers[active]
            if idx < len(buf):
                self._idxs[active] += 1
                return buf[idx]

        # Active slot exhausted: wait for prefetch, swap, start next prefetch.
        if not self._prefetch_pending:
            self._kick_prefetch()
        self._wait_prefetch()
        with self._state_lock:
            self._active_start_state = self._inactive_start_state
            self._active_rng_state = self._inactive_rng_state
            self._active_packer_state = self._inactive_packer_state
            self._active_token_credits_state = self._inactive_token_credits_state
            self._active_consumed_state = self._inactive_consumed_state
            self._base_popped_spans = {}
            self._active = 1 - self._active

            active = self._active
            idx = self._idxs[active]
            buf = self._buffers[active]
            if idx >= len(buf):
                raise RuntimeError("Refill did not produce enough tokens to pop a packed sequence.")
            self._idxs[active] += 1
            seq = buf[idx]

        self._kick_prefetch()
        return seq

    def get_state(self) -> Dict[str, Any]:
        # Checkpoint only describes the active slot.  The inactive prefetch slot
        # is a performance cache and is intentionally discarded on resume.
        with self._state_lock:
            state = copy.deepcopy({
                "active_start_state": self._active_start_state,
                "active_rng_state": self._active_rng_state,
                "active_packer_state": self._active_packer_state,
                "active_token_credits_state": self._active_token_credits_state,
                "active_consumed_state": self._active_consumed_state,
                "popping_idx": self._idxs[self._active],
                "popped_spans": self._popped_spans(),
                "ds_budgets": list(self.ds_budgets.items()),
            })
            if self.save_active_seqs and self._next_rng_state is not None:
                # the states _kick_prefetch captured for the pending refill (the refill does not change them)
                state["next_refill_state"] = copy.deepcopy({
                    "start_state": self._inactive_start_state,
                    "packer_state": self._inactive_packer_state,
                    "token_credits_state": self._inactive_token_credits_state,
                    "consumed_state": self._inactive_consumed_state,
                    "rng_state": self._next_rng_state,
                })
                state["active_seqs"] = encode_packed_seqs(self._buffers[self._active][state["popping_idx"]:])
                state["active_stats"] = dict(self._stats[self._active])
                state["fast_restore_key"] = self._fast_restore_key()
            return state

    def _fast_restore_key(self) -> Dict[str, Any]:
        # the saved sequences are valid only for the loader that packed them: sequence length, sources, their
        # weights, order and buffer size (ds_budgets), and packer
        return {
            "seq_len": self.seq_len,
            "ds_budgets": list(self.ds_budgets.items()),
            "packer": type(self.packer).__name__,
        }

    def _popped_spans(self) -> ConsumedSpans:
        """Token spans of the active slot's popped sequences: what the model trained on since its refill."""
        popped: ConsumedSpans = copy.deepcopy(self._base_popped_spans)
        active = self._active
        for seq in self._buffers[active][:self._idxs[active]]:
            if seq is None:
                continue
            for info in seq.src_infos or []:
                if info.token_end - info.token_start < 2:
                    continue  # a lone token at the sequence boundary: no next-token pair of this line
                line = (info.filename, info.line_num, info.repetition)
                popped.setdefault(info.dataset, {}).setdefault(line, []).append((info.token_start, info.token_end))
        return popped

    def _adapt_to_mix(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Fit a checkpoint to the current data mix; with the mix it was saved with, it is unchanged.

        The datasets named in drop_datasets are removed. A dropped dataset leaves three things in the state: its streamer position, its tokenized chunks
        pending in the packer (best-fit pending_chunks, simple-concat leftover_chunks) and its token credit.

        With any change of the mix (a dataset dropped or added, other weights, order or buffer size) the active
        slot is packed differently, so popping_idx no longer tells what was trained.
        The kept datasets' trained spans (popped_spans) are filtered out of the data instead: here from the
        pending chunks, and in the refills from the lines as they are read again. popping_idx restarts at 0.
        """
        start_state = state.get("active_start_state", {})
        missing = sorted(ds for ds in start_state if ds not in self.streamers)
        unnamed = [ds for ds in missing if ds not in self.drop_datasets]
        if unnamed:
            raise ValueError(
                f"Datasets {unnamed} are in the checkpoint but not in --data {sorted(self.streamers)}. "
                "Paths are compared as written: keep the checkpoint's spelling, or name the datasets in "
                "--dataloader.drop_datasets to discard their position"
            )
        budgets = list(self.ds_budgets.items())
        if not missing and state.get("ds_budgets", budgets) == budgets:
            return state
        if missing:
            logger.warning(f"resume: dropping datasets {missing}; their saved position and pending chunks are discarded")

        # trained spans the refills have not passed yet (an earlier mix change), then those of the active slot
        consumed = {ds: dict(lines) for ds, lines in state.get("active_consumed_state", {}).items() if ds in self.streamers}
        popping_idx = 0
        if "popped_spans" in state:
            for ds, lines in state["popped_spans"].items():
                if ds in self.streamers:
                    kept = consumed.setdefault(ds, {})
                    for line, spans in lines.items():
                        kept[line] = kept.get(line, []) + spans
        elif state.get("popping_idx", 0) > 0:
            popping_idx = state["popping_idx"]
            logger.warning(
                "resume: this checkpoint does not record which lines were trained, so some lines of the current "
                "buffer will be skipped or repeated. To avoid it, first resume with the old --data and save a "
                "checkpoint, then drop the datasets"
            )

        packer_state = dict(state.get("active_packer_state", {}))
        for key in ("pending_chunks", "leftover_chunks"):
            if key not in packer_state:
                continue
            chunks = []
            pending_lines = set()
            for chunk in packer_state[key]:
                info = chunk[2]
                if info.dataset not in self.streamers:
                    continue
                line = (info.filename, info.line_num, info.repetition)
                trained = consumed.get(info.dataset, {}).get(line)
                if trained is None:
                    chunks.append(chunk)
                else:
                    chunks.extend(untrained_chunks(chunk, trained))
                    pending_lines.add((info.dataset, line))
            # a pending line was read before this slot and is not read again
            for ds, line in pending_lines:
                del consumed[ds][line]
            packer_state[key] = chunks

        return {
            **state,
            "active_start_state": {ds: st for ds, st in start_state.items() if ds in self.streamers},
            "active_packer_state": packer_state,
            "active_token_credits_state": {
                ds: credit for ds, credit in state.get("active_token_credits_state", {}).items()
                if ds in self.streamers
            },
            "active_consumed_state": {ds: lines for ds, lines in consumed.items() if lines},
            "popping_idx": popping_idx,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        self._wait_prefetch()
        state = self._adapt_to_mix(state)
        if self.save_active_seqs and "active_seqs" in state and "next_refill_state" in state \
                and state.get("active_stats") \
                and state.get("fast_restore_key") == self._fast_restore_key():
            self._set_state_fast(state)
            return

        # 1. Restore streamers to the start of the active slot's data.
        for ds, st_state in state.get("active_start_state", {}).items():
            self.streamers[ds].set_state(st_state)
        # not the checkpoint's: it has no position for a dataset added since
        active_start_state = {ds: st.get_state() for ds, st in self.streamers.items()}
        self.streamer_iters = {ds: st.iter_raw() for ds, st in self.streamers.items()}

        # 2. Restore tokenized chunks left pending before this refill, along
        #    with source budget credits and the trained spans to filter out.
        self.packer.set_state(state.get("active_packer_state", {}))
        saved_credits = state.get("active_token_credits_state", {})
        self._token_credits = {ds: float(saved_credits.get(ds, 0.0)) for ds in self.streamers}
        self._consumed = copy.deepcopy(state.get("active_consumed_state", {}))

        # 3. Rebuild the active slot synchronously, using the saved RNG state
        #    so the shuffle produces the same popping order.
        self._refill(rng_state=state.get("active_rng_state"))
        with self._state_lock:
            self._active = 1 - self._active  # make the just-filled slot active
            self._active_start_state = active_start_state
            self._active_rng_state = state.get("active_rng_state")
            self._active_packer_state = state.get("active_packer_state", {})
            self._active_token_credits_state = state.get("active_token_credits_state", {})
            self._active_consumed_state = state.get("active_consumed_state", {})
            self._base_popped_spans = {}

            # 4. Restore exact popping position within the active slot.
            self._idxs[self._active] = state.get("popping_idx", 0)

        # 5. Kick prefetch for the next slot.
        self._kick_prefetch()

    def _set_state_fast(self, state: Dict[str, Any]) -> None:
        """set_state from the saved active sequences: the states after the rebuild set_state would run."""
        nxt = state["next_refill_state"]
        # 1. Streamers, pending chunks, credits, consumed spans and RNG as the next refill starts from them.
        for ds, st_state in nxt["start_state"].items():
            self.streamers[ds].set_state(st_state)
        self.streamer_iters = {ds: st.iter_raw() for ds, st in self.streamers.items()}
        self.packer.set_state(nxt["packer_state"])
        self._token_credits = {ds: float(nxt["token_credits_state"].get(ds, 0.0)) for ds in self.streamers}
        self._consumed = copy.deepcopy(nxt.get("consumed_state", {}))
        self._rng.set_state(nxt["rng_state"])

        # 2. The active slot: the sequences not popped yet, at their place in the slot.
        popping_idx = state.get("popping_idx", 0)
        seqs = [None] * popping_idx + decode_packed_seqs(state["active_seqs"])
        with self._state_lock:
            inactive = 1 - self._active
            self._buffers[inactive] = seqs
            self._stats[inactive] = dict(state["active_stats"])
            self._active = inactive
            self._active_start_state = state.get("active_start_state", {})
            self._active_rng_state = state.get("active_rng_state")
            self._active_packer_state = state.get("active_packer_state", {})
            self._active_token_credits_state = state.get("active_token_credits_state", {})
            self._active_consumed_state = copy.deepcopy(state.get("active_consumed_state", {}))
            self._base_popped_spans = copy.deepcopy(state.get("popped_spans", {}))
            self._idxs[self._active] = popping_idx

        # 3. Kick prefetch for the next slot, from the states of step 1.
        self._kick_prefetch()

    def close(self) -> None:
        """Stop all background threads cleanly before process exit."""
        self._close_event.set()
        if self._tokenizer_executor is not None:
            self._tokenizer_executor.shutdown(wait=True, cancel_futures=True)
            self._tokenizer_executor = None
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
        for st in self.streamers.values():
            st.close()
        if self._timing_fh is not None:
            self._timing_fh.close()
            self._timing_fh = None
