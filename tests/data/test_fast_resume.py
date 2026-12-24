"""Fast restore of the buffer assembler: the saved active sequences and next-refill state give the batches of an
uninterrupted run, over several refills after the checkpoint, at any point of a slot (and at its end), with the
refill inline or in its thread; a state without them (an older checkpoint) still restores by the rebuild."""
import copy
import json
import os

import numpy as np
import pytest

from xllm.data.buffer_assembler.buffer_assembler import decode_packed_seqs, encode_packed_seqs
from xllm.data.dataloader import MultiSourceDataLoader
from xllm.data.data_types import PackedSeq, SourceInfo

from tests.data.test_local_resume import _Tokenizer, _assert_batch_equal


def _build_loader(data_dir, packing_type, sync_refill, save_active_seqs=True):
    # 4 buffered sequences of 4 tokens: a refill every few batches, and enough tokens per refill for the simple
    # packer (with 2, a refill of this data can produce no sequence)
    loader = MultiSourceDataLoader(
        tokenizer=_Tokenizer(), data_mix_str=f"{data_dir}:1.0:text:text", seq_len=4, batch_size=1,
        num_buffered_seq=4, world_rank=0, world_size=1, packing_type=packing_type, num_workers=1,
        save_active_seqs=save_active_seqs,
    )
    loader.assembler._sync_refill = sync_refill
    return loader


def _write_data(data_dir, n_docs=200):
    with open(os.path.join(data_dir, "data.chunk0.jsonl"), "w", encoding="utf-8") as handle:
        for idx in range(n_docs):
            handle.write(json.dumps({"text": f"doc{idx:05d}" + "x" * (idx % 7)}) + "\n")


def _without_fast_restore(state):
    state = copy.deepcopy(state)
    state["assembler"].pop("active_seqs")
    state["assembler"].pop("next_refill_state")
    state["assembler"].pop("fast_restore_key", None)
    state["assembler"].pop("active_stats", None)
    return state


@pytest.mark.parametrize("sync_refill", [True, False])
@pytest.mark.parametrize("packing_type", ["simple", "bestfit"])
@pytest.mark.parametrize("n_before", range(10))
def test_fast_restore_matches_uninterrupted_run(tmp_path, n_before, packing_type, sync_refill):
    _write_data(str(tmp_path))
    loaders = []
    try:
        reference = _build_loader(str(tmp_path), packing_type, sync_refill)
        loaders.append(reference)
        for _ in range(n_before):
            next(reference)
        state = copy.deepcopy(reference.get_state())
        ref_stats = reference.buffer_stats()
        expected = [next(reference) for _ in range(10)]
        if n_before > 0:
            assert "active_seqs" in state["assembler"] and "next_refill_state" in state["assembler"]
            assert state["assembler"].get("active_stats") == ref_stats
        for restore_state in ([state, _without_fast_restore(state)] if n_before > 0 else [state]):
            restored = _build_loader(str(tmp_path), packing_type, sync_refill)
            loaders.append(restored)
            restored.set_state(copy.deepcopy(restore_state))
            if n_before > 0 and "active_stats" in restore_state["assembler"]:
                assert restored.buffer_stats() == ref_stats
            for expected_batch, actual_batch in zip(expected, [next(restored) for _ in range(10)]):
                _assert_batch_equal(expected_batch, actual_batch)
            # the state after the restore is again the uninterrupted run's
            again = restored.get_state()
            assert again["steps"] == reference.get_state()["steps"]
    finally:
        for loader in loaders:
            loader.close()


@pytest.mark.parametrize("change", ["seq_len", "data_mix"])
def test_a_loader_configured_differently_restores_by_the_rebuild(tmp_path, change):
    # the saved sequences were packed for the old seq_len / mix: the restore must re-pack them, as the rebuild does
    for name in ("a", "b"):
        os.makedirs(tmp_path / name)
        _write_data(str(tmp_path / name))

    def build(seq_len=4, mix="a:1.0", drop_datasets="", save_active_seqs=True):
        data_mix_str = ",".join(f"{tmp_path}/{part.split(':')[0]}:{part.split(':')[1]}:text:text" for part in mix.split(","))
        loader = MultiSourceDataLoader(
            tokenizer=_Tokenizer(), data_mix_str=data_mix_str, seq_len=seq_len, batch_size=1, num_buffered_seq=4,
            world_rank=0, world_size=1, packing_type="bestfit", num_workers=1,
            drop_datasets=drop_datasets, save_active_seqs=save_active_seqs,
        )
        loader.assembler._sync_refill = True
        loaders.append(loader)
        return loader

    loaders = []
    try:
        source = build()
        for _ in range(3):
            next(source)
        state = copy.deepcopy(source.get_state())
        new = dict(seq_len=8) if change == "seq_len" else dict(mix="a:0.5,b:0.5")
        batches = []
        for restore_state in (state, _without_fast_restore(state)):
            restored = build(**new)
            restored.set_state(copy.deepcopy(restore_state))
            batches.append([next(restored) for _ in range(6)])
        for fast, rebuilt in zip(*batches):
            _assert_batch_equal(rebuilt, fast)
    finally:
        for loader in loaders:
            loader.close()


def test_packed_seqs_round_trip():
    rng = np.random.default_rng(0)
    seqs = []
    for i in range(6):
        n = int(rng.integers(1, 9))
        seqs.append(PackedSeq(
            x=rng.integers(0, 250_000, n, dtype=np.int64),
            y=np.where(rng.random(n) < 0.3, -100, rng.integers(0, 250_000, n)).astype(np.int64),
            mask=(rng.random(n) < 0.8) if i % 2 else None,
            src_infos=[SourceInfo("ds", f"f{i}.jsonl", i)] if i % 3 else None,
            padding_count=i, has_truncation=bool(i % 2),
        ))
    # one value beyond int32 keeps that array int64
    seqs[0].x[0] = 2 ** 40
    enc = encode_packed_seqs(seqs)
    assert enc["x"].dtype == np.int64 and enc["y"].dtype == np.int32
    for a, b in zip(seqs, decode_packed_seqs(enc)):
        assert a.x.dtype == b.x.dtype and np.array_equal(a.x, b.x)
        assert a.y.dtype == b.y.dtype and np.array_equal(a.y, b.y)
        assert (a.mask is None) == (b.mask is None) and (a.mask is None or np.array_equal(a.mask, b.mask))
        assert (a.src_infos, a.padding_count, a.has_truncation) == (b.src_infos, b.padding_count, b.has_truncation)
    assert decode_packed_seqs(encode_packed_seqs([])) == []


def test_save_active_seqs_flag_defaults_off_and_falls_back_to_rebuild(tmp_path):
    _write_data(str(tmp_path))
    loaders = []
    try:
        default_loader = _build_loader(str(tmp_path), "bestfit", True, save_active_seqs=False)
        loaders.append(default_loader)
        for _ in range(3):
            next(default_loader)
        default_state = default_loader.get_state()
        assert "active_seqs" not in default_state["assembler"]
        assert "active_stats" not in default_state["assembler"]
        assert "next_refill_state" not in default_state["assembler"]
        assert "fast_restore_key" not in default_state["assembler"]

        fast_loader = _build_loader(str(tmp_path), "bestfit", True, save_active_seqs=True)
        loaders.append(fast_loader)
        for _ in range(3):
            next(fast_loader)
        fast_state = copy.deepcopy(fast_loader.get_state())
        expected = [next(fast_loader) for _ in range(6)]
        assert "active_seqs" in fast_state["assembler"]
        assert fast_state["assembler"]["active_stats"]

        # Missing active_stats (pre-#197 checkpoint) falls back to rebuild so buffer_stats() is non-empty.
        no_stats_state = copy.deepcopy(fast_state)
        no_stats_state["assembler"].pop("active_stats")
        legacy_restored = _build_loader(str(tmp_path), "bestfit", True, save_active_seqs=True)
        loaders.append(legacy_restored)
        legacy_restored.set_state(no_stats_state)
        assert legacy_restored.buffer_stats()
        assert all(s is not None for s in legacy_restored.assembler._buffers[legacy_restored.assembler._active])
        for exp, got in zip(expected, [next(legacy_restored) for _ in range(6)]):
            _assert_batch_equal(exp, got)

        # With save_active_seqs=False, resuming from a checkpoint that has active_seqs falls back to rebuild.
        rebuilt = _build_loader(str(tmp_path), "bestfit", True, save_active_seqs=False)
        loaders.append(rebuilt)
        rebuilt.set_state(copy.deepcopy(fast_state))
        # Rebuild populates all active-slot positions (no None placeholders before popping_idx).
        assert all(s is not None for s in rebuilt.assembler._buffers[rebuilt.assembler._active])
        for exp, got in zip(expected, [next(rebuilt) for _ in range(6)]):
            _assert_batch_equal(exp, got)
    finally:
        for loader in loaders:
            loader.close()


def test_fast_restore_then_checkpoint_then_drop_dataset_matches_rebuild(tmp_path):
    for name in ("a", "b"):
        os.makedirs(tmp_path / name)
        _write_data(str(tmp_path / name))

    loaders = []

    def build(mix="a:0.5,b:0.5", drop_datasets="", save_active_seqs=True):
        data_mix_str = ",".join(
            f"{tmp_path}/{part.split(':')[0]}:{part.split(':')[1]}:text:text" for part in mix.split(",")
        )
        loader = MultiSourceDataLoader(
            tokenizer=_Tokenizer(), data_mix_str=data_mix_str, seq_len=4, batch_size=1, num_buffered_seq=4,
            world_rank=0, world_size=1, packing_type="bestfit", num_workers=1,
            drop_datasets=drop_datasets, save_active_seqs=save_active_seqs,
        )
        loader.assembler._sync_refill = True
        loaders.append(loader)
        return loader

    try:
        src = build()
        next(src)
        s1 = copy.deepcopy(src.get_state())

        # Path A: fast-restore at step 1, step once more, save s2, then drop dataset b.
        fast = build(save_active_seqs=True)
        fast.set_state(copy.deepcopy(s1))
        next(fast)
        s2_fast = copy.deepcopy(fast.get_state())

        # Path B: rebuild at step 1, step once more, save s2, then drop dataset b.
        rebuilt = build(save_active_seqs=False)
        rebuilt.set_state(copy.deepcopy(s1))
        next(rebuilt)
        s2_rebuilt = copy.deepcopy(rebuilt.get_state())

        assert s2_fast["assembler"]["popped_spans"] == s2_rebuilt["assembler"]["popped_spans"]

        dropped_fast = build(mix="a:1.0", drop_datasets=f"{tmp_path}/b", save_active_seqs=True)
        dropped_fast.set_state(s2_fast)
        dropped_rebuilt = build(mix="a:1.0", drop_datasets=f"{tmp_path}/b", save_active_seqs=False)
        dropped_rebuilt.set_state(s2_rebuilt)
        for bf, br in zip([next(dropped_fast) for _ in range(6)], [next(dropped_rebuilt) for _ in range(6)]):
            _assert_batch_equal(br, bf)
    finally:
        for loader in loaders:
            loader.close()
