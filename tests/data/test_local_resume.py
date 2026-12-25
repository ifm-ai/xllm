import copy
import json
import os
import pickle
import tempfile
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from xllm.config import DataLoaderConfig
from xllm.data.build import build_data_loader
from xllm.data.buffer_assembler.packer.packer import BestFitPacker, SimpleConcatPacker
from xllm.data.dataloader import MultiSourceDataLoader
from xllm.data.data_types import PackedSeq


class _Tokenizer:
    bos_id = 1
    eos_id = 2
    pad_id = 0

    def encode(self, text, bos, eos):
        tokens = [10 + ord(char) % 100 for char in text]
        if bos:
            tokens.insert(0, self.bos_id)
        if eos:
            tokens.append(self.eos_id)
        return tokens


def _build_loader(data_dir, packing_type="bestfit"):
    loader = MultiSourceDataLoader(
        tokenizer=_Tokenizer(),
        data_mix_str=f"{data_dir}:1.0:text:text",
        seq_len=4,
        batch_size=1,
        num_buffered_seq=2,
        world_rank=0,
        world_size=1,
        packing_type=packing_type,
        num_workers=1,
    )
    loader.assembler._sync_refill = True
    return loader


@pytest.mark.parametrize("packing_type, packer_class", [
    ("simple", SimpleConcatPacker),
    ("bestfit", BestFitPacker),
])
def test_build_data_loader_selects_packing_type(tmp_path, packing_type, packer_class):
    (tmp_path / "data.chunk0.jsonl").write_text(
        json.dumps({"text": "abcdef"}) + "\n", encoding="utf-8"
    )
    cfg = SimpleNamespace(
        data=f"{tmp_path}:1.0:text:text",
        seq_len=4,
        batch_size=1,
        data_parallel_rank=0,
        data_parallel_size=1,
        context_parallel_size=1,
        dataloader=DataLoaderConfig(buffer_size=2, packing_type=packing_type),
    )
    loader = build_data_loader(_Tokenizer(), cfg)
    try:
        assert isinstance(loader.packer, packer_class)
        batch = next(loader)
        assert batch.x.shape == batch.y.shape == batch.mask.shape == (1, 4)
    finally:
        loader.close()


@pytest.mark.parametrize("packing_type", ["best_fit", "unknown"])
def test_invalid_packing_type_reports_supported_names(tmp_path, packing_type):
    with pytest.raises(ValueError, match="Supported: 'simple', 'bestfit'"):
        _build_loader(tmp_path, packing_type=packing_type)


@pytest.mark.parametrize("overrides", [
    {},
    dict(buffer_size=7, num_workers=2, packing_type="bestfit",
         skip_long_docs=True, max_consecutive_skips=23, drop_datasets="/data/old"),
])
def test_build_data_loader_preserves_config_values(monkeypatch, overrides):
    import xllm.data.build as build_module

    data_cfg = DataLoaderConfig(**overrides)
    cfg = SimpleNamespace(
        data="/data/text:1:text:text", seq_len=8, batch_size=2,
        data_parallel_rank=1, data_parallel_size=4, context_parallel_size=2, dataloader=data_cfg,
    )
    monkeypatch.setattr(build_module, "MultiSourceDataLoader", lambda **kwargs: kwargs)
    tokenizer = _Tokenizer()
    kwargs = build_data_loader(tokenizer, cfg)
    assert kwargs == dict(
        tokenizer=tokenizer, data_mix_str=cfg.data, seq_len=8, batch_size=2,
        num_buffered_seq=data_cfg.buffer_size, world_rank=1, world_size=4,
        packing_type=data_cfg.packing_type, num_workers=data_cfg.num_workers,
        max_consecutive_skips=data_cfg.max_consecutive_skips,
        skip_long_docs=data_cfg.skip_long_docs, drop_datasets=data_cfg.drop_datasets, context_parallel_size=2,
    )


@pytest.mark.parametrize("value, expected", [("false", False), ("true", True)])
def test_dataloader_cli_parses_boolean(value, expected):
    parser = DataLoaderConfig.to_cli()
    cfg = DataLoaderConfig.from_cli(vars(parser.parse_args([
        "--packing_type", "bestfit", "--skip_long_docs", value,
    ])))
    assert cfg.packing_type == "bestfit"
    assert cfg.skip_long_docs is expected


def _assert_batch_equal(expected, actual):
    assert np.array_equal(expected.x, actual.x)
    assert np.array_equal(expected.y, actual.y)
    if expected.mask is None or actual.mask is None:
        assert expected.mask is actual.mask
    else:
        assert np.array_equal(expected.mask, actual.mask)
    assert expected.src_infos == actual.src_infos


def test_pretraining_batch_materializes_all_true_token_mask():
    loader = MultiSourceDataLoader.__new__(MultiSourceDataLoader)
    loader.seq_len = 4
    loader.batch_size = 1
    loader.context_parallel_size = 1
    loader.tokenizer = None
    loader._steps = 0
    packed = PackedSeq(
        x=np.array([1, 2, 3, 4], dtype=np.int64),
        y=np.array([2, 3, 4, 5], dtype=np.int64),
    )
    loader.assembler = type("Assembler", (), {"pop_packed": lambda self: packed})()

    batch = next(loader)

    assert batch.mask is not None
    assert batch.mask.dtype == np.bool_
    assert batch.mask.shape == batch.y.shape
    assert batch.mask.all()


def test_resume_replays_refill_with_tokenized_pending_chunks():
    with tempfile.TemporaryDirectory() as data_dir:
        data_path = os.path.join(data_dir, "data.chunk0.jsonl")
        with open(data_path, "w", encoding="utf-8") as handle:
            for _ in range(32):
                handle.write(json.dumps({"text": "abcdef"}) + "\n")

        loader = _build_loader(data_dir)
        restored = None
        try:
            for _ in range(3):
                next(loader)

            state = copy.deepcopy(loader.get_state())
            pending = state["assembler"]["active_packer_state"]["pending_chunks"]
            assert pending
            assert isinstance(pending[0][0], list)

            expected = [next(loader) for _ in range(4)]

            restored = _build_loader(data_dir)
            restored.set_state(state)
            actual = [next(restored) for _ in range(4)]

            for expected_batch, actual_batch in zip(expected, actual):
                _assert_batch_equal(expected_batch, actual_batch)
        finally:
            loader.close()
            if restored is not None:
                restored.close()


def test_sync_refill_does_not_overwrite_ready_buffer():
    with tempfile.TemporaryDirectory() as data_dir:
        data_path = os.path.join(data_dir, "data.chunk0.jsonl")
        with open(data_path, "w", encoding="utf-8") as handle:
            for idx in range(32):
                handle.write(json.dumps({"text": f"{idx:06d}"}) + "\n")

        sync_loader = _build_loader(data_dir)
        async_loader = _build_loader(data_dir)
        async_loader.assembler._sync_refill = False
        try:
            for _ in range(8):
                _assert_batch_equal(next(async_loader), next(sync_loader))
        finally:
            sync_loader.close()
            async_loader.close()


def test_only_first_refill_total_time_is_logged():
    old_enabled = os.environ.get("XLLM_LOG_DATALOADER_TIMING")
    old_dir = os.environ.get("XLLM_DATALOADER_TIMING_DIR")
    with tempfile.TemporaryDirectory() as root:
        data_dir = os.path.join(root, "data")
        timing_dir = os.path.join(root, "timing")
        os.makedirs(data_dir)
        data_path = os.path.join(data_dir, "data.chunk0.jsonl")
        with open(data_path, "w", encoding="utf-8") as handle:
            for idx in range(32):
                handle.write(json.dumps({"text": f"{idx:06d}"}) + "\n")

        os.environ["XLLM_LOG_DATALOADER_TIMING"] = "1"
        os.environ["XLLM_DATALOADER_TIMING_DIR"] = timing_dir
        loader = None
        try:
            loader = _build_loader(data_dir)
            for _ in range(8):
                next(loader)
        finally:
            if loader is not None:
                loader.close()
            if old_enabled is None:
                os.environ.pop("XLLM_LOG_DATALOADER_TIMING", None)
            else:
                os.environ["XLLM_LOG_DATALOADER_TIMING"] = old_enabled
            if old_dir is None:
                os.environ.pop("XLLM_DATALOADER_TIMING_DIR", None)
            else:
                os.environ["XLLM_DATALOADER_TIMING_DIR"] = old_dir

        with open(os.path.join(timing_dir, "rank_00000.jsonl"), encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]

    assert len(records) == 1
    assert set(records[0]) == {
        "event",
        "loader",
        "total_seconds",
        "num_tokenizer_workers",
        "world_rank",
        "world_size",
    }
    assert records[0]["event"] == "first_refill"
    assert records[0]["total_seconds"] >= 0


def test_a_restore_reuses_cached_refills_and_gives_the_same_batches(tmp_path):
    from xllm.data.buffer_assembler.refill_cache import RefillCache

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with open(data_dir / "data.chunk0.jsonl", "w", encoding="utf-8") as handle:
        for i in range(64):
            handle.write(json.dumps({"text": "abcdefghij"[: 3 + i % 7] * (1 + i % 3)}) + "\n")
    cache = tmp_path / "cache"

    def build():
        loader = _build_loader(str(data_dir))
        loader.assembler.refill_cache = RefillCache(cache, keep=100)  # buffers of 2 sequences: one refill per batch
        packs = []
        pack = loader.assembler.packer.pack
        loader.assembler.packer.pack = lambda: packs.append(1) or pack()  # counts the refills computed
        return loader, packs

    loader, computed = build()
    restored = plain = None
    try:
        for _ in range(5):
            next(loader)
        state = copy.deepcopy(loader.get_state())
        expected = [next(loader) for _ in range(8)]
        assert computed and len(list(cache.glob("refill_*.pkl"))) == len(computed)

        restored, recomputed = build()
        restored.set_state(state)
        actual = [next(restored) for _ in range(8)]
        for expected_batch, actual_batch in zip(expected, actual):
            _assert_batch_equal(expected_batch, actual_batch)
        assert not recomputed  # every refill on the way was taken from the cache

        plain = _build_loader(str(data_dir))  # without the cache: the same batches
        plain.set_state(state)
        for expected_batch in expected:
            _assert_batch_equal(expected_batch, next(plain))
    finally:
        for x in (loader, restored, plain):
            if x is not None:
                x.close()


def test_the_refill_cache_keeps_the_newest_and_treats_a_torn_file_as_a_miss(tmp_path):
    from xllm.data.buffer_assembler.refill_cache import RefillCache

    cache = RefillCache(tmp_path, keep=2)
    shared = [1, 2]
    a, b = {"x": [shared, shared]}, {"x": [[1, 2], [1, 2]]}  # equal values, one with a shared object
    assert cache.key(a) == cache.key(b) != cache.key({"x": [[1, 2], [1, 3]]})
    keys = [cache.key({"n": i}) for i in range(3)]
    for i, k in enumerate(keys):
        cache.save(k, {"n": i})
        os.utime(cache._path(k), (i, i))  # distinct ages
    assert cache.load(keys[0]) is None and cache.load(keys[2]) == {"n": 2}
    cache._path(keys[2]).write_bytes(b"torn")
    assert cache.load(keys[2]) is None


# sizes and step counts at which the saved packer state holds chunks of the dropped dataset that the
# rebuilt slot would pack again when restored unfiltered
@pytest.mark.parametrize("packing_type, dropped_len, steps, chunks_key", [
    ("bestfit", 9, 3, "pending_chunks"),
    ("simple", 6, 4, "leftover_chunks"),
])
def test_resume_drops_every_trace_of_a_dataset_removed_from_the_mix(packing_type, dropped_len, steps, chunks_key):
    with tempfile.TemporaryDirectory() as root:
        kept, dropped = os.path.join(root, "kept"), os.path.join(root, "dropped")
        for d, length in ((kept, 6), (dropped, dropped_len)):
            os.makedirs(d)
            with open(os.path.join(d, "data.chunk0.jsonl"), "w", encoding="utf-8") as handle:
                for i in range(64):
                    handle.write(json.dumps({"text": (chr(97 + i % 26) * length)}) + "\n")

        def build(mix, drop_datasets=""):
            loader = MultiSourceDataLoader(
                tokenizer=_Tokenizer(), data_mix_str=mix, seq_len=4, batch_size=1, num_buffered_seq=2,
                world_rank=0, world_size=1, packing_type=packing_type, num_workers=1, drop_datasets=drop_datasets,
            )
            loader.assembler._sync_refill = True
            return loader

        loader = build(f"{kept}:0.5:text:text,{dropped}:0.5:text:text")
        restored = None
        try:
            for _ in range(steps):
                next(loader)
            state = copy.deepcopy(loader.get_state())
            saved = state["assembler"]
            # the checkpoint holds the dropped dataset's position, pending chunks and credit
            assert dropped in saved["active_start_state"]
            assert any(c[2].dataset == dropped for c in saved["active_packer_state"][chunks_key])
            assert dropped in saved["active_token_credits_state"]
            kept_pending = {c[2].line_num for c in saved["active_packer_state"][chunks_key] if c[2].dataset == kept}
            kept_line = saved["active_start_state"][kept]["data_iterator"]["reader"]["line_num"]

            restored = build(f"{kept}:1.0:text:text", drop_datasets=dropped)
            restored.set_state(state)
            resumed = restored.assembler.get_state()
            assert list(resumed["active_start_state"]) == [kept]
            assert resumed["active_start_state"][kept] == saved["active_start_state"][kept]
            assert all(c[2].dataset == kept for c in resumed["active_packer_state"][chunks_key])
            assert list(resumed["active_token_credits_state"]) == [kept]

            seen = []
            for _ in range(8):
                for seq_infos in next(restored).src_infos:
                    seen.extend(seq_infos)
            assert seen and all(info.dataset == kept for info in seen)
            # the kept dataset continues from its saved position: its pending chunks, then lines at or after it
            assert all(info.line_num >= kept_line or info.line_num in kept_pending for info in seen)
            assert max(info.line_num for info in seen) > kept_line
        finally:
            loader.close()
            if restored is not None:
                restored.close()


_LINE = 1000  # ids per line in _IdTokenizer
_DATASET = 1000 * _LINE


class _IdTokenizer:
    """Every token id is unique to its (dataset, line, position), so batches show exactly what was trained."""
    bos_id = 1

    def encode(self, text, bos, eos):
        dataset, line, length = map(int, text.split())
        start = (dataset + 1) * _DATASET + line * _LINE
        return list(range(start, start + length))


# mostly documents that share a sequence, some split across several (seq_len is 8)
_LENGTHS = [(7 * i) % 11 + 3 + 20 * (i % 9 == 0) for i in range(300)]


def _write_id_datasets(root, n):
    paths = []
    for d in range(n):
        path = root / f"ds{d}"
        path.mkdir()
        (path / "data.chunk0.jsonl").write_text(
            "".join(json.dumps({"text": f"{d} {i} {length}"}) + "\n" for i, length in enumerate(_LENGTHS)),
            encoding="utf-8",
        )
        paths.append(str(path))
    return paths


def _id_loader(mix, packing_type, state=None, num_buffered_seq=16, **kwargs):
    loader = MultiSourceDataLoader(
        tokenizer=_IdTokenizer(), data_mix_str=",".join(f"{path}:{weight}:text:text" for path, weight in mix.items()),
        seq_len=8, batch_size=1, num_buffered_seq=num_buffered_seq, world_rank=0, world_size=1, packing_type=packing_type, **kwargs,
    )
    loader.assembler._sync_refill = True
    if state is not None:
        loader.set_state(state)
    return loader


def _save_and_close(loader):
    state = pickle.loads(pickle.dumps(loader.get_state()))
    loader.close()
    return state


def _pairs(x, y, mask):
    """The next-token pairs a batch trains, each named by its first token."""
    assert np.array_equal(y[mask], x[mask] + 1)
    return Counter(x[mask].tolist())


def _train(loader, steps, trained):
    for _ in range(steps):
        batch = next(loader)
        trained.update(_pairs(batch.x, batch.y, batch.mask))


def _assert_nothing_lost_or_repeated(loader, trained, path, dataset):
    """Pairs trained + pairs still in the loader == pairs of the lines the streamer has read, each counted once."""
    assembler = loader.assembler
    assert not any(assembler._consumed.values())  # the refills are past every line the filter holds
    have = Counter(trained)
    active = assembler._active
    for seq in assembler._buffers[active][assembler._idxs[active]:] + assembler._buffers[1 - active]:
        have.update(_pairs(seq.x, seq.y, np.ones(8, bool) if seq.mask is None else seq.mask))
    for chunks in loader.packer.get_state().values():
        for tokens, _, _ in chunks:
            have.update(tokens[:-1])
    have = Counter({pair: n for pair, n in have.items() if pair // _DATASET == dataset + 1})

    iterator = loader.streamers[path].data_iterator
    assert iterator.repetition == 0
    read = Counter()
    for i, length in enumerate(_LENGTHS[:iterator.reader.line_num]):
        start = (dataset + 1) * _DATASET + i * _LINE
        read.update(range(start, start + length - 1))
    assert have - read == Counter(), "repeated"
    assert read - have == Counter(), "lost"


@pytest.mark.parametrize("packing_type", ["simple", "bestfit"])
# steps into the run at the drop: at the start, inside and at the end of a buffer, and later buffers
@pytest.mark.parametrize("steps", [1, 8, 16, 22, 40])
# 0.2: the kept dataset reads less per refill than before, so later refills still meet lines already trained
@pytest.mark.parametrize("kept_weight", [1.0, 0.2])
def test_drop_neither_loses_nor_repeats_tokens(tmp_path, packing_type, steps, kept_weight):
    kept, dropped, added = _write_id_datasets(tmp_path, 3)
    trained = Counter()
    loader = _id_loader({kept: 0.5, dropped: 0.5}, packing_type)
    _train(loader, steps, trained)

    mix = {kept: 1.0} if kept_weight == 1.0 else {kept: kept_weight, added: 1 - kept_weight}
    loader = _id_loader(mix, packing_type, _save_and_close(loader), drop_datasets=dropped)
    # resume again inside the rebuilt buffer; the option may stay although the checkpoint no longer has the dataset
    _train(loader, 5, trained)
    state = pickle.loads(pickle.dumps(loader.get_state()))
    expected = [next(loader) for _ in range(40)]
    loader.close()
    loader = _id_loader(mix, packing_type, state, drop_datasets=dropped)
    for batch in expected:
        actual = next(loader)
        _assert_batch_equal(batch, actual)
        trained.update(_pairs(actual.x, actual.y, actual.mask))
    _train(loader, 60, trained)
    try:
        _assert_nothing_lost_or_repeated(loader, trained, kept, 0)
    finally:
        loader.close()


@pytest.mark.parametrize("packing_type", ["simple", "bestfit"])
@pytest.mark.parametrize("change", ["reweight", "add", "reorder", "buffer_size"])
def test_mix_change_neither_loses_nor_repeats_tokens(tmp_path, packing_type, change):
    first, second, added = _write_id_datasets(tmp_path, 3)
    trained = Counter()
    loader = _id_loader({first: 0.5, second: 0.5}, packing_type)
    _train(loader, 22, trained)
    mix = {
        "reweight": {first: 0.8, second: 0.2},
        "add": {first: 0.3, second: 0.3, added: 0.4},
        "reorder": {second: 0.5, first: 0.5},
        "buffer_size": {first: 0.5, second: 0.5},
    }[change]
    kwargs = {"num_buffered_seq": 24} if change == "buffer_size" else {}
    loader = _id_loader(mix, packing_type, _save_and_close(loader), **kwargs)
    _train(loader, 60, trained)
    try:
        _assert_nothing_lost_or_repeated(loader, trained, first, 0)
        _assert_nothing_lost_or_repeated(loader, trained, second, 1)
    finally:
        loader.close()


@pytest.mark.parametrize("packing_type", ["simple", "bestfit"])
def test_second_drop_inside_the_rebuilt_buffer(tmp_path, packing_type):
    kept, first, added = _write_id_datasets(tmp_path, 3)
    trained = Counter()
    loader = _id_loader({kept: 0.5, first: 0.5}, packing_type)
    _train(loader, 24, trained)
    loader = _id_loader({kept: 0.5, added: 0.5}, packing_type, _save_and_close(loader), drop_datasets=first)
    _train(loader, 6, trained)
    loader = _id_loader({kept: 1.0}, packing_type, _save_and_close(loader), drop_datasets=f"{first}, {added}")
    _train(loader, 40, trained)
    try:
        _assert_nothing_lost_or_repeated(loader, trained, kept, 0)
    finally:
        loader.close()


def test_missing_dataset_fails_unless_named_in_drop_datasets(tmp_path):
    kept, other = _write_id_datasets(tmp_path, 2)
    loader = _id_loader({kept: 0.5, other: 0.5}, "bestfit")
    next(loader)
    state = _save_and_close(loader)

    # the same directory spelled differently must not restart from line 0
    with pytest.raises(ValueError, match="not in --data"):
        _id_loader({kept: 0.5, other + "/": 0.5}, "bestfit", state)
    with pytest.raises(ValueError, match="not in --data"):
        _id_loader({kept: 1.0}, "bestfit", state, drop_datasets=other + "/")
    with pytest.raises(ValueError, match="in both"):
        _id_loader({kept: 0.5, other: 0.5}, "bestfit", drop_datasets=other)


def test_drop_from_a_checkpoint_without_popped_spans(tmp_path, caplog):
    kept, dropped = _write_id_datasets(tmp_path, 2)
    loader = _id_loader({kept: 0.5, dropped: 0.5}, "bestfit")
    _train(loader, 5, Counter())
    state = _save_and_close(loader)
    del state["assembler"]["popped_spans"], state["assembler"]["active_consumed_state"]

    loader = _id_loader({kept: 1.0}, "bestfit", state, drop_datasets=dropped)
    try:
        assert "does not record which lines were trained" in caplog.text
        assert loader.get_state()["assembler"]["popping_idx"] == 5
        next(loader)
    finally:
        loader.close()
