import json

import numpy as np
import pytest

from xllm.data.data_types import PackedSeq, SourceInfo
from xllm.data.dataloader import MultiSourceDataLoader
from xllm.metrics.data import attention_work, batch_attention_work, data_metrics, refill_stats, step_imbalance

EOS = 2


def test_attention_work_counts_keys_per_document():
    # documents of 3 and 5 tokens: queries see 1, 2, 3 and 1..5 keys, 21 of the 36 one document would see
    x = np.array([7, 7, EOS, 7, 7, 7, 7, 7])
    work, imbalance, segments = attention_work(x, EOS, cp_size=2)
    assert work == pytest.approx(21 / 36) and segments == 2
    assert imbalance == pytest.approx(14 / 10.5)  # slices see 1+2+3+1 and 2+3+4+5 keys

    work, imbalance, segments = attention_work(np.full(8, 7), EOS, cp_size=2)
    assert work == 1.0 and segments == 1
    assert imbalance == pytest.approx(26 / 18)  # one document: the later slice sees more keys

    assert attention_work(x, EOS, cp_size=1)[1] == 1.0
    assert attention_work(x, None) == (-1.0, -1.0, -1)


def test_batch_attention_work_sums_cp_slices_across_batch():
    # seq1 slices (cp=2): [1+2+3+1, 2+3+4+5] = [7, 14] (ratio 14 / 10.5 = 4/3)
    # seq2 slices (cp=2): [1+2+3+4, 1+2+1+2] = [10, 6] (ratio 10 / 8 = 1.25)
    # summed across batch: [17, 20] (ratio 20 / 18.5, lower than either sequence's max)
    seq1 = np.array([7, 7, EOS, 7, 7, 7, 7, 7])
    seq2 = np.array([7, 7, 7, EOS, 7, EOS, 7, 7])
    work, imbalance, segments = batch_attention_work([seq1, seq2], EOS, cp_size=2)
    assert work == pytest.approx((21 + 16) / 36)
    assert imbalance == pytest.approx(20 / 18.5)
    assert segments == 5
    assert batch_attention_work([seq1, seq2], None, cp_size=2) == (-1.0, -1.0, -1)


def test_step_imbalance_compares_the_busiest_rank_per_step():
    assert step_imbalance([4.0, 1.0], [2.0, 1.0]) == pytest.approx(1.5)


def test_data_metrics_reduce_over_ranks():
    ranks = [
        ({"buffer fill": 0.9, "pending ratio": 0.1, "docs read": 10.0}, [0.2, 0.5], [1.0, 1.2], [100, 300]),
        ({"buffer fill": 0.7, "pending ratio": 0.3, "docs read": 30.0}, [0.6, 0.1], [1.1, 1.0], [200, 50]),
    ]
    calls = [[] for _ in ranks]

    def fake_rank(r):
        # each rank's call k is reduced with the other ranks' call k
        def all_reduce(values, op):
            calls[r].append(values)
            k = len(calls[r]) - 1
            peers = np.array([calls[q][k] if q <= r else None for q in range(len(ranks))][: r + 1], dtype=float)
            return list({"mean": np.mean, "max": np.max, "min": np.min}[op](peers, axis=0))
        return all_reduce

    data_metrics(*ranks[0], fake_rank(0))  # records rank 0's calls
    metrics = data_metrics(*ranks[1], fake_rank(1))
    assert len(calls[0]) == 3 and len(calls[1]) == 3  # batched into mean, max, min
    assert metrics["buffer fill"] == pytest.approx(0.8) and metrics["buffer fill (min)"] == 0.7
    assert metrics["pending ratio (max)"] == 0.3 and "docs read (max)" not in metrics
    assert metrics["attn work"] == pytest.approx(np.mean([0.4, 0.3]))
    assert metrics["dp attn imbalance"] == pytest.approx(np.mean([0.6 / 0.4, 0.5 / 0.3]))
    assert metrics["cp attn imbalance (max)"] == 1.2
    assert metrics["segments per step"] == pytest.approx(np.mean([200, 125])) and metrics["segments per step (max)"] == 300


def _seq(pieces, padding=0):
    infos = [SourceInfo(dataset=ds, filename="f", line_num=0, token_start=a, token_end=b) for ds, a, b in pieces]
    return PackedSeq(x=np.zeros(8, np.int64), y=np.zeros(8, np.int64), src_infos=infos, padding_count=padding)


def test_refill_stats():
    seqs = [
        _seq([("a", 0, 9)]),                  # one whole document
        _seq([("a", 0, 5), ("b", 4, 8)], 1),  # a document and the end of one cut before
    ]
    stats = refill_stats(
        doc_lengths=[9, 5, 8, 20, 100], skipped={"invalid": 1, "long": 0}, seqs=seqs, pending_lengths=[6, 4],
        budgets={"a": 3.0, "b": 1.0}, seq_len=8, num_buffered_seq=4, seconds=0.5,
    )
    assert stats["buffer fill"] == 0.5
    assert stats["pending ratio"] == 10 / 32
    assert stats["docs read"] == 5
    assert stats["doc len max"] == 100
    assert stats["docs > seq_len"] == 3 / 5 and stats["docs > seq_len/2"] == 1.0
    assert stats["docs < 32 (docs)"] == 4 / 5 and stats["docs < 32 (tokens)"] == 42 / 142
    assert stats["docs < 64 (tokens)"] == 42 / 142 and stats["docs < 128 (docs)"] == 1.0
    assert "docs < 512 (docs)" not in stats
    assert stats["skipped invalid"] == 1 / 6 and stats["skipped long"] == 0
    assert stats["single-doc seqs"] == 0.5
    assert stats["continued docs"] == 1 / 3
    assert stats["buffer padding"] == 1 / 16
    assert stats["mix deviation"] == pytest.approx(0.5 * (abs(14 / 18 - 0.75) + abs(4 / 18 - 0.25)))
    assert stats["pending chunks"] == 2 and stats["pending len max"] == 6

    # "long" docs are already in doc_lengths (dropped in BestFitPacker), so they must not inflate records
    long_stats = refill_stats(
        doc_lengths=[9, 20, 100], skipped={"invalid": 1, "long": 2}, seqs=seqs, pending_lengths=[],
        budgets={"a": 3.0, "b": 1.0}, seq_len=8, num_buffered_seq=4, seconds=0.5,
    )
    assert long_stats["skipped invalid"] == pytest.approx(1 / 4)
    assert long_stats["skipped long"] == pytest.approx(2 / 4)

    all_long = refill_stats(
        doc_lengths=[20, 100], skipped={"invalid": 0, "long": 2}, seqs=[], pending_lengths=[],
        budgets={"a": 1.0}, seq_len=8, num_buffered_seq=4, seconds=0.1,
    )
    assert all_long["skipped long"] == pytest.approx(1.0)

    # the same keys for any refill: every rank reduces them in one call
    empty = refill_stats([], {"invalid": 0, "long": 0}, [], [], {"a": 1.0}, 8, 4, 0.0)
    assert empty.keys() == stats.keys()


class _EosTokenizer:
    """A document of n tokens: BOS, n - 2 ids unique to its line, EOS."""
    bos_id = 1
    eos_id = EOS

    def encode(self, text, bos, eos):
        line, length = map(int, text.split())
        return [1] + list(range(1000 * line + 10, 1000 * line + 8 + length)) + [EOS]


def _loader(tmp_path, name, lengths, **kwargs):
    path = tmp_path / name
    path.mkdir()
    (path / "data.chunk0.jsonl").write_text(
        "".join(json.dumps({"text": f"{i} {n}"}) + "\n" for i, n in enumerate(lengths)), encoding="utf-8",
    )
    loader = MultiSourceDataLoader(
        tokenizer=_EosTokenizer(), data_mix_str=f"{path}:1:text:text", seq_len=8, batch_size=1, num_buffered_seq=16,
        world_rank=0, world_size=1, packing_type="bestfit", **kwargs,
    )
    loader.assembler._sync_refill = True
    return loader


def _per_buffer(loader, buffers):
    """buffer_stats() of each buffer, read from its first batch."""
    stats = []
    while len(stats) < buffers:
        before = loader.assembler._active
        next(loader)
        if not stats or loader.assembler._active != before:
            stats.append(loader.buffer_stats())
    return stats


def test_buffer_stats_show_a_growing_backlog(tmp_path):
    # seq_len 8: a 6-token document fills a sequence only with a 3-token one, so every refill leaves one 6 behind
    backlog = _loader(tmp_path, "backlog", [6, 6, 3] * 400)
    clean = _loader(tmp_path, "clean", [3] * 1200)
    try:
        grows, stays = _per_buffer(backlog, 6), _per_buffer(clean, 6)
    finally:
        backlog.close()
        clean.close()
    pending = [s["pending ratio"] for s in grows]
    assert all(a < b for a, b in zip(pending, pending[1:])) and pending[-1] > 1
    assert all(s["buffer fill"] < 1 for s in grows)
    # 3 documents of 3 tokens fill a sequence with seq_len + 1 = 9 tokens, so a budget of 16 x 8 tokens gives 14
    assert all(s["buffer fill"] >= 14 / 16 and s["pending ratio"] < 0.1 for s in stays)
    assert all(s["single-doc seqs"] == 0 and s["docs per seq p50"] == 3 for s in stays)


def test_buffer_stats_count_skipped_records(tmp_path):
    loader = _loader(tmp_path, "skips", [3] * 1200)
    streamer = next(iter(loader.streamers.values()))
    build = streamer.build_features
    streamer.build_features = lambda raw: None if raw.line_num % 4 == 0 else build(raw)
    try:
        stats = _per_buffer(loader, 3)
    finally:
        loader.close()
    assert all(s["skipped invalid"] == pytest.approx(0.25, abs=0.05) for s in stats[1:])


def test_batch_attention_work(tmp_path):
    loader = _loader(tmp_path, "attn", [3] * 1200, context_parallel_size=2)
    try:
        batch = next(loader)
    finally:
        loader.close()
    # three 3-token documents fill a sequence (8 + 1 tokens); x holds 3, 3 and 2 of them: 15 of 36 key visits
    assert batch.attn_work == pytest.approx(15 / 36)
    assert batch.cp_imbalance == pytest.approx(8 / 7.5)  # slices see 1+2+3+1 and 2+3+1+2 keys
    assert batch.segments == 3
