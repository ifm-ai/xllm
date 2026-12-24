"""Data metrics: what each buffer is made of, how well it was packed, and how evenly it loads the attention.

Two kinds of measurement feed the "data" logger:

* refill_stats() runs once per refill, in the refill thread, over everything that refill touched: the documents
  read, the sequences packed from them and the chunks left unpacked for the next refill. The result describes
  the buffer that batches are currently drawn from (BufferAssembler.buffer_stats()).
* attention_work() runs once per packed sequence, when a batch is assembled. It estimates how much causal
  attention the sequence costs and how that cost splits over context-parallel ranks.

data_metrics() reduces both over all ranks every log_freq steps.

What the metrics are for:

* Backlog and starvation (buffer fill, pending ratio, refill seconds): whether packing keeps up with reading, and
  whether the GPUs may wait for the next buffer.
* Packing quality (buffer padding, docs per seq, single-doc seqs, continued docs): how documents were placed into
  sequences, for comparing packing types such as bestfit and hybrid.
* Data shape and loss (doc len, docs < T, docs > seq_len, skipped): what the sources deliver, and what a minimum
  document length (min_doc_tokens) would remove.
* Mix (mix deviation): whether the packed tokens follow the source weights.
* Attention balance (attn work, dp/cp attn imbalance, segments per step): whether some ranks do much more attention
  than others in a step, which makes every rank wait, and how many segments the varlen kernels see.
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from xllm.data.data_types import PackedSeq

# documents shorter than these many tokens: candidates for a minimum document length (min_doc_tokens)
SHORT_DOC_THRESHOLDS = (32, 64, 128)


def _quantiles(prefix: str, values: Sequence[int], stats: Dict[str, float]) -> None:
    """Add min, mean, p10, p50, p90, p99 and max of values to stats, as "<prefix> min" and so on.

    Percentiles describe a distribution better than min and max alone: the shortest document is almost always a
    couple of tokens and the longest is often capped, so p10/p90/p99 are where changes show. An empty input gives
    zeros, so the keys exist for every refill.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(1)
    stats[f"{prefix} min"] = float(arr.min())
    stats[f"{prefix} mean"] = float(arr.mean())
    for q in (10, 50, 90, 99):
        stats[f"{prefix} p{q}"] = float(np.percentile(arr, q))
    stats[f"{prefix} max"] = float(arr.max())


def refill_stats(
    doc_lengths: Sequence[int],
    skipped: Dict[str, int],
    seqs: List[PackedSeq],
    pending_lengths: Sequence[int],
    budgets: Dict[str, float],
    seq_len: int,
    num_buffered_seq: int,
    seconds: float,
) -> Dict[str, float]:
    """Metrics of one refill: the documents it read, the buffer it packed and the backlog it left.

    Args:
        doc_lengths     : tokens of each document read in this refill, as tokenized (BOS and EOS included)
        skipped         : records dropped while reading, by reason ("invalid", "long")
        seqs            : the sequences packed into the buffer
        pending_lengths : tokens of each chunk left unpacked, carried into the next refill
        budgets         : tokens each source is to read per refill, from its weight
        seq_len         : tokens per sequence
        num_buffered_seq: buffer_size, the sequences a refill aims to produce
        seconds         : time spent reading, tokenizing and packing

    The keys are the same for every refill and every rank, so data_metrics() can reduce them in one call.

    Buffer, backlog and starvation
        buffer fill       Sequences packed / buffer_size. About 1 when packing keeps up with reading (slightly
                          below 1 at a small seq_len, since a sequence takes seq_len + 1 tokens). Well below 1
                          means many chunks could not fill a sequence and were sent back to the pending chunks.
                          A smaller buffer is used up sooner, so the GPUs are more likely to wait for the next one.
        pending ratio     Tokens left unpacked / tokens in a full buffer (buffer_size * seq_len). Near 0 normally.
                          A value that keeps rising from refill to refill is a backlog: documents that do not pair
                          well (typically longer than half a sequence) pile up, take memory and checkpoint space,
                          and are trained late. bestfit and hybrid can build one; simple cannot.
        refill seconds    Time to read, tokenize and pack this buffer. The next refill starts when this buffer
                          becomes active, so if it takes longer than the buffer lasts
                          (buffer fill * buffer_size / batch_size steps), the GPUs wait. More num_workers helps.

    Documents read
        docs read         Documents tokenized in this refill. It moves inversely with document length.
        doc len *         min, mean, p10, p50, p90, p99, max of document length in tokens.
        docs > seq_len    Share of documents longer than a sequence. They are split over several sequences, and a
                          sequence filled by one of them has the largest attention cost, which no packing can
                          balance.
        docs > seq_len/2  Share of documents longer than half a sequence. Two of them never fit together, so best-fit
                          packing relies on short documents to fill the rest. A rising share is the leading
                          indicator of a backlog (pending ratio).
        docs < T (docs)   Share of documents shorter than T tokens, T in SHORT_DOC_THRESHOLDS: the records
                          min_doc_tokens=T would skip. Skipped records do not count toward the source budgets, so a
                          high share means more records read per refill.
        docs < T (tokens) Share of tokens in those documents: the data min_doc_tokens=T would remove. Weigh it
                          against the throughput gain. With min_doc_tokens set, documents under it are skipped
                          before they are counted here.
        skipped <reason>  Records dropped while reading / records read. "invalid": no features could be built
                          (malformed record or template failure); a jump points to a broken source, and these count
                          toward max_consecutive_skips. "long": overlong non-text records dropped by skip_long_docs.

    Packed sequences
        docs per seq *    Quantiles of the document pieces per sequence. High values mean many short documents per
                          sequence: more segments for the varlen attention kernels, each with a fixed overhead.
        single-doc seqs   Share of sequences holding a single document piece: long documents. These sequences have
                          the highest attention cost.
        continued docs    Share of pieces that start inside their document, i.e. continue a document cut at a
                          sequence boundary. The cut loses attention context across it. simple cuts most documents
                          that cross a boundary; bestfit and hybrid cut only documents that do not fit in a sequence.
        buffer padding    Padding tokens / tokens in the buffer's sequences. bestfit and hybrid emit only sequences
                          at least 99% full, so it stays under about 1%. "padding ratio" in the training loop is the
                          same over the batches trained.

    Mix
        mix deviation     Total variation distance between the packed token share of each source and its weight
                          share: half the sum of |packed share - weight share|, i.e. the share of packed tokens that
                          would have to move between sources to match the weights. 0 is an exact match, 1 no
                          overlap, independent of the number of sources. Small values are normal, as pending chunks
                          carry tokens across refills. A rise after a change (min_doc_tokens, dropping a dataset,
                          reweighting) means some source's share moved; it does not tell which.

    Pending chunks
        pending chunks    Chunks carried into the next refill.
        pending len mean, pending len max
                          Their lengths. Long chunks waiting refill after refill are documents that find no partner.
    """
    stats: Dict[str, float] = {}
    lengths = np.asarray(doc_lengths, dtype=np.int64)
    n_docs = max(len(lengths), 1)
    n_tokens = max(int(lengths.sum()), 1)
    buffer_tokens = num_buffered_seq * seq_len

    # the buffer: sequences packed and backlog left behind, relative to buffer_size
    stats["buffer fill"] = len(seqs) / num_buffered_seq
    stats["pending ratio"] = float(np.sum(pending_lengths)) / buffer_tokens
    stats["refill seconds"] = seconds

    # documents read
    stats["docs read"] = float(len(lengths))
    _quantiles("doc len", lengths, stats)
    stats["docs > seq_len"] = float(np.mean(lengths > seq_len)) if len(lengths) else 0.0
    # documents over half a sequence pair badly with others: a rising share precedes a backlog
    stats["docs > seq_len/2"] = float(np.mean(lengths > seq_len / 2)) if len(lengths) else 0.0
    for threshold in SHORT_DOC_THRESHOLDS:
        short = lengths < threshold
        stats[f"docs < {threshold} (docs)"] = float(short.sum()) / n_docs
        stats[f"docs < {threshold} (tokens)"] = float(lengths[short].sum()) / n_tokens
    # "long" documents were tokenized and counted in doc_lengths before BestFitPacker dropped them;
    # other skips (such as "invalid") were dropped while reading before entering doc_lengths
    records = len(lengths) + sum(count for reason, count in skipped.items() if reason != "long")
    for reason, count in sorted(skipped.items()):
        stats[f"skipped {reason}"] = count / max(records, 1)

    # packed sequences
    pieces_per_seq = [len(seq.src_infos or []) for seq in seqs]
    _quantiles("docs per seq", pieces_per_seq, stats)
    stats["single-doc seqs"] = float(np.mean([n == 1 for n in pieces_per_seq])) if seqs else 0.0
    infos = [info for seq in seqs for info in seq.src_infos or []]
    # a piece that does not start its document continues one cut at a sequence boundary
    stats["continued docs"] = float(np.mean([info.token_start > 0 for info in infos])) if infos else 0.0
    # over the whole buffer; "padding ratio" in the training loop is over the batches trained
    stats["buffer padding"] = float(sum(seq.padding_count for seq in seqs)) / max(len(seqs) * seq_len, 1)

    # mix packed vs weights: total variation distance between the two token shares
    packed: Dict[str, int] = {ds: 0 for ds in budgets}
    for info in infos:
        packed[info.dataset] = packed.get(info.dataset, 0) + info.token_end - info.token_start
    total_packed = max(sum(packed.values()), 1)
    total_budget = max(sum(budgets.values()), 1e-9)
    stats["mix deviation"] = 0.5 * sum(
        abs(packed.get(ds, 0) / total_packed - budgets.get(ds, 0.0) / total_budget) for ds in set(packed) | set(budgets)
    )

    # chunks left unpacked
    stats["pending chunks"] = float(len(pending_lengths))
    pending = np.asarray(pending_lengths, dtype=np.float64)
    stats["pending len mean"] = float(pending.mean()) if pending.size else 0.0
    stats["pending len max"] = float(pending.max()) if pending.size else 0.0
    return stats


def _attention_work_slices(x: np.ndarray, eos_id: int, cp_size: int) -> Tuple[float, np.ndarray, int]:
    """(work, per-CP-slice key-query counts, segments) for one non-empty sequence."""
    n = len(x)
    eos_pos = np.flatnonzero(x[:-1] == eos_id)
    starts = np.empty(len(eos_pos) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = eos_pos + 1
    ends = np.empty(len(eos_pos) + 1, dtype=np.int64)
    ends[:-1] = eos_pos + 1
    ends[-1] = n
    lens = ends - starts
    total_keys = float(np.sum(lens * (lens + 1)) / 2)
    work = total_keys / (n * (n + 1) / 2)
    segments = len(lens)
    if cp_size <= 1:
        return work, np.array([total_keys], dtype=np.float64), segments

    q, rem = divmod(n, cp_size)
    slices = np.empty(cp_size, dtype=np.float64)
    s = 0
    for r in range(cp_size):
        t = s + q + (1 if r < rem else 0)
        if s == t:
            slices[r] = 0.0
            continue
        i0 = int(np.searchsorted(ends, s, side="right"))
        i1 = int(np.searchsorted(starts, t, side="left"))
        st = starts[i0:i1]
        en = ends[i0:i1]
        lo = np.maximum(st, s)
        hi = np.minimum(en, t)
        cnt = hi - lo
        slices[r] = float(np.sum(cnt * ((lo - st + 1) + (hi - st))) / 2)
        s = t
    return work, slices, segments


def attention_work(x: np.ndarray, eos_id: Optional[int], cp_size: int = 1) -> Tuple[float, float, int]:
    """Causal attention cost of one packed sequence, its split over context-parallel ranks, and its segments.

    Args:
        x       : input tokens of the sequence (seq_len)
        eos_id  : end-of-document token; None skips the measurement
        cp_size : context-parallel ranks the sequence is split over

    Returns (work, cp_imbalance, segments), or (-1, -1, -1) without eos_id.

    Documents are separated as the model separates them with multi_segments: a new segment starts at position 0
    and after every EOS, and a query attends only to the keys of its own segment, up to itself. A segment of n
    tokens therefore costs 1 + 2 + ... + n = n (n + 1) / 2 query-key pairs. Padding after the last EOS is a segment
    too, as it is for the kernels.

    work
        Query-key pairs of the sequence / those of one document filling it. 1.0 for a single document, about 1/k for
        k equal documents, near 0 for many short ones. It is a proxy for attention compute, not a timing: the
        linear layers cost the same for every sequence, so sequences differ in step time only through this part.
        Summed over a rank's batch, it is what that rank's attention does in a step (Batch.attn_work).

    cp_imbalance
        Context parallelism gives each rank a contiguous, equal slice of the sequence, whose queries attend to all
        earlier keys of their segment. Inside a long document, later slices see more keys and do more work. This is
        the busiest slice's work / the mean slice's: 1.0 when even (or without context parallelism), 2.0 when one
        rank does twice the average and the others wait for it. Packing balances sequences against each other, not
        slices within one, so this is not expected to change with the packing type.

    segments
        Segments the varlen attention kernels see in this sequence. Each has a fixed overhead, so many tiny
        documents slow attention (the motivation for min_doc_tokens), and with flash-attn 2.7.4 too many in one
        micro-batch overflow an int32 offset in the backward pass.
    """
    if eos_id is None or len(x) == 0:
        return -1.0, -1.0, -1
    work, slices, segments = _attention_work_slices(x, eos_id, cp_size)
    if cp_size <= 1:
        return work, 1.0, segments
    return work, float(slices.max() / slices.mean()), segments


def batch_attention_work(
    xs: Sequence[np.ndarray], eos_id: Optional[int], cp_size: int = 1
) -> Tuple[float, float, int]:
    """Attention work, batch-level context-parallel imbalance, and segment count for one local batch.

    work and segments are summed over the batch. For cp_imbalance, each context-parallel slice's key-query work is
    summed across all sequences in the batch before taking max / mean, since a CP rank processes all sequences in
    the local batch together in a step.
    """
    if eos_id is None or not xs or any(len(x) == 0 for x in xs):
        return -1.0, -1.0, -1
    total_work = 0.0
    total_slices: Optional[np.ndarray] = None
    total_segments = 0
    for x in xs:
        work, slices, segs = _attention_work_slices(x, eos_id, cp_size)
        total_work += work
        total_slices = slices if total_slices is None else total_slices + slices
        total_segments += segs
    imbalance = 1.0 if cp_size <= 1 else float(total_slices.max() / total_slices.mean())
    return total_work, imbalance, total_segments


def step_imbalance(max_work: Sequence[float], mean_work: Sequence[float]) -> float:
    """How much more attention the busiest data-parallel rank does than the average rank, averaged over steps.

    Args:
        max_work  : per step, the largest attention work of any rank
        mean_work : per step, the mean attention work over ranks

    Every step ends with a gradient reduction, so it lasts as long as its slowest rank; averaging over steps
    first would hide this. The ratio is taken step by step: 1.0 means every rank did the same attention work in
    every step, 3.0 means the busiest rank did three times the average, and the others waited for it in the
    attention part of the step. How much throughput that costs depends on the share of the step spent in
    attention, which this does not know. With batch_size 1 a rank's work is one sequence, so differences between
    sequences show up in full; larger local batches average them out. hybrid packing aims to lower it.
    """
    ratios = [mx / mean for mx, mean in zip(max_work, mean_work) if mean > 0]
    return float(np.mean(ratios)) if ratios else 1.0


# buffer metrics also logged for the worst rank
_WORST_MAX = ("pending ratio", "mix deviation", "docs > seq_len/2", "refill seconds")
_WORST_MIN = ("buffer fill",)


def data_metrics(
    buffer_stats: Dict[str, float],
    attn_works: List[float],
    cp_imbalances: List[float],
    segments: List[int],
    all_reduce: Callable[[List[float], str], List[float]],
) -> Dict[str, float]:
    """The "data" logger's metrics for one log interval, reduced over all ranks.

    Args:
        buffer_stats  : this rank's current buffer (refill_stats())
        attn_works    : this rank's attention work, one per step since the last log (Batch.attn_work)
        cp_imbalances : this rank's context-parallel imbalance, one per step (Batch.cp_imbalance)
        segments      : this rank's attention segments per step, summed over its batch (Batch.segments)
        all_reduce    : element-wise reduction of a list over ranks, op "mean", "max" or "min"
                        (xllm.distributed.utils.reduce_scalars in training)

    Every rank must call it at the same step with the same keys and the same number of steps, as it runs
    collective reductions.

    Buffer metrics: every refill_stats() key, averaged over ranks. Ranks read different shards, so a problem on
    one rank can hide in the mean; the keys where the worst rank matters are also logged as "<key> (max)"
    (pending ratio, mix deviation, docs > seq_len/2, refill seconds) or "<key> (min)" (buffer fill). Each rank
    reports the buffer it is drawing from at the time of the log, so a value changes once per refill, not every
    step.

    Attention metrics, over the steps since the last log:
        attn work                 Mean over steps of the mean rank's attention work.
        attn work (max rank)      Mean over steps of the busiest rank's. The gap to "attn work" is the attention
                                  the other ranks wait for.
        dp attn imbalance         step_imbalance(): busiest / mean rank, step by step, averaged. 1.0 is balanced.
        cp attn imbalance (max)   Worst context-parallel imbalance of any local batch on any rank.
        segments per step         Mean segments per local batch. A drop with min_doc_tokens should match its
                                  throughput gain.
        segments per step (max)   Most segments in any local batch on any rank: the number to compare with a
                                  kernel limit.
    They are left out when the tokenizer has no EOS token.
    """
    assert buffer_stats, "no buffer metrics: the data loader has not refilled yet"
    keys = sorted(buffer_stats)
    max_keys = [k for k in _WORST_MAX if k in buffer_stats]
    min_keys = [k for k in _WORST_MIN if k in buffer_stats]
    has_attn = bool(attn_works) and attn_works[0] >= 0

    mean_in = [float(buffer_stats[k]) for k in keys]
    max_in = [float(buffer_stats[k]) for k in max_keys]
    if has_attn:
        mean_in.extend(float(w) for w in attn_works)
        mean_in.append(float(np.mean(segments)))
        max_in.extend(float(w) for w in attn_works)
        max_in.append(float(max(cp_imbalances)))
        max_in.append(float(max(segments)))

    mean_out = all_reduce(mean_in, "mean")
    max_out = all_reduce(max_in, "max") if max_in else []
    min_out = all_reduce([float(buffer_stats[k]) for k in min_keys], "min") if min_keys else []

    n_buf = len(keys)
    n_max = len(max_keys)
    metrics = dict(zip(keys, mean_out[:n_buf]))
    metrics.update({f"{k} (max)": v for k, v in zip(max_keys, max_out[:n_max])})
    metrics.update({f"{k} (min)": v for k, v in zip(min_keys, min_out)})

    if has_attn:
        n_steps = len(attn_works)
        # a step waits for its busiest rank: compare it with the mean rank, step by step
        mean_work = mean_out[n_buf : n_buf + n_steps]
        max_work = max_out[n_max : n_max + n_steps]
        metrics["attn work"] = float(np.mean(mean_work))
        metrics["attn work (max rank)"] = float(np.mean(max_work))
        metrics["dp attn imbalance"] = step_imbalance(max_work, mean_work)
        metrics["cp attn imbalance (max)"] = max_out[n_max + n_steps]
        # many segments slow varlen attention, and too many overflow it (flash-attn 2.7.4 backward)
        metrics["segments per step"] = mean_out[n_buf + n_steps]
        metrics["segments per step (max)"] = max_out[n_max + n_steps + 1]
    return metrics
