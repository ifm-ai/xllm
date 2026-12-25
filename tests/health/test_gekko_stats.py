import math
from types import SimpleNamespace

import pytest
import torch

from tests.health.helpers import stats
from xllm.metrics.health import HealthMetricCollector

# The Gekko hooks run inside fused CUDA kernels, so the statistics tests feed the collector exactly the
# tensors the hooks pass, shaped (batch, seq, heads, head_dim).

PREFIX = "gekko_stats/layer_000"
STATS = ("mean", "min", "max")


def _collector(num_layers=1, **flags):
    flags.setdefault("gekko_stats_layers", list(range(num_layers)))
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=num_layers, **flags)
    collector.begin_step(1)
    return collector


def _flush(collector):
    for layer_idx in range(collector.num_layers):
        for point in ("post_attention", "post_ffn"):
            collector.record_activation(layer_idx, torch.ones(1), point)
    collector.end_forward()
    logged = []
    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.append(metrics)), 1)
    return logged[0] if logged else None


# One layer's hook inputs, chosen so every derived metric is hand-computable.
Q = torch.tensor([[[[3.0, 4.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]])  # raw queries: head L2 5 and 1
K = torch.tensor([[[[0.0, 0.0, 0.0, 2.0], [-1.0, 0.0, 0.0, 0.0]]]])  # raw keys
SQ = torch.tensor([[[[0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]]])  # normed queries: head L2 1 and 2
SK_L2 = torch.tensor([[[1.0, 3.0]]])  # pre-RoPE normed key L2 per head
RATIOS = (torch.tensor([0.25, 0.75]), torch.tensor([0.5]))  # one call per AWM memory update
SCA = torch.full((1, 2, 8), 3.0)  # (batch, seq, heads * v): RMS 3
AWK = torch.full((1, 2, 8), 4.0)  # RMS 4
GATE = torch.tensor([[[0.0, 0.0005, 0.5, -2.0]]])  # 2 of 4 within 1e-3 of zero


def _record_layer(collector, layer_idx=0, ratios=RATIOS, sca=SCA, awk=AWK):
    collector.record_gekko_query_key_stats(layer_idx, Q, K, SQ, sca_key_l2=SK_L2)
    for ratio in ratios:
        collector.record_gekko_update_ratio(layer_idx, ratio)
    collector.record_gekko_branches(layer_idx, sca, awk, GATE)


# Statistics

def test_gekko_stats_turn_query_key_stats_on():
    assert HealthMetricCollector(True, 1, 1, gekko_stats_layers=[0]).enable_query_key_stats
    assert not HealthMetricCollector(True, 1, 1).enable_query_key_stats


def test_raw_and_normed_query_key_norms():
    collector = _collector()
    _record_layer(collector)

    metrics = _flush(collector)

    assert stats(metrics, "q_stats/layer_000") == pytest.approx([1.0, 0.0, 4.0])
    assert stats(metrics, "q_stats/layer_000", ("vector_l2_mean", "vector_l2_min", "vector_l2_max")) == [3.0, 1.0, 5.0]
    assert stats(metrics, "k_stats/layer_000") == pytest.approx([1 / 8, -1.0, 2.0])
    assert stats(metrics, f"{PREFIX}/sca_query_l2") == pytest.approx([1.5, 1.0, 2.0])
    assert stats(metrics, f"{PREFIX}/sca_key_l2") == pytest.approx([2.0, 1.0, 3.0])


def test_branch_energy_and_gate_metrics():
    collector = _collector()
    _record_layer(collector)

    metrics = _flush(collector)

    assert metrics[f"{PREFIX}/sca_rms"] == pytest.approx(3.0)
    assert metrics[f"{PREFIX}/awk_rms"] == pytest.approx(4.0)
    assert metrics[f"{PREFIX}/awk_energy_fraction"] == pytest.approx(16 / 25)
    assert stats(metrics, f"{PREFIX}/output_gate") == pytest.approx([-1.4995 / 4, -2.0, 0.5])
    assert metrics[f"{PREFIX}/output_gate/near_zero_fraction"] == 0.5


@pytest.mark.parametrize("ratios, expected", [
    (RATIOS, [0.5, 0.25, 0.75, 3]),
    ((), [math.nan, math.nan, math.nan, 0]),  # cold start: no memory update on this rank
])
def test_awk_update_ratio_accumulates_across_updates(ratios, expected):
    collector = _collector()
    _record_layer(collector, ratios=ratios)

    metrics = _flush(collector)

    assert stats(metrics, f"{PREFIX}/awk_update_ratio", (*STATS, "count")) == pytest.approx(expected, nan_ok=True)


def test_gekko_metric_names():
    collector = _collector()
    _record_layer(collector)

    metrics = _flush(collector)

    assert {name[len(PREFIX) + 1:] for name in metrics if name.startswith(PREFIX)} == {
        *(f"sca_query_l2/{s}" for s in STATS), *(f"sca_key_l2/{s}" for s in STATS),
        *(f"output_gate/{s}" for s in STATS), "output_gate/near_zero_fraction",
        "sca_rms", "awk_rms", "awk_energy_fraction",
        *(f"awk_update_ratio/{s}" for s in (*STATS, "count")),
    }


def test_each_layer_keeps_its_own_gekko_stats():
    collector = _collector(num_layers=2)
    _record_layer(collector, 0)
    _record_layer(collector, 1, sca=SCA * 2, awk=AWK * 4)

    metrics = _flush(collector)

    assert (metrics["gekko_stats/layer_000/sca_rms"], metrics["gekko_stats/layer_001/sca_rms"]) == pytest.approx((3.0, 6.0))
    assert metrics["gekko_stats/layer_001/awk_energy_fraction"] == pytest.approx(256 / (36 + 256))


def test_gekko_hooks_only_record_query_key_when_gekko_stats_are_off():
    collector = _collector(gekko_stats_layers=None, enable_query_key_stats=True)
    _record_layer(collector)

    metrics = _flush(collector)

    assert "q_stats/layer_000/mean" in metrics
    assert not any(name.startswith("gekko_stats/") for name in metrics)


def test_only_the_listed_layers_owe_gekko_stats():
    collector = _collector(num_layers=3, gekko_stats_layers=[0, 2])  # layer 1 is a full-attention layer
    _record_layer(collector, 0)
    collector.record_query_key_stats(1, Q, K)
    _record_layer(collector, 2)

    metrics = _flush(collector)

    assert {name.split("/")[1] for name in metrics if name.startswith("gekko_stats/")} == {"layer_000", "layer_002"}
    assert all(f"q_stats/layer_{i:03d}/mean" in metrics for i in range(3))


def test_gekko_records_must_follow_the_hook_order():
    collector = _collector()
    with pytest.raises((KeyError, RuntimeError)):
        collector.record_gekko_update_ratio(0, RATIOS[0])
    with pytest.raises((KeyError, RuntimeError)):
        collector.record_gekko_branches(0, SCA, AWK, GATE)
    _record_layer(collector)
    with pytest.raises(RuntimeError, match="Duplicate"):
        collector.record_gekko_query_key_stats(0, Q, K, SQ, sca_key_l2=SK_L2)
    with pytest.raises(RuntimeError, match="Duplicate Gekko branches"):
        collector.record_gekko_branches(0, SCA, AWK, GATE)
    with pytest.raises(RuntimeError, match="update ratio after the branches"):  # which reduced the ratios
        collector.record_gekko_update_ratio(0, RATIOS[0])


@pytest.mark.parametrize("partial, message", [
    (lambda collector: None, "Missing Gekko statistics"),
    (lambda collector: collector.record_gekko_query_key_stats(0, Q, K, SQ, sca_key_l2=SK_L2), "Missing Gekko branch statistics"),
])
def test_an_incomplete_gekko_layer_skips_the_step(caplog, partial, message):
    collector = _collector()
    partial(collector)

    assert _flush(collector) is None
    assert message in caplog.text
