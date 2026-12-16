"""Gradient accumulation: a step with several forwards logs the statistics over all of them."""
from types import SimpleNamespace

import pytest
import torch

from tests.health.helpers import MASK, TARGETS, TOKENS, tiny_transformer
from xllm.health_metrics import HealthMetricCollector
from xllm.modules.moe.moe import moe_layer_ids

# torch backends so the MoE runs on CPU
MOE = dict(
    num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1,
    moe_expert_backend="sequential", moe_permutation_backend="torch",
)


def logged_step(model, micro_batch_size, **flags):
    """One sampled step over TOKENS in micro-batches of micro_batch_size; returns what flush logs."""
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=len(model.layers), **flags)
    collector.begin_step(1)
    micro_batches = zip(*(x.split(micro_batch_size) for x in (TOKENS, TARGETS, MASK)))
    for i, (tokens, targets, mask) in enumerate(micro_batches):
        if i > 0:
            collector.begin_forward()
        try:
            with torch.no_grad():
                model.eval()(
                    tokens, multi_segments=False, targets=targets, token_mask=mask,
                    moe_router_load_balancing_type="dot" if "router_stats_layers" in flags else None,
                )
        finally:
            collector.end_forward()
    logged = {}
    collector.flush(SimpleNamespace(log=lambda metrics, step, **_: logged.update(metrics)), 1)
    return logged


def test_dense_statistics_are_those_of_the_whole_batch():
    model = tiny_transformer(2)
    flags = dict(enable_query_key_stats=True, enable_logits_stats=True)

    whole, split = logged_step(model, 2, **flags), logged_step(model, 1, **flags)

    assert any(name.startswith("logits_stats/") for name in whole)
    assert any(name.startswith("q_stats/") for name in whole)
    assert split == pytest.approx(whole, rel=1e-4, abs=1e-6)  # float32 sums in a different order


def test_router_statistics_are_those_of_the_whole_batch():
    model = tiny_transformer(2, **MOE)
    flags = dict(router_stats_layers={"moe": moe_layer_ids(model)})

    whole, split = logged_step(model, 2, **flags), logged_step(model, 1, **flags)

    aux = [name for name in whole if name.startswith("moe_auxiliary_loss/")]
    assert aux and any(name.startswith("moe_utilization_stats/") for name in whole)
    assert {k: v for k, v in split.items() if k not in aux} == pytest.approx(
        {k: v for k, v in whole.items() if k not in aux}, rel=1e-4, abs=1e-6)
    # the aux loss is computed per forward: the step logs the mean over its forwards
    rows = [
        logged_step(SimpleNamespace(layers=model.layers, eval=lambda: lambda tokens, targets, token_mask, **kwargs: model(
            tokens[row:row + 1], targets=targets[row:row + 1], token_mask=token_mask[row:row + 1], **kwargs)), 2, **flags)
        for row in range(len(TOKENS))
    ]
    for name in aux:
        assert split[name] == pytest.approx(sum(metrics[name] for metrics in rows) / len(rows), rel=1e-4)


def test_an_unsampled_step_ignores_begin_forward():
    collector = HealthMetricCollector(enabled=True, freq=2, num_layers=1)
    collector.begin_step(1)
    collector.begin_forward()
    collector.record_activation(0, torch.ones(2))
    logged = []
    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.append(metrics)), 1)
    assert logged == []


def test_a_new_step_drops_the_forwards_of_an_abandoned_one():
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1)
    collector.begin_step(1)
    collector.record_activation(0, torch.full((2,), 100.0))
    collector.begin_forward()

    collector.begin_step(2)
    collector.record_activation(0, torch.ones(2))
    collector.end_forward()
    logged = {}
    collector.flush(SimpleNamespace(log=lambda metrics, step, **_: logged.update(metrics)), 2)
    assert logged["activation_stats/layer_000/max"] == 1.0


def test_a_forward_with_a_missing_record_makes_the_step_incomplete(caplog):
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=2)
    collector.begin_step(1)
    for layer_idx in range(2):
        collector.record_activation(layer_idx, torch.ones(2))
    collector.begin_forward()
    collector.record_activation(0, torch.ones(2))  # the second forward records no layer 1
    collector.end_forward()
    logged = []
    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.append(metrics)), 1)
    assert logged == []
    assert "Skipping health metrics" in caplog.text
