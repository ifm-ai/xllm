"""Norm gain statistics: every gain vector in the model, summarised as RMS and its extreme channels."""
import math
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.health.helpers import logged_metrics, shard, stats, tiny_transformer
from xllm.config import ModelConf
from xllm.metrics.health import HealthMetricCollector, _norm_gain_path, norm_gain_modules
from xllm.models.hybrid import HybridModel
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.timestep_decay_norm import TimestepDecayNorm

MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1)
MOVA = dict(num_values=4, num_activated_values=2)  # MoVA layers carry an MoE too
STATS = ("rms", "min", "max")
# Each norm's own forward, taken at import: conftest swaps a CPU forward into GroupRMSNorm for every test.
REAL_FORWARD = {cls: cls.forward for cls in (GroupRMSNorm, GroupLayerNorm, TimestepDecayNorm)}


class _KernelReached(Exception):
    """Raised by a kernel spy once it has seen its arguments; the kernels themselves need CUDA."""


def tiny_hybrid(efficient_attention_layer, num_layers=1, **overrides):
    cfg = ModelConf(
        arch="hybrid", efficient_attention_layer=efficient_attention_layer, num_layers=num_layers, model_dim=8,
        num_heads=2, ffn_hidden_dim=16, apply_rmsnorm=True, swiglu=True, vocab_size=11, chunk_size=4,
        timenorm_num_groups=2, cema_ndim=2, **overrides,
    )
    torch.manual_seed(0)
    with ExitStack() as stand_ins:  # Mega's init moves a permutation to CUDA and broadcasts it
        if not torch.cuda.is_available():
            stand_ins.enter_context(patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self))
        if not dist.is_initialized():
            stand_ins.enter_context(patch.object(dist, "broadcast", lambda *args, **kwargs: None))
        return HybridModel(cfg, SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))


def gain_metrics(model, **kwargs):
    """The gains one real training step logs, norms resolved the way train.py resolves them."""
    return {
        name: value for name, value in logged_metrics(model, norm_gains=norm_gain_modules(model), **kwargs).items()
        if name.startswith("norm_gains/")
    }


def logged_gains(norm_gains):
    """The gains one sampled step logs for these norms. No forward: a gain is a parameter."""
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1, norm_gains=norm_gains)
    collector.begin_step(1)
    collector.record_activation(0, torch.ones(2))
    collector.record_norm_gains()
    collector.end_forward()
    logged = {}
    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.update(metrics)), 1)
    return {name: value for name, value in logged.items() if name.startswith("norm_gains/")}


def expected(module):
    """The gains the model applies are the stored offsets plus one."""
    gains = module.weight.detach() + 1.0
    return [gains.square().mean().sqrt().item(), gains.min().item(), gains.max().item()]


def spread_gains(norms):
    with torch.no_grad():  # a distinct spread per norm, so no two gains agree by accident
        for i, module in enumerate(norms.values()):
            module.weight.copy_(torch.linspace(-0.4 * (i + 1), 0.5 * (i + 1), module.weight.numel()))


# Which gains get logged

@pytest.mark.parametrize("overrides, paths", [
    ({}, ["layer_000/attention/norm", "layer_000/nffn/norm", "layer_001/attention/norm",
          "layer_001/nffn/norm", "final_norm"]),
    ({"qknorm": True}, ["layer_000/attention/norm", "layer_000/attention/query_norm",
                        "layer_000/attention/key_norm", "layer_000/nffn/norm",
                        "layer_001/attention/norm", "layer_001/attention/query_norm",
                        "layer_001/attention/key_norm", "layer_001/nffn/norm", "final_norm"]),
    (MOE, ["layer_000/attention/norm", "layer_000/nffn/norm", "layer_001/attention/norm",
           "layer_001/moe/norm", "final_norm"]),
    (MOE | MOVA, ["layer_000/attention/norm", "layer_000/nffn/norm", "layer_001/mova/norm",
                  "layer_001/moe/norm", "final_norm"]),
], ids=["dense", "qknorm", "moe", "mova"])
def test_every_gain_in_the_model_is_logged(overrides, paths):
    model = tiny_transformer(2, **overrides)

    metrics = gain_metrics(model)

    assert set(metrics) == {f"norm_gains/{path}/{s}" for path in paths for s in STATS}


LAYER_NORMS = ["layer_000/attention/norm", "layer_000/nffn/norm", "final_norm"]


@pytest.mark.parametrize("build, paths", [
    (lambda: tiny_transformer(1, apply_rmsnorm=False), LAYER_NORMS),
    (lambda: tiny_transformer(1, apply_rmsnorm=False, qknorm=True),
     LAYER_NORMS + ["layer_000/attention/query_norm", "layer_000/attention/key_norm"]),
    (lambda: tiny_hybrid("gekko"), ["layer_000/gca/timenorm", "layer_000/gca/query_norm",
                                    "layer_000/gca/key_norm", "layer_000/nffn/norm", "final_norm"]),
    (lambda: tiny_hybrid("hare"), ["layer_000/mega/timenorm", "layer_000/mega/query_norm",
                                   "layer_000/mega/key_norm", "layer_000/nffn/norm", "final_norm"]),
], ids=["layer_norm", "layer_norm_with_qknorm", "gekko", "hare"])
def test_every_norm_class_is_logged(build, paths):
    norms = norm_gain_modules(build())  # LayerNorm and TimestepDecayNorm, not only RMSNorm
    spread_gains(norms)

    metrics = logged_gains(norms)

    assert set(norms) == set(paths)
    for path, module in norms.items():
        assert stats(metrics, f"norm_gains/{path}", STATS) == pytest.approx(expected(module), rel=1e-6)


@pytest.mark.parametrize("efficient_attention_layer, routing, block", [
    ("gekko", MOE, "GekkoMoEBlock"), ("gekko", MOE | MOVA, "GekkoMoVABlock"),
    ("hare", MOE, "HareMoEBlock"), ("hare", MOE | MOVA, "HareMoVABlock"),
], ids=["gekko_moe", "gekko_mova", "hare_moe", "hare_mova"])
def test_routed_gekko_and_hare_layers_log_their_gains(efficient_attention_layer, routing, block):
    model = tiny_hybrid(efficient_attention_layer, num_layers=2, **routing)
    mixer = {"gekko": "gca", "hare": "mega"}[efficient_attention_layer]
    mixer_norms = [f"{mixer}/timenorm", f"{mixer}/query_norm", f"{mixer}/key_norm"]

    norms = norm_gain_modules(model)

    assert type(model.layers[1]).__name__ == block
    assert set(norms) == {
        *(f"layer_000/{path}" for path in mixer_norms), "layer_000/nffn/norm",
        *(f"layer_001/{path}" for path in mixer_norms), "layer_001/moe/norm", "final_norm",
    }


def test_paths_name_the_module_that_owns_the_gain():
    assert _norm_gain_path("layers.7.attention.norm") == "layer_007/attention/norm"
    assert _norm_gain_path("layers.12.moe.norm") == "layer_012/moe/norm"
    assert _norm_gain_path("output.final_norm") == "final_norm"


# What can only go wrong at launch, where the norms are resolved

def test_a_model_without_gains_fails_when_its_norms_are_resolved():
    with pytest.raises(ValueError, match="no norm with a gain"):
        norm_gain_modules(tiny_transformer(1, norm_affine=False))


def test_two_norms_on_one_path_fail_when_the_norms_are_resolved():
    model = torch.nn.Module()
    model.final_norm = GroupRMSNorm(8)
    model.output = torch.nn.Module()
    model.output.final_norm = GroupRMSNorm(8)  # logs as final_norm as well

    with pytest.raises(ValueError, match="final_norm"):
        norm_gain_modules(model)


# What the values are

def test_gains_are_the_stored_offset_plus_one():
    model = tiny_transformer(1)
    with torch.no_grad():  # offsets of -0.5 and 2.0 are gains of 0.5 and 3.0
        model.layers[0].attention.norm.weight.copy_(torch.tensor([-0.5] * 4 + [2.0] * 4))

    metrics = gain_metrics(model)

    assert stats(metrics, "norm_gains/layer_000/attention/norm", STATS) == pytest.approx(
        [math.sqrt((4 * 0.25 + 4 * 9.0) / 8), 0.5, 3.0]
    )


@pytest.mark.parametrize("build, kernel, position", [
    (lambda: GroupRMSNorm(8, num_groups=2), "xllm.modules.rms_norm.group_rms_norm", 1),
    (lambda: GroupLayerNorm(8, num_groups=2), "xllm.modules.layer_norm.group_layer_norm", 1),
    (lambda: TimestepDecayNorm(8, num_groups=2), "xllm.modules.timestep_decay_norm.timestep_decay_norm", 5),
], ids=["rms_norm", "layer_norm", "timestep_decay_norm"])
def test_the_logged_gain_is_the_one_the_norm_hands_its_kernel(monkeypatch, build, kernel, position):
    """The +1 lives in each norm's forward. If a norm changes how it stores its gain, this fails."""
    norm = build()
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(-0.5, 2.0, norm.weight.numel()))
    applied = []

    def kernel_spy(*args, **kwargs):
        applied.append(args[position].detach().clone())
        raise _KernelReached

    monkeypatch.setattr(type(norm), "forward", REAL_FORWARD[type(norm)])
    monkeypatch.setattr(kernel, kernel_spy)
    with pytest.raises(_KernelReached):
        norm(torch.ones(1, 4, 8))

    gains = applied[0]
    assert stats(logged_gains({"norm": norm}), "norm_gains/norm", STATS) == pytest.approx(
        [gains.square().mean().sqrt().item(), gains.min().item(), gains.max().item()], rel=1e-6
    )


def test_untrained_gains_are_one():
    model = tiny_transformer(2)  # every offset starts at zero

    metrics = gain_metrics(model)

    assert metrics and all(value == pytest.approx(1.0) for value in metrics.values())


@pytest.mark.parametrize("overrides", [{}, {"qknorm": True}, MOE | MOVA])
def test_every_gain_matches_its_own_module(overrides):
    model = tiny_transformer(2, **overrides)
    norms = norm_gain_modules(model)
    spread_gains(norms)

    metrics = gain_metrics(model)

    for path, module in norms.items():
        assert stats(metrics, f"norm_gains/{path}", STATS) == pytest.approx(expected(module), rel=1e-6)


def test_a_single_runaway_channel_shows_in_the_maximum():
    model = tiny_transformer(1)
    with torch.no_grad():
        model.layers[0].nffn.norm.weight[3] = 9.0  # one channel of eight

    metrics = gain_metrics(model)

    rms, minimum, maximum = stats(metrics, "norm_gains/layer_000/nffn/norm", STATS)
    assert maximum == pytest.approx(10.0) and minimum == pytest.approx(1.0)
    assert rms == pytest.approx(math.sqrt((7 * 1.0 + 100.0) / 8))


# Sharding and lifecycle

@pytest.mark.usefixtures("single_process_group")
@pytest.mark.parametrize("build", [
    lambda: tiny_transformer(2), lambda: tiny_transformer(1, apply_rmsnorm=False),
    lambda: tiny_hybrid("gekko"), lambda: tiny_hybrid("hare"),
], ids=["rms_norm", "layer_norm", "gekko", "hare"])
def test_sharded_gains_log_the_same_values(build):
    model = build()
    spread_gains(norm_gain_modules(model))
    unsharded = logged_gains(norm_gain_modules(model))

    metrics = logged_gains(norm_gain_modules(shard(model, "fsdp2")))

    assert unsharded and metrics == pytest.approx(unsharded, rel=1e-6)


def test_a_rank_with_no_elements_of_a_gain_contributes_nothing():
    norms = norm_gain_modules(tiny_transformer(1))
    with torch.no_grad():  # a gain sharded over more ranks than it has channels
        norms["layer_000/attention/norm"].weight = torch.nn.Parameter(torch.zeros(0))

    logged = logged_gains(norms)

    # Neutral extrema and an empty count, so the other gains are untouched and the step still logs.
    assert math.isnan(logged["norm_gains/layer_000/attention/norm/rms"])
    assert logged["norm_gains/layer_000/attention/norm/min"] == float("inf")
    assert logged["norm_gains/layer_000/attention/norm/max"] == float("-inf")
    assert logged["norm_gains/layer_000/nffn/norm/rms"] == pytest.approx(1.0)


def test_gains_are_not_collected_when_disabled():
    metrics = logged_metrics(tiny_transformer(1))

    assert not any(name.startswith("norm_gains/") for name in metrics)


def test_a_second_record_in_one_step_is_an_error():
    norms = norm_gain_modules(tiny_transformer(1))
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1, norm_gains=norms)
    collector.begin_step(1)
    collector.record_norm_gains()

    with pytest.raises(RuntimeError, match="Duplicate norm gain records"):
        collector.record_norm_gains()


def test_a_step_retried_after_an_overflow_records_its_gains_again():
    norms = norm_gain_modules(tiny_transformer(1))
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1, norm_gains=norms)
    collector.begin_step(1)
    collector.record_norm_gains()  # the loss scale overflows here: train.py restarts the step without a flush
    collector.begin_step(1)
    collector.record_activation(0, torch.ones(2))
    collector.record_norm_gains()
    collector.end_forward()
    logged = {}

    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.update(metrics)), 1)

    assert logged["norm_gains/final_norm/rms"] == pytest.approx(1.0)


def test_a_step_that_never_records_gains_is_skipped(caplog):
    norms = norm_gain_modules(tiny_transformer(1))
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1, norm_gains=norms)
    collector.begin_step(1)
    collector.record_activation(0, torch.ones(2))
    collector.end_forward()
    logged = []

    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.append(metrics)), 1)

    assert logged == [] and "Missing norm gain records" in caplog.text
