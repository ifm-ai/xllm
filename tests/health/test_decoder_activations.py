from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

import xllm.models.blocks as blocks
from tests.health.helpers import (
    TOKENS, logged_metrics, make_layers_identity, set_embeddings, stats, tiny_transformer,
)
from xllm.config import ModelConf
from xllm.metrics.health import HealthMetricCollector
from xllm.modules.moe import moe_layer_ids

MOE = dict(
    num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1,
    moe_expert_backend="sequential", moe_permutation_backend="torch", mova_backend="sequential",
)
MOVA = dict(num_values=4, num_activated_values=2)  # MoVA layers carry an MoE too


def _activations(metrics, layer_idx, point="post_ffn"):
    return stats(metrics, f"activation_stats/layer_{layer_idx:03d}/{point}", ("mean", "min", "max", "rms"))


def _reference(x):
    return [x.mean().item(), x.min().item(), x.max().item(), x.square().mean().sqrt().item()]


def _layer_outputs(model, tokens=TOKENS):
    """Reference: the same real decoder layers run one at a time, without a collector."""
    with torch.no_grad():
        x = model.embed(tokens)
        freqs_cis = model.rope.get_freqs_cis(0, tokens.shape[1], x.device)
        outputs = []
        for layer in model.layers:
            x, _, _ = layer(x, freqs_cis)
            outputs.append(_reference(x))
    return outputs


def _attention_outputs(model, tokens=TOKENS):
    """Reference: what each layer's attention sublayer returns, before its FFN or MoE runs."""
    with torch.no_grad():
        x = model.embed(tokens)
        freqs_cis = model.rope.get_freqs_cis(0, tokens.shape[1], x.device)
        outputs = []
        for layer in model.layers:
            y = (layer.mova(x, freqs_cis) if hasattr(layer, "mova") else layer.attention(x, freqs_cis))[0]
            outputs.append(_reference(y))
            x, _, _ = layer(x, freqs_cis)
    return outputs


# Each case: embedding rows to set, input tokens, expected (mean, min, max, rms) of the layer output.
HAND_COMPUTED_CASES = [
    ({3: [1.0] * 8}, [[3]], (1.0, 1.0, 1.0, 1.0)),
    ({3: [-2.0] * 4 + [2.0] * 4}, [[3]], (0.0, -2.0, 2.0, 2.0)),
    ({3: [1.0] * 8, 4: [3.0] * 8}, [[3, 4]], (2.0, 1.0, 3.0, 5 ** 0.5)),
    ({3: [0.5] * 8, 5: [-1.5] * 8}, [[3, 3], [5, 3]], (0.0, -1.5, 0.5, 0.75 ** 0.5)),
]
REAL_WEIGHT_CONFIGS = [{}, {"qknorm": True}, {"apply_attn_gate": True}]


# Single decoder layer

@pytest.mark.parametrize("rows, tokens, expected", HAND_COMPUTED_CASES)
def test_single_decoder_layer_logs_hand_computed_stats(rows, tokens, expected):
    model = tiny_transformer(num_layers=1)
    make_layers_identity(model)
    set_embeddings(model, rows)

    metrics = logged_metrics(model, torch.tensor(tokens))

    assert _activations(metrics, 0) == pytest.approx(expected)


@pytest.mark.parametrize("overrides", REAL_WEIGHT_CONFIGS)
def test_single_decoder_layer_logs_its_output(overrides):
    model = tiny_transformer(num_layers=1, **overrides)

    metrics = logged_metrics(model)

    assert _activations(metrics, 0) == pytest.approx(_layer_outputs(model)[0], rel=1e-5, abs=1e-6)


# Entire tiny model

@pytest.mark.parametrize("rows, tokens, expected", HAND_COMPUTED_CASES)
def test_tiny_model_logs_hand_computed_stats_for_every_layer(rows, tokens, expected):
    model = tiny_transformer(num_layers=3)
    make_layers_identity(model)
    set_embeddings(model, rows)

    metrics = logged_metrics(model, torch.tensor(tokens))

    assert [_activations(metrics, i) for i in range(3)] == [pytest.approx(expected)] * 3


@pytest.mark.parametrize("num_layers", [2, 4])
@pytest.mark.parametrize("overrides", REAL_WEIGHT_CONFIGS + [{"layerwise_ckpt": True}])
def test_tiny_model_logs_each_layers_own_output(num_layers, overrides):
    model = tiny_transformer(num_layers, **overrides)

    metrics = logged_metrics(model)

    assert [_activations(metrics, i) for i in range(num_layers)] == [
        pytest.approx(layer, rel=1e-5, abs=1e-6) for layer in _layer_outputs(model)
    ]


# The attention sublayer, logged separately from the layer output

@pytest.mark.parametrize("rows, tokens, expected", HAND_COMPUTED_CASES)
def test_identity_layers_log_hand_computed_stats_at_both_points(rows, tokens, expected):
    model = tiny_transformer(num_layers=2)
    make_layers_identity(model)  # both sublayers pass their input through
    set_embeddings(model, rows)

    metrics = logged_metrics(model, torch.tensor(tokens))

    for layer_idx in range(2):
        assert _activations(metrics, layer_idx, "post_attention") == pytest.approx(expected)
        assert _activations(metrics, layer_idx) == pytest.approx(expected)


@pytest.mark.parametrize("num_layers", [1, 3])
@pytest.mark.parametrize("overrides", REAL_WEIGHT_CONFIGS + [{"layerwise_ckpt": True}])
def test_each_layer_logs_its_own_attention_output(num_layers, overrides):
    model = tiny_transformer(num_layers, **overrides)

    metrics = logged_metrics(model, loss_scale=1.0)  # a backward recomputes checkpointed blocks

    assert [_activations(metrics, i, "post_attention") for i in range(num_layers)] == [
        pytest.approx(attention, rel=1e-5, abs=1e-6) for attention in _attention_outputs(model)
    ]


@pytest.mark.parametrize("overrides", [MOE, MOE | MOVA], ids=["moe", "mova"])
def test_moe_and_mova_layers_log_both_points(overrides):
    model = tiny_transformer(3, **overrides)

    metrics = logged_metrics(model, router_stats_layers={"moe": moe_layer_ids(model)})

    assert [_activations(metrics, i, "post_attention") for i in range(3)] == [
        pytest.approx(attention, rel=1e-5, abs=1e-6) for attention in _attention_outputs(model)
    ]
    assert [_activations(metrics, i) for i in range(3)] == [
        pytest.approx(layer, rel=1e-5, abs=1e-6) for layer in _layer_outputs(model)
    ]
    # The routed sublayer of layers 1 and 2 moved the residual stream; layer 0 is dense.
    assert all(_activations(metrics, i) != _activations(metrics, i, "post_attention") for i in range(3))


# Every decoder block in xllm.models.blocks: the arch it is built for, its mixer, whose output is the
# post_attention stream, and the channel sublayer after it, each with how many values its forward
# returns. A block missing here fails the first test below, so a new block cannot skip the hook.
TRANSFORMER = dict(arch="transformer")
GEKKO = dict(arch="hybrid", efficient_attention_layer="gekko")
HARE = dict(arch="hybrid", efficient_attention_layer="hare")
BLOCKS = {
    "TransformerBlock": (TRANSFORMER, "attention", 2, "nffn", 1),
    "TransformerMoEBlock": (TRANSFORMER, "attention", 2, "moe", 2),
    "TransformerMoVABlock": (TRANSFORMER, "mova", 3, "moe", 2),
    "GekkoBlock": (GEKKO, "gca", 2, "nffn", 1),
    "GekkoMoEBlock": (GEKKO, "gca", 2, "moe", 2),
    "GekkoMoVABlock": (GEKKO, "gca", 3, "moe", 2),
    "HareBlock": (HARE, "mega", 2, "nffn", 1),
    "HareMoEBlock": (HARE, "mega", 2, "moe", 2),
    "HareMoVABlock": (HARE, "mega", 3, "moe", 2),
}
BLOCK_CONF = dict(
    num_layers=1, model_dim=16, num_heads=2, num_kv_heads=1, head_dim=8, cema_ndim=2, ffn_hidden_dim=32,
    apply_rmsnorm=True, swiglu=True, vocab_size=11, chunk_size=4, timenorm_num_groups=2,
    num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_values=4, num_activated_values=2,
    moe_expert_backend="sequential", moe_permutation_backend="torch", mova_backend="sequential",
)


def _returns(value, count):
    return value if count == 1 else (value,) + (None,) * (count - 1)


def test_every_decoder_block_is_listed():
    decoder_blocks = {
        name for name, cls in vars(blocks).items()
        if isinstance(cls, type) and issubclass(cls, nn.Module) and not name.endswith("OutputLayer")
    }
    assert decoder_blocks == set(BLOCKS)


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_every_decoder_block_records_what_its_mixer_returned(name, monkeypatch):
    """The unfused forward records the mixer's output as its own layer's post_attention, before the channel runs.

    The sublayers are stubbed, so this runs on CPU for the Mega blocks too, whose kernels need CUDA.
    """
    conf, mixer, mixer_returns, channel, channel_returns = BLOCKS[name]
    # Mega's init moves a permutation to CUDA and broadcasts it
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    if not dist.is_initialized():
        monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)
    block = getattr(blocks, name)(ModelConf(**conf, **BLOCK_CONF), layer_id=2).eval()  # the last of three layers
    mixed = torch.full((1, 4, 16), 2.0)
    monkeypatch.setattr(getattr(block, mixer), "forward", lambda *a, **k: _returns(mixed, mixer_returns))
    monkeypatch.setattr(getattr(block, channel), "forward", lambda y, *a, **k: _returns(y * 3.0, channel_returns))
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=3)
    collector.begin_step(1)
    for earlier in (0, 1):  # the layers before it have recorded both points
        collector.record_activation(earlier, torch.zeros(1), "post_attention")
        collector.record_activation(earlier, torch.zeros(1))

    out = block(torch.zeros(1, 4, 16), None)[0]
    collector.record_activation(2, out)  # the model's layer loop records the block output
    collector.end_forward()
    logged = {}
    collector.flush(SimpleNamespace(log=lambda metrics, step: logged.update(metrics)), 1)

    assert stats(logged, "activation_stats/layer_002/post_attention") == [2.0, 2.0, 2.0]
    assert stats(logged, "activation_stats/layer_002/post_ffn") == [6.0, 6.0, 6.0]
