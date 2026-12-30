"""Health on hybrid models: every family, on every block a hybrid model is built from."""
import math
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.health.helpers import MASK, MODEL_MATRICES, TARGETS, TOKENS, logged_metrics, record_layer, shard, stats
from tests.health.test_decoder_activations import BLOCK_CONF, BLOCKS
from xllm.config import HealthConf, ModelConf
from xllm.metrics.health import HealthMetricCollector
from xllm.metrics.health_builder import build_health_collector, gekko_stats_layer_ids
from xllm.metrics.matrix_norms import mixer_of
from xllm.models import blocks
from xllm.models.hybrid import HybridModel
from xllm.modules.adaptive_working_memory import AdaptiveWorkingMemory
from xllm.modules.causal_conv import CausalConv1d
from xllm.modules.complex_exponential_moving_average import MultiHeadComplexEMA
from xllm.modules.sliding_chunk_attention import SlidingChunkSoftmaxAttention
from xllm.modules.timestep_decay_norm import TimestepDecayNorm

MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1)
MOVA = dict(num_values=4, num_activated_values=2)  # MoVA layers carry an MoE too
ROUTED = {"dense": {}, "moe": MOE, "mova": MOE | MOVA}
TINY = dict(
    model_dim=8, num_heads=2, ffn_hidden_dim=16, apply_rmsnorm=True, swiglu=True, vocab_size=11,
    chunk_size=4, timenorm_num_groups=2, cema_ndim=2,
    moe_expert_backend="sequential", moe_permutation_backend="torch", mova_backend="sequential",
)
EFFICIENT = [0, 1]  # layer 2 of tiny_hybrid is full attention
AWM_KERNEL = AdaptiveWorkingMemory.forward  # the real one, which runs on CPU; cpu_kernels replaces it
GATES = {"silu": F.silu, "softplus": lambda x: F.softplus(x, beta=math.log(2))}  # a mixer's attn_gate_fn


def passing(x, *others):
    """x, with the (zero) gradient path to everything else its real kernel differentiates."""
    return x + 0.0 * sum(other.sum() for other in others)


def per_head(kernel, v):
    """The kv heads' values, repeated for the query heads that share them."""
    return v.unflatten(-1, (kernel.n_kv_heads, -1)).repeat_interleave(kernel.n_heads // kernel.n_kv_heads, -2).flatten(-2)


@pytest.fixture(autouse=True)
def cpu_kernels(monkeypatch):
    """Stand-ins for the CUDA kernels inside the Gekko and Hare mixers.

    The projections, norms, routers, blocks and the model stay real, so every hook sees the tensors the
    forward really computes. The two branches are told apart by scale: SCA returns its values, AWM twice them.
    """
    if not torch.cuda.is_available():  # Mega's init moves a permutation to CUDA and broadcasts it
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    if not dist.is_initialized():
        monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(TimestepDecayNorm, "forward", lambda self, x, bos_mask=None, count=None, mean=None, var=None:
                        (x * (self.weight + 1.0) + self.bias, count, mean, var))
    monkeypatch.setattr(CausalConv1d, "forward",
                        lambda self, x, state=None, *args, **kwargs: (passing(x, self.weight), state))
    monkeypatch.setattr(MultiHeadComplexEMA, "forward",
                        lambda self, x, hx, bos_mask: (passing(x, *self.parameters()), hx))
    monkeypatch.setattr(SlidingChunkSoftmaxAttention, "forward",
                        lambda self, q, k, v, freqs_cis, prev_k=None, prev_v=None, *args, **kwargs:
                        (passing(per_head(self, v), q, k), prev_k, prev_v))
    monkeypatch.setattr(AdaptiveWorkingMemory, "forward",
                        lambda self, q, k, v, *args, **kwargs: (passing(2 * per_head(self, v), q, k), *[None] * 6))


def tiny_hybrid(efficient, **overrides):
    """Layers 0 and 1 are Gekko or Hare layers, layer 2 is full attention. With an MoE, layer 0 stays dense."""
    cfg = dict(arch="hybrid", efficient_attention_layer=efficient, full_attn_layer_list="2", num_layers=3, **TINY)
    cfg.update(overrides)
    torch.manual_seed(0)
    return HybridModel(ModelConf(**cfg), SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))


def every_family(routed):
    """The health config with every family a hybrid model of this kind can log, sampled every step."""
    return HealthConf(
        enabled=True, log_freq=1, query_key_stats=True, weight_norms=True, gradient_norms=True, logits_stats=True,
        gekko_stats=True, norm_gains=True, moe_stats=routed != "dense", mova_stats=routed == "mova",
    )


def layers_logging(metrics, family):
    return sorted({int(name.split("/")[1][len("layer_"):]) for name in metrics if name.startswith(f"{family}/layer_")})


# One sampled step of a whole model

@pytest.mark.usefixtures("single_process_group")
@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
def test_a_hybrid_step_logs_every_family_for_the_layers_that_have_it(efficient, routed):
    model = shard(tiny_hybrid(efficient, **ROUTED[routed]), "fsdp2")
    collector = build_health_collector(every_family(routed), model, num_layers=3, enabled=True)  # as train.py does

    metrics = logged_metrics(model, targets=TARGETS, loss_scale=1.0, collector=collector)

    every_layer, routed_layers = [0, 1, 2], [] if routed == "dense" else [1, 2]
    for family in ("activation_stats", "q_stats", "k_stats", "weight_norms", "gradient_norms", "norm_gains"):
        assert layers_logging(metrics, family) == every_layer, family
    assert all(f"activation_stats/layer_{i:03d}/{point}/mean" in metrics
               for i in every_layer for point in ("post_attention", "post_ffn"))
    assert "logits_stats/mean" in metrics
    assert layers_logging(metrics, "gekko_stats") == EFFICIENT
    assert layers_logging(metrics, "moe_utilization_stats") == routed_layers
    assert layers_logging(metrics, "mova_value_utilization") == (routed_layers if routed == "mova" else [])
    for path, fqn in MODEL_MATRICES.items():  # the embedding and the LM head, outside the layers
        matrix = model.get_parameter(fqn)
        weight, gradient = matrix.full_tensor().norm().item(), matrix.grad.full_tensor().norm().item()
        assert weight > 0 and gradient > 0
        assert metrics[f"weight_norms/{path}/l2"] == pytest.approx(weight, rel=1e-6)
        assert metrics[f"gradient_norms/{path}/l2"] == pytest.approx(gradient, rel=1e-6)


@pytest.mark.usefixtures("single_process_group")
@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
def test_layerwise_checkpointing_logs_what_a_plain_step_logs(monkeypatch, efficient, routed):
    """Backward runs every checkpointed layer a second time, and nothing is recorded then."""
    monkeypatch.setattr(AdaptiveWorkingMemory, "forward", AWM_KERNEL)
    tokens = torch.cat([TOKENS, TOKENS.flip(1)] * 3, dim=1)  # six chunks, so the memory and its forget gate are in use

    def step(layerwise_ckpt):
        model = shard(tiny_hybrid(efficient, layerwise_ckpt=layerwise_ckpt, apply_awm_gate=True, **ROUTED[routed]), "fsdp2")
        forwards = []
        for layer in model.layers:
            mixer_of(layer)[1].register_forward_hook(lambda module, args, output: forwards.append(module))
        collector = build_health_collector(every_family(routed), model, num_layers=3, enabled=True)
        return logged_metrics(model, tokens, tokens, loss_scale=1.0, collector=collector), len(forwards)

    (plain, plain_forwards), (checkpointed, forwards) = step(False), step(True)

    assert (plain_forwards, forwards) == (3, 6)
    assert checkpointed == plain


@pytest.mark.parametrize("efficient, mixer", [("gekko", "gca"), ("hare", "mega")])
@pytest.mark.parametrize("routed", ROUTED)
@pytest.mark.parametrize("kv_heads", [2, 1])  # as many as the query heads, and one they share
def test_gekko_and_hare_layers_log_the_tensors_their_mixer_computed(monkeypatch, efficient, mixer, routed, kv_heads):
    """Captured at the kernels: AWM is handed the raw queries and keys, SCA the normed ones. The gate, at its projection."""
    model = tiny_hybrid(efficient, num_kv_heads=kv_heads, v_head_dim=2, **ROUTED[routed])  # values narrower than Q/K heads
    seen = {}
    for layer_idx in EFFICIENT:
        getattr(model.layers[layer_idx], mixer).wr.register_forward_hook(
            lambda module, args, output, layer_idx=layer_idx: seen.update({("gate", layer_idx): output.detach()}))

    def spy(kernel, name):
        def forward(self, q, k, v, *args, **kwargs):
            seen[name, self.layer_id] = q.detach(), k.detach(), v.detach()
            return kernel(self, q, k, v, *args, **kwargs)
        return forward

    for name, cls in (("sca", SlidingChunkSoftmaxAttention), ("awm", AdaptiveWorkingMemory)):
        monkeypatch.setattr(cls, "forward", spy(cls.forward, name))

    metrics = logged_metrics(model, gekko_stats_layers=gekko_stats_layer_ids(model))

    def mean(total, count):  # as logged: a float32 total over the count, rounded to float32
        return (total.double() / count).float().item()

    def summary(x):
        return [mean(x.sum(dtype=torch.float32), x.numel()), x.min().item(), x.max().item()]

    for layer_idx in EFFICIENT:
        attention = getattr(model.layers[layer_idx], mixer)
        (raw_query, raw_key, values), (normed_query, normed_key, _) = seen["awm", layer_idx], seen["sca", layer_idx]
        layer = f"layer_{layer_idx:03d}"
        assert stats(metrics, f"q_stats/{layer}") == summary(raw_query)
        assert stats(metrics, f"k_stats/{layer}") == summary(raw_key)
        assert stats(metrics, f"gekko_stats/{layer}/sca_query_l2") == summary(
            normed_query.unflatten(-1, (attention.local_heads, -1)).norm(dim=-1))
        assert stats(metrics, f"gekko_stats/{layer}/sca_key_l2") == summary(
            normed_key.unflatten(-1, (attention.local_kv_heads, -1)).norm(dim=-1))
        branch = per_head(attention.sliding_chunk_attention, values)  # the stand-in kernels return this and twice it
        rms = math.sqrt(branch.norm(dim=-1).square().sum(dtype=torch.float64).item() / branch.numel())
        assert metrics[f"gekko_stats/{layer}/sca_rms"] == rms
        assert metrics[f"gekko_stats/{layer}/awk_rms"] == 2 * rms
        assert metrics[f"gekko_stats/{layer}/awk_energy_fraction"] == 0.8  # 4 / (1 + 4)
        assert metrics[f"gekko_stats/{layer}/awk_live_fraction"] == 1.0  # the stand-in gives every token a memory
        gate = GATES[attention.attn_gate_fn](seen["gate", layer_idx])
        assert stats(metrics, f"gekko_stats/{layer}/output_gate") == summary(gate)
        near_zero = gate.abs().lt(1e-3).sum().item()
        assert metrics[f"gekko_stats/{layer}/output_gate/near_zero_fraction"] == near_zero / gate.numel()


@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
def test_the_working_memory_kernel_reports_its_update_ratio(monkeypatch, efficient, routed):
    """The real kernel. Of two chunks, the second updates the memory: once per sequence, kv head and key coordinate."""
    monkeypatch.setattr(AdaptiveWorkingMemory, "forward", AWM_KERNEL)
    model = tiny_hybrid(efficient, **ROUTED[routed])
    two_chunks = torch.cat([TOKENS, TOKENS.flip(1)], dim=1)

    metrics = logged_metrics(model, two_chunks, gekko_stats_layers=gekko_stats_layer_ids(model))

    for layer_idx in EFFICIENT:
        count, low, high = stats(metrics, f"gekko_stats/layer_{layer_idx:03d}/awk_update_ratio", ("count", "min", "max"))
        assert count == 2 * 2 * 4 and 0 < low <= high <= 1


@pytest.mark.parametrize("efficient", ["gekko", "hare"])
def test_the_unfused_output_layer_logs_logit_stats_over_valid_tokens(efficient):
    model = tiny_hybrid(efficient)
    with torch.no_grad():
        logits, _, _ = model.eval()(TOKENS, multi_segments=False)  # no targets: the model returns logits
    keep = TARGETS.ne(-100) & MASK
    valid = logits[keep]
    # Summed as the collector does, each token's logits and then the tokens, so the mean is exact too.
    mean = logits.sum(dim=-1).masked_fill(~keep, 0.0).sum().item() / valid.numel()

    metrics = logged_metrics(model, TOKENS, TARGETS, MASK, enable_logits_stats=True)

    assert stats(metrics, "logits_stats") == [mean, valid.min().item(), valid.max().item()]


# The collector train.py builds

@pytest.mark.parametrize("family", [
    "query_key_stats", "weight_norms", "gradient_norms", "logits_stats", "gekko_stats", "norm_gains", "moe_stats", "mova_stats",
])
def test_the_builder_turns_on_the_family_the_config_names_and_no_other(family):
    model = tiny_hybrid("gekko", **ROUTED["mova"])

    collector = build_health_collector(HealthConf(enabled=True, log_freq=7, **{family: True}), model, 3, enabled=True)

    on = {
        "query_key_stats": collector.enable_query_key_stats, "weight_norms": collector.enable_weight_norms,
        "gradient_norms": collector.enable_gradient_norms, "logits_stats": collector.enable_logits_stats,
        "gekko_stats": collector.gekko_stats_layers == EFFICIENT, "norm_gains": bool(collector.norm_gains),
        "moe_stats": collector.router_stats_layers.get("moe") == [1, 2],
        "mova_stats": collector.router_stats_layers.get("mova") == [1, 2],
    }
    expected = {family, "query_key_stats"} if family == "gekko_stats" else {family}  # Gekko statistics include Q/K
    assert {name for name, is_on in on.items() if is_on} == expected
    assert (collector.enabled, collector.freq, collector.num_layers) == (True, 7, 3)


def test_a_family_the_model_cannot_log_fails_when_the_collector_is_built_unless_health_is_off():
    model = tiny_hybrid("gekko", full_attn_layer_list="0,1,2")  # no layer has Gekko statistics

    with pytest.raises(ValueError, match="no Gekko or Hare layer"):
        build_health_collector(every_family("dense"), model, num_layers=3, enabled=True)
    assert not build_health_collector(every_family("dense"), model, num_layers=3, enabled=False).enabled


# Weight norms: every parameter of every block

# Metric path -> parameter name inside the mixer or channel; optional parameters are logged when present.
PROJECTIONS = {f"attention/{letter}_proj": f"w{letter}.weight" for letter in "qkvo"}
GATED = {
    **PROJECTIONS, "attention/output_gate": "wr.weight", "attention/output_gate/bias": "wr.bias",
    "attention/query_norm": "query_norm.weight", "attention/key_norm": "key_norm.weight",
    "attention/time_norm/weight": "timenorm.weight", "attention/time_norm/bias": "timenorm.bias",
    "attention/forget_gate": "forget_gate.weight", "attention/forget_gate/alphabet": "forget_gate.alphabet",
}
MIXERS = {
    "attention": {**PROJECTIONS, "attention/output_gate": "wr.weight"},
    "mova": {**PROJECTIONS, "attention/output_gate": "wr.weight"},
    "gca": {**GATED, **{f"attention/{letter}_conv": f"{letter}_conv.weight" for letter in "qkv"}},
    "mega": {**GATED, **{
        f"attention/{ema}/{name}": f"{ema}.{name}"
        for ema in ("cema", "kv_cema") for name in ("alpha", "delta", "theta", "gamma")
    }},
}
CHANNELS = {
    "nffn": {"mlp/gate_proj": "fc1.weight", "mlp/up_proj": "fc3.weight", "mlp/down_proj": "fc2.weight"},
    "moe": {"moe/router": "router.weight"},
}
CHANNEL_NORMS = {"nffn": "mlp/norm", "moe": "moe/norm"}
EXPERTS = {"gate_proj": "weight1", "down_proj": "weight2", "up_proj": "weight3"}
OPTIONS = {
    "default": {},
    "gates": dict(apply_bias_term=True, apply_awm_gate=True, apply_attn_gate=True),
    "affine_norms": dict(apply_bias_term=True, apply_rmsnorm=False),
}


def block_of(name, **overrides):
    torch.manual_seed(0)
    return getattr(blocks, name)(ModelConf(**{**BLOCKS[name][0], **BLOCK_CONF, **overrides}), layer_id=0)


class OneBlockModel(torch.nn.Module):
    """What matrix norms read off a model: its decoder layers, its embedding (l2 of 2) and its LM head (l2 of 4)."""

    def __init__(self, block):
        super().__init__()
        self.layers = torch.nn.ModuleList([block])
        self.embed = torch.nn.Embedding(2, 2)
        self.output = torch.nn.Sequential()  # the output layer keeps the LM head under its own "output"
        self.output.output = torch.nn.Linear(2, 2, bias=False)
        torch.nn.init.constant_(self.embed.weight, 1.0)
        torch.nn.init.constant_(self.output.output.weight, 2.0)

    def forward(self, x):
        return x


def _shard_block(block, backend):
    """Shard a model of one decoder layer. FSDP1 builds its handles on the first forward."""
    model = shard(OneBlockModel(block), backend)
    if backend == "fsdp1":
        model(torch.zeros(1))
    return model


def _weight_norms(model):
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1, enable_weight_norms=True)
    collector.begin_step(1)
    record_layer(collector, 0, torch.ones(1))
    collector.end_forward()
    collector.record_matrix_norms(model)
    logged = {}
    collector.flush(SimpleNamespace(log=lambda metrics, step, **_: logged.update(metrics)), 1)
    norms = {name: value for name, value in logged.items() if name.startswith("weight_norms/")}
    assert (norms.pop("weight_norms/embedding/l2"), norms.pop("weight_norms/lm_head/l2")) == (2.0, 4.0)
    return norms


def expected_weight_norms(block, mixer, channel):
    """(metric -> l2 with packed values and experts sliced by hand, the parameters left unlogged)."""
    parameters = dict(block.named_parameters())
    named = {path: f"{mixer}.{name}" for path, name in MIXERS[mixer].items()}
    named.update({path: f"{channel}.{name}" for path, name in CHANNELS[channel].items()})
    if mixer in ("gca", "mega"):
        named.update({f"{CHANNEL_NORMS[channel]}/{name}": f"{channel}.norm.{name}" for name in ("weight", "bias")})
    tensors = {path: parameters.pop(fqn) for path, fqn in named.items() if fqn in parameters}
    attention = getattr(block, mixer)
    if hasattr(attention, "n_values"):
        tensors["mova/router"] = parameters.pop(f"{mixer}.router.weight")
        values = tensors.pop("attention/v_proj").chunk(attention.n_values)
        tensors.update({f"mova/values/value_{i:03d}/v_proj": value for i, value in enumerate(values)})
    if channel == "moe":
        for projection, name in EXPERTS.items():
            for i, expert in enumerate(parameters.pop(f"moe.experts.{name}").chunk(block.moe.n_experts)):
                tensors[f"moe/experts/expert_{i:03d}/{projection}"] = expert
    return {f"weight_norms/layer_000/{path}/l2": tensor.norm().item() for path, tensor in tensors.items()}, parameters


@pytest.mark.usefixtures("single_process_group")
@pytest.mark.parametrize("backend", ["fsdp1", "fsdp2"])
@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_weight_norms_cover_every_parameter_of_every_block(name, options, backend):
    _, mixer, _, channel, _ = BLOCKS[name]
    block = block_of(name, **OPTIONS[options])
    with torch.no_grad():
        for parameter in block.parameters():  # norms and biases start at zero
            parameter.normal_()
    expected, unlogged = expected_weight_norms(block, mixer, channel)

    logged = _weight_norms(_shard_block(block, backend))

    # A Transformer layer leaves its two norms to the norm_gains family; Gekko and Hare layers log everything.
    norms = set() if mixer in ("gca", "mega") else {f"{mixer}.norm", f"{channel}.norm"}
    assert {fqn.rsplit(".", 1)[0] for fqn in unlogged} == norms
    assert logged == pytest.approx(expected)


@pytest.mark.usefixtures("single_process_group")
def test_a_missing_required_gekko_parameter_is_an_error():
    block = block_of("GekkoBlock")
    block.gca.q_conv.register_parameter("weight", None)

    with pytest.raises(RuntimeError, match="Expected 16 matrix parameters for layer 0, found 15"):
        _weight_norms(_shard_block(block, "fsdp2"))


# What the config accepts

FUSED = dict(fused_block=True, causal_attn_backend="flash")  # a fused block needs an attention backend


@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
@pytest.mark.parametrize("extra", [{}, dict(apply_awm_gate=True), FUSED], ids=["default", "forget_gate", "fused"])
def test_the_config_accepts_every_family_on_a_hybrid_model(efficient, routed, extra):
    model = ModelConf(arch="hybrid", efficient_attention_layer=efficient, num_layers=3, **TINY, **ROUTED[routed], **extra)

    every_family(routed).check(model)


@pytest.mark.parametrize("health, model", [
    (dict(weight_norms=True), dict(arch="hybrid", efficient_attention_layer="gekko")),  # weights need no gradient
    (dict(gradient_norms=True), dict(arch="transformer")),  # a Transformer builds no forget gate
])
def test_the_forget_gate_rule_stops_only_gradient_norms_on_a_fused_hybrid(health, model):
    HealthConf(enabled=True, **health).check(ModelConf(num_layers=3, apply_awm_gate=True, **TINY, **FUSED, **model))


@pytest.mark.parametrize("health, model, message", [
    (dict(gekko_stats=True), dict(arch="transformer"), "Gekko statistics require model.arch=hybrid"),
    (dict(), dict(arch="hybrid", efficient_attention_layer="gekko", attn_act_func="softdelta"), "softmax attention"),
    (dict(gradient_norms=True), dict(arch="hybrid", efficient_attention_layer="gekko", apply_awm_gate=True, **FUSED),
     "AWM forget gate"),
])
def test_the_config_rejects_what_a_model_cannot_log(health, model, message):
    with pytest.raises(AssertionError, match=message):
        HealthConf(enabled=True, **health).check(ModelConf(num_layers=3, **TINY, **model))
