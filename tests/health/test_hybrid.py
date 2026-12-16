"""Health on hybrid models: every family, on every block a hybrid model is built from."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from tests.health.helpers import MASK, TARGETS, TOKENS, logged_metrics, shard, stats
from tests.health.test_decoder_activations import BLOCK_CONF, BLOCKS
from xllm.config import HealthConf, ModelConf
from xllm.distributed import FullyShardedDataParallel
from xllm.metrics.health import HealthMetricCollector, gekko_stats_layer_ids, norm_gain_modules
from xllm.models import blocks
from xllm.models.hybrid import HybridModel
from xllm.modules.adaptive_working_memory import AdaptiveWorkingMemory
from xllm.modules.causal_conv import CausalConv1d
from xllm.modules.complex_exponential_moving_average import MultiHeadComplexEMA
from xllm.modules.moe import mova_layer_ids
from xllm.modules.moe.moe import moe_layer_ids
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


def passing(x, *others):
    """x, with the (zero) gradient path to everything else its real kernel differentiates."""
    return x + 0.0 * sum(other.sum() for other in others)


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
                        (passing(v, q, k), prev_k, prev_v))
    monkeypatch.setattr(AdaptiveWorkingMemory, "forward",
                        lambda self, q, k, v, *args, **kwargs: (passing(2 * v, q, k), *[None] * 6))


def tiny_hybrid(efficient, **overrides):
    """Layers 0 and 1 are Gekko or Hare layers, layer 2 is full attention. With an MoE, layer 0 stays dense."""
    cfg = dict(arch="hybrid", efficient_attention_layer=efficient, full_attn_layer_list="2", num_layers=3, **TINY)
    cfg.update(overrides)
    torch.manual_seed(0)
    return HybridModel(ModelConf(**cfg), SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))


def families(model, routed):
    """Every family the model can log, with its layer lists resolved the way train.py resolves them."""
    router_stats_layers = {"moe": moe_layer_ids(model)} if routed != "dense" else {}
    if routed == "mova":
        router_stats_layers["mova"] = mova_layer_ids(model)
    return dict(
        enable_query_key_stats=True, enable_weight_norms=True, enable_gradient_norms=True, enable_logits_stats=True,
        gekko_stats_layers=gekko_stats_layer_ids(model), norm_gains=norm_gain_modules(model),
        router_stats_layers=router_stats_layers,
    )


def layers_logging(metrics, family):
    return sorted({int(name.split("/")[1][len("layer_"):]) for name in metrics if name.startswith(f"{family}/layer_")})


# One sampled step of a whole model

@pytest.mark.usefixtures("single_process_group")
@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
def test_a_hybrid_step_logs_every_family_for_the_layers_that_have_it(efficient, routed):
    model = tiny_hybrid(efficient, **ROUTED[routed])
    flags = families(model, routed)

    metrics = logged_metrics(shard(model, "fsdp2"), targets=TARGETS, loss_scale=1.0, **flags)

    every_layer, routed_layers = [0, 1, 2], [] if routed == "dense" else [1, 2]
    for family in ("activation_stats", "q_stats", "k_stats", "weight_norms", "gradient_norms", "norm_gains"):
        assert layers_logging(metrics, family) == every_layer, family
    assert all(f"activation_stats/layer_{i:03d}/{point}/mean" in metrics
               for i in every_layer for point in ("post_attention", "post_ffn"))
    assert "logits_stats/mean" in metrics
    assert layers_logging(metrics, "gekko_stats") == EFFICIENT
    assert layers_logging(metrics, "moe_utilization_stats") == routed_layers
    assert layers_logging(metrics, "mova_value_utilization") == (routed_layers if routed == "mova" else [])


@pytest.mark.parametrize("efficient, mixer", [("gekko", "gca"), ("hare", "mega")])
@pytest.mark.parametrize("routed", ROUTED)
def test_gekko_and_hare_layers_log_the_tensors_their_mixer_computed(monkeypatch, efficient, mixer, routed):
    """Captured at the kernels: AWM is handed the raw queries and keys, SCA the normed ones."""
    model = tiny_hybrid(efficient, **ROUTED[routed])
    seen = {}

    def spy(kernel, name):
        def forward(self, q, k, v, *args, **kwargs):
            seen[name, self.layer_id] = q.detach(), k.detach(), v.detach()
            return kernel(self, q, k, v, *args, **kwargs)
        return forward

    for name, cls in (("sca", SlidingChunkSoftmaxAttention), ("awm", AdaptiveWorkingMemory)):
        monkeypatch.setattr(cls, "forward", spy(cls.forward, name))

    metrics = logged_metrics(model, gekko_stats_layers=gekko_stats_layer_ids(model))

    def summary(x):
        return [x.mean().item(), x.min().item(), x.max().item()]

    for layer_idx in EFFICIENT:
        attention = getattr(model.layers[layer_idx], mixer)
        (raw_query, raw_key, values), (normed_query, normed_key, _) = seen["awm", layer_idx], seen["sca", layer_idx]
        layer = f"layer_{layer_idx:03d}"
        assert stats(metrics, f"q_stats/{layer}") == pytest.approx(summary(raw_query), rel=1e-5)
        assert stats(metrics, f"k_stats/{layer}") == pytest.approx(summary(raw_key), rel=1e-5)
        assert stats(metrics, f"gekko_stats/{layer}/sca_query_l2") == pytest.approx(
            summary(normed_query.unflatten(-1, (attention.local_heads, -1)).norm(dim=-1)), rel=1e-5)
        assert stats(metrics, f"gekko_stats/{layer}/sca_key_l2") == pytest.approx(
            summary(normed_key.unflatten(-1, (attention.local_kv_heads, -1)).norm(dim=-1)), rel=1e-5)
        rms = values.square().mean().sqrt().item()  # the stand-in kernels return v and 2v
        assert metrics[f"gekko_stats/{layer}/sca_rms"] == pytest.approx(rms, rel=1e-5)
        assert metrics[f"gekko_stats/{layer}/awk_rms"] == pytest.approx(2 * rms, rel=1e-5)
        assert metrics[f"gekko_stats/{layer}/awk_energy_fraction"] == pytest.approx(0.8)


@pytest.mark.parametrize("efficient", ["gekko", "hare"])
def test_the_unfused_output_layer_logs_logit_stats_over_valid_tokens(efficient):
    model = tiny_hybrid(efficient)
    with torch.no_grad():
        logits, _, _ = model.eval()(TOKENS, multi_segments=False)  # no targets: the model returns logits
    valid = logits[TARGETS.ne(-100) & MASK]

    metrics = logged_metrics(model, TOKENS, TARGETS, MASK, enable_logits_stats=True)

    assert stats(metrics, "logits_stats") == pytest.approx([x.item() for x in (valid.mean(), valid.min(), valid.max())])


@pytest.mark.parametrize("efficient", ["gekko", "hare"])
def test_full_attention_layers_log_query_key_stats_but_no_gekko_stats(efficient):
    model = tiny_hybrid(efficient)

    metrics = logged_metrics(model, gekko_stats_layers=gekko_stats_layer_ids(model))

    assert layers_logging(metrics, "q_stats") == [0, 1, 2]
    assert layers_logging(metrics, "gekko_stats") == EFFICIENT


# Which layers owe Gekko statistics

@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
def test_gekko_stats_layers_are_the_ones_with_a_working_memory(efficient, routed):
    assert gekko_stats_layer_ids(tiny_hybrid(efficient, **ROUTED[routed])) == EFFICIENT


def test_a_model_without_gekko_or_hare_layers_fails_when_the_layers_are_resolved():
    with pytest.raises(ValueError, match="no Gekko or Hare layer"):
        gekko_stats_layer_ids(tiny_hybrid("gekko", full_attn_layer_list="0,1,2"))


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
    "mega": {**GATED, **{f"attention/cema/{name}": f"cema.{name}" for name in ("alpha", "delta", "theta", "gamma")}},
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


def _shard_block(block, backend, monkeypatch):
    """Shard one decoder layer. FSDP1 builds its handles on the first forward, so run an identity one."""
    if backend == "fsdp1":
        wrapped = FullyShardedDataParallel(block, device_id=torch.device("cpu"))
        monkeypatch.setattr(type(block), "forward", lambda self, x, *args, **kwargs: (x, None, None))
        wrapped(torch.zeros(1, 4, 8))
        return wrapped
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    fully_shard(block, mesh=init_device_mesh("cpu", (1,)))
    return SimpleNamespace(layers=[block])  # the FSDP2 path reads decoder layers off the model


def _weight_norms(model):
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=1, enable_weight_norms=True)
    collector.begin_step(1)
    collector.record_activation(0, torch.ones(1))
    collector.end_forward()
    collector.record_matrix_norms(model)
    logged = {}
    collector.flush(SimpleNamespace(log=lambda metrics, step, **_: logged.update(metrics)), 1)
    return {name: value for name, value in logged.items() if name.startswith("weight_norms/")}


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
def test_weight_norms_cover_every_parameter_of_every_block(monkeypatch, name, options, backend):
    _, mixer, _, channel, _ = BLOCKS[name]
    block = block_of(name, **OPTIONS[options])
    with torch.no_grad():
        for parameter in block.parameters():  # norms and biases start at zero
            parameter.normal_()
    expected, unlogged = expected_weight_norms(block, mixer, channel)

    logged = _weight_norms(_shard_block(block, backend, monkeypatch))

    # A Transformer layer leaves its two norms to the norm_gains family; Gekko and Hare layers log everything.
    norms = set() if mixer in ("gca", "mega") else {f"{mixer}.norm", f"{channel}.norm"}
    assert {fqn.rsplit(".", 1)[0] for fqn in unlogged} == norms
    assert logged == pytest.approx(expected, rel=1e-5)


@pytest.mark.usefixtures("single_process_group")
def test_a_missing_required_gekko_parameter_is_an_error(monkeypatch):
    block = block_of("GekkoBlock")
    block.gca.q_conv.register_parameter("weight", None)

    with pytest.raises(RuntimeError, match="Expected 16 matrix parameters for layer 0, found 15"):
        _weight_norms(_shard_block(block, "fsdp2", monkeypatch))


# What the config accepts

EVERY_FAMILY = dict(
    enabled=True, query_key_stats=True, weight_norms=True, gradient_norms=True, logits_stats=True,
    gekko_stats=True, norm_gains=True,
)


@pytest.mark.parametrize("efficient", ["gekko", "hare"])
@pytest.mark.parametrize("routed", ROUTED)
def test_the_config_accepts_every_family_on_a_hybrid_model(efficient, routed):
    model = ModelConf(arch="hybrid", efficient_attention_layer=efficient, num_layers=3, **TINY, **ROUTED[routed])

    HealthConf(**EVERY_FAMILY, moe_stats=routed != "dense", mova_stats=routed == "mova").check(model)


@pytest.mark.parametrize("health, model, message", [
    (dict(gekko_stats=True), dict(arch="transformer"), "Gekko statistics require model.arch=hybrid"),
    (dict(), dict(arch="hybrid", efficient_attention_layer="gekko", attn_act_func="softdelta"), "softmax attention"),
])
def test_the_config_rejects_what_a_model_cannot_log(health, model, message):
    with pytest.raises(AssertionError, match=message):
        HealthConf(enabled=True, **health).check(ModelConf(num_layers=3, **TINY, **model))
