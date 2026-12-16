"""Health on hybrid models: every family, on every block a hybrid model is built from."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from tests.health.helpers import logged_metrics, stats
from xllm.config import ModelConf
from xllm.metrics.health import gekko_stats_layer_ids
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


def layers_logging(metrics, family):
    return sorted({int(name.split("/")[1][len("layer_"):]) for name in metrics if name.startswith(f"{family}/layer_")})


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
