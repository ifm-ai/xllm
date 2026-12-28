"""SO(4) hyper-connections, residual_func ohc and ohc_ortho, on CPU: python -m pytest -q tests/test_ohc.py"""
import itertools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import tests.health.helpers as helpers  # stands in for the GPU-only packages, before any xllm import
from tests.health.test_hybrid import cpu_kernels  # noqa: F401  (autouse: the Gekko and Hare kernels on CPU)
from xllm.config import ModelConf
from xllm.models.hybrid import HybridModel
from xllm.models.transformer import Transformer
from xllm.modules.fused_ops import rejection
from xllm.modules.residual import build_residual
from xllm.modules.residual.hc.ohc import ROTATION_SCALE, quaternion_rotation
from xllm.modules.rms_norm import GroupRMSNorm

HEADS, DIM = 2, 12  # residual heads of 6 channels: not a power of two
TINY = dict(
    num_layers=2, model_dim=DIM, num_heads=2, ffn_hidden_dim=20, apply_rmsnorm=True, swiglu=True, vocab_size=11,
    chunk_size=4, timenorm_num_groups=2, cema_ndim=2, residual_heads=HEADS,
    moe_expert_backend="sequential", moe_permutation_backend="torch", mova_backend="sequential",
)
MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1)
ROUTING = {"dense": {}, "moe": MOE, "mova": MOE | dict(num_values=4, num_activated_values=2)}
MIXER = {
    "transformer": {},
    "gekko": dict(arch="hybrid", efficient_attention_layer="gekko"),
    "hare": dict(arch="hybrid", efficient_attention_layer="hare"),
}
TOKENS = torch.tensor([[3, 7, 5, 9], [4, 4, 8, 6]])


@pytest.fixture(autouse=True)
def cpu_norms(monkeypatch):
    monkeypatch.setattr(GroupRMSNorm, "forward", helpers.cpu_rms_norm_forward)


def tiny_model(mixer, routing, **overrides):
    cfg = ModelConf(**(TINY | MIXER[mixer] | ROUTING[routing] | overrides))
    torch.manual_seed(0)
    return (Transformer if mixer == "transformer" else HybridModel)(cfg, SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))


def gates(model):
    return {name: p for name, p in model.named_parameters() if ".res_read." in name or ".res_write." in name}


def lively(func, eps):
    """A read and a write far from their start: real rotations, gates spread over their range. FP64."""
    torch.manual_seed(0)
    pair = build_residual(func, DIM, 4, HEADS, eps)
    with torch.no_grad():
        for module in pair:
            module.weight.mul_(50.0)
            module.scale.fill_(0.02)
            module.bias.normal_(std=0.5)
    return [module.double() for module in pair]


def by_loops(read, write, streams, y):
    """The same read and write, one token and one head at a time."""
    B, L, N, D = streams.shape
    d = D // HEADS
    ref = SimpleNamespace(h=torch.zeros_like(y), moved=torch.zeros_like(streams), out=torch.zeros_like(streams),
                          k=torch.zeros_like(y), b=torch.zeros(B, L, HEADS, N, dtype=y.dtype))
    for i, j, head in itertools.product(range(B), range(L), range(HEADS)):
        cols, rows = slice(head * d, (head + 1) * d), slice(head * N * d, (head + 1) * N * d)
        X = streams[i, j, :, cols]
        v = X.flatten() / (X.square().mean() + read.eps).sqrt()
        ref.h[i, j, cols] = torch.sigmoid(read.scale[head] * (v @ read.weight[rows]) + read.bias[head]) @ X
        logits = v @ write.weight[rows]
        b = 2.0 * torch.sigmoid(write.scale[head] * logits[:N] + write.bias[head, :N])
        moved = quaternion_rotation(ROTATION_SCALE * logits[N:] + write.bias[head, N:]) @ X
        k, update = b @ moved, y[i, j, cols]
        if write.ortho_write:
            update = rejection(update[None], (k / (k.square().mean() + write.eps).sqrt())[None])[0]
        ref.b[i, j, head], ref.k[i, j, cols], ref.moved[i, j, :, cols] = b, k, moved
        ref.out[i, j, :, cols] = moved + b[:, None] * update
    return ref


def energy(streams):
    """Per token and residual head, over that head's channels of all four streams."""
    return streams.unflatten(-1, (HEADS, -1)).square().sum((-3, -1))


def hamilton(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return torch.stack([a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2])


def test_the_transport_is_the_rotation_q_x_conj_r():
    torch.manual_seed(0)
    logits, x = torch.randn(8, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
    one, conj = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64), torch.tensor([1.0, -1, -1, -1], dtype=torch.float64)
    q, r = F.normalize(logits[:4] + one, dim=0), F.normalize(logits[4:] + one, dim=0)

    R = quaternion_rotation(logits)

    assert torch.allclose(R @ x, hamilton(hamilton(q, x), r * conj), rtol=0, atol=1e-14)
    assert torch.allclose(R.T @ R, torch.eye(4, dtype=torch.float64), rtol=0, atol=1e-14)
    assert torch.linalg.det(R).item() == pytest.approx(1.0, abs=1e-14)
    assert torch.equal(quaternion_rotation(torch.zeros(8)), torch.eye(4))


@pytest.mark.parametrize("func", ["ohc", "ohc_ortho"])
def test_read_and_write_match_a_loop_over_tokens_and_heads(func):
    read, write = lively(func, eps=1e-6)
    streams, y = torch.randn(2, 3, 4, DIM, dtype=torch.float64), torch.randn(2, 3, DIM, dtype=torch.float64)

    ref = by_loops(read, write, streams, y)

    assert ref.b.min() < 0.5 and ref.b.max() > 1.5 and not torch.allclose(ref.moved, streams, atol=0.1)
    assert torch.allclose(read(streams), ref.h, rtol=1e-12, atol=0)
    assert torch.allclose(write(y, streams), ref.out, rtol=1e-12, atol=1e-14)


def test_zero_logits_read_the_mean_and_add_the_whole_output():
    read, write = build_residual("ohc", DIM, 4, HEADS, 1e-6)
    torch.nn.init.zeros_(read.weight), torch.nn.init.zeros_(write.weight)
    streams, y = torch.randn(2, 3, 4, DIM, dtype=torch.float64), torch.randn(2, 3, DIM, dtype=torch.float64)

    assert torch.allclose(read.double()(streams), streams.mean(-2), rtol=1e-7, atol=0)  # the bias -log 3 is stored in FP32
    assert torch.equal(write.double()(y, streams), streams + y.unsqueeze(-2))


def test_the_orthogonal_write_only_adds_energy():
    read, write = lively("ohc_ortho", eps=0.0)
    streams, y = torch.randn(2, 3, 4, DIM, dtype=torch.float64), torch.randn(2, 3, DIM, dtype=torch.float64)
    ref = by_loops(read, write, streams, y)

    out = write(y, streams)
    update = out - ref.moved
    along = F.cosine_similarity(update.unflatten(-1, (HEADS, -1)), ref.k.unflatten(-1, (HEADS, -1)).unsqueeze(-3), dim=-1)

    assert torch.allclose(energy(ref.moved), energy(streams), rtol=1e-13, atol=0)  # a rotation moves energy, no more
    assert along.abs().max() < 1e-6  # the rejection op rounds its coefficient to FP32
    assert torch.allclose(energy(out), energy(streams) + energy(update), rtol=1e-6, atol=0)
    assert (energy(update) > 0.1).all()


def test_an_output_that_would_shrink_the_streams_is_removed():
    read, write = lively("ohc_ortho", eps=0.0)
    streams = torch.randn(2, 3, 4, DIM, dtype=torch.float64)
    ref = by_loops(read, write, streams, torch.zeros(2, 3, DIM, dtype=torch.float64))
    shrinking = -(ref.k.unflatten(-1, (HEADS, -1)) / ref.b.square().sum(-1, keepdim=True)).flatten(-2)

    kept = write(shrinking, streams)
    write.ortho_write = False
    plain = write(shrinking, streams)

    assert (energy(plain) < 0.99 * energy(streams)).all()
    assert torch.allclose(kept, ref.moved, rtol=0, atol=1e-6)  # the rejection op rounds its coefficient to FP32


@pytest.mark.parametrize("single, multi", [("base", "ohc"), ("ortho", "ohc_ortho")])
@pytest.mark.parametrize("routing", ROUTING)
def test_identity_gates_give_the_single_stream_model(routing, single, multi):
    # eps 0: the read then returns twice the stream and the output layer sees four times it, which every norm undoes exactly
    want_model = tiny_model("transformer", routing, residual_func=single, rmsnorm_eps=0.0)
    model = tiny_model("transformer", routing, residual_func=multi, residual_stream_width=4, rmsnorm_eps=0.0)
    keys = model.load_state_dict(want_model.state_dict(), strict=False)
    assert set(keys.missing_keys) == set(gates(model)) and not keys.unexpected_keys
    with torch.no_grad():
        for name, p in gates(model).items():
            if ".res_read." in name or name.endswith("weight"):
                p.zero_()  # read gates 1/2, write gates 1, no rotation

    got, want = (m.eval()(TOKENS, multi_segments=False)[0] for m in (model, want_model))

    assert torch.equal(got, want)


@pytest.mark.parametrize("func", ["ohc", "ohc_ortho"])
@pytest.mark.parametrize("routing", ROUTING)
@pytest.mark.parametrize("mixer", MIXER)
def test_every_block_type_trains_its_gates(mixer, routing, func):
    model = tiny_model(mixer, routing, residual_func=func, residual_stream_width=4)

    logits, _, _ = model.eval()(TOKENS, multi_segments=False)
    logits.float().square().mean().backward()

    sublayers = sum(2 for _ in model.layers)
    assert len(gates(model)) == 6 * sublayers
    assert [name for name, p in gates(model).items() if p.grad is None or not p.grad.abs().sum() > 0] == []
    assert torch.isfinite(logits).all()


def test_the_parameter_count_includes_the_gates():
    model = tiny_model("transformer", "dense", residual_func="ohc", residual_stream_width=4)

    assert model.num_parameters()[0] == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("overrides", [
    dict(residual_stream_width=1), dict(residual_stream_width=4, residual_heads=None),
    dict(residual_stream_width=4, fused_block=True, causal_attn_backend="flash"),
], ids=["one_stream", "no_heads", "fused_block"])
def test_config_refuses_what_ohc_cannot_run(overrides):
    with pytest.raises(AssertionError, match="ohc"):
        ModelConf(**(TINY | dict(residual_func="ohc") | overrides))
