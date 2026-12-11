"""Complete(d)P (arXiv 2512.22382, Table 1) with standalone AdamW through the roles (--optim.adamw.<role>.*): the
launcher's per-role values, and the depth factor on the embedding (model.embed_multiplier, which scales the stream
norms' eps by its square) in place of the factor on the branches.

1. The roles split the parameters as Table 1 does: the input embedding, the matrices in the blocks (no role: the
   base optim.adamw values), the vectors in the blocks (norm scales, biases, other vectors), the final norm, the
   readout, and the MoE / MoVA routers. CPU.
2. The depth factor c on the branches (each block's output projections and the routed experts' outputs x c) and the
   same model with embed_multiplier 1/c get the same gradients (tests/test_stream_norm_eps.py), so AdamW with
   per-role values takes the same steps: with c a power of 2 the parameters after 3 steps match bit for bit, dense,
   Gekko, MoE and MoVA, unfused (a forward hook on the output projections / the experts is the branch factor;
   Gekko's MEGA branch, wo's output plus the CEMA's, is scaled at its residual's input). GPU.

    PYTHONPATH=. pytest -q tests/test_completedp_adamw.py
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from xllm.config import AdamWConf, AdamWRoleConf, OptimConf
from xllm.optim import build_optimizer
from xllm.optim.muon_spec import split_muon_params
from xllm.optim.roles import param_roles
from xllm.modules.fused_ops.attention.softmax.sca import XATTN_SCA_ENABLED
from tests.test_roles import build as build_small, one_process_group  # noqa: F401 (a fixture: Gekko's CEMA init broadcasts)
from tests.test_stream_norm_eps import GEKKO, TRANSFORMER, TRANSFORMER_MOE, TRANSFORMER_MOVA

C = 0.25  # the depth factor m_L^-alpha; a power of 2
STEPS = 3
SEQ = 2048
# the branch outputs: attention / MoVA output projections, the FFN's and shared experts' fc2, the routed experts
BRANCH_OUT = ("gda.wo", "attention.wo", "mova.wo", "nffn.fc2", "moe.fc2", "moe.experts")
# Gekko's MEGA adds its CEMA output after wo (h = wo(attn) + cema), so its branch is the residual's input h
BRANCH_IN = ("mega.residual",)
# Table 1's AdamW values at m_N = 2, m_L = 4, alpha = 1 (c = m_L^-alpha = 1/4) from the base lr 1e-3, eps 1e-8, wd 0.1.
# The hidden matrices carry no role, so the base optim.adamw values are theirs; every other role sets its own,
# final_norm included, which would otherwise inherit the matrices' width-scaled lr.
LR, EPS, WD = 1e-3, 1e-8, 0.1
ADAMW = OptimConf(optimizer="adamw", adamw=AdamWConf(
    lr=LR / 2, epsilon=EPS / 4 / 2, weight_decay=WD * 2,  # the hidden matrices: lr / m_N, eps / (m_L^alpha m_N), wd m_N
    embed=AdamWRoleConf(lr=LR, epsilon=EPS / 2, weight_decay=WD),
    affine_vector=AdamWRoleConf(lr=LR, epsilon=EPS / 4 / 2, weight_decay=WD),
    bias_vector=AdamWRoleConf(lr=LR, epsilon=EPS / 4 / 2, weight_decay=WD),
    hidden_vector=AdamWRoleConf(lr=LR, epsilon=EPS / 4 / 2, weight_decay=WD),
    final_norm=AdamWRoleConf(lr=LR, epsilon=EPS, weight_decay=WD),
    readout=AdamWRoleConf(lr=LR / 2, epsilon=EPS, weight_decay=WD * 2),
    router=AdamWRoleConf(lr=LR / 2, epsilon=EPS / 4, weight_decay=WD * 2),  # lr m_L^(alpha-1) / m_N, eps m_L^-alpha, wd m_N
))
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
needs_xattn = pytest.mark.skipif(not XATTN_SCA_ENABLED, reason="Gekko's sliding chunk attention (sca_backend xattn) needs xattn")


@pytest.mark.parametrize("arch", ["transformer", "gekko", "moe", "mova"])
def test_roles_are_table_1s(arch):
    model = build_small(arch)
    role_of = param_roles(model)
    hidden = list(model.layers.parameters())
    matrices = {id(p) for p in split_muon_params(model)[0]}
    want = {
        "embed": {id(p) for p in model.embed.parameters()},
        None: {id(p) for p in hidden if id(p) in matrices},  # the hidden matrices: the base values
        "router": {id(p) for n, p in model.layers.named_parameters() if n.endswith("router.weight")},
        "final_norm": {id(p) for p in model.output.final_norm.parameters()},
        "readout": {id(model.output.output.weight)},
    }
    vectors = {id(p) for p in hidden} - want[None] - want["router"]  # the block vectors: norms, biases, convs, CEMA
    got = {role: {i for i, r in role_of.items() if r == role} for role in want}
    assert got == want
    vector_roles = {role_of[i] for i in vectors}
    assert vector_roles <= {"affine_vector", "bias_vector", "hidden_vector"} and "affine_vector" in vector_roles


def build(cfg, branch_scale=None):
    from xllm.models.gekko import Gekko
    from xllm.models.transformer import Transformer
    torch.manual_seed(0)
    model = (Gekko if cfg.arch == "gekko" else Transformer)(cfg, SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))
    if branch_scale is not None:
        hooked = [m.register_forward_hook(lambda m, i, out: out * branch_scale)
                  for n, m in model.named_modules() if n.endswith(BRANCH_OUT)]
        hooked += [m.register_forward_pre_hook(lambda m, args: (args[0] * branch_scale,) + args[1:])
                   for n, m in model.named_modules() if n.endswith(BRANCH_IN)]
        assert len(hooked) >= 2 * cfg.num_layers, hooked
    return model


def train(cfg, branch_scale=None):
    model = build(cfg, branch_scale).cuda().to(torch.bfloat16).train()
    opt, scheduler = build_optimizer(model, ADAMW, 10, "fp32")
    g = torch.Generator().manual_seed(1)
    losses = []
    for _ in range(STEPS):
        tokens = torch.randint(3, cfg.vocab_size, (1, SEQ), generator=g).cuda()
        targets = torch.randint(3, cfg.vocab_size, (1, SEQ), generator=g).cuda()
        loss, _, _ = model(tokens=tokens, targets=targets, multi_segments=False)
        loss = loss.float().sum()
        loss.backward()
        opt.step()
        scheduler.step()
        opt.zero_grad()
        losses.append(loss.detach())
    return torch.stack(losses), {n: p.detach() for n, p in model.named_parameters()}


@gpu
@pytest.mark.parametrize("base", [TRANSFORMER, pytest.param(GEKKO, marks=needs_xattn), TRANSFORMER_MOE, TRANSFORMER_MOVA],
                         ids=["transformer", "gekko", "moe", "mova"])
def test_adamw_steps_match_branch_scale(base, one_process_group):
    want_losses, want = train(base, branch_scale=C)
    got_losses, got = train(replace(base, embed_multiplier=1 / C))
    assert torch.equal(got_losses, want_losses), (got_losses, want_losses)
    differ = [n for n in want if not torch.equal(got[n], want[n])]
    assert differ == [], differ
    # the parameters moved, so the steps are compared, not only the initialisation
    assert not torch.equal(got["layers.0.nffn.fc2.weight"], build(base).layers[0].nffn.fc2.weight.cuda().to(torch.bfloat16))
