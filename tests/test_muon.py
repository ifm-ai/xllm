"""Muon on FSDP2-sharded parameters against a dense reference.

    torchrun --nproc_per_node=8 tests/test_muon.py

Matrices are sharded on dim 0 like FSDP2 (uneven shards, empty shards, blocks that span
several ranks, column blocks and block grids that cut every shard). After a few steps the
sharded optimizer must match per-block Newton-Schulz on the full matrices; whole-matrix mode
must match microsoft/dion, and the AdamW group must match torch.optim.AdamW. A run saved and reloaded the
way train.py does it (DCP, or torch.save per rank) must continue bit for bit like an uninterrupted one.
"""
import copy
import math
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_ckpt
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from tests.optim_conf import optim_conf
from xllm.config import OptimConf
from xllm.distributed import initialize_model_parallel
from xllm.distributed.wrap import enable_wrap, wrap
from xllm.optim.muon import Muon, build_muon, newton_schulz, split_muon_params
from xllm.optim.muon_spec import muon_spec, register_muon
from xllm.optim import restore_optimizer_config
from xllm.utils import get_model_state, get_sharded_optimizer_state, set_model_state, set_sharded_optimizer_state

# (shape, how the test weight is cut into Newton-Schulz blocks)
MATRICES = [
    ((2048, 1536), muon_spec("(h d) m", fan_out="d", fan_in="m", d=256)),       # wq, one block per head
    ((1024, 1536), muon_spec("(h d) m", fan_out="d", fan_in="m", d=512)),       # wk, blocks of 2 heads
    ((1536, 2048), muon_spec()),                                               # wo
    ((4096, 1536), muon_spec()),                                               # fc1
    ((96, 64), muon_spec("(h d) m", fan_out="d", fan_in="m", d=32)),           # blocks across shard boundaries
    ((100, 37), muon_spec()),                                                  # uneven shards
    ((6, 300), muon_spec("(h d) m", fan_out="d", fan_in="m", d=2)),            # fewer rows than ranks: empty shards
    ((1536, 2048), muon_spec("o (h i)", fan_out="o", fan_in="i", i=256)),      # wo per head: blocks span every rank
    ((96, 64), muon_spec("(a r) (b c)", fan_out="r", fan_in="c", r=32, c=32)),  # 3 x 2 boxes cut both ways
    ((48, 160), muon_spec("(h i) o", fan_out="o", fan_in="i", i=24)),          # stored [in, out]: fan_out 160
]
WHOLE = muon_spec()


def row_boxes(shape, n):
    """n equal row ranges, all columns."""
    rows, cols = shape
    size = rows // n
    return [(r, r + size, 0, cols) for r in range(0, rows, size)]


# no weight decay in the Muon checks: the comparison is on the orthogonalized update only
CFG = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, muon_momentum=0.95, weight_decay=0.0,
                beta1=0.9, beta2=0.95, epsilon=1e-8)
CFG_PLAIN_RMS = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, muon_momentum=0.95, weight_decay=0.0,
                          beta1=0.9, beta2=0.95, epsilon=1e-8, muon_nesterov=False, muon_adjust_lr="rms_norm")
CFG_MATRIX_SCALE = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, muon_momentum=0.95, weight_decay=0.0,
                             beta1=0.9, beta2=0.95, epsilon=1e-8, muon_scale_shape="whole")
CFG_ADAMW = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, weight_decay=0.1, beta1=0.9, beta2=0.95,
                      epsilon=1e-8)
CFG_NORMED = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, muon_momentum=0.95, weight_decay=0.0,
                       beta1=0.9, beta2=0.95, epsilon=1e-8, muon_normed_lr=0.01)
STEPS = 3


def make(mesh, seed):
    torch.manual_seed(seed)
    full = [torch.randn(s, device="cuda") for s, _ in MATRICES]
    vecs = [torch.randn(64, device="cuda"), torch.randn(10, 7, device="cuda")]
    grads = [[torch.randn_like(t) for t in full + vecs] for _ in range(STEPS)]
    params = [nn.Parameter(distribute_tensor(t.clone(), mesh, [Shard(0)])) for t in full + vecs]
    return full, vecs, grads, params


def dense_muon(full, specs, grads, cfg):
    """Reference: every block orthogonalized on its own, on full matrices; the update is scaled in
    fp32 by a block's fans (muon.scale_shape=block) or by the whole weight's (whole)."""
    mom = [torch.zeros_like(x) for x in full]
    for step_grads in grads:
        for x, m, g, spec in zip(full, mom, step_grads, specs):
            m.mul_(cfg.muon.momentum).add_(g)
            u = (g + cfg.muon.momentum * m if cfg.muon.nesterov else m).to(torch.bfloat16)
            out = torch.empty_like(u)
            for b in spec.blocks(tuple(x.shape)):
                blk = u[b.r0:b.r1, b.c0:b.c1]
                o = newton_schulz((blk if blk.shape[0] <= blk.shape[1] else blk.mT)[None])[0]
                out[b.r0:b.r1, b.c0:b.c1] = o if blk.shape[0] <= blk.shape[1] else o.mT
            fan_out, fan_in = spec.fans(tuple(x.shape), per_block=cfg.muon.scale_shape == "block")
            scale = 0.2 * math.sqrt(max(fan_out, fan_in)) if cfg.muon.adjust_lr == "rms_norm" else math.sqrt(fan_out / fan_in)
            x.mul_(1 - cfg.muon.lr * cfg.muon.weight_decay).add_(out.float(), alpha=-cfg.muon.lr * scale)
    return full


def dense_normed(full, specs, grads, cfg):
    """Reference for the size-free step (muon.normed_lr): per block, the direction loses its part along the block's
    weight, the update is normed_lr * (the block's RMS singular value) * U V^T, and the block returns to its size."""
    mom = [torch.zeros_like(x) for x in full]
    for step_grads in grads:
        for x, m, g, spec in zip(full, mom, step_grads, specs):
            m.mul_(cfg.muon.momentum).add_(g)
            u = (g + cfg.muon.momentum * m if cfg.muon.nesterov else m).to(torch.bfloat16)
            for b in spec.blocks(tuple(x.shape)):
                w, blk = x[b.r0:b.r1, b.c0:b.c1], u[b.r0:b.r1, b.c0:b.c1]
                size = w.norm()
                blk = blk - ((blk.float() * w).sum() / size**2 * w).to(blk.dtype)
                o = newton_schulz((blk if blk.shape[0] <= blk.shape[1] else blk.mT)[None])[0]
                w.sub_((o if blk.shape[0] <= blk.shape[1] else o.mT).float(),
                       alpha=cfg.muon.normed_lr * size.item() / math.sqrt(min(w.shape)))
                w.mul_(size / w.norm())
    return full


def block_sizes(full, specs):
    return torch.stack([x[b.r0:b.r1, b.c0:b.c1].norm() for x, spec in zip(full, specs) for b in spec.blocks(tuple(x.shape))])


def run_sharded(opt_cls, grad_mesh, model_params, grads, **kw):
    opt = opt_cls(**kw)
    for step_grads in grads:
        for p, g in zip(model_params, step_grads):
            p.grad = distribute_tensor(g, grad_mesh, [Shard(0)])
        opt.step()
    return [p.full_tensor() for p in model_params]


def update_error(got, want, init):
    """Max relative difference of the parameter updates (final - initial)."""
    return max(((a - x) - (b - x)).abs().max().item() / ((b - x).abs().max().item() + 1e-12)
               for a, b, x in zip(got, want, init))


def check(name, got, want, init, tol):
    err = update_error(got, want, init)
    if dist.get_rank() == 0:
        print(f"{name}: max relative error {err:.2e} (tol {tol:.0e})")
    assert err < tol, name


def check_registration(mesh):
    """Specs registered on layers survive fully_shard and .cuda() and decide the Muon / AdamW split."""
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(64, 128, bias=False)
            self.wo = nn.Linear(128, 64, bias=False)
            self.fc = nn.Linear(64, 64)
            register_muon(self.wq, layout="(h d) m", fan_out="d", fan_in="m", d=32)
            register_muon(self.wo)
            register_muon(self.fc)

    # same as models/build.py: each layer wrapped, then .cuda() (swaps the DTensor params), then the root
    with enable_wrap(mesh=mesh):
        model = wrap(nn.Sequential(wrap(Layer().cuda()), nn.Linear(64, 8)).cuda())
    muon, specs, names, adamw = split_muon_params(model)
    layer = model[0]
    assert muon == [layer.wq.weight, layer.wo.weight, layer.fc.weight], "wrong Muon params"
    assert all(hasattr(p, "to_local") for p in muon), "Muon params are not the sharded ones"
    assert names == ["*.wq.weight", "*.wo.weight", "*.fc.weight"] and [str(s) for s in specs] == ["(h d) m", "o i", "o i"], (names, specs)
    assert [len(s.blocks(tuple(p.shape))) for s, p in zip(specs, muon)] == [4, 1, 1]
    assert len(adamw) == 3  # fc.bias, unregistered Linear weight and bias
    if dist.get_rank() == 0:
        print("registered specs survive fully_shard and .cuda() and split params as expected")


def check_model_blocks():
    """register_muon in the real blocks gives the Blocks of the marks it replaced: wq / wr one row
    block per head, wk / wv one per KV head,
    wo / FFN whole; experts one per expert, shared experts whole; MoVA's wv one per value and KV head."""
    import dataclasses
    from xllm.configuration import ConfStore
    from xllm.models.blocks import (
        GekkoBlock, GekkoMoEBlock, GekkoMoVABlock,
        HareBlock, HareMoEBlock, HareMoVABlock,
    )
    from xllm.models.transformer import TransformerBlock, TransformerMoEBlock

    def expected(parent, attr, shape):
        heads = getattr(parent, "n_heads", None) or getattr(parent, "num_heads", None)
        kv_heads = getattr(parent, "n_kv_heads", None) or getattr(parent, "num_kv_heads", None)
        n = {"wq": heads, "wr": heads, "wk": kv_heads, "wv": kv_heads}.get(attr, 1)
        if type(parent).__name__ == "Expert":
            n = parent.n_experts
        if attr == "wv" and hasattr(parent, "n_values"):  # MoVA: one block per value projection and kv head
            n *= parent.n_values
        return row_boxes(shape, n)

    gekko_moe = dict(num_experts=8, num_activated_experts=2, num_shared_experts=1, expert_inter_dim=512)

    # (config, block, overrides, registered weights: the marked ones, plus experts and shared experts)
    # softdelta: since 3570f08 its forward raises NotImplementedError and it has no second key (wk not doubled)
    # and no forget logit (no wr unless apply_attn_gate), so it registers the same weights as softmax
    cases = [("k2-horizon-0.9B", TransformerBlock, {}, 7), ("k2-horizon-0.9B", TransformerBlock, {"attn_act_func": "softdelta"}, 7),
             ("hybrid-gekko-0.9B", GekkoBlock, {}, 8), ("hybrid-gekko-0.9B", GekkoBlock, {"attn_act_func": "softdelta"}, 8),
             ("hybrid-gekko-4B", GekkoBlock, {}, 8), ("k2-horizon-moe-36B-a4B", TransformerMoEBlock, {}, 11),
             ("hybrid-gekko-0.9B", GekkoMoEBlock, gekko_moe, 11),
             ("hybrid-gekko-0.9B", GekkoMoVABlock, gekko_moe | dict(num_values=4, num_activated_values=2), 11),
             ("hybrid-hare-0.9B", HareBlock, {}, 8), ("hybrid-hare-0.9B", HareMoEBlock, gekko_moe, 11),
             ("hybrid-hare-0.9B", HareMoVABlock, gekko_moe | dict(num_values=4, num_activated_values=2), 11),
             # v_head_dim != head_dim: wv's blocks must use v_head_dim (wrong on main before d0a7fbd)
             ("hybrid-hare-0.9B", HareMoVABlock, gekko_moe | dict(num_values=4, num_activated_values=2, v_head_dim=128),
              11)]
    for name, cls, overrides, n_registered in cases:
        block = cls(dataclasses.replace(ConfStore[name], **overrides), layer_id=0)
        checked = []
        for parent in block.modules():
            for attr in ("wq", "wk", "wv", "wr", "wo", "wg", "fc1", "fc2", "fc3", "weight1", "weight2", "weight3"):
                child = getattr(parent, attr, None)
                owner, pname = (parent, attr) if isinstance(child, nn.Parameter) else (child, "weight")
                spec = (getattr(owner, "muon_specs", None) or {}).get(pname) if owner is not None else None
                if spec is None:
                    continue
                shape = tuple(getattr(owner, pname).shape)
                blocks = spec.blocks(shape)
                assert [(b.r0, b.r1, b.c0, b.c1) for b in blocks] == expected(parent, attr, shape), (name, overrides, attr, spec)
                assert spec.fans(shape, per_block=True) == blocks[0].shape, (name, attr, spec)  # all stored [out, in]
                checked.append(attr)
        n_specs = sum(len(getattr(m, "muon_specs", None) or {}) for m in block.modules())
        assert len(checked) == n_specs == n_registered, (name, overrides, checked, n_specs)
        if dist.get_rank() == 0:
            print(f"{name} {overrides or ''}: Blocks as before for {sorted(set(checked))} ({len(checked)} weights)")


def check_resume_config_wins(mesh):
    """State loading restores checkpoint settings; training explicitly applies config overrides."""
    n = len(MATRICES)
    _, _, grads, params = make(mesh, seed=2)
    old = Muon(params[:n], [WHOLE] * n, params[n:], mesh, CFG_ADAMW)  # weight decay 0.1, eps 1e-8
    for step_grads in grads:
        for p, g in zip(params, step_grads):
            p.grad = distribute_tensor(g, mesh, [Shard(0)])
        old.step()
    saved = copy.deepcopy(old.state_dict())
    assert [g["weight_decay"] for g in saved["param_groups"]] == [0.1, 0.1]
    cfg = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, weight_decay=0.05, muon_weight_decay=0.2,
                    beta1=0.9, beta2=0.95, epsilon=1e-6)
    new = Muon(params[:n], [WHOLE] * n, params[n:], mesh, cfg)
    new.load_state_dict(saved)
    assert [g["weight_decay"] for g in new.param_groups] == [0.1, 0.1]
    restore_optimizer_config(new, cfg)
    assert [g["weight_decay"] for g in new.param_groups] == [0.2, 0.05], new.param_groups
    assert [g["eps"] for g in new.param_groups] == [1e-6, 1e-6]
    for p in params[:n]:
        assert torch.equal(new.state[p]["momentum"].to_local(), old.state[p]["momentum"].to_local())
    for p in params[n:]:
        for k in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(new.state[p][k].to_local(), old.state[p][k].to_local()), k
    if dist.get_rank() == 0:
        print("resume: momentum and moments reloaded, configured weight decay and eps kept")


class ResumeNet(nn.Module):
    """A small FSDP2 model for the checkpoint test: per-head blocks, a matrix whose rows do not split evenly over
    the ranks, and biases and a gain on AdamW."""

    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(64, 96, bias=False)
        register_muon(self.wq, layout="(h d) m", fan_out="d", fan_in="m", d=32)
        self.fc1 = nn.Linear(64, 100)
        register_muon(self.fc1)
        self.fc2 = nn.Linear(100, 64)
        register_muon(self.fc2)
        self.gain = nn.Parameter(torch.ones(64))

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x))) * self.gain + self.wq(x)[..., :64]


def check_resume_checkpoint(mesh, dcp):
    """Save and reload as train.py does (dcp_for_optimizer true: DCP; false: torch.save of each rank's state), into a
    model and optimizer built from another seed: the next steps must equal an uninterrupted run bit for bit."""
    cfg = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, weight_decay=0.1, beta1=0.9, beta2=0.95, epsilon=1e-8)
    rank = dist.get_rank()

    def build(seed):
        torch.manual_seed(seed)
        model = ResumeNet().cuda()
        fully_shard(model, mesh=mesh)
        return model, build_muon(model, cfg)

    def train(model, opt, steps):
        for step in steps:
            torch.manual_seed(1000 * step + rank)  # each rank its own batch, the same at every run
            model(torch.randn(8, 64, device="cuda")).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

    def flat_state(model, opt):
        params = {n: p.detach().to_local().clone() for n, p in model.named_parameters()}
        names = {id(p): n for n, p in model.named_parameters()}
        state = {(names[id(p)], k): v.to_local().clone() if hasattr(v, "to_local") else v.clone()
                 for p, st in opt.state.items() for k, v in st.items() if torch.is_tensor(v)}
        return params, state

    ref, ref_opt = build(0)
    train(ref, ref_opt, range(6))
    want_params, want_state = flat_state(ref, ref_opt)

    obj = [tempfile.mkdtemp(prefix="muon_resume_", dir=os.environ.get("MUON_TEST_TMPDIR"))]
    dist.broadcast_object_list(obj, src=0)
    ckpt = Path(obj[0])
    first, first_opt = build(0)
    train(first, first_opt, range(3))
    dist_ckpt.save(get_model_state(first), checkpoint_id=ckpt / "model")
    if dcp:
        dist_ckpt.save(get_sharded_optimizer_state(first, first_opt, True), checkpoint_id=ckpt / "optim")
    else:
        torch.save(get_sharded_optimizer_state(first, first_opt, False), ckpt / f"optim{rank:06d}.pt")
    dist.barrier()

    resumed, resumed_opt = build(1)  # another init: every weight and moment must come from the checkpoint
    model_state = get_model_state(resumed)
    dist_ckpt.load(model_state, checkpoint_id=ckpt / "model")
    set_model_state(resumed, model_state)
    if dcp:
        optim_state = get_sharded_optimizer_state(resumed, resumed_opt, True)
        dist_ckpt.load(optim_state, checkpoint_id=ckpt / "optim")
    else:
        optim_state = torch.load(ckpt / f"optim{rank:06d}.pt", map_location="cpu", weights_only=False)
    set_sharded_optimizer_state(resumed, resumed_opt, optim_state, dcp)
    restore_optimizer_config(resumed_opt, cfg)
    train(resumed, resumed_opt, range(3, 6))
    got_params, got_state = flat_state(resumed, resumed_opt)

    assert got_state.keys() == want_state.keys(), (sorted(got_state), sorted(want_state))
    for name, want in want_params.items():
        assert torch.equal(got_params[name], want), f"dcp={dcp}: {name} differs from the uninterrupted run"
    for key, want in want_state.items():
        assert torch.equal(got_state[key], want), f"dcp={dcp}: optimizer state {key} differs from the uninterrupted run"

    # negative control: the same weights with a fresh optimizer (momenta and moments lost) must not match
    fresh, _ = build(1)
    model_state = get_model_state(fresh)
    dist_ckpt.load(model_state, checkpoint_id=ckpt / "model")
    set_model_state(fresh, model_state)
    fresh_opt = build_muon(fresh, cfg)
    train(fresh, fresh_opt, range(3, 6))
    lost, _ = flat_state(fresh, fresh_opt)
    diff = torch.tensor([max((lost[n].float() - w.float()).abs().max().item() if w.numel() else 0.0
                             for n, w in want_params.items())], device="cuda")
    dist.all_reduce(diff, op=dist.ReduceOp.MAX)
    assert diff.item() > 0, "a fresh optimizer gives the same weights: the test does not see the optimizer state"
    dist.barrier()
    if rank == 0:
        shutil.rmtree(ckpt)
        kinds = sorted({k for _, k in want_state})
        print(f"resume ({'DCP' if dcp else 'torch.save per rank'}): 3 + 3 steps equal 6 uninterrupted steps bit for "
              f"bit (weights and {kinds}); a fresh optimizer differs by {diff.item():.2e}")


def check_reshard_checkpoint(mesh):
    """DCP resharding (resume on another node count): a checkpoint saved with FSDP over all ranks loads onto meshes
    with fewer shards and replicas; the whole weights, Muon momenta and AdamW moments equal the saved ones bit for
    bit, and training goes on (the block plan is rebuilt for the new mesh)."""
    cfg = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.02, weight_decay=0.1, beta1=0.9, beta2=0.95, epsilon=1e-8)
    rank, n = dist.get_rank(), dist.get_world_size()

    def build(seed, m):
        torch.manual_seed(seed)
        model = ResumeNet().cuda()
        fully_shard(model, mesh=m)
        return model, build_muon(model, cfg)

    def train(model, opt, steps):
        for step in steps:
            torch.manual_seed(1000 * step + rank)
            model(torch.randn(8, 64, device="cuda")).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

    def whole(t):
        return t.full_tensor() if hasattr(t, "full_tensor") else t.clone()

    def full_state(model, opt):
        names = {id(p): n for n, p in model.named_parameters()}
        params = {n: whole(p.detach()) for n, p in model.named_parameters()}
        state = {(names[id(p)], k): whole(v) for p, st in opt.state.items() for k, v in st.items() if torch.is_tensor(v)}
        return params, state

    obj = [tempfile.mkdtemp(prefix="muon_reshard_", dir=os.environ.get("MUON_TEST_TMPDIR"))]
    dist.broadcast_object_list(obj, src=0)
    ckpt = Path(obj[0])
    first, first_opt = build(0, mesh)
    train(first, first_opt, range(3))
    want_params, want_state = full_state(first, first_opt)
    dist_ckpt.save(get_model_state(first), checkpoint_id=ckpt / "model")
    dist_ckpt.save(get_sharded_optimizer_state(first, first_opt, True), checkpoint_id=ckpt / "optim")
    dist.barrier()

    shapes = [(rep, n // rep) for rep in (2, 4) if n % rep == 0 and n // rep > 1]
    for rep, dp in shapes:  # like models/build.py with replicas: the (cp, dp) mesh, FSDP over dp
        m = init_device_mesh("cuda", (rep, dp), mesh_dim_names=("cp", "dp"))
        resumed, resumed_opt = build(1, m)
        model_state = get_model_state(resumed)
        dist_ckpt.load(model_state, checkpoint_id=ckpt / "model")
        set_model_state(resumed, model_state)
        optim_state = get_sharded_optimizer_state(resumed, resumed_opt, True)
        dist_ckpt.load(optim_state, checkpoint_id=ckpt / "optim")
        set_sharded_optimizer_state(resumed, resumed_opt, optim_state, True)
        restore_optimizer_config(resumed_opt, cfg)
        got_params, got_state = full_state(resumed, resumed_opt)
        assert got_state.keys() == want_state.keys(), (rep, dp, sorted(got_state), sorted(want_state))
        for name, want in want_params.items():
            assert torch.equal(got_params[name], want), f"reshard to {rep} x {dp}: weight {name} differs"
        for key, want in want_state.items():
            assert torch.equal(got_state[key], want), f"reshard to {rep} x {dp}: optimizer state {key} differs"
        train(resumed, resumed_opt, range(3, 5))
        assert all(torch.isfinite(p.detach().to_local()).all() for p in resumed.parameters()), (rep, dp)
    dist.barrier()
    if rank == 0:
        shutil.rmtree(ckpt)
        print(f"reshard: a DCP checkpoint from FSDP over {n} ranks loads onto (replicas x shards) "
              f"{', '.join(f'{r} x {d}' for r, d in shapes)} with weights, momenta and moments equal bit for bit")


def check_tensor_parallel(rep=1, tp=2):
    """TP x FSDP (x replicas, as with context parallel): each TP rank holds its TP-local shard of every weight,
    sharded on dim 0 over its dp group and replicated over `rep` groups (the FSDP mesh's replicate dim, where
    context-parallel ranks sit). Blocks may sit inside a TP rank (heads), be cut by TP (wo, FFN) or straddle
    the TP boundary; TP, FSDP and the replicas are independent. The result must match the dense reference on
    the whole (TP=1) weights, on every replica."""
    dp = dist.get_world_size() // (rep * tp)
    if rep == 1:
        mesh3 = init_device_mesh("cuda", (dp, tp), mesh_dim_names=("dp", "tp"))
        fsdp_mesh, places = mesh3["dp"], [Shard(0)]
        dp_mesh = fsdp_mesh
    else:  # like models/build.py: the (cp, dp) plane of a (cp, dp, tp) mesh, or (cp, dp) without TP
        if tp > 1:
            mesh3 = init_device_mesh("cuda", (rep, dp, tp), mesh_dim_names=("cp", "dp", "tp"))
            fsdp_mesh = mesh3["cp", "dp"]
        else:
            mesh3, fsdp_mesh = None, init_device_mesh("cuda", (rep, dp), mesh_dim_names=("cp", "dp"))
        places, dp_mesh = [Replicate(), Shard(0)], fsdp_mesh["dp"]
    tp_group = mesh3["tp"].get_group() if tp > 1 else None
    tp_rank = mesh3["tp"].get_local_rank() if tp > 1 else 0
    # (shape, TP-split dim, layout kwargs): a spec with and without the TP declaration
    cases = [
        ((2048, 1536), 0, dict(layout="(h d) m", fan_out="d", fan_in="m", d=256)),      # wq: whole heads per TP rank
        ((1536, 2048), 1, dict(layout="o (h i)", fan_out="o", fan_in="i", i=256)),      # wo per head: heads per TP rank
        ((1536, 2048), 1, dict()),                                                       # wo whole: TP cuts the matrix
        ((4096, 1536), 0, dict()),                                                       # fc1: TP cuts the matrix
        ((1536, 4096), 1, dict()),                                                       # fc2: TP cuts the matrix
        ((2048, 1536), 0, dict(layout="(h d) m", fan_out="h d", fan_in="m", d=256)),    # all heads one matrix, TP cuts it
        ((768, 1536), 0, dict(layout="(h d) m", fan_out="d", fan_in="m", d=256)),       # a block straddles the TP boundary
    ]
    local_specs = [muon_spec(tp_dim=d, **kw) for _, d, kw in cases]
    global_specs = [muon_spec(**kw) for _, _, kw in cases]
    for cfg in (CFG, CFG_MATRIX_SCALE):
        torch.manual_seed(3)
        full = [torch.randn(s, device="cuda") for s, _, _ in cases]
        grads = [[torch.randn_like(t) for t in full] for _ in range(STEPS)]
        shard = lambda t, d: t.chunk(tp, dim=d)[tp_rank].contiguous()
        params = [nn.Parameter(distribute_tensor(shard(t, d), fsdp_mesh, places)) for t, (_, d, _) in zip(full, cases)]
        opt = Muon(params, local_specs, [], dp_mesh, cfg, tp_group=tp_group)
        for step_grads in grads:
            for p, g, (_, d, _) in zip(params, step_grads, cases):
                p.grad = distribute_tensor(shard(g, d), fsdp_mesh, places)
            opt.step()
        got = []
        for p, (_, d, _) in zip(params, cases):
            if tp == 1:
                got.append(p.full_tensor())
                continue
            parts = [torch.empty_like(p.full_tensor()) for _ in range(tp)]
            dist.all_gather(parts, p.full_tensor().contiguous(), group=tp_group)
            got.append(torch.cat(parts, dim=d))
        want = dense_muon([x.clone() for x in full], global_specs, grads, cfg)
        check(f"muon TP={tp} replicas={rep} dp={dp} scale={cfg.muon.scale_shape} "
              f"vs dense reference", got, want, full, 3e-2)
        if cfg is CFG and tp > 1:  # negative control: orthogonalizing each rank's half on its own is a different update
            cut = [2, 3, 4, 5]  # the weights whose matrix TP cuts
            ref_whole_halves = []
            for i in cut:
                d = cases[i][1]
                ref_whole_halves.append(torch.cat([
                    dense_muon([full[i].chunk(tp, dim=d)[t].clone()], [global_specs[i]],
                               [[g[i].chunk(tp, dim=d)[t]] for g in grads], cfg)[0] for t in range(tp)], dim=d))
            err = update_error([got[i] for i in cut], ref_whole_halves, [full[i] for i in cut])
            if dist.get_rank() == 0:
                print(f"negative control: TP halves orthogonalized separately differ by {err:.2e}")
            assert err > 0.3, "TP assembly is indistinguishable from per-half Newton-Schulz"
    if dist.get_rank() == 0:
        print(f"TP={tp} replicas={rep}: per-head and TP-assembled weights match the dense reference")


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    n = len(MATRICES)

    for heads, cfg in ((True, CFG), (False, CFG), (True, CFG_PLAIN_RMS), (True, CFG_MATRIX_SCALE)):
        specs = [spec if heads else WHOLE for _, spec in MATRICES]  # heads=False: every matrix one block
        full, vecs, grads, params = make(mesh, seed=0)
        got = run_sharded(Muon, mesh, params[:n], [g[:n] for g in grads], muon_params=params[:n],
                          specs=specs, adamw_params=[], mesh=mesh, cfg=cfg)
        want = dense_muon([x.clone() for x in full], specs, [g[:n] for g in grads], cfg)
        check(f"muon heads={heads} scale={cfg.muon.scale_shape} nesterov={cfg.muon.nesterov} "
              f"adjust={cfg.muon.adjust_lr} vs dense reference", got, want, full, 3e-2)
        if heads and cfg is CFG:
            # negative controls: per-head vs whole-matrix, and block vs matrix scale, must differ far beyond the tolerance
            whole_ref = dense_muon([x.clone() for x in full], [WHOLE] * n, [g[:n] for g in grads], cfg)
            other_scale = dense_muon([x.clone() for x in full], specs, [g[:n] for g in grads], CFG_MATRIX_SCALE)
            err_whole = update_error(got[:4], whole_ref[:4], full[:4])
            err_scale = update_error(got[:4], other_scale[:4], full[:4])
            swapped = specs[:-1] + [muon_spec("(h o) i", fan_out="o", fan_in="i", o=24)]  # same boxes, fans swapped
            as_out_in = dense_muon([x.clone() for x in full], swapped, [g[:n] for g in grads], cfg)
            err_fan = update_error(got[-1:], as_out_in[-1:], full[-1:])
            if dist.get_rank() == 0:
                print(f"negative controls: per-head vs whole-matrix {err_whole:.2e}, block vs matrix scale {err_scale:.2e}, "
                      f"[in, out] weight read as [out, in] {err_fan:.2e}")
            assert err_whole > 0.3, "per-head blocks are indistinguishable from whole matrices"
            assert err_scale > 0.3, "block and matrix scales are indistinguishable"
            assert err_fan > 0.3, "the fan_out dim does not change the update scale"

    # size-free step on normed weights: the matrices whose blocks are row ranges (wq, wk, one-block matrices, blocks
    # across shard boundaries, uneven and empty shards), all normed
    k = 7
    specs = [replace(spec, normed=True) for _, spec in MATRICES[:k]]
    full, vecs, grads, params = make(mesh, seed=0)
    got = run_sharded(Muon, mesh, params[:k], [g[:k] for g in grads], muon_params=params[:k],
                      specs=specs, adamw_params=[], mesh=mesh, cfg=CFG_NORMED)
    want = dense_normed([x.clone() for x in full[:k]], specs, [g[:k] for g in grads], CFG_NORMED)
    check("muon size-free step (normed_lr) vs dense reference", got, want, full[:k], 3e-2)
    drift = (block_sizes(got, specs) / block_sizes(full[:k], specs) - 1).abs().max().item()
    err_plain = update_error(got, dense_muon([x.clone() for x in full[:k]], specs, [g[:k] for g in grads], CFG_NORMED), full[:k])
    if dist.get_rank() == 0:
        print(f"size-free step: largest change of a block's size {drift:.1e}; vs plain Muon {err_plain:.2e}")
    assert drift < 1e-5, "a normed block changed size"
    assert err_plain > 0.3, "the size-free step is indistinguishable from plain Muon"
    # normed_lr = 0: the normed weights take plain Muon
    _, _, _, params = make(mesh, seed=0)
    got = run_sharded(Muon, mesh, params[:k], [g[:k] for g in grads], muon_params=params[:k],
                      specs=specs, adamw_params=[], mesh=mesh, cfg=CFG)
    check("normed weights at normed_lr 0 vs plain dense reference", got,
          dense_muon([x.clone() for x in full[:k]], specs, [g[:k] for g in grads], CFG), full[:k], 3e-2)

    full, vecs, grads, params = make(mesh, seed=0)
    got = run_sharded(Muon, mesh, params, grads, muon_params=params[:n], specs=[WHOLE] * n,
                      adamw_params=params[n:], mesh=mesh, cfg=CFG_ADAMW)
    ref = [nn.Parameter(v.clone()) for v in vecs]
    adamw = torch.optim.AdamW(ref, lr=CFG_ADAMW.adamw.lr, betas=(CFG_ADAMW.adamw.beta1, CFG_ADAMW.adamw.beta2),
                              eps=CFG_ADAMW.adamw.epsilon, weight_decay=CFG_ADAMW.adamw.weight_decay)
    for step_grads in grads:
        for p, g in zip(ref, step_grads[n:]):
            p.grad = g
        adamw.step()
    check("adamw group vs torch.optim.AdamW", got[n:], [p.detach() for p in ref], vecs, 1e-4)

    try:
        from dion import Muon as DionMuon
    except ImportError:
        DionMuon = None
    if DionMuon is not None:
        # the original matrices only: the [in, out] one is for the fan_out-dim control above; against dion
        # (both reading it as [out, in]) bf16 Newton-Schulz rounding gives it 3.5e-2 at seed 1, 1.7e-2 at seeds 2-3
        k = n - 1
        full, vecs, grads, params = make(mesh, seed=1)
        got = run_sharded(Muon, mesh, params[:k], [g[:k] for g in grads], muon_params=params[:k],
                          specs=[WHOLE] * k, adamw_params=[], mesh=mesh, cfg=CFG)
        _, _, _, dparams = make(mesh, seed=1)
        want = run_sharded(
            lambda **kw: DionMuon(**kw), mesh, dparams[:k], [g[:k] for g in grads],
            params=[{"params": dparams[:k], "algorithm": "muon", "lr": CFG.muon.lr}],
            distributed_mesh=mesh, mu=CFG.muon.momentum, nesterov=CFG.muon.nesterov, weight_decay=CFG.muon.weight_decay,
            epsilon=CFG.adamw.epsilon, adjust_lr="spectral_norm", use_polar_express=False,
        )
        check("muon whole-matrix vs dion.Muon", got, want, full[:k], 3e-2)

    check_registration(mesh)
    initialize_model_parallel(1, 1, timeout=600)
    check_model_blocks()
    check_resume_config_wins(mesh)
    check_resume_checkpoint(mesh, dcp=True)
    check_resume_checkpoint(mesh, dcp=False)
    check_reshard_checkpoint(mesh)
    check_tensor_parallel()
    check_tensor_parallel(rep=2, tp=2)  # replicas (context parallel) x TP x FSDP
    check_tensor_parallel(rep=2, tp=1)  # replicas x FSDP

    if dist.get_rank() == 0:
        print("MUON_TEST_OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
