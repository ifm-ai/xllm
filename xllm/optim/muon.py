"""Muon on FSDP2 with per-head orthogonalization; AdamW for the parameters it does not take.

Modules register their Muon weights in __init__ (muon_spec.register_muon); build_muon hands them to Muon.
For one Muon weight W [rows, cols]:

- Block: a box of W that Newton-Schulz orthogonalizes on its own (the whole weight, one head, one expert);
  a weight's Blocks tile it. From the model (register_muon), not from the sharding.
- region: the box of W that one rank stores (FSDP2 Shard(0) of its TP-local chunk: contiguous rows); the
  all-to-alls run over the dp x TP plane.
- slice: the overlap of a Block with one rank's region.
- owner: the rank that assembles a Block from its slices and runs Newton-Schulz on it: the rank storing
  most of it, then the least loaded. A Block whose only slice is its owner's is local: no communication.

Example: wk [8, 4] in 2 row Blocks of 4 rows on 3 ranks (torch.chunk: rows 0-2, 3-5, 6-7):

    rank 0  rows 0-2  a          block 0 = rows 0-3 = cat(a, b1), owner rank 0 (stores 3 rows)
    rank 1  rows 3-5  b1 | b2    block 1 = rows 4-7 = cat(b2, c), owner rank 1 (tie with rank 2)
    rank 2  rows 6-7  c          b1 and b2 are rank 1's slices of blocks 0 and 1
"""
import math
from collections import Counter
from logging import getLogger

import torch
import torch.distributed as dist
import xllm_extension.ops as xllm_ops
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer
from torch.optim.adamw import adamw

from xllm.config import OptimConf

from .muon_spec import Block, MuonSpec, box_index, name_pattern, split_muon_params

logger = getLogger()

# Newton-Schulz steps X <- a X + b (X X^T) X + c (X X^T)^2 X: each applies p(s) = a s + b s^3 + c s^5 to the singular
# values. Polar Express (arXiv 2505.16932): each p is the minimax fit of 1 on the range the previous steps leave,
# from [5e-6, 1.01]; fitted above a cushion of 0.05 of the range's top (so no p dips near 0 inside it, where rounding
# would flip a sign) and 1% above it. Remez in quad precision (ns-kda/remez.c: ./remez 5e-6 10 0.01 0.05); in exact
# arithmetic s in [5e-6, 1] ends within 6.4e-4 of 1. One step of maximal slope, six growth steps (x4 on the small
# singular values each), three that settle at 1; a decade more range costs 1.7 growth steps.
NS_COEFFS = (
    (6.6855200767111675, -17.811269767700782, 12.619541303795451),
    (4.016121039752612, -3.861087728177999, 0.9871918227003456),
    (4.016121039752612, -3.861087728177999, 0.9871918227003456),
    (4.016121039752612, -3.861087728177999, 0.9871918227003456),
    (4.016121039752612, -3.861087728177999, 0.9871918227003456),
    (4.016121039752612, -3.861087728177999, 0.9871918227003456),
    (4.016121039752612, -3.861087728177999, 0.9871918227003456),
    (3.5317473485934125, -3.1933510939607896, 0.8003768663284491),
    (2.208349178851437, -1.5644228507785432, 0.39619085595596076),
    (1.875462903821662, -1.2413664092067973, 0.36605354058469686),
)


# eps of Newton-Schulz's scale s (below): X is first brought to max|x| in [1, 2), so s >= 1 unless the block is all
# zeros, where s = eps; c / s^4 must stay finite in fp32 (eps >= ~4e-10). Not tied to AdamW's epsilon.
NS_EPS = 1e-7


def newton_schulz(X: Tensor, eps: float = NS_EPS) -> Tensor:
    """U S V^T -> U V^T for a stack of matrices [B, m, n], in fp16, in X's layout.

    - The steps run on the smaller Gram matrix: A = X X^T and X <- a X + B X, or for a tall X, A = X^T X and
      X <- a X + X B (B = b A + c A^2 is symmetric), so a tall X is never transposed into a copy.
    - X is first divided by the power of two at or below max|x| (U V^T does not change; exact in bf16):
      ||A^2||_F squares X's entries eight times over, which underflows fp32 for ||X||_F below ~1e-5 (s = eps,
      X / s far above 1, the steps overflow to NaN).
    - X is scaled by s = ||A^2||_F^(1/4) >= s_max, 5% more for rounding: within k^(1/8) of s_max where ||X||_F is
      within k^(1/2) (k = min(m, n)), so the small singular values start higher. s comes from the first step's A^2
      and folds into that step: p(X / s) = (a X + (b / s^2 A + c / s^4 A^2) X) / s.
    - The first step runs in bf16, whose range holds any X; the others in fp16, whose 3 more mantissa bits bring the
      singular values above 5e-6 of the largest to 1 within ~1e-3 (smaller ones stay proportionally small: noise
      directions are not lifted). The sums run in cuBLAS epilogues (baddbmm's alpha / beta), in fp32."""
    tall = X.shape[-2] > X.shape[-1]

    def gram(X):
        return X.mT @ X if tall else X @ X.mT

    def step(X, B, a):  # a X + X B, or a X + B X
        return torch.baddbmm(X, X, B, beta=a) if tall else torch.baddbmm(X, B, X, beta=a)

    X = X.to(torch.bfloat16)
    n = X.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)  # max|x|: nothing is squared, cannot underflow
    X = X / torch.exp2(torch.floor(torch.log2(n)))                  # a power of two: exact in bf16, no second rounding
    A = gram(X)
    AA = A @ A
    s = AA.float().norm(dim=(-2, -1), keepdim=True).pow(0.25) * 1.05 + eps
    (a, b, c), *rest = NS_COEFFS
    B = (AA.float() * (c / s**4) + A.float() * (b / s**2)).bfloat16()
    X = torch.div(step(X, B, a), s, out=torch.empty_like(X, dtype=torch.half))
    for a, b, c in rest:
        A = gram(X)
        X = step(X, torch.baddbmm(A, A, A, beta=b, alpha=c), a)  # B = b A + c A^2
    return X


def group_hparams(cfg: OptimConf, algorithm: str) -> dict:
    """Param-group hyperparameters that OptimConf sets for "muon" or "adamw" (single source of truth)."""
    if algorithm == "muon":
        m = cfg.muon
        return {"lr": m.lr, "momentum": m.momentum, "nesterov": m.nesterov, "adjust_lr": m.adjust_lr,
                "scale_shape": m.scale_shape, "weight_decay": m.weight_decay}
    a = cfg.adamw
    return {"lr": a.lr, "betas": (a.beta1, a.beta2), "weight_decay": a.weight_decay}


def muon_group(cfg: OptimConf, params: list, lr: float | None = None, weight_decay: float | None = None,
               adjust_lr: str | None = None, role: str | None = None) -> dict:
    """A Muon param group at optim.muon's values; lr / weight_decay / adjust_lr replace them when given. role: the
    Muon role's name (--optim.muon.<role>.*); None: the base group, which has no role key."""
    group = dict(params=params, algorithm="muon", **group_hparams(cfg, "muon"))
    for key, value in (("lr", lr), ("weight_decay", weight_decay), ("adjust_lr", adjust_lr)):
        if value is not None:
            group[key] = value
    if role is not None:
        group["role"] = role
    return group


def adamw_group(cfg: OptimConf, params: list, lr: float | None = None, eps: float | None = None,
                weight_decay: float | None = None) -> dict:
    """An AdamW param group at the configured values; lr / eps / weight_decay replace them when given."""
    group = dict(params=params, algorithm="adamw", eps=cfg.adamw.epsilon, **group_hparams(cfg, "adamw"))
    if lr is not None:
        group["lr"] = lr
    if eps is not None:
        group["eps"] = eps
    if weight_decay is not None:
        group["weight_decay"] = weight_decay
    return group


class Muon(Optimizer):
    """Muon for FSDP2 parameters sharded on dim 0, with AdamW for the rest. Each step: momentum on every shard into
    bf16 update directions u; an all-to-all sends the remote blocks' slices to their owners while the local blocks
    are orthogonalized (one buffer per shape at a time); the owners orthogonalize the remote blocks and an
    all-to-all sends the slices back into u; each rank applies its update."""

    def __init__(self, muon_params: list[nn.Parameter], specs: list[MuonSpec], adamw_params: list[nn.Parameter],
                 mesh: DeviceMesh, cfg: OptimConf, tp_group: dist.ProcessGroup | None = None,
                 param_groups: list[dict] | None = None):
        """specs[i]: muon_params[i]'s Blocks (register_muon); tp_group: the TP group, if any (params are then TP-local).
        param_groups: the optimizer's groups, the Muon groups first: together they hold muon_params, each once; roles
        build one per role (xllm/optim/roles.py). Default: the Muon group and one AdamW group, at the configured
        values. The Muon groups share one plan: one all-to-all and Newton-Schulz pass over all of them per step."""
        if param_groups is None:
            param_groups = [muon_group(cfg, muon_params), adamw_group(cfg, adamw_params)]
        super().__init__(param_groups, {"eps": cfg.adamw.epsilon})
        self.index = {id(p): i for i, p in enumerate(muon_params)}  # param -> its place in the plan
        grouped = [id(p) for g in self.param_groups if g["algorithm"] == "muon" for p in g["params"]]
        assert self.param_groups[0]["algorithm"] == "muon" and sorted(grouped) == sorted(self.index), \
            "the Muon groups must come first and hold muon_params, each once"
        self.muon_params = muon_params
        self._ranks(mesh, tp_group)
        self.w = [_local(p) for p in muon_params]  # shards: weights, momenta (state, from the first gradient), directions
        self.m: list[Tensor | None] = [None] * len(muon_params)
        self.u = [torch.empty_like(w, dtype=torch.bfloat16) for w in self.w]
        self._plan([spec.global_shape(tuple(p.shape), self.tp) for spec, p in zip(specs, muon_params)], specs)

    def load_state_dict(self, state_dict: dict):
        super().load_state_dict(state_dict)
        self.m = [_local(self.state[p]["momentum"]) if "momentum" in self.state[p] else None for p in self.muon_params]

    def _ranks(self, mesh: DeviceMesh, tp_group: dist.ProcessGroup | None):
        """The process group over the dp x TP plane that shards a weight, my rank in it, each rank's (dp index, tp index)."""
        self.tp = 1 if tp_group is None else dist.get_world_size(tp_group)
        self.dp = mesh.size()
        if tp_group is None:
            self.group, self.rank = mesh.get_group(), mesh.get_local_rank()
            self.coords = [(r, 0) for r in range(self.dp)]
        else:
            groups = [None] * dist.get_world_size()
            dist.all_gather_object(groups, (dist.get_process_group_ranks(mesh.get_group()),
                                            dist.get_process_group_ranks(tp_group)))
            dp_ranks = [dp for dp, _ in groups]  # [g]: the global ranks of g's dp group
            tp_ranks = [tp for _, tp in groups]  # [g]: the global ranks of g's tp group

            def plane(g):  # the dp x TP plane of global rank g: the tp groups of its dp group
                return sorted(h for d in dp_ranks[g] for h in tp_ranks[d])

            for ranks in sorted({tuple(plane(g)) for g in range(len(groups))}):  # every rank creates every group
                group = dist.new_group(list(ranks))
                if dist.get_rank() in ranks:
                    self.group = group
            mine = plane(dist.get_rank())
            self.rank = mine.index(dist.get_rank())
            self.coords = [(dp_ranks[g].index(g), tp_ranks[g].index(g)) for g in mine]
        self.world = len(self.coords)

    def _plan(self, shapes: list[tuple[int, int]], specs: list[MuonSpec]):
        """From the whole weights' shapes, identical on every rank: blocks, with param and owner; fans[mode][i],
        (fan_out, fan_in) of weight i's blocks or of the weight. Then this rank's buffers, one per shape, and the views
        copied in and out of them: local, the local blocks I own, from local_views (of u) via local_packed; remote,
        the blocks I own with other ranks' slices; mine, my slices of the remote blocks, rank by rank, packed into
        mine_buf for the all-to-all; theirs, the ranks' slices of the blocks I own, unpacked from theirs_buf the
        same way."""
        self.fans = {"block": [spec.fans(shape, per_block=True) for spec, shape in zip(specs, shapes)],
                     "whole": [spec.fans(shape, per_block=False) for spec, shape in zip(specs, shapes)]}
        self.blocks: list[Block] = [b for i, (spec, shape) in enumerate(zip(specs, shapes)) for b in spec.blocks(shape, i)]
        regions = [spec.regions(shape, self.coords, self.dp, self.tp) for spec, shape in zip(specs, shapes)]
        slices = [[(r, box) for r, region in enumerate(regions[b.param]) if (box := b.overlap(region))]
                  for b in self.blocks]  # [k]: (rank, box) for the ranks that store part of block k
        load = [0] * self.world
        for b, held in sorted(zip(self.blocks, slices), key=lambda bh: -bh[0].cost):  # the costly blocks first
            stored = {r: (r1 - r0) * (c1 - c0) for r, (r0, r1, c0, c1) in held}
            b.owner = min(stored, key=lambda r: (-stored[r], load[r]))
            load[b.owner] += b.cost
            b.local = len(held) == 1
        self.has_remote = not all(b.local for b in self.blocks)  # then every rank joins the all-to-alls
        local = [b for b in self.blocks if b.owner == self.rank and b.local]  # each one slice: the whole block, in my region
        self.local_packed, self.local = _pack([b.shape for b in local])
        self.local_views = [self.u[b.param][box_index(b.box, regions[b.param][self.rank])] for b in local]
        remote = [b for b in self.blocks if b.owner == self.rank and not b.local]
        views, self.remote = _pack([b.shape for b in remote])
        slot = {id(b): view for b, view in zip(remote, views)}
        mine = [[] for _ in range(self.world)]
        theirs = [[] for _ in range(self.world)]
        for b, held in zip(self.blocks, slices):
            if b.local:
                continue
            for r, box in held:
                if r == self.rank:
                    mine[b.owner].append(self.u[b.param][box_index(box, regions[b.param][r])])
                if b.owner == self.rank:
                    theirs[r].append(slot[id(b)][box_index(box, b.box)])
        self.mine, self.mine_buf, self.mine_packed, self.mine_sizes = _buffer(mine)
        self.theirs, self.theirs_buf, self.theirs_packed, self.theirs_sizes = _buffer(theirs)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        muon_groups = [group for group in self.param_groups if group["algorithm"] == "muon"]
        if muon_groups:
            self._muon_step(muon_groups)
        for group in self.param_groups:
            if group["algorithm"] != "muon":
                self._adamw_step(group)
        return loss

    def _muon_step(self, groups: list[dict]):
        """Momentum per group, one Newton-Schulz pass over every Muon weight, then each group's update."""
        eps = NS_EPS
        live = []  # [g]: the plan indices of group g's params with a gradient
        for group in groups:
            live.append([self.index[id(p)] for p in group["params"] if p.grad is not None])
            self._momentum(group, live[-1])
        gather = None
        if self.has_remote:  # my slices of the remote blocks go to their owners while the local blocks are done
            xllm_ops.batched_copy_(self.mine_packed, self.mine)
            gather = dist.all_to_all_single(self.theirs_buf, self.mine_buf, self.theirs_sizes, self.mine_sizes,
                                            group=self.group, async_op=True)
        xllm_ops.batched_copy_(self.local_packed, self.local_views)
        for X in self.local:
            X.copy_(newton_schulz(X, eps))
        xllm_ops.batched_copy_(self.local_views, self.local_packed)
        if gather is not None:
            gather.wait()  # the stream waits for the collective; the CPU goes on
            xllm_ops.batched_copy_(self.theirs, self.theirs_packed)  # the remote blocks I own, assembled
            for X in self.remote:
                X.copy_(newton_schulz(X, eps))
            xllm_ops.batched_copy_(self.theirs_packed, self.theirs)  # and back the way they came
            dist.all_to_all_single(self.mine_buf, self.theirs_buf, self.mine_sizes, self.theirs_sizes, group=self.group)
            xllm_ops.batched_copy_(self.mine, self.mine_packed)
        for group, group_live in zip(groups, live):
            self._update(group, group_live)

    def _momentum(self, group: dict, live: list[int]):
        """m <- mu m + g on the shards (fp32); the bf16 directions (Nesterov: g + mu m) into u, for the group's params
        with a gradient (live: their plan indices). No gradient: zeros, no state, no decay (as with AdamW); the plan
        stays fixed."""
        for p in group["params"]:
            i = self.index[id(p)]
            if p.grad is None:
                self.u[i].zero_()
            elif self.m[i] is None:
                self.state[p]["momentum"] = torch.zeros_like(p, dtype=torch.float32)
                self.m[i] = _local(self.state[p]["momentum"])
        xllm_ops.muon_momentum_([self.m[i] for i in live], [_local(self.muon_params[i].grad) for i in live],
                                [self.u[i] for i in live], group["momentum"], group["nesterov"])

    def _update(self, group: dict, live: list[int]):
        """W <- W - lr (wd W + scale u) for the params with a gradient, in fp32. The scale multiplies the update, not
        the decay: from the fans of the block, or of the whole weight (scale_shape)."""
        fans = self.fans[group["scale_shape"]]
        xllm_ops.muon_update_([self.w[i] for i in live], [self.u[i] for i in live],
                              [_scale(*fans[i], group["adjust_lr"]) for i in live], group["lr"], group["weight_decay"])

    def _adamw_step(self, group: dict):
        """torch.optim.AdamW's update (foreach) on the group's params."""
        params = [p for p in group["params"] if p.grad is not None]
        states = [self.state[p] for p in params]
        for p, state in zip(params, states):
            if "step" not in state:
                state.update(step=torch.zeros((), dtype=torch.float32), exp_avg=torch.zeros_like(p, dtype=torch.float32),
                             exp_avg_sq=torch.zeros_like(p, dtype=torch.float32))
        adamw(params, [p.grad for p in params], [s["exp_avg"] for s in states], [s["exp_avg_sq"] for s in states],
              [], [s["step"] for s in states], foreach=True, amsgrad=False, beta1=group["betas"][0],
              beta2=group["betas"][1], lr=group["lr"], weight_decay=group["weight_decay"], eps=group["eps"],
              maximize=False)


def _scale(fan_out: int, fan_in: int, adjust_lr: str) -> float:
    """sqrt(fan_out / fan_in) for adjust_lr spectral_norm, 0.2 sqrt(max(fan_out, fan_in)) for rms_norm, else 1."""
    if adjust_lr == "spectral_norm":
        return math.sqrt(fan_out / fan_in)
    if adjust_lr == "rms_norm":
        return 0.2 * math.sqrt(max(fan_out, fan_in))
    return 1.0


def _local(t: Tensor) -> Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _pack(shapes: list[tuple[int, int]]) -> tuple[list[Tensor], list[Tensor]]:
    """One bf16 [B, R, C] buffer per shape; returns a [R, C] view per entry, and the buffers."""
    buffers = {shape: torch.empty(n, *shape, dtype=torch.bfloat16, device="cuda") for shape, n in Counter(shapes).items()}
    views, used = [], Counter()
    for shape in shapes:
        views.append(buffers[shape][used[shape]])
        used[shape] += 1
    return views, list(buffers.values())


def _buffer(views: list[list[Tensor]]) -> tuple[list[Tensor], Tensor, list[Tensor], list[int]]:
    """views[r]: the views exchanged with rank r. Returns them flat; one bf16 buffer for them all, rank after rank; a
    view of it per view; and the per-rank sizes, for all_to_all_single."""
    flat = [t for ts in views for t in ts]
    buf = torch.empty(sum(t.numel() for t in flat), dtype=torch.bfloat16, device="cuda")
    packed = [part.view(t.shape) for part, t in zip(buf.split([t.numel() for t in flat]), flat)]
    return flat, buf, packed, [sum(t.numel() for t in ts) for ts in views]


def _with_routers(model: nn.Module, muon_params: list, specs: list, names: list, muon_role_of: dict):
    """optim.router_optimizer=muon: the weights with the router AdamW role join Muon as one matrix each, in the router
    Muon role, the model untouched. Returns the Muon params, specs, names (in the model's order), the AdamW params and
    the Muon roles."""
    from .muon_spec import muon_spec
    from .roles import param_roles
    role_of = param_roles(model)
    names_of = {id(p): name_pattern(n) for n, p in model.named_parameters()}
    routers = {id(p) for p in model.parameters() if role_of[id(p)] == "router"}
    if not routers:
        raise ValueError("optim.router_optimizer=muon, but the model has no router (num_experts / num_values = 0).")
    registered = {id(p): (spec, name) for p, spec, name in zip(muon_params, specs, names)}
    registered |= {i: (muon_spec(tp_dim=1), names_of[i]) for i in routers}
    muon_params = [p for p in model.parameters() if id(p) in registered]
    adamw_params = [p for p in model.parameters() if id(p) not in registered]
    return (muon_params, [registered[id(p)][0] for p in muon_params], [registered[id(p)][1] for p in muon_params],
            adamw_params, muon_role_of | {i: "router" for i in routers})


def build_muon(model: nn.Module, cfg: OptimConf) -> Optimizer:
    """The model must be wrapped with FSDP2; Muon works over the shard dimension of the mesh its parameters live on.
    With --optim.adamw.<role>.* or --optim.muon.<role>.* set, or the routers in Muon (optim.router_optimizer=muon),
    AdamW and Muon step one group per role (xllm/optim/roles.py), Muon's groups over one plan; unset: the two plain
    groups."""
    from xllm.distributed import get_model_parallel_group, get_model_parallel_world_size
    from xllm.modules.model_parallel import ColumnParallelLinear, RowParallelLinear
    tp = get_model_parallel_world_size()
    muon_params, specs, names, adamw_params = split_muon_params(model)
    from .muon_spec import muon_roles
    muon_role_of = muon_roles(model)
    if cfg.router_optimizer == "muon":  # the routers ([E, d], split over TP along d) move from AdamW into Muon
        muon_params, specs, names, adamw_params, muon_role_of = _with_routers(
            model, muon_params, specs, names, muon_role_of)
    if not muon_params or not hasattr(muon_params[0], "device_mesh"):
        raise ValueError("Muon requires a model wrapped with FSDP2 and at least one registered weight.")
    seen = set()
    for name, spec, p in zip(names, specs, muon_params):  # one line per kind of weight
        if name in seen:
            continue
        seen.add(name)
        fan_out, fan_in = spec.fans(spec.global_shape(tuple(p.shape), tp), per_block=True)
        logger.info(f"Muon {name} {list(p.shape)} {str(spec)!r}: {len(spec.blocks(spec.global_shape(tuple(p.shape), tp)))} blocks of "
                    f"fan_out {fan_out} x fan_in {fan_in}, tp_dim {spec.tp_dim}")
    muon_ids = {id(p) for p in muon_params}
    missed = Counter()  # 2-D weights of parallel layers in the blocks left to AdamW, by kind: say which
    for fqn, m in model.named_modules():
        if "layers." in fqn and isinstance(m, (ColumnParallelLinear, RowParallelLinear)) and id(m.weight) not in muon_ids:
            missed[name_pattern(f"{fqn}.weight")] += 1
    if missed:
        logger.warning(f"Muon: unregistered weights use AdamW: {dict(missed)}")
    mesh = muon_params[0].device_mesh
    groups = None  # the two plain groups
    if cfg.adamw.roles_set() or cfg.muon.roles_set() or cfg.router_optimizer == "muon":
        from .roles import param_groups
        groups = param_groups(model, cfg, muon_params, adamw_params, muon_role_of)
    optimizer = Muon(muon_params, specs, adamw_params, mesh if mesh.ndim == 1 else mesh["dp"], cfg,
                     tp_group=get_model_parallel_group() if tp > 1 else None, param_groups=groups)
    logger.info(f"Muon: {len(muon_params)} matrices / {len(optimizer.blocks)} blocks / "
                f"{sum(p.numel() for p in muon_params)} params; AdamW: {len(adamw_params)} tensors / "
                f"{sum(p.numel() for p in adamw_params)} params")
    return optimizer
