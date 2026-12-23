"""Parameter roles for optional per-role AdamW and Muon hyperparameters.

A module declares the role of each parameter with register_role (AdamW) or register_muon(group=...) (Muon). Tags live
on modules, so FSDP2 parameter replacement preserves them. With no Muon role configured, all Muon matrices remain in
the one base group at optim.muon's values. Explicit attn/expert overrides split only those tagged matrices, require
non-empty configured roles, and reject untagged Muon weights. Untagged AdamW parameters keep the default AdamW group;
per-role AdamW overrides remain independent of the Muon roles.
"""
from logging import getLogger
from typing import Dict, List, Optional

from torch import nn

from xllm.config import OptimConf

from .muon_spec import split_muon_params

logger = getLogger()
# the roles AdamW steps: exactly AdamWConf's role fields (tests/test_roles.py pins the two together). Muon's
# roles come from MuonSpec.group and are split only by explicit Muon role hyperparameters.
ROLES = ("embed", "hidden_vector", "final_norm", "readout")


def register_role(module: nn.Module, name: str, role: str):
    """Declare module.<name>'s role; call it in the module's __init__. A None parameter (a norm without affine) is
    skipped."""
    assert role in ROLES, f"{type(module).__name__}.{name}: unknown role {role!r}, not in {ROLES}"
    if getattr(module, name) is None:
        return
    tags = vars(module).setdefault("param_roles", {})
    assert name not in tags, f"{type(module).__name__}.{name} already has role {tags[name]}"
    tags[name] = role


def param_roles(model: nn.Module) -> Dict[int, Optional[str]]:
    """id(param) -> role of every parameter, None where no module tags it."""
    tagged = {}
    for fqn, m in model.named_modules():
        for name, role in vars(m).get("param_roles", {}).items():
            if tagged.setdefault(id(getattr(m, name)), role) != role:
                raise ValueError(f"{fqn}.{name} has two roles: {tagged[id(getattr(m, name))]} and {role}")
    return {id(p): tagged.get(id(p)) for p in model.parameters()}


def param_groups(model: nn.Module, cfg: OptimConf, muon_params: List[nn.Parameter],
                 adamw_params: List[nn.Parameter]) -> List[Dict]:
    """Keep the legacy Muon group unless Muon roles are explicitly configured; build configured Muon groups in
    canonical model order, followed by non-empty AdamW role groups and the untagged AdamW group."""
    from .muon import adamw_group, muon_group
    role_of = param_roles(model)
    muon_ids = {id(p) for p in muon_params}

    mistagged = {n: role_of[id(p)] for n, p in model.named_parameters() if id(p) in muon_ids and role_of[id(p)] is not None}
    if mistagged:
        raise ValueError(f"roles: Muon steps these at optim.muon's values, so they must carry no role: {mistagged}")

    untagged = [n for n, p in model.named_parameters() if p.requires_grad and role_of[id(p)] is None and id(p) not in muon_ids]
    if untagged:
        logger.warning(f"roles: {len(untagged)} AdamW parameters have no role, so use the default optim.adamw group: {untagged[:5]} ...")

    groups = [muon_group(cfg, muon_params)] if not cfg.muon.roles_set() else []
    if cfg.muon.roles_set():
        specs_by_id = {id(p): spec for p, spec in zip(muon_params, split_muon_params(model)[1])}
        untagged_muon = [n for n, p in model.named_parameters()
                         if id(p) in muon_ids and specs_by_id[id(p)].group is None]
        empty = []
        for role, conf in cfg.muon.roles().items():
            params = [p for p in muon_params if specs_by_id[id(p)].group == role]
            if conf != type(conf)():
                if not params:
                    empty.append(role)
                    continue
            if not params:
                continue
            group = muon_group(cfg, params)
            if conf.lr is not None:
                group["lr"] = conf.lr
            if conf.weight_decay is not None:
                group["weight_decay"] = conf.weight_decay
            group["role"] = f"muon_{role}"
            groups.append(group)
        if empty:
            raise ValueError(f"Configured Muon roles {', '.join(empty)} have 0 parameters")
        if untagged_muon:
            raise ValueError(f"Muon roles are enabled but registered weights have no Muon group: {untagged_muon[:5]}")
    for role in ROLES:
        params = [p for p in adamw_params if role_of[id(p)] == role]
        if params:
            r = getattr(cfg.adamw, role)
            group = adamw_group(cfg, params, lr=r.lr, eps=r.epsilon, weight_decay=r.weight_decay)
            group["role"] = role
            groups.append(group)
    default_params = [p for p in adamw_params if role_of[id(p)] is None]
    if default_params:
        groups.append(adamw_group(cfg, default_params))

    logger.info("roles: " + "; ".join(
        f"{g.get('role', g['algorithm'])} ({len(g['params'])} tensors): lr {g['lr']:.6g}, "
        f"eps {g.get('eps', cfg.adamw.epsilon):.6g}, weight_decay {g['weight_decay']:.6g}" for g in groups))
    return groups
