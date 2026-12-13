"""Parameter roles (AdamWConf's role fields, xllm/config.py): per-role AdamW lr / epsilon / weight decay, with
optim.optimizer=muon or adamw.

A module declares the role of each parameter in its __init__ (register_role). The tag lives on the module, so it
survives FSDP2 replacing the parameters, as register_muon's specs. Roles are AdamW's: Muon's matrices declare
themselves with register_muon and carry no role. Any untagged AdamW parameter goes in the default AdamW group
(no role key, optim.adamw.* values). param_groups() builds Muon's groups: the Muon matrices in one group at
optim.muon's values, one AdamW group per non-empty role at optim.adamw's values unless --optim.adamw.<role>.*
replaces them, and one plain AdamW group for any untagged AdamW parameters. adamw_param_groups() builds standalone
AdamW's: the same role groups, and the default group, which holds the matrices register_muon declares. No role
set: the optimizer's plain groups, as before.
"""
from logging import getLogger
from typing import Dict, List, Optional, Tuple

from torch import nn

from xllm.config import OptimConf
from .muon_spec import MUON_ROLES

logger = getLogger()
# the roles AdamW steps: exactly AdamWConf's role fields (tests/test_roles.py pins the two together). Muon's
# matrices are not a role; they declare themselves with register_muon and step at optim.muon's values with Muon,
# or in the default AdamW group, at the base optim.adamw values, with standalone AdamW.
ROLES = ("embed", "router", "affine_vector", "bias_vector", "hidden_vector", "final_norm", "readout")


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
                 adamw_params: List[nn.Parameter], muon_role_of: Dict[int, str]) -> List[Dict]:
    """Muon's param groups with roles: the base Muon group (no role key) at optim.muon's values, one Muon group per
    Muon role that has weights (muon_role_of; at optim.muon's values unless --optim.muon.<role>.* replaces them), and,
    with --optim.adamw.<role>.* set, one AdamW group per role that has parameters (at optim.adamw's values unless the
    role replaces them) and one plain AdamW group (no role key) for any untagged AdamW parameters; unset, one plain
    AdamW group."""
    from .muon import adamw_group, muon_group
    role_of = param_roles(model)
    muon_ids = {id(p) for p in muon_params}

    # an AdamW role on a Muon weight is a mistake, except for the router moved into Muon (optim.router_optimizer=muon)
    mistagged = {n: role_of[id(p)] for n, p in model.named_parameters() if id(p) in muon_ids
                 and role_of[id(p)] is not None and not (role_of[id(p)] == "router" == muon_role_of.get(id(p)))}
    if mistagged:
        raise ValueError(f"roles: Muon steps these at optim.muon's values, so they must carry no AdamW role: {mistagged}")

    if not cfg.muon.roles_set():  # no --optim.muon.<role>.*: one Muon group, but the routers moved into Muon
        muon_role_of = {i: role for i, role in muon_role_of.items() if role == "router"}
    groups = [muon_group(cfg, [p for p in muon_params if id(p) not in muon_role_of])]
    for role in MUON_ROLES:
        role_params = [p for p in muon_params if muon_role_of.get(id(p)) == role]
        if role_params:
            r = getattr(cfg.muon, role)
            groups.append(muon_group(cfg, role_params, lr=r.lr, weight_decay=r.weight_decay, adjust_lr=r.adjust_lr, role=role))
    if cfg.adamw.roles_set():
        groups += _adamw_groups(model, cfg, role_of, adamw_params, muon_ids)
    elif adamw_params:  # only Muon roles: AdamW keeps its one plain group
        groups.append(adamw_group(cfg, adamw_params))
    _log(cfg, groups)
    return groups


def adamw_param_groups(model: nn.Module, cfg: OptimConf) -> List[Dict]:
    """Standalone AdamW's (optim.optimizer=adamw) param groups with roles: one group per role that has parameters
    (at optim.adamw's values unless the role replaces them), and one plain group (no role key) for the untagged
    parameters: the matrices register_muon declares, at the base optim.adamw values, and any parameter no module
    tags."""
    from .muon_spec import split_muon_params
    matrix_ids = {id(p) for p in split_muon_params(model)[0]}  # untagged by design: no warning for them
    groups = _adamw_groups(model, cfg, param_roles(model), list(model.parameters()), matrix_ids)
    _log(cfg, groups)
    return groups


def _adamw_groups(model: nn.Module, cfg: OptimConf, role_of: Dict[int, Optional[str]], params: List[nn.Parameter],
                  matrix_ids: set) -> List[Dict]:
    """One AdamW group per role that has parameters, then the default group for the untagged ones."""
    from .muon import adamw_group
    untagged = [n for n, p in model.named_parameters() if role_of[id(p)] is None and id(p) not in matrix_ids]
    if untagged:
        logger.warning(f"roles: {len(untagged)} AdamW parameters have no role, so use the default optim.adamw group: {untagged[:5]} ...")
    groups = []
    for role in ROLES:
        role_params = [p for p in params if role_of[id(p)] == role]
        if role_params:
            r = getattr(cfg.adamw, role)
            group = adamw_group(cfg, role_params, lr=r.lr, eps=r.epsilon, weight_decay=r.weight_decay)
            group["role"] = role
            groups.append(group)
    default_params = [p for p in params if role_of[id(p)] is None]
    if default_params:
        groups.append(adamw_group(cfg, default_params))
    return groups


def _log(cfg: OptimConf, groups: List[Dict]):
    logger.info("roles: " + "; ".join(
        f"{g['algorithm']} {g.get('role', '')} ({len(g['params'])} tensors): lr {g['lr']:.6g}, "
        + (f"adjust_lr {g['adjust_lr']}" if g["algorithm"] == "muon" else f"eps {g['eps']:.6g}")
        + f", weight_decay {g['weight_decay']:.6g}" for g in groups))


def logged_lrs(optimizer, cfg: OptimConf) -> Tuple[float, Dict[str, float]]:
    """The current lrs to log: the base group's as lr (Muon's, or standalone AdamW's default group) and, with Muon or
    roles, every other group's as <role>_lr (adamw_lr: the default AdamW group next to Muon)."""
    if cfg.optimizer != "muon" and not cfg.adamw.roles_set():
        return float(optimizer.param_groups[0]["lr"]), {}
    lrs = {group.get("role") or group["algorithm"]: float(group["lr"]) for group in optimizer.param_groups}
    base = "muon" if cfg.optimizer == "muon" else "adamw"
    lr = lrs.pop(base)  # standalone AdamW: the default group holds the register_muon matrices, so it always exists
    return lr, {f"{name}_lr": value for name, value in lrs.items()}


def param_group_layout(optimizer) -> List[Tuple[Optional[str], Optional[str], int]]:
    """(algorithm, role, number of tensors) of each param group, in order."""
    return [(g.get("algorithm"), g.get("role"), len(g["params"])) for g in optimizer.param_groups]


def check_param_group_layout(built: List[Tuple[Optional[str], Optional[str], int]], optimizer):
    """After loading an optimizer checkpoint: its param groups must be the ones this run built. Loading matches the
    groups by position and copies the checkpoint's keys over them, so a checkpoint written with other roles (other
    --optim.adamw.<role>.*, or before a parameter got its role) would silently give a group another role's values."""
    loaded = param_group_layout(optimizer)
    if loaded != built:
        raise ValueError(
            f"the optimizer checkpoint's param groups (algorithm, role, tensors) are {loaded}, this run builds {built}: "
            "the roles differ (--optim.adamw.<role>.*, or the parameters' roles changed). Set the same roles as the "
            "checkpoint, or start without its optimizer state.")
