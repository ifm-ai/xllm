from logging import getLogger

import torch
from torch import nn
from torch.optim import AdamW

from xllm.config import AdamWRoleConf, OptimConf
from .lr_scheduler import build_lr_scheduler


logger = getLogger()


@torch.no_grad()
def rescale_grads(model: nn.Module, scale: float):
    if scale == 1.0:
        return
    p_with_grads = (p for p in model.parameters() if p.grad is not None)
    for p in p_with_grads:
        assert p.grad is not None  # mypy
        p.grad /= scale


def build_optimizer(model: nn.Module, cfg: OptimConf, total_steps: int, param_dtype: str):
    """Per-role AdamW values live in cfg.adamw (xllm/optim/roles.py); unset: the plain groups."""
    logger.info("Starting build of optimizer...")
    if cfg.optimizer == "muon":
        from .muon import build_muon
        optimizer = build_muon(model, cfg)
    else:
        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.adamw.lr,
            betas=(cfg.adamw.beta1, cfg.adamw.beta2),
            weight_decay=cfg.adamw.weight_decay,
            eps=cfg.adamw.epsilon,
        )

    # scheduler
    scheduler = build_lr_scheduler(optimizer, cfg, total_steps)

    logger.info("Done with build of optimizer.")
    return optimizer, scheduler


def restore_optimizer_config(optimizer, cfg: OptimConf):
    """Training resume policy: explicitly apply the configured Muon/AdamW hyperparameters.

    Loading the optimizer alone restores checkpoint values. Training calls this
    after loading state; the scheduler separately determines the current LRs.
    The standalone AdamW path retains upstream's existing resume behavior.
    With per-role AdamW values (optim.adamw.<role>.*), an AdamW group's values are its role's; the Muon group is
    optim.muon's. cfg carries the roles, so a resume cannot lose them.
    """
    if cfg.optimizer != "muon":
        return
    from .muon import adamw_group, muon_group
    for group in optimizer.param_groups:
        if group["algorithm"] == "muon":
            configured = muon_group(cfg, [])
            if group.get("role") in ("muon_attn", "muon_expert"):
                role = getattr(cfg.muon, group["role"][len("muon_"):])
                if role.lr is not None:
                    configured["lr"] = role.lr
                if role.weight_decay is not None:
                    configured["weight_decay"] = role.weight_decay
            configured["eps"] = cfg.adamw.epsilon  # Muon's Newton-Schulz eps
        else:
            r = getattr(cfg.adamw, group["role"], AdamWRoleConf()) if "role" in group else AdamWRoleConf()
            configured = adamw_group(cfg, [], lr=r.lr, eps=r.epsilon, weight_decay=r.weight_decay)
        values = {key: value for key, value in configured.items() if key not in ("params", "algorithm")}
        values["initial_lr"] = values.pop("lr")
        changed = {key: (group.get(key), value) for key, value in values.items() if group.get(key) != value}
        if changed:
            logger.info(f"Resume {group.get('role', group['algorithm'])}: configured values replace checkpoint values "
                        f"(old, new): {changed}")
        group.update(values)


def filter_optimizer_state_for_model(
    reloaded_optim_state_dict: dict,
    expected_group_params: list[list],
    expected_group_identities: list[tuple] | None = None,
) -> dict:
    """Align a reloaded DCP optimizer state dict to the current model's trainable param groups.

    When forking from a checkpoint with a different freeze mask (e.g., freeze_readout=False -> True),
    newly frozen parameters are absent from the fork's optimizer; restoring each group's expected
    parameter list, verifying (algorithm, role) identity per group, and filtering state keys keeps
    all trainable momentum/moment buffers intact without silently shifting role hyperparameters.
    """
    groups = reloaded_optim_state_dict.get("param_groups")
    if not isinstance(groups, list) or len(groups) != len(expected_group_params):
        raise RuntimeError(
            f"Reloaded optimizer param_groups count mismatch: "
            f"got {len(groups) if isinstance(groups, list) else type(groups).__name__}, "
            f"expected {len(expected_group_params)}"
        )
    if expected_group_identities is not None:
        if len(expected_group_identities) != len(groups):
            raise RuntimeError("expected_group_identities length mismatch")
        for idx, (group, exp_id) in enumerate(zip(groups, expected_group_identities)):
            act_id = (group.get("algorithm"), group.get("role"))
            if act_id != exp_id:
                raise RuntimeError(
                    f"Reloaded optimizer param_groups[{idx}] identity mismatch: "
                    f"checkpoint has {act_id!r}, fork expects {exp_id!r}"
                )
    for group, expected_params in zip(groups, expected_group_params):
        group["params"] = list(expected_params)
    expected_param_set = {p for params in expected_group_params for p in params}
    state = reloaded_optim_state_dict.get("state")
    if isinstance(state, dict):
        reloaded_optim_state_dict["state"] = {
            k: v for k, v in state.items() if k in expected_param_set
        }
    return reloaded_optim_state_dict


def restore_fork_optimizer_config(optimizer, scheduler, cfg: OptimConf) -> None:
    """Apply the fork's configured hyperparameters and fresh scheduler step-0 LRs after base optim reload."""
    if cfg.optimizer == "muon":
        restore_optimizer_config(optimizer, cfg)
    else:
        for group in optimizer.param_groups:
            group["weight_decay"] = cfg.adamw.weight_decay
            group["betas"] = (cfg.adamw.beta1, cfg.adamw.beta2)
            group["eps"] = cfg.adamw.epsilon
            group["initial_lr"] = cfg.adamw.lr
    for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
        group["lr"] = lr
