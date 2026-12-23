"""Optimizer-group whitelist used by blinded telemetry."""
from collections.abc import Mapping, Sequence
from typing import Any


def validate_optimizer_groups(
    groups: Sequence[Mapping[str, Any]],
    *,
    default_algorithm: str | None = None,
    param_roles: Mapping[int, str | None] | None = None,
) -> dict[int, str]:
    """Map optimizer tensors to public optimizer-group labels, never exposing Muon sub-roles."""
    labels: dict[int, str] = {}
    muon_roles = {"", "hidden_matrix", "muon", "matrix", "body", "muon_attn", "muon_expert"}
    for group in groups:
        algorithm = str(group.get("algorithm") or default_algorithm or "").lower()
        group_role = str(group.get("role", "") or "").lower()
        if algorithm in ("muon", "muonw"):
            if group_role not in muon_roles:
                raise ValueError(f"Muon group has incompatible role {group_role!r}")
        elif algorithm in ("adamw", "adam"):
            if group_role == "hidden_matrix":
                raise ValueError("Muon body matrix cannot be assigned to AdamW")
        else:
            raise ValueError(f"unknown optimizer algorithm {algorithm!r}")
        for parameter in group.get("params", []):
            parameter_id = parameter if isinstance(parameter, int) else id(parameter)
            model_role = str((param_roles or {}).get(parameter_id) or "").lower()
            if algorithm in ("muon", "muonw"):
                if model_role not in muon_roles:
                    raise ValueError(f"Muon parameter has incompatible registered role {model_role!r}")
                label = "muonw_body"
            else:
                if model_role == "hidden_matrix":
                    raise ValueError("Muon body matrix cannot be assigned to AdamW")
                if group_role and model_role and group_role != model_role:
                    raise ValueError(f"AdamW group role {group_role!r} disagrees with registered role {model_role!r}")
                label = {"embed": "adamw_embed", "readout": "adamw_readout"}.get(
                    group_role or model_role, "adamw_other"
                )
            if parameter_id in labels and labels[parameter_id] != label:
                raise ValueError("parameter appears in incompatible optimizer groups")
            labels[parameter_id] = label
    return labels
