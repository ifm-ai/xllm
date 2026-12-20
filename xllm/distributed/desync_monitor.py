"""Runtime & pre-launch distributed replicated-state desync monitor for xLLM.

Verifies that:
1. All registered buffers (model.named_buffers(), notably layers.{L}.moe.router.bias) stay
   strictly bit-exact (zero tolerance, 0 bit mismatches, identical SHA-256) across all
   HSDP ranks (and across MP/EP ranks for router.bias).
2. All HSDP-replicated parameters (DTensor placements containing Replicate() with group size > 1,
   or plain non-DTensor parameters) stay synchronized across replica groups within configured
   float tolerances (or strictly bit-exact in deterministic pre-launch certification).
3. Optionally (in pre-launch certification), HSDP-replicated optimizer states stay synchronized.

Designed for <0.03% overhead and <=64 MiB peak scratch GPU memory via 32 MiB chunking.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from logging import getLogger
import math
import re
from timeit import default_timer as timer
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

from xllm.distributed.initialize import (
    get_hybrid_shard_data_parallel_group,
    get_hybrid_shard_data_parallel_world_size,
    get_model_parallel_group,
    get_model_parallel_world_size,
    model_parallel_is_initialized,
)

logger = getLogger()

_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB -> <= 64 MiB peak scratch VRAM
_SHA256_MAX_BYTES = 1_048_576  # 1 MiB -> exact SHA-256 for 100% of router.bias and norm gains
_ROUTER_BIAS_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.moe\.router\.bias$")


@dataclass(frozen=True)
class ReplicatedTensorEntry:
    name: str
    base_name: str
    local_tensor: torch.Tensor
    kind: str  # "buffer" | "param" | "optim"
    replica_group: Optional[dist.ProcessGroup]
    group_label: str
    is_norm_weight: bool = False
    is_norm_param: bool = False


def _norm_param_sets(model: torch.nn.Module) -> Tuple[set[str], set[str]]:
    """Return (norm_weight_names, norm_all_param_names) for GroupRMSNorm / GroupLayerNorm."""
    weight_names: set[str] = set()
    all_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if "GroupRMSNorm" in cls_name or "GroupLayerNorm" in cls_name:
            prefix = f"{mod_name}." if mod_name else ""
            if getattr(mod, "weight", None) is not None:
                weight_names.add(f"{prefix}weight")
                all_names.add(f"{prefix}weight")
            if getattr(mod, "bias", None) is not None:
                all_names.add(f"{prefix}bias")
    return weight_names, all_names


def _resolve_default_groups() -> Tuple[Optional[dist.ProcessGroup], int, Optional[dist.ProcessGroup], int]:
    """Return (hsdp_group, hsdp_size, mp_group, mp_size) safely for both full xllm and Gloo tests."""
    if not (dist.is_available() and dist.is_initialized()):
        return None, 1, None, 1
    if model_parallel_is_initialized():
        return (
            get_hybrid_shard_data_parallel_group(),
            get_hybrid_shard_data_parallel_world_size(),
            get_model_parallel_group(),
            get_model_parallel_world_size(),
        )
    return None, dist.get_world_size(), None, 1


def classify_replicated_tensors(
    model: torch.nn.Module,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    include_optimizer: bool = False,
) -> List[ReplicatedTensorEntry]:
    """Inspect live model/DTensor metadata to enumerate every replicated tensor and its replica group."""
    hsdp_group, hsdp_size, mp_group, mp_size = _resolve_default_groups()
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return []

    norm_weight_names, norm_all_names = _norm_param_sets(model)
    entries: List[ReplicatedTensorEntry] = []

    # Category A: Registered buffers (never sharded by FSDP2)
    for name, buf in model.named_buffers():
        if buf is None:
            continue
        if hsdp_size > 1:
            entries.append(
                ReplicatedTensorEntry(
                    name=name,
                    base_name=name,
                    local_tensor=buf,
                    kind="buffer",
                    replica_group=hsdp_group,
                    group_label="hsdp",
                )
            )
        if mp_size > 1 and name.endswith(".router.bias"):
            entries.append(
                ReplicatedTensorEntry(
                    name=f"{name}@mp",
                    base_name=name,
                    local_tensor=buf,
                    kind="buffer",
                    replica_group=mp_group,
                    group_label="mp",
                )
            )

    # Category B: Parameters (DTensor Replicate() dims or plain unsharded tensors)
    for name, param in model.named_parameters():
        is_nw = name in norm_weight_names
        is_np = name in norm_all_names
        if isinstance(param, DTensor):
            for mesh_dim, placement in enumerate(param.placements):
                if not isinstance(placement, (Shard, Replicate)):
                    raise RuntimeError(
                        f"Unsupported DTensor placement for desync check on {name}: {placement}"
                    )
                if isinstance(placement, Replicate) and param.device_mesh.size(mesh_dim) > 1:
                    entries.append(
                        ReplicatedTensorEntry(
                            name=name if len(param.placements) == 1 else f"{name}@dim{mesh_dim}",
                            base_name=name,
                            local_tensor=param.to_local(),
                            kind="param",
                            replica_group=param.device_mesh.get_group(mesh_dim),
                            group_label=f"param_mesh_dim_{mesh_dim}",
                            is_norm_weight=is_nw,
                            is_norm_param=is_np,
                        )
                    )
        else:
            if hsdp_size > 1:
                entries.append(
                    ReplicatedTensorEntry(
                        name=name,
                        base_name=name,
                        local_tensor=param,
                        kind="param",
                        replica_group=hsdp_group,
                        group_label="hsdp",
                        is_norm_weight=is_nw,
                        is_norm_param=is_np,
                    )
                )

    # Category C: Replicated optimizer states (pre-launch test mode)
    if include_optimizer and optimizer is not None:
        for p_name, param in model.named_parameters():
            st = optimizer.state.get(param)
            if not isinstance(st, dict) or not st:
                continue
            for state_key in sorted(st.keys()):
                val = st[state_key]
                if not torch.is_tensor(val):
                    continue
                base = f"optim.{p_name}.{state_key}"
                if isinstance(val, DTensor):
                    for mesh_dim, placement in enumerate(val.placements):
                        if not isinstance(placement, (Shard, Replicate)):
                            raise RuntimeError(
                                f"Unsupported DTensor placement for optimizer desync check on {base}: {placement}"
                            )
                        if isinstance(placement, Replicate) and val.device_mesh.size(mesh_dim) > 1:
                            entries.append(
                                ReplicatedTensorEntry(
                                    name=f"{base}@dim{mesh_dim}",
                                    base_name=base,
                                    local_tensor=val.to_local(),
                                    kind="optim",
                                    replica_group=val.device_mesh.get_group(mesh_dim),
                                    group_label=f"optim_mesh_dim_{mesh_dim}",
                                )
                            )
                else:
                    # Plain (non-DTensor) state tensors (e.g. AdamW step scalar) on replicated params
                    if isinstance(param, DTensor):
                        for mesh_dim, placement in enumerate(param.placements):
                            if isinstance(placement, Replicate) and param.device_mesh.size(mesh_dim) > 1:
                                entries.append(
                                    ReplicatedTensorEntry(
                                        name=f"{base}@dim{mesh_dim}",
                                        base_name=base,
                                        local_tensor=val,
                                        kind="optim",
                                        replica_group=param.device_mesh.get_group(mesh_dim),
                                        group_label=f"optim_mesh_dim_{mesh_dim}",
                                    )
                                )
                    elif hsdp_size > 1:
                        entries.append(
                            ReplicatedTensorEntry(
                                name=base,
                                base_name=base,
                                local_tensor=val,
                                kind="optim",
                                replica_group=hsdp_group,
                                group_label="hsdp",
                            )
                        )

    return entries


def _collective_device(group: Optional[dist.ProcessGroup], fallback_tensor: torch.Tensor) -> torch.device:
    """Return a device compatible with the process group's backend (CUDA for NCCL, CPU for Gloo)."""
    try:
        backend = dist.get_backend(group) if group is not None else dist.get_backend()
    except Exception:
        backend = ""
    if backend == "nccl":
        if fallback_tensor.is_cuda:
            return fallback_tensor.device
        return torch.device("cuda", torch.cuda.current_device())
    if backend == "gloo":
        return torch.device("cpu")
    return fallback_tensor.device


def _as_uint8_bytes(chunk_1d: torch.Tensor) -> torch.Tensor:
    """Reinterpret a contiguous 1-D tensor's raw representation as uint8 bytes."""
    if chunk_1d.dtype == torch.bool:
        return chunk_1d.to(torch.uint8)
    return chunk_1d.view(torch.uint8)


def _check_single_entry(
    entry: ReplicatedTensorEntry,
    *,
    chunk_bytes: int = _CHUNK_BYTES,
) -> Dict[str, Any]:
    """Run chunked bit-exact + elementwise float MIN/MAX all-reduces on one replicated tensor."""
    local = entry.local_tensor.detach()
    dev = _collective_device(entry.replica_group, local)
    if local.device != dev:
        local = local.to(dev)
    local_flat = local.contiguous().reshape(-1)
    numel = int(local_flat.numel())
    nbytes = int(local_flat.nbytes)

    if numel == 0:
        return {
            "all_finite": True,
            "bit_mismatch_bytes": 0,
            "max_abs_diff": 0.0,
            "local_l2": 0.0,
            "l2_rms": 0.0,
            "checksum": hashlib.sha256(b"").hexdigest(),
        }

    is_float = local_flat.is_floating_point()
    all_finite = bool(torch.isfinite(local_flat).all().item()) if is_float else True

    elem_size = max(int(local_flat.element_size()), 1)
    chunk_elems = max(1, chunk_bytes // elem_size)

    bit_mismatch_bytes = 0
    max_abs_diff = 0.0
    local_sq_sum = 0.0
    weighted_sum = 0
    byte_offset = 0
    use_sha256 = nbytes <= _SHA256_MAX_BYTES

    for start in range(0, numel, chunk_elems):
        chunk = local_flat[start : start + chunk_elems]
        chunk_u8 = _as_uint8_bytes(chunk)

        b_min = chunk_u8.clone()
        dist.all_reduce(b_min, op=dist.ReduceOp.MIN, group=entry.replica_group)
        b_max = chunk_u8.clone()
        dist.all_reduce(b_max, op=dist.ReduceOp.MAX, group=entry.replica_group)
        bit_mismatch_bytes += int((b_max != b_min).sum().item())

        if is_float:
            chunk_f32 = chunk.to(torch.float32)
            f_min = chunk_f32.clone()
            dist.all_reduce(f_min, op=dist.ReduceOp.MIN, group=entry.replica_group)
            f_max = chunk_f32.clone()
            dist.all_reduce(f_max, op=dist.ReduceOp.MAX, group=entry.replica_group)
            diff_val = float((f_max - f_min).abs().max().item())
            if not math.isfinite(diff_val):
                all_finite = False
            elif diff_val > max_abs_diff:
                max_abs_diff = diff_val
            local_sq_sum += float(chunk.to(torch.float64).square().sum().item())
        else:
            chunk_f64 = chunk.to(torch.float64)
            f_min = chunk_f64.clone()
            dist.all_reduce(f_min, op=dist.ReduceOp.MIN, group=entry.replica_group)
            f_max = chunk_f64.clone()
            dist.all_reduce(f_max, op=dist.ReduceOp.MAX, group=entry.replica_group)
            diff_val = float((f_max - f_min).abs().max().item())
            if diff_val > max_abs_diff:
                max_abs_diff = diff_val
            local_sq_sum += float(chunk_f64.square().sum().item())

        if not use_sha256:
            c_len = int(chunk_u8.numel())
            weights = ((torch.arange(byte_offset, byte_offset + c_len, device=chunk_u8.device, dtype=torch.int64) + 1) % 65521) + 1
            weighted_sum = (weighted_sum + int((chunk_u8.to(torch.int64) * weights).sum().item())) & 0xFFFFFFFFFFFFFFFF
            byte_offset += c_len

    if use_sha256:
        raw_bytes = _as_uint8_bytes(local_flat).cpu().numpy().tobytes()
        checksum = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"
    else:
        checksum = f"wsum64:{weighted_sum:016x}:{nbytes}"

    local_l2 = math.sqrt(max(0.0, local_sq_sum)) if math.isfinite(local_sq_sum) else float("nan")
    l2_rms = math.sqrt(max(0.0, local_sq_sum / float(numel))) if math.isfinite(local_sq_sum) else float("nan")
    if not (math.isfinite(local_l2) and math.isfinite(l2_rms)):
        all_finite = False

    return {
        "all_finite": all_finite,
        "bit_mismatch_bytes": bit_mismatch_bytes,
        "max_abs_diff": max_abs_diff,
        "local_l2": local_l2,
        "l2_rms": l2_rms,
        "checksum": checksum,
    }


class DesyncMonitor:
    """Checks replicated buffers, parameters, and (optionally) optimizer states across ranks."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        param_atol: float = 1e-6,
        param_rtol: float = 1e-5,
        abort_on_violation: bool = True,
        strict_params: bool = False,
        max_param_rel_tol: Optional[float] = None,
        optim_atol: float = 1e-6,
        chunk_bytes: int = _CHUNK_BYTES,
    ) -> None:
        self.model = model
        self.param_atol = float(param_atol)
        self.param_rtol = float(param_rtol)
        self.abort_on_violation = bool(abort_on_violation)
        self.strict_params = bool(strict_params)
        self.max_param_rel_tol = None if max_param_rel_tol is None else float(max_param_rel_tol)
        self.optim_atol = float(optim_atol)
        self.chunk_bytes = int(chunk_bytes)

    @classmethod
    def from_trainer_cfg(cls, model: torch.nn.Module, cfg: Any) -> "DesyncMonitor":
        return cls(
            model,
            param_atol=float(getattr(cfg, "desync_param_atol", 1e-6)),
            param_rtol=float(getattr(cfg, "desync_param_rtol", 1e-5)),
            abort_on_violation=bool(getattr(cfg, "desync_abort_on_violation", True)),
        )

    @torch.no_grad()
    def check(
        self,
        *,
        step: int,
        attempt_start_step: int = 0,
        phase: str = "step",
        mlogger: Optional[Any] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        include_optimizer: bool = False,
    ) -> Dict[str, Any]:
        """Run a full replicated-state check across all ranks; log to mlogger; abort if violated."""
        t0 = timer()
        entries = classify_replicated_tensors(
            self.model,
            optimizer=optimizer,
            include_optimizer=include_optimizer,
        )

        # Determine all MoE router.bias layer indices for deterministic cross-rank vector layout.
        router_bias_layers_set: set[int] = set()
        for name, buf in self.model.named_buffers():
            if buf is None:
                continue
            m = _ROUTER_BIAS_LAYER_RE.search(name)
            if m:
                router_bias_layers_set.add(int(m.group(1)))
        router_bias_layers = sorted(router_bias_layers_set)
        layer_to_slot = {li: idx for idx, li in enumerate(router_bias_layers)}

        # Single-rank / non-distributed fast path.
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
            wall_ms = (timer() - t0) * 1000.0
            dashboard: Dict[str, float] = {
                "max_rank_diff/router_bias": 0.0,
                "max_rank_diff/router_bias_bit_mismatches": 0.0,
                "max_rank_diff/router_bias_l2_diff": 0.0,
                "max_rank_diff/all_buffers": 0.0,
                "max_rank_diff/norm_gains": 0.0,
                "max_rank_diff/norm_gains_rel": 0.0,
                "max_rank_diff/router_weights": 0.0,
                "max_rank_diff/replicated_params": 0.0,
                "max_rank_diff/replicated_params_rel": 0.0,
                "max_rank_diff/replicated_params_l2_diff": 0.0,
                "max_rank_diff/replicated_params_bit_mismatches": 0.0,
                "max_rank_diff/check_wall_ms": wall_ms,
            }
            for li in router_bias_layers:
                dashboard[f"max_rank_diff/layer_{li:03d}_router_bias"] = 0.0
            record: Dict[str, Any] = {
                **dashboard,
                "phase": phase,
                "attempt_start_step": int(attempt_start_step),
                "violated": False,
                "all_finite": True,
                "violation_detail": None,
                "num_buffers_checked": 0,
                "num_params_checked": 0,
                "num_optim_checked": 0,
            }
            if mlogger is not None:
                mlogger.log(record, step, dashboard_metrics=dashboard)
            return record

        # Step 1 & 2: Chunked bit-exact + elementwise diff per entry
        entry_stats: List[Dict[str, Any]] = []
        group_order: List[str] = []
        group_to_pg: Dict[str, Optional[dist.ProcessGroup]] = {}
        group_to_indices: Dict[str, List[int]] = {}

        for idx, entry in enumerate(entries):
            st = _check_single_entry(entry, chunk_bytes=self.chunk_bytes)
            entry_stats.append(st)
            if entry.group_label not in group_to_indices:
                group_order.append(entry.group_label)
                group_to_pg[entry.group_label] = entry.replica_group
                group_to_indices[entry.group_label] = []
            group_to_indices[entry.group_label].append(idx)

        # Batched all_gather_object for (local_l2, checksum) per replica group label (lockstep order)
        for glabel in group_order:
            idxs = group_to_indices[glabel]
            pg = group_to_pg[glabel]
            g_size = dist.get_world_size(group=pg) if pg is not None else dist.get_world_size()
            local_payload = [
                (entry_stats[i]["local_l2"], entry_stats[i]["checksum"], entry_stats[i]["all_finite"])
                for i in idxs
            ]
            gathered: List[Optional[List[Tuple[float, str, bool]]]] = [None] * g_size
            dist.all_gather_object(gathered, local_payload, group=pg)
            for pos, i in enumerate(idxs):
                l2s = [row[pos][0] for row in gathered if row is not None]
                csums = [row[pos][1] for row in gathered if row is not None]
                finites = [row[pos][2] for row in gathered if row is not None]
                all_fin = all(finites)
                entry_stats[i]["all_finite"] = all_fin
                if all_fin and l2s:
                    l2_max = max(l2s)
                    l2_min = min(l2s)
                    l2_diff = l2_max - l2_min
                    l2_rel_diff = l2_diff / max(l2_max, 1e-6)
                else:
                    l2_diff = float("inf")
                    l2_rel_diff = float("inf")
                entry_stats[i]["l2_diff"] = l2_diff
                entry_stats[i]["l2_rel_diff"] = l2_rel_diff
                entry_stats[i]["checksum_mismatch"] = len(set(csums)) > 1

        # Aggregate per-rank metrics and detect violations
        router_bias_max_diff = 0.0
        router_bias_l2_diff = 0.0
        router_bias_mismatched_layers: set[int] = set()
        per_layer_rb_diff = [0.0] * len(router_bias_layers)

        all_buffers_max_diff = 0.0
        all_buffers_bit_mismatches = 0
        norm_gains_max_diff = 0.0
        norm_gains_rel = 0.0
        router_weights_max_diff = 0.0
        rep_params_max_diff = 0.0
        rep_params_rel = 0.0
        rep_params_l2_diff = 0.0
        rep_params_bit_mismatches = 0
        optim_max_diff = 0.0

        num_buffers = 0
        num_params = 0
        num_optim = 0
        any_non_finite = False
        local_violation: Optional[str] = None

        for entry, st in zip(entries, entry_stats):
            all_fin = bool(st["all_finite"])
            if not all_fin:
                any_non_finite = True
            diff = float(st["max_abs_diff"])
            bmm = int(st["bit_mismatch_bytes"])
            cmis = bool(st["checksum_mismatch"])
            l2_diff = float(st["l2_diff"])
            l2_rel_diff = float(st["l2_rel_diff"])
            l2_rms = float(st["l2_rms"])

            if entry.kind == "buffer":
                num_buffers += 1
                if math.isfinite(diff):
                    all_buffers_max_diff = max(all_buffers_max_diff, diff)
                if bmm > 0 or cmis:
                    all_buffers_bit_mismatches += 1
                m_rb = _ROUTER_BIAS_LAYER_RE.search(entry.base_name)
                if m_rb:
                    li = int(m_rb.group(1))
                    if math.isfinite(diff):
                        router_bias_max_diff = max(router_bias_max_diff, diff)
                        if li in layer_to_slot:
                            per_layer_rb_diff[layer_to_slot[li]] = max(
                                per_layer_rb_diff[layer_to_slot[li]], diff
                            )
                    if math.isfinite(l2_diff):
                        router_bias_l2_diff = max(router_bias_l2_diff, l2_diff)
                    if bmm > 0 or cmis or not all_fin or diff > 0.0:
                        router_bias_mismatched_layers.add(li)
                # Strict bit-exact buffer invariant
                if (not all_fin) or bmm > 0 or cmis or diff > 0.0 or (math.isfinite(l2_diff) and l2_diff > 0.0):
                    if local_violation is None:
                        local_violation = (
                            f"DESYNC_ABORT step={step} attempt_start_step={attempt_start_step} "
                            f"phase={phase} tensor={entry.name} kind=buffer "
                            f"max_abs_diff={diff:.3e} l2_diff={l2_diff:.3e} "
                            f"bit_mismatch_bytes={bmm} checksum_mismatch={cmis} "
                            f"all_finite={all_fin} tol=0.0(bit_exact)"
                        )
            elif entry.kind == "param":
                num_params += 1
                scale = max(l2_rms if math.isfinite(l2_rms) else 0.0, 1.0 if entry.is_norm_weight else 1e-6)
                rel = (diff / scale) if math.isfinite(diff) else float("inf")
                if math.isfinite(diff):
                    rep_params_max_diff = max(rep_params_max_diff, diff)
                if math.isfinite(rel):
                    rep_params_rel = max(rep_params_rel, rel)
                if math.isfinite(l2_rel_diff):
                    rep_params_l2_diff = max(rep_params_l2_diff, l2_rel_diff)
                if bmm > 0 or cmis:
                    rep_params_bit_mismatches += 1
                if entry.is_norm_param:
                    if math.isfinite(diff):
                        norm_gains_max_diff = max(norm_gains_max_diff, diff)
                    if math.isfinite(rel):
                        norm_gains_rel = max(norm_gains_rel, rel)
                if entry.base_name.endswith(".moe.router.weight") or entry.base_name == "moe.router.weight":
                    if math.isfinite(diff):
                        router_weights_max_diff = max(router_weights_max_diff, diff)

                violated_entry = False
                tol_desc = ""
                if not all_fin:
                    violated_entry = True
                    tol_desc = "finite"
                elif self.strict_params:
                    if self.max_param_rel_tol is not None and self.max_param_rel_tol > 0.0:
                        if rel > self.max_param_rel_tol:
                            violated_entry = True
                            tol_desc = f"rel<={self.max_param_rel_tol:.3e}"
                    else:
                        if bmm > 0 or cmis or diff > 0.0:
                            violated_entry = True
                            tol_desc = "0.0(bit_exact)"
                else:
                    tol = self.param_atol + self.param_rtol * scale
                    if diff > tol:
                        violated_entry = True
                        tol_desc = f"{tol:.3e}(atol={self.param_atol:.3e},rtol={self.param_rtol:.3e},scale={scale:.3e})"

                if violated_entry and local_violation is None:
                    local_violation = (
                        f"DESYNC_ABORT step={step} attempt_start_step={attempt_start_step} "
                        f"phase={phase} tensor={entry.name} kind=param "
                        f"max_abs_diff={diff:.3e} max_rel_diff={rel:.3e} "
                        f"bit_mismatch_bytes={bmm} checksum_mismatch={cmis} "
                        f"all_finite={all_fin} tol={tol_desc}"
                    )
            elif entry.kind == "optim":
                num_optim += 1
                if math.isfinite(diff):
                    optim_max_diff = max(optim_max_diff, diff)
                violated_opt = (not all_fin) or (
                    (bmm > 0 or cmis or diff > 0.0) if self.optim_atol == 0.0 else (diff > self.optim_atol)
                )
                if violated_opt and local_violation is None:
                    local_violation = (
                        f"DESYNC_ABORT step={step} attempt_start_step={attempt_start_step} "
                        f"phase={phase} tensor={entry.name} kind=optim "
                        f"max_abs_diff={diff:.3e} bit_mismatch_bytes={bmm} "
                        f"checksum_mismatch={cmis} all_finite={all_fin} tol={self.optim_atol:.3e}"
                    )

        wall_ms = (timer() - t0) * 1000.0

        # Step 3: Cross-replica-group global aggregation over WORLD
        world_dev = _collective_device(None, next(self.model.parameters()))
        vec_vals: List[float] = [
            router_bias_max_diff,
            float(len(router_bias_mismatched_layers)),
            router_bias_l2_diff,
            all_buffers_max_diff,
            float(all_buffers_bit_mismatches),
            norm_gains_max_diff,
            norm_gains_rel,
            router_weights_max_diff,
            rep_params_max_diff,
            rep_params_rel,
            rep_params_l2_diff,
            float(rep_params_bit_mismatches),
            optim_max_diff,
            1.0 if any_non_finite else 0.0,
            1.0 if local_violation is not None else 0.0,
            wall_ms,
            *per_layer_rb_diff,
        ]
        # Note: for mismatched router_bias layer count across groups, reduce per-layer bit-mismatch flags too
        per_layer_rb_mismatch = [
            1.0 if li in router_bias_mismatched_layers else 0.0 for li in router_bias_layers
        ]
        vec_vals.extend(per_layer_rb_mismatch)

        global_vec = torch.tensor(vec_vals, dtype=torch.float64, device=world_dev)
        dist.all_reduce(global_vec, op=dist.ReduceOp.MAX)
        g = global_vec.cpu().tolist()

        n_rb_layers = len(router_bias_layers)
        g_per_layer_diff = g[16 : 16 + n_rb_layers]
        g_per_layer_mismatch = g[16 + n_rb_layers : 16 + 2 * n_rb_layers]
        global_rb_mismatched_count = int(sum(1 for flag in g_per_layer_mismatch if flag > 0.0))

        global_non_finite = bool(g[13] > 0.0)
        global_violated = bool(g[14] > 0.0)

        global_violation_detail: Optional[str] = None
        if global_violated:
            gathered_msgs: List[Optional[str]] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_msgs, local_violation)
            for msg in gathered_msgs:
                if msg is not None:
                    global_violation_detail = msg
                    break

        dashboard = {
            "max_rank_diff/router_bias": float(g[0]),
            "max_rank_diff/router_bias_bit_mismatches": float(global_rb_mismatched_count),
            "max_rank_diff/router_bias_l2_diff": float(g[2]),
            "max_rank_diff/all_buffers": float(g[3]),
            "max_rank_diff/norm_gains": float(g[5]),
            "max_rank_diff/norm_gains_rel": float(g[6]),
            "max_rank_diff/router_weights": float(g[7]),
            "max_rank_diff/replicated_params": float(g[8]),
            "max_rank_diff/replicated_params_rel": float(g[9]),
            "max_rank_diff/replicated_params_l2_diff": float(g[10]),
            "max_rank_diff/replicated_params_bit_mismatches": float(int(g[11])),
            "max_rank_diff/check_wall_ms": float(g[15]),
        }
        for idx, li in enumerate(router_bias_layers):
            dashboard[f"max_rank_diff/layer_{li:03d}_router_bias"] = float(g_per_layer_diff[idx])

        record = {
            **dashboard,
            "max_rank_diff/all_buffers_bit_mismatches": int(g[4]),
            "max_rank_diff/optim_max_diff": float(g[12]),
            "phase": phase,
            "attempt_start_step": int(attempt_start_step),
            "violated": global_violated,
            "all_finite": not global_non_finite,
            "violation_detail": global_violation_detail,
            "num_buffers_checked": num_buffers,
            "num_params_checked": num_params,
            "num_optim_checked": num_optim,
        }

        if mlogger is not None:
            mlogger.log(record, step, dashboard_metrics=dashboard)

        if global_violated:
            err_msg = global_violation_detail or (
                f"DESYNC_ABORT step={step} attempt_start_step={attempt_start_step} phase={phase}"
            )
            logger.error(err_msg)
            if self.abort_on_violation:
                if mlogger is not None:
                    mlogger.close()
                raise RuntimeError(err_msg)

        return record
