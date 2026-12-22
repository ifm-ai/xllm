"""Hopper SM90 (H200) exact B300 1x32 / 32x32 RCEIL UE8M0 MXFP8 fake-quant backend.

Mathematical exactness theorem:
  Every normal ``(q_e4m3fn, sf_ue8m0)`` product ``q * 2^(sf - 127)`` has 3 mantissa bits
  and fits inside ``bfloat16`` (7 mantissa bits, identical 8-bit exponent range) with
  **zero rounding error**, while non-finite sentinel bytes (``q = 0x7F``, ``sf = 0xFF``)
  map strictly to ``NaN`` (never laundered to finite ``+/-448 * scale``).

This module is completely self-contained and provides:
  1. Explicit capability & opt-out gating (``sm90_mxfp8_available`` defaults to strict
     Hopper ``CC == 9``; ``allow_any_cuda=True`` enables opt-in config-flag execution on
     any CUDA ``CC >= 8`` GPU for cross-arch verification; ``XLLM_SM90_MXFP8=0`` opts out).
  2. Clean native GEMM backend hook (``XLLM_SM90_MXFP8_GEMM_BACKEND=bf16|wgmma`` and
     ``register_sm90_wgmma_backend``) so a native SM90 ``wgmma K=32`` kernel drops in
     directly without touching callers.
  3. Zero-sync Triton dequantization kernels from packed ``128x4`` swizzled
     ``(q_e4m3fn, sf_ue8m0)`` -> ``bf16`` for ``varlen_m``, 3D/2D dense weights
     (``quant_dim=-1``, ``quant_dim=-2``, and direct ``32x32`` tile scales), and
     ``varlen_k`` (``M``/``N``-major, ``K_e == 0`` safe).
  4. Zero-sync Triton packed ``varlen_m``, ``varlen_k``, and ``32x32`` weight quantizers
     (plus ``MXFP8Weight32x32`` and ``128x4`` scale packing helpers) for packed ``(q, sf)``
     and ``wgmma`` callers.
  5. Fused single-pass Triton ``quant_dequant_*_bf16`` kernels (row-wise ``1x32``,
     col-wise ``1x32``, ``32x32`` tile-constant, per-expert isolated ``varlen_k``,
     fused SwiGLU fwd/bwd + quant-dequant, and fused tanh-GELU + quant-dequant) that
     eliminate the ``sf_128x4`` HBM round-trip on the ``bf16`` GEMM backend.
  6. Fast GEMM executors using cuBLAS ``torch.mm`` / ``addmm_`` for ``E == 1`` and
     optional ``quack.gemm_interface`` with automatic fallback to
     ``torch.nn.functional.grouped_mm`` / ``torch._grouped_mm`` / per-expert ``torch.mm``
     for ``E > 1`` (``M_e == 0`` and ``add_to_output=True`` safe).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import operator
import os
import threading
import weakref
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

MXFP8_BLOCK_SIZE = 32
SF_TILE_M = 128
SF_TILE_K = 4
F8E4M3_MAX = 448.0
E4M3_NAN_BYTE = 0x7F
E8M0_NAN_BYTE = 0xFF
MBITS_F32 = 23
F32_MIN_NORMAL = float(torch.finfo(torch.float32).tiny)
_INT32_MAX = (1 << 31) - 1

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

_SM90_CAP_CACHE: Dict[int, Tuple[int, int]] = {}
_QUACK_SM90_BF16_IMPORTABLE: Optional[bool] = None
_WGMMA_MODULE_CHECKED = False
_WGMMA_BACKEND_HOOKS: Dict[str, Optional[Callable[..., Tensor]]] = {
    "fwd": None,
    "dgrad": None,
    "wgrad": None,
}

# 1-slot per-device forward activation quant_dequant dedup cache for E == 1 dense linear
_SM90_ACT_QD_LOCK = threading.RLock()
_SM90_ACT_QD_CACHE: Dict[int, Tuple[int, Tuple[Any, ...], Any, Any, int, int, Tensor]] = {}
_SM90_ACT_QD_NEXT_ID = 0


def _to_contiguous_resolved(t: Tensor) -> Tensor:
    """Resolve pending lazy negation views and ensure contiguous memory layout."""
    if t.is_neg():
        t = t.resolve_neg()
    return t if t.is_contiguous() else t.contiguous()


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    """Return True if the current CUDA stream for ``device`` is undergoing CUDA Graph capture."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    dev_idx = device.index
    if dev_idx is not None and dev_idx != torch.cuda.current_device():
        with torch.cuda.device(dev_idx):
            return bool(torch.cuda.is_current_stream_capturing())
    return bool(torch.cuda.is_current_stream_capturing())


def _safe_tensor_version(t: Optional[Tensor]) -> int:
    if t is None or t.is_inference():
        return -1
    return int(t._version)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _as_e4m3(t: Tensor) -> Tensor:
    if t.dtype == torch.float8_e4m3fn:
        return t
    if t.dtype == torch.uint8:
        return t.view(torch.float8_e4m3fn)
    raise TypeError(f"Expected float8_e4m3fn or uint8 qdata, got {t.dtype}")


def _as_e8m0(t: Tensor) -> Tensor:
    if t.dtype == torch.float8_e8m0fnu:
        return t
    if t.dtype == torch.uint8:
        return t.view(torch.float8_e8m0fnu)
    raise TypeError(f"Expected float8_e8m0fnu or uint8 scale, got {t.dtype}")


def _cuda_compute_capability(device: Optional[torch.device] = None) -> Optional[Tuple[int, int]]:
    if not torch.cuda.is_available():
        return None
    try:
        if device is not None:
            if device.type != "cuda":
                return None
            idx = device.index if device.index is not None else torch.cuda.current_device()
        else:
            idx = torch.cuda.current_device()
        cap = _SM90_CAP_CACHE.get(idx)
        if cap is None:
            cap = torch.cuda.get_device_capability(idx)
            _SM90_CAP_CACHE[idx] = cap
        return (int(cap[0]), int(cap[1]))
    except Exception:
        return None


def _is_sm90_cuda(device: Optional[torch.device] = None) -> bool:
    """Return True strictly on Hopper SM90 (compute capability major == 9)."""
    cap = _cuda_compute_capability(device)
    return cap is not None and cap[0] == 9


def _is_supported_mxfp8_cuda(device: Optional[torch.device] = None) -> bool:
    """Return True on any CUDA GPU with compute capability >= 8 (Ampere, Ada, Hopper, Blackwell)."""
    cap = _cuda_compute_capability(device)
    return cap is not None and cap[0] >= 8


def sm90_mxfp8_enabled(override: Optional[bool] = None) -> bool:
    """Return whether Hopper SM90 exact MXFP8 backend is enabled (default ON when requested; XLLM_SM90_MXFP8=0 opts out)."""
    if override is not None:
        return bool(override)
    raw = os.environ.get("XLLM_SM90_MXFP8", "").strip().lower()
    if raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    return True


def sm90_mxfp8_available(
    device: Optional[torch.device] = None,
    *,
    allow_any_cuda: bool = False,
) -> bool:
    """Return True when Triton is importable, ``XLLM_SM90_MXFP8 != 0``, and the CUDA device is supported.

    By default checks strictly Hopper SM90 (``CC == 9``). Pass ``allow_any_cuda=True`` for
    explicit opt-in model config flags to run exact MXFP8 fake-quant on any CUDA ``CC >= 8`` GPU.
    """
    if triton is None:
        return False
    if not sm90_mxfp8_enabled():
        return False
    if allow_any_cuda:
        return _is_supported_mxfp8_cuda(device)
    return _is_sm90_cuda(device)


def sm90_mxfp8_gemm_backend() -> str:
    """Return active SM90 MXFP8 GEMM backend: ``'bf16'`` (default) or ``'wgmma'``."""
    raw = os.environ.get("XLLM_SM90_MXFP8_GEMM_BACKEND", "bf16").strip().lower()
    if raw in ("wgmma", "native", "fp8_wgmma"):
        return "wgmma"
    return "bf16"


def sm90_mxfp8_grouped_backend() -> str:
    """Return grouped BF16 GEMM selector on SM90: ``'auto'`` (default), ``'quack'``, or ``'torch'``."""
    raw = os.environ.get("XLLM_SM90_MXFP8_GROUPED_BACKEND", "auto").strip().lower()
    if raw in ("quack", "torch", "auto"):
        return raw
    return "auto"


def register_sm90_wgmma_backend(
    *,
    fwd: Optional[Callable[..., Tensor]] = None,
    dgrad: Optional[Callable[..., Tensor]] = None,
    wgrad: Optional[Callable[..., Tensor]] = None,
) -> None:
    """Register native SM90 ``wgmma K=32`` MXFP8 grouped GEMM executors for ``XLLM_SM90_MXFP8_GEMM_BACKEND=wgmma``."""
    if fwd is not None:
        _WGMMA_BACKEND_HOOKS["fwd"] = fwd
    if dgrad is not None:
        _WGMMA_BACKEND_HOOKS["dgrad"] = dgrad
    if wgrad is not None:
        _WGMMA_BACKEND_HOOKS["wgrad"] = wgrad


def _resolve_wgmma_hook(mode: str) -> Optional[Callable[..., Tensor]]:
    global _WGMMA_MODULE_CHECKED
    hook = _WGMMA_BACKEND_HOOKS.get(mode)
    if hook is not None:
        return hook
    if not _WGMMA_MODULE_CHECKED:
        _WGMMA_MODULE_CHECKED = True
        try:
            from xllm.modules.moe import mxfp8_sm90_wgmma as _wg  # type: ignore[import-not-found]

            for m_key, fn_name in (
                ("fwd", "wgmma_mxfp8_grouped_gemm_fwd"),
                ("dgrad", "wgmma_mxfp8_grouped_gemm_dgrad"),
                ("wgrad", "wgmma_mxfp8_grouped_gemm_wgrad"),
            ):
                fn = getattr(_wg, fn_name, None)
                if callable(fn) and _WGMMA_BACKEND_HOOKS.get(m_key) is None:
                    _WGMMA_BACKEND_HOOKS[m_key] = fn
        except ImportError:
            pass
    return _WGMMA_BACKEND_HOOKS.get(mode)


def _has_quack_sm90_bf16() -> bool:
    global _QUACK_SM90_BF16_IMPORTABLE
    if _QUACK_SM90_BF16_IMPORTABLE is not None:
        return _QUACK_SM90_BF16_IMPORTABLE
    try:
        import quack.gemm_interface as _gi  # noqa: F401

        _QUACK_SM90_BF16_IMPORTABLE = callable(getattr(_gi, "gemm", None)) and callable(
            getattr(_gi, "gemm_add_inplace", None)
        )
    except Exception:
        _QUACK_SM90_BF16_IMPORTABLE = False
    return _QUACK_SM90_BF16_IMPORTABLE


def _cu_to_i32(cu: Tensor, device: torch.device) -> Tensor:
    if cu.is_neg():
        cu = cu.resolve_neg()
    if cu.dtype == torch.int32 and cu.is_contiguous() and cu.device == device:
        return cu
    if cu.device.type == "cpu" and device.type == "cuda" and _is_cuda_stream_capturing(device):
        if not cu.is_pinned():
            raise RuntimeError(
                "CUDA Graph capture does not accept a pageable CPU `cu_seqlens` tensor "
                "(pass a persistent CUDA tensor or a contiguous pinned CPU tensor)."
            )
        if not cu.is_contiguous():
            raise RuntimeError(
                "CUDA Graph capture requires a contiguous pinned CPU `cu_seqlens` tensor."
            )
        with torch.cuda.device(device):
            cu_dev = cu.to(device=device, non_blocking=True)
            return cu_dev if cu_dev.dtype == torch.int32 else cu_dev.to(dtype=torch.int32)
    if device.type == "cuda":
        with torch.cuda.device(device):
            return cu.to(device=device, dtype=torch.int32).contiguous()
    return cu.to(device=device, dtype=torch.int32).contiguous()


def _bsearch_steps(num_experts: int) -> int:
    if num_experts <= 1:
        return 0
    return (num_experts - 1).bit_length()


def _varlen_total_tiles_no_sync(total_len: int, num_experts: int) -> int:
    if num_experts <= 0:
        return 0
    return _ceil_div(total_len, SF_TILE_M) + max(num_experts - 1, 0)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def mxfp8_dedup_act_quant_enabled(enabled: Optional[bool] = None) -> bool:
    """Return whether 1-slot ``E=1`` dense activation MXFP8 quant dedup is enabled (default ON)."""
    if enabled is not None:
        return bool(enabled)
    if _env_flag("XLLM_DISABLE_MXFP8_DEDUP_ACT_QUANT"):
        return False
    val = os.environ.get("XLLM_MXFP8_DEDUP_ACT_QUANT")
    if val is None or val.strip() == "":
        return True
    return val.strip().lower() in _TRUTHY


def _is_fsdp_managed_module(module: torch.nn.Module) -> bool:
    """Return True if ``module`` is an FSDP1/FSDP2 unit or a child owned by one."""
    try:
        from torch.distributed.fsdp import FSDPModule

        if isinstance(module, FSDPModule):
            return True
    except Exception:
        pass
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1

        if isinstance(module, FSDP1):
            return True
    except Exception:
        pass
    get_state = getattr(module, "_get_fsdp_state", None)
    if callable(get_state):
        return True
    try:
        from torch.distributed.fsdp._fully_shard._fully_shard import _get_module_fsdp_state

        if _get_module_fsdp_state(module) is not None:
            return True
    except Exception:
        pass
    if any(
        attr in module.__dict__
        for attr in ("_fsdp_owner_ref", "_fsdp_owner", "_owning_fsdp_module")
    ):
        return True
    try:
        from torch.distributed.tensor import DTensor

        for param in module.parameters(recurse=False):
            if isinstance(param, DTensor) or isinstance(getattr(param, "data", None), DTensor):
                return True
    except Exception:
        pass
    try:
        from torch.distributed.fsdp.flat_param import FlatParameter

        for param in module.parameters(recurse=False):
            if isinstance(param, FlatParameter):
                return True
    except Exception:
        pass
    return False


def _inspect_fsdp_reshard_after_forward(module: torch.nn.Module) -> Optional[bool]:
    """Query the owning FSDP unit's reshard-after-forward policy (``None`` if unknown)."""
    try:
        from xllm.distributed.wrap import _get_module_reshard_after_forward

        return _get_module_reshard_after_forward(module)
    except ImportError:
        pass

    # Standalone fallback when mxfp8_sm90 is imported without xllm.distributed.
    missing = object()
    cur: Optional[torch.nn.Module] = module
    seen: set[int] = set()
    owner: Optional[torch.nn.Module] = None
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        is_unit = callable(getattr(cur, "_get_fsdp_state", None))
        if not is_unit:
            try:
                from torch.distributed.fsdp import FSDPModule

                is_unit = isinstance(cur, FSDPModule)
            except Exception:
                is_unit = False
        if not is_unit:
            try:
                from torch.distributed.fsdp._fully_shard._fully_shard import _get_module_fsdp_state

                is_unit = _get_module_fsdp_state(cur) is not None
            except Exception:
                is_unit = False
        if not is_unit:
            try:
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1

                is_unit = isinstance(cur, FSDP1)
            except Exception:
                is_unit = False
        if is_unit:
            owner = cur
            break
        owner_ref = getattr(cur, "_fsdp_owner_ref", None)
        if callable(owner_ref):
            cur = owner_ref()
            continue
        nxt = getattr(cur, "_fsdp_owner", None) or getattr(cur, "_owning_fsdp_module", None)
        cur = nxt if isinstance(nxt, torch.nn.Module) else None

    if owner is None:
        return None
    get_state = getattr(owner, "_get_fsdp_state", None)
    state = get_state() if callable(get_state) else None
    if state is None:
        try:
            from torch.distributed.fsdp._fully_shard._fully_shard import _get_module_fsdp_state

            state = _get_module_fsdp_state(owner)
        except Exception:
            state = None
    if state is not None:
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups:
            vals = [getattr(g, "post_forward_mesh_info", missing) for g in groups]
            if any(v is missing for v in vals):
                return None
            return any(v is not None for v in vals)
        single = getattr(state, "_fsdp_param_group", None)
        if single is not None:
            val = getattr(single, "post_forward_mesh_info", missing)
            if val is missing:
                return None
            return val is not None
        return None
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1, ShardingStrategy

        if isinstance(owner, FSDP1):
            strategy = getattr(owner, "sharding_strategy", None)
            if strategy in (ShardingStrategy.FULL_SHARD, ShardingStrategy.HYBRID_SHARD):
                return True
            if strategy in (
                ShardingStrategy.SHARD_GRAD_OP,
                ShardingStrategy._HYBRID_SHARD_ZERO2,
                ShardingStrategy.NO_SHARD,
            ):
                return False
    except Exception:
        pass
    return None


def should_cache_mxfp8_weight(module: Optional[torch.nn.Module], enabled: bool) -> bool:
    """Return True when ``use_mxfp8_weight_cache`` is enabled and ``module`` is verified resident.

    Plain unsharded modules return ``True`` when ``enabled`` is True. FSDP-managed modules
    (including unwrapped children owned by an FSDP2 unit) inspect the owning unit's
    ``post_forward_mesh_info`` and fail closed (``False``) when reshard-after-forward is active,
    unknown, or raises during inspection.
    """
    if not enabled or module is None:
        return False
    try:
        if not _is_fsdp_managed_module(module):
            return True
        rf = _inspect_fsdp_reshard_after_forward(module)
        return rf is False
    except Exception:
        return False


def _prefix_sum_validated_i32(
    raw_sizes: Sequence[Any],
    *,
    expected_total_rows: Optional[int] = None,
) -> list[int]:
    """Validate exact integer, non-negative, int32-representable group sizes and build prefix sums."""
    cu_vals = [0]
    acc = 0
    for idx, raw_v in enumerate(raw_sizes):
        if isinstance(raw_v, bool):
            raise ValueError(f"group_sizes[{idx}] must be an integer, got bool {raw_v!r}")
        try:
            v = operator.index(raw_v)
        except TypeError as exc:
            raise ValueError(
                f"group_sizes[{idx}] must be an exact integer, got {type(raw_v).__name__} {raw_v!r}"
            ) from exc
        if v < 0:
            raise ValueError(f"group_sizes[{idx}] must be non-negative, got {v}")
        acc += v
        if acc > _INT32_MAX:
            raise ValueError(f"Cumulative group_sizes exceeds int32 max ({_INT32_MAX}): {acc}")
        cu_vals.append(acc)
    if expected_total_rows is not None and acc != int(expected_total_rows):
        raise ValueError(
            f"Sum of group_sizes ({acc}) does not match packed row count ({int(expected_total_rows)})"
        )
    return cu_vals


def _cu_vals_to_gpu_i32(cu_vals: list[int], device: torch.device) -> Tensor:
    """Materialize ``[E + 1]`` int32 ``cu_seqlens`` safely under both eager and CUDA Graph capture."""
    if device.type != "cuda" or not _is_cuda_stream_capturing(device):
        with torch.inference_mode(False), torch.no_grad():
            return torch.tensor(cu_vals, dtype=torch.int32, device=device)

    n = len(cu_vals)
    with torch.cuda.device(device):
        if n <= 1:
            return torch.zeros((n,), dtype=torch.int32, device=device)
        step = cu_vals[1] - cu_vals[0]
        if cu_vals[0] == 0 and all((cu_vals[i] - cu_vals[i - 1]) == step for i in range(2, n)):
            return torch.arange(0, n, dtype=torch.int32, device=device).mul_(step)
        cu = torch.empty((n,), dtype=torch.int32, device=device)
        if triton is not None:
            for base in range(0, n, 32):
                chunk = cu_vals[base : base + 32]
                cnt = len(chunk)
                if cnt < 32:
                    chunk = chunk + [0] * (32 - cnt)
                _fill_packed_i32_32_kernel[(1,)](cu, base, cnt, *chunk, num_warps=1)
        else:
            for idx, val in enumerate(cu_vals):
                cu[idx].fill_(val)
        return cu


def _cuda_group_sizes_to_cu_seqlens_checked(
    gs_dev: Tensor,
    num_experts: int,
    device: torch.device,
    *,
    expected_total_rows: Optional[int] = None,
) -> Tensor:
    """Compute ``[E + 1]`` int32 ``cu_seqlens`` on CUDA with wide int64 bounds validation."""
    gs_c = _to_contiguous_resolved(gs_dev)
    if triton is not None:
        cu_out = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
        has_exp = expected_total_rows is not None
        exp_val = int(expected_total_rows) if has_exp else 0
        block_e = min(1024, max(16, 1 << (max(1, int(num_experts)) - 1).bit_length()))
        num_warps = 4 if block_e >= 256 else 1
        with torch.cuda.device(device):
            _checked_group_sizes_to_cu_seqlens_i32_kernel[(1,)](
                gs_c,
                cu_out,
                num_experts,
                exp_val,
                HAS_EXPECTED=has_exp,
                BLOCK_E=block_e,
                num_warps=num_warps,
            )
        return cu_out
    if _is_cuda_stream_capturing(device):
        raise RuntimeError(
            "CUDA Graph capture with live CUDA/pinned group_sizes requires the Triton "
            "on-device group_sizes validation kernel, which is unavailable."
        )
    cu_vals = _prefix_sum_validated_i32(
        gs_c.detach().cpu().tolist(), expected_total_rows=expected_total_rows
    )
    with torch.inference_mode(False), torch.no_grad():
        return torch.tensor(cu_vals, dtype=torch.int32, device=device)


def _group_sizes_to_cu_seqlens_i32(
    group_sizes: Union[Sequence[int], Tensor],
    num_experts: int,
    device: torch.device,
    *,
    expected_total_rows: Optional[int] = None,
) -> Tensor:
    """Convert ``group_sizes`` (GPU/CPU Tensor or sequence of ints) to ``[E + 1]`` int32 ``cu_seqlens``.

    Semantics under CUDA Graph capture:
      - CUDA tensor: read and validated live on-device on every replay.
      - Contiguous pinned CPU tensor: asynchronously copied (``non_blocking=True``) and validated
        on-device on every replay.
      - Pageable or non-contiguous pinned CPU tensor: rejected with ``RuntimeError`` during capture.
      - Python ``Sequence[int]``: validated and materialized into a graph-private device buffer
        via by-value scalar writes (zero unpinned H2D copy).
    """
    if isinstance(group_sizes, Tensor):
        if group_sizes.dim() != 1 or int(group_sizes.numel()) != num_experts:
            raise ValueError(
                f"Expected 1D group_sizes of length {num_experts}, got {tuple(group_sizes.shape)}"
            )
        if group_sizes.is_floating_point() or group_sizes.is_complex() or group_sizes.dtype == torch.bool:
            raise ValueError(f"group_sizes tensor must have integer dtype, got {group_sizes.dtype}")
        if group_sizes.is_neg():
            group_sizes = group_sizes.resolve_neg()
        if group_sizes.device.type == "cpu":
            if device.type == "cuda" and _is_cuda_stream_capturing(device):
                if not group_sizes.is_pinned():
                    raise RuntimeError(
                        "CUDA Graph capture does not accept a pageable CPU `group_sizes` tensor "
                        "(pass a persistent CUDA tensor, a contiguous pinned CPU tensor, or a "
                        "Python Sequence[int] for capture-time-constant group sizes)."
                    )
                if not group_sizes.is_contiguous():
                    raise RuntimeError(
                        "CUDA Graph capture requires a contiguous pinned CPU `group_sizes` tensor."
                    )
                with torch.cuda.device(device):
                    gs_dev = group_sizes.to(device=device, non_blocking=True)
                    return _cuda_group_sizes_to_cu_seqlens_checked(
                        gs_dev, num_experts, device, expected_total_rows=expected_total_rows
                    )
            cu_vals = _prefix_sum_validated_i32(
                group_sizes.tolist(), expected_total_rows=expected_total_rows
            )
            with torch.inference_mode(False), torch.no_grad():
                return torch.tensor(cu_vals, dtype=torch.int32, device=device)
        if device.type == "cuda":
            with torch.cuda.device(device):
                gs_dev = group_sizes if group_sizes.device == device else group_sizes.to(device=device)
                return _cuda_group_sizes_to_cu_seqlens_checked(
                    gs_dev, num_experts, device, expected_total_rows=expected_total_rows
                )
        cu_vals = _prefix_sum_validated_i32(
            group_sizes.detach().cpu().tolist(), expected_total_rows=expected_total_rows
        )
        with torch.inference_mode(False), torch.no_grad():
            return torch.tensor(cu_vals, dtype=torch.int32, device=device)
    if len(group_sizes) != num_experts:
        raise ValueError(f"Expected {num_experts} group sizes, got {len(group_sizes)}")
    cu_vals = _prefix_sum_validated_i32(group_sizes, expected_total_rows=expected_total_rows)
    return _cu_vals_to_gpu_i32(cu_vals, device)


def _interleave_w1_w3(w1: Tensor, w3: Tensor, n: int) -> Tensor:
    e = w1.shape[0] // n
    return torch.stack((w1.view(n, e, -1), w3.view(n, e, -1)), dim=2).reshape(n, 2 * e, -1)


def _safe_view_weight_3d(w: Tensor, shape: Tuple[int, ...]) -> Tensor:
    if w.is_neg():
        w = w.resolve_neg()
    if w.ndim > 0 and all(s == 0 for s in w.stride()):
        return torch.as_strided(w, shape, (0,) * len(shape))
    return w.contiguous().view(*shape)


def _unpack_w13_3d(
    w1: Optional[Tensor],
    w3: Optional[Tensor],
    w13: Optional[Tensor],
    n: int,
    dim: int,
) -> Tuple[int, Tensor]:
    assert n > 0, f"num_experts must be > 0 to unpack weights, got {n}"
    if w13 is not None:
        assert w1 is None and w3 is None, "Pass either w13 or (w1, w3), not both"
        assert w13.ndim == 2 and int(w13.shape[0]) % (2 * n) == 0 and int(w13.shape[1]) == dim, (
            f"Expected 2D w13 of shape (2*{n}*E, {dim}), got {tuple(w13.shape)}"
        )
        e = int(w13.shape[0]) // (2 * n)
        return e, _safe_view_weight_3d(w13, (n, 2 * e, dim))
    assert w1 is not None and w3 is not None
    assert w1.ndim == 2 and w3.ndim == 2 and w1.shape == w3.shape, (
        f"Expected matching 2D (w1, w3), got {tuple(w1.shape)} and {tuple(w3.shape)}"
    )
    assert int(w1.shape[0]) % n == 0 and int(w1.shape[1]) == dim, (
        f"Expected 2D w1/w3 of shape ({n}*E, {dim}), got {tuple(w1.shape)}"
    )
    e = int(w1.shape[0]) // n
    w1_c = _to_contiguous_resolved(w1)
    w3_c = _to_contiguous_resolved(w3)
    return e, _interleave_w1_w3(w1_c, w3_c, n)


def _compute_e8m0_scale_rceil(max_abs: Tensor, target_max: float = F8E4M3_MAX) -> Tensor:
    """Compute biased UE8M0 scale bytes using exact B300 round-up (RCEIL) scaling."""
    max_abs_f32 = max_abs.to(torch.float32)
    nonfinite = ~torch.isfinite(max_abs_f32)
    is_zero = max_abs_f32 == 0.0
    safe_max_abs = torch.where(nonfinite, torch.zeros_like(max_abs_f32), max_abs_f32)
    scale_int32 = (safe_max_abs / float(target_max)).contiguous().view(torch.int32)
    exp_biased = torch.bitwise_right_shift(scale_int32, MBITS_F32) & 0xFF
    has_frac = (scale_int32 & ((1 << MBITS_F32) - 1)) != 0
    scale_biased = exp_biased + has_frac.to(torch.int32)
    pos_finite = (~nonfinite) & (~is_zero)
    scale_biased = torch.where(pos_finite & (scale_biased < 1), torch.ones_like(scale_biased), scale_biased)
    scale_u8 = torch.clamp(scale_biased, max=E8M0_NAN_BYTE).to(torch.uint8)
    return torch.where(nonfinite, torch.full_like(scale_u8, E8M0_NAN_BYTE), scale_u8)


def _e8m0_u8_to_fp32(scale_u8: Tensor) -> Tensor:
    scale_fp32 = torch.bitwise_left_shift(scale_u8.to(torch.int32), MBITS_F32).view(torch.float32)
    return torch.clamp(scale_fp32, min=F32_MIN_NORMAL)


def _e8m0_u8_to_dequant_fp32(scale_u8: Tensor) -> Tensor:
    u8_i32 = scale_u8.to(torch.int32)
    normal = torch.bitwise_left_shift(u8_i32, MBITS_F32).view(torch.float32)
    val = torch.where(u8_i32 == 0, torch.full_like(normal, 2.0**-127), normal)
    return torch.where(u8_i32 == E8M0_NAN_BYTE, torch.full_like(val, float("nan")), val)


def _quantize_blocks_f32_non_laundering(blocks_f32: Tensor, reduce_dims: Tuple[int, ...]) -> Tuple[Tensor, Tensor]:
    nonfinite = ~torch.isfinite(blocks_f32)
    has_nonfinite = nonfinite
    for d in sorted(reduce_dims):
        has_nonfinite = has_nonfinite.any(dim=d, keepdim=True)
    finite_abs = torch.where(nonfinite, torch.zeros_like(blocks_f32), torch.abs(blocks_f32))
    max_abs = torch.amax(finite_abs, dim=reduce_dims, keepdim=True)
    scale_u8 = _compute_e8m0_scale_rceil(max_abs, F8E4M3_MAX)
    scale_u8 = torch.where(has_nonfinite, torch.full_like(scale_u8, E8M0_NAN_BYTE), scale_u8)

    scale_fp32 = _e8m0_u8_to_fp32(scale_u8)
    data_lp = torch.clamp(blocks_f32 / scale_fp32, min=-F8E4M3_MAX, max=F8E4M3_MAX)
    data_lp = torch.where(nonfinite, torch.full_like(data_lp, float("nan")), data_lp)
    q_blocks = data_lp.to(torch.float8_e4m3fn)
    q_u8 = q_blocks.view(torch.uint8)
    q_u8 = torch.where(nonfinite, torch.full_like(q_u8, E4M3_NAN_BYTE), q_u8)
    return q_u8.view(torch.float8_e4m3fn), scale_u8


def pack_sf_128x4(
    scale_2d_or_3d: Tensor,
    *,
    pad_byte: int = 0,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Pack ``(mn, sf_k)`` or ``(L, mn, sf_k)`` E8M0 scale factors into ``128x4`` swizzled atoms."""
    is_2d = scale_2d_or_3d.ndim == 2
    if is_2d:
        scale_3d = scale_2d_or_3d.unsqueeze(0)
    else:
        assert scale_2d_or_3d.ndim == 3, f"Expected 2D or 3D scale tensor, got {tuple(scale_2d_or_3d.shape)}"
        scale_3d = scale_2d_or_3d

    orig_dtype = scale_3d.dtype
    batch_l, mn, sf_k = scale_3d.shape
    rm = _ceil_div(mn, SF_TILE_M)
    rk = _ceil_div(sf_k, SF_TILE_K)
    mn_pad = rm * SF_TILE_M
    sf_k_pad = rk * SF_TILE_K

    u8 = scale_3d.contiguous().view(torch.uint8)
    if mn_pad != mn or sf_k_pad != sf_k:
        padded = torch.full(
            (batch_l, mn_pad, sf_k_pad),
            int(pad_byte) & 0xFF,
            dtype=torch.uint8,
            device=scale_3d.device,
        )
        if mn > 0 and sf_k > 0:
            padded[:, :mn, :sf_k] = u8
    else:
        padded = u8

    blocks = padded.view(batch_l, rm, SF_TILE_M, rk, SF_TILE_K).permute(0, 1, 3, 2, 4)
    swizzled = blocks.reshape(batch_l, rm, rk, 4, 32, 4).transpose(3, 4).contiguous()
    if out is not None:
        out_e8 = _as_e8m0(out)
        expected_shape = (rm, rk, 32, 4, 4) if is_2d else (batch_l, rm, rk, 32, 4, 4)
        assert tuple(out_e8.shape) == expected_shape, f"Expected out shape {expected_shape}, got {tuple(out_e8.shape)}"
        out_e8.view(torch.uint8).copy_(swizzled.squeeze(0) if is_2d else swizzled)
        return out_e8
    res = swizzled.squeeze(0) if is_2d else swizzled
    return res.view(orig_dtype)


def unpack_sf_128x4(blocked: Tensor, mn: int, sf_k: int) -> Tensor:
    """Unswizzle ``(rm, rk, 32, 4, 4)`` or ``(L, rm, rk, 32, 4, 4)`` blocked SF atoms back to ``(L, mn, sf_k)``."""
    is_5d = blocked.ndim == 5
    b6 = blocked.unsqueeze(0) if is_5d else blocked
    assert b6.ndim == 6 and tuple(b6.shape[3:]) == (32, 4, 4), f"Bad blocked SF shape {tuple(blocked.shape)}"
    batch_l, rm, rk = b6.shape[:3]
    orig_dtype = blocked.dtype
    u8 = b6.contiguous().view(torch.uint8)
    u8 = u8.transpose(3, 4).reshape(batch_l, rm, rk, SF_TILE_M, SF_TILE_K)
    u8 = u8.permute(0, 1, 3, 2, 4).reshape(batch_l, rm * SF_TILE_M, rk * SF_TILE_K)
    out = u8[:, :mn, :sf_k].contiguous().view(orig_dtype)
    return out.squeeze(0) if is_5d else out


@dataclass(frozen=True, eq=False)
class MXFP8Weight32x32:
    """Single-copy 2D ``32x32`` tile-constant MXFP8 weight container."""

    qdata: Tensor
    tile_scales: Optional[Tensor]
    orig_dtype: torch.dtype = torch.bfloat16
    fprop_sf_packed: Optional[Tensor] = None
    dgrad_sf_packed: Optional[Tensor] = None
    qdata_t: Optional[Tensor] = None
    packed_sf_pad_byte: int = 0

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.qdata.shape)

    @property
    def ndim(self) -> int:
        return self.qdata.ndim

    @property
    def device(self) -> torch.device:
        return self.qdata.device

    def fprop_scale(self, *, sf_pad_byte: int = 0) -> Tensor:
        if self.fprop_sf_packed is not None and (int(sf_pad_byte) & 0xFF) == self.packed_sf_pad_byte:
            return self.fprop_sf_packed
        if self.tile_scales is None:
            assert self.fprop_sf_packed is not None
            mn, k = self.qdata.shape[-2], self.qdata.shape[-1]
            sc_2d = unpack_sf_128x4(self.fprop_sf_packed, mn, _ceil_div(k, MXFP8_BLOCK_SIZE))
            return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)
        sc_2d = (
            self.tile_scales.view(torch.uint8)
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-2)
            .contiguous()
            .view(self.tile_scales.dtype)
        )
        return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)

    def dgrad_scale(self, *, sf_pad_byte: int = 0) -> Tensor:
        if self.dgrad_sf_packed is not None and (int(sf_pad_byte) & 0xFF) == self.packed_sf_pad_byte:
            return self.dgrad_sf_packed
        if self.tile_scales is None:
            assert self.dgrad_sf_packed is not None
            m, k = self.qdata.shape[-2], self.qdata.shape[-1]
            sc_2d = unpack_sf_128x4(self.dgrad_sf_packed, k, _ceil_div(m, MXFP8_BLOCK_SIZE))
            return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)
        sc_2d = (
            self.tile_scales.view(torch.uint8)
            .transpose(-1, -2)
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-2)
            .contiguous()
            .view(self.tile_scales.dtype)
        )
        return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)

    def dequantize(self, *, out_dtype: torch.dtype = torch.float32) -> Tensor:
        if self.tile_scales is None:
            assert self.fprop_sf_packed is not None
            if self.qdata.is_cuda and triton is not None:
                return dequant_dense_3d_bf16(self.qdata, self.fprop_sf_packed, quant_dim=-1, out_dtype=out_dtype)
            q_f32 = _as_e4m3(self.qdata).to(torch.float32)
            mn, k = int(q_f32.shape[-2]), int(q_f32.shape[-1])
            sc_2d = unpack_sf_128x4(self.fprop_sf_packed, mn, _ceil_div(k, MXFP8_BLOCK_SIZE))
            sc_f32 = _e8m0_u8_to_dequant_fp32(sc_2d.contiguous().view(torch.uint8)).repeat_interleave(
                MXFP8_BLOCK_SIZE, dim=-1
            )
            return (q_f32 * sc_f32).to(out_dtype)
        q_f32 = _as_e4m3(self.qdata).to(torch.float32)
        sc_f32 = (
            _e8m0_u8_to_dequant_fp32(_as_e8m0(self.tile_scales).contiguous().view(torch.uint8))
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-2)
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-1)
        )
        return (q_f32 * sc_f32).to(out_dtype)


# =============================================================================
# Triton Kernels (De-quant, Quant-Dequant, Zero-Sync Packed Quant, Fused Act)
# =============================================================================

if triton is not None:

    @triton.jit
    def _fill_packed_i32_32_kernel(
        OUT_PTR,
        BASE: tl.int64,
        COUNT: tl.int32,
        v0: tl.int32, v1: tl.int32, v2: tl.int32, v3: tl.int32,
        v4: tl.int32, v5: tl.int32, v6: tl.int32, v7: tl.int32,
        v8: tl.int32, v9: tl.int32, v10: tl.int32, v11: tl.int32,
        v12: tl.int32, v13: tl.int32, v14: tl.int32, v15: tl.int32,
        v16: tl.int32, v17: tl.int32, v18: tl.int32, v19: tl.int32,
        v20: tl.int32, v21: tl.int32, v22: tl.int32, v23: tl.int32,
        v24: tl.int32, v25: tl.int32, v26: tl.int32, v27: tl.int32,
        v28: tl.int32, v29: tl.int32, v30: tl.int32, v31: tl.int32,
    ):
        if COUNT > 0: tl.store(OUT_PTR + BASE + 0, v0)
        if COUNT > 1: tl.store(OUT_PTR + BASE + 1, v1)
        if COUNT > 2: tl.store(OUT_PTR + BASE + 2, v2)
        if COUNT > 3: tl.store(OUT_PTR + BASE + 3, v3)
        if COUNT > 4: tl.store(OUT_PTR + BASE + 4, v4)
        if COUNT > 5: tl.store(OUT_PTR + BASE + 5, v5)
        if COUNT > 6: tl.store(OUT_PTR + BASE + 6, v6)
        if COUNT > 7: tl.store(OUT_PTR + BASE + 7, v7)
        if COUNT > 8: tl.store(OUT_PTR + BASE + 8, v8)
        if COUNT > 9: tl.store(OUT_PTR + BASE + 9, v9)
        if COUNT > 10: tl.store(OUT_PTR + BASE + 10, v10)
        if COUNT > 11: tl.store(OUT_PTR + BASE + 11, v11)
        if COUNT > 12: tl.store(OUT_PTR + BASE + 12, v12)
        if COUNT > 13: tl.store(OUT_PTR + BASE + 13, v13)
        if COUNT > 14: tl.store(OUT_PTR + BASE + 14, v14)
        if COUNT > 15: tl.store(OUT_PTR + BASE + 15, v15)
        if COUNT > 16: tl.store(OUT_PTR + BASE + 16, v16)
        if COUNT > 17: tl.store(OUT_PTR + BASE + 17, v17)
        if COUNT > 18: tl.store(OUT_PTR + BASE + 18, v18)
        if COUNT > 19: tl.store(OUT_PTR + BASE + 19, v19)
        if COUNT > 20: tl.store(OUT_PTR + BASE + 20, v20)
        if COUNT > 21: tl.store(OUT_PTR + BASE + 21, v21)
        if COUNT > 22: tl.store(OUT_PTR + BASE + 22, v22)
        if COUNT > 23: tl.store(OUT_PTR + BASE + 23, v23)
        if COUNT > 24: tl.store(OUT_PTR + BASE + 24, v24)
        if COUNT > 25: tl.store(OUT_PTR + BASE + 25, v25)
        if COUNT > 26: tl.store(OUT_PTR + BASE + 26, v26)
        if COUNT > 27: tl.store(OUT_PTR + BASE + 27, v27)
        if COUNT > 28: tl.store(OUT_PTR + BASE + 28, v28)
        if COUNT > 29: tl.store(OUT_PTR + BASE + 29, v29)
        if COUNT > 30: tl.store(OUT_PTR + BASE + 30, v30)
        if COUNT > 31: tl.store(OUT_PTR + BASE + 31, v31)

    @triton.jit(debug=True)
    def _checked_group_sizes_to_cu_seqlens_i32_kernel(
        GS_PTR,
        CU_PTR,
        NUM_EXPERTS: tl.int32,
        EXPECTED_TOTAL: tl.int64,
        HAS_EXPECTED: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        tl.store(CU_PTR + 0, tl.cast(0, tl.int32))
        acc = tl.cast(0, tl.int64)
        offs_base = tl.arange(0, BLOCK_E)
        for start in range(0, NUM_EXPERTS, BLOCK_E):
            offs = start + offs_base
            mask = offs < NUM_EXPERTS
            vals = tl.load(GS_PTR + offs, mask=mask, other=0).to(tl.int64)
            tl.device_assert(
                (~mask) | ((vals >= 0) & (vals <= 2147483647)),
                "group_sizes entry out of [0, INT32_MAX]",
            )
            chunk_prefix = tl.cumsum(vals, axis=0) + acc
            tl.device_assert(
                (~mask) | (chunk_prefix <= 2147483647),
                "cumulative group_sizes exceeds INT32_MAX",
            )
            tl.store(CU_PTR + offs + 1, chunk_prefix.to(tl.int32), mask=mask)
            acc = acc + tl.sum(vals, axis=0)
        if HAS_EXPECTED:
            tl.device_assert(
                acc == EXPECTED_TOTAL,
                "sum(group_sizes) does not match packed row count",
            )

    @triton.jit
    def _decode_e8m0_to_f32(scale_u32):
        """Bit-exact OCP MX E8M0 decode: 0x00 -> 2^-127, 0xFF -> quiet NaN, else 2^(u8-127)."""
        is_special = (scale_u32 == 0) | (scale_u32 == 255)
        scale_bits = (scale_u32 << 23) | tl.where(is_special, 0x00400000, 0).to(tl.uint32)
        return scale_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _compute_e8m0_rceil_stats(x_f32, axis: tl.constexpr):
        """Compute exact B300 RCEIL UE8M0 scales along ``axis`` (non-laundering NaN/Inf)."""
        bits = x_f32.to(tl.uint32, bitcast=True)
        is_nonfinite = (bits & 0x7F800000) == 0x7F800000
        has_nonfinite = tl.max(is_nonfinite.to(tl.int32), axis=axis) != 0

        abs_x = tl.where(is_nonfinite, 0.0, tl.abs(x_f32))
        max_abs = tl.max(abs_x, axis=axis)
        is_zero = max_abs == 0.0

        scaled = tl.div_rn(max_abs, 448.0)
        s_bits = scaled.to(tl.int32, bitcast=True)
        exp_biased = (s_bits >> 23) & 0xFF
        has_frac = ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
        scale_biased = exp_biased + has_frac
        pos_finite = (~has_nonfinite) & (~is_zero)
        scale_biased = tl.where(pos_finite & (scale_biased < 1), 1, scale_biased)
        scale_biased = tl.minimum(scale_biased, 255)
        scale_biased = tl.where(is_zero & (~has_nonfinite), 0, scale_biased)
        scale_u8_i32 = tl.where(has_nonfinite, 255, scale_biased)

        scale_q_bits = tl.where(scale_u8_i32 == 0, 0x00800000, scale_u8_i32 << 23).to(tl.uint32)
        scale_q_f32 = scale_q_bits.to(tl.float32, bitcast=True)
        scale_deq_f32 = _decode_e8m0_to_f32(scale_u8_i32.to(tl.uint32))
        return scale_u8_i32, scale_q_f32, scale_deq_f32, is_nonfinite

    @triton.jit
    def _tanh_approx(z):
        return tl.inline_asm_elementwise(
            asm="tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[z],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    # -------------------------------------------------------------------------
    # A. Dequantization kernels: packed 128x4 (q_e4m3fn, sf_ue8m0) -> out_dtype
    # -------------------------------------------------------------------------

    @triton.jit
    def _dequant_varlen_m_tiled_kernel(
        qx_ptr,
        sf_u8_ptr,
        cu_ptr,
        out_ptr,
        total_m,
        dim,
        sf_k,
        rk,
        num_experts,
        bsearch_steps,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < total_m
        rows_safe = tl.minimum(rows, total_m - 1)

        # Fixed-point binary search over cu_seqlens_m[0..num_experts] (zero host sync, M_e==0 safe)
        lo = tl.zeros([BLOCK_M], dtype=tl.int32)
        hi = tl.full([BLOCK_M], num_experts, dtype=tl.int32)
        for _ in range(bsearch_steps):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_ptr + mid).to(tl.int64)
            go_right = c_mid <= rows_safe
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)

        cu_start = tl.load(cu_ptr + lo).to(tl.int64)
        local_m = rows_safe - cu_start
        tile_offset = (cu_start >> 7) + lo.to(tl.int64)
        m_tile = tile_offset + (local_m >> 7)
        m_in_tile = local_m & 127
        m_sub4 = m_in_tile >> 5
        m_mod32 = m_in_tile & 31

        bk = pid_k * BLOCK_SF_K + tl.arange(0, BLOCK_SF_K).to(tl.int64)
        bk_mask = bk < sf_k
        k_tile = bk >> 2
        k_inner = bk & 3

        sf_off = (
            (m_tile[:, None] * rk + k_tile[None, :]) * 512
            + m_mod32[:, None] * 16
            + m_sub4[:, None] * 4
            + k_inner[None, :]
        )
        sf_mask = row_mask[:, None] & bk_mask[None, :]
        scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=sf_mask, other=0).to(tl.uint32)
        scale_f32 = _decode_e8m0_to_f32(scale_u32)  # [BLOCK_M, BLOCK_SF_K]

        cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
        col_mask = cols < dim
        elem_mask = row_mask[:, None] & col_mask[None, :]
        elem_off = rows[:, None] * dim + cols[None, :]

        q_f32 = tl.load(qx_ptr + elem_off, mask=elem_mask, other=0.0).to(tl.float32)
        q_blk = tl.reshape(q_f32, [BLOCK_M, BLOCK_SF_K, 32])
        val_blk = q_blk * scale_f32[:, :, None]
        val_2d = tl.reshape(val_blk, [BLOCK_M, BLOCK_SF_K * 32])
        tl.store(out_ptr + elem_off, val_2d.to(out_ptr.dtype.element_ty), mask=elem_mask)

    @triton.jit
    def _dequant_dense_3d_dimm1_kernel(
        wq_ptr,
        sf_u8_ptr,
        out_ptr,
        n_rows,
        k_cols,
        sf_k,
        rn,
        rk,
        stride_qb,
        stride_qn,
        stride_ob,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        row_mask = rows < n_rows
        n_tile = rows >> 7
        n_in_tile = rows & 127
        n_sub4 = n_in_tile >> 5
        n_mod32 = n_in_tile & 31

        bk = pid_k * BLOCK_SF_K + tl.arange(0, BLOCK_SF_K).to(tl.int64)
        bk_mask = bk < sf_k
        k_tile = bk >> 2
        k_inner = bk & 3

        sf_off = (
            ((b * rn + n_tile[:, None]) * rk + k_tile[None, :]) * 512
            + n_mod32[:, None] * 16
            + n_sub4[:, None] * 4
            + k_inner[None, :]
        )
        sf_mask = row_mask[:, None] & bk_mask[None, :]
        scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=sf_mask, other=0).to(tl.uint32)
        scale_f32 = _decode_e8m0_to_f32(scale_u32)

        cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
        col_mask = cols < k_cols
        elem_mask = row_mask[:, None] & col_mask[None, :]

        q_off = b * stride_qb + rows[:, None] * stride_qn + cols[None, :]
        o_off = b * stride_ob + rows[:, None] * stride_on + cols[None, :]

        q_f32 = tl.load(wq_ptr + q_off, mask=elem_mask, other=0.0).to(tl.float32)
        val_blk = tl.reshape(q_f32, [BLOCK_N, BLOCK_SF_K, 32]) * scale_f32[:, :, None]
        val_2d = tl.reshape(val_blk, [BLOCK_N, BLOCK_SF_K * 32])
        tl.store(out_ptr + o_off, val_2d.to(out_ptr.dtype.element_ty), mask=elem_mask)

    @triton.jit
    def _dequant_dense_3d_dimm2_kernel(
        wq_ptr,
        sf_u8_ptr,
        out_ptr,
        k_rows,
        n_cols,
        rn,
        r_sfk,
        stride_qb,
        stride_qk,
        stride_ob,
        stride_ok,
        BLOCK_N: tl.constexpr,
    ):
        """Dequantize 3D (E, K, N) quantized along dim=-2 (K) with packed SF (E, rn, r_sfk, 32, 4, 4)."""
        bk = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        col_mask = cols < n_cols

        n_tile = cols >> 7
        n_in_tile = cols & 127
        n_sub4 = n_in_tile >> 5
        n_mod32 = n_in_tile & 31
        k_tile = bk >> 2
        k_inner = bk & 3

        sf_off = (
            ((b * rn + n_tile) * r_sfk + k_tile) * 512
            + n_mod32 * 16
            + n_sub4 * 4
            + k_inner
        )
        scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=col_mask, other=0).to(tl.uint32)
        scale_f32 = _decode_e8m0_to_f32(scale_u32)  # [BLOCK_N]

        rows = bk * 32 + tl.arange(0, 32).to(tl.int64)
        row_mask = rows < k_rows
        elem_mask = row_mask[:, None] & col_mask[None, :]

        q_off = b * stride_qb + rows[:, None] * stride_qk + cols[None, :]
        o_off = b * stride_ob + rows[:, None] * stride_ok + cols[None, :]

        q_f32 = tl.load(wq_ptr + q_off, mask=elem_mask, other=0.0).to(tl.float32)
        val_f32 = q_f32 * scale_f32[None, :]
        tl.store(out_ptr + o_off, val_f32.to(out_ptr.dtype.element_ty), mask=elem_mask)

    @triton.jit
    def _dequant_weight_32x32_kernel(
        wq_ptr,
        sc_u8_ptr,
        out_ptr,
        nk_tiles,
        stride_qb,
        stride_qm,
        stride_sb,
        stride_sm,
        stride_ob,
        stride_om,
    ):
        """Direct dequantization from (qdata [E,M,K], tile_scales [E,M//32,K//32]) -> out_dtype."""
        tile_id = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        bm = tile_id // nk_tiles
        bk = tile_id % nk_tiles

        scale_u32 = tl.load(sc_u8_ptr + b * stride_sb + bm * stride_sm + bk).to(tl.uint32)
        scale_f32 = _decode_e8m0_to_f32(scale_u32)

        rows = bm * 32 + tl.arange(0, 32).to(tl.int64)[:, None]
        cols = bk * 32 + tl.arange(0, 32).to(tl.int64)[None, :]
        q_off = b * stride_qb + rows * stride_qm + cols
        o_off = b * stride_ob + rows * stride_om + cols

        q_f32 = tl.load(wq_ptr + q_off).to(tl.float32)
        val_f32 = q_f32 * scale_f32
        tl.store(out_ptr + o_off, val_f32.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _dequant_varlen_k_to_row_kernel(
        q_row_ptr,
        sf_u8_ptr,
        cu_ptr,
        out_row_ptr,
        total_k,
        mn,
        total_tiles,
        num_experts,
        bsearch_steps,
        BLOCK_K: tl.constexpr,
        BLOCK_MN: tl.constexpr,
    ):
        """Dequantize varlen_k (q_row [total_K, MN], sf [1, rm, T, 32, 4, 4]) -> out_row [total_K, MN]."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_mn = tl.program_id(1).to(tl.int64)

        ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = ks < total_k
        ks_safe = tl.minimum(ks, total_k - 1)

        lo = tl.zeros([BLOCK_K], dtype=tl.int32)
        hi = tl.full([BLOCK_K], num_experts, dtype=tl.int32)
        for _ in range(bsearch_steps):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_ptr + mid).to(tl.int64)
            go_right = c_mid <= ks_safe
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)

        cu_start = tl.load(cu_ptr + lo).to(tl.int64)
        local_k = ks_safe - cu_start
        tile_offset = (cu_start >> 7) + lo.to(tl.int64)
        k_tile = tile_offset + (local_k >> 7)
        k_inner = (local_k >> 5) & 3

        mns = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN).to(tl.int64)
        mn_mask = mns < mn
        m_tile = mns >> 7
        m_in_tile = mns & 127
        m_sub4 = m_in_tile >> 5
        m_mod32 = m_in_tile & 31

        sf_off = (
            (m_tile[None, :] * total_tiles + k_tile[:, None]) * 512
            + m_mod32[None, :] * 16
            + m_sub4[None, :] * 4
            + k_inner[:, None]
        )
        elem_mask = k_mask[:, None] & mn_mask[None, :]
        scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=elem_mask, other=0).to(tl.uint32)
        scale_f32 = _decode_e8m0_to_f32(scale_u32)

        off = ks[:, None] * mn + mns[None, :]
        q_f32 = tl.load(q_row_ptr + off, mask=elem_mask, other=0.0).to(tl.float32)
        val_f32 = q_f32 * scale_f32
        tl.store(out_row_ptr + off, val_f32.to(out_row_ptr.dtype.element_ty), mask=elem_mask)

    # -------------------------------------------------------------------------
    # B. Fused single-pass quant_dequant kernels: HP -> exact MXFP8-quantized BF16
    # -------------------------------------------------------------------------

    @triton.jit
    def _quant_dequant_1x32_row_bf16_kernel(
        x_ptr,
        out_ptr,
        total_m,
        k_cols,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < total_m
        cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
        col_mask = cols < k_cols
        mask = row_mask[:, None] & col_mask[None, :]
        offs = rows[:, None] * k_cols + cols[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x_blk = tl.reshape(x, [BLOCK_M, BLOCK_SF_K, 32])
        _, scale_q, scale_deq, _ = _compute_e8m0_rceil_stats(x_blk, axis=2)

        y = tl.div_rn(x_blk, scale_q[:, :, None])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_f32 = y.to(tl.float8e4nv).to(tl.float32)
        out_blk = q_f32 * scale_deq[:, :, None]
        out_2d = tl.reshape(out_blk, [BLOCK_M, BLOCK_SF_K * 32])
        tl.store(out_ptr + offs, out_2d.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _quant_dequant_1x32_col_bf16_kernel(
        x_ptr,
        out_ptr,
        m_rows,
        n_cols,
        n_tiles,
        stride_xb,
        stride_xm,
        stride_ob,
        stride_om,
        BLOCK_N: tl.constexpr,
    ):
        """Single-pass 1x32 col-wise (along dim=-2) quant_dequant -> BF16 (handles arbitrary M % 32 != 0)."""
        pid = tl.program_id(0).to(tl.int64)
        pid_n = pid % n_tiles
        bm = pid // n_tiles
        b = tl.program_id(1).to(tl.int64)

        rows = bm * 32 + tl.arange(0, 32).to(tl.int64)
        row_mask = rows < m_rows
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

        x_off = b * stride_xb + rows[:, None] * stride_xm + cols[None, :]
        o_off = b * stride_ob + rows[:, None] * stride_om + cols[None, :]

        x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        _, scale_q, scale_deq, _ = _compute_e8m0_rceil_stats(x, axis=0)

        y = tl.div_rn(x, scale_q[None, :])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_f32 = y.to(tl.float8e4nv).to(tl.float32)
        out_f32 = q_f32 * scale_deq[None, :]
        tl.store(out_ptr + o_off, out_f32.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _quant_dequant_32x32_bf16_kernel(
        w_ptr,
        out_ptr,
        nk_tiles,
        stride_wb,
        stride_wm,
        stride_ob,
        stride_om,
    ):
        """Single-pass 2D 32x32 tile-constant RCEIL quant_dequant -> BF16."""
        tile_id = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        bm = tile_id // nk_tiles
        bk = tile_id % nk_tiles

        rows = bm * 32 + tl.arange(0, 32).to(tl.int64)[:, None]
        cols = bk * 32 + tl.arange(0, 32).to(tl.int64)[None, :]
        w_off = b * stride_wb + rows * stride_wm + cols
        o_off = b * stride_ob + rows * stride_om + cols

        x = tl.load(w_ptr + w_off).to(tl.float32)
        x_flat = tl.reshape(x, [1024])
        _, scale_q, scale_deq, _ = _compute_e8m0_rceil_stats(x_flat, axis=0)

        y = tl.div_rn(x, scale_q)
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_f32 = y.to(tl.float8e4nv).to(tl.float32)
        out_f32 = q_f32 * scale_deq
        tl.store(out_ptr + o_off, out_f32.to(tl.bfloat16))

    @triton.jit
    def _quant_dequant_varlen_k_bf16_kernel(
        x_ptr,
        out_ptr,
        cu_ptr,
        cu_blks_ptr,
        mn,
        n_tiles,
        num_experts,
        bsearch_steps,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-sync per-expert isolated 1x32 col-wise quant_dequant along cu_seqlens_k -> BF16 [total_K, MN]."""
        pid = tl.program_id(0).to(tl.int64)
        pid_n = pid % n_tiles
        pid_blk = (pid // n_tiles).to(tl.int32)

        total_blks = tl.load(cu_blks_ptr + num_experts)
        if pid_blk >= total_blks:
            return

        # Binary search cu_blks[0..num_experts] for expert e owning pid_blk
        lo = tl.full((), 0, dtype=tl.int32)
        hi = lo + num_experts
        for _ in range(bsearch_steps):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_blks_ptr + mid)
            go_right = c_mid <= pid_blk
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)

        blk_base = tl.load(cu_blks_ptr + lo)
        local_blk = (pid_blk - blk_base).to(tl.int64)
        k_start = tl.load(cu_ptr + lo).to(tl.int64)
        k_end = tl.load(cu_ptr + lo + 1).to(tl.int64)

        rows = k_start + local_blk * 32 + tl.arange(0, 32).to(tl.int64)
        row_mask = rows < k_end
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        col_mask = cols < mn
        mask = row_mask[:, None] & col_mask[None, :]
        offs = rows[:, None] * mn + cols[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        _, scale_q, scale_deq, _ = _compute_e8m0_rceil_stats(x, axis=0)

        y = tl.div_rn(x, scale_q[None, :])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_f32 = y.to(tl.float8e4nv).to(tl.float32)
        out_f32 = q_f32 * scale_deq[None, :]
        tl.store(out_ptr + offs, out_f32.to(tl.bfloat16), mask=mask)

    # -------------------------------------------------------------------------
    # C. Fused Activation + quant_dequant kernels (MoE SwiGLU & tanh-GELU tanh-GELU)
    # -------------------------------------------------------------------------

    @triton.jit
    def _fused_swiglu_quant_dequant_bf16_kernel(
        g13_ptr,
        h_hat_ptr,
        total_m,
        he,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        """Interleaved g13 [M, 2*H_e] -> exact 1x32 MXFP8 quant_dequant SwiGLU h_hat [M, H_e] BF16."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < total_m
        cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
        col_mask = cols < he
        mask = row_mask[:, None] & col_mask[None, :]

        g_base = rows[:, None] * (2 * he) + cols[None, :] * 2
        gate = tl.load(g13_ptr + g_base, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(g13_ptr + g_base + 1, mask=mask, other=0.0).to(tl.float32)
        h_f32 = gate * tl.sigmoid(gate) * up

        h_blk = tl.reshape(h_f32, [BLOCK_M, BLOCK_SF_K, 32])
        _, scale_q, scale_deq, _ = _compute_e8m0_rceil_stats(h_blk, axis=2)

        y = tl.div_rn(h_blk, scale_q[:, :, None])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_f32 = y.to(tl.float8e4nv).to(tl.float32)
        out_2d = tl.reshape(q_f32 * scale_deq[:, :, None], [BLOCK_M, BLOCK_SF_K * 32])
        tl.store(h_hat_ptr + rows[:, None] * he + cols[None, :], out_2d.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _fused_swiglu_bwd_dual_varlen_k_bf16_kernel(
        g13_ptr,
        dh_ptr,
        cu_ptr,
        cu_blks_ptr,
        h_col_hat_ptr,
        dg13_col_hat_ptr,
        dg13_row_hat_ptr,
        he,
        num_experts,
        bsearch_steps,
        NEED_H_COL: tl.constexpr,
        NEED_DG13_COL: tl.constexpr,
        NEED_DG13_ROW: tl.constexpr,
    ):
        """Single-pass K5-dual exact FP32 SwiGLU bwd + triple-axis quant_dequant -> BF16.

        Matches B300's ``fused_swiglu_quant_mxfp8_varlen_m_bwd_dual`` semantics directly
        from FP32 registers (zero intermediate BF16 rounding before MXFP8 quantization)
        with zero cross-expert bleed along ``cu_seqlens_m``:
          - ``h_col_hat``: col-wise 1x32 along per-expert ``M_e`` (for ``w2`` wgrad)
          - ``dg13_col_hat``: col-wise 1x32 along per-expert ``M_e`` (for ``w13`` wgrad)
          - ``dg13_row_hat``: row-wise 1x32 along ``2*H_e`` (for ``w13`` dgrad)
        One CTA owns a 32-row x 32-pair (64 interleaved cols = 2 row blocks) slab.
        """
        pid_blk = tl.program_id(0).to(tl.int32)
        pid_h = tl.program_id(1).to(tl.int64)

        total_blks = tl.load(cu_blks_ptr + num_experts)
        if pid_blk >= total_blks:
            return

        lo = tl.full((), 0, dtype=tl.int32)
        hi = lo + num_experts
        for _ in range(bsearch_steps):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_blks_ptr + mid)
            go_right = c_mid <= pid_blk
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)

        blk_base = tl.load(cu_blks_ptr + lo)
        local_blk = (pid_blk - blk_base).to(tl.int64)
        k_start = tl.load(cu_ptr + lo).to(tl.int64)
        k_end = tl.load(cu_ptr + lo + 1).to(tl.int64)

        rows = k_start + local_blk * 32 + tl.arange(0, 32).to(tl.int64)
        row_mask = rows < k_end

        cols_h = pid_h * 32 + tl.arange(0, 32).to(tl.int64)
        col_h_mask = cols_h < he
        mask_h = row_mask[:, None] & col_h_mask[None, :]

        cols_g = pid_h * 64 + tl.arange(0, 64).to(tl.int64)
        col_g_mask = cols_g < (2 * he)
        mask_g = row_mask[:, None] & col_g_mask[None, :]

        g_off = rows[:, None] * (2 * he) + cols_g[None, :]
        h_off = rows[:, None] * he + cols_h[None, :]

        # Single coalesced 128B load of interleaved g13 [32, 64] -> split to gate/up [32, 32]
        g13_raw = tl.load(g13_ptr + g_off, mask=mask_g, other=0.0).to(tl.float32)
        gate, up = tl.split(tl.reshape(g13_raw, [32, 32, 2]))

        sig = tl.sigmoid(gate)
        silu = gate * sig
        if NEED_H_COL:
            h_f32 = silu * up
            _, sq_h, sdeq_h, _ = _compute_e8m0_rceil_stats(h_f32, axis=0)
            yh = tl.minimum(tl.maximum(tl.div_rn(h_f32, sq_h[None, :]), -448.0), 448.0)
            h_col_hat = yh.to(tl.float8e4nv).to(tl.float32) * sdeq_h[None, :]
            tl.store(h_col_hat_ptr + h_off, h_col_hat.to(tl.bfloat16), mask=mask_h)

        if NEED_DG13_COL or NEED_DG13_ROW:
            dh = tl.load(dh_ptr + h_off, mask=mask_h, other=0.0).to(tl.float32)
            d_up = dh * silu
            d_silu = sig * (1.0 + gate * (1.0 - sig))
            prod_du = dh * up
            d_gate_normal = prod_du * d_silu
            # Guard extreme finite inputs where dh * up spuriously overflows to +/-Inf
            # while dh * (up * d_silu) remains finite (e.g., large negative gate, large dh & up).
            prod_ovf = (prod_du.to(tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
            dh_fin = (dh.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
            up_fin = (up.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
            d_gate = tl.where(prod_ovf & dh_fin & up_fin, dh * (up * d_silu), d_gate_normal)

            if NEED_DG13_COL:
                _, sq_g, sdeq_g, _ = _compute_e8m0_rceil_stats(d_gate, axis=0)
                yg = tl.minimum(tl.maximum(tl.div_rn(d_gate, sq_g[None, :]), -448.0), 448.0)
                dg_col_hat = yg.to(tl.float8e4nv).to(tl.float32) * sdeq_g[None, :]

                _, sq_u, sdeq_u, _ = _compute_e8m0_rceil_stats(d_up, axis=0)
                yu = tl.minimum(tl.maximum(tl.div_rn(d_up, sq_u[None, :]), -448.0), 448.0)
                du_col_hat = yu.to(tl.float8e4nv).to(tl.float32) * sdeq_u[None, :]

                dg_col_2d = tl.reshape(tl.join(dg_col_hat, du_col_hat), [32, 64])
                tl.store(dg13_col_hat_ptr + g_off, dg_col_2d.to(tl.bfloat16), mask=mask_g)

            if NEED_DG13_ROW:
                dg_blk = tl.reshape(tl.join(d_gate, d_up), [32, 2, 32])
                _, sq_r, sdeq_r, _ = _compute_e8m0_rceil_stats(dg_blk, axis=2)
                yr = tl.minimum(tl.maximum(tl.div_rn(dg_blk, sq_r[:, :, None]), -448.0), 448.0)
                dg_row_2d = tl.reshape(yr.to(tl.float8e4nv).to(tl.float32) * sdeq_r[:, :, None], [32, 64])
                tl.store(dg13_row_hat_ptr + g_off, dg_row_2d.to(tl.bfloat16), mask=mask_g)

    @triton.jit
    def _fused_tanh_gelu_quant_dequant_bf16_kernel(
        pre_ptr,
        out_ptr,
        total_m,
        n_cols,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        """Single-pass tanh-GELU tanh-GELU + exact 1x32 RCEIL MXFP8 quant_dequant -> BF16."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < total_m
        cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]
        offs = rows[:, None] * n_cols + cols[None, :]

        x = tl.load(pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x_bits = x.to(tl.uint32, bitcast=True)
        is_fin = (x_bits & 0x7F800000) != 0x7F800000
        large = is_fin & (tl.abs(x) > 15.0)
        xs = tl.where(large, 0.0, x)
        z = 0.7978845608028654 * (xs + 0.044715 * xs * xs * xs)
        t = _tanh_approx(z)
        post_s = 0.5 * xs * (1.0 + t)
        post = tl.where(large, tl.where(x > 0.0, x, 0.0), post_s)

        p_blk = tl.reshape(post, [BLOCK_M, BLOCK_SF_K, 32])
        _, scale_q, scale_deq, _ = _compute_e8m0_rceil_stats(p_blk, axis=2)

        y = tl.div_rn(p_blk, scale_q[:, :, None])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_f32 = y.to(tl.float8e4nv).to(tl.float32)
        out_2d = tl.reshape(q_f32 * scale_deq[:, :, None], [BLOCK_M, BLOCK_SF_K * 32])
        tl.store(out_ptr + offs, out_2d.to(tl.bfloat16), mask=mask)

    # -------------------------------------------------------------------------
    # D. Zero-sync packed 128x4 quantizers for SM90 (packed API & wgmma hook)
    # -------------------------------------------------------------------------

    @triton.jit
    def _quant_varlen_m_packed_kernel(
        x_ptr,
        q_u8_ptr,
        sf_u8_ptr,
        cu_ptr,
        total_m,
        dim,
        sf_k,
        rk,
        num_experts,
        bsearch_steps,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < total_m
        rows_safe = tl.minimum(rows, total_m - 1)

        lo = tl.zeros([BLOCK_M], dtype=tl.int32)
        hi = tl.full([BLOCK_M], num_experts, dtype=tl.int32)
        for _ in range(bsearch_steps):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_ptr + mid).to(tl.int64)
            go_right = c_mid <= rows_safe
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)

        cu_start = tl.load(cu_ptr + lo).to(tl.int64)
        local_m = rows_safe - cu_start
        tile_offset = (cu_start >> 7) + lo.to(tl.int64)
        m_tile = tile_offset + (local_m >> 7)
        m_in_tile = local_m & 127
        m_sub4 = m_in_tile >> 5
        m_mod32 = m_in_tile & 31

        cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
        col_mask = cols < dim
        elem_mask = row_mask[:, None] & col_mask[None, :]
        elem_off = rows[:, None] * dim + cols[None, :]

        x = tl.load(x_ptr + elem_off, mask=elem_mask, other=0.0).to(tl.float32)
        x_blk = tl.reshape(x, [BLOCK_M, BLOCK_SF_K, 32])
        scale_u8_i32, scale_q, _, is_nonfinite = _compute_e8m0_rceil_stats(x_blk, axis=2)

        y = tl.div_rn(x_blk, scale_q[:, :, None])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_u8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        q_u8 = tl.where(is_nonfinite, 0x7F, q_u8).to(tl.uint8)
        tl.store(q_u8_ptr + elem_off, tl.reshape(q_u8, [BLOCK_M, BLOCK_SF_K * 32]), mask=elem_mask)

        bk = pid_k * BLOCK_SF_K + tl.arange(0, BLOCK_SF_K).to(tl.int64)
        bk_mask = bk < sf_k
        k_tile = bk >> 2
        k_inner = bk & 3
        sf_off = (
            (m_tile[:, None] * rk + k_tile[None, :]) * 512
            + m_mod32[:, None] * 16
            + m_sub4[:, None] * 4
            + k_inner[None, :]
        )
        sf_mask = row_mask[:, None] & bk_mask[None, :]
        tl.store(sf_u8_ptr + sf_off, scale_u8_i32.to(tl.uint8), mask=sf_mask)

    @triton.jit
    def _quant_varlen_k_packed_kernel(
        x_ptr,
        q_row_u8_ptr,
        sf_u8_ptr,
        cu_ptr,
        cu_blks_ptr,
        mn,
        total_tiles,
        num_experts,
        bsearch_steps,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-sync varlen_k per-expert col-wise quantizer -> q_row_u8 [total_K, MN] + sf [1, rm, T, 32, 4, 4]."""
        pid_blk = tl.program_id(0).to(tl.int32)
        pid_n = tl.program_id(1).to(tl.int64)

        total_blks = tl.load(cu_blks_ptr + num_experts)
        if pid_blk >= total_blks:
            return

        lo = tl.full((), 0, dtype=tl.int32)
        hi = lo + num_experts
        for _ in range(bsearch_steps):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_blks_ptr + mid)
            go_right = c_mid <= pid_blk
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)

        blk_base = tl.load(cu_blks_ptr + lo)
        local_blk = (pid_blk - blk_base).to(tl.int64)
        k_start = tl.load(cu_ptr + lo).to(tl.int64)
        k_end = tl.load(cu_ptr + lo + 1).to(tl.int64)

        rows = k_start + local_blk * 32 + tl.arange(0, 32).to(tl.int64)
        row_mask = rows < k_end
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        col_mask = cols < mn
        mask = row_mask[:, None] & col_mask[None, :]
        offs = rows[:, None] * mn + cols[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        scale_u8_i32, scale_q, _, is_nonfinite = _compute_e8m0_rceil_stats(x, axis=0)

        y = tl.div_rn(x, scale_q[None, :])
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_u8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        q_u8 = tl.where(is_nonfinite, 0x7F, q_u8).to(tl.uint8)
        tl.store(q_row_u8_ptr + offs, q_u8, mask=mask)

        tile_offset = (k_start >> 7) + lo.to(tl.int64)
        k_tile = tile_offset + (local_blk >> 2)
        k_inner = local_blk & 3
        m_tile = cols >> 7
        m_in_tile = cols & 127
        m_sub4 = m_in_tile >> 5
        m_mod32 = m_in_tile & 31
        sf_off = (
            (m_tile * total_tiles + k_tile) * 512
            + m_mod32 * 16
            + m_sub4 * 4
            + k_inner
        )
        tl.store(sf_u8_ptr + sf_off, scale_u8_i32.to(tl.uint8), mask=col_mask)

    @triton.jit
    def _quantize_32x32_packed_kernel(
        w_ptr,
        q_u8_ptr,
        sc_u8_ptr,
        stride_wb,
        stride_wm,
        stride_wk,
        stride_qb,
        stride_qm,
        stride_qk,
        stride_sb,
        stride_sm,
        stride_sk,
        nk_tiles,
    ):
        tile_id = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        bm = tile_id // nk_tiles
        bk = tile_id % nk_tiles

        offs_m = (bm * 32 + tl.arange(0, 32)[:, None]).to(tl.int64)
        offs_k = (bk * 32 + tl.arange(0, 32)[None, :]).to(tl.int64)
        x = tl.load(w_ptr + b * stride_wb + offs_m * stride_wm + offs_k * stride_wk).to(tl.float32)

        x_flat = tl.reshape(x, [1024])
        scale_u8_i32, scale_q, _, _ = _compute_e8m0_rceil_stats(x_flat, axis=0)
        bits = x.to(tl.uint32, bitcast=True)
        is_nonfinite = (bits & 0x7F800000) == 0x7F800000

        y = tl.div_rn(x, scale_q)
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        q_u8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        q_u8 = tl.where(is_nonfinite, 0x7F, q_u8).to(tl.uint8)

        tl.store(q_u8_ptr + b * stride_qb + offs_m * stride_qm + offs_k * stride_qk, q_u8)
        tl.store(sc_u8_ptr + b * stride_sb + bm * stride_sm + bk * stride_sk, scale_u8_i32.to(tl.uint8))

    @triton.jit
    def _zero_empty_groups_kernel(
        out_ptr,
        cu_ptr,
        slice_numel,
        BLOCK: tl.constexpr,
    ):
        e = tl.program_id(0)
        start = tl.load(cu_ptr + e)
        end = tl.load(cu_ptr + e + 1)
        if end > start:
            return
        base = e.to(tl.int64) * slice_numel.to(tl.int64)
        zeros = tl.zeros((BLOCK,), dtype=out_ptr.dtype.element_ty)
        offs = tl.arange(0, BLOCK)
        for off in range(0, slice_numel, BLOCK):
            idx = off + offs
            mask = idx < slice_numel
            tl.store(out_ptr + base + idx.to(tl.int64), zeros, mask=mask)

    @triton.jit
    def _tanh_gelu_fwd_bwd_bf16_kernel(
        PRE_PTR,
        DPOST_PTR,
        POST_PTR,
        DPRE_PTR,
        N_ELEM,
        BLOCK: tl.constexpr,
    ):
        """1-pass coalesced 1D Triton tanh-GELU recompute + backward."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEM
        x = tl.load(PRE_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        dp = tl.load(DPOST_PTR + offs, mask=mask, other=0.0).to(tl.float32)

        x_bits = x.to(tl.uint32, bitcast=True)
        is_fin = (x_bits & 0x7F800000) != 0x7F800000
        large = is_fin & (tl.abs(x) > 15.0)
        xs = tl.where(large, 0.0, x)
        xs2 = xs * xs
        z = 0.7978845608028654 * (xs + 0.044715 * xs * xs2)
        t = _tanh_approx(z)
        half_1pt = 0.5 * (1.0 + t)
        post_s = xs * half_1pt
        sech2 = 1.0 - t * t
        dz_dx = 0.7978845608028654 * (1.0 + 0.134145 * xs2)
        dgelu_s = half_1pt + 0.5 * xs * sech2 * dz_dx

        post = tl.where(large, tl.where(x > 0.0, x, 0.0), post_s)
        dgelu = tl.where(large, tl.where(x > 0.0, 1.0, 0.0), dgelu_s)
        dpre = dp * dgelu

        tl.store(POST_PTR + offs, post.to(tl.bfloat16), mask=mask)
        tl.store(DPRE_PTR + offs, dpre.to(tl.bfloat16), mask=mask)


# =============================================================================
# Python Launchers for Dequant, Quant-Dequant, and Zero-Sync Packed Quant
# =============================================================================


def dequant_varlen_m_bf16(
    qx: Tensor,
    sf_x: Tensor,
    cu_seqlens_m: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Zero-sync Triton dequantization of packed ``varlen_m`` MXFP8 ``(qx, sf_x)`` -> ``out_dtype``."""
    assert triton is not None
    qx_fp8 = _as_e4m3(qx)
    sf_e8 = _as_e8m0(sf_x)
    assert qx_fp8.ndim == 2
    total_m, dim = int(qx_fp8.shape[0]), int(qx_fp8.shape[1])
    assert dim % MXFP8_BLOCK_SIZE == 0
    if total_m == 0:
        return torch.empty((0, dim), dtype=out_dtype, device=qx_fp8.device)

    num_experts = int(cu_seqlens_m.numel()) - 1
    assert num_experts > 0
    sf_k = dim // MXFP8_BLOCK_SIZE
    rk = _ceil_div(sf_k, SF_TILE_K)

    qx_c = qx_fp8 if qx_fp8.is_contiguous() else qx_fp8.contiguous()
    sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
    assert sf_6d.ndim == 6 and tuple(sf_6d.shape[2:]) == (rk, 32, 4, 4), (
        f"Expected varlen_m SF shape (1, T, {rk}, 32, 4, 4), got {tuple(sf_e8.shape)}"
    )
    sf_u8 = (sf_6d if sf_6d.is_contiguous() else sf_6d.contiguous()).view(torch.uint8)
    cu_i32 = _cu_to_i32(cu_seqlens_m, qx_c.device)
    out = torch.empty((total_m, dim), dtype=out_dtype, device=qx_c.device)

    block_m = 8
    block_sf_k = 8
    grid = (_ceil_div(total_m, block_m), _ceil_div(sf_k, block_sf_k))
    with torch.cuda.device(qx_c.device):
        _dequant_varlen_m_tiled_kernel[grid](
            qx_c,
            sf_u8,
            cu_i32,
            out,
            total_m,
            dim,
            sf_k,
            rk,
            num_experts,
            _bsearch_steps(num_experts),
            BLOCK_M=block_m,
            BLOCK_SF_K=block_sf_k,
            num_warps=4,
        )
    return out


def dequant_weight_32x32_bf16(
    qdata: Tensor,
    tile_scales: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Direct Triton dequantization of ``MXFP8Weight32x32`` ``(qdata, tile_scales)`` -> ``out_dtype``."""
    assert triton is not None
    q_fp8 = _as_e4m3(qdata)
    sc_e8 = _as_e8m0(tile_scales)
    is_2d = q_fp8.ndim == 2
    q3 = (q_fp8.unsqueeze(0) if is_2d else q_fp8).contiguous()
    sc3 = (sc_e8.unsqueeze(0) if is_2d else sc_e8).contiguous().view(torch.uint8)
    e, m, k = int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2])
    assert m % MXFP8_BLOCK_SIZE == 0 and k % MXFP8_BLOCK_SIZE == 0
    out3 = torch.empty((e, m, k), dtype=out_dtype, device=q3.device)
    if e > 0 and m > 0 and k > 0:
        nm_tiles = m // MXFP8_BLOCK_SIZE
        nk_tiles = k // MXFP8_BLOCK_SIZE
        grid = (nm_tiles * nk_tiles, e)
        with torch.cuda.device(q3.device):
            _dequant_weight_32x32_kernel[grid](
                q3,
                sc3,
                out3,
                nk_tiles,
                q3.stride(0),
                q3.stride(1),
                sc3.stride(0),
                sc3.stride(1),
                out3.stride(0),
                out3.stride(1),
                num_warps=4,
            )
    return out3.squeeze(0) if is_2d else out3


def dequant_dense_3d_bf16(
    w_q: Tensor,
    w_sf: Tensor,
    *,
    quant_dim: int = -1,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Triton dequantization of packed 2D/3D MXFP8 tensor ``(w_q, w_sf)`` along ``quant_dim in (-1, -2)``."""
    assert triton is not None
    q_fp8 = _as_e4m3(w_q)
    sf_e8 = _as_e8m0(w_sf)
    assert q_fp8.ndim in (2, 3)
    norm_dim = quant_dim if quant_dim < 0 else quant_dim - q_fp8.ndim
    assert norm_dim in (-1, -2), f"quant_dim must normalize to -1 or -2, got {quant_dim}"

    is_2d = q_fp8.ndim == 2
    q3 = (q_fp8.unsqueeze(0) if is_2d else q_fp8).contiguous()
    e, d0, d1 = int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2])
    if e == 0 or d0 == 0 or d1 == 0:
        out_empty = torch.empty((e, d0, d1), dtype=out_dtype, device=q3.device)
        return out_empty.squeeze(0) if is_2d else out_empty

    if sf_e8.ndim in (2, 3):
        sf_e8 = pack_sf_128x4(sf_e8)
    sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
    sf_u8 = (sf_6d if sf_6d.is_contiguous() else sf_6d.contiguous()).view(torch.uint8)
    out3 = torch.empty((e, d0, d1), dtype=out_dtype, device=q3.device)

    if norm_dim == -1:
        assert d1 % MXFP8_BLOCK_SIZE == 0
        sf_k = d1 // MXFP8_BLOCK_SIZE
        rn = _ceil_div(d0, SF_TILE_M)
        rk = _ceil_div(sf_k, SF_TILE_K)
        assert tuple(sf_u8.shape) == (e, rn, rk, 32, 4, 4), (
            f"Expected packed SF shape {(e, rn, rk, 32, 4, 4)}, got {tuple(sf_u8.shape)}"
        )
        block_n = 8
        block_sf_k = 8
        grid = (_ceil_div(d0, block_n), _ceil_div(sf_k, block_sf_k), e)
        with torch.cuda.device(q3.device):
            _dequant_dense_3d_dimm1_kernel[grid](
                q3,
                sf_u8,
                out3,
                d0,
                d1,
                sf_k,
                rn,
                rk,
                q3.stride(0),
                q3.stride(1),
                out3.stride(0),
                out3.stride(1),
                BLOCK_N=block_n,
                BLOCK_SF_K=block_sf_k,
                num_warps=4,
            )
    else:
        assert d0 % MXFP8_BLOCK_SIZE == 0
        sf_k = d0 // MXFP8_BLOCK_SIZE
        rn = _ceil_div(d1, SF_TILE_M)
        r_sfk = _ceil_div(sf_k, SF_TILE_K)
        assert tuple(sf_u8.shape) == (e, rn, r_sfk, 32, 4, 4), (
            f"Expected packed dim=-2 SF shape {(e, rn, r_sfk, 32, 4, 4)}, got {tuple(sf_u8.shape)}"
        )
        block_n = 64
        grid = (sf_k, _ceil_div(d1, block_n), e)
        with torch.cuda.device(q3.device):
            _dequant_dense_3d_dimm2_kernel[grid](
                q3,
                sf_u8,
                out3,
                d0,
                d1,
                rn,
                r_sfk,
                q3.stride(0),
                q3.stride(1),
                out3.stride(0),
                out3.stride(1),
                BLOCK_N=block_n,
                num_warps=4,
            )
    return out3.squeeze(0) if is_2d else out3


def dequant_varlen_k_bf16(
    q_mn_k: Tensor,
    sf_mn_k: Tensor,
    cu_seqlens_k: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Zero-sync Triton dequantization of ``varlen_k`` ``(MN, total_K)`` -> row-major ``(total_K, MN)``."""
    assert triton is not None
    q_fp8 = _as_e4m3(q_mn_k)
    sf_e8 = _as_e8m0(sf_mn_k)
    assert q_fp8.ndim == 2
    mn, total_k = int(q_fp8.shape[0]), int(q_fp8.shape[1])
    if total_k == 0 or mn == 0:
        return torch.empty((total_k, mn), dtype=out_dtype, device=q_fp8.device)

    num_experts = int(cu_seqlens_k.numel()) - 1
    assert num_experts > 0
    # q_mn_k is typically MN-major stride (1, MN), so q_mn_k.t() is contiguous (total_K, MN).
    q_row = q_fp8.t()
    if not q_row.is_contiguous():
        q_row = q_row.contiguous()

    sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
    sf_u8 = (sf_6d if sf_6d.is_contiguous() else sf_6d.contiguous()).view(torch.uint8)
    rm = _ceil_div(mn, SF_TILE_M)
    total_tiles = int(sf_u8.shape[2])
    assert sf_u8.ndim == 6 and sf_u8.shape[1] == rm and tuple(sf_u8.shape[3:]) == (32, 4, 4), (
        f"Expected varlen_k SF shape (1, {rm}, T, 32, 4, 4), got {tuple(sf_e8.shape)}"
    )
    cu_i32 = _cu_to_i32(cu_seqlens_k, q_row.device)
    out_row = torch.empty((total_k, mn), dtype=out_dtype, device=q_row.device)

    block_k = 8
    block_mn = 64
    grid = (_ceil_div(total_k, block_k), _ceil_div(mn, block_mn))
    with torch.cuda.device(q_row.device):
        _dequant_varlen_k_to_row_kernel[grid](
            q_row,
            sf_u8,
            cu_i32,
            out_row,
            total_k,
            mn,
            total_tiles,
            num_experts,
            _bsearch_steps(num_experts),
            BLOCK_K=block_k,
            BLOCK_MN=block_mn,
            num_warps=4,
        )
    return out_row


def quant_dequant_1x32_row_bf16(x: Tensor) -> Tensor:
    """Single-pass Triton exact B300 1x32 RCEIL MXFP8 quant+dequant along ``dim=-1`` -> BF16."""
    assert triton is not None
    assert x.shape[-1] % MXFP8_BLOCK_SIZE == 0, f"Last dim {x.shape[-1]} must be divisible by 32"
    x_c = _to_contiguous_resolved(x)
    orig_shape = x_c.shape
    k = int(orig_shape[-1])
    m = int(x_c.numel() // max(k, 1))
    if m == 0 or k == 0:
        return torch.empty(orig_shape, dtype=torch.bfloat16, device=x_c.device)
    x_2d = x_c.view(m, k)
    out_2d = torch.empty((m, k), dtype=torch.bfloat16, device=x_c.device)
    sf_k = k // MXFP8_BLOCK_SIZE
    block_m = 16
    block_sf_k = 8
    grid = (_ceil_div(m, block_m), _ceil_div(sf_k, block_sf_k))
    with torch.cuda.device(x_c.device):
        _quant_dequant_1x32_row_bf16_kernel[grid](
            x_2d,
            out_2d,
            m,
            k,
            BLOCK_M=block_m,
            BLOCK_SF_K=block_sf_k,
            num_warps=4,
        )
    return out_2d.view(orig_shape)


def quant_dequant_1x32_col_bf16(x: Tensor) -> Tensor:
    """Single-pass Triton exact B300 1x32 RCEIL MXFP8 quant+dequant along ``dim=-2`` -> BF16."""
    assert triton is not None
    assert x.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(x.shape)}"
    x_c = _to_contiguous_resolved(x)
    is_2d = x_c.ndim == 2
    x3 = x_c.unsqueeze(0) if is_2d else x_c
    e, m, n = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    out3 = torch.empty((e, m, n), dtype=torch.bfloat16, device=x3.device)
    if e > 0 and m > 0 and n > 0:
        nm_blks = _ceil_div(m, MXFP8_BLOCK_SIZE)
        block_n = 64
        n_tiles = _ceil_div(n, block_n)
        grid = (nm_blks * n_tiles, e)
        with torch.cuda.device(x3.device):
            _quant_dequant_1x32_col_bf16_kernel[grid](
                x3,
                out3,
                m,
                n,
                n_tiles,
                x3.stride(0),
                x3.stride(1),
                out3.stride(0),
                out3.stride(1),
                BLOCK_N=block_n,
                num_warps=2,
            )
    return out3.squeeze(0) if is_2d else out3


def quant_dequant_32x32_bf16(w: Tensor) -> Tensor:
    """Single-pass Triton exact B300 32x32 tile-constant RCEIL MXFP8 quant+dequant -> BF16."""
    assert triton is not None
    assert w.ndim in (2, 3), f"Expected 2D or 3D weight tensor, got shape {tuple(w.shape)}"
    m, k = int(w.shape[-2]), int(w.shape[-1])
    assert m % MXFP8_BLOCK_SIZE == 0 and k % MXFP8_BLOCK_SIZE == 0, (
        f"Both matrix dims ({m}, {k}) must be divisible by 32"
    )
    w_c = _to_contiguous_resolved(w)
    is_2d = w_c.ndim == 2
    w3 = w_c.unsqueeze(0) if is_2d else w_c
    e = int(w3.shape[0])
    out3 = torch.empty((e, m, k), dtype=torch.bfloat16, device=w3.device)
    if e > 0 and m > 0 and k > 0:
        nm_tiles = m // MXFP8_BLOCK_SIZE
        nk_tiles = k // MXFP8_BLOCK_SIZE
        grid = (nm_tiles * nk_tiles, e)
        with torch.cuda.device(w3.device):
            _quant_dequant_32x32_bf16_kernel[grid](
                w3,
                out3,
                nk_tiles,
                w3.stride(0),
                w3.stride(1),
                out3.stride(0),
                out3.stride(1),
                num_warps=4,
            )
    return out3.squeeze(0) if is_2d else out3


def quant_dequant_varlen_k_bf16(x_rows: Tensor, cu_seqlens_k: Tensor) -> Tensor:
    """Zero-sync per-expert isolated 1x32 col-wise quant+dequant along ``cu_seqlens_k`` -> BF16 ``(total_K, MN)``."""
    assert triton is not None
    assert x_rows.ndim == 2
    x_c = _to_contiguous_resolved(x_rows)
    total_k, mn = int(x_c.shape[0]), int(x_c.shape[1])
    num_experts = int(cu_seqlens_k.numel()) - 1
    if total_k == 0 or mn == 0 or num_experts <= 0:
        return torch.empty((total_k, mn), dtype=torch.bfloat16, device=x_c.device)
    if num_experts == 1:
        return quant_dequant_1x32_col_bf16(x_c)

    cu_i32 = _cu_to_i32(cu_seqlens_k, x_c.device)
    k_lens = cu_i32[1:] - cu_i32[:-1]
    blk_counts = (k_lens + (MXFP8_BLOCK_SIZE - 1)) >> 5
    cu_blks = F.pad(blk_counts.cumsum(0, dtype=torch.int32), (1, 0))
    max_blks = (total_k // MXFP8_BLOCK_SIZE) + num_experts

    out = torch.empty((total_k, mn), dtype=torch.bfloat16, device=x_c.device)
    block_n = 64
    n_tiles = _ceil_div(mn, block_n)
    grid = (max_blks * n_tiles,)
    with torch.cuda.device(x_c.device):
        _quant_dequant_varlen_k_bf16_kernel[grid](
            x_c,
            out,
            cu_i32,
            cu_blks,
            mn,
            n_tiles,
            num_experts,
            _bsearch_steps(num_experts),
            BLOCK_N=block_n,
            num_warps=2,
        )
    return out


def fused_swiglu_quant_dequant_1x32_bf16(g13: Tensor) -> Tensor:
    """Single-pass Triton SwiGLU + 1x32 RCEIL MXFP8 quant_dequant -> BF16 ``(R, H_e)``."""
    assert triton is not None
    assert g13.ndim == 2 and g13.shape[1] % 2 == 0
    g13_c = _to_contiguous_resolved(g13)
    rows, two_he = int(g13_c.shape[0]), int(g13_c.shape[1])
    he = two_he // 2
    assert he % MXFP8_BLOCK_SIZE == 0
    out = torch.empty((rows, he), dtype=torch.bfloat16, device=g13_c.device)
    if rows == 0 or he == 0:
        return out
    sf_k = he // MXFP8_BLOCK_SIZE
    block_m = 8
    block_sf_k = 8
    grid = (_ceil_div(rows, block_m), _ceil_div(sf_k, block_sf_k))
    with torch.cuda.device(g13_c.device):
        _fused_swiglu_quant_dequant_bf16_kernel[grid](
            g13_c,
            out,
            rows,
            he,
            BLOCK_M=block_m,
            BLOCK_SF_K=block_sf_k,
            num_warps=4,
        )
    return out


def fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
    g13: Tensor,
    dh: Optional[Tensor],
    cu_seqlens_m: Tensor,
    *,
    need_h_col: bool = True,
    need_dg13_col: bool = True,
    need_dg13_row: bool = True,
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    """Single-pass K5-dual exact FP32 SwiGLU bwd emitting ``(h_col_hat, dg13_col_hat, dg13_row_hat)`` BF16."""
    assert triton is not None
    g13_c = _to_contiguous_resolved(g13)
    rows, two_he = int(g13_c.shape[0]), int(g13_c.shape[1])
    assert g13_c.ndim == 2 and two_he % 2 == 0
    he = two_he // 2
    assert he % MXFP8_BLOCK_SIZE == 0
    need_dh = bool(need_dg13_col or need_dg13_row)
    if need_dh:
        assert dh is not None, "dh is required when need_dg13_col or need_dg13_row is True"
        dh_c = _to_contiguous_resolved(dh)
        assert tuple(dh_c.shape) == (rows, he), f"Expected dh shape {(rows, he)}, got {tuple(dh_c.shape)}"
    else:
        dh_c = g13_c
    num_experts = int(cu_seqlens_m.numel()) - 1

    h_col = torch.empty((rows, he), dtype=torch.bfloat16, device=g13_c.device) if need_h_col else None
    dg13_col = torch.empty((rows, two_he), dtype=torch.bfloat16, device=g13_c.device) if need_dg13_col else None
    dg13_row = torch.empty((rows, two_he), dtype=torch.bfloat16, device=g13_c.device) if need_dg13_row else None
    if rows == 0 or he == 0 or num_experts <= 0 or not (need_h_col or need_dg13_col or need_dg13_row):
        return h_col, dg13_col, dg13_row

    cu_i32 = _cu_to_i32(cu_seqlens_m, g13_c.device)
    k_lens = cu_i32[1:] - cu_i32[:-1]
    blk_counts = (k_lens + (MXFP8_BLOCK_SIZE - 1)) >> 5
    cu_blks = F.pad(blk_counts.cumsum(0, dtype=torch.int32), (1, 0))
    max_blks = (rows // MXFP8_BLOCK_SIZE) + num_experts

    dummy = h_col if h_col is not None else (dg13_col if dg13_col is not None else dg13_row)
    assert dummy is not None
    grid = (max_blks, _ceil_div(he, 32))
    with torch.cuda.device(g13_c.device):
        _fused_swiglu_bwd_dual_varlen_k_bf16_kernel[grid](
            g13_c,
            dh_c,
            cu_i32,
            cu_blks,
            h_col if h_col is not None else dummy,
            dg13_col if dg13_col is not None else dummy,
            dg13_row if dg13_row is not None else dummy,
            he,
            num_experts,
            _bsearch_steps(num_experts),
            NEED_H_COL=bool(need_h_col),
            NEED_DG13_COL=bool(need_dg13_col),
            NEED_DG13_ROW=bool(need_dg13_row),
            num_warps=4,
        )
    return h_col, dg13_col, dg13_row


def fused_tanh_gelu_quant_dequant_1x32_bf16(preact: Tensor) -> Tensor:
    """Single-pass Triton tanh-GELU + exact 1x32 RCEIL MXFP8 quant_dequant -> BF16."""
    assert triton is not None
    pre_c = _to_contiguous_resolved(preact)
    rows, cols = int(pre_c.shape[0]), int(pre_c.shape[1])
    assert cols % MXFP8_BLOCK_SIZE == 0
    out = torch.empty((rows, cols), dtype=torch.bfloat16, device=pre_c.device)
    if rows == 0 or cols == 0:
        return out
    sf_k = cols // MXFP8_BLOCK_SIZE
    block_m = 8
    block_sf_k = 8
    grid = (_ceil_div(rows, block_m), _ceil_div(sf_k, block_sf_k))
    with torch.cuda.device(pre_c.device):
        _fused_tanh_gelu_quant_dequant_bf16_kernel[grid](
            pre_c,
            out,
            rows,
            cols,
            BLOCK_M=block_m,
            BLOCK_SF_K=block_sf_k,
            num_warps=4,
        )
    return out


def quantize_varlen_m_packed_sm90(
    x: Tensor,
    cu_seqlens_m: Tensor,
    *,
    sf_pad_byte: int = 0,
    out: Optional[Tuple[Tensor, Tensor]] = None,
) -> Tuple[Tensor, Tensor]:
    """Zero-sync Triton ``varlen_m`` 1x32 RCEIL MXFP8 quantizer emitting ``(q_e4m3, sf_128x4)``."""
    assert triton is not None
    x_c = _to_contiguous_resolved(x)
    rows, dim = int(x_c.shape[0]), int(x_c.shape[1])
    assert dim % MXFP8_BLOCK_SIZE == 0
    num_experts = int(cu_seqlens_m.numel()) - 1
    assert num_experts >= 0
    assert num_experts > 0 or rows == 0, f"Cannot quantize {rows} rows with 0 experts"
    total_tiles = _varlen_total_tiles_no_sync(rows, num_experts)
    sf_k = dim // MXFP8_BLOCK_SIZE
    rk = _ceil_div(sf_k, SF_TILE_K)
    sf_shape = (1, total_tiles, rk, 32, 4, 4)

    if out is not None:
        q_out = _as_e4m3(out[0])
        sf_out = _as_e8m0(out[1])
        assert tuple(q_out.shape) == (rows, dim) and tuple(sf_out.shape) == sf_shape
        q_u8 = q_out.view(torch.uint8) if q_out.is_contiguous() else torch.empty((rows, dim), dtype=torch.uint8, device=x_c.device)
        sf_u8 = sf_out.view(torch.uint8) if sf_out.is_contiguous() else torch.empty(sf_shape, dtype=torch.uint8, device=x_c.device)
        sf_u8.fill_(int(sf_pad_byte) & 0xFF)
    else:
        q_u8 = torch.empty((rows, dim), dtype=torch.uint8, device=x_c.device)
        sf_u8 = torch.full(sf_shape, int(sf_pad_byte) & 0xFF, dtype=torch.uint8, device=x_c.device)

    if rows > 0 and dim > 0 and num_experts > 0:
        cu_i32 = _cu_to_i32(cu_seqlens_m, x_c.device)
        block_m = 8
        block_sf_k = 8
        grid = (_ceil_div(rows, block_m), _ceil_div(sf_k, block_sf_k))
        with torch.cuda.device(x_c.device):
            _quant_varlen_m_packed_kernel[grid](
                x_c,
                q_u8,
                sf_u8,
                cu_i32,
                rows,
                dim,
                sf_k,
                rk,
                num_experts,
                _bsearch_steps(num_experts),
                BLOCK_M=block_m,
                BLOCK_SF_K=block_sf_k,
                num_warps=4,
            )

    if out is not None:
        q_out = _as_e4m3(out[0])
        sf_out = _as_e8m0(out[1])
        if q_u8.data_ptr() != q_out.data_ptr():
            q_out.view(torch.uint8).copy_(q_u8)
        if sf_u8.data_ptr() != sf_out.data_ptr():
            sf_out.view(torch.uint8).copy_(sf_u8)
        return q_out, sf_out
    return q_u8.view(torch.float8_e4m3fn), sf_u8.view(torch.float8_e8m0fnu)


def quantize_varlen_k_packed_sm90(
    x_rows: Tensor,
    cu_seqlens_k: Tensor,
    *,
    sf_pad_byte: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Zero-sync Triton ``varlen_k`` per-expert col-wise quantizer -> ``(q_mn_k [MN, total_K] stride=(1,MN), sf_128x4)``."""
    assert triton is not None
    x_c = _to_contiguous_resolved(x_rows)
    total_k, mn = int(x_c.shape[0]), int(x_c.shape[1])
    num_experts = int(cu_seqlens_k.numel()) - 1
    assert num_experts >= 0
    assert num_experts > 0 or total_k == 0, f"Cannot quantize {total_k} rows with 0 experts"
    total_tiles = _varlen_total_tiles_no_sync(total_k, num_experts)
    rm = _ceil_div(mn, SF_TILE_M)
    sf_shape = (1, rm, total_tiles, 32, 4, 4)

    q_row_u8 = torch.empty((total_k, mn), dtype=torch.uint8, device=x_c.device)
    sf_u8 = torch.full(sf_shape, int(sf_pad_byte) & 0xFF, dtype=torch.uint8, device=x_c.device)

    if total_k > 0 and mn > 0 and num_experts > 0:
        cu_i32 = _cu_to_i32(cu_seqlens_k, x_c.device)
        k_lens = cu_i32[1:] - cu_i32[:-1]
        blk_counts = (k_lens + (MXFP8_BLOCK_SIZE - 1)) >> 5
        cu_blks = F.pad(blk_counts.cumsum(0, dtype=torch.int32), (1, 0))
        max_blks = (total_k // MXFP8_BLOCK_SIZE) + num_experts

        block_n = 64
        grid = (max_blks, _ceil_div(mn, block_n))
        with torch.cuda.device(x_c.device):
            _quant_varlen_k_packed_kernel[grid](
                x_c,
                q_row_u8,
                sf_u8,
                cu_i32,
                cu_blks,
                mn,
                total_tiles,
                num_experts,
                _bsearch_steps(num_experts),
                BLOCK_N=block_n,
                num_warps=4,
            )

    q_mn_k = q_row_u8.view(torch.float8_e4m3fn).t()  # (MN, total_K) with exact MN-major stride (1, MN)
    return q_mn_k, sf_u8.view(torch.float8_e8m0fnu)


def quantize_mxfp8_weight_32x32(w: Tensor, *, sf_pad_byte: int = 0) -> MXFP8Weight32x32:
    """Quantize a 2D or 3D weight tensor to exact B300 2D ``32x32`` tile-constant ``MXFP8Weight32x32``."""
    assert w.ndim in (2, 3), f"Expected 2D or 3D weight tensor, got shape {tuple(w.shape)}"
    m, k = int(w.shape[-2]), int(w.shape[-1])
    assert m % MXFP8_BLOCK_SIZE == 0 and k % MXFP8_BLOCK_SIZE == 0, (
        f"Both matrix dims ({m}, {k}) must be divisible by {MXFP8_BLOCK_SIZE}"
    )
    w_res = _to_contiguous_resolved(w)
    if triton is not None and w_res.is_cuda:
        is_2d = w_res.ndim == 2
        w3 = w_res.unsqueeze(0) if is_2d else w_res
        e = int(w3.shape[0])
        nm_tiles = m // MXFP8_BLOCK_SIZE
        nk_tiles = k // MXFP8_BLOCK_SIZE
        q_u8 = torch.empty((e, m, k), dtype=torch.uint8, device=w3.device)
        sc_u8 = torch.empty((e, nm_tiles, nk_tiles), dtype=torch.uint8, device=w3.device)
        if e > 0 and m > 0 and k > 0:
            grid = (nm_tiles * nk_tiles, e)
            with torch.cuda.device(w3.device):
                _quantize_32x32_packed_kernel[grid](
                    w3,
                    q_u8,
                    sc_u8,
                    w3.stride(0),
                    w3.stride(1),
                    w3.stride(2),
                    q_u8.stride(0),
                    q_u8.stride(1),
                    q_u8.stride(2),
                    sc_u8.stride(0),
                    sc_u8.stride(1),
                    sc_u8.stride(2),
                    nk_tiles,
                    num_warps=4,
                )
        qdata = (q_u8.squeeze(0) if is_2d else q_u8).view(torch.float8_e4m3fn)
        tile_scales = (sc_u8.squeeze(0) if is_2d else sc_u8).view(torch.float8_e8m0fnu)
        return MXFP8Weight32x32(
            qdata=qdata,
            tile_scales=tile_scales,
            orig_dtype=w.dtype,
            packed_sf_pad_byte=int(sf_pad_byte) & 0xFF,
        )

    prefix = w_res.shape[:-2]
    if w_res.numel() == 0:
        qdata = torch.empty((*prefix, m, k), dtype=torch.uint8, device=w_res.device).view(torch.float8_e4m3fn)
        tile_scales = torch.empty(
            (*prefix, m // MXFP8_BLOCK_SIZE, k // MXFP8_BLOCK_SIZE),
            dtype=torch.uint8,
            device=w_res.device,
        ).view(torch.float8_e8m0fnu)
        return MXFP8Weight32x32(
            qdata=qdata,
            tile_scales=tile_scales,
            orig_dtype=w.dtype,
            packed_sf_pad_byte=int(sf_pad_byte) & 0xFF,
        )
    blocks = (
        w_res.view(*prefix, m // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE, k // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
        .to(torch.float32)
    )
    reduce_dims = (blocks.ndim - 3, blocks.ndim - 1)
    q_blocks, scale_u8 = _quantize_blocks_f32_non_laundering(blocks, reduce_dims)
    qdata = q_blocks.reshape(*prefix, m, k).contiguous()
    tile_scales = scale_u8.squeeze(blocks.ndim - 1).squeeze(blocks.ndim - 3).contiguous().view(torch.float8_e8m0fnu)
    return MXFP8Weight32x32(
        qdata=qdata,
        tile_scales=tile_scales,
        orig_dtype=w.dtype,
        packed_sf_pad_byte=int(sf_pad_byte) & 0xFF,
    )


def fused_tanh_gelu_fwd_bwd_bf16(preact: Tensor, dpost: Tensor) -> Tuple[Tensor, Tensor]:
    """Single-pass coalesced BF16 ``(post, dpre)`` from ``(preact, dpost)``."""
    assert triton is not None
    pre_c = _to_contiguous_resolved(preact)
    dp_c = _to_contiguous_resolved(dpost)
    assert pre_c.shape == dp_c.shape, f"Shape mismatch: preact={tuple(pre_c.shape)} vs dpost={tuple(dp_c.shape)}"
    post = torch.empty(pre_c.shape, dtype=torch.bfloat16, device=pre_c.device)
    dpre = torch.empty(pre_c.shape, dtype=torch.bfloat16, device=pre_c.device)
    n = int(pre_c.numel())
    if n > 0:
        block = 4096
        with torch.cuda.device(pre_c.device):
            _tanh_gelu_fwd_bwd_bf16_kernel[(triton.cdiv(n, block),)](
                pre_c, dp_c, post, dpre, n, BLOCK=block, num_warps=8
            )
    return post, dpre


# =============================================================================
# Core SM90 BF16 GEMM Dispatch (E == 1 cuBLAS, E > 1 quack / torch._grouped_mm)
# =============================================================================


def _sm90_bf16_grouped_varlen_m(
    a_bf16: Tensor,
    b_bf16: Tensor,
    cu_seqlens_m: Tensor,
    *,
    b_is_nk: bool,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Execute BF16 ``varlen_m`` grouped GEMM on SM90 with zero Python per-expert loops.

    - ``b_is_nk=True``: ``b_bf16`` is ``(E, N, K)`` and computes ``A_e @ B_e^T``.
    - ``b_is_nk=False``: ``b_bf16`` is ``(E, K, N)`` and computes ``A_e @ B_e``.
    """
    num_experts = int(cu_seqlens_m.numel()) - 1
    total_m = int(a_bf16.shape[0])
    n = int(b_bf16.shape[1] if b_is_nk else b_bf16.shape[2])
    dev = a_bf16.device

    if total_m == 0:
        return out if out is not None else torch.empty((0, n), dtype=out_dtype, device=dev)

    if num_experts == 1:
        rhs = b_bf16[0].t() if b_is_nk else b_bf16[0]
        if out_dtype == torch.bfloat16:
            if out is not None and out.dtype == torch.bfloat16 and out.is_contiguous():
                torch.mm(a_bf16, rhs, out=out)
                return out
            y = torch.mm(a_bf16, rhs)
            if out is not None:
                out.copy_(y)
                return out
            return y
        if out_dtype == torch.float32:
            y = torch.mm(a_bf16.float(), rhs.float())
            if out is not None:
                out.copy_(y)
                return out
            return y
        y = torch.mm(a_bf16, rhs).to(out_dtype)
        if out is not None:
            out.copy_(y)
            return out
        return y

    # E > 1 grouped GEMM: empirically tuned SM90 selector
    # On H200: quack (tuned=False) hits 590-722 TF/s for N > 256 (26B MoE w13/w2),
    # while torch._grouped_mm hits 493 TF/s vs quack's 340 TF/s for narrow N <= 256 (MoVA).
    cu_i32 = _cu_to_i32(cu_seqlens_m, dev)
    rhs_3d = b_bf16.transpose(1, 2) if b_is_nk else b_bf16
    sel = sm90_mxfp8_grouped_backend()
    use_quack = (
        _has_quack_sm90_bf16()
        and (sel == "quack" or (sel == "auto" and n > 256))
    )
    if use_quack:
        import quack.gemm_interface as gi

        with torch.cuda.device(dev):
            if out is not None and out.dtype == torch.bfloat16 and out.is_contiguous():
                gi.gemm(a_bf16, rhs_3d, out=out, cu_seqlens_m=cu_i32, tuned=False)
                return out
            y_bf16 = torch.empty((total_m, n), dtype=torch.bfloat16, device=dev)
            gi.gemm(a_bf16, rhs_3d, out=y_bf16, cu_seqlens_m=cu_i32, tuned=False)
        if out is not None:
            out.copy_(y_bf16)
            return out
        return y_bf16 if out_dtype == torch.bfloat16 else y_bf16.to(out_dtype)

    grouped_mm_fn = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if grouped_mm_fn is not None and a_bf16.dtype == torch.bfloat16 and rhs_3d.dtype == torch.bfloat16:
        with torch.cuda.device(dev):
            offs = cu_i32[1:].contiguous()
            y_bf16 = grouped_mm_fn(a_bf16, rhs_3d, offs=offs)
    else:
        if _is_cuda_stream_capturing(dev):
            raise RuntimeError(
                "CUDA Graph capture requires quack or torch.nn.functional.grouped_mm "
                "(per-expert CPU-sync loop fallback cannot run during stream capture)."
            )
        cu_list = cu_i32.cpu().tolist()
        y_bf16 = torch.empty((total_m, n), dtype=torch.bfloat16, device=dev)
        with torch.cuda.device(dev):
            for idx in range(num_experts):
                s0, s1 = cu_list[idx], cu_list[idx + 1]
                if s1 > s0:
                    torch.mm(a_bf16[s0:s1], rhs_3d[idx], out=y_bf16[s0:s1])
    if out is not None:
        out.copy_(y_bf16)
        return out
    return y_bf16 if out_dtype == torch.bfloat16 else y_bf16.to(out_dtype)


# Minimum mapped bytes required from operand data_ptr() for quack's ragged-TMA varlen_k path.
_QUACK_VARLEN_K_MIN_OPERAND_BYTES: int = 128 * 1024


def _ensure_quack_varlen_k_min_mapped_bytes(t_rows: Tensor) -> Tensor:
    """Ensure a contiguous ``varlen_k`` operand has >= 128 KiB mapped from ``data_ptr()``.

    Works around an upstream ``quack`` ragged-TMA ``varlen_k`` boundary fault
    (``cudaErrorIllegalAddress``) when an operand smaller than 128 KiB lands within the final
    128 KiB of a CUDA VM segment adjacent to unmapped memory. Zero allocation / zero copy for
    all production-sized tensors (>= 128 KiB).
    """
    t_c = _to_contiguous_resolved(t_rows)
    if t_c.numel() == 0:
        return t_c
    el = t_c.element_size()
    rem_storage_bytes = int(t_c.untyped_storage().nbytes()) - int(t_c.storage_offset()) * el
    if rem_storage_bytes >= _QUACK_VARLEN_K_MIN_OPERAND_BYTES:
        return t_c
    min_elems = (_QUACK_VARLEN_K_MIN_OPERAND_BYTES + el - 1) // el
    buf = torch.empty((min_elems,), dtype=t_c.dtype, device=t_c.device)
    front = buf[: t_c.numel()].view(t_c.shape)
    front.copy_(t_c)
    return front


def _sm90_bf16_grouped_varlen_k(
    a_row_bf16: Tensor,
    b_row_bf16: Tensor,
    cu_seqlens_k: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[Tensor] = None,
    add_to_output: bool = False,
) -> Tensor:
    """Execute BF16 ``varlen_k`` grouped GEMM ``out[e] = (+=) A_e^T @ B_e`` on SM90.

    ``a_row_bf16`` is ``(total_K, M)`` contiguous BF16; ``b_row_bf16`` is ``(total_K, N)`` contiguous BF16.
    Empty experts (``K_e == 0``) produce exact ``0.0`` when ``add_to_output=False``, and leave
    ``out[e]`` untouched when ``add_to_output=True``.
    """
    num_experts = int(cu_seqlens_k.numel()) - 1
    total_k, m_out = int(a_row_bf16.shape[0]), int(a_row_bf16.shape[1])
    n_out = int(b_row_bf16.shape[1])
    dev = a_row_bf16.device

    if total_k == 0 or num_experts == 0:
        if add_to_output:
            assert out is not None
            return out
        res = out if out is not None else torch.zeros((num_experts, m_out, n_out), dtype=out_dtype, device=dev)
        if out is not None:
            res.zero_()
        return res

    if num_experts == 1:
        a_t = a_row_bf16.t()  # (M, K) stride (1, M)
        if add_to_output:
            assert out is not None
            if out.dtype == torch.bfloat16 and out[0].is_contiguous():
                out[0].addmm_(a_t, b_row_bf16)
                return out
            contrib = (
                torch.mm(a_t.float(), b_row_bf16.float())
                if out.dtype == torch.float32
                else torch.mm(a_t, b_row_bf16).to(out.dtype)
            )
            out[0].add_(contrib)
            return out
        if out_dtype == torch.bfloat16:
            if out is not None and out.dtype == torch.bfloat16 and out[0].is_contiguous():
                torch.mm(a_t, b_row_bf16, out=out[0])
                return out
            res = torch.empty((1, m_out, n_out), dtype=torch.bfloat16, device=dev)
            torch.mm(a_t, b_row_bf16, out=res[0])
            if out is not None:
                out.copy_(res)
                return out
            return res
        if out_dtype == torch.float32:
            y = torch.mm(a_t.float(), b_row_bf16.float()).unsqueeze(0)
        else:
            y = torch.mm(a_t, b_row_bf16).to(out_dtype).unsqueeze(0)
        if out is not None:
            out.copy_(y)
            return out
        return y

    # E > 1 varlen_k: quack beats torch._grouped_mm by +20% to +43% across ALL 26B MoE & MoVA wgrad shapes
    # AND supports native gemm_add_inplace for add_to_output=True with empty experts untouched!
    cu_i32 = _cu_to_i32(cu_seqlens_k, dev)
    a_t = a_row_bf16.t()  # (M, total_K) stride (1, M)
    sel = sm90_mxfp8_grouped_backend()
    use_quack = _has_quack_sm90_bf16() and sel != "torch"

    if use_quack:
        import quack.gemm_interface as gi

        with torch.cuda.device(dev):
            a_safe = _ensure_quack_varlen_k_min_mapped_bytes(a_row_bf16)
            b_safe = _ensure_quack_varlen_k_min_mapped_bytes(b_row_bf16)
            a_t_q = a_safe.t()
            if add_to_output:
                assert out is not None
                if out.dtype == torch.bfloat16 and out.is_contiguous():
                    gi.gemm_add_inplace(a_t_q, b_safe, out, alpha=1.0, beta=1.0, cu_seqlens_k=cu_i32, tuned=False)
                    return out
                # Non-contiguous or non-bf16 out: compute into zeroed temp (empty groups stay 0) and add_
                tmp = torch.empty((num_experts, m_out, n_out), dtype=torch.bfloat16, device=dev)
                _zero_empty_groups_sm90(tmp, cu_i32)
                gi.gemm(a_t_q, b_safe, out=tmp, cu_seqlens_k=cu_i32, tuned=False)
                out.add_(tmp if out.dtype == torch.bfloat16 else tmp.to(out.dtype))
                return out

            if out is not None and out.dtype == torch.bfloat16 and out.is_contiguous():
                _zero_empty_groups_sm90(out, cu_i32)
                gi.gemm(a_t_q, b_safe, out=out, cu_seqlens_k=cu_i32, tuned=False)
                return out

            res_bf16 = torch.empty((num_experts, m_out, n_out), dtype=torch.bfloat16, device=dev)
            _zero_empty_groups_sm90(res_bf16, cu_i32)
            gi.gemm(a_t_q, b_safe, out=res_bf16, cu_seqlens_k=cu_i32, tuned=False)
        if out is not None:
            out.copy_(res_bf16)
            return out
        return res_bf16 if out_dtype == torch.bfloat16 else res_bf16.to(out_dtype)

    # F.grouped_mm / torch._grouped_mm / per-expert torch.mm fallback (zeros empty groups automatically)
    grouped_mm_fn = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if grouped_mm_fn is not None and a_t.dtype == torch.bfloat16 and b_row_bf16.dtype == torch.bfloat16:
        with torch.cuda.device(dev):
            offs = cu_i32[1:].contiguous()
            res_bf16 = grouped_mm_fn(a_t, b_row_bf16, offs=offs)
    else:
        if _is_cuda_stream_capturing(dev):
            raise RuntimeError(
                "CUDA Graph capture requires quack or torch.nn.functional.grouped_mm "
                "(per-expert CPU-sync loop fallback cannot run during stream capture)."
            )
        cu_list = cu_i32.cpu().tolist()
        res_bf16 = torch.zeros((num_experts, m_out, n_out), dtype=torch.bfloat16, device=dev)
        with torch.cuda.device(dev):
            for idx in range(num_experts):
                s0, s1 = cu_list[idx], cu_list[idx + 1]
                if s1 > s0:
                    torch.mm(a_row_bf16[s0:s1].t(), b_row_bf16[s0:s1], out=res_bf16[idx])
    if add_to_output:
        assert out is not None
        out.add_(res_bf16 if out.dtype == torch.bfloat16 else res_bf16.to(out.dtype))
        return out
    if out is not None:
        out.copy_(res_bf16)
        return out
    return res_bf16 if out_dtype == torch.bfloat16 else res_bf16.to(out_dtype)


def zero_empty_groups_triton(out: Tensor, cu_seqlens: Tensor) -> bool:
    """Zero only empty group slices ``out[e]`` where ``cu_seqlens[e + 1] <= cu_seqlens[e]`` without host sync."""
    num_groups = int(out.shape[0])
    if num_groups <= 0:
        return True
    if triton is None or not (out.is_cuda and cu_seqlens.is_cuda and out.is_contiguous()):
        return False
    cu_c = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
    slice_numel = int(out.numel() // num_groups)
    if slice_numel > 0:
        with torch.cuda.device(out.device):
            _zero_empty_groups_kernel[(num_groups,)](out, cu_c, slice_numel, BLOCK=4096, num_warps=8)
    return True


def _zero_empty_groups_sm90(buf: Tensor, cu_i32: Tensor) -> None:
    """Zero only empty expert slices ``buf[e]`` where ``cu[e+1] <= cu[e]`` without host sync."""
    if not zero_empty_groups_triton(buf, cu_i32):
        buf.zero_()


# =============================================================================
# Packed MXFP8 SM90 Grouped GEMM Executors (fwd, dgrad, wgrad)
# =============================================================================


def sm90_mxfp8_grouped_gemm_fwd(
    a_q: Tensor,
    a_sf: Tensor,
    w: Any,
    cu_seqlens_m: Tensor,
    *,
    w_q: Optional[Tensor] = None,
    w_sf: Optional[Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[Tensor] = None,
    sf_pad_byte: int = 0,
    use_compiled: bool = True,
) -> Tensor:
    """Hopper SM90 exact MXFP8 ``varlen_m`` grouped forward GEMM: ``out_e = A_e @ W_e^T``."""
    num_experts = int(cu_seqlens_m.numel()) - 1
    total_m, k = int(a_q.shape[0]), int(a_q.shape[1])
    assert w.ndim == 3 and int(w.shape[0]) == num_experts and int(w.shape[2]) == k
    n = int(w.shape[1])
    res = out if out is not None else torch.empty((total_m, n), dtype=out_dtype, device=a_q.device)
    if total_m == 0:
        return res

    a_q_fp8 = _as_e4m3(a_q)
    a_sf_e8 = _as_e8m0(a_sf)

    # Optional native SM90 wgmma K=32 hook
    if sm90_mxfp8_gemm_backend() == "wgmma":
        hook = _resolve_wgmma_hook("fwd")
        if hook is not None:
            ret = hook(
                a_q_fp8,
                a_sf_e8,
                w,
                cu_seqlens_m,
                w_q=w_q,
                w_sf=w_sf,
                out_dtype=out_dtype,
                out=res,
                sf_pad_byte=sf_pad_byte,
            )
            if ret is not None:
                return ret

    a_bf16 = dequant_varlen_m_bf16(a_q_fp8, a_sf_e8, cu_seqlens_m, out_dtype=torch.bfloat16)

    if w_q is not None and w_sf is not None:
        w_bf16 = dequant_dense_3d_bf16(w_q, w_sf, quant_dim=-1, out_dtype=torch.bfloat16)
    elif hasattr(w, "qdata") and hasattr(w, "tile_scales"):
        if w.tile_scales is not None:
            w_bf16 = dequant_weight_32x32_bf16(w.qdata, w.tile_scales, out_dtype=torch.bfloat16)
        else:
            w_bf16 = dequant_dense_3d_bf16(
                w.qdata, w.fprop_scale(sf_pad_byte=sf_pad_byte), quant_dim=-1, out_dtype=torch.bfloat16
            )
    else:
        # High-precision 3D weight (E, N, K) -> exact single-pass 1x32 quant_dequant along dim=-1!
        w_bf16 = quant_dequant_1x32_row_bf16(w)

    return _sm90_bf16_grouped_varlen_m(
        a_bf16, w_bf16, cu_seqlens_m, b_is_nk=True, out_dtype=out_dtype, out=res
    )


def sm90_mxfp8_grouped_gemm_dgrad(
    dy_q: Tensor,
    dy_sf: Tensor,
    w: Any,
    cu_seqlens_m: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[Tensor] = None,
    sf_pad_byte: int = 0,
    use_compiled: bool = True,
) -> Tensor:
    """Hopper SM90 exact MXFP8 ``varlen_m`` grouped ``dgrad`` GEMM: ``dX_e = dY_e @ W_e``.

    Handles BOTH:
      - ``MXFP8Weight32x32`` (single-copy 32x32 tile-constant weight shared with fprop)
      - High-precision 3D ``W (E, N_fwd, K_fwd)`` quantized FRESH along ``dim=-2`` (``N_fwd``)!
    """
    num_experts = int(cu_seqlens_m.numel()) - 1
    total_m, n_fwd = int(dy_q.shape[0]), int(dy_q.shape[1])
    assert w.ndim == 3 and int(w.shape[0]) == num_experts and int(w.shape[1]) == n_fwd
    k_fwd = int(w.shape[2])
    res = out if out is not None else torch.empty((total_m, k_fwd), dtype=out_dtype, device=dy_q.device)
    if total_m == 0:
        return res

    dy_q_fp8 = _as_e4m3(dy_q)
    dy_sf_e8 = _as_e8m0(dy_sf)

    # Optional native SM90 wgmma K=32 hook
    if sm90_mxfp8_gemm_backend() == "wgmma":
        hook = _resolve_wgmma_hook("dgrad")
        if hook is not None:
            ret = hook(
                dy_q_fp8,
                dy_sf_e8,
                w,
                cu_seqlens_m,
                out_dtype=out_dtype,
                out=res,
                sf_pad_byte=sf_pad_byte,
            )
            if ret is not None:
                return ret

    dy_bf16 = dequant_varlen_m_bf16(dy_q_fp8, dy_sf_e8, cu_seqlens_m, out_dtype=torch.bfloat16)

    if hasattr(w, "qdata") and hasattr(w, "tile_scales"):
        if w.tile_scales is not None:
            w_bf16 = dequant_weight_32x32_bf16(w.qdata, w.tile_scales, out_dtype=torch.bfloat16)
        else:
            w_bf16 = dequant_dense_3d_bf16(
                w.qdata, w.dgrad_scale(sf_pad_byte=sf_pad_byte), quant_dim=-2, out_dtype=torch.bfloat16
            )
    else:
        # High-precision 3D weight (E, N_fwd, K_fwd): fresh 1x32 quantization along dim=-2 (N_fwd)!
        w_bf16 = quant_dequant_1x32_col_bf16(w)

    return _sm90_bf16_grouped_varlen_m(
        dy_bf16, w_bf16, cu_seqlens_m, b_is_nk=False, out_dtype=out_dtype, out=res
    )


def sm90_mxfp8_grouped_gemm_wgrad(
    qa: Tensor,
    a_sf: Tensor,
    qb: Tensor,
    b_sf: Tensor,
    cu_seqlens_k: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[Tensor] = None,
    add_to_output: bool = False,
) -> Tensor:
    """Hopper SM90 exact MXFP8 ``varlen_k`` grouped ``wgrad`` GEMM: ``dW[e] = (+=) A_e @ B_e^T``."""
    num_experts = int(cu_seqlens_k.numel()) - 1
    m_out, total_k = int(qa.shape[0]), int(qa.shape[1])
    n_out, b_k = int(qb.shape[0]), int(qb.shape[1])
    assert total_k == b_k, f"K mismatch: {total_k} vs {b_k}"

    if total_k == 0 or num_experts == 0:
        if add_to_output:
            assert out is not None
            return out
        res = out if out is not None else torch.zeros((num_experts, m_out, n_out), dtype=out_dtype, device=qa.device)
        if out is not None:
            res.zero_()
        return res

    qa_fp8 = _as_e4m3(qa)
    a_sf_e8 = _as_e8m0(a_sf)
    qb_fp8 = _as_e4m3(qb)
    b_sf_e8 = _as_e8m0(b_sf)

    # Optional native SM90 wgmma K=32 hook
    if sm90_mxfp8_gemm_backend() == "wgmma":
        hook = _resolve_wgmma_hook("wgrad")
        if hook is not None:
            ret = hook(
                qa_fp8,
                a_sf_e8,
                qb_fp8,
                b_sf_e8,
                cu_seqlens_k,
                out_dtype=out_dtype,
                out=out,
                add_to_output=add_to_output,
            )
            if ret is not None:
                return ret

    a_row_bf16 = dequant_varlen_k_bf16(qa_fp8, a_sf_e8, cu_seqlens_k, out_dtype=torch.bfloat16)
    b_row_bf16 = dequant_varlen_k_bf16(qb_fp8, b_sf_e8, cu_seqlens_k, out_dtype=torch.bfloat16)
    return _sm90_bf16_grouped_varlen_k(
        a_row_bf16,
        b_row_bf16,
        cu_seqlens_k,
        out_dtype=out_dtype,
        out=out,
        add_to_output=add_to_output,
    )


def sm90_mxfp8_grouped_gemm_wgrad_hp(
    lhs: Tensor,
    rhs: Tensor,
    cu_seqlens_k: Tensor,
    *,
    lhs_is_already_t: bool = False,
    rhs_is_already_t: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[Tensor] = None,
    add_to_output: bool = False,
) -> Tensor:
    """Fast SM90 ``bf16``-backend ``wgrad`` directly from HP ``(lhs, rhs)`` via fused ``quant_dequant_varlen_k_bf16``."""
    lhs_rows = _to_contiguous_resolved(lhs.t() if lhs_is_already_t else lhs)
    rhs_rows = _to_contiguous_resolved(rhs.t() if rhs_is_already_t else rhs)
    a_row_bf16 = quant_dequant_varlen_k_bf16(lhs_rows, cu_seqlens_k)
    b_row_bf16 = quant_dequant_varlen_k_bf16(rhs_rows, cu_seqlens_k)
    return _sm90_bf16_grouped_varlen_k(
        a_row_bf16,
        b_row_bf16,
        cu_seqlens_k,
        out_dtype=out_dtype,
        out=out,
        add_to_output=add_to_output,
    )


# =============================================================================
# 1-Slot Activation Quant-Dequant Dedup Cache for Sibling E=1 Dense Projections
# =============================================================================


def clear_sm90_act_qd_cache() -> None:
    """Clear the process-global 1-slot E=1 activation quant-dequant cache."""
    with _SM90_ACT_QD_LOCK:
        _SM90_ACT_QD_CACHE.clear()


def _cleanup_sm90_act_qd_cache_at_exit() -> None:
    with _SM90_ACT_QD_LOCK:
        had_entries = bool(_SM90_ACT_QD_CACHE)
        _SM90_ACT_QD_CACHE.clear()
    if had_entries and torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


atexit.register(_cleanup_sm90_act_qd_cache_at_exit)


def _evict_sm90_act_qd_slot(dev_key: int, slot_id: int) -> None:
    with _SM90_ACT_QD_LOCK:
        entry = _SM90_ACT_QD_CACHE.get(dev_key)
        if entry is not None and entry[0] == slot_id:
            _SM90_ACT_QD_CACHE.pop(dev_key, None)


def _quant_dequant_e1_row_dedup(x_c: Tensor, owner_hint: Optional[Tensor] = None) -> Tensor:
    """1-slot per-device weakref-guarded dedup for ``quant_dequant_1x32_row_bf16(x_c)``.

    Sibling dense projections sharing ``x`` (e.g. ``fc1(x)`` + ``fc3(x)``, or
    ``wq(mx)`` + ``wk(mx)`` + ``wr(mx)``) read and quant-dequant ``x`` only once!
    Disabled under CUDA Graph capture, inference mode, or when ``XLLM_MXFP8_DEDUP_ACT_QUANT=0``.
    Must be cleared at step boundaries via ``clear_sm90_act_qd_cache()``.
    """
    global _SM90_ACT_QD_NEXT_ID

    if (
        not mxfp8_dedup_act_quant_enabled()
        or not x_c.is_cuda
        or x_c.shape[0] == 0
        or x_c.is_neg()
        or x_c.is_inference()
        or _is_cuda_stream_capturing(x_c.device)
    ):
        return quant_dequant_1x32_row_bf16(x_c)

    dev_key = x_c.device.index if x_c.device.index is not None else torch.cuda.current_device()
    stream_key = int(torch.cuda.current_stream(x_c.device).cuda_stream)

    raw_owner = x_c._base if x_c._base is not None else x_c
    if owner_hint is not None:
        if owner_hint.is_inference() or owner_hint.is_neg():
            return quant_dequant_1x32_row_bf16(x_c)
        hint_base = owner_hint._base if owner_hint._base is not None else owner_hint
        if hint_base.untyped_storage().data_ptr() == raw_owner.untyped_storage().data_ptr():
            owner = hint_base
        else:
            owner = raw_owner
    else:
        owner = raw_owner

    if owner.is_inference() or owner.is_neg():
        return quant_dequant_1x32_row_bf16(x_c)

    try:
        storage = x_c.untyped_storage()
        owner_storage = owner.untyped_storage()
        storage_nbytes = int(storage.nbytes())
        owner_storage_nbytes = int(owner_storage.nbytes())
        if storage_nbytes <= 0 or owner_storage_nbytes <= 0:
            return quant_dequant_1x32_row_bf16(x_c)
        storage_ptr = int(storage.data_ptr())
        data_ptr = int(x_c.data_ptr())
        storage_offset = int(x_c.storage_offset())
        x_ver = int(x_c._version)
        owner_ver = int(owner._version)
        hint_ver = int(owner_hint._version) if (owner_hint is not None and owner_hint is not x_c and owner_hint is not owner) else -1
    except Exception:
        return quant_dequant_1x32_row_bf16(x_c)

    cache_key = (
        id(owner),
        id(storage),
        storage_ptr,
        storage_nbytes,
        data_ptr,
        storage_offset,
        tuple(x_c.shape),
        tuple(x_c.stride()),
        x_c.dtype,
        x_ver,
        owner_ver,
        hint_ver,
        stream_key,
    )

    with _SM90_ACT_QD_LOCK:
        entry = _SM90_ACT_QD_CACHE.get(dev_key)
        if entry is not None:
            _, prev_key, prev_owner_ref, prev_storage_ref, prev_s_nb, prev_os_nb, prev_x_hat = entry
            if (
                prev_key == cache_key
                and prev_owner_ref() is owner
                and (prev_storage_ref is None or prev_storage_ref() is storage)
                and storage_nbytes == prev_s_nb
                and owner_storage_nbytes == prev_os_nb
            ):
                return prev_x_hat

    x_hat = quant_dequant_1x32_row_bf16(x_c)
    try:
        with _SM90_ACT_QD_LOCK:
            _SM90_ACT_QD_NEXT_ID += 1
            slot_id = _SM90_ACT_QD_NEXT_ID
            evict_cb = lambda _r, dk=dev_key, sid=slot_id: _evict_sm90_act_qd_slot(dk, sid)
            owner_ref = weakref.ref(owner, evict_cb)
            try:
                storage_ref: Any = weakref.ref(storage, evict_cb)
            except TypeError:
                storage_ref = None
            _SM90_ACT_QD_CACHE[dev_key] = (
                slot_id,
                cache_key,
                owner_ref,
                storage_ref,
                storage_nbytes,
                owner_storage_nbytes,
                x_hat,
            )
    except TypeError:
        pass
    return x_hat


# =============================================================================
# Fast Single-Pass SM90 Autograd Paths (bf16 GEMM backend, zero sf_128x4 traffic)
# =============================================================================


class _Sm90Mxfp8LinearFunc(torch.autograd.Function):
    """Fused single-pass ``E == 1`` exact MXFP8 linear (``32x32`` or ``1x32`` weights, ``bf16`` backend).

    - Forward: ``quant_dequant_1x32_row_bf16(x)`` (1-slot dedup) @ ``w_fwd_hat^T``
    - Dgrad: ``quant_dequant_1x32_row_bf16(dy)`` @ ``w_dg_hat`` (cached when ``32x32``)
    - Wgrad: ``quant_dequant_1x32_col_bf16(dy)^T`` @ ``quant_dequant_1x32_col_bf16(x)``
    """

    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        weight: Tensor,
        orig_x: Optional[Tensor],
        use_32x32_weights: bool,
        cache_mxfp8_weights: bool,
    ) -> Tensor:
        x_c = _to_contiguous_resolved(x_2d)
        x_dtype = x_c.dtype
        w_in = weight if weight.dtype == x_dtype else weight.to(dtype=x_dtype)
        w_hat = quant_dequant_32x32_bf16(w_in) if use_32x32_weights else quant_dequant_1x32_row_bf16(w_in)
        x_hat = _quant_dequant_e1_row_dedup(x_c, owner_hint=orig_x)

        if x_dtype == torch.bfloat16:
            y = torch.mm(x_hat, w_hat.t())
        elif x_dtype == torch.float32:
            y = torch.mm(x_hat.float(), w_hat.t().float())
        else:
            y = torch.mm(x_hat, w_hat.t()).to(x_dtype)

        fwd_capturing = _is_cuda_stream_capturing(x_c.device)
        ctx.save_for_backward(x_c, weight)
        ctx.x_dtype = x_dtype
        ctx.use_32x32_weights = bool(use_32x32_weights)
        ctx.w_version = _safe_tensor_version(weight)
        ctx.cached_w_hat = (
            w_hat
            if (cache_mxfp8_weights and use_32x32_weights and not fwd_capturing and ctx.w_version >= 0)
            else None
        )
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_c, weight = ctx.saved_tensors
        x_dtype = ctx.x_dtype
        w_hat: Optional[Tensor] = ctx.cached_w_hat
        ctx.cached_w_hat = None
        if w_hat is not None:
            if _is_cuda_stream_capturing(x_c.device) or _safe_tensor_version(weight) != ctx.w_version:
                w_hat = None

        dy_c = dy if dy.dtype == x_dtype else dy.to(dtype=x_dtype)
        if dy_c.ndim != 2:
            dy_c = dy_c.reshape(-1, int(dy_c.shape[-1]))
        dy_c = _to_contiguous_resolved(dy_c)

        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dy_hat: Optional[Tensor] = None
        dy_col: Optional[Tensor] = None
        if need_dx:
            dy_hat = quant_dequant_1x32_row_bf16(dy_c)
        if need_dw:
            dy_col = quant_dequant_1x32_col_bf16(dy_c)

        dx: Optional[Tensor] = None
        if need_dx:
            assert dy_hat is not None
            if w_hat is None:
                w_in = weight if weight.dtype == x_dtype else weight.to(dtype=x_dtype)
                w_hat = quant_dequant_32x32_bf16(w_in) if ctx.use_32x32_weights else quant_dequant_1x32_col_bf16(w_in)
            if x_dtype == torch.bfloat16:
                dx = torch.mm(dy_hat, w_hat)
            elif x_dtype == torch.float32:
                dx = torch.mm(dy_hat.float(), w_hat.float())
            else:
                dx = torch.mm(dy_hat, w_hat).to(x_dtype)
        del dy_hat, w_hat

        dw: Optional[Tensor] = None
        if need_dw:
            assert dy_col is not None
            x_col = quant_dequant_1x32_col_bf16(x_c)
            if weight.dtype == torch.bfloat16:
                dw = torch.mm(dy_col.t(), x_col)
            elif weight.dtype == torch.float32:
                dw = torch.mm(dy_col.t().float(), x_col.float())
            else:
                dw = torch.mm(dy_col.t(), x_col).to(weight.dtype)
            del dy_col, x_col

        return dx, dw, None, None, None


def sm90_mxfp8_linear_fn(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    *,
    use_32x32_weights: bool = True,
    cache_mxfp8_weights: bool = False,
) -> Tensor:
    """Fused single-pass exact MXFP8 dense linear ``Y = X @ W^T (+ b)``."""
    orig_shape = x.shape
    k = int(orig_shape[-1])
    n = int(weight.shape[0])
    m = int(x.numel() // max(k, 1))
    if (
        m == 0
        or (k % MXFP8_BLOCK_SIZE != 0)
        or (n % MXFP8_BLOCK_SIZE != 0)
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return F.linear(x, weight, bias)
    x_2d = x.reshape(m, k)
    y_2d = _Sm90Mxfp8LinearFunc.apply(
        x_2d, weight, x, bool(use_32x32_weights), bool(cache_mxfp8_weights)
    )
    out = y_2d.reshape(*orig_shape[:-1], n)
    if bias is not None:
        out = out + bias
    return out


class _Sm90Mxfp8GroupedLinearFunc(torch.autograd.Function):
    """Fused single-pass exact MXFP8 grouped linear ``Y_e = X_e @ W_e^T`` (MoVA, ``32x32`` or ``1x32``)."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        w: Tensor,
        cu_seqlens_m: Tensor,
        use_32x32_weights: bool,
        cache_mxfp8_weights: bool,
        num_groups: int,
    ) -> Tensor:
        x_c = _to_contiguous_resolved(x)
        x_dtype = x_c.dtype
        w_was_2d = w.ndim == 2 and num_groups > 0
        w_3d = (
            _to_contiguous_resolved(w).view(num_groups, int(w.shape[0]) // num_groups, int(w.shape[1]))
            if w_was_2d
            else _to_contiguous_resolved(w)
        )
        w_in = w_3d if w_3d.dtype == x_dtype else w_3d.to(dtype=x_dtype)
        w_hat = quant_dequant_32x32_bf16(w_in) if use_32x32_weights else quant_dequant_1x32_row_bf16(w_in)
        x_hat = quant_dequant_1x32_row_bf16(x_c)
        y = _sm90_bf16_grouped_varlen_m(x_hat, w_hat, cu_seqlens_m, b_is_nk=True, out_dtype=x_dtype)

        fwd_capturing = _is_cuda_stream_capturing(x_c.device)
        ctx.save_for_backward(x_c, w, cu_seqlens_m)
        ctx.x_dtype = x_dtype
        ctx.w_was_2d = bool(w_was_2d)
        ctx.num_groups = int(num_groups)
        ctx.use_32x32_weights = bool(use_32x32_weights)
        ctx.w_version = _safe_tensor_version(w)
        ctx.cached_w_hat = (
            w_hat
            if (cache_mxfp8_weights and use_32x32_weights and not fwd_capturing and ctx.w_version >= 0)
            else None
        )
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_c, w, cu_seqlens_m = ctx.saved_tensors
        x_dtype = ctx.x_dtype
        w_hat: Optional[Tensor] = ctx.cached_w_hat
        ctx.cached_w_hat = None
        if w_hat is not None:
            if _is_cuda_stream_capturing(x_c.device) or _safe_tensor_version(w) != ctx.w_version:
                w_hat = None

        dy_c = _to_contiguous_resolved(dy if dy.dtype == x_dtype else dy.to(dtype=x_dtype))

        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dy_hat: Optional[Tensor] = None
        dy_col: Optional[Tensor] = None
        if need_dx:
            dy_hat = quant_dequant_1x32_row_bf16(dy_c)
        if need_dw:
            dy_col = quant_dequant_varlen_k_bf16(dy_c, cu_seqlens_m)

        dx: Optional[Tensor] = None
        if need_dx:
            assert dy_hat is not None
            if w_hat is None:
                w_3d = (
                    _to_contiguous_resolved(w).view(ctx.num_groups, int(w.shape[0]) // ctx.num_groups, int(w.shape[1]))
                    if ctx.w_was_2d
                    else _to_contiguous_resolved(w)
                )
                w_in = w_3d if w_3d.dtype == x_dtype else w_3d.to(dtype=x_dtype)
                w_hat = quant_dequant_32x32_bf16(w_in) if ctx.use_32x32_weights else quant_dequant_1x32_col_bf16(w_in)
            dx = _sm90_bf16_grouped_varlen_m(dy_hat, w_hat, cu_seqlens_m, b_is_nk=False, out_dtype=x_dtype)
        del dy_hat, w_hat

        dw: Optional[Tensor] = None
        if need_dw:
            assert dy_col is not None
            x_col = quant_dequant_varlen_k_bf16(x_c, cu_seqlens_m)
            dw = _sm90_bf16_grouped_varlen_k(dy_col, x_col, cu_seqlens_m, out_dtype=w.dtype)
            if ctx.w_was_2d:
                dw = dw.reshape(w.shape)
            del dy_col, x_col

        return dx, dw, None, None, None, None


def sm90_mxfp8_grouped_linear_fn(
    x: Tensor,
    weight: Tensor,
    group_sizes: Union[Sequence[int], Tensor],
    *,
    num_groups: int = 0,
    use_32x32_weights: bool = True,
    cache_mxfp8_weights: bool = False,
) -> Tensor:
    """Autograd-enabled exact MXFP8 grouped linear ``Y_e = X_e @ W_e^T`` (MoVA)."""
    assert x.ndim == 2, f"Expected 2D x, got {tuple(x.shape)}"
    n_groups = int(num_groups) if (weight.ndim == 2 and num_groups > 0) else int(weight.shape[0])
    assert n_groups > 0, f"num_groups must be > 0, got {n_groups}"
    if weight.ndim == 2:
        assert int(weight.shape[0]) % n_groups == 0, f"weight.shape[0] ({weight.shape[0]}) not divisible by {n_groups}"
        out_dim = int(weight.shape[0]) // n_groups
        in_dim = int(weight.shape[1])
    else:
        assert weight.ndim == 3 and int(weight.shape[0]) == n_groups
        out_dim = int(weight.shape[1])
        in_dim = int(weight.shape[2])
    assert int(x.shape[1]) == in_dim, f"x.shape[1] ({x.shape[1]}) != weight in_dim ({in_dim})"
    assert in_dim % MXFP8_BLOCK_SIZE == 0 and out_dim % MXFP8_BLOCK_SIZE == 0, (
        f"Grouped linear dims ({out_dim}, {in_dim}) must be divisible by {MXFP8_BLOCK_SIZE}"
    )
    cu_seqlens_m = _group_sizes_to_cu_seqlens_i32(
        group_sizes, n_groups, x.device, expected_total_rows=int(x.shape[0])
    )
    return _Sm90Mxfp8GroupedLinearFunc.apply(
        x,
        weight,
        cu_seqlens_m,
        bool(use_32x32_weights),
        bool(cache_mxfp8_weights),
        n_groups if weight.ndim == 2 else 0,
    )


class _Sm90Mxfp8GroupedExpertsFunc(torch.autograd.Function):
    """Fused single-pass Hopper SM90 exact MXFP8 routed MoE experts (``32x32`` and ``1x32``, interleaved ``w13`` or ``w1/w3``)."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        w2: Tensor,
        w1: Optional[Tensor],
        w3: Optional[Tensor],
        w13: Optional[Tensor],
        cu_seqlens_m: Tensor,
        n_local: int,
        use_32x32_weights: bool,
        cache_mxfp8_weights: bool,
    ) -> Tensor:
        x_c = _to_contiguous_resolved(x)
        rows, dim = int(x_c.shape[0]), int(x_c.shape[1])
        x_dtype = x_c.dtype
        e, w13_3d = _unpack_w13_3d(w1, w3, w13, n_local, dim)
        assert w2.ndim == 2 and tuple(w2.shape) == (n_local * dim, e), (
            f"Expected 2D w2 of shape ({n_local * dim}, {e}), got {tuple(w2.shape)}"
        )
        w13_in = w13_3d if w13_3d.dtype == x_dtype else w13_3d.to(dtype=x_dtype)

        fwd_capturing = _is_cuda_stream_capturing(x_c.device)
        w13_ver = _safe_tensor_version(w13) if w13 is not None else -1
        w1_ver = _safe_tensor_version(w1)
        w3_ver = _safe_tensor_version(w3)
        w2_ver = _safe_tensor_version(w2)
        can_cache_w13 = (
            cache_mxfp8_weights
            and use_32x32_weights
            and not fwd_capturing
            and ((w13_ver >= 0) if w13 is not None else (w1_ver >= 0 and w3_ver >= 0))
        )
        can_cache_w2 = cache_mxfp8_weights and use_32x32_weights and not fwd_capturing and w2_ver >= 0

        if use_32x32_weights:
            w13_hat = quant_dequant_32x32_bf16(w13_in)
        else:
            w13_hat = quant_dequant_1x32_row_bf16(w13_in)
        x_hat = quant_dequant_1x32_row_bf16(x_c)
        g13 = _sm90_bf16_grouped_varlen_m(x_hat, w13_hat, cu_seqlens_m, b_is_nk=True, out_dtype=x_dtype)
        cached_w13 = w13_hat if can_cache_w13 else None
        del x_hat, w13_hat, w13_3d

        h_hat = fused_swiglu_quant_dequant_1x32_bf16(g13)

        w2_3d = _to_contiguous_resolved(w2).view(n_local, dim, e)
        w2_in = w2_3d if w2_3d.dtype == x_dtype else w2_3d.to(dtype=x_dtype)
        if use_32x32_weights:
            w2_hat = quant_dequant_32x32_bf16(w2_in)
        else:
            w2_hat = quant_dequant_1x32_row_bf16(w2_in)
        y = _sm90_bf16_grouped_varlen_m(h_hat, w2_hat, cu_seqlens_m, b_is_nk=True, out_dtype=x_dtype)
        cached_w2 = w2_hat if can_cache_w2 else None
        del h_hat, w2_hat, w2_3d

        empty_w = torch.empty(0, dtype=w2.dtype, device=w2.device)
        ctx.save_for_backward(
            x_c,
            g13,
            cu_seqlens_m,
            w2,
            w1 if w1 is not None else empty_w,
            w3 if w3 is not None else empty_w,
            w13 if w13 is not None else empty_w,
        )
        ctx.x_dtype = x_dtype
        ctx.has_w13 = w13 is not None
        ctx.n_local = n_local
        ctx.e = e
        ctx.dim = dim
        ctx.use_32x32_weights = bool(use_32x32_weights)
        ctx.w2_ver = w2_ver
        ctx.w13_ver = w13_ver
        ctx.w1_ver = w1_ver
        ctx.w3_ver = w3_ver
        ctx.cached_w13 = cached_w13
        ctx.cached_w2 = cached_w2
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_c, g13, cu_seqlens_m, w2, w1_s, w3_s, w13_s = ctx.saved_tensors
        x_dtype = ctx.x_dtype
        n_local = ctx.n_local
        e = ctx.e
        dim = ctx.dim
        w1 = None if ctx.has_w13 else w1_s
        w3 = None if ctx.has_w13 else w3_s
        w13 = w13_s if ctx.has_w13 else None

        cached_w2 = ctx.cached_w2
        cached_w13 = ctx.cached_w13
        ctx.cached_w2 = None
        ctx.cached_w13 = None
        bwd_capturing = _is_cuda_stream_capturing(x_c.device)
        if bwd_capturing or _safe_tensor_version(w2) != ctx.w2_ver:
            cached_w2 = None
        if bwd_capturing or (
            (_safe_tensor_version(w13) != ctx.w13_ver)
            if ctx.has_w13
            else (_safe_tensor_version(w1) != ctx.w1_ver or _safe_tensor_version(w3) != ctx.w3_ver)
        ):
            cached_w13 = None

        dy_c = _to_contiguous_resolved(dy if dy.dtype == x_dtype else dy.to(dtype=x_dtype))

        need_dx = bool(ctx.needs_input_grad[0])
        need_w2 = bool(ctx.needs_input_grad[1])
        need_w13 = bool(ctx.needs_input_grad[4] if ctx.has_w13 else (ctx.needs_input_grad[2] or ctx.needs_input_grad[3]))
        if not (need_dx or need_w2 or need_w13):
            return None, None, None, None, None, None, None, None, None

        # 1. w2 dgrad -> dh (skipped when only w2 grad is requested) + dy_col for w2 wgrad
        dy_col: Optional[Tensor] = quant_dequant_varlen_k_bf16(dy_c, cu_seqlens_m) if need_w2 else None
        dh: Optional[Tensor] = None
        if need_dx or need_w13:
            if cached_w2 is not None:
                w2_dg_hat = cached_w2
            else:
                w2_3d = _to_contiguous_resolved(w2).view(n_local, dim, e)
                w2_in = w2_3d if w2_3d.dtype == x_dtype else w2_3d.to(dtype=x_dtype)
                w2_dg_hat = quant_dequant_32x32_bf16(w2_in) if ctx.use_32x32_weights else quant_dequant_1x32_col_bf16(w2_in)
            dy_row_hat = quant_dequant_1x32_row_bf16(dy_c)
            dh = _sm90_bf16_grouped_varlen_m(dy_row_hat, w2_dg_hat, cu_seqlens_m, b_is_nk=False, out_dtype=x_dtype)
            del dy_row_hat, w2_dg_hat
        del dy_c

        # 2. Single-pass K5-dual FP32 SwiGLU backward -> (h_col_hat, dg13_col_hat, dg13_row_hat)
        #    Matches B300 K5-dual bit-semantics (quantizes directly from FP32) AND skips 2 HBM passes!
        h_col, dg13_col, dg13_row_hat = fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
            g13,
            dh,
            cu_seqlens_m,
            need_h_col=need_w2,
            need_dg13_col=need_w13,
            need_dg13_row=need_dx,
        )
        del dh

        # 3. w2 wgrad
        dw2: Optional[Tensor] = None
        if need_w2:
            assert h_col is not None and dy_col is not None
            dw2_3d = _sm90_bf16_grouped_varlen_k(dy_col, h_col, cu_seqlens_m, out_dtype=w2.dtype)
            dw2 = dw2_3d.reshape(w2.shape)
            del dw2_3d
        del h_col, dy_col

        # 4. w13 wgrad
        dw1: Optional[Tensor] = None
        dw3: Optional[Tensor] = None
        dw13: Optional[Tensor] = None
        if need_w13:
            assert dg13_col is not None
            w_dtype = w13.dtype if w13 is not None else w1.dtype  # type: ignore[union-attr]
            x_col = quant_dequant_varlen_k_bf16(x_c, cu_seqlens_m)
            dw13_3d = _sm90_bf16_grouped_varlen_k(dg13_col, x_col, cu_seqlens_m, out_dtype=w_dtype)
            del x_col
            if ctx.has_w13:
                dw13 = dw13_3d.reshape(w13.shape)  # type: ignore[union-attr]
            else:
                split = dw13_3d.reshape(n_local * e, 2, dim)
                if ctx.needs_input_grad[2]:
                    dw1 = split[:, 0].contiguous()
                if ctx.needs_input_grad[3]:
                    dw3 = split[:, 1].contiguous()
            del dw13_3d
        del dg13_col

        # 5. w13 dgrad -> dx
        dx: Optional[Tensor] = None
        if need_dx:
            assert dg13_row_hat is not None
            if cached_w13 is not None:
                w13_dg_hat = cached_w13
            else:
                _, w13_3d = _unpack_w13_3d(w1, w3, w13, n_local, dim)
                w13_in = w13_3d if w13_3d.dtype == x_dtype else w13_3d.to(dtype=x_dtype)
                w13_dg_hat = (
                    quant_dequant_32x32_bf16(w13_in)
                    if ctx.use_32x32_weights
                    else quant_dequant_1x32_col_bf16(w13_in)
                )
            dx = _sm90_bf16_grouped_varlen_m(dg13_row_hat, w13_dg_hat, cu_seqlens_m, b_is_nk=False, out_dtype=x_dtype)
            del w13_dg_hat
        del dg13_row_hat

        return dx, dw2, dw1, dw3, dw13, None, None, None, None


def sm90_mxfp8_grouped_experts_fn(
    x: Tensor,
    group_sizes: Union[Sequence[int], Tensor],
    n_local_experts: int,
    w2: Tensor,
    *,
    w1: Optional[Tensor] = None,
    w3: Optional[Tensor] = None,
    w13: Optional[Tensor] = None,
    use_32x32_weights: bool = False,
    cache_mxfp8_weights: bool = False,
) -> Tensor:
    """Autograd-enabled exact MXFP8 grouped SwiGLU expert MLP (``1x32`` or ``32x32``, separate ``w1/w3`` or ``w13``)."""
    assert x.ndim == 2, f"Expected 2D x, got {tuple(x.shape)}"
    cu_seqlens_m = _group_sizes_to_cu_seqlens_i32(
        group_sizes, n_local_experts, x.device, expected_total_rows=int(x.shape[0])
    )
    return _Sm90Mxfp8GroupedExpertsFunc.apply(
        x,
        w2,
        w1,
        w3,
        w13,
        cu_seqlens_m,
        int(n_local_experts),
        bool(use_32x32_weights),
        bool(cache_mxfp8_weights),
    )


def _mm_with_dtype(a: Tensor, b: Tensor, out_dtype: torch.dtype) -> Tensor:
    if out_dtype == torch.bfloat16:
        return torch.mm(a, b)
    if out_dtype == torch.float32:
        return torch.mm(a.float(), b.float())
    return torch.mm(a, b).to(out_dtype)


def sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x_2d: Tensor, w0: Tensor, w1: Tensor) -> Tensor:
    """No-grad MXFP8 tanh-GELU MLP on SM90 (zero ``sf_128x4`` traffic)."""
    x_c = _to_contiguous_resolved(x_2d)
    x_dtype = x_c.dtype
    w0_in = w0 if w0.dtype == x_dtype else w0.to(dtype=x_dtype)
    w0_hat = quant_dequant_32x32_bf16(w0_in)
    x_hat = quant_dequant_1x32_row_bf16(x_c)
    preact = _mm_with_dtype(x_hat, w0_hat.t(), x_dtype)
    del x_hat, w0_hat
    post_hat = fused_tanh_gelu_quant_dequant_1x32_bf16(preact)
    del preact
    w1_in = w1 if w1.dtype == x_dtype else w1.to(dtype=x_dtype)
    w1_hat = quant_dequant_32x32_bf16(w1_in)
    return _mm_with_dtype(post_hat, w1_hat.t(), x_dtype)


class _Sm90Mxfp8TanhGeluMLPFunc(torch.autograd.Function):
    """Fused 2-layer MXFP8 tanh-GELU MLP on SM90 (``bf16`` backend)."""

    @staticmethod
    def forward(ctx, x_2d: Tensor, w0: Tensor, w1: Tensor, cache_mxfp8_weights: bool) -> Tensor:
        x_c = _to_contiguous_resolved(x_2d)
        x_dtype = x_c.dtype
        fwd_capturing = _is_cuda_stream_capturing(x_c.device)
        w0_ver = _safe_tensor_version(w0)
        w1_ver = _safe_tensor_version(w1)

        w0_in = w0 if w0.dtype == x_dtype else w0.to(dtype=x_dtype)
        w0_hat = quant_dequant_32x32_bf16(w0_in)
        x_hat = quant_dequant_1x32_row_bf16(x_c)
        preact = _mm_with_dtype(x_hat, w0_hat.t(), x_dtype)
        del x_hat
        ctx.cached_w0 = w0_hat if (cache_mxfp8_weights and not fwd_capturing and w0_ver >= 0) else None
        del w0_hat

        post_hat = fused_tanh_gelu_quant_dequant_1x32_bf16(preact)
        w1_in = w1 if w1.dtype == x_dtype else w1.to(dtype=x_dtype)
        w1_hat = quant_dequant_32x32_bf16(w1_in)
        out = _mm_with_dtype(post_hat, w1_hat.t(), x_dtype)
        del post_hat
        ctx.cached_w1 = w1_hat if (cache_mxfp8_weights and not fwd_capturing and w1_ver >= 0) else None
        del w1_hat

        ctx.save_for_backward(x_c, preact, w0, w1)
        ctx.x_dtype = x_dtype
        ctx.w0_ver = w0_ver
        ctx.w1_ver = w1_ver
        return out

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_c, preact, w0, w1 = ctx.saved_tensors
        x_dtype = ctx.x_dtype
        w0_hat = ctx.cached_w0
        w1_hat = ctx.cached_w1
        ctx.cached_w0 = None
        ctx.cached_w1 = None
        bwd_capturing = _is_cuda_stream_capturing(x_c.device)
        if bwd_capturing or _safe_tensor_version(w0) != ctx.w0_ver:
            w0_hat = None
        if bwd_capturing or _safe_tensor_version(w1) != ctx.w1_ver:
            w1_hat = None

        need_x = bool(ctx.needs_input_grad[0])
        need_w0 = bool(ctx.needs_input_grad[1])
        need_w1 = bool(ctx.needs_input_grad[2])
        if not (need_x or need_w0 or need_w1):
            return None, None, None, None

        dy_c = _to_contiguous_resolved(dy if dy.dtype == x_dtype else dy.to(dtype=x_dtype))

        if w1_hat is None:
            w1_in = w1 if w1.dtype == x_dtype else w1.to(dtype=x_dtype)
            w1_hat = quant_dequant_32x32_bf16(w1_in)
        dy_row_hat = quant_dequant_1x32_row_bf16(dy_c)
        dy_col: Optional[Tensor] = quant_dequant_1x32_col_bf16(dy_c) if need_w1 else None
        del dy_c
        dpost = _mm_with_dtype(dy_row_hat, w1_hat, x_dtype)
        del dy_row_hat, w1_hat

        post_bf16, dpre_bf16 = fused_tanh_gelu_fwd_bwd_bf16(preact, dpost)
        del dpost

        dw1: Optional[Tensor] = None
        if need_w1:
            assert dy_col is not None
            post_col = quant_dequant_1x32_col_bf16(post_bf16)
            dw1 = _mm_with_dtype(dy_col.t(), post_col, w1.dtype)
            del post_col
        del dy_col, post_bf16

        dpre_row_hat: Optional[Tensor] = None
        dpre_col: Optional[Tensor] = None
        if need_x:
            dpre_row_hat = quant_dequant_1x32_row_bf16(dpre_bf16)
        if need_w0:
            dpre_col = quant_dequant_1x32_col_bf16(dpre_bf16)
        del dpre_bf16

        dx: Optional[Tensor] = None
        if need_x:
            assert dpre_row_hat is not None
            if w0_hat is None:
                w0_in = w0 if w0.dtype == x_dtype else w0.to(dtype=x_dtype)
                w0_hat = quant_dequant_32x32_bf16(w0_in)
            dx = _mm_with_dtype(dpre_row_hat, w0_hat, x_dtype)
            del w0_hat
        else:
            del w0_hat
        del dpre_row_hat

        dw0: Optional[Tensor] = None
        if need_w0:
            assert dpre_col is not None
            x_col = quant_dequant_1x32_col_bf16(x_c)
            dw0 = _mm_with_dtype(dpre_col.t(), x_col, w0.dtype)
            del x_col
        del dpre_col

        return dx, dw0, dw1, None


def sm90_mxfp8_tanh_gelu_mlp_fn(
    x: Tensor,
    w0: Tensor,
    w1: Tensor,
    *,
    cache_mxfp8_weights: bool = False,
) -> Tensor:
    """Exact MXFP8 2-layer tanh-GELU MLP ``fc1(tanh_gelu(fc0(x)))``."""
    orig_shape = x.shape
    k = int(orig_shape[-1])
    n = int(w1.shape[0])
    m = int(x.numel() // max(k, 1))
    x_2d = x.reshape(m, k)
    if not torch.is_grad_enabled():
        y_2d = sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x_2d, w0, w1)
    else:
        y_2d = _Sm90Mxfp8TanhGeluMLPFunc.apply(x_2d, w0, w1, bool(cache_mxfp8_weights))
    return y_2d.reshape(*orig_shape[:-1], n)


__all__ = [
    "sm90_mxfp8_enabled",
    "sm90_mxfp8_available",
    "sm90_mxfp8_gemm_backend",
    "sm90_mxfp8_grouped_backend",
    "register_sm90_wgmma_backend",
    "clear_sm90_act_qd_cache",
    "dequant_varlen_m_bf16",
    "dequant_dense_3d_bf16",
    "dequant_weight_32x32_bf16",
    "dequant_varlen_k_bf16",
    "quant_dequant_1x32_row_bf16",
    "quant_dequant_1x32_col_bf16",
    "quant_dequant_32x32_bf16",
    "quant_dequant_varlen_k_bf16",
    "fused_swiglu_quant_dequant_1x32_bf16",
    "fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16",
    "fused_tanh_gelu_quant_dequant_1x32_bf16",
    "quantize_varlen_m_packed_sm90",
    "quantize_varlen_k_packed_sm90",
    "sm90_mxfp8_grouped_gemm_fwd",
    "sm90_mxfp8_grouped_gemm_dgrad",
    "sm90_mxfp8_grouped_gemm_wgrad",
    "sm90_mxfp8_grouped_gemm_wgrad_hp",
    "MXFP8Weight32x32",
    "pack_sf_128x4",
    "unpack_sf_128x4",
    "quantize_mxfp8_weight_32x32",
    "zero_empty_groups_triton",
    "mxfp8_dedup_act_quant_enabled",
    "should_cache_mxfp8_weight",
    "fused_tanh_gelu_fwd_bwd_bf16",
    "sm90_mxfp8_linear_fn",
    "sm90_mxfp8_grouped_linear_fn",
    "sm90_mxfp8_grouped_experts_fn",
    "sm90_mxfp8_tanh_gelu_mlp_fn",
    "_Sm90Mxfp8LinearFunc",
    "_Sm90Mxfp8GroupedLinearFunc",
    "_Sm90Mxfp8GroupedExpertsFunc",
    "_Sm90Mxfp8TanhGeluMLPFunc",
    "sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad",
]
