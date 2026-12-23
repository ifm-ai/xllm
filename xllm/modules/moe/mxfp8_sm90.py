"""Hopper SM90 (H200) exact B300 1x32 / 32x32 RCEIL UE8M0 MXFP8 fake-quant backend.

Mathematical representability & boundary handling:
  Every normal ``(q_e4m3fn, sf_ue8m0)`` product ``q * 2^(sf - 127)`` with exponent in BF16's
  representable range has 3 mantissa bits and fits inside ``bfloat16`` (7 mantissa bits) with
  **zero rounding error**, while non-finite sentinel bytes (``q = 0x7F``, ``sf = 0xFF``)
  map strictly to ``NaN`` (never laundered to finite ``+/-448 * scale``). At the extreme
  exponent boundaries where a finite MXFP8 value exceeds ``2^128`` (``sf >= 247``, e.g.
  ``BF16_MAX`` quantizing to ``256 * 2^120 = 2^128``) or underflows BF16 subnormals
  (``sf <= 6`` with nonzero subnormal ``q``), GEMM entry points track a zero-sync device
  boundary flag and execute an exact block-scaled FP64 Triton fallback so finite dot
  products never spuriously overflow or underflow.

This module is completely self-contained and provides:
  1. Explicit capability & opt-out gating (``sm90_mxfp8_available`` defaults to strict
     Hopper ``CC == 9``; ``allow_any_cuda=True`` enables opt-in config-flag execution on
     CUDA ``CC >= 8.9`` GPUs with native FP8 E4M3 support — Ada SM89+, Hopper SM90,
     Blackwell SM100/SM103; ``XLLM_SM90_MXFP8=0`` opts out).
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
     optional ``quack.gemm_interface`` (gated on ``CC >= 9.0``) with automatic fallback to
     ``torch.nn.functional.grouped_mm`` / ``torch._grouped_mm`` / per-expert ``torch.mm``
     for ``E > 1`` (``M_e == 0`` and ``add_to_output=True`` safe).
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import ctypes
from dataclasses import dataclass, field
from fractions import Fraction
import functools
import math
import operator
import os
import threading
import types
import weakref
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple, Union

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
_VERIFIED_MXFP8_CUDA_DEVS: set[int] = set()
_QUACK_SM90_BF16_IMPORTABLE: Optional[bool] = None
_WGMMA_BACKEND_LOCK = threading.RLock()
_WGMMA_MODULE_CHECKED = False
_WGMMA_BACKEND_HOOKS: Dict[str, Optional[Callable[..., Tensor]]] = {
    "fwd": None,
    "dgrad": None,
    "wgrad": None,
}
_WGMMA_BACKEND_CAPS: Dict[str, Optional[Callable[[Tuple[int, int]], bool]]] = {
    "fwd": None,
    "dgrad": None,
    "wgrad": None,
}
# Atomic (hook, capability_predicate) entries per mode so concurrent registration cannot mismatch pairs.
_WGMMA_BACKEND_REGISTRY: Dict[str, Optional[Tuple[Callable[..., Tensor], Optional[Callable[[Tuple[int, int]], bool]]]]] = {
    "fwd": None,
    "dgrad": None,
    "wgrad": None,
}
_CAP_PRED_UNSET = object()
# Process-wide lock shared across module import aliases to serialize global CUDA TF32/FP32 precision toggles.
_IEEE_FP32_LOCK = torch.cuda.__dict__.setdefault("_xllm_sm90_ieee_fp32_lock", threading.RLock())
_FWD_AD_MOD = torch.autograd.forward_ad

# Scoped activation quant_dequant compatibility state (cross-call caching disabled; always recomputes fresh)
_SM90_ACT_QD_LOCK = threading.RLock()
_SM90_ACT_QD_TLS = threading.local()
_SM90_ACT_QD_ACTIVE_SCOPES: set[Any] = set()
_SM90_ACT_QD_CACHE: Dict[int, Tuple[Any, ...]] = {}
_SM90_ACT_QD_CLEAR_GEN = 0

# Process-wide CUDAGraph replay state (shared across multiple module import aliases via torch.cuda.CUDAGraph)
_CG_REPLAY_STATE: Optional[Dict[str, Any]] = None
_CG_ACTIVE_BY_DEV: Dict[int, Any] = {}
_CG_REPLAY_GEN: List[int] = [0]
_CG_SNAP_LOCK: Any = None
_CG_EAGER_LOCK: Any = None
_CG_EAGER_HOLDERS: Any = None
_CG_EAGER_PRUNE: Any = None
_CG_EAGER_PRUNE_THRESH: Any = None
_CG_PRE_CAP_DEPTH: List[int] = [0]
_CG_PRE_REPLAY_STACK: Optional[list[Any]] = None
_CG_FLUSH_PENDING_BUMPS: Any = None
_CG_SNAPSHOT_PENDING_HOLDER: Any = None
_CAPTURE_SUPPRESS_TLS = threading.local()
_APPLY_PACK_TLS = threading.local()
_INNER_FWD_RGEN_TLS = threading.local()
_TENSOR_VER_GET: Any = getattr(getattr(torch._C, "_TensorBase", Tensor), "_version", Tensor._version).__get__
_OP_CALL: Any = operator.call
_triton_mm_f32_ieee_kernel: Any = None
_CUDA_DRIVER_GET_CAP_INFO: Any = None
_CUDA_DRIVER_PROBED: bool = False
_TOP_SAVED_HOOKS_FN: Any = getattr(
    getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None
)
_LEN_TORCH_DISPATCH_STACK: Any = getattr(torch._C, "_len_torch_dispatch_stack", None)
_DEFAULT_RAW_STREAM_BY_DEV: Dict[int, int] = {}
_FLAG_SLAB_SIZE = 1024
_FLAG_SLAB_MAX_STREAMS = 8
_FLAG_SLAB_TLS = threading.local()
_FLAG_SLAB_LOCK = threading.RLock()
_FLAG_SLAB_HOLDERS: Dict[int, Any] = {}
_FLAG_SLAB_NEXT_ID: int = 0
_FLAG_SLAB_GEN: List[int] = [0]


class _FlagSlabHolder:
    """Weak-referenceable per-thread dict wrapper for zero-flag arena cleanup."""

    __slots__ = ("slabs", "gen", "__weakref__")

    def __init__(self, gen: int) -> None:
        self.slabs: Dict[Tuple[int, int], list[Any]] = {}
        self.gen: int = gen


def _evict_flag_slab_holder(hid: int, ref: Any) -> None:
    """Remove dead per-thread flag-slab weakref immediately upon thread exit / GC."""
    with _FLAG_SLAB_LOCK:
        if _FLAG_SLAB_HOLDERS.get(hid) is ref:
            _FLAG_SLAB_HOLDERS.pop(hid, None)


def _invalidate_flag_slabs() -> None:
    """Invalidate per-thread zero-flag arenas safely without cross-thread dict mutation."""
    _FLAG_SLAB_GEN[0] += 1
    holder: Optional[_FlagSlabHolder] = getattr(_FLAG_SLAB_TLS, "holder", None)
    if holder is not None:
        holder.slabs.clear()
        holder.gen = _FLAG_SLAB_GEN[0]


def _clear_all_flag_slabs_at_exit() -> bool:
    """Release all per-thread zero-flag GPU slabs at process exit (0 bytes leaked)."""
    had = False
    with _FLAG_SLAB_LOCK:
        for ref in list(_FLAG_SLAB_HOLDERS.values()):
            h = ref()
            if h is not None and h.slabs:
                had = True
                try:
                    h.slabs.clear()
                except Exception:
                    pass
        _FLAG_SLAB_HOLDERS.clear()
    return had


class _SuppressCaptureRecordingCtx:
    __slots__ = ()

    def __enter__(self) -> None:
        _CAPTURE_SUPPRESS_TLS.depth = getattr(_CAPTURE_SUPPRESS_TLS, "depth", 0) + 1

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _CAPTURE_SUPPRESS_TLS.depth = max(0, getattr(_CAPTURE_SUPPRESS_TLS, "depth", 1) - 1)


class _RestoreCaptureRecordingCtx:
    __slots__ = ("_prev",)

    def __enter__(self) -> None:
        self._prev = getattr(_CAPTURE_SUPPRESS_TLS, "depth", 0)
        _CAPTURE_SUPPRESS_TLS.depth = 0

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _CAPTURE_SUPPRESS_TLS.depth = self._prev


_SUPPRESS_CAPTURE_RECORDING = _SuppressCaptureRecordingCtx()
_NULL_CTX = contextlib.nullcontext()
_CUDA_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_CUDA_IS_CAPTURING = getattr(torch._C, "_cuda_isCurrentStreamCapturing", torch.cuda.is_current_stream_capturing)
_CUDA_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)

_TRITON_JIT_HAS_DNS = False
_TRITON_JIT_HAS_DNS_ALIGN = False
_TRITON_JIT_FUNC_CLS: Any = None
_TRITON_KNOBS_RUNTIME: Any = None
_TRITON_KNOBS_COMP: Any = None
_TRITON_HOOK_CHAIN_CLS: Any = None
_TRITON_INTERPRET_INIT = False
_TRITON_FAST_CACHE: Dict[Any, Tuple[Any, ...]] = {}
_TRITON_VERIFIED_LAUNCHER_CLS: Dict[type, bool] = {}
_TORCH_COMPILER: Any = getattr(torch, "compiler", None)
_TORCH_COMPILER_HAS_FLAG: bool = hasattr(_TORCH_COMPILER, "_is_compiling_flag")
_TORCH_IS_COMPILING: Any = getattr(_TORCH_COMPILER, "is_compiling", None)
if triton is not None:
    try:
        import inspect as _inspect

        _jit_sig_params = _inspect.signature(triton.jit).parameters
        _TRITON_JIT_HAS_DNS = "do_not_specialize" in _jit_sig_params
        _TRITON_JIT_HAS_DNS_ALIGN = "do_not_specialize_on_alignment" in _jit_sig_params
        _TRITON_JIT_FUNC_CLS = getattr(getattr(triton, "runtime", None), "JITFunction", None)
    except Exception:
        pass
    try:
        import triton.knobs as _t_knobs

        _TRITON_KNOBS_RUNTIME = getattr(_t_knobs, "runtime", None)
        _TRITON_KNOBS_COMP = getattr(_t_knobs, "compilation", None)
        _TRITON_HOOK_CHAIN_CLS = getattr(_t_knobs, "HookChain", None)
        _TRITON_INTERPRET_INIT = bool(getattr(_TRITON_KNOBS_RUNTIME, "interpret", False))
    except Exception:
        pass

_CAN_TRITON_FAST_LAUNCH: bool = (
    triton is not None
    and _TRITON_JIT_FUNC_CLS is not None
    and _TRITON_JIT_HAS_DNS
    and _TRITON_JIT_HAS_DNS_ALIGN
    and _TRITON_KNOBS_RUNTIME is not None
    and _TRITON_KNOBS_COMP is not None
    and hasattr(_TRITON_KNOBS_RUNTIME, "debug")
    and hasattr(_TRITON_KNOBS_RUNTIME, "launch_enter_hook")
    and hasattr(_TRITON_KNOBS_RUNTIME, "launch_exit_hook")
    and hasattr(_TRITON_KNOBS_RUNTIME, "add_stages_inspection_hook")
    and hasattr(_TRITON_KNOBS_COMP, "instrumentation_mode")
    and not _TRITON_INTERPRET_INIT
    and callable(_CUDA_GET_RAW_STREAM)
)


def _is_torch_compiling() -> bool:
    if _TORCH_COMPILER_HAS_FLAG:
        return bool(_TORCH_COMPILER._is_compiling_flag)
    return bool(_TORCH_IS_COMPILING()) if _TORCH_IS_COMPILING is not None else False


def _is_verified_cuda_launcher(run_fn: Any) -> bool:
    cls = type(run_fn)
    cached = _TRITON_VERIFIED_LAUNCHER_CLS.get(cls)
    if cached is not None:
        return cached
    ok = False
    try:
        if cls.__name__ == "CudaLauncher" and cls.__module__ == "triton.backends.nvidia.driver":
            import inspect as _inspect

            sig = _inspect.signature(cls.__call__)
            params = list(sig.parameters.values())
            expected = (
                "self",
                "gridX",
                "gridY",
                "gridZ",
                "stream",
                "function",
                "kernel_metadata",
                "launch_metadata",
                "launch_enter_hook",
                "launch_exit_hook",
            )
            ok = (
                len(params) == 11
                and tuple(p.name for p in params[:10]) == expected
                and params[10].kind == _inspect.Parameter.VAR_POSITIONAL
            )
    except Exception:
        ok = False
    _TRITON_VERIFIED_LAUNCHER_CLS[cls] = ok
    return ok


def _jit_no_spec(
    *,
    do_not_specialize: Optional[Tuple[str, ...]] = None,
    do_not_specialize_on_alignment: Optional[Tuple[str, ...]] = None,
    **kwargs: Any,
) -> Any:
    """Version-compatible ``@triton.jit`` forwarding ``do_not_specialize*`` kwargs when supported."""
    kw = dict(kwargs)
    if do_not_specialize is not None and _TRITON_JIT_HAS_DNS:
        kw["do_not_specialize"] = do_not_specialize
    if do_not_specialize_on_alignment is not None and _TRITON_JIT_HAS_DNS_ALIGN:
        kw["do_not_specialize_on_alignment"] = do_not_specialize_on_alignment
    return triton.jit(**kw)


_TRITON_GLOBAL_MISSING = object()


def _triton_hook_active(h: Any) -> bool:
    if h is None:
        return False
    if _TRITON_HOOK_CHAIN_CLS is not None and type(h) is _TRITON_HOOK_CHAIN_CLS:
        return bool(h.calls)
    return True


def _triton_launch_1d(
    jit_fn: Any,
    grid_x: int,
    dev: torch.device,
    cache_key: Optional[Tuple[Any, ...]],
    runtime_args: Tuple[Any, ...],
    constexprs: Dict[str, Any],
    *,
    dev_ready: bool = False,
) -> None:
    """Launch a 1D Triton kernel via verified cached CudaLauncher when specialization-exact, else standard JIT."""
    if grid_x <= 0:
        return
    if (
        cache_key is not None
        and _CAN_TRITON_FAST_LAUNCH
        and grid_x <= _INT32_MAX
        and isinstance(jit_fn, _TRITON_JIT_FUNC_CLS)
    ):
        rt = _TRITON_KNOBS_RUNTIME
        eh = rt.launch_enter_hook
        xh = rt.launch_exit_hook
        if (
            not jit_fn.pre_run_hooks
            and not jit_fn.debug
            and not rt.debug
            and not rt.__dict__.get("interpret")
            and not (eh.calls if type(eh) is _TRITON_HOOK_CHAIN_CLS else _triton_hook_active(eh))
            and not (xh.calls if type(xh) is _TRITON_HOOK_CHAIN_CLS else _triton_hook_active(xh))
            and rt.add_stages_inspection_hook is None
            and getattr(rt, "jit_cache_hook", None) is None
            and getattr(rt, "jit_post_compile_hook", None) is None
            and not _TRITON_KNOBS_COMP.instrumentation_mode
            and not _is_torch_compiling()
        ):
            entry = _TRITON_FAST_CACHE.get(cache_key)
            if entry is not None:
                used_g_now = jit_fn.used_global_vals
                if not used_g_now or all(
                    g_dict.get(g_name, _TRITON_GLOBAL_MISSING) == g_val
                    for (g_name, _), (g_val, g_dict) in used_g_now.items()
                ):
                    dev_idx = dev.index
                    if dev_idx is None:
                        dev_idx = _CUDA_GET_DEVICE()
                    stream = _CUDA_GET_RAW_STREAM(dev_idx)
                    if dev_ready or dev_idx == _CUDA_GET_DEVICE():
                        entry[1](
                            grid_x,
                            1,
                            1,
                            stream,
                            entry[2],
                            entry[3],
                            entry[4],
                            entry[5],
                            None,
                            None,
                            None,
                            None,
                            None,
                            entry[6],
                            entry[7],
                            runtime_args,
                        )
                    else:
                        with torch.cuda.device(dev_idx):
                            entry[1](
                                grid_x,
                                1,
                                1,
                                stream,
                                entry[2],
                                entry[3],
                                entry[4],
                                entry[5],
                                None,
                                None,
                                None,
                                None,
                                None,
                                entry[6],
                                entry[7],
                                runtime_args,
                            )
                    return
                _TRITON_FAST_CACHE.pop(cache_key, None)
            else:
                with _NULL_CTX if dev_ready else _maybe_cuda_device(dev):
                    ck = jit_fn[(grid_x,)](*runtime_args, **constexprs)
                meta = getattr(ck, "metadata", None) if ck is not None else None
                run_fn = getattr(ck, "_run", None) if ck is not None else None
                raw_fn = getattr(run_fn, "launch", None) if run_fn is not None else None
                if (
                    ck is not None
                    and run_fn is not None
                    and _is_verified_cuda_launcher(run_fn)
                    and callable(raw_fn)
                    and hasattr(ck, "function")
                    and isinstance(getattr(ck, "packed_metadata", None), tuple)
                    and len(ck.packed_metadata) == 3
                    and getattr(meta, "global_scratch_size", 0) == 0
                    and getattr(meta, "profile_scratch_size", 0) == 0
                    and not getattr(meta, "tensordesc_meta", None)
                    and not getattr(run_fn, "gsan_enabled", False)
                    and getattr(run_fn, "global_scratch_size", 0) == 0
                    and getattr(run_fn, "profile_scratch_size", 0) == 0
                    and hasattr(run_fn, "arg_annotations")
                    and isinstance(getattr(run_fn, "kernel_signature", None), (bytes, bytearray))
                    and hasattr(run_fn, "launch_cooperative_grid")
                    and hasattr(run_fn, "launch_pdl")
                ):
                    _TRITON_FAST_CACHE[cache_key] = (
                        ck,
                        raw_fn,
                        ck.function,
                        run_fn.launch_cooperative_grid,
                        run_fn.launch_pdl,
                        ck.packed_metadata,
                        run_fn.arg_annotations,
                        run_fn.kernel_signature,
                    )
                return
    with _NULL_CTX if dev_ready else _maybe_cuda_device(dev):
        jit_fn[(grid_x,)](*runtime_args, **constexprs)


def _suppress_internal_capture_recording() -> _SuppressCaptureRecordingCtx:
    """Suppress CUDAGraph replay registration for private internal intermediates (e.g. ctx-saved preact/g13)."""
    return _SUPPRESS_CAPTURE_RECORDING


def _restore_capture_recording() -> _RestoreCaptureRecordingCtx:
    """Temporarily restore CUDAGraph capture registration for nested higher-order autograd ops."""
    return _RestoreCaptureRecordingCtx()


def _maybe_cuda_device(device: torch.device) -> Any:
    """Avoid ``torch.cuda.device`` context overhead when ``device`` is already the current CUDA device."""
    idx = device.index
    if idx is not None and idx != _CUDA_GET_DEVICE():
        return torch.cuda.device(idx)
    return _NULL_CTX


def _is_16b_pitched_aligned(t: Tensor) -> bool:
    """Return True iff ``t`` satisfies 16-byte base and major-stride alignment (required by Hopper TMA & grouped_mm)."""
    if t.numel() == 0:
        return True
    if (int(t.data_ptr()) & 15) != 0:
        return False
    el = int(t.element_size())
    if t.ndim >= 2:
        st_m1 = int(t.stride(-1))
        st_m2 = int(t.stride(-2))
        if st_m1 == 1:
            if ((st_m2 * el) & 15) != 0:
                return False
        elif st_m2 == 1:
            if ((st_m1 * el) & 15) != 0:
                return False
        else:
            return False
    if t.ndim >= 3:
        for d in range(t.ndim - 2):
            if ((int(t.stride(d)) * el) & 15) != 0:
                return False
    return True


def _is_naturally_aligned(t: Tensor) -> bool:
    el = int(t.element_size())
    return el <= 1 or t.numel() == 0 or (int(t.data_ptr()) % el) == 0


def _require_aligned_tensor(name: str, t: Tensor) -> None:
    if t.device.type == "cuda" and not _is_naturally_aligned(t):
        raise ValueError(
            f"Expected {int(t.element_size())}-byte aligned CUDA pointer for {name} "
            f"(dtype={t.dtype}), got data_ptr={hex(int(t.data_ptr()))}"
        )


def _assert_same_device(name_a: str, a: Tensor, name_b: str, b: Tensor) -> None:
    if a.device != b.device:
        raise ValueError(f"Device mismatch: {name_a} is on {a.device}, but {name_b} is on {b.device}")


def _prep_e4m3_for_dequant(q: Tensor) -> Tuple[Tensor, bool]:
    """Return ``(contiguous_raw_e4m3, negate)`` preserving logical sign of FP8 ``torch._neg_view``."""
    q_fp8 = _as_e4m3(q)
    negate = bool(q_fp8.is_neg())
    if negate:
        # Cancel lazy neg flag in O(1) before .contiguous() since float8_e4m3fn lacks neg_cuda.
        q_fp8 = torch._neg_view(q_fp8)
    return (q_fp8 if q_fp8.is_contiguous() else q_fp8.contiguous()), negate


def _to_contiguous_resolved(t: Tensor) -> Tensor:
    """Validate natural CUDA alignment, resolve pending lazy negation views, and ensure contiguous layout."""
    if t.is_cuda:
        el = t.element_size()
        if el > 1 and t.numel() > 0 and (t.data_ptr() % el) != 0:
            raise ValueError(
                f"Expected {el}-byte aligned CUDA pointer for tensor "
                f"(dtype={t.dtype}), got data_ptr={hex(int(t.data_ptr()))}"
            )
    if t.is_neg():
        t = t.resolve_neg()
    return t if t.is_contiguous() else t.contiguous()


def _is_cuda_stream_capturing(device: torch.device, *, _dev_ready: bool = False) -> bool:
    """Return True if the current CUDA stream for ``device`` is undergoing CUDA Graph capture."""
    if device.type != "cuda":
        return False
    if _dev_ready:
        return bool(_CUDA_IS_CAPTURING())
    if not torch.cuda.is_available():
        return False
    dev_idx = device.index
    if dev_idx is not None and dev_idx != _CUDA_GET_DEVICE():
        with torch.cuda.device(dev_idx):
            return bool(_CUDA_IS_CAPTURING())
    return bool(_CUDA_IS_CAPTURING())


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
    if t.is_neg():
        raise ValueError("Scale factor tensor cannot be a negative view")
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
    """Return True on CUDA GPUs with native FP8 E4M3 support (Ada SM89+, Hopper SM90, Blackwell SM100/SM103)."""
    cap = _cuda_compute_capability(device)
    return cap is not None and cap >= (8, 9)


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
    explicit opt-in model config flags to run exact MXFP8 fake-quant on any CUDA ``CC >= 8.9``
    GPU with native FP8 E4M3 conversion support (Ada, Hopper, Blackwell).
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
    supports_capability: Optional[Callable[[Tuple[int, int]], bool]] = None,
) -> None:
    """Register native SM90 ``wgmma K=32`` MXFP8 grouped GEMM executors for ``XLLM_SM90_MXFP8_GEMM_BACKEND=wgmma``.

    By default (``supports_capability=None``), registered hooks are dispatched strictly on Hopper
    ``sm_90`` (``cap == (9, 0)``) so Hopper-only ``sm_90a`` binaries never run on Blackwell. Pass
    a custom ``supports_capability(cap)`` predicate (e.g. ``lambda cap: cap >= (9, 0)``) for
    multi-architecture native hooks.
    """
    with _WGMMA_BACKEND_LOCK:
        for mode, fn in (("fwd", fwd), ("dgrad", dgrad), ("wgrad", wgrad)):
            if fn is not None:
                _WGMMA_BACKEND_HOOKS[mode] = fn
                _WGMMA_BACKEND_CAPS[mode] = supports_capability
                _WGMMA_BACKEND_REGISTRY[mode] = (fn, supports_capability)


def _resolve_wgmma_entry(
    mode: str,
) -> Tuple[Optional[Callable[..., Tensor]], Optional[Callable[[Tuple[int, int]], bool]]]:
    """Atomically resolve ``(hook, capability_predicate)`` for ``mode`` without holding locks across imports."""
    global _WGMMA_MODULE_CHECKED
    need_import = False
    with _WGMMA_BACKEND_LOCK:
        reg = _WGMMA_BACKEND_REGISTRY.get(mode)
        hook_mirror = _WGMMA_BACKEND_HOOKS.get(mode)
        if reg is not None and reg[0] is hook_mirror:
            return reg
        if hook_mirror is not None:
            pred_mirror = _WGMMA_BACKEND_CAPS.get(mode)
            _WGMMA_BACKEND_REGISTRY[mode] = (hook_mirror, pred_mirror)
            return hook_mirror, pred_mirror
        if reg is not None and hook_mirror is None:
            _WGMMA_BACKEND_REGISTRY[mode] = None
        if not _WGMMA_MODULE_CHECKED:
            need_import = True

    if need_import:
        # Import OUTSIDE _WGMMA_BACKEND_LOCK to avoid AB/BA deadlock with CPython's per-module import lock
        # when mxfp8_sm90_wgmma calls register_sm90_wgmma_backend() at module import time.
        _wg: Any = None
        try:
            from xllm.modules.moe import mxfp8_sm90_wgmma as _wg  # type: ignore[import-not-found]
        except ImportError:
            _wg = None
        with _WGMMA_BACKEND_LOCK:
            if _wg is not None:
                mod_cap = getattr(_wg, "supports_capability", None)
                for m_key, fn_name in (
                    ("fwd", "wgmma_mxfp8_grouped_gemm_fwd"),
                    ("dgrad", "wgmma_mxfp8_grouped_gemm_dgrad"),
                    ("wgrad", "wgmma_mxfp8_grouped_gemm_wgrad"),
                ):
                    fn = getattr(_wg, fn_name, None)
                    if callable(fn) and _WGMMA_BACKEND_HOOKS.get(m_key) is None:
                        fn_cap = getattr(fn, "supports_capability", None)
                        cap_pred = fn_cap if callable(fn_cap) else (mod_cap if callable(mod_cap) else None)
                        _WGMMA_BACKEND_HOOKS[m_key] = fn
                        _WGMMA_BACKEND_CAPS[m_key] = cap_pred
                        _WGMMA_BACKEND_REGISTRY[m_key] = (fn, cap_pred)
            _WGMMA_MODULE_CHECKED = True
            reg2 = _WGMMA_BACKEND_REGISTRY.get(mode)
            if reg2 is not None and reg2[0] is _WGMMA_BACKEND_HOOKS.get(mode):
                return reg2
            hook_mirror2 = _WGMMA_BACKEND_HOOKS.get(mode)
            if hook_mirror2 is not None:
                pred_mirror2 = _WGMMA_BACKEND_CAPS.get(mode)
                _WGMMA_BACKEND_REGISTRY[mode] = (hook_mirror2, pred_mirror2)
                return hook_mirror2, pred_mirror2
            return None, None

    with _WGMMA_BACKEND_LOCK:
        reg2 = _WGMMA_BACKEND_REGISTRY.get(mode)
        return reg2 if reg2 is not None else (None, None)


def _resolve_wgmma_hook(mode: str) -> Optional[Callable[..., Tensor]]:
    return _resolve_wgmma_entry(mode)[0]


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


_SUPPORTED_GEMM_OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FORCE_FALLBACK_K_THRESHOLD = 1 << 22
# Physical CUDA grid.x launch cap (strictly < 2^31 - 1); kernels grid-stride in int64 beyond this cap.
_MAX_TRITON_GRID_X = 1 << 24
_TRUSTED_CU_TLS = threading.local()


def _assert_supported_mxfp8_dtype(name: str, t: Tensor) -> None:
    if t.dtype not in _SUPPORTED_GEMM_OUT_DTYPES:
        raise ValueError(
            f"Unsupported {name}.dtype {t.dtype}; expected one of {_SUPPORTED_GEMM_OUT_DTYPES}"
        )


def _can_use_sm90_wgmma(
    device: torch.device,
    mode: Optional[str] = None,
    hook: Optional[Callable[..., Any]] = None,
    *,
    pred: Any = _CAP_PRED_UNSET,
) -> bool:
    """Return True when ``device`` satisfies the atomically resolved native hook's CUDA capability contract.

    Defaults strictly to Hopper ``sm_90`` (``cap == (9, 0)``) unless the hook registration explicitly
    supplies a ``supports_capability(cap)`` predicate (always requiring CUDA ``cap >= (9, 0)``).
    """
    if device.type != "cuda":
        return False
    cap = _cuda_compute_capability(device)
    if cap is None or cap < (9, 0):
        return False
    if pred is not _CAP_PRED_UNSET:
        # Respect explicit registration contract strictly: pred=None means Hopper-only (never read hook attrs).
        if callable(pred):
            return bool(pred(cap))
        return cap == (9, 0)
    cap_pred: Any = None
    if mode is not None:
        with _WGMMA_BACKEND_LOCK:
            reg = _WGMMA_BACKEND_REGISTRY.get(mode)
            cap_pred = reg[1] if reg is not None else _WGMMA_BACKEND_CAPS.get(mode)
    elif hook is not None:
        fn_pred = getattr(hook, "supports_capability", None)
        if callable(fn_pred):
            cap_pred = fn_pred
    if callable(cap_pred):
        return bool(cap_pred(cap))
    return cap == (9, 0)


def _has_forward_ad_tangent(t: Optional[Tensor]) -> bool:
    if t is None or not isinstance(t, Tensor) or _FWD_AD_MOD._current_level < 0:
        return False
    try:
        return _FWD_AD_MOD.unpack_dual(t).tangent is not None
    except Exception:
        return False


def _reject_grad_tracked_out(name: str, t: Optional[Tensor]) -> None:
    """Reject in-place writes into grad-tracked, forward-AD dual, or out-of-scope inference destinations."""
    if t is None or not isinstance(t, Tensor):
        return
    if t.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(
            f"Inplace update to inference tensor `{name}` outside InferenceMode is not allowed"
        )
    if _FWD_AD_MOD._current_level >= 0 and _has_forward_ad_tangent(t):
        raise RuntimeError(
            f"In-place write into `{name}` does not support forward-mode automatic differentiation "
            f"(dual tensor with tangent detected)."
        )
    if torch.is_grad_enabled() and t.requires_grad:
        raise RuntimeError(
            f"In-place write into `{name}` does not support automatic differentiation when "
            f"`{name}.requires_grad=True` and grad mode is enabled (wrap in `torch.no_grad()`)."
        )


def _reject_unsupported_ad(op_name: str, *named_tensors: Tuple[str, Optional[Tensor]]) -> None:
    """Reject active reverse-mode or forward-mode AD on low-level non-differentiable kernel primitives."""
    grad_on = torch.is_grad_enabled()
    fwd_on = _FWD_AD_MOD._current_level >= 0
    if not grad_on and not fwd_on:
        return
    for name, t in named_tensors:
        if t is None or not isinstance(t, Tensor):
            continue
        if fwd_on and _has_forward_ad_tangent(t):
            raise RuntimeError(
                f"`{op_name}` does not support forward-mode automatic differentiation on `{name}` "
                f"(dual tensor with tangent detected)."
            )
        if grad_on and t.requires_grad:
            raise RuntimeError(
                f"`{op_name}` does not support automatic differentiation when `{name}.requires_grad=True` "
                f"and grad mode is enabled (wrap in `torch.no_grad()` or use the autograd `*_fn` entry points)."
            )


def _shares_version_counter(a: Tensor, b: Tensor) -> bool:
    """Return True if ``a`` and ``b`` are the same tensor or views sharing the same base version counter."""
    if a is b:
        return True
    ba = a
    while ba._base is not None:
        ba = ba._base
    bb = b
    while bb._base is not None:
        bb = bb._base
    return ba is bb


def _is_raw_stream_capturing(dev_idx: int, raw_stream: int) -> bool:
    """Query whether the specific CUDA stream ``(dev_idx, raw_stream)`` is actively capturing."""
    try:
        ext_s = torch.cuda.ExternalStream(int(raw_stream), device=torch.device("cuda", int(dev_idx)))
        with torch.cuda.device(int(dev_idx)), torch.cuda.stream(ext_s):
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _cuda_stream_capture_id(raw_stream: int) -> int:
    """Query CUDA's unique 64-bit capture session ID for ``raw_stream`` (0 if not capturing / unavailable)."""
    global _CUDA_DRIVER_GET_CAP_INFO, _CUDA_DRIVER_PROBED
    fn = _CUDA_DRIVER_GET_CAP_INFO
    if fn is None:
        if not _CUDA_DRIVER_PROBED:
            found_fn: Any = None
            for lib_name in ("libcuda.so.1", "libcuda.so"):
                try:
                    lib = ctypes.CDLL(lib_name)
                    cand = getattr(lib, "cuStreamGetCaptureInfo", None)
                    if cand is not None:
                        cand.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)]
                        cand.restype = ctypes.c_int
                        found_fn = cand
                        break
                except Exception:
                    continue
            # Publish function pointer BEFORE setting _CUDA_DRIVER_PROBED so re-entrant/concurrent
            # callers during first probe never observe PROBED=True with fn=None.
            if found_fn is not None:
                _CUDA_DRIVER_GET_CAP_INFO = found_fn
            _CUDA_DRIVER_PROBED = True
        # Always reload after checking _CUDA_DRIVER_PROBED so a nested probe finishing between
        # reading fn=None and checking _CUDA_DRIVER_PROBED never leaves a stale local fn=None.
        fn = _CUDA_DRIVER_GET_CAP_INFO
    if fn is None:
        return 0
    try:
        status = ctypes.c_int(0)
        cap_id = ctypes.c_uint64(0)
        rc = int(fn(ctypes.c_void_p(int(raw_stream)), ctypes.byref(status), ctypes.byref(cap_id)))
        if rc == 0 and status.value == 1:
            return int(cap_id.value)
    except Exception:
        pass
    return 0


def _resolve_active_capture_graphs(
    state: Dict[str, Any], t_dev: int, t_stream: int, cap_id: int = 0
) -> Tuple[list[Any], Any, int]:
    """Resolve active CUDAGraph object(s) matching ``(t_dev, t_stream, cap_id)``, zero-byte storage, and resolved cap_id."""
    targets_g: list[Any] = []
    if cap_id == 0:
        cap_id = _cuda_stream_capture_id(t_stream)
    with state["lock"]:
        if cap_id > 0:
            cid_ref = state["cap_id_to_graph"].get(cap_id)
            if cid_ref is not None:
                cand_g = cid_ref()
                if cand_g is not None:
                    targets_g.append(cand_g)
                else:
                    state["cap_id_to_graph"].pop(cap_id, None)
        active_tokens = state["active_tokens"]
        stack = getattr(state["tls"], "stack", None)
        if stack:
            stack[:] = [item for item in stack if item[3] in active_tokens and item[0]() is not None]
            if not targets_g:
                for cand_ref, cand_dev, cand_stream, _ in reversed(stack):
                    cand_g = cand_ref()
                    if cand_g is not None and cand_dev == t_dev and cand_stream == t_stream:
                        targets_g.append(cand_g)
                        break
        active_dev = state["active_by_dev"].get(t_dev)
        if active_dev:
            active_dev[:] = [item for item in active_dev if item[2] in active_tokens and item[0]() is not None]
            if not active_dev:
                state["active_by_dev"].pop(t_dev, None)
                active_dev = None
        if not targets_g and active_dev:
            for cand_ref, cand_stream, _ in reversed(active_dev):
                cand_g = cand_ref()
                if cand_g is not None and cand_stream == t_stream:
                    targets_g.append(cand_g)
                    break
        if not targets_g and stack and cap_id == 0:
            for cand_ref, cand_dev, _, _ in reversed(stack):
                cand_g = cand_ref()
                if cand_g is not None and cand_dev == t_dev:
                    targets_g.append(cand_g)
        if not targets_g and active_dev and cap_id == 0:
            for cand_ref, _, _ in active_dev:
                cand_g = cand_ref()
                if cand_g is not None:
                    targets_g.append(cand_g)
        zero_st = state["zero_storages"].get(t_dev)
    return targets_g, zero_st, cap_id


def _get_active_capture_replay_cnts(device: torch.device, *, _dev_ready: bool = False) -> Tuple[List[int], ...]:
    """Snapshot mutable replay-counter cells for any CUDAGraph actively capturing on ``device``."""
    state = _CG_REPLAY_STATE
    if state is None or not state["active_by_dev"] or getattr(_CAPTURE_SUPPRESS_TLS, "depth", 0) > 0:
        return ()
    if device.type != "cuda" or not _is_cuda_stream_capturing(device, _dev_ready=_dev_ready):
        return ()
    t_dev = device.index if device.index is not None else _CUDA_GET_DEVICE()
    t_stream = (
        int(_CUDA_GET_RAW_STREAM(t_dev))
        if callable(_CUDA_GET_RAW_STREAM)
        else int(torch.cuda.current_stream(device).cuda_stream)
    )
    targets_g, _, _ = _resolve_active_capture_graphs(state, t_dev, t_stream)
    if not targets_g:
        return ()
    cnts: list[List[int]] = []
    with state["lock"]:
        graph_records = state["graph_records"]
        for g in targets_g:
            entry = graph_records.get(id(g))
            if entry is not None and entry[0]() is g:
                cnts.append(entry[3])
    return tuple(cnts)


def _align_bytes_copy_raw(t: Tensor) -> Tensor:
    """Raw no-grad 1-byte uint8 copy of a misaligned multi-byte tensor."""
    el = max(1, int(t.element_size()))
    was_neg = bool(t.is_neg())
    base = torch._neg_view(t) if was_neg else t
    b_shape = (*base.shape, el)
    b_stride = (*(int(s) * el for s in base.stride()), 1)
    b_off = int(base.storage_offset()) * el
    with torch.no_grad():
        u8 = torch.empty((0,), dtype=torch.uint8, device=base.device).set_(
            base.untyped_storage(), b_off, b_shape, b_stride
        )
        aligned_u8 = u8.contiguous()
        if (aligned_u8.data_ptr() % el) != 0:
            aligned_u8 = aligned_u8.clone()
        out = aligned_u8.reshape(-1).view(base.dtype).reshape(base.shape)
        if was_neg:
            out = -out
    return out


class _AlignBytesCopyFunc(torch.autograd.Function):
    """Align a misaligned multi-byte tensor via byte copies while preserving arbitrary-order AD edges."""

    @staticmethod
    def forward(ctx, t: Tensor) -> Tensor:
        out = _align_bytes_copy_raw(t)
        if out.is_cuda and _is_cuda_stream_capturing(out.device):
            _record_graph_mutated_tensor(out, fresh=True)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        return grad_out


def _align_bytes_copy(t: Tensor) -> Tensor:
    """Copy a misaligned multi-byte tensor via a 1-byte uint8 view to avoid unaligned GPU element loads."""
    el = max(1, int(t.element_size()))
    if el <= 1 or t.numel() == 0 or (t.data_ptr() % el) == 0:
        return t
    if torch.is_grad_enabled() and t.requires_grad:
        return _AlignBytesCopyFunc.apply(t)
    return _align_bytes_copy_raw(t)


def _normalize_unpacked_saved(t: Tensor, dev: torch.device) -> Tensor:
    """Ensure a tensor recovered from ``ctx.saved_tensors`` (possibly via ``saved_tensors_hooks``) is contiguous, resolved, aligned, and on ``dev``."""
    el = max(1, int(t.element_size()))
    if not t.is_neg() and t.is_contiguous() and t.device == dev and (t.data_ptr() % el) == 0:
        return t
    if t.numel() == 0:
        # Preserve higher-order AD edges on empty tensors (including lazy torch._neg_view(empty)).
        out = t.clone() if t.is_neg() else t
        if out.device != dev:
            out = out.to(device=dev)
        if not out.is_contiguous():
            out = out.contiguous()
        return out
    out = _align_bytes_copy(t) if (el > 1 and (t.data_ptr() % el) != 0) else t
    out = _to_contiguous_resolved(out)
    if out.device != dev:
        out = out.to(device=dev)
    if (out.data_ptr() % el) != 0:
        out = _align_bytes_copy(out)
    if not out.is_contiguous():
        out = out.contiguous()
    return out


class _UnregCaptureGuard:
    """Tracks replay count for an autograd node captured outside wrapped ``CUDAGraph.capture_begin``."""

    __slots__ = (
        "bound_cnt",
        "unreg_snap",
        "cap_id",
        "dev",
        "stream",
        "not_owner_gids",
        "capture_closed",
        "tripped",
        "__weakref__",
    )

    def __init__(
        self,
        unreg_snap: Dict[int, int],
        cap_id: int = 0,
        dev: Optional[int] = None,
        stream: Optional[int] = None,
    ) -> None:
        self.bound_cnt: Optional[List[int]] = None
        self.unreg_snap: Dict[int, int] = unreg_snap
        self.cap_id: int = cap_id
        self.dev: Optional[int] = dev
        self.stream: Optional[int] = stream
        self.not_owner_gids: set[int] = set()
        self.capture_closed: bool = False
        self.tripped: bool = False


def _is_unreg_guard_still_capturing(guard: _UnregCaptureGuard) -> bool:
    """Return True iff the unregistered capture that created ``guard`` is still actively open."""
    if guard.capture_closed or guard.stream is None:
        return False
    still_open = False
    if guard.cap_id > 0:
        still_open = _cuda_stream_capture_id(guard.stream) == guard.cap_id
    elif guard.dev is not None:
        still_open = _is_raw_stream_capturing(guard.dev, guard.stream)
    if not still_open:
        guard.capture_closed = True
    return still_open


class _AttachGradSourceFunc(torch.autograd.Function):
    """Return bit-exact ``value`` while preserving identity gradient flow to ``grad_src`` for higher-order AD."""

    @staticmethod
    def forward(ctx, grad_src: Tensor, value: Tensor) -> Tensor:
        res = value.clone()
        if res.is_cuda and _is_cuda_stream_capturing(res.device):
            _record_graph_mutated_tensor(res, fresh=True)
        return res

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        return grad_out, None


def _matches_view_fp(t: Tensor, fp: Optional[Tuple[Any, ...]]) -> bool:
    """Return True if ``t`` points to the exact CUDA view & storage described by ``fp``."""
    if fp is None or type(t) is not Tensor or not t.is_cuda:
        return False
    d_idx, dtype, shape, stride, data_ptr, st_ptr, st_nb, is_neg = fp
    t_dev_idx = t.device.index if t.device.index is not None else _CUDA_GET_DEVICE()
    if (
        t_dev_idx != d_idx
        or t.dtype != dtype
        or tuple(t.shape) != shape
        or tuple(t.stride()) != stride
        or bool(t.is_neg()) != is_neg
        or int(t.data_ptr()) != data_ptr
    ):
        return False
    try:
        st = t.untyped_storage()
        return int(st.data_ptr()) == st_ptr and int(st.nbytes()) == st_nb
    except Exception:
        return False


_PACKED_EXACT_METADATA_TYPES = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        str,
        bytes,
        bytearray,
        torch.device,
        torch.dtype,
        torch.Size,
        torch.layout,
        torch.memory_format,
    }
)


def _tensor_storage_overlaps_fp(t: Tensor, view_fp: Tuple[Any, ...]) -> bool:
    """Return True if exact-type CUDA ``Tensor`` ``t`` overlaps the storage described by ``view_fp``."""
    if not t.is_cuda:
        return False
    d_idx = view_fp[0]
    p_dev = t.device.index if t.device.index is not None else _CUDA_GET_DEVICE()
    if p_dev != d_idx:
        return False
    st_ptr, st_nb = int(view_fp[5]), int(view_fp[6])
    if st_nb <= 0:
        return False
    try:
        pst = t.untyped_storage()
        p_ptr, p_nb = int(pst.data_ptr()), int(pst.nbytes())
        if p_nb <= 0:
            return False
        return (p_ptr < (st_ptr + st_nb)) and (st_ptr < (p_ptr + p_nb))
    except Exception:
        return True


def _packed_is_proven_independent(
    packed_obj: Any,
    view_fp: Optional[Tuple[Any, ...]],
    *,
    _depth: int = 0,
    _seen: Optional[set[int]] = None,
) -> bool:
    """Return True ONLY when ``packed_obj`` is provably an independent copy (e.g., ``save_on_cpu()`` or clone).

    Inspects STRICT exact built-in types only (``Tensor``, ``tuple``, ``list``, ``dict``, and exact
    metadata scalars) via C-level type checks and built-in iterators — NEVER invokes user-overridable
    ``__iter__``, ``items``, descriptors, or attribute access under locks (P0 #10), and fails closed
    (returns False -> takes snapshot) for opaque registry keys/strings or mixed alias pairs (P0 #8).
    """
    if view_fp is None:
        return False

    def _scan(obj: Any, depth: int, seen: set[int]) -> Tuple[bool, bool]:
        # Returns (all_safe, has_independent_tensor)
        cls = type(obj)
        if cls is Tensor:
            if obj.numel() == 0:
                return (True, False)
            if _tensor_storage_overlaps_fp(obj, view_fp):
                return (False, False)
            return (True, True)
        if cls in _PACKED_EXACT_METADATA_TYPES:
            return (True, False)
        if depth >= 8:
            return (False, False)
        oid = id(obj)
        if oid in seen:
            return (True, False)
        seen.add(oid)
        if cls is tuple:
            has_t = False
            for it in tuple.__iter__(obj):
                ok, ht = _scan(it, depth + 1, seen)
                if not ok:
                    return (False, False)
                has_t = has_t or ht
            return (True, has_t)
        if cls is list:
            has_t = False
            for it in list.__iter__(obj):
                ok, ht = _scan(it, depth + 1, seen)
                if not ok:
                    return (False, False)
                has_t = has_t or ht
            return (True, has_t)
        if cls is dict:
            has_t = False
            for k, v in dict.items(obj):
                ok_k, ht_k = _scan(k, depth + 1, seen)
                if not ok_k:
                    return (False, False)
                ok_v, ht_v = _scan(v, depth + 1, seen)
                if not ok_v:
                    return (False, False)
                has_t = has_t or ht_k or ht_v
            return (True, has_t)
        return (False, False)

    ok, has_indep_tensor = _scan(packed_obj, _depth, set() if _seen is None else _seen)
    return ok and has_indep_tensor


def _compute_tensor_bit_digest(t: Optional[Tensor]) -> Optional[Tensor]:
    """Compute a deterministic 128-bit GPU bit-digest ``int32[4]`` of ``t`` with zero host sync."""
    if t is None or not isinstance(t, Tensor) or not t.is_cuda or t.numel() == 0:
        return None
    dev = t.device
    with torch.inference_mode(False), torch.no_grad(), _maybe_cuda_device(dev), _suppress_internal_capture_recording():
        el = max(1, int(t.element_size()))
        tc = _align_bytes_copy_raw(t) if (el > 1 and (t.data_ptr() % el) != 0) else t
        tc = _to_contiguous_resolved(tc)
        flat = tc.reshape(-1)
        if flat.stride(0) != 1:
            flat = flat.as_strided((flat.numel(),), (1,), flat.storage_offset())
        u8 = flat.view(torch.uint8)
        nbytes = int(u8.numel())
        if nbytes <= 0:
            return None
        out = torch.zeros((4,), dtype=torch.int32, device=dev)
        if triton is not None:
            block = 4096
            total_blocks = (nbytes + block - 1) // block
            grid_x = total_blocks if total_blocks < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
            _triton_launch_1d(
                _byte_digest_128_kernel,
                grid_x,
                dev,
                None,
                (u8, out, nbytes, total_blocks),
                {"BLOCK": block, "num_warps": 8},
                dev_ready=True,
            )
            return out
        # Pure-PyTorch fallback when Triton is unavailable
        vals = u8.to(torch.int64)
        idx = torch.arange(nbytes, device=dev, dtype=torch.int64)
        m32 = (1 << 32) - 1
        out[0] = (((vals + 0x9E3779B9) ^ (idx * 0x85EBCA6B)).sum() & m32).to(torch.int32)
        out[1] = (((vals + 0x7F4A7C15) ^ (idx * 0xC2B2AE35)).sum() & m32).to(torch.int32)
        out[2] = (((vals + 0xB5297A4D) ^ ((idx + 1) * 0x68E31DA4)).sum() & m32).to(torch.int32)
        out[3] = (((vals + 0x1B56C4E9) ^ ((idx + 7) * 0x165667B1)).sum() & m32).to(torch.int32)
        return out


def _select_hook_snap_or_unpacked(
    t_u: Tensor,
    snap: Tensor,
    fwd_digest: Optional[Tensor],
    snap_digest: Optional[Tensor],
    dev: torch.device,
    bwd_capturing: bool,
    grad_mode: bool,
) -> Tensor:
    """Choose ``snap`` iff its pre-replay content matches the forward digest (zero host sync, P0 #8)."""
    if fwd_digest is not None and snap_digest is not None:
        if bwd_capturing:
            _pin_tensors_to_active_capture(dev, (snap, snap_digest, fwd_digest))
        with torch.no_grad(), _maybe_cuda_device(dev), _suppress_internal_capture_recording():
            use_snap = (snap_digest == fwd_digest).all()
            el = max(1, int(t_u.element_size()))
            t_u_v = _align_bytes_copy_raw(t_u) if (el > 1 and (t_u.data_ptr() % el) != 0) else t_u
            t_u_v = _to_contiguous_resolved(t_u_v)
            snap_v = snap if snap.shape == t_u_v.shape else snap.reshape(t_u_v.shape)
            chosen = torch.where(use_snap, snap_v, t_u_v)
        if grad_mode and t_u.requires_grad:
            return _AttachGradSourceFunc.apply(t_u, chosen)
        return chosen
    if grad_mode and t_u.requires_grad:
        return _AttachGradSourceFunc.apply(t_u, snap)
    return snap


def _reconstruct_view_from_base(
    base: Tensor,
    shape: Tuple[int, ...],
    stride: Tuple[int, ...],
    off: int,
    dtype: torch.dtype,
    is_neg: bool,
) -> Optional[Tensor]:
    """Reconstruct a view of ``base`` via pure view ops so it shares ``base``'s exact ``VariableVersion``."""
    try:
        with torch.inference_mode(False), torch.no_grad():
            st = base.untyped_storage()
            st_nb = int(st.nbytes())
            if st_nb <= 0 and int(math.prod(shape)) > 0:
                return None
            base_pos = torch._neg_view(base) if base.is_neg() else base
            if base_pos.dtype == dtype:
                v = base_pos.as_strided(shape, stride, off)
            else:
                b_el = max(1, int(base_pos.element_size()))
                d_el = max(1, int(torch.empty((0,), dtype=dtype).element_size()))
                if b_el == d_el:
                    v = base_pos.as_strided(shape, stride, off).view(dtype)
                elif st_nb > 0 and (st_nb % b_el) == 0 and st_nb >= d_el:
                    flat_u8 = base_pos.as_strided((st_nb // b_el,), (1,), 0).view(torch.uint8)
                    n_d = st_nb // d_el
                    v = flat_u8[: n_d * d_el].view(dtype).as_strided(shape, stride, off)
                else:
                    return None
            return torch._neg_view(v) if is_neg else v
    except Exception:
        return None


def _build_weak_spec(t: Optional[Tensor]) -> Optional[Tuple[Any, ...]]:
    """Build a zero-strong-ref weakref + storage fingerprint tuple for a saved CUDA tensor."""
    if t is None or not t.is_cuda:
        return None
    base = t
    while base._base is not None:
        base = base._base
    try:
        w_t = weakref.ref(t)
    except TypeError:
        w_t = None
    try:
        w_base = weakref.ref(base) if base is not t else None
    except TypeError:
        w_base = None
    view_fp: Optional[Tuple[Any, ...]] = None
    if t.numel() > 0:
        try:
            st_t = t.untyped_storage()
            st_ptr = int(st_t.data_ptr())
            st_nb = int(st_t.nbytes())
            t_d_idx = t.device.index if t.device.index is not None else _CUDA_GET_DEVICE()
            view_fp = (
                t_d_idx,
                t.dtype,
                tuple(t.shape),
                tuple(t.stride()),
                int(t.data_ptr()),
                st_ptr,
                st_nb,
                bool(t.is_neg()),
            )
        except Exception:
            view_fp = None
    return (
        w_t,
        w_base,
        tuple(t.shape),
        tuple(t.stride()),
        int(t.storage_offset()),
        t.dtype,
        bool(t.is_neg()),
        view_fp,
    )


def _saved_tensors_hooks_active() -> bool:
    fn = _TOP_SAVED_HOOKS_FN
    if callable(fn):
        try:
            return fn(False) is not None
        except Exception:
            return False
    return False


def _call_autograd_apply(fn_cls: Any, *args: Any) -> Tensor:
    """Invoke ``fn_cls.apply(*args)``."""
    return fn_cls.apply(*args)


class _EagerSavedHolder:
    """Tracks live autograd saved CUDA tensors for pre-``CUDAGraph.replay()`` snapshotting.

    Never retains strong GPU tensor references in steady state: when ``saved_tensors_hooks`` are
    inactive, live tensors are read directly from PyTorch's C++ ``ctx._raw_saved_tensors``
    (``SavedTensor.data``), so C++ ``release_variables()`` frees activations immediately upon
    non-retained ``backward()`` with zero callback overhead. When ``saved_tensors_hooks`` are
    active, only weakrefs (``weak_specs``) and 16-byte bit digests are retained so ``save_on_cpu()``
    pins 0 activation bytes and replays never invoke user ``unpack_hook``s or container methods.
    """

    __slots__ = (
        "tensors",
        "in_flight_tensors",
        "weak_specs",
        "hooks_active",
        "force_snap",
        "fwd_digests",
        "snap_digests",
        "num_saved",
        "fwd_rgen",
        "fwd_vers",
        "fwd_ev",
        "fwd_stream",
        "post_bump_vers",
        "graph_bumped",
        "owner_cnts",
        "owner_guard",
        "is_captured",
        "ctx_ref",
        "bwd_ran",
        "evicted",
        "snap_bundle",
        "__weakref__",
    )

    def __init__(
        self,
        tensors: Optional[Tuple[Optional[Tensor], ...]],
        in_flight_tensors: Optional[Tuple[Optional[Tensor], ...]],
        weak_specs: Optional[Tuple[Optional[Tuple[Any, ...]], ...]],
        hooks_active: bool,
        num_saved: int,
        fwd_rgen: int,
        fwd_vers: Tuple[int, ...],
        fwd_ev: Any,
        fwd_stream: Any,
        owner_cnts: Tuple[List[int], ...],
        owner_guard: Optional[_UnregCaptureGuard],
        is_captured: bool,
        ctx_ref: Any,
    ) -> None:
        self.tensors: Optional[Tuple[Optional[Tensor], ...]] = tensors
        self.in_flight_tensors: Optional[Tuple[Optional[Tensor], ...]] = in_flight_tensors
        self.weak_specs: Optional[Tuple[Optional[Tuple[Any, ...]], ...]] = weak_specs
        self.hooks_active: bool = hooks_active
        self.force_snap: Optional[List[bool]] = None
        self.fwd_digests: Optional[List[Optional[Tensor]]] = None
        self.snap_digests: Optional[Tuple[Optional[Tensor], ...]] = None
        self.num_saved: int = num_saved
        self.fwd_rgen: int = fwd_rgen
        self.fwd_vers: Tuple[int, ...] = fwd_vers
        self.fwd_ev: Any = fwd_ev
        self.fwd_stream: Any = fwd_stream
        self.post_bump_vers: Optional[List[int]] = None
        self.graph_bumped: bool = False
        self.owner_cnts = owner_cnts
        self.owner_guard = owner_guard
        self.is_captured = is_captured
        self.ctx_ref = ctx_ref
        self.bwd_ran: bool = False
        self.evicted: bool = False
        self.snap_bundle: Optional[Tuple[Tuple[Optional[Tensor], ...], Dict[int, Any]]] = None

    @property
    def snaps(self) -> Optional[Tuple[Optional[Tensor], ...]]:
        b = self.snap_bundle
        return None if b is None else b[0]

    def finalize_saved_slots(
        self,
        saved_tuple: Tuple[Optional[Tensor], ...],
        in_flight_orig: Tuple[Optional[Tensor], ...],
    ) -> None:
        """Align holder metadata & any mid-forward snapshots strictly to the tensors saved in ``ctx``."""
        m = len(saved_tuple)
        self.num_saved = m
        bundle = self.snap_bundle
        hooks_on = self.hooks_active
        if bundle is None and not hooks_on and self.post_bump_vers is None and self.ctx_ref is not None:
            # Hot path (normal eager forward with 0 mid-forward replays and no hooks):
            if m == 2 and len(in_flight_orig) == 2 and saved_tuple[0] is in_flight_orig[0] and saved_tuple[1] is in_flight_orig[1]:
                self.in_flight_tensors = None
                return
            fv_new: list[int] = []
            for i in range(m):
                ts = saved_tuple[i]
                if ts is None:
                    fv_new.append(-1)
                else:
                    orig_i = in_flight_orig[i] if i < len(in_flight_orig) else None
                    if orig_i is not None and (ts is orig_i or _shares_version_counter(ts, orig_i)) and i < len(self.fwd_vers):
                        fv_new.append(self.fwd_vers[i])
                    else:
                        fv_new.append(-1 if ts.is_inference() else int(ts._version))
            self.fwd_vers = tuple(fv_new)
            self.in_flight_tensors = None
            return

        old_snaps = bundle[0] if bundle is not None else None
        old_evs = bundle[1] if bundle is not None else None
        old_pb = self.post_bump_vers
        old_force = self.force_snap
        old_sd = self.snap_digests
        new_fv: list[int] = []
        new_ws: list[Optional[Tuple[Any, ...]]] = []
        new_snaps: list[Optional[Tensor]] = []
        new_pb: list[int] = []
        new_force: list[bool] = []
        new_fd: list[Optional[Tensor]] = []
        new_sd: list[Optional[Tensor]] = []
        any_snap = False
        any_force = False
        any_fd = False
        any_sd = False

        for i in range(m):
            ts = saved_tuple[i]
            if ts is None:
                new_fv.append(-1)
                new_ws.append(None)
                new_snaps.append(None)
                new_pb.append(-1)
                new_force.append(False)
                new_fd.append(None)
                new_sd.append(None)
                continue
            orig_i = in_flight_orig[i] if i < len(in_flight_orig) else None
            same_ver = orig_i is not None and _shares_version_counter(ts, orig_i)
            if same_ver:
                fv_i = self.fwd_vers[i] if i < len(self.fwd_vers) else (-1 if ts.is_inference() else int(ts._version))
                sn_i = old_snaps[i] if (old_snaps is not None and i < len(old_snaps)) else None
                pb_i = old_pb[i] if (old_pb is not None and i < len(old_pb)) else fv_i
                fo_i = bool(old_force[i]) if (old_force is not None and i < len(old_force)) else False
                sd_i = old_sd[i] if (old_sd is not None and i < len(old_sd)) else None
                if hooks_on and not self.is_captured and ts.is_cuda and ts.numel() > 0:
                    dig_src = sn_i if sn_i is not None else ts
                    fd_i = _compute_tensor_bit_digest(dig_src)
                    if sn_i is not None and sd_i is None:
                        sd_i = fd_i
                else:
                    fd_i = None
            else:
                # Fresh private tensor produced during the final consistent forward iteration
                # (e.g., non-contiguous copy x_2d, g13, preact, or private cu_i32 clone).
                fv_i = -1 if ts.is_inference() else int(ts._version)
                sn_i = None
                pb_i = fv_i
                fo_i = False
                sd_i = None
                fd_i = _compute_tensor_bit_digest(ts) if (hooks_on and not self.is_captured and ts.is_cuda and ts.numel() > 0) else None
            new_fv.append(fv_i)
            new_ws.append(_build_weak_spec(ts) if hooks_on else None)
            new_snaps.append(sn_i)
            new_pb.append(pb_i)
            new_force.append(fo_i)
            new_fd.append(fd_i)
            new_sd.append(sd_i)
            if sn_i is not None:
                any_snap = True
            if fo_i:
                any_force = True
            if fd_i is not None:
                any_fd = True
            if sd_i is not None:
                any_sd = True

        self.fwd_vers = tuple(new_fv)
        self.weak_specs = tuple(new_ws) if hooks_on else None
        self.fwd_digests = new_fd if any_fd else None
        if old_pb is not None:
            self.post_bump_vers = new_pb
        if any_snap and old_evs is not None:
            self.snap_bundle = (tuple(new_snaps), old_evs)
            self.force_snap = new_force if any_force else None
            self.snap_digests = tuple(new_sd) if any_sd else None
        else:
            self.snap_bundle = None
            self.force_snap = None
            self.snap_digests = None
        if not hooks_on and self.ctx_ref is None:
            self.tensors = saved_tuple
        else:
            self.tensors = None
        self.in_flight_tensors = None

    def resolve_live_tensors(self) -> Optional[Tuple[Optional[Tensor], ...]]:
        if self.in_flight_tensors is not None:
            return self.in_flight_tensors
        if self.tensors is not None:
            return self.tensors
        if not self.hooks_active:
            ref = self.ctx_ref
            if ref is None:
                return None
            ctx_obj = ref()
            if ctx_obj is None:
                return None
            try:
                raw = ctx_obj._raw_saved_tensors
            except RuntimeError as exc:
                msg = str(exc)
                if "already been freed" in msg or "second time" in msg:
                    self.clear_refs()
                return None
            except Exception:
                return None
            if raw:
                resolved_raw: list[Optional[Tensor]] = []
                any_raw = False
                for sv in raw:
                    t = getattr(sv, "data", None)
                    if isinstance(t, Tensor) and t.is_cuda:
                        resolved_raw.append(t)
                        any_raw = True
                    else:
                        resolved_raw.append(None)
                return tuple(resolved_raw) if any_raw else None
            to_save = getattr(ctx_obj, "to_save", None)
            if to_save is not None:
                resolved_ts: list[Optional[Tensor]] = []
                any_ts = False
                for t in to_save:
                    if isinstance(t, Tensor) and t.is_cuda:
                        resolved_ts.append(t)
                        any_ts = True
                    else:
                        resolved_ts.append(None)
                return tuple(resolved_ts) if any_ts else None
            return None
        specs = self.weak_specs
        if specs is None:
            return None
        raw_ctx: Optional[Tuple[Any, ...]] = None
        raw_loaded = False
        resolved: list[Optional[Tensor]] = []
        any_live = False
        for idx, spec in enumerate(specs):
            if spec is None:
                resolved.append(None)
                continue
            w_t, w_base, shape, stride, off, dtype, is_neg = spec[:7]
            view_fp = spec[7] if len(spec) > 7 else None
            t = w_t() if w_t is not None else None
            # P0 #9: Try w_base BEFORE raw_ctx so a deleted view with a live base reconstructs via
            # pure as_strided (preserving base's exact VariableVersion counter!) instead of picking
            # an independently versioned set_() alias from ctx._raw_saved_tensors[idx].data!
            if t is None and w_base is not None:
                base = w_base()
                if base is not None and base.is_cuda:
                    t = _reconstruct_view_from_base(base, shape, stride, off, dtype, is_neg)
            if t is None and view_fp is not None:
                if not raw_loaded:
                    raw_loaded = True
                    ref = self.ctx_ref
                    ctx_obj = ref() if ref is not None else None
                    if ctx_obj is not None:
                        try:
                            raw_ctx = ctx_obj._raw_saved_tensors
                        except RuntimeError as exc:
                            msg = str(exc)
                            if "already been freed" in msg or "second time" in msg:
                                self.clear_refs()
                                return None
                            raw_ctx = None
                        except Exception:
                            raw_ctx = None
                if raw_ctx is not None and idx < len(raw_ctx):
                    cand = getattr(raw_ctx[idx], "data", None)
                    if type(cand) is Tensor and _matches_view_fp(cand, view_fp):
                        t = cand
            if t is not None and t.is_cuda:
                resolved.append(t)
                any_live = True
            else:
                resolved.append(None)
        return tuple(resolved) if any_live else None

    def is_ctx_released(self) -> bool:
        if not self.bwd_ran:
            return False
        ref = self.ctx_ref
        if ref is None:
            return True
        ctx_obj = ref()
        if ctx_obj is None:
            return True
        # Probe ``_raw_saved_tensors`` (never invokes user ``unpack_hook`` and never raises on version mismatch!).
        try:
            _ = ctx_obj._raw_saved_tensors
            return False
        except RuntimeError as exc:
            msg = str(exc)
            return ("already been freed" in msg) or ("second time" in msg)
        except Exception:
            return False

    def clear_refs(self) -> None:
        self.tensors = None
        self.in_flight_tensors = None
        self.weak_specs = None
        self.force_snap = None
        self.fwd_digests = None
        self.snap_digests = None
        self.snap_bundle = None
        self.fwd_ev = None
        self.fwd_stream = None
        self.ctx_ref = None
        self.evicted = True

    def release_if_freed(self) -> None:
        if self.evicted:
            return
        # Fast no-op when holder owns zero GPU tensor refs (avoids raising C++ RuntimeError on every eager backward).
        if self.snap_bundle is None and self.tensors is None and self.fwd_digests is None:
            return
        if self.is_ctx_released():
            lock = _CG_SNAP_LOCK
            if lock is not None:
                with lock:
                    self.clear_refs()
            else:
                self.clear_refs()


def _same_tensor_view(a: Tensor, b: Tensor) -> bool:
    """Return True if ``a`` and ``b`` point to the exact same CUDA tensor view & storage."""
    if a is b:
        return True
    if (
        not a.is_cuda
        or not b.is_cuda
        or a.device != b.device
        or a.dtype != b.dtype
        or a.shape != b.shape
        or a.stride() != b.stride()
        or a.is_neg() != b.is_neg()
        or int(a.data_ptr()) != int(b.data_ptr())
    ):
        return False
    try:
        sa = a.untyped_storage()
        sb = b.untyped_storage()
        return int(sa.data_ptr()) == int(sb.data_ptr()) and int(sa.nbytes()) == int(sb.nbytes())
    except Exception:
        return False


def _register_eager_saved_holder(
    ctx: Any,
    tensors: Tuple[Optional[Tensor], ...],
    *,
    owner_cnts: Tuple[List[int], ...] = (),
    owner_guard: Optional[_UnregCaptureGuard] = None,
    is_captured: bool = False,
    dev: Optional[torch.device] = None,
    keep_in_flight: bool = False,
) -> Optional[_EagerSavedHolder]:
    """Register live saved CUDA tensors so any intervening ``CUDAGraph.replay()`` snapshots them first."""
    holders = _CG_EAGER_HOLDERS
    if holders is None:
        return None
    try:
        ctx_ref = weakref.ref(ctx)
    except TypeError:
        ctx_ref = None
    hooks_on = _saved_tensors_hooks_active()
    n_saved = len(tensors)
    fwd_rgen = int(_CG_REPLAY_GEN[0])
    if n_saved == 2:
        t0, t1 = tensors
        fwd_vers: Tuple[int, ...] = (
            (-1 if (t0 is None or t0.is_inference()) else int(t0._version)),
            (-1 if (t1 is None or t1.is_inference()) else int(t1._version)),
        )
    else:
        fv_list: list[int] = []
        for t in tensors:
            fv_list.append(-1 if (t is None or t.is_inference()) else int(t._version))
        fwd_vers = tuple(fv_list)
    # Record producer stream (0 CUDA calls / 0 event allocs on hot path); cross-stream replays
    # record a fresh completion event on ``fwd_stream`` (or capture_begin / active capture pre-records ``fwd_ev``).
    fwd_ev: Any = None
    fwd_stream: Any = None
    if not is_captured:
        ev_dev = dev
        if ev_dev is None:
            for t in tensors:
                if t is not None and t.is_cuda:
                    ev_dev = t.device
                    break
        if ev_dev is not None and ev_dev.type == "cuda":
            try:
                d_idx = ev_dev.index if ev_dev.index is not None else _CUDA_GET_DEVICE()
                raw_s = int(_CUDA_GET_RAW_STREAM(d_idx)) if callable(_CUDA_GET_RAW_STREAM) else -1
                def_s = _DEFAULT_RAW_STREAM_BY_DEV.get(d_idx)
                if def_s is None:
                    def_s = int(torch.cuda.default_stream(ev_dev).cuda_stream)
                    _DEFAULT_RAW_STREAM_BY_DEV[d_idx] = def_s
                if raw_s == def_s:
                    fwd_stream = (d_idx, def_s, None)
                    cur_s_obj = None
                else:
                    cur_s_obj = torch.cuda.current_stream(ev_dev)
                    fwd_stream = (d_idx, int(cur_s_obj.cuda_stream), cur_s_obj)
                if _CG_PRE_CAP_DEPTH[0] > 0 or (_CG_ACTIVE_BY_DEV and bool(_CG_ACTIVE_BY_DEV.get(d_idx))):
                    fwd_ev = torch.cuda.Event()
                    fwd_ev.record(cur_s_obj if cur_s_obj is not None else torch.cuda.default_stream(ev_dev))
            except Exception:
                fwd_stream = None
                fwd_ev = None
    in_flight = tensors if keep_in_flight else None
    if hooks_on:
        # Never hold strong GPU references after forward returns when saved_tensors_hooks (e.g. save_on_cpu) is active!
        specs = tuple(_build_weak_spec(t) for t in tensors)
        if not keep_in_flight and all(sp is None for sp in specs):
            return None
        holder = _EagerSavedHolder(
            None,
            in_flight,
            specs,
            True,
            n_saved,
            fwd_rgen,
            fwd_vers,
            fwd_ev,
            fwd_stream,
            owner_cnts,
            owner_guard,
            is_captured,
            ctx_ref,
        )
    else:
        # Zero strong GPU tensor references after forward: ``resolve_live_tensors()`` reads ``ctx._raw_saved_tensors``
        # directly (falling back to ``tensors`` only if ``ctx_ref`` cannot be weakref'd).
        holder = _EagerSavedHolder(
            (tensors if ctx_ref is None else None),
            in_flight,
            None,
            False,
            n_saved,
            fwd_rgen,
            fwd_vers,
            fwd_ev,
            fwd_stream,
            owner_cnts,
            owner_guard,
            is_captured,
            ctx_ref,
        )
    wref = weakref.ref(holder)
    snap_lock = _CG_SNAP_LOCK
    if snap_lock is not None:
        with snap_lock:
            if isinstance(holders, list):
                holders.append(wref)
                thresh = _CG_EAGER_PRUNE_THRESH
                if thresh is not None and len(holders) >= thresh[0]:
                    prune_fn = _CG_EAGER_PRUNE
                    if prune_fn is not None:
                        prune_fn()
            elif isinstance(holders, collections.deque):
                holders.append(wref)
            else:
                holders.add(wref)
    else:
        if isinstance(holders, list):
            holders.append(wref)
        elif isinstance(holders, collections.deque):
            holders.append(wref)
        else:
            holders.add(wref)
    return holder


def _refresh_holder_pre_cap_ev(holder: Optional[_EagerSavedHolder], dev: torch.device) -> None:
    """Record a post-GEMM completion event when ``capture_begin`` or an active relaxed capture exists on ``dev``."""
    if holder is None or (_CG_PRE_CAP_DEPTH[0] <= 0 and not _CG_ACTIVE_BY_DEV) or dev.type != "cuda":
        return
    d_idx = dev.index if dev.index is not None else _CUDA_GET_DEVICE()
    if _CG_PRE_CAP_DEPTH[0] <= 0 and not _CG_ACTIVE_BY_DEV.get(d_idx):
        return
    try:
        if not _is_cuda_stream_capturing(dev):
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            holder.fwd_ev = ev
    except Exception:
        pass


def _snapshot_holder_if_replay_pending(holder: Optional[_EagerSavedHolder]) -> None:
    """If an enclosing ``CUDAGraph.replay()`` is about to launch on this thread (P0 #3), snapshot ``holder`` now."""
    if holder is None or not _CG_PRE_REPLAY_STACK:
        return
    fn = _CG_SNAPSHOT_PENDING_HOLDER
    if fn is not None:
        fn(holder)


def _mark_holder_bwd_done(holder: Optional[_EagerSavedHolder]) -> None:
    if holder is None:
        return
    holder.bwd_ran = True
    # P1 #5: Always queue post-backward release callback onto the active backward GraphTask so even a
    # node post-hook that delegates replay to a worker thread frees late snapshots before backward returns.
    try:
        torch.autograd.graph.queue_callback(holder.release_if_freed)
    except Exception:
        pass


def _pin_tensors_to_active_capture(
    dev: torch.device,
    tensors: Tuple[Optional[Tensor], ...],
    *,
    wait_events: Optional[Dict[int, Any]] = None,
) -> None:
    """Keep internal operand/snapshot buffers (and their completion events) alive for the capturing CUDA Graph."""
    state = _CG_REPLAY_STATE
    if state is None or dev.type != "cuda":
        return
    live_t = tuple(t for t in tensors if isinstance(t, Tensor) and t.is_cuda and t.numel() > 0)
    ev_items: Tuple[Tuple[int, Any], ...] = (
        tuple((int(d_k), ev_v) for d_k, ev_v in wait_events.items() if ev_v is not None)
        if wait_events
        else ()
    )
    if not live_t and not ev_items:
        return
    t_dev = dev.index if dev.index is not None else _CUDA_GET_DEVICE()
    t_stream = (
        int(_CUDA_GET_RAW_STREAM(t_dev))
        if callable(_CUDA_GET_RAW_STREAM)
        else int(torch.cuda.current_stream(dev).cuda_stream)
    )
    cap_id = _cuda_stream_capture_id(t_stream)
    targets_g, _, cap_id = _resolve_active_capture_graphs(state, t_dev, t_stream, cap_id=cap_id)
    with state["lock"]:
        if targets_g:
            if live_t:
                pinned_map = state.setdefault("graph_pinned_snaps", {})
                for g in targets_g:
                    pinned_map.setdefault(id(g), []).append(live_t)
            if ev_items:
                ev_map = state.setdefault("graph_pinned_wait_evs", {})
                for g in targets_g:
                    ev_map.setdefault(id(g), []).extend(ev_items)
        else:
            if live_t:
                state.setdefault("unreg_pinned_snaps", []).append((t_dev, t_stream, cap_id, live_t))
            if ev_items:
                state.setdefault("unreg_pinned_wait_evs", []).append((t_dev, t_stream, cap_id, ev_items))


def _wait_and_record_snap_events(
    events: Optional[Dict[int, Any]],
    snaps: Tuple[Optional[Tensor], ...],
    dev: torch.device,
    *,
    is_capturing: Optional[bool] = None,
) -> None:
    if dev.type != "cuda":
        return
    d_idx = dev.index if dev.index is not None else _CUDA_GET_DEVICE()
    cap = is_capturing if is_capturing is not None else _is_cuda_stream_capturing(dev)
    cur_s = torch.cuda.current_stream(dev)
    if events and not cap:
        ev = events.get(d_idx)
        if ev is not None:
            try:
                cur_s.wait_event(ev)
            except Exception:
                pass
        cur_d = _CUDA_GET_DEVICE()
        if cur_d != d_idx and ev is not None and not _is_cuda_stream_capturing(torch.device("cuda", cur_d)):
            try:
                torch.cuda.current_stream(cur_d).wait_event(ev)
            except Exception:
                pass
    for snap in snaps:
        if snap is not None and snap.is_cuda:
            try:
                snap.record_stream(cur_s)
            except Exception:
                pass


def _upgrade_bwd_operands_from_holder(
    holder: Optional[_EagerSavedHolder],
    vals: Tuple[Optional[Tensor], ...],
    dev: torch.device,
    bwd_capturing: bool,
    *,
    grad_mode: bool = False,
) -> Tuple[Optional[Tensor], ...]:
    """Pin captured backward operands (P0 #16) and upgrade live operands to pre-replay snapshots under ``snap_lock``."""
    if bwd_capturing:
        _pin_tensors_to_active_capture(dev, vals)
    if holder is None or holder.snap_bundle is None:
        return vals
    snaps, events = holder.snap_bundle
    _wait_and_record_snap_events(events, snaps, dev, is_capturing=bwd_capturing)
    if bwd_capturing:
        _pin_tensors_to_active_capture(dev, snaps, wait_events=events)
    force_snap = holder.force_snap
    weak_specs = holder.weak_specs
    fwd_digests = holder.fwd_digests
    snap_digests = holder.snap_digests
    out_list: list[Optional[Tensor]] = []
    changed = False
    for idx, cur_val in enumerate(vals):
        snap = snaps[idx] if idx < len(snaps) else None
        if cur_val is None or snap is None or cur_val is snap:
            out_list.append(cur_val)
            continue
        is_forced = force_snap is not None and idx < len(force_snap) and force_snap[idx]
        if holder.hooks_active and not is_forced:
            spec = weak_specs[idx] if (weak_specs is not None and idx < len(weak_specs)) else None
            view_fp = spec[7] if (spec is not None and len(spec) > 7) else None
            if view_fp is not None and not _matches_view_fp(cur_val, view_fp):
                out_list.append(cur_val)
                continue
            fd_i = fwd_digests[idx] if (fwd_digests is not None and idx < len(fwd_digests)) else None
            sd_i = snap_digests[idx] if (snap_digests is not None and idx < len(snap_digests)) else None
            changed = True
            out_list.append(
                _select_hook_snap_or_unpacked(cur_val, snap, fd_i, sd_i, dev, bwd_capturing, grad_mode)
            )
            continue
        changed = True
        if grad_mode and cur_val.requires_grad:
            out_list.append(_AttachGradSourceFunc.apply(cur_val, snap))
        else:
            out_list.append(snap)
    return tuple(out_list) if changed else vals


def _unpack_saved_with_holder(
    ctx: Any, holder: Optional[_EagerSavedHolder], dev: torch.device
) -> Tuple[Optional[Tensor], ...]:
    """Unpack ``ctx.saved_tensors`` once while safely applying pre-CUDAGraph-replay snapshots."""
    if holder is None:
        return ctx.saved_tensors
    bundle_pre = holder.snap_bundle
    bwd_capturing: Optional[bool] = None
    if bundle_pre is not None:
        bwd_capturing = dev.type == "cuda" and _is_cuda_stream_capturing(dev)
        snaps_pre, events_pre = bundle_pre
        _wait_and_record_snap_events(events_pre, snaps_pre, dev, is_capturing=bwd_capturing)
        if bwd_capturing:
            _pin_tensors_to_active_capture(dev, snaps_pre, wait_events=events_pre)
    try:
        saved = ctx.saved_tensors
    except RuntimeError as exc:
        # P1 #1: Recover ONLY from PyTorch's exact C++ SavedVariable::unpack version error
        # (zero inner Python traceback frames -> never swallows or retries user unpack_hook exceptions!).
        msg = str(exc)
        tb = exc.__traceback__
        if (
            tb is None
            or tb.tb_next is not None
            or "one of the variables needed for gradient computation has been modified by an inplace operation"
            not in msg.lower()
        ):
            raise
        if bwd_capturing is None:
            bwd_capturing = dev.type == "cuda" and _is_cuda_stream_capturing(dev)
        # P0 #2: Acquire snap_lock and flush any in-progress bump attribution BEFORE checking
        # holder.graph_bumped / post_bump_vers so concurrent/re-entrant unpack never observes a partial bump!
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        with snap_ctx:
            flush_fn = _CG_FLUSH_PENDING_BUMPS
            if flush_fn is not None:
                flush_fn()
            live_tensors = holder.resolve_live_tensors()
            pb_vers = holder.post_bump_vers
            if (
                holder.graph_bumped
                and live_tensors is not None
                and pb_vers is not None
                and len(live_tensors) == len(pb_vers)
            ):
                all_vers_ok = True
                for t_live, expected_v in zip(live_tensors, pb_vers):
                    if t_live is not None:
                        if expected_v == -2 or (expected_v >= 0 and _safe_tensor_version(t_live) != expected_v):
                            all_vers_ok = False
                            break
                if all_vers_ok:
                    bundle = holder.snap_bundle
                    if bundle is not None:
                        snaps, events = bundle
                        _wait_and_record_snap_events(events, snaps, dev, is_capturing=bwd_capturing)
                        if bwd_capturing:
                            _pin_tensors_to_active_capture(dev, snaps, wait_events=events)
                        grad_mode = torch.is_grad_enabled()
                        rec_list: list[Optional[Tensor]] = []
                        for snap, orig in zip(snaps, live_tensors):
                            if snap is not None:
                                if grad_mode and orig is not None and orig.requires_grad:
                                    rec_list.append(_AttachGradSourceFunc.apply(orig, snap))
                                else:
                                    rec_list.append(snap)
                            else:
                                rec_list.append(orig)
                        return tuple(rec_list)
                    return live_tensors
        raise
    bundle = holder.snap_bundle
    if bundle is None:
        return saved
    if bwd_capturing is None:
        bwd_capturing = dev.type == "cuda" and _is_cuda_stream_capturing(dev)
    snaps, events = bundle
    _wait_and_record_snap_events(events, snaps, dev, is_capturing=bwd_capturing)
    if bwd_capturing:
        _pin_tensors_to_active_capture(dev, snaps, wait_events=events)
    grad_mode = torch.is_grad_enabled()
    weak_specs = holder.weak_specs
    force_snap = holder.force_snap
    fwd_digests = holder.fwd_digests
    snap_digests = holder.snap_digests
    live_tensors = holder.resolve_live_tensors() if holder.hooks_active else None
    out_list: list[Optional[Tensor]] = []
    for idx, t_u in enumerate(saved):
        snap = snaps[idx] if idx < len(snaps) else None
        if t_u is None or snap is None:
            out_list.append(t_u)
            continue
        is_forced = force_snap is not None and idx < len(force_snap) and force_snap[idx]
        if holder.hooks_active and not is_forced:
            spec = weak_specs[idx] if (weak_specs is not None and idx < len(weak_specs)) else None
            view_fp = spec[7] if (spec is not None and len(spec) > 7) else None
            t_live = live_tensors[idx] if (live_tensors is not None and idx < len(live_tensors)) else None
            same_view = (
                _matches_view_fp(t_u, view_fp)
                if view_fp is not None
                else (t_live is not None and _same_tensor_view(t_u, t_live))
            )
            if not same_view:
                # ``saved_tensors_hooks`` restored an independent tensor/copy: keep the hook's value.
                out_list.append(t_u)
                continue
            u_ver = _safe_tensor_version(t_u)
            live_ver_now = _safe_tensor_version(t_live) if t_live is not None else -1
            if u_ver >= 0 and live_ver_now >= 0 and u_ver != live_ver_now:
                out_list.append(t_u)
                continue
            fd_i = fwd_digests[idx] if (fwd_digests is not None and idx < len(fwd_digests)) else None
            sd_i = snap_digests[idx] if (snap_digests is not None and idx < len(snap_digests)) else None
            out_list.append(
                _select_hook_snap_or_unpacked(t_u, snap, fd_i, sd_i, dev, bwd_capturing, grad_mode)
            )
            continue
        if grad_mode and t_u.requires_grad:
            out_list.append(_AttachGradSourceFunc.apply(t_u, snap))
        else:
            out_list.append(snap)
    return tuple(out_list)


def _capture_replay_guard_state(
    device: torch.device, *, _dev_ready: bool = False
) -> Tuple[Tuple[List[int], ...], Optional[_UnregCaptureGuard]]:
    """Capture registered graph replay counters or per-unregistered-graph guard during CUDA Graph capture."""
    if getattr(_CAPTURE_SUPPRESS_TLS, "depth", 0) > 0:
        return (), None
    if device.type != "cuda" or not _is_cuda_stream_capturing(device, _dev_ready=_dev_ready):
        return (), None
    cnts = _get_active_capture_replay_cnts(device, _dev_ready=_dev_ready)
    if cnts:
        return cnts, None
    state = _CG_REPLAY_STATE
    if state is None:
        return (), None
    t_dev = device.index if device.index is not None else _CUDA_GET_DEVICE()
    t_stream = (
        int(_CUDA_GET_RAW_STREAM(t_dev))
        if callable(_CUDA_GET_RAW_STREAM)
        else int(torch.cuda.current_stream(device).cuda_stream)
    )
    cap_id = _cuda_stream_capture_id(t_stream)
    with state["lock"]:
        u_snap = {gid: int(rec[1][0]) for gid, rec in state["unreg_graph_replays"].items()}
        guard = _UnregCaptureGuard(u_snap, cap_id=cap_id, dev=t_dev, stream=t_stream)
        state["unreg_guards"].append((t_dev, t_stream, cap_id, weakref.ref(guard)))
    return (), guard


def _check_cg_replay_cnts(
    cnts: Tuple[List[int], ...], unreg_guard: Optional[_UnregCaptureGuard] = None
) -> None:
    """Fail closed if a captured autograd node is backpropagated after >= 2 replays of its graph."""
    if cnts:
        for rc in cnts:
            if rc[0] > 1:
                raise RuntimeError(
                    "One of the variables needed for gradient computation has been modified by an "
                    "inplace operation (captured CUDA Graph replayed again before backward)."
                )
    if unreg_guard is not None:
        if unreg_guard.tripped:
            raise RuntimeError(
                "One of the variables needed for gradient computation has been modified by an "
                "inplace operation (captured CUDA Graph replayed again before backward)."
            )
        if unreg_guard.bound_cnt is not None:
            if unreg_guard.bound_cnt[0] > 1:
                raise RuntimeError(
                    "One of the variables needed for gradient computation has been modified by an "
                    "inplace operation (captured CUDA Graph replayed again before backward)."
                )
            return
        if _is_unreg_guard_still_capturing(unreg_guard):
            return
        state = _CG_REPLAY_STATE
        if state is not None:
            with state["lock"]:
                for gid, (_, rc) in state["unreg_graph_replays"].items():
                    if gid in unreg_guard.not_owner_gids:
                        continue
                    if (rc[0] - unreg_guard.unreg_snap.get(gid, 0)) > 1:
                        raise RuntimeError(
                            "One of the variables needed for gradient computation has been modified by an "
                            "inplace operation (captured CUDA Graph replayed again before backward)."
                        )


def _register_autograd_cg_replay_guard(t: Optional[Tensor]) -> None:
    """Attach a zero-overhead backward hook on a captured autograd output to catch >= 2 replays."""
    if t is None or not isinstance(t, Tensor) or not t.requires_grad or not t.is_cuda:
        return
    cnts, unreg_guard = _capture_replay_guard_state(t.device)
    if not cnts and unreg_guard is None:
        return

    def _guard_hook(grad: Tensor) -> Tensor:
        _check_cg_replay_cnts(cnts, unreg_guard)
        return grad

    t.register_hook(_guard_hook)


def _make_version_bump_view(t: Tensor, zero_storage: Optional[Any] = None) -> Tensor:
    """Create a 0-element handle sharing ``t``'s C++ ``VariableVersion`` counter.

    When ``zero_storage`` is supplied (for CUDAGraph replay retention), detaches the handle onto a
    shared 0-byte storage so ``t``'s underlying GPU storage is NEVER pinned across discarded capture
    temporaries (0 bytes pinned while preserving version tracking across ``buf.detach()``).
    """
    ctx_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else _NULL_CTX
    ctx_ng = torch.no_grad() if torch.is_grad_enabled() else _NULL_CTX
    with ctx_inf, ctx_ng:
        base = torch._neg_view(t) if t.is_neg() else t
        if base.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            base = base.view(torch.uint8)
        if zero_storage is not None:
            vh = base.detach()
            vh.set_(zero_storage, 0, (0,), (1,))
            return vh
        return base.as_strided((0,), (1,), int(base.storage_offset()))


def _record_graph_mutated_tensor(t: Optional[Tensor], *, fresh: bool = False) -> None:
    """Record a 0-byte replay-lifetime version-counter handle for ``t`` on the active CUDAGraph capture.

    When ``fresh=True`` (a tensor newly allocated during capture), the first ``CUDAGraph.replay()``
    populates its initial valid contents without invalidating downstream captured autograd nodes that
    saved ``t`` during the same capture (unless ``t`` was mutated between capture and Replay #1);
    every subsequent replay (and Replay #1 for caller-owned ``fresh=False`` buffers) bumps ``t._version``.
    """
    state = _CG_REPLAY_STATE
    if state is None or getattr(_CAPTURE_SUPPRESS_TLS, "depth", 0) > 0:
        return
    if t is None or not isinstance(t, Tensor) or t.is_inference() or t.numel() == 0 or not t.is_cuda:
        return
    if not _is_cuda_stream_capturing(t.device):
        return
    t_dev = t.device.index if t.device.index is not None else _CUDA_GET_DEVICE()
    t_stream = int(_CUDA_GET_RAW_STREAM(t_dev)) if callable(_CUDA_GET_RAW_STREAM) else int(torch.cuda.current_stream(t.device).cuda_stream)
    cap_id = _cuda_stream_capture_id(t_stream)

    targets_g, zero_st, cap_id = _resolve_active_capture_graphs(state, t_dev, t_stream, cap_id=cap_id)
    if zero_st is None:
        # 0-byte UntypedStorage allocation executes zero CUDA allocator calls (legal inside capture!),
        # detaching mid-capture-import temporaries at record time without ever rewinding version counters.
        try:
            with torch.inference_mode(False), torch.no_grad():
                z_cand = torch.empty((0,), dtype=torch.uint8, device=t.device).untyped_storage()
            with state["lock"]:
                zero_st = state["zero_storages"].setdefault(t_dev, z_cand)
        except Exception:
            zero_st = None

    v_owner = t
    while v_owner._base is not None:
        v_owner = v_owner._base
    tid = id(v_owner)
    try:
        t_weak = weakref.ref(v_owner)
    except TypeError:
        t_weak = None
    st_key: Optional[Tuple[int, int]] = None
    try:
        st = t.untyped_storage()
        nb = int(st.nbytes())
        if nb > 0:
            st_key = (int(st.data_ptr()), nb)
    except Exception:
        st_key = None

    bv = _make_version_bump_view(t, zero_storage=zero_st)
    cap_ver = int(bv._version)
    with state["lock"]:
        if not targets_g:
            unreg_views = state["unreg_bump_views"]
            u_snap = {gid: int(rec[1][0]) for gid, rec in state["unreg_graph_replays"].items()}
            eff_fresh = bool(fresh)
            if st_key is not None:
                for rec in unreg_views:
                    same_cap = (cap_id > 0 and rec[10] == cap_id) or (
                        (cap_id == 0 or rec[10] == 0) and rec[4] == t_dev and rec[5] == t_stream
                    )
                    if rec[3] == st_key and same_cap:
                        if fresh and not rec[1]:
                            rec[1] = True
                        elif rec[1]:
                            eff_fresh = True
            for rec in unreg_views:
                same_cap = (cap_id > 0 and rec[10] == cap_id) or (
                    (cap_id == 0 or rec[10] == 0) and rec[4] == t_dev and rec[5] == t_stream
                )
                if rec[8] == tid and same_cap:
                    prev_w = rec[9]
                    if prev_w is not None and prev_w() is v_owner:
                        if eff_fresh and not rec[1]:
                            rec[1] = True
                        return
            unreg_views.append(
                [bv, eff_fresh, cap_ver, st_key, t_dev, t_stream, u_snap, zero_st is not None, tid, t_weak, cap_id, set(), False]
            )
            return
        graph_records = state["graph_records"]
        for g in targets_g:
            entry = graph_records.get(id(g))
            if entry is None:
                continue
            g_ref, bump_views, live_seen, _replay_cnt, fresh_storages, storage_indices, _last_ev = entry
            if g_ref() is not g:
                continue
            if fresh and st_key is not None:
                fresh_storages.add(st_key)
                for old_idx in storage_indices.get(st_key, ()):
                    old_bv, old_fresh, old_ver, old_st, old_tw = bump_views[old_idx]
                    if not old_fresh:
                        bump_views[old_idx] = (old_bv, True, old_ver, old_st, old_tw)
            prev_rec = live_seen.get(tid)
            if prev_rec is not None:
                prev_w, prev_idx = prev_rec
                if prev_w() is v_owner:
                    if fresh:
                        prev_bv, prev_fresh, prev_ver, prev_st, prev_tw = bump_views[prev_idx]
                        if not prev_fresh:
                            bump_views[prev_idx] = (prev_bv, True, prev_ver, prev_st, prev_tw)
                    continue
            eff_fresh = bool(fresh) or (st_key is not None and st_key in fresh_storages)
            if eff_fresh and st_key is not None:
                fresh_storages.add(st_key)
            idx = len(bump_views)
            if t_weak is not None:
                live_seen[tid] = (t_weak, idx)
            if st_key is not None:
                storage_indices.setdefault(st_key, []).append(idx)
            bump_views.append((bv, eff_fresh, cap_ver, st_key, t_weak))


def _mark_tensor_mutated(t: Optional[Tensor], *, _record_capture: bool = True) -> None:
    """Advance PyTorch's autograd version counter after a raw Triton/CUTLASS write into ``t``."""
    if t is None or not isinstance(t, Tensor) or t.is_inference() or t.numel() == 0:
        return
    bv = _make_version_bump_view(t)
    ctx_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else _NULL_CTX
    ctx_ng = torch.no_grad() if torch.is_grad_enabled() else _NULL_CTX
    with ctx_inf, ctx_ng:
        bv.zero_()
    if _record_capture:
        _record_graph_mutated_tensor(t)


def _finalize_wgmma_hook_return(
    ret: Tensor,
    out: Optional[Tensor],
    expected_shape: Tuple[int, ...],
    expected_device: torch.device,
    expected_dtype: torch.dtype,
    *,
    wrapper_fresh_storage: Optional[Any] = None,
    out_allowed_grad: bool = False,
) -> Tensor:
    """Validate native hook return shape/device/dtype/alignment and safely populate caller-supplied ``out``."""
    if not isinstance(ret, Tensor):
        raise TypeError(f"Expected Tensor from wgmma hook, got {type(ret).__name__}")
    if ret.device != expected_device:
        raise ValueError(f"wgmma hook returned tensor on {ret.device}, expected {expected_device}")
    if tuple(ret.shape) != tuple(expected_shape):
        raise ValueError(
            f"wgmma hook returned shape {tuple(ret.shape)}, expected {tuple(expected_shape)}"
        )
    _require_aligned_tensor("ret", ret)
    if out is None:
        if ret.dtype != expected_dtype:
            raise ValueError(f"wgmma hook returned dtype {ret.dtype}, expected {expected_dtype}")
        # P0 #14: Verify storage identity against the wrapper's pre-hook fresh UntypedStorage object
        # (pinned alive across the hook call so rebinding ``out.set_(p.untyped_storage(), ...)`` can never pass!).
        is_wrapper_fresh = False
        if wrapper_fresh_storage is not None and ret.numel() > 0:
            try:
                orig_ptr = int(wrapper_fresh_storage.data_ptr())
                orig_nb = int(wrapper_fresh_storage.nbytes())
                st_r = ret.untyped_storage()
                if orig_nb > 0 and int(st_r.data_ptr()) == orig_ptr and int(st_r.nbytes()) == orig_nb:
                    is_wrapper_fresh = True
            except Exception:
                pass
        ret_clean = _FWD_AD_MOD.unpack_dual(ret).primal if (_FWD_AD_MOD._current_level >= 0 and _has_forward_ad_tangent(ret)) else ret
        if ret_clean.requires_grad:
            ret_clean = ret_clean.detach()
        if is_wrapper_fresh:
            _record_graph_mutated_tensor(ret_clean, fresh=True)
            return ret_clean
        # Hook returned an external or persistent buffer (e.g. workspace or p.detach()): never bump
        # its version counter and return an isolated copy so later hook writes cannot alias callers.
        with torch.no_grad():
            out_iso = ret_clean.clone()
        _record_graph_mutated_tensor(out_iso, fresh=True)
        return out_iso
    if (out.requires_grad and not out_allowed_grad) or (torch.is_grad_enabled() and out.requires_grad) or (
        _FWD_AD_MOD._current_level >= 0 and _has_forward_ad_tangent(out)
    ):
        raise RuntimeError("wgmma hook must not attach autograd tracking to caller-supplied `out`")
    if ret is out:
        _mark_tensor_mutated(out)
        return out
    with torch.no_grad():
        src = _FWD_AD_MOD.unpack_dual(ret).primal if (_FWD_AD_MOD._current_level >= 0 and _has_forward_ad_tangent(ret)) else ret
        if src.requires_grad:
            src = src.detach()
        if src.dtype != out.dtype:
            src = src.to(dtype=out.dtype)
        if _tensors_overlap_bytes(out, src):
            src = src.clone()
        out.copy_(src)
    _record_graph_mutated_tensor(out)
    return out


def _zero_tensor_logical(t: Tensor) -> None:
    """Zero ``t`` to logical ``+0.0`` (handling lazy ``torch._neg_view`` destinations safely)."""
    if t.numel() == 0:
        return
    if t.is_neg():
        t.copy_(torch.zeros(t.shape, dtype=t.dtype, device=t.device))
    else:
        t.zero_()


def _add_seed_single_round(seed: Tensor, contrib_f32: Tensor) -> Tensor:
    """Exact single-rounded ``(seed + contrib_f32).to(seed.dtype)`` for FP16/BF16 ``seed`` via FP64 TwoSum -> FP32 round-to-odd.

    Intended strictly for ``seed.dtype in (torch.float16, torch.bfloat16)`` (callers handle FP32
    addition directly). Rounding to odd in FP32 before the final cast to ``float16``/``bfloat16``
    avoids PyTorch CUDA's internal ``double -> float32 -> half/bfloat16`` double rounding
    (e.g. ``65504 + (16 - 2^-12)``).
    """
    if seed.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"_add_seed_single_round expects float16 or bfloat16 seed, got {seed.dtype}")
    _reject_unsupported_ad("_add_seed_single_round", ("seed", seed), ("contrib_f32", contrib_f32))
    a = seed.to(torch.float64)
    b = contrib_f32.to(torch.float64)
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    s_f32 = s.to(torch.float32)
    rem = (s - s_f32.to(torch.float64)) + err
    f32_bits = s_f32.view(torch.int32)
    is_fin = torch.isfinite(s_f32)
    # Non-zero finite value that underflowed to 0 in FP32 -> min FP32 subnormal with exact sign (odd).
    underflow_nz = is_fin & (s_f32 == 0.0) & ((s != 0.0) | (err != 0.0))
    neg_exact = (s < 0.0) | ((s == 0.0) & (err < 0.0))
    uf_bits = torch.where(neg_exact, -2147483647, 1).to(torch.int32)  # 0x80000001 or 0x00000001
    need_adj = is_fin & (s_f32 != 0.0) & (rem != 0.0) & ((f32_bits & 1) == 0)
    inc_mag = (s_f32 > 0.0) == (rem > 0.0)
    adj_bits = f32_bits + torch.where(need_adj, torch.where(inc_mag, 1, -1), 0).to(torch.int32)
    final_bits = torch.where(underflow_nz, uf_bits, adj_bits)
    return final_bits.view(torch.float32).to(seed.dtype)


def _egcd_int(a: int, b: int) -> Tuple[int, int, int]:
    """Iterative extended Euclidean algorithm returning ``(g, x, y)`` with ``a*x + b*y == g``."""
    x0, x1, y0, y1 = 1, 0, 0, 1
    while b:
        q, a, b = a // b, b, a % b
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


def _kernel_basis_and_particular(strides: Sequence[int]) -> Tuple[int, list[int], list[list[int]]]:
    """Return ``(g, x0, basis)`` for positive ``strides`` with ``x0 . strides == g`` and ``basis`` spanning ``ker(strides)``."""
    g = int(strides[0])
    x0 = [1]
    basis: list[list[int]] = []
    for k in range(1, len(strides)):
        sk = int(strides[k])
        g_new, u, v = _egcd_int(g, sk)
        new_vec = [c * (sk // g_new) for c in x0] + [-(g // g_new)]
        basis = [vec + [0] for vec in basis] + [new_vec]
        x0 = [c * u for c in x0] + [v]
        g = g_new
    return g, x0, basis


def _lll_reduce_exact(
    basis: Sequence[Sequence[int]], weights: Sequence[Fraction]
) -> Tuple[list[list[int]], list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact rational LLL reduction of ``basis`` under diagonal weights ``weights``."""
    m = len(basis)
    r = len(weights)
    B = [list(v) for v in basis]
    W2 = [w * w for w in weights]

    def _compute_gs() -> Tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
        Bstar: list[list[Fraction]] = []
        mu: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
        norm2: list[Fraction] = [Fraction(0)] * m
        for i in range(m):
            v = [Fraction(x) for x in B[i]]
            for j in range(i):
                if norm2[j] == 0:
                    continue
                ip = sum(B[i][t] * Bstar[j][t] * W2[t] for t in range(r))
                mu[i][j] = ip / norm2[j]
                v = [v[t] - mu[i][j] * Bstar[j][t] for t in range(r)]
            Bstar.append(v)
            norm2[i] = sum(v[t] * v[t] * W2[t] for t in range(r))
        return Bstar, mu, norm2

    Bstar, mu, norm2 = _compute_gs()
    k = 1
    delta = Fraction(99, 100)
    iters = 0
    while k < m and iters < 2000:
        iters += 1
        for j in range(k - 1, -1, -1):
            fr = mu[k][j]
            q = (2 * fr.numerator + fr.denominator) // (2 * fr.denominator)
            if q != 0:
                B[k] = [B[k][t] - q * B[j][t] for t in range(r)]
                Bstar, mu, norm2 = _compute_gs()
        if norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            Bstar, mu, norm2 = _compute_gs()
            k = max(k - 1, 1)
    return B, Bstar, mu, norm2


def _fp_enum_box_exact(
    B: Sequence[Sequence[int]],
    Bstar: Sequence[Sequence[Fraction]],
    mu: Sequence[Sequence[Fraction]],
    norm2: Sequence[Fraction],
    weights: Sequence[Fraction],
    center: Sequence[Fraction],
    half_w: Sequence[Fraction],
    *,
    exclude_zero: bool = False,
    max_nodes: int = 100_000,
) -> Optional[bool]:
    """Exact arbitrary-precision Fincke-Pohst check for ``|sum c_i B_i[t] - center[t]| <= half_w[t]``."""
    m = len(B)
    r = len(weights)
    if m == 0:
        if exclude_zero:
            return False
        return all(abs(center[t]) <= half_w[t] for t in range(r))
    for n2 in norm2:
        if n2 <= 0:
            return None
    W2 = [w * w for w in weights]
    alpha = [sum(center[t] * Bstar[j][t] * W2[t] for t in range(r)) / norm2[j] for j in range(m)]
    y_perp = [center[t] - sum(alpha[j] * Bstar[j][t] for j in range(m)) for t in range(r)]
    perp_n2 = sum(y_perp[t] * y_perp[t] * W2[t] for t in range(r))
    R2 = sum((half_w[t] * weights[t]) ** 2 for t in range(r))
    rem0 = R2 - perp_n2
    if rem0 < 0:
        return False
    sym_zero = exclude_zero and all(x == 0 for x in center)
    nodes = [0]
    c = [0] * m

    def _dfs(lvl: int, rem: Fraction) -> Optional[bool]:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return None
        if lvl < 0:
            if exclude_zero and not any(c):
                return False
            for t in range(r):
                val = sum(c[i] * B[i][t] for i in range(m))
                if abs(val - center[t]) > half_w[t]:
                    return False
            return True
        shift = alpha[lvl] - sum(c[i] * mu[i][lvl] for i in range(lvl + 1, m))
        bound_sq = rem / norm2[lvl]
        if bound_sq < 0:
            return False
        p, q = shift.numerator, shift.denominator
        a, b = bound_sq.numerator, bound_sq.denominator
        rad_hi = math.isqrt((a * q * q + b - 1) // b) + 1
        c_lo = (p - rad_hi) // q - 1
        c_hi = (p + rad_hi) // q + 1
        while c_lo <= c_hi and (Fraction(c_lo) - shift) ** 2 > bound_sq:
            c_lo += 1
        while c_hi >= c_lo and (Fraction(c_hi) - shift) ** 2 > bound_sq:
            c_hi -= 1
        if c_lo > c_hi:
            return False
        if sym_zero and lvl == m - 1:
            c_lo = max(c_lo, 0)
        if (c_hi - c_lo + 1) > max_nodes:
            return None
        c_mid = (2 * p + q) // (2 * q)
        order = sorted(range(c_lo, c_hi + 1), key=lambda x: abs(x - c_mid))
        for ci in order:
            c[lvl] = ci
            used = norm2[lvl] * (Fraction(ci) - shift) ** 2
            res = _dfs(lvl - 1, rem - used)
            if res is True or res is None:
                return res
        return False

    return _dfs(m - 1, rem0)


def _lattice_internal_overlap_exact(pos_dims: Sequence[Tuple[int, int]]) -> Optional[bool]:
    """Exact LLL + Fincke-Pohst test for nonzero ``d . s == 0`` with ``|d_k| < sz_k``."""
    r = len(pos_dims)
    if r < 3 or r > 8:
        return None
    strides = [int(st) for st, _ in pos_dims]
    bounds = [int(sz) - 1 for _, sz in pos_dims]
    if any(b <= 0 or s <= 0 for s, b in zip(strides, bounds)):
        return None
    _, _, basis = _kernel_basis_and_particular(strides)
    hw = [Fraction(b) for b in bounds]
    weights = [Fraction(1, b) for b in bounds]
    B, Bstar, mu, norm2 = _lll_reduce_exact(basis, weights)
    return _fp_enum_box_exact(B, Bstar, mu, norm2, weights, [Fraction(0)] * r, hw, exclude_zero=True)


def _lattice_shifted_box_overlap_exact(
    tb: int,
    td: Sequence[Tuple[int, int]],
    tr: int,
    ob: int,
    od: Sequence[Tuple[int, int]],
    orun: int,
) -> Optional[bool]:
    """Exact LLL + Fincke-Pohst test for ``sum i_k s_k - sum j_l u_l in [ob-tb-(tr-1), ob-tb+(orun-1)]``."""
    n_targets = tr + orun - 1
    if n_targets <= 0:
        return False
    if n_targets > 128:
        return None
    lo = ob - tb - (tr - 1)
    hi = ob - tb + (orun - 1)
    pos_strides: list[int] = []
    pos_shapes: list[int] = []
    for st, sz in td:
        if sz > 1 and st > 0:
            pos_strides.append(int(st))
            pos_shapes.append(int(sz))
    shift_o = 0
    for st, sz in od:
        if sz > 1 and st > 0:
            pos_strides.append(int(st))
            pos_shapes.append(int(sz))
            shift_o += (int(sz) - 1) * int(st)
    lo += shift_o
    hi += shift_o
    r = len(pos_strides)
    if r == 0:
        return lo <= 0 <= hi
    max_sum = sum((sz - 1) * st for st, sz in zip(pos_strides, pos_shapes))
    if hi < 0 or lo > max_sum:
        return False
    if r == 1:
        s0, n0 = pos_strides[0], pos_shapes[0]
        k_lo = max(0, (lo + s0 - 1) // s0) if lo > 0 else 0
        k_hi = min(n0 - 1, hi // s0)
        return k_lo <= k_hi
    if r > 8:
        return None
    g, x0, basis = _kernel_basis_and_particular(pos_strides)
    first_t = lo if (lo % g == 0) else (lo + (g - (lo % g)))
    if first_t > hi:
        return False
    hw = [Fraction(sz - 1, 2) for sz in pos_shapes]
    weights = [Fraction(1, sz - 1) for sz in pos_shapes]
    B, Bstar, mu, norm2 = _lll_reduce_exact(basis, weights)
    for tgt in range(first_t, hi + 1, g):
        kt = tgt // g
        center = [hw[t] - x0[t] * kt for t in range(r)]
        res = _fp_enum_box_exact(B, Bstar, mu, norm2, weights, center, hw, exclude_zero=False)
        if res is True:
            return True
        if res is None:
            return None
    return False


def _mitm_overlap_exact_cpu(
    tb: int,
    td: Sequence[Tuple[int, int]],
    tr: int,
    ob: int,
    od: Sequence[Tuple[int, int]],
    orun: int,
) -> Optional[bool]:
    """Exact meet-in-the-middle CPU overlap test up to ``2^36`` combined runs via sorted ``searchsorted``."""
    all_dims: list[Tuple[int, int]] = [(int(st), int(sz)) for st, sz in td if sz > 1 and st > 0]
    all_dims.extend((-int(st), int(sz)) for st, sz in od if sz > 1 and st > 0)
    if not all_dims:
        lo = ob - tb - (tr - 1)
        hi = ob - tb + (orun - 1)
        return lo <= 0 <= hi
    max_abs = sum(abs(st) * (sz - 1) for st, sz in all_dims)
    lo = ob - tb - (tr - 1)
    hi = ob - tb + (orun - 1)
    if max(max_abs, abs(lo), abs(hi)) >= (1 << 61):
        return None
    dims_a: list[Tuple[int, int]] = []
    dims_b: list[Tuple[int, int]] = []
    pa = 1
    pb = 1
    for coeff, sz in sorted(all_dims, key=lambda x: -x[1]):
        if pa <= pb:
            dims_a.append((coeff, sz))
            pa *= sz
        else:
            dims_b.append((coeff, sz))
            pb *= sz
    if pa > (1 << 20) or pb > (1 << 20):
        return None

    def _expand_signed(dlist: list[Tuple[int, int]]) -> Tensor:
        vals = torch.zeros((1,), dtype=torch.int64, device="cpu")
        for c, sz in dlist:
            vals = (vals[:, None] + torch.arange(sz, dtype=torch.int64, device="cpu")[None, :] * c).reshape(-1)
        return torch.sort(vals).values

    a_vals = _expand_signed(dims_a)
    b_vals = _expand_signed(dims_b)
    # Check if there exist a in a_vals, b in b_vals with lo <= a + b <= hi  <=>  lo - a <= b <= hi - a.
    if a_vals.numel() > b_vals.numel():
        a_vals, b_vals = b_vals, a_vals
    need_lo = lo - a_vals
    idx = torch.searchsorted(b_vals, need_lo, side="left")
    valid = idx < b_vals.numel()
    if bool(valid.any().item()):
        b_cand = b_vals[idx[valid]]
        if bool((b_cand <= (hi - a_vals[valid])).any().item()):
            return True
    return False


def _tensor_has_internal_overlap(t: Tensor) -> bool:
    """Return True iff distinct logical indices of ``t`` map to the same memory element."""
    if t.numel() <= 1 or t.is_contiguous():
        return False
    # Injectivity of f(i) = sum_k i_k * st_k on a rectangular box depends only on |st_k|
    # (flipping i_k -> sz_k - 1 - i_k is a bijection on [0, sz_k) that only shifts f by a constant).
    pos_dims: list[Tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            if st == 0:
                return True
            pos_dims.append((abs(int(st)), int(sz)))
    pos_dims.sort()
    max_span = 0
    inconclusive = False
    for st, sz in pos_dims:
        if st <= max_span:
            inconclusive = True
            break
        max_span += (sz - 1) * st
    if not inconclusive:
        return False

    # Fixpoint exact algebraic reduction (all steps preserve injectivity IFF):
    #   1. Exact 2D pairwise linear Diophantine collision test.
    #   2. Merge contiguous product pairs (st_b == st_a * sz_a) -> (st_a, sz_a * sz_b).
    #   3. Peel cleanly separated outer dims (st_outer > sum of remaining spans).
    #   4. Peel modularly separated dims (sz_k <= g_rest // gcd(st_k, g_rest)).
    while True:
        pos_dims.sort()
        n_dims = len(pos_dims)
        for i in range(n_dims):
            st_a, sz_a = pos_dims[i]
            for j in range(i + 1, n_dims):
                st_b, sz_b = pos_dims[j]
                g = math.gcd(st_a, st_b)
                if (st_b // g) < sz_a and (st_a // g) < sz_b:
                    return True
        if n_dims <= 2:
            return False

        changed = False
        # 2. Contiguous product merge
        merged = False
        for i in range(n_dims):
            st_a, sz_a = pos_dims[i]
            prod = st_a * sz_a
            for j in range(i + 1, n_dims):
                if pos_dims[j][0] == prod:
                    new_sz = sz_a * pos_dims[j][1]
                    pos_dims[i] = (st_a, new_sz)
                    pos_dims.pop(j)
                    merged = True
                    changed = True
                    break
            if merged:
                break
        if changed:
            continue

        # 3. Outer-span peel
        total_span = sum((sz - 1) * st for st, sz in pos_dims)
        outer_st, outer_sz = pos_dims[-1]
        if outer_st > total_span - (outer_sz - 1) * outer_st:
            pos_dims.pop()
            continue

        # 4. Modular-residue order peel
        peeled = False
        for k in range(n_dims):
            st_k, sz_k = pos_dims[k]
            g_rest = 0
            for j in range(n_dims):
                if j != k:
                    g_rest = math.gcd(g_rest, pos_dims[j][0])
            if g_rest > 1:
                order = g_rest // math.gcd(st_k, g_rest)
                if sz_k <= order:
                    pos_dims.pop(k)
                    peeled = True
                    break
        if peeled:
            continue

        # 5. Subset modular-residue peel: for any stride modulus m > 1, if all non-multiple dims R
        #    have distinct residues mod m, any collision must match on R -> peel all of R (100% IFF).
        subset_peeled = False
        for m in sorted({st for st, _ in pos_dims if st > 1}):
            r_dims = [d for d in pos_dims if (d[0] % m) != 0]
            m_dims = [d for d in pos_dims if (d[0] % m) == 0]
            if not r_dims or not m_dims:
                continue
            prod_r = math.prod(sz for _, sz in r_dims)
            if prod_r <= m and prod_r <= 4096:
                res_set = {0}
                distinct = True
                for st_r, sz_r in r_dims:
                    nxt: set[int] = set()
                    for rv in res_set:
                        for i_r in range(sz_r):
                            val = (rv + i_r * st_r) % m
                            if val in nxt:
                                distinct = False
                                break
                            nxt.add(val)
                        if not distinct:
                            break
                    if not distinct:
                        break
                    res_set = nxt
                if distinct:
                    pos_dims = [(st_m // m, sz_m) for st_m, sz_m in m_dims]
                    subset_peeled = True
                    break
        if subset_peeled:
            continue
        break

    if len(pos_dims) <= 2:
        return False

    # 6. Recursive non-wrapping modular decomposition (100% sound):
    #    For any candidate modulus m > 1, decompose st = q*m + r into Z={r==0} and R={r!=0}
    #    using unsigned or centered mixed-sign remainders. Since reversing any negative-stride
    #    axis is a bijection on [0, sz-1], sum_{d in R} (sz_d-1)*|r_d| < m implies exact zero
    #    difference on R whenever R is injective on (|r_d|, sz_d), and then Z must also match.
    def _prove_injective_mod_decomp(dims_in: list[Tuple[int, int]], depth: int = 0) -> Optional[bool]:
        dims = [(st, sz) for st, sz in dims_in if sz > 1]
        while True:
            if len(dims) <= 1:
                return True
            dims.sort()
            for idx_d in range(len(dims) - 1):
                if dims[idx_d][0] == dims[idx_d + 1][0]:
                    return False
            g_d = 0
            for st_d, _ in dims:
                g_d = math.gcd(g_d, st_d)
            if g_d > 1:
                dims = [(st_d // g_d, sz_d) for st_d, sz_d in dims]
                continue
            if dims[-1][0] > sum((sz_d - 1) * st_d for st_d, sz_d in dims[:-1]):
                dims.pop()
                continue
            if len(dims) == 2:
                (s0, n0), (s1, n1) = dims
                return (n0 - 1) < s1 or (n1 - 1) < s0
            if depth >= 6:
                return None
            cands: set[int] = set()
            for st_d, _ in dims:
                if st_d > 1:
                    cands.add(st_d)
                    for f in (2, 3, 4):
                        if st_d % f == 0 and st_d // f > 1:
                            cands.add(st_d // f)
            for i_c in range(len(dims)):
                for j_c in range(i_c + 1, len(dims)):
                    g_ij = math.gcd(dims[i_c][0], dims[j_c][0])
                    if g_ij > 1:
                        cands.add(g_ij)
            def _frac_knapsack_max_int(
                items: list[Tuple[int, int, int]], cap: int
            ) -> int:
                """Exact integer floor of max(sum q_i * w_i) s.t. 0 <= w_i <= u_i, sum r_i * w_i == cap."""
                if cap <= 0:
                    return 0
                # Sort descending by exact ratio q_i / r_i (r_i > 0) using pure integer cross-product.
                ordered = list(items)
                for ii in range(1, len(ordered)):
                    cur = ordered[ii]
                    jj = ii - 1
                    while jj >= 0 and ordered[jj][0] * cur[1] < cur[0] * ordered[jj][1]:
                        ordered[jj + 1] = ordered[jj]
                        jj -= 1
                    ordered[jj + 1] = cur
                rem = cap
                total = 0
                for q_i, r_i, u_i in ordered:
                    max_r = u_i * r_i
                    if rem >= max_r:
                        total += u_i * q_i
                        rem -= max_r
                        if rem == 0:
                            break
                    else:
                        total += (q_i * rem) // r_i
                        rem = 0
                        break
                return total

            for m_c in sorted(cands):
                for mode in (0, 1):
                    r_dims_c: list[Tuple[int, int]] = []
                    r_items_max: list[Tuple[int, int, int]] = []
                    r_items_min: list[Tuple[int, int, int]] = []
                    z_dims_c: list[Tuple[int, int]] = []
                    r_span_c = 0
                    q_extreme_sum = 0
                    g_r = 0
                    for st_d, sz_d in dims:
                        r_d = st_d % m_c
                        if r_d == 0:
                            z_dims_c.append((st_d // m_c, sz_d))
                        else:
                            if mode == 1 and r_d * 2 > m_c:
                                r_abs = m_c - r_d
                                q_eff = -(st_d // m_c + 1)
                            else:
                                r_abs = r_d
                                q_eff = st_d // m_c
                            b_d = sz_d - 1
                            q_extreme_sum += b_d * q_eff
                            r_dims_c.append((r_abs, sz_d))
                            r_items_max.append((q_eff, r_abs, 2 * b_d))
                            r_items_min.append((-q_eff, r_abs, 2 * b_d))
                            r_span_c += b_d * r_abs
                            g_r = math.gcd(g_r, r_abs)
                    if r_dims_c and z_dims_c:
                        d_g = math.gcd(g_r, m_c)
                        m_eff = m_c // d_g
                        r_step = g_r // d_g
                        r_span_red = r_span_c // g_r
                        if r_span_red < m_eff:
                            if (
                                _prove_injective_mod_decomp(r_dims_c, depth + 1) is True
                                and _prove_injective_mod_decomp(z_dims_c, depth + 1) is True
                            ):
                                return True
                        else:
                            kp_max = r_span_red // m_eff
                            if kp_max <= 256:
                                z_span_c = sum((sz_z - 1) * q_z for q_z, sz_z in z_dims_c)
                                g_z = 0
                                for q_z, _ in z_dims_c:
                                    g_z = math.gcd(g_z, q_z)
                                all_k_impossible = True
                                for kp in range(1, kp_max + 1):
                                    k_val = r_step * kp
                                    slack_k = r_span_c - k_val * m_c
                                    max_w_int = _frac_knapsack_max_int(r_items_max, slack_k)
                                    min_w_int = -_frac_knapsack_max_int(r_items_min, slack_k)
                                    min_q = (k_val + q_extreme_sum) - max_w_int
                                    max_q = (k_val + q_extreme_sum) - min_w_int
                                    lo_z = max(min_q, -z_span_c)
                                    hi_z = min(max_q, z_span_c)
                                    if lo_z <= hi_z and (g_z <= 1 or (hi_z // g_z) * g_z >= lo_z):
                                        all_k_impossible = False
                                        break
                                if all_k_impossible:
                                    if (
                                        _prove_injective_mod_decomp(r_dims_c, depth + 1) is True
                                        and _prove_injective_mod_decomp(z_dims_c, depth + 1) is True
                                    ):
                                        return True
            return None

    decomp_res = _prove_injective_mod_decomp(pos_dims)
    if decomp_res is True:
        return False
    if decomp_res is False:
        return True

    # Exact arbitrary-precision LLL + Fincke-Pohst kernel-lattice test (100% IFF for 3D..6D of any shape/stride).
    lat_res = _lattice_internal_overlap_exact(pos_dims)
    if lat_res is not None:
        return lat_res

    # Exact largest-dim quotient test (100% IFF regardless of largest dim's size L!):
    # Split off the dim (st_big, sz_big) with largest extent; a collision exists IFF two sums u1, u2
    # of the remaining dims satisfy u1 == u2 (mod st_big) and |u2 - u1| < sz_big * st_big.
    big_idx = max(range(len(pos_dims)), key=lambda idx: pos_dims[idx][1])
    st_big, sz_big = pos_dims[big_idx]
    rem_dims = [pos_dims[i] for i in range(len(pos_dims)) if i != big_idx]
    rem_numel = math.prod(sz for _, sz in rem_dims)
    if rem_numel <= (1 << 20):
        offs = torch.zeros((1,), dtype=torch.int64, device="cpu")
        for st, sz in rem_dims:
            offs = (offs[:, None] + torch.arange(sz, dtype=torch.int64, device="cpu")[None, :] * st).reshape(-1)
        # Sort by (u % st_big, u): adjacent elements in the same residue class minimize |u2 - u1|.
        order_u = torch.argsort(offs, stable=True)
        offs_u = offs[order_u]
        rem_u = torch.remainder(offs_u, st_big)
        order_r = torch.argsort(rem_u, stable=True)
        offs_s = offs_u[order_r]
        rem_s = rem_u[order_r]
        same_cls = rem_s[1:] == rem_s[:-1]
        if not bool(same_cls.any().item()):
            return False
        diffs = offs_s[1:][same_cls] - offs_s[:-1][same_cls]
        return bool((diffs < (sz_big * st_big)).any().item())

    sub_numel = math.prod(sz for _, sz in pos_dims)
    if sub_numel <= (1 << 20):
        offs = torch.zeros((1,), dtype=torch.int64, device="cpu")
        for st, sz in pos_dims:
            offs = (offs[:, None] + torch.arange(sz, dtype=torch.int64, device="cpu")[None, :] * st).reshape(-1)
        offs_sorted = torch.sort(offs).values
        return bool((offs_sorted[1:] == offs_sorted[:-1]).any().item())
    return True


def _tensor_byte_span(t: Tensor) -> Optional[Tuple[int, int]]:
    """Compute exact spanned half-open byte interval ``[lo, hi)`` of ``t`` (None if empty)."""
    if t.numel() == 0:
        return None
    base = int(t.data_ptr())
    el = int(t.element_size())
    if base == 0 or el <= 0:
        return None
    lo_off = 0
    hi_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (int(sz) - 1) * int(st)
            if span >= 0:
                hi_off += span
            else:
                lo_off += span
    return base + lo_off * el, base + (hi_off + 1) * el


def _tensors_overlap_bytes(target: Tensor, *others: Optional[Tensor]) -> bool:
    """Zero-sync spanned byte-interval overlap check on the same device (conservative for staging)."""
    if target.numel() == 0:
        return False
    try:
        t_span = _tensor_byte_span(target)
        if t_span is None:
            return False
        t_lo, t_hi = t_span
    except Exception:
        return True
    t_dev = target.device
    for o in others:
        if o is None or not isinstance(o, Tensor) or o.numel() == 0:
            continue
        if o.device != t_dev:
            continue
        try:
            o_span = _tensor_byte_span(o)
            if o_span is not None and (t_lo < o_span[1] and o_span[0] < t_hi):
                return True
        except Exception:
            return True
    return False


def _collapse_byte_runs(t: Tensor) -> Tuple[int, list[Tuple[int, int]], int]:
    """Represent ``t``'s exact byte set as ``Union_{i} [base + sum(i_d * st_d), ... + run_bytes)`` with ``st_d > 0``."""
    base = int(t.data_ptr())
    el = int(t.element_size())
    dims: list[Tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1 and st != 0:
            st_b = int(st) * el
            if st_b < 0:
                base += (int(sz) - 1) * st_b
                st_b = -st_b
            dims.append((st_b, int(sz)))
    run_bytes = el
    while True:
        dims.sort()
        merged_run = False
        for idx, (st_b, sz) in enumerate(dims):
            if st_b <= run_bytes:
                run_bytes = (sz - 1) * st_b + run_bytes
                dims.pop(idx)
                merged_run = True
                break
        if not merged_run:
            break
    while True:
        dims.sort()
        merged_outer = False
        for i in range(len(dims)):
            st_a, sz_a = dims[i]
            prod = st_a * sz_a
            for j in range(i + 1, len(dims)):
                if dims[j][0] == prod:
                    dims[i] = (st_a, sz_a * dims[j][1])
                    dims.pop(j)
                    merged_outer = True
                    break
            if merged_outer:
                break
        if not merged_outer:
            break
    return base, dims, run_bytes


def _prune_runs_to_box(
    base: int,
    dims: list[Tuple[int, int]],
    run_bytes: int,
    box_lo: int,
    box_hi: int,
) -> Optional[Tuple[int, list[Tuple[int, int]], int, int, int]]:
    """Restrict all dims of a positive-stride byte-run layout to indices intersecting ``[box_lo, box_hi)``."""
    cur_dims = sorted(dims)
    cur_base = base
    while cur_dims:
        total_span = sum((sz - 1) * st for st, sz in cur_dims) + run_bytes
        if not (cur_base < box_hi and box_lo < cur_base + total_span):
            return None
        changed = False
        next_dims: list[Tuple[int, int]] = []
        for st_k, sz_k in cur_dims:
            other_span = total_span - (sz_k - 1) * st_k
            # Exact unconditional bounds valid for ALL positive-stride dims (even non-separated):
            # min reachable byte at index i is cur_base + i * st_k; max reachable byte + 1 is cur_base + i * st_k + other_span.
            i_lo = max(0, (box_lo - cur_base - other_span) // st_k + 1)
            i_hi = min(sz_k - 1, (box_hi - 1 - cur_base) // st_k)
            if i_lo > i_hi:
                return None
            if i_lo > 0 or i_hi < sz_k - 1:
                changed = True
                cur_base += i_lo * st_k
                new_sz = i_hi - i_lo + 1
                total_span -= (sz_k - new_sz) * st_k
                if new_sz > 1:
                    next_dims.append((st_k, new_sz))
            else:
                next_dims.append((st_k, sz_k))
        cur_dims = next_dims
        if not changed:
            break
    span_hi = cur_base + sum((sz - 1) * st for st, sz in cur_dims) + run_bytes
    if not (cur_base < box_hi and box_lo < span_hi):
        return None
    return cur_base, cur_dims, run_bytes, cur_base, span_hi


def _expand_run_starts_cpu(base: int, dims: list[Tuple[int, int]], ref_base: int) -> Tensor:
    offs = torch.tensor([base - ref_base], dtype=torch.int64, device="cpu")
    for st_b, sz in dims:
        offs = (offs[:, None] + torch.arange(sz, dtype=torch.int64, device="cpu")[None, :] * st_b).reshape(-1)
    return torch.sort(torch.unique(offs)).values


def _tensors_overlap_bytes_exact(target: Tensor, *others: Optional[Tensor]) -> bool:
    """Exact zero-GPU-sync byte collision check (handles interleaved views and large gapped layouts)."""
    if target.numel() == 0:
        return False
    try:
        t_span = _tensor_byte_span(target)
        if t_span is None:
            return False
        t_lo, t_hi = t_span
        t_base = int(target.data_ptr())
        t_el = int(target.element_size())
        t_contig = target.is_contiguous()
        t_g = 0
        for sz, st in zip(target.shape, target.stride()):
            if sz > 1:
                t_g = math.gcd(t_g, abs(int(st)) * t_el)
        t_collapsed: Optional[Tuple[int, list[Tuple[int, int]], int]] = None
    except Exception:
        return True
    t_dev = target.device
    for o in others:
        if o is None or not isinstance(o, Tensor) or o.numel() == 0:
            continue
        if o.device != t_dev:
            continue
        try:
            o_span = _tensor_byte_span(o)
            if o_span is None or not (t_lo < o_span[1] and o_span[0] < t_hi):
                continue
            if t_contig and o.is_contiguous():
                return True
            o_base = int(o.data_ptr())
            o_el = int(o.element_size())
            o_g = 0
            for sz, st in zip(o.shape, o.stride()):
                if sz > 1:
                    o_g = math.gcd(o_g, abs(int(st)) * o_el)
            g = math.gcd(t_g, o_g)
            if g > 1:
                t_res = {(t_base + r) % g for r in range(t_el)}
                o_res = {(o_base + r) % g for r in range(o_el)}
                if t_res.isdisjoint(o_res):
                    continue
            if t_collapsed is None:
                t_collapsed = _collapse_byte_runs(target)
            tb, td, tr = t_collapsed
            ob, od, orun = _collapse_byte_runs(o)
            # Alternating outer-dim box pruning (resolves huge gapped layouts in O(ndim))
            cur_t_lo, cur_t_hi = t_lo, t_hi
            cur_o_lo, cur_o_hi = o_span
            for _ in range(4):
                pt = _prune_runs_to_box(tb, td, tr, cur_o_lo, cur_o_hi)
                if pt is None:
                    tb = -1
                    break
                tb, td, tr, cur_t_lo, cur_t_hi = pt
                po = _prune_runs_to_box(ob, od, orun, cur_t_lo, cur_t_hi)
                if po is None:
                    tb = -1
                    break
                ob, od, orun, cur_o_lo, cur_o_hi = po
            if tb == -1:
                continue
            if not td and not od:
                if tb < ob + orun and ob < tb + tr:
                    return True
                continue
            # Exact collapsed-run modular circular-arc check (O(1) for arbitrarily large interleaved blocks)
            g_c = 0
            for st_b, _ in td:
                g_c = math.gcd(g_c, st_b)
            for st_b, _ in od:
                g_c = math.gcd(g_c, st_b)
            if g_c > 0 and tr + orun <= g_c:
                d_mod = (ob - tb) % g_c
                if d_mod >= tr and (g_c - d_mod) >= orun:
                    continue
            # Generalized modular residue-set check: test each stride modulus m > 1 so small
            # non-multiple dims (e.g. stride 6 alongside stride 5) still prove disjointness in O(1).
            cand_mods: set[int] = set()
            t_g_c = 0
            for st_b, _ in td:
                if st_b > 1:
                    cand_mods.add(st_b)
                t_g_c = math.gcd(t_g_c, st_b)
            o_g_c = 0
            for st_b, _ in od:
                if st_b > 1:
                    cand_mods.add(st_b)
                o_g_c = math.gcd(o_g_c, st_b)
            if t_g_c > 1:
                cand_mods.add(t_g_c)
            if o_g_c > 1:
                cand_mods.add(o_g_c)
            mod_disjoint = False
            for m in cand_mods:
                t_rem = [d for d in td if (d[0] % m) != 0]
                o_rem = [d for d in od if (d[0] % m) != 0]
                pt = math.prod(sz for _, sz in t_rem) if t_rem else 1
                po = math.prod(sz for _, sz in o_rem) if o_rem else 1
                if pt * tr > 4096 or po * orun > 4096 or (pt * tr + po * orun) > m:
                    continue
                t_starts = {tb % m}
                for st_r, sz_r in t_rem:
                    t_starts = {(v + i_r * st_r) % m for v in t_starts for i_r in range(sz_r)}
                t_bytes_mod = {(v + r) % m for v in t_starts for r in range(tr)}
                if len(t_bytes_mod) >= m:
                    continue
                o_starts = {ob % m}
                for st_r, sz_r in o_rem:
                    o_starts = {(v + i_r * st_r) % m for v in o_starts for i_r in range(sz_r)}
                o_bytes_mod = {(v + r) % m for v in o_starts for r in range(orun)}
                if t_bytes_mod.isdisjoint(o_bytes_mod):
                    mod_disjoint = True
                    break
            if mod_disjoint:
                continue
            # Non-wrapping modular reduction with unsigned & centered signed residues (exact for
            # arbitrarily large interleaved stripes like S=2*D+1 or S=2*D+9 with stride 2*S-2):
            # If both layouts fit inside a common interval of length < m modulo m, any collision
            # implies a collision between the reduced non-wrapping layouts.
            def _collapse_pos_runs(
                base_c: int, dims_c: list[Tuple[int, int]], run_c: int
            ) -> Tuple[int, list[Tuple[int, int]], int]:
                dc = list(dims_c)
                while True:
                    dc.sort()
                    merged = False
                    for idx_c, (st_c, sz_c) in enumerate(dc):
                        if st_c <= run_c:
                            run_c = (sz_c - 1) * st_c + run_c
                            dc.pop(idx_c)
                            merged = True
                            break
                    if not merged:
                        break
                while True:
                    dc.sort()
                    merged = False
                    for i_c in range(len(dc)):
                        sa, na = dc[i_c]
                        prod = sa * na
                        for j_c in range(i_c + 1, len(dc)):
                            if dc[j_c][0] == prod:
                                dc[i_c] = (sa, na * dc[j_c][1])
                                dc.pop(j_c)
                                merged = True
                                break
                        if merged:
                            break
                    if not merged:
                        break
                return base_c, dc, run_c

            def _nonwrapping_mod_disjoint(
                b1: int, d1: list[Tuple[int, int]], r1: int,
                b2: int, d2: list[Tuple[int, int]], r2: int,
                depth: int = 0,
            ) -> bool:
                mods_nw: set[int] = set()
                all_st: list[int] = []
                for st_b, _ in d1:
                    all_st.append(st_b)
                    if st_b > 1:
                        mods_nw.add(st_b)
                        for f in (2, 3, 4):
                            if st_b % f == 0 and st_b // f > 1:
                                mods_nw.add(st_b // f)
                for st_b, _ in d2:
                    all_st.append(st_b)
                    if st_b > 1:
                        mods_nw.add(st_b)
                        for f in (2, 3, 4):
                            if st_b % f == 0 and st_b // f > 1:
                                mods_nw.add(st_b // f)
                diff_g = 0
                for i_s in range(len(all_st)):
                    for j_s in range(i_s + 1, len(all_st)):
                        g_ij = math.gcd(all_st[i_s], all_st[j_s])
                        if g_ij > 1:
                            mods_nw.add(g_ij)
                        if len(all_st) <= 12:
                            d_ij = abs(all_st[i_s] - all_st[j_s])
                            if d_ij > 1:
                                mods_nw.add(d_ij)
                                diff_g = math.gcd(diff_g, d_ij)
                                for f in (2, 3, 4, 5, 6, 8, 10, 12, 16):
                                    if d_ij % f == 0 and d_ij // f > 1:
                                        mods_nw.add(d_ij // f)
                            s_ij = all_st[i_s] + all_st[j_s]
                            if s_ij > 1:
                                mods_nw.add(s_ij)
                                for f in (2, 3, 4, 6, 8):
                                    if s_ij % f == 0 and s_ij // f > 1:
                                        mods_nw.add(s_ij // f)
                            hi_s, lo_s = (
                                (all_st[i_s], all_st[j_s])
                                if all_st[i_s] >= all_st[j_s]
                                else (all_st[j_s], all_st[i_s])
                            )
                            if lo_s > 0:
                                p_prev, p_cur = 0, 1
                                q_prev, q_cur = 1, 0
                                num_cf, den_cf = hi_s, lo_s
                                for _ in range(20):
                                    if den_cf == 0:
                                        break
                                    quot_cf, rem_cf = divmod(num_cf, den_cf)
                                    p_next = quot_cf * p_cur + p_prev
                                    q_next = quot_cf * q_cur + q_prev
                                    cf_pairs = [(p_next, q_next)]
                                    if quot_cf > 1 and q_cur > 0:
                                        cf_pairs.append((p_cur + p_prev, q_cur + q_prev))
                                        if quot_cf > 2:
                                            cf_pairs.append(((quot_cf - 1) * p_cur + p_prev, (quot_cf - 1) * q_cur + q_prev))
                                    for pp_cf, qq_cf in cf_pairs:
                                        if qq_cf > 0 and pp_cf > 0:
                                            for cand_m in (
                                                lo_s // qq_cf,
                                                (lo_s + qq_cf - 1) // qq_cf,
                                                hi_s // pp_cf,
                                                (hi_s + pp_cf - 1) // pp_cf,
                                            ):
                                                if cand_m > 1:
                                                    mods_nw.add(cand_m)
                                                    for f in (2, 3, 4, 5, 6, 8):
                                                        if cand_m % f == 0 and cand_m // f > 1:
                                                            mods_nw.add(cand_m // f)
                                    p_prev, p_cur = p_cur, p_next
                                    q_prev, q_cur = q_cur, q_next
                                    num_cf, den_cf = den_cf, rem_cf
                if diff_g > 1:
                    mods_nw.add(diff_g)
                    for f in (2, 3, 4, 5, 6, 8, 10, 12, 16):
                        if diff_g % f == 0 and diff_g // f > 1:
                            mods_nw.add(diff_g // f)
                for m_nw in mods_nw:
                    for mode in (0, 1):
                        rem1: list[Tuple[int, int]] = []
                        neg_shift1 = 0
                        pos_span1 = r1 - 1
                        for st_b, sz_b in d1:
                            rv = st_b % m_nw
                            if rv == 0:
                                continue
                            if mode == 1 and rv * 2 > m_nw:
                                rs = m_nw - rv
                                rem1.append((rs, sz_b))
                                neg_shift1 += (sz_b - 1) * rs
                            else:
                                rem1.append((rv, sz_b))
                                pos_span1 += (sz_b - 1) * rv
                        span1 = neg_shift1 + pos_span1
                        if span1 >= m_nw:
                            continue
                        rem2: list[Tuple[int, int]] = []
                        neg_shift2 = 0
                        pos_span2 = r2 - 1
                        for st_b, sz_b in d2:
                            rv = st_b % m_nw
                            if rv == 0:
                                continue
                            if mode == 1 and rv * 2 > m_nw:
                                rs = m_nw - rv
                                rem2.append((rs, sz_b))
                                neg_shift2 += (sz_b - 1) * rs
                            else:
                                rem2.append((rv, sz_b))
                                pos_span2 += (sz_b - 1) * rv
                        span2 = neg_shift2 + pos_span2
                        if span2 >= m_nw:
                            continue
                        lo1 = 0
                        hi1 = span1
                        d0 = ((b2 - neg_shift2) - (b1 - neg_shift1)) % m_nw
                        for lo2 in (d0, d0 - m_nw):
                            hi2 = lo2 + span2
                            if max(hi1, hi2) - min(lo1, lo2) >= m_nw:
                                continue
                            if hi1 < lo2 or hi2 < lo1:
                                return True
                            g_nw = 0
                            for rv, _ in rem1:
                                g_nw = math.gcd(g_nw, rv)
                            for rv, _ in rem2:
                                g_nw = math.gcd(g_nw, rv)
                            if g_nw > 1 and r1 + r2 <= g_nw:
                                d_m = (lo2 - lo1) % g_nw
                                if d_m >= r1 and (g_nw - d_m) >= r2:
                                    return True
                            if depth < 3 and (len(rem1) < len(d1) or len(rem2) < len(d2)):
                                nb1, nd1, nr1 = _collapse_pos_runs(lo1, rem1, r1)
                                nb2, nd2, nr2 = _collapse_pos_runs(lo2, rem2, r2)
                                if _nonwrapping_mod_disjoint(nb1, nd1, nr1, nb2, nd2, nr2, depth + 1):
                                    return True
                return False

            if _nonwrapping_mod_disjoint(tb, td, tr, ob, od, orun):
                continue
            lat_ov = _lattice_shifted_box_overlap_exact(tb, td, tr, ob, od, orun)
            if lat_ov is True:
                return True
            if lat_ov is False:
                continue
            mitm_ov = _mitm_overlap_exact_cpu(tb, td, tr, ob, od, orun)
            if mitm_ov is True:
                return True
            if mitm_ov is False:
                continue
            n_t_runs = math.prod(sz for _, sz in td)
            n_o_runs = math.prod(sz for _, sz in od)
            if n_t_runs + n_o_runs <= (1 << 20):
                ref_base = min(cur_t_lo, cur_o_lo)
                t_s = _expand_run_starts_cpu(tb, td, ref_base)
                o_s = _expand_run_starts_cpu(ob, od, ref_base)
                idx = torch.searchsorted(o_s, t_s)
                m_right = idx < o_s.numel()
                if bool(m_right.any().item()):
                    if bool((o_s[idx[m_right]] < t_s[m_right] + tr).any().item()):
                        return True
                m_left = idx > 0
                if bool(m_left.any().item()):
                    if bool((t_s[m_left] < o_s[idx[m_left] - 1] + orun).any().item()):
                        return True
                continue
            return True
        except Exception:
            return True
    return False


@contextlib.contextmanager
def _trust_validated_cu(
    cu_i32: Tensor,
    expected_total_rows: Optional[int],
    *,
    max_sf_tiles: Optional[int] = None,
) -> Generator[None, None, None]:
    """Internal thread-local trust token avoiding redundant cu_seqlens re-validation inside wrappers."""
    stack = getattr(_TRUSTED_CU_TLS, "entries", None)
    if stack is None:
        stack = []
        _TRUSTED_CU_TLS.entries = stack
    entry = (cu_i32, expected_total_rows, max_sf_tiles)
    try:
        stack.append(entry)
        yield
    finally:
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] is entry:
                stack.pop(i)
                break


def _is_trusted_cu(
    cu: Tensor,
    expected_total_rows: Optional[int],
    *,
    max_sf_tiles: Optional[int] = None,
) -> bool:
    stack = getattr(_TRUSTED_CU_TLS, "entries", None)
    if not stack:
        return False
    for entry_cu, entry_rows, entry_tiles in reversed(stack):
        if entry_cu is not cu:
            continue
        if expected_total_rows is not None and entry_rows != expected_total_rows:
            continue
        if max_sf_tiles is not None and (entry_tiles is None or entry_tiles > max_sf_tiles):
            continue
        return True
    return False


def _validate_boundary_flag(
    flag: Optional[Tensor],
    expected_device: torch.device,
    *,
    min_slots: int = 1,
    name: str = "_boundary_flag",
    disjoint_from: Sequence[Optional[Tensor]] = (),
) -> Optional[Tensor]:
    """Validate optional int32 CUDA boundary-flag buffer (alignment, layout, and operand disjointness) before Triton atomics."""
    if flag is None:
        return None
    if not isinstance(flag, Tensor):
        raise TypeError(f"Expected Tensor for {name}, got {type(flag).__name__}")
    if flag.device != expected_device:
        raise ValueError(f"Device mismatch: expected {name} on {expected_device}, got {flag.device}")
    if flag.dtype != torch.int32:
        raise ValueError(f"Expected {name}.dtype == torch.int32, got {flag.dtype}")
    if flag.ndim != 1 or int(flag.numel()) < int(min_slots):
        raise ValueError(
            f"Expected 1D {name} with at least {int(min_slots)} int32 slot(s), got shape {tuple(flag.shape)}"
        )
    if not flag.is_contiguous() or flag.is_neg():
        raise ValueError(f"Expected contiguous non-negative {name} tensor")
    if int(flag.data_ptr()) % 4 != 0:
        raise ValueError(
            f"Expected 4-byte aligned {name} pointer for 32-bit atomics, got data_ptr={hex(int(flag.data_ptr()))}"
        )
    _reject_grad_tracked_out(name, flag)
    if disjoint_from and _tensors_overlap_bytes_exact(flag, *disjoint_from):
        raise ValueError(f"{name} must not overlap operand or routing memory")
    return flag


def _alloc_staged_additive_work(out: Tensor, work_dtype: torch.dtype) -> Tensor:
    """Allocate fresh disjoint contiguous non-negative staging buffer seeded with logical ``out``."""
    work = torch.empty(out.shape, dtype=work_dtype, device=out.device)
    if out.numel() > 0:
        work.copy_(out if out.dtype == work_dtype else out.to(dtype=work_dtype))
    return work


def _can_use_torch_grouped_mm_bf16(device: Optional[torch.device] = None) -> bool:
    """Return True when PyTorch BF16 grouped_mm is exposed AND supported on ``device`` (SM90+)."""
    grouped_mm_fn = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if grouped_mm_fn is None:
        return False
    cap = _cuda_compute_capability(device)
    return cap is not None and cap >= (9, 0)


_ORIG_CUDA_CAP_FN = _cuda_compute_capability


def _require_mxfp8_triton_cuda(device: torch.device, op_name: str) -> None:
    """Validate Triton availability and native FP8 E4M3 CUDA target capability (CC >= 8.9)."""
    if triton is not None and device.type == "cuda" and _cuda_compute_capability is _ORIG_CUDA_CAP_FN:
        idx = device.index
        if idx is not None and idx in _VERIFIED_MXFP8_CUDA_DEVS:
            return
    if triton is None:
        raise RuntimeError(f"{op_name} requires Triton")
    if device.type != "cuda":
        raise ValueError(f"{op_name} requires a CUDA tensor, got {device}")
    if not _is_supported_mxfp8_cuda(device):
        cap = _cuda_compute_capability(device)
        raise RuntimeError(
            f"{op_name} requires CUDA compute capability >= 8.9 (native float8e4nv), got {cap} on {device}"
        )
    if _cuda_compute_capability is _ORIG_CUDA_CAP_FN:
        idx = device.index if device.index is not None else _CUDA_GET_DEVICE()
        _VERIFIED_MXFP8_CUDA_DEVS.add(idx)


def _validate_gemm_out(
    out: Optional[Tensor],
    expected_shape: Tuple[int, ...],
    expected_device: torch.device,
    out_dtype: torch.dtype,
    *,
    require_out: bool = False,
) -> torch.dtype:
    """Validate optional ``out`` shape/device/dtype and ``out_dtype`` before GEMM dispatch."""
    if require_out and out is None:
        raise ValueError("add_to_output=True requires a non-None `out` tensor")
    if out is not None:
        if not isinstance(out, Tensor):
            raise TypeError(f"Expected Tensor for out, got {type(out).__name__}")
        if out.device != expected_device:
            raise ValueError(
                f"Device mismatch: expected out on {expected_device}, got {out.device}"
            )
        if tuple(out.shape) != tuple(expected_shape):
            raise ValueError(
                f"Expected out shape {tuple(expected_shape)}, got {tuple(out.shape)}"
            )
        if out.dtype not in _SUPPORTED_GEMM_OUT_DTYPES:
            raise ValueError(
                f"Unsupported out.dtype {out.dtype}; expected one of {_SUPPORTED_GEMM_OUT_DTYPES}"
            )
        _require_aligned_tensor("out", out)
        _reject_grad_tracked_out("out", out)
        if _tensor_has_internal_overlap(out):
            raise ValueError("Output tensor `out` has internal memory overlap and cannot be safely written")
        return out.dtype
    if out_dtype not in _SUPPORTED_GEMM_OUT_DTYPES:
        raise ValueError(
            f"Unsupported out_dtype {out_dtype}; expected one of {_SUPPORTED_GEMM_OUT_DTYPES}"
        )
    return out_dtype


@contextlib.contextmanager
def _ieee_fp32_matmul_context(device: torch.device) -> Generator[None, None, None]:
    """Disable ambient autocast without mutating process-wide CUDA TF32/FP32 precision knobs."""
    with torch.amp.autocast(device_type=device.type, enabled=False):
        yield


def _mm_f32_exact(a: Tensor, b: Tensor, out: Optional[Tensor] = None) -> Tensor:
    """Execute exact IEEE-754 FP32 matmul immune to autocast and process-wide TF32 settings."""
    _require_aligned_tensor("a", a)
    _require_aligned_tensor("b", b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D matrices for _mm_f32_exact, got {tuple(a.shape)} and {tuple(b.shape)}")
    m, k = int(a.shape[0]), int(a.shape[1])
    kb, n = int(b.shape[0]), int(b.shape[1])
    if k != kb:
        raise ValueError(f"Matrix dim mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}")
    _assert_same_device("a", a, "b", b)
    if out is not None:
        _require_aligned_tensor("out", out)
        _assert_same_device("a", a, "out", out)
        if out.dtype != torch.float32:
            raise ValueError(f"Expected float32 out for _mm_f32_exact, got {out.dtype}")
        if tuple(out.shape) != (m, n):
            raise ValueError(f"Expected out shape {(m, n)}, got {tuple(out.shape)}")
    if m == 0 or n == 0:
        if out is not None:
            return out
        return torch.empty((m, n), dtype=torch.float32, device=a.device)
    if k == 0:
        if out is not None:
            _zero_tensor_logical(out)
            return out
        return torch.zeros((m, n), dtype=torch.float32, device=a.device)
    if a.is_cuda and triton is not None and _triton_mm_f32_ieee_kernel is not None:
        with _maybe_cuda_device(a.device):
            af = _to_contiguous_resolved(a) if a.is_neg() else a
            if af.dtype != torch.float32:
                af = af.float()
            bf = _to_contiguous_resolved(b) if b.is_neg() else b
            if bf.dtype != torch.float32:
                bf = bf.float()
            need_stage = out is not None and (
                out.is_neg()
                or _tensor_has_internal_overlap(out)
                or _tensors_overlap_bytes(out, af)
                or _tensors_overlap_bytes(out, bf)
            )
            dst = (
                torch.empty((m, n), dtype=torch.float32, device=a.device)
                if (out is None or need_stage)
                else out
            )
            block_m = 32
            block_n = 32
            block_k = 16
            num_pid_m = triton.cdiv(m, block_m)
            num_pid_n = triton.cdiv(n, block_n)
            _triton_mm_f32_ieee_kernel[(num_pid_m * num_pid_n,)](
                af,
                bf,
                dst,
                m,
                n,
                k,
                num_pid_n,
                int(af.stride(0)),
                int(af.stride(1)),
                int(bf.stride(0)),
                int(bf.stride(1)),
                int(dst.stride(0)),
                int(dst.stride(1)),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=2,
            )
            if out is not None:
                if need_stage:
                    out.copy_(dst)
                else:
                    _mark_tensor_mutated(out, _record_capture=False)
                return out
            return dst
    with _ieee_fp32_matmul_context(a.device):
        af = a if a.dtype == torch.float32 else a.float()
        bf = b if b.dtype == torch.float32 else b.float()
        if out is not None:
            torch.mm(af, bf, out=out)
            return out
        return torch.mm(af, bf)


def _can_use_quack_sm90_bf16(device: Optional[torch.device] = None) -> bool:
    """Return True when quack is importable AND ``device`` has Hopper SM90+ capability."""
    if not _has_quack_sm90_bf16():
        return False
    cap = _cuda_compute_capability(device)
    return cap is not None and cap >= (9, 0)


def _validate_cu_vals_host(
    raw_vals: Sequence[int],
    *,
    expected_total_rows: Optional[int] = None,
    max_sf_tiles: Optional[int] = None,
) -> list[int]:
    if len(raw_vals) < 1:
        raise ValueError("cu_seqlens must have at least 1 element")
    vals = [int(v) for v in raw_vals]
    if vals[0] != 0:
        raise ValueError(f"cu_seqlens[0] must be 0, got {vals[0]}")
    prev = 0
    for idx, v in enumerate(vals):
        if v < 0 or v > _INT32_MAX:
            raise ValueError(f"cu_seqlens[{idx}] out of [0, INT32_MAX]: {v}")
        if v < prev:
            raise ValueError(f"cu_seqlens must be monotonic non-decreasing: cu[{idx - 1}]={prev} > cu[{idx}]={v}")
        if max_sf_tiles is not None and idx > 0 and v > prev:
            max_tile = (prev >> 7) + (idx - 1) + ((v - prev - 1) >> 7)
            if max_tile >= max_sf_tiles:
                raise ValueError(
                    f"SF buffer has {max_sf_tiles} tiles, but expert {idx - 1} [{prev}:{v}] addresses tile {max_tile}"
                )
        prev = v
    if expected_total_rows is not None and vals[-1] != int(expected_total_rows):
        raise ValueError(
            f"cu_seqlens[-1] ({vals[-1]}) does not match expected total rows ({int(expected_total_rows)})"
        )
    return vals


def _cu_to_i32(
    cu: Tensor,
    device: torch.device,
    *,
    expected_total_rows: Optional[int] = None,
    max_sf_tiles: Optional[int] = None,
) -> Tensor:
    """Validate and convert ``cu_seqlens`` to contiguous ``int32`` on ``device`` (zero host sync on CUDA)."""
    if not isinstance(cu, Tensor):
        raise TypeError(f"Expected Tensor for cu_seqlens, got {type(cu).__name__}")
    if cu.ndim != 1 or int(cu.numel()) < 1:
        raise ValueError(f"Expected 1D non-empty cu_seqlens, got shape {tuple(cu.shape)}")
    if cu.is_floating_point() or cu.is_complex() or cu.dtype == torch.bool:
        raise ValueError(f"cu_seqlens must have integer dtype, got {cu.dtype}")
    if cu.dtype == getattr(torch, "uint64", None):
        raise ValueError("cu_seqlens does not support uint64")
    _require_aligned_tensor("cu_seqlens", cu)

    was_neg = bool(cu.is_neg())
    is_trusted = _is_trusted_cu(
        cu, expected_total_rows, max_sf_tiles=max_sf_tiles
    )
    if (
        is_trusted
        and not was_neg
        and cu.dtype == torch.int32
        and cu.is_contiguous()
        and cu.device == device
    ):
        return cu

    n = int(cu.numel())
    if expected_total_rows is not None and int(expected_total_rows) < 0:
        raise ValueError(f"expected_total_rows must be >= 0, got {int(expected_total_rows)}")
    if n == 1 and expected_total_rows is not None and int(expected_total_rows) > 0:
        raise ValueError(
            f"cu_seqlens with 0 experts (numel=1) cannot match expected total rows ({int(expected_total_rows)})"
        )
    if (
        max_sf_tiles is not None
        and expected_total_rows is not None
        and int(expected_total_rows) > 0
        and int(max_sf_tiles) < _ceil_div(int(expected_total_rows), SF_TILE_M)
    ):
        raise ValueError(
            f"varlen SF buffer tile extent ({int(max_sf_tiles)}) is smaller than minimum "
            f"{_ceil_div(int(expected_total_rows), SF_TILE_M)} for {int(expected_total_rows)} rows"
        )
    capturing = device.type == "cuda" and _is_cuda_stream_capturing(device)

    if cu.device.type == "cpu":
        if device.type == "cuda" and capturing:
            # Cancel lazy neg bit in O(1) first (same storage ptr) so is_pinned() sees the pinned allocation!
            cu_src = torch._neg_view(cu) if was_neg else cu
            if not cu_src.is_pinned():
                raise RuntimeError(
                    "CUDA Graph capture does not accept a pageable CPU `cu_seqlens` tensor "
                    "(pass a persistent CUDA tensor or a contiguous pinned CPU tensor)."
                )
            if not cu_src.is_contiguous():
                raise RuntimeError(
                    "CUDA Graph capture requires a contiguous pinned CPU `cu_seqlens` tensor."
                )
            if triton is None:
                raise RuntimeError(
                    "CUDA Graph capture with live pinned `cu_seqlens` requires Triton on-device validation."
                )
            with torch.cuda.device(device):
                cu_dev = cu_src.to(device=device, non_blocking=True)
                cu_out = torch.empty((n,), dtype=torch.int32, device=device)
                block_e = min(1024, max(16, 1 << (max(1, n) - 1).bit_length()))
                _validate_and_narrow_cu_seqlens_i32_kernel[(1,)](
                    cu_dev,
                    cu_out,
                    n,
                    int(expected_total_rows) if expected_total_rows is not None else 0,
                    int(max_sf_tiles) if max_sf_tiles is not None else 0,
                    HAS_EXPECTED=(expected_total_rows is not None),
                    HAS_MAX_TILES=(max_sf_tiles is not None),
                    NEGATE=was_neg,
                    WRITE_OUT=True,
                    BLOCK_E=block_e,
                    num_warps=(4 if block_e >= 256 else 1),
                )
                _record_graph_mutated_tensor(cu_out, fresh=True)
                return cu_out

        cu_resolved = cu.resolve_neg() if was_neg else cu
        vals = _validate_cu_vals_host(
            cu_resolved.tolist(),
            expected_total_rows=expected_total_rows,
            max_sf_tiles=max_sf_tiles,
        )
        ctx_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else _NULL_CTX
        with ctx_inf:
            if device.type == "cuda":
                with _maybe_cuda_device(device):
                    return torch.tensor(vals, dtype=torch.int32, device=device)
            return torch.tensor(vals, dtype=torch.int32, device=device)

    # Device tensor (CUDA or non-CPU)
    if device.type == "cuda":
        with _maybe_cuda_device(device):
            cu_src = torch._neg_view(cu) if was_neg else cu
            if cu_src.device != device:
                cu_src = cu_src.to(device=device)
            if not cu_src.is_contiguous():
                cu_src = cu_src.contiguous()
            if triton is not None:
                need_write = was_neg or (cu_src.dtype != torch.int32)
                cu_out = torch.empty((n,), dtype=torch.int32, device=device) if need_write else cu_src
                block_e = min(1024, max(16, 1 << (max(1, n) - 1).bit_length()))
                _validate_and_narrow_cu_seqlens_i32_kernel[(1,)](
                    cu_src,
                    cu_out,
                    n,
                    int(expected_total_rows) if expected_total_rows is not None else 0,
                    int(max_sf_tiles) if max_sf_tiles is not None else 0,
                    HAS_EXPECTED=(expected_total_rows is not None),
                    HAS_MAX_TILES=(max_sf_tiles is not None),
                    NEGATE=was_neg,
                    WRITE_OUT=need_write,
                    BLOCK_E=block_e,
                    num_warps=(4 if block_e >= 256 else 1),
                )
                if need_write or cu_out is not cu:
                    _record_graph_mutated_tensor(cu_out, fresh=True)
                return cu_out
            if capturing:
                raise RuntimeError("CUDA Graph capture requires Triton on-device `cu_seqlens` validation.")
            cu_resolved = cu.resolve_neg() if was_neg else cu
            vals = _validate_cu_vals_host(
                cu_resolved.detach().cpu().tolist(),
                expected_total_rows=expected_total_rows,
                max_sf_tiles=max_sf_tiles,
            )
            ctx_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else _NULL_CTX
            with ctx_inf:
                return torch.tensor(vals, dtype=torch.int32, device=device)

    cu_resolved = cu.resolve_neg() if was_neg else cu
    vals = _validate_cu_vals_host(
        cu_resolved.detach().cpu().tolist(),
        expected_total_rows=expected_total_rows,
        max_sf_tiles=max_sf_tiles,
    )
    ctx_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else _NULL_CTX
    with ctx_inf:
        return torch.tensor(vals, dtype=torch.int32, device=device)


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
    dis = os.environ.get("XLLM_DISABLE_MXFP8_DEDUP_ACT_QUANT")
    if dis is not None and dis.strip().lower() in _TRUTHY:
        return False
    val = os.environ.get("XLLM_MXFP8_DEDUP_ACT_QUANT")
    if val is None:
        return True
    s = val.strip()
    if not s:
        return True
    return s.lower() in _TRUTHY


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
    if bool(getattr(module, "_is_fsdp_managed_module", False)):
        return True
    if getattr(module, "_fsdp_wrapped_module", None) is not None:
        return True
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
    # Check FSDP1 flattened-parameter marker independently of FlatParameter import paths.
    for param in module.parameters(recurse=False):
        if bool(getattr(param, "_fsdp_flattened", False)):
            return True
    flat_param_cls: Any = None
    for mod_name in ("torch.distributed.fsdp.flat_param", "torch.distributed.fsdp._flat_param"):
        try:
            import importlib

            flat_param_cls = getattr(importlib.import_module(mod_name), "FlatParameter", None)
            if flat_param_cls is not None:
                break
        except Exception:
            continue
    if flat_param_cls is not None:
        for param in module.parameters(recurse=False):
            if isinstance(param, flat_param_cls) or isinstance(getattr(param, "_base", None), flat_param_cls):
                return True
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
            cpu_offload = getattr(owner, "cpu_offload", None)
            if getattr(cpu_offload, "offload_params", False):
                return True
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
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False):
                return torch.tensor(cu_vals, dtype=torch.int32, device=device)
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
    negate: bool = False,
) -> Tensor:
    """Compute ``[E + 1]`` int32 ``cu_seqlens`` on CUDA with wide int64 bounds validation."""
    _require_aligned_tensor("group_sizes", gs_dev)
    was_neg = bool(negate) or bool(gs_dev.is_neg())
    gs_src = torch._neg_view(gs_dev) if gs_dev.is_neg() else gs_dev
    gs_c = gs_src if gs_src.is_contiguous() else gs_src.contiguous()
    if triton is not None:
        cu_out = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
        has_exp = expected_total_rows is not None
        exp_val = int(expected_total_rows) if has_exp else 0
        block_e = min(1024, max(16, 1 << (max(1, int(num_experts)) - 1).bit_length()))
        num_warps = 4 if block_e >= 256 else 1
        with _maybe_cuda_device(device):
            _checked_group_sizes_to_cu_seqlens_i32_kernel[(1,)](
                gs_c,
                cu_out,
                num_experts,
                exp_val,
                HAS_EXPECTED=has_exp,
                NEGATE=was_neg,
                BLOCK_E=block_e,
                num_warps=num_warps,
            )
        _record_graph_mutated_tensor(cu_out, fresh=True)
        return cu_out
    if _is_cuda_stream_capturing(device):
        raise RuntimeError(
            "CUDA Graph capture with live CUDA/pinned group_sizes requires the Triton "
            "on-device group_sizes validation kernel, which is unavailable."
        )
    gs_resolved = torch._neg_view(gs_c).resolve_neg() if was_neg else gs_c
    gs_vals = gs_resolved.detach().cpu().tolist()
    cu_vals = _prefix_sum_validated_i32(gs_vals, expected_total_rows=expected_total_rows)
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return torch.tensor(cu_vals, dtype=torch.int32, device=device)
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
      - Contiguous pinned CPU tensor (including lazy ``torch._neg_view``): asynchronously copied
        (``non_blocking=True``) from its original pinned storage and validated on-device on every
        replay. Callers must keep the pinned buffer alive for the lifetime of the captured graph.
      - Pageable or non-contiguous pinned CPU tensor: rejected with ``RuntimeError`` during capture.
      - Python ``Sequence[int]``: validated and materialized into a graph-private device buffer
        via by-value scalar writes (zero unpinned H2D copy).
    """
    if expected_total_rows is not None and int(expected_total_rows) < 0:
        raise ValueError(f"expected_total_rows must be >= 0, got {int(expected_total_rows)}")
    if num_experts == 0 and expected_total_rows is not None and int(expected_total_rows) > 0:
        raise ValueError(
            f"Cannot map {int(expected_total_rows)} rows with num_experts=0"
        )
    if isinstance(group_sizes, Tensor):
        if group_sizes.dim() != 1 or int(group_sizes.numel()) != num_experts:
            raise ValueError(
                f"Expected 1D group_sizes of length {num_experts}, got {tuple(group_sizes.shape)}"
            )
        if group_sizes.is_floating_point() or group_sizes.is_complex() or group_sizes.dtype == torch.bool:
            raise ValueError(f"group_sizes tensor must have integer dtype, got {group_sizes.dtype}")
        if group_sizes.dtype == getattr(torch, "uint64", None):
            raise ValueError("group_sizes tensor does not support uint64")
        _require_aligned_tensor("group_sizes", group_sizes)
        was_neg = bool(group_sizes.is_neg())
        if group_sizes.device.type == "cpu":
            if device.type == "cuda" and _is_cuda_stream_capturing(device):
                # Cancel lazy neg bit in O(1) first (same storage ptr) so is_pinned() sees the pinned allocation!
                gs_src = torch._neg_view(group_sizes) if was_neg else group_sizes
                if not gs_src.is_pinned():
                    raise RuntimeError(
                        "CUDA Graph capture does not accept a pageable CPU `group_sizes` tensor "
                        "(pass a persistent CUDA tensor, a contiguous pinned CPU tensor, or a "
                        "Python Sequence[int] for capture-time-constant group sizes)."
                    )
                if not gs_src.is_contiguous():
                    raise RuntimeError(
                        "CUDA Graph capture requires a contiguous pinned CPU `group_sizes` tensor."
                    )
                with torch.cuda.device(device):
                    gs_dev = gs_src.to(device=device, non_blocking=True)
                    return _cuda_group_sizes_to_cu_seqlens_checked(
                        gs_dev, num_experts, device, expected_total_rows=expected_total_rows, negate=was_neg
                    )
            gs_resolved = group_sizes.resolve_neg() if was_neg else group_sizes
            cu_vals = _prefix_sum_validated_i32(
                gs_resolved.tolist(), expected_total_rows=expected_total_rows
            )
            if torch.is_inference_mode_enabled():
                with torch.inference_mode(False):
                    return torch.tensor(cu_vals, dtype=torch.int32, device=device)
            return torch.tensor(cu_vals, dtype=torch.int32, device=device)
        if device.type == "cuda":
            with _maybe_cuda_device(device):
                gs_src = torch._neg_view(group_sizes) if was_neg else group_sizes
                gs_dev = gs_src if gs_src.device == device else gs_src.to(device=device)
                return _cuda_group_sizes_to_cu_seqlens_checked(
                    gs_dev, num_experts, device, expected_total_rows=expected_total_rows, negate=was_neg
                )
        gs_resolved = group_sizes.resolve_neg() if was_neg else group_sizes
        cu_vals = _prefix_sum_validated_i32(
            gs_resolved.detach().cpu().tolist(), expected_total_rows=expected_total_rows
        )
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False):
                return torch.tensor(cu_vals, dtype=torch.int32, device=device)
        return torch.tensor(cu_vals, dtype=torch.int32, device=device)
    if len(group_sizes) != num_experts:
        raise ValueError(f"Expected {num_experts} group sizes, got {len(group_sizes)}")
    cu_vals = _prefix_sum_validated_i32(group_sizes, expected_total_rows=expected_total_rows)
    return _cu_vals_to_gpu_i32(cu_vals, device)


def _interleave_w1_w3(w1: Tensor, w3: Tensor, n: int) -> Tensor:
    e = int(w1.shape[0]) // n
    dim = int(w1.shape[1])
    return torch.stack((w1.view(n, e, dim), w3.view(n, e, dim)), dim=2).reshape(n, 2 * e, dim)


def _safe_view_weight_3d(w: Tensor, shape: Tuple[int, ...]) -> Tensor:
    return _to_contiguous_resolved(w).view(*shape)


def _unpack_w13_3d(
    w1: Optional[Tensor],
    w3: Optional[Tensor],
    w13: Optional[Tensor],
    n: int,
    dim: int,
) -> Tuple[int, Tensor]:
    if n <= 0:
        raise ValueError(f"num_experts must be > 0 to unpack weights, got {n}")
    if w13 is not None:
        if w1 is not None or w3 is not None:
            raise ValueError("Pass either w13 or (w1, w3), not both")
        if w13.ndim != 2 or int(w13.shape[0]) % (2 * n) != 0 or int(w13.shape[1]) != dim:
            raise ValueError(
                f"Expected 2D w13 of shape (2*{n}*E, {dim}), got {tuple(w13.shape)}"
            )
        e = int(w13.shape[0]) // (2 * n)
        return e, _safe_view_weight_3d(w13, (n, 2 * e, dim))
    if w1 is None or w3 is None:
        raise ValueError("Must pass either w13 or both (w1, w3)")
    if w1.ndim != 2 or w3.ndim != 2 or w1.shape != w3.shape:
        raise ValueError(
            f"Expected matching 2D (w1, w3), got {tuple(w1.shape)} and {tuple(w3.shape)}"
        )
    if int(w1.shape[0]) % n != 0 or int(w1.shape[1]) != dim:
        raise ValueError(
            f"Expected 2D w1/w3 of shape ({n}*E, {dim}), got {tuple(w1.shape)}"
        )
    e = int(w1.shape[0]) // n
    w1_c = _to_contiguous_resolved(w1)
    w3_c = _to_contiguous_resolved(w3)
    _assert_same_device("w1", w1_c, "w3", w3_c)
    return e, _interleave_w1_w3(w1_c, w3_c, n)


def _compute_e8m0_scale_rceil(max_abs: Tensor, target_max: float = F8E4M3_MAX) -> Tensor:
    """Compute full-range biased UE8M0 scale bytes matching B300 PTX ``cvt.rp.satfinite.ue8m0x2.f32``.

    Mapping for ``ratio = max_abs / target_max``:
      - ``nonfinite`` -> ``0xFF`` (E8M0 NaN)
      - ``0 <= ratio <= 2^-127`` (``bits <= 0x00400000``) -> ``0x00`` (scale ``2^-127``)
      - ``2^-127 < ratio <= 2^-126`` -> ``0x01`` (scale ``2^-126``)
      - ``ratio > 2^-126`` -> ``ceil(log2(ratio)) + 127``, clamped to ``0xFE`` (scale ``2^127``).
    """
    max_abs_f32 = max_abs.to(torch.float32)
    nonfinite = ~torch.isfinite(max_abs_f32)
    safe_max_abs = torch.where(nonfinite, torch.zeros_like(max_abs_f32), max_abs_f32)
    ratio_i32 = (safe_max_abs / float(target_max)).contiguous().view(torch.int32)
    scale_biased = torch.where(
        ratio_i32 <= 0x00400000,
        torch.zeros_like(ratio_i32),
        torch.bitwise_right_shift(ratio_i32 + 0x007FFFFF, MBITS_F32),
    )
    scale_u8 = torch.clamp(scale_biased, max=254).to(torch.uint8)
    return torch.where(nonfinite, torch.full_like(scale_u8, E8M0_NAN_BYTE), scale_u8)


def _e8m0_u8_to_inv_scale_fp32(scale_u8: Tensor) -> Tensor:
    """Exact FP32 reciprocal ``2^(127 - scale_u8)`` for quantization (0x00 -> 2^127, 0xFE -> 2^-127, 0xFF -> 0.0)."""
    u8_i32 = scale_u8.to(torch.int32)
    normal_bits = torch.bitwise_left_shift(254 - u8_i32, MBITS_F32)
    bits = torch.where(u8_i32 == 254, torch.full_like(normal_bits, 0x00400000), normal_bits)
    bits = torch.where(u8_i32 == E8M0_NAN_BYTE, torch.zeros_like(bits), bits)
    return bits.view(torch.float32)


def _e8m0_u8_to_fp32(scale_u8: Tensor) -> Tensor:
    return _e8m0_u8_to_dequant_fp32(scale_u8)


def _e8m0_u8_to_dequant_fp32(scale_u8: Tensor) -> Tensor:
    u8_i32 = scale_u8.to(torch.int32)
    normal = torch.bitwise_left_shift(u8_i32, MBITS_F32).view(torch.float32)
    val = torch.where(u8_i32 == 0, torch.full_like(normal, 2.0**-127), normal)
    return torch.where(u8_i32 == E8M0_NAN_BYTE, torch.full_like(val, float("nan")), val)


def _e8m0_u8_to_dequant_fp64(scale_u8: Tensor) -> Tensor:
    """Bit-exact OCP MX E8M0 decode to normal FP64 (0x00 -> 2^-127, 0xFE -> 2^127, 0xFF -> qNaN)."""
    u8_i64 = scale_u8.to(torch.int64)
    normal_bits = torch.bitwise_left_shift(u8_i64 + 896, 52)
    bits = torch.where(u8_i64 == E8M0_NAN_BYTE, torch.full_like(normal_bits, 0x7FF8000000000000), normal_bits)
    return bits.view(torch.float64)


def _quantize_blocks_f32_non_laundering(blocks_f32: Tensor, reduce_dims: Tuple[int, ...]) -> Tuple[Tensor, Tensor]:
    nonfinite = ~torch.isfinite(blocks_f32)
    has_nonfinite = nonfinite
    for d in sorted(reduce_dims):
        has_nonfinite = has_nonfinite.any(dim=d, keepdim=True)
    finite_abs = torch.where(nonfinite, torch.zeros_like(blocks_f32), torch.abs(blocks_f32))
    max_abs = torch.amax(finite_abs, dim=reduce_dims, keepdim=True)
    scale_u8 = _compute_e8m0_scale_rceil(max_abs, F8E4M3_MAX)
    scale_u8 = torch.where(has_nonfinite, torch.full_like(scale_u8, E8M0_NAN_BYTE), scale_u8)

    inv_scale_fp32 = _e8m0_u8_to_inv_scale_fp32(scale_u8)
    data_lp = torch.clamp(blocks_f32 * inv_scale_fp32, min=-F8E4M3_MAX, max=F8E4M3_MAX)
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
    _as_e8m0(scale_2d_or_3d)
    _reject_unsupported_ad("pack_sf_128x4", ("scale_2d_or_3d", scale_2d_or_3d), ("out", out))
    is_2d = scale_2d_or_3d.ndim == 2
    if is_2d:
        scale_3d = scale_2d_or_3d.unsqueeze(0)
    else:
        if scale_2d_or_3d.ndim != 3:
            raise ValueError(f"Expected 2D or 3D scale tensor, got {tuple(scale_2d_or_3d.shape)}")
        scale_3d = scale_2d_or_3d

    orig_dtype = scale_3d.dtype
    batch_l, mn, sf_k = scale_3d.shape
    rm = _ceil_div(mn, SF_TILE_M)
    rk = _ceil_div(sf_k, SF_TILE_K)
    mn_pad = rm * SF_TILE_M
    sf_k_pad = rk * SF_TILE_K

    out_e8: Optional[Tensor] = None
    if out is not None:
        out_e8 = _as_e8m0(out)
        _assert_same_device("scale_2d_or_3d", scale_3d, "out", out_e8)
        _reject_grad_tracked_out("out", out)
        expected_shape = (rm, rk, 32, 4, 4) if is_2d else (batch_l, rm, rk, 32, 4, 4)
        if tuple(out_e8.shape) != expected_shape:
            raise ValueError(f"Expected out shape {expected_shape}, got {tuple(out_e8.shape)}")
        if _tensor_has_internal_overlap(out_e8):
            raise ValueError("Output tensor `out` has internal memory overlap and cannot be safely written")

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
        assert out_e8 is not None
        out_e8.view(torch.uint8).copy_(swizzled.squeeze(0) if is_2d else swizzled)
        _record_graph_mutated_tensor(out)
        return out
    res = (swizzled.squeeze(0) if is_2d else swizzled).view(orig_dtype)
    _record_graph_mutated_tensor(res, fresh=True)
    return res


def unpack_sf_128x4(blocked: Tensor, mn: int, sf_k: int) -> Tensor:
    """Unswizzle ``(rm, rk, 32, 4, 4)`` or ``(L, rm, rk, 32, 4, 4)`` blocked SF atoms back to ``(L, mn, sf_k)``."""
    _as_e8m0(blocked)
    _reject_unsupported_ad("unpack_sf_128x4", ("blocked", blocked))
    if mn < 0 or sf_k < 0:
        raise ValueError(f"Expected non-negative logical extents (mn, sf_k), got ({mn}, {sf_k})")
    is_5d = blocked.ndim == 5
    b6 = blocked.unsqueeze(0) if is_5d else blocked
    if b6.ndim != 6 or tuple(b6.shape[3:]) != (32, 4, 4):
        raise ValueError(f"Bad blocked SF shape {tuple(blocked.shape)}")
    batch_l, rm, rk = int(b6.shape[0]), int(b6.shape[1]), int(b6.shape[2])
    min_rm = _ceil_div(mn, SF_TILE_M)
    min_rk = _ceil_div(sf_k, SF_TILE_K)
    if rm < min_rm or rk < min_rk:
        raise ValueError(
            f"Blocked SF tile dims ({rm}, {rk}) smaller than required ({min_rm}, {min_rk}) for ({mn}, {sf_k})"
        )
    orig_dtype = blocked.dtype
    u8 = b6.contiguous().view(torch.uint8)
    u8 = u8.transpose(3, 4).reshape(batch_l, rm, rk, SF_TILE_M, SF_TILE_K)
    u8 = u8.permute(0, 1, 3, 2, 4).reshape(batch_l, rm * SF_TILE_M, rk * SF_TILE_K)
    out = u8[:, :mn, :sf_k].contiguous().view(orig_dtype)
    res = out.squeeze(0) if is_5d else out
    _record_graph_mutated_tensor(res, fresh=True)
    return res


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

    def _validate_primary_tile_scales(self, is_2d: bool, e: int, mn: int, k: int) -> Tensor:
        assert self.tile_scales is not None
        if mn % MXFP8_BLOCK_SIZE != 0 or k % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"qdata matrix dims ({mn}, {k}) must be divisible by {MXFP8_BLOCK_SIZE}")
        sc_e8 = _as_e8m0(self.tile_scales)
        _assert_same_device("qdata", self.qdata, "tile_scales", sc_e8)
        exp_ts = (
            (mn // MXFP8_BLOCK_SIZE, k // MXFP8_BLOCK_SIZE)
            if is_2d
            else (e, mn // MXFP8_BLOCK_SIZE, k // MXFP8_BLOCK_SIZE)
        )
        if tuple(sc_e8.shape) != exp_ts:
            raise ValueError(f"Expected tile_scales shape {exp_ts}, got {tuple(sc_e8.shape)}")
        return sc_e8

    def _validate_all_packed_sf(
        self, e: int, mn: int, k: int
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        fp_e8: Optional[Tensor] = None
        if self.fprop_sf_packed is not None:
            if k % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"qdata last dim ({k}) must be divisible by {MXFP8_BLOCK_SIZE}")
            exp_fp = (e, _ceil_div(mn, SF_TILE_M), _ceil_div(k // MXFP8_BLOCK_SIZE, SF_TILE_K), 32, 4, 4)
            fp_e8 = _as_e8m0(self.fprop_sf_packed)
            _assert_same_device("qdata", self.qdata, "fprop_sf_packed", fp_e8)
            if fp_e8.ndim not in (5, 6):
                raise ValueError(f"Expected 5D or 6D fprop_sf_packed, got shape {tuple(fp_e8.shape)}")
            fp_6d = fp_e8.unsqueeze(0) if fp_e8.ndim == 5 else fp_e8
            if tuple(fp_6d.shape) != exp_fp:
                raise ValueError(f"Expected fprop_sf_packed shape {exp_fp}, got {tuple(fp_e8.shape)}")
        dg_e8: Optional[Tensor] = None
        if self.dgrad_sf_packed is not None:
            if mn % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"qdata dim -2 ({mn}) must be divisible by {MXFP8_BLOCK_SIZE}")
            exp_dg = (e, _ceil_div(k, SF_TILE_M), _ceil_div(mn // MXFP8_BLOCK_SIZE, SF_TILE_K), 32, 4, 4)
            dg_e8 = _as_e8m0(self.dgrad_sf_packed)
            _assert_same_device("qdata", self.qdata, "dgrad_sf_packed", dg_e8)
            if dg_e8.ndim not in (5, 6):
                raise ValueError(f"Expected 5D or 6D dgrad_sf_packed, got shape {tuple(dg_e8.shape)}")
            dg_6d = dg_e8.unsqueeze(0) if dg_e8.ndim == 5 else dg_e8
            if tuple(dg_6d.shape) != exp_dg:
                raise ValueError(f"Expected dgrad_sf_packed shape {exp_dg}, got {tuple(dg_e8.shape)}")
        return fp_e8, dg_e8

    def fprop_scale(self, *, sf_pad_byte: int = 0) -> Tensor:
        _reject_unsupported_ad(
            "MXFP8Weight32x32.fprop_scale",
            ("tile_scales", self.tile_scales),
            ("fprop_sf_packed", self.fprop_sf_packed),
            ("dgrad_sf_packed", self.dgrad_sf_packed),
        )
        if self.qdata.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D qdata, got shape {tuple(self.qdata.shape)}")
        is_2d = self.qdata.ndim == 2
        e = 1 if is_2d else int(self.qdata.shape[0])
        mn, k = int(self.qdata.shape[-2]), int(self.qdata.shape[-1])
        if self.tile_scales is not None:
            sc_e8 = self._validate_primary_tile_scales(is_2d, e, mn, k)
        else:
            sc_e8 = None
            if k % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"qdata last dim ({k}) must be divisible by {MXFP8_BLOCK_SIZE}")
        sf_e8, _ = self._validate_all_packed_sf(e, mn, k)
        if sc_e8 is None:
            if sf_e8 is None:
                raise ValueError("MXFP8Weight32x32 has tile_scales=None and missing fprop_sf_packed")
            src_packed = sf_e8
            if is_2d and src_packed.ndim == 6:
                src_packed = src_packed.squeeze(0)
            elif (not is_2d) and src_packed.ndim == 5:
                src_packed = src_packed.unsqueeze(0)
            if (int(sf_pad_byte) & 0xFF) == self.packed_sf_pad_byte:
                return src_packed
            sc_2d = unpack_sf_128x4(src_packed, mn, k // MXFP8_BLOCK_SIZE)
            return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)
        # Always materialize from authoritative primary ``tile_scales`` so packed scales can never
        # go stale under storage aliases, concurrent threads, or unwrapped/pre-bound graph replays.
        sc_2d = (
            sc_e8.contiguous()
            .view(torch.uint8)
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-2)
            .contiguous()
            .view(sc_e8.dtype)
        )
        return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)

    def dgrad_scale(self, *, sf_pad_byte: int = 0) -> Tensor:
        _reject_unsupported_ad(
            "MXFP8Weight32x32.dgrad_scale",
            ("tile_scales", self.tile_scales),
            ("fprop_sf_packed", self.fprop_sf_packed),
            ("dgrad_sf_packed", self.dgrad_sf_packed),
        )
        if self.qdata.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D qdata, got shape {tuple(self.qdata.shape)}")
        is_2d = self.qdata.ndim == 2
        e = 1 if is_2d else int(self.qdata.shape[0])
        m, k = int(self.qdata.shape[-2]), int(self.qdata.shape[-1])
        if self.tile_scales is not None:
            sc_e8 = self._validate_primary_tile_scales(is_2d, e, m, k)
        else:
            sc_e8 = None
            if m % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"qdata dim -2 ({m}) must be divisible by {MXFP8_BLOCK_SIZE}")
        _, sf_e8 = self._validate_all_packed_sf(e, m, k)
        if sc_e8 is None:
            if sf_e8 is None:
                raise ValueError("MXFP8Weight32x32 has tile_scales=None and missing dgrad_sf_packed")
            src_packed = sf_e8
            if is_2d and src_packed.ndim == 6:
                src_packed = src_packed.squeeze(0)
            elif (not is_2d) and src_packed.ndim == 5:
                src_packed = src_packed.unsqueeze(0)
            if (int(sf_pad_byte) & 0xFF) == self.packed_sf_pad_byte:
                return src_packed
            sc_2d = unpack_sf_128x4(src_packed, k, m // MXFP8_BLOCK_SIZE)
            return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)
        sc_2d = (
            sc_e8.contiguous()
            .view(torch.uint8)
            .transpose(-1, -2)
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-2)
            .contiguous()
            .view(sc_e8.dtype)
        )
        return pack_sf_128x4(sc_2d, pad_byte=sf_pad_byte)

    def dequantize(self, *, out_dtype: torch.dtype = torch.float32) -> Tensor:
        use_f64 = out_dtype == torch.float64
        _as_e4m3(self.qdata)
        _reject_unsupported_ad(
            "MXFP8Weight32x32.dequantize",
            ("qdata", self.qdata),
            ("tile_scales", self.tile_scales),
            ("fprop_sf_packed", self.fprop_sf_packed),
            ("dgrad_sf_packed", self.dgrad_sf_packed),
        )
        if self.qdata.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D qdata, got shape {tuple(self.qdata.shape)}")
        is_2d = self.qdata.ndim == 2
        e = 1 if is_2d else int(self.qdata.shape[0])
        mn, k = int(self.qdata.shape[-2]), int(self.qdata.shape[-1])
        self._validate_all_packed_sf(e, mn, k)
        if self.tile_scales is None:
            if self.fprop_sf_packed is None:
                raise ValueError("MXFP8Weight32x32 has tile_scales=None and missing fprop_sf_packed")
            if k % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"qdata last dim ({k}) must be divisible by {MXFP8_BLOCK_SIZE}")
            sf_k = k // MXFP8_BLOCK_SIZE
            sf_e8 = _as_e8m0(self.fprop_sf_packed)
            _assert_same_device("qdata", self.qdata, "fprop_sf_packed", sf_e8)
            if sf_e8.ndim not in (5, 6):
                raise ValueError(f"Expected 5D or 6D fprop_sf_packed, got shape {tuple(sf_e8.shape)}")
            sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
            if tuple(sf_6d.shape[3:]) != (32, 4, 4):
                raise ValueError(f"Expected packed fprop_sf_packed atom shape (..., 32, 4, 4), got {tuple(sf_e8.shape)}")
            exp_sf = (e, _ceil_div(mn, SF_TILE_M), _ceil_div(sf_k, SF_TILE_K), 32, 4, 4)
            if tuple(sf_6d.shape) != exp_sf:
                raise ValueError(f"Expected fprop_sf_packed shape {exp_sf}, got {tuple(sf_e8.shape)}")
            if e == 0 or mn == 0 or k == 0:
                return torch.empty(self.qdata.shape, dtype=out_dtype, device=self.qdata.device)
            if self.qdata.is_cuda and triton is not None and _is_supported_mxfp8_cuda(self.qdata.device):
                return dequant_dense_3d_bf16(self.qdata, sf_6d, quant_dim=-1, out_dtype=out_dtype)
            q_raw, neg_q = _prep_e4m3_for_dequant(self.qdata)
            q_val = q_raw.to(torch.float64 if use_f64 else torch.float32)
            if neg_q:
                q_val = -q_val
            q_3d = q_val.unsqueeze(0) if is_2d else q_val
            sc_3d = unpack_sf_128x4(sf_6d, mn, sf_k)
            sc_u8 = sc_3d.contiguous().view(torch.uint8)
            sc_val = (
                _e8m0_u8_to_dequant_fp64(sc_u8) if use_f64 else _e8m0_u8_to_dequant_fp32(sc_u8)
            ).repeat_interleave(MXFP8_BLOCK_SIZE, dim=-1)
            res_3d = q_3d * sc_val
            res = res_3d.squeeze(0) if is_2d else res_3d
            out_t = res if res.dtype == out_dtype else res.to(out_dtype)
            _record_graph_mutated_tensor(out_t, fresh=True)
            return out_t
        if mn % MXFP8_BLOCK_SIZE != 0 or k % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"qdata matrix dims ({mn}, {k}) must be divisible by {MXFP8_BLOCK_SIZE}")
        sc_e8 = _as_e8m0(self.tile_scales)
        _assert_same_device("qdata", self.qdata, "tile_scales", sc_e8)
        exp_ts = (
            (mn // MXFP8_BLOCK_SIZE, k // MXFP8_BLOCK_SIZE)
            if is_2d
            else (e, mn // MXFP8_BLOCK_SIZE, k // MXFP8_BLOCK_SIZE)
        )
        if tuple(sc_e8.shape) != exp_ts:
            raise ValueError(f"Expected tile_scales shape {exp_ts}, got {tuple(sc_e8.shape)}")
        if e == 0 or mn == 0 or k == 0:
            return torch.empty(self.qdata.shape, dtype=out_dtype, device=self.qdata.device)
        q_raw, neg_q = _prep_e4m3_for_dequant(self.qdata)
        q_val = q_raw.to(torch.float64 if use_f64 else torch.float32)
        if neg_q:
            q_val = -q_val
        sc_u8 = sc_e8.contiguous().view(torch.uint8)
        sc_val = (
            (_e8m0_u8_to_dequant_fp64(sc_u8) if use_f64 else _e8m0_u8_to_dequant_fp32(sc_u8))
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-2)
            .repeat_interleave(MXFP8_BLOCK_SIZE, dim=-1)
        )
        res = q_val * sc_val
        out_t = res if res.dtype == out_dtype else res.to(out_dtype)
        _record_graph_mutated_tensor(out_t, fresh=True)
        return out_t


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

    @triton.jit
    def _to_logical_i64(raw_src, NEGATE: tl.constexpr):
        """Convert integer tensor/scalar (optionally wrap-negated in source dtype) to int64 without UB/overflow."""
        if (
            raw_src.dtype == tl.uint8
            or raw_src.dtype == tl.uint16
            or raw_src.dtype == tl.uint32
        ):
            raw_i64 = raw_src.to(tl.uint64).to(tl.int64, bitcast=True)
            if not NEGATE:
                return raw_i64
            if raw_src.dtype == tl.uint8:
                mod_v = tl.cast(256, tl.int64)
            elif raw_src.dtype == tl.uint16:
                mod_v = tl.cast(65536, tl.int64)
            else:
                mod_v = tl.cast(4294967296, tl.int64)
            return tl.where(raw_i64 == 0, tl.cast(0, tl.int64), mod_v - raw_i64)
        raw_i64 = raw_src.to(tl.int64)
        if not NEGATE:
            return raw_i64
        if raw_src.dtype == tl.int8:
            min_v = tl.cast(-128, tl.int64)
        elif raw_src.dtype == tl.int16:
            min_v = tl.cast(-32768, tl.int64)
        elif raw_src.dtype == tl.int32:
            min_v = tl.cast(-2147483648, tl.int64)
        else:
            min_v = tl.cast(-1, tl.int64) - tl.cast(9223372036854775807, tl.int64)
        safe = tl.where(raw_i64 == min_v, tl.cast(0, tl.int64), raw_i64)
        return tl.where(raw_i64 == min_v, raw_i64, tl.cast(0, tl.int64) - safe)

    @triton.jit
    def _triton_mm_f32_ieee_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M: tl.int64,
        N: tl.int64,
        K: tl.int64,
        num_pid_n: tl.int64,
        stride_am: tl.int64,
        stride_ak: tl.int64,
        stride_bk: tl.int64,
        stride_bn: tl.int64,
        stride_cm: tl.int64,
        stride_cn: tl.int64,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        a_base = a_ptr + offs_m[:, None] * stride_am
        b_base = b_ptr + offs_n[None, :] * stride_bn
        k = tl.cast(0, tl.int64)
        while k < K:
            k_idx = k + offs_k
            mask_k = k_idx < K
            a_tile = tl.load(
                a_base + k_idx[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_base + k_idx[:, None] * stride_bk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a_tile, b_tile, acc, input_precision="ieee")
            k += BLOCK_K
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit(debug=True)
    def _validate_and_narrow_cu_seqlens_i32_kernel(
        IN_PTR,
        OUT_PTR,
        N: tl.int64,
        EXPECTED_TOTAL: tl.int64,
        MAX_SF_TILES: tl.int64,
        HAS_EXPECTED: tl.constexpr,
        HAS_MAX_TILES: tl.constexpr,
        NEGATE: tl.constexpr,
        WRITE_OUT: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        first_src = tl.load(IN_PTR + 0)
        first_v = _to_logical_i64(first_src, NEGATE)
        tl.device_assert(first_v == 0, "cu_seqlens[0] must be 0")

        offs_base = tl.arange(0, BLOCK_E).to(tl.int64)
        z64 = tl.cast(0, tl.int64)
        start = z64
        while start < N:
            offs = start + offs_base
            mask = offs < N
            raw_src = tl.load(IN_PTR + offs, mask=mask, other=0)
            prev_offs = tl.maximum(offs - 1, z64)
            prev_src = tl.load(IN_PTR + prev_offs, mask=mask, other=0)
            vals = _to_logical_i64(raw_src, NEGATE)
            prev_vals = tl.where(offs == 0, z64, _to_logical_i64(prev_src, NEGATE))
            tl.device_assert(
                (~mask) | ((vals >= 0) & (vals <= 2147483647)),
                "cu_seqlens entry out of [0, INT32_MAX]",
            )
            tl.device_assert(
                (~mask) | (vals >= prev_vals),
                "cu_seqlens must be monotonic non-decreasing",
            )
            if HAS_MAX_TILES:
                is_nonempty_expert = mask & (offs > 0) & (vals > prev_vals)
                safe_prev = tl.where(is_nonempty_expert, prev_vals, z64)
                safe_vals = tl.where(is_nonempty_expert, vals, tl.cast(1, tl.int64))
                max_tile = (safe_prev >> 7) + (offs - 1) + ((safe_vals - safe_prev - 1) >> 7)
                tl.device_assert(
                    (~is_nonempty_expert) | (max_tile < MAX_SF_TILES),
                    "varlen SF buffer tile extent is smaller than addressed expert tile",
                )
            if WRITE_OUT:
                tl.store(OUT_PTR + offs, vals.to(tl.int32), mask=mask)
            start += BLOCK_E

        last_src = tl.load(IN_PTR + (N - 1))
        last_v = _to_logical_i64(last_src, NEGATE)
        if HAS_EXPECTED:
            tl.device_assert(
                last_v == EXPECTED_TOTAL,
                "cu_seqlens[-1] does not match expected total rows",
            )

    @triton.jit(debug=True)
    def _checked_group_sizes_to_cu_seqlens_i32_kernel(
        GS_PTR,
        CU_PTR,
        NUM_EXPERTS: tl.int64,
        EXPECTED_TOTAL: tl.int64,
        HAS_EXPECTED: tl.constexpr,
        NEGATE: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        tl.store(CU_PTR + 0, tl.cast(0, tl.int32))
        z64 = tl.cast(0, tl.int64)
        acc = z64
        offs_base = tl.arange(0, BLOCK_E).to(tl.int64)
        start = z64
        while start < NUM_EXPERTS:
            offs = start + offs_base
            mask = offs < NUM_EXPERTS
            raw_src = tl.load(GS_PTR + offs, mask=mask, other=0)
            vals = _to_logical_i64(raw_src, NEGATE)
            tl.device_assert(
                (~mask) | ((vals >= 0) & (vals <= 2147483647)),
                "group_sizes entry out of [0, INT32_MAX]",
            )
            safe_vals = tl.where(mask & (vals >= 0) & (vals <= 2147483647), vals, z64)
            chunk_prefix = tl.cumsum(safe_vals, axis=0) + acc
            tl.device_assert(
                (~mask) | (chunk_prefix <= 2147483647),
                "cumulative group_sizes exceeds INT32_MAX",
            )
            tl.store(CU_PTR + offs + 1, chunk_prefix.to(tl.int32), mask=mask)
            acc = acc + tl.sum(safe_vals, axis=0)
            start += BLOCK_E
        if HAS_EXPECTED:
            tl.device_assert(
                acc == EXPECTED_TOTAL,
                "sum(group_sizes) does not match packed row count",
            )

    @_jit_no_spec(
        do_not_specialize=("NUM_EXPERTS",),
        do_not_specialize_on_alignment=("CU_PTR", "OUT_PTR"),
    )
    def _compute_varlen_k_cu_blks_i32_kernel(
        CU_PTR,
        OUT_PTR,
        NUM_EXPERTS: tl.int64,
        BLOCK_E: tl.constexpr,
    ):
        tl.store(OUT_PTR + 0, tl.cast(0, tl.int32))
        z64 = tl.cast(0, tl.int64)
        acc = z64
        offs_base = tl.arange(0, BLOCK_E).to(tl.int64)
        start = z64
        while start < NUM_EXPERTS:
            offs = start + offs_base
            mask = offs < NUM_EXPERTS
            c0 = tl.load(CU_PTR + offs, mask=mask, other=0).to(tl.int64)
            c1 = tl.load(CU_PTR + offs + 1, mask=mask, other=0).to(tl.int64)
            k_len = tl.maximum(c1 - c0, z64)
            blks = tl.where(mask, (k_len + 31) >> 5, z64)
            chunk_prefix = tl.cumsum(blks, axis=0) + acc
            tl.store(OUT_PTR + offs + 1, chunk_prefix.to(tl.int32), mask=mask)
            acc = acc + tl.sum(blks, axis=0)
            start += BLOCK_E

    @triton.jit
    def _decode_e8m0_to_f32(scale_u32):
        """Bit-exact OCP MX E8M0 decode: 0x00 -> 2^-127, 0xFF -> quiet NaN, else 2^(u8-127)."""
        is_special = (scale_u32 == 0) | (scale_u32 == 255)
        scale_bits = (scale_u32 << 23) | tl.where(is_special, 0x00400000, 0).to(tl.uint32)
        return scale_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_e8m0_to_f64(scale_u32):
        """Bit-exact OCP MX E8M0 decode to normal FP64: 0x00 -> 2^-127, 0xFE -> 2^127, 0xFF -> qNaN."""
        normal_bits = (scale_u32.to(tl.uint64) + 896) << 52
        bits = tl.where(scale_u32 == 255, tl.cast(0x7FF8000000000000, tl.uint64), normal_bits)
        return bits.to(tl.float64, bitcast=True)

    @triton.jit
    def _compute_e8m0_rceil_stats(x_f32, axis: tl.constexpr):
        """Compute full-range B300 RCEIL UE8M0 scales along ``axis`` (non-laundering NaN/Inf).

        Matches PTX ``cvt.rp.satfinite.ue8m0x2.f32`` bit-for-bit, including byte ``0x00``
        (``2^-127``) for ``0 <= max_abs / 448 <= 2^-127``. Returns ``inv_scale_f32``
        (exact power-of-two multiplier) so ``x * inv_scale_f32`` avoids subnormal division.
        """
        bits = x_f32.to(tl.uint32, bitcast=True)
        is_nonfinite = (bits & 0x7F800000) == 0x7F800000
        has_nonfinite = tl.max(is_nonfinite.to(tl.int32), axis=axis) != 0

        abs_x = tl.where(is_nonfinite, 0.0, tl.abs(x_f32))
        max_abs = tl.max(abs_x, axis=axis)

        scaled = tl.div_rn(max_abs, 448.0)
        s_bits = scaled.to(tl.int32, bitcast=True)
        scale_biased = tl.where(s_bits <= 0x00400000, 0, (s_bits + 0x007FFFFF) >> 23)
        scale_biased = tl.minimum(scale_biased, 254)
        scale_u8_i32 = tl.where(has_nonfinite, 255, scale_biased)

        inv_bits = tl.where(
            scale_u8_i32 == 255,
            tl.cast(0, tl.uint32),
            tl.where(
                scale_u8_i32 == 254,
                tl.cast(0x00400000, tl.uint32),
                ((254 - scale_u8_i32).to(tl.uint32)) << 23,
            ),
        )
        inv_scale_f32 = inv_bits.to(tl.float32, bitcast=True)
        scale_deq_f32 = _decode_e8m0_to_f32(scale_u8_i32.to(tl.uint32))
        return scale_u8_i32, inv_scale_f32, scale_deq_f32, is_nonfinite

    @triton.jit
    def _compute_e8m0_rceil_stats_risk(x_f32, axis: tl.constexpr):
        """Same as ``_compute_e8m0_rceil_stats`` plus per-block scalar exponent-boundary ``sf_risk``."""
        bits = x_f32.to(tl.uint32, bitcast=True)
        is_nonfinite = (bits & 0x7F800000) == 0x7F800000
        has_nonfinite = tl.max(is_nonfinite.to(tl.int32), axis=axis) != 0

        abs_x = tl.where(is_nonfinite, 0.0, tl.abs(x_f32))
        max_abs = tl.max(abs_x, axis=axis)

        scaled = tl.div_rn(max_abs, 448.0)
        s_bits = scaled.to(tl.int32, bitcast=True)
        scale_biased = tl.where(s_bits <= 0x00400000, 0, (s_bits + 0x007FFFFF) >> 23)
        scale_biased = tl.minimum(scale_biased, 254)
        scale_u8_i32 = tl.where(has_nonfinite, 255, scale_biased)

        inv_bits = tl.where(
            scale_u8_i32 == 255,
            tl.cast(0, tl.uint32),
            tl.where(
                scale_u8_i32 == 254,
                tl.cast(0x00400000, tl.uint32),
                ((254 - scale_u8_i32).to(tl.uint32)) << 23,
            ),
        )
        inv_scale_f32 = inv_bits.to(tl.float32, bitcast=True)
        scale_deq_f32 = _decode_e8m0_to_f32(scale_u8_i32.to(tl.uint32))
        # When scale_u8_i32 < 255 all elements in the block are finite; any block with scale >= 171 or
        # (scale <= 72 and nonzero max_abs) is in the exponent-boundary fallback risk zone.
        sf_risk = (scale_u8_i32 < 255) & ((scale_u8_i32 >= 171) | ((scale_u8_i32 <= 72) & (max_abs > 0.0)))
        return scale_u8_i32, inv_scale_f32, scale_deq_f32, sf_risk

    @triton.jit
    def _quant_e8m0_to_q_f32_and_scale_f64(x_f32, axis: tl.constexpr):
        """Quantize a 2D block along ``axis`` (0 or 1) into ``(q_f32, scale_f64)`` without overflow."""
        scale_u8_i32, inv_scale_f32, _, is_nonfinite = _compute_e8m0_rceil_stats(x_f32, axis=axis)
        inv_b = inv_scale_f32[:, None] if axis == 1 else inv_scale_f32[None, :]
        y = tl.minimum(tl.maximum(x_f32 * inv_b, -448.0), 448.0)
        q_f32 = tl.where(is_nonfinite, float("nan"), y.to(tl.float8e4nv).to(tl.float32))
        scale_f64 = _decode_e8m0_to_f64(scale_u8_i32.to(tl.uint32))
        return q_f32, scale_f64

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
        boundary_flag_ptr,
        total_m,
        dim,
        sf_k,
        rk,
        k_tiles,
        num_experts,
        bsearch_steps,
        total_tiles: tl.int64,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
        NEGATE_Q: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        k_tiles64 = tl.cast(k_tiles, tl.int64)
        rk64 = tl.cast(rk, tl.int64)
        dim64 = tl.cast(dim, tl.int64)
        total_m64 = tl.cast(total_m, tl.int64)
        sf_k64 = tl.cast(sf_k, tl.int64)
        num_experts64 = tl.cast(num_experts, tl.int64)

        while pid < total_tiles:
            pid_m = pid // k_tiles64
            pid_k = pid % k_tiles64

            rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            row_mask = rows < total_m64
            rows_safe = tl.minimum(rows, total_m64 - 1)

            # Fixed-point int64 binary search over cu_seqlens_m[0..num_experts] (zero host sync, M_e==0 safe)
            lo = tl.zeros([BLOCK_M], dtype=tl.int64)
            hi = tl.full([BLOCK_M], num_experts64, dtype=tl.int64)
            for _ in range(bsearch_steps):
                mid = lo + ((hi - lo) >> 1)
                c_mid = tl.load(cu_ptr + mid).to(tl.int64)
                go_right = c_mid <= rows_safe
                lo = tl.where(go_right, mid, lo)
                hi = tl.where(go_right, hi, mid)

            cu_start = tl.load(cu_ptr + lo).to(tl.int64)
            local_m = rows_safe - cu_start
            tile_offset = (cu_start >> 7) + lo
            m_tile = tile_offset + (local_m >> 7)
            m_in_tile = local_m & 127
            m_sub4 = m_in_tile >> 5
            m_mod32 = m_in_tile & 31

            bk = pid_k * BLOCK_SF_K + tl.arange(0, BLOCK_SF_K).to(tl.int64)
            bk_mask = bk < sf_k64
            k_tile = bk >> 2
            k_inner = bk & 3

            sf_off = (
                (m_tile[:, None] * rk64 + k_tile[None, :]) * 512
                + m_mod32[:, None] * 16
                + m_sub4[:, None] * 4
                + k_inner[None, :]
            )
            sf_mask = row_mask[:, None] & bk_mask[None, :]
            scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=sf_mask, other=0).to(tl.uint32)

            cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
            col_mask = cols < dim64
            elem_mask = row_mask[:, None] & col_mask[None, :]
            elem_off = rows[:, None] * dim64 + cols[None, :]

            q_f32 = tl.load(qx_ptr + elem_off, mask=elem_mask, other=0.0).to(tl.float32)
            if NEGATE_Q:
                q_f32 = -q_f32
            if USE_FP64:
                scale_f64 = _decode_e8m0_to_f64(scale_u32)
                val_blk = tl.reshape(q_f32.to(tl.float64), [BLOCK_M, BLOCK_SF_K, 32]) * scale_f64[:, :, None]
                tl.store(out_ptr + elem_off, tl.reshape(val_blk, [BLOCK_M, BLOCK_SF_K * 32]), mask=elem_mask)
            else:
                scale_f32 = _decode_e8m0_to_f32(scale_u32)  # [BLOCK_M, BLOCK_SF_K]
                q_blk = tl.reshape(q_f32, [BLOCK_M, BLOCK_SF_K, 32])
                val_blk = q_blk * scale_f32[:, :, None]
                val_2d = tl.reshape(val_blk, [BLOCK_M, BLOCK_SF_K * 32])
                out_cast = val_2d.to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + elem_off, out_cast, mask=elem_mask)
                if HAS_BOUNDARY_FLAG:
                    sf_risk = (scale_u32 < 255) & ((scale_u32 >= 171) | (scale_u32 <= 72))
                    sf_risk_2d = tl.reshape(
                        tl.broadcast_to(sf_risk[:, :, None], [BLOCK_M, BLOCK_SF_K, 32]),
                        [BLOCK_M, BLOCK_SF_K * 32],
                    )
                    q_fin_nz = ((q_f32.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000) & (q_f32 != 0.0)
                    hit = elem_mask & q_fin_nz & sf_risk_2d
                    if tl.max(tl.reshape(hit.to(tl.int32), [BLOCK_M * BLOCK_SF_K * 32]), axis=0) != 0:
                        tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @triton.jit
    def _dequant_dense_3d_dimm1_kernel(
        wq_ptr,
        sf_u8_ptr,
        out_ptr,
        boundary_flag_ptr,
        n_rows,
        k_cols,
        sf_k,
        rn,
        rk,
        n_row_tiles,
        k_tiles,
        stride_qb: tl.int64,
        stride_qn: tl.int64,
        stride_ob: tl.int64,
        stride_on: tl.int64,
        total_tiles: tl.int64,
        BLOCK_N: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
        NEGATE_Q: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        k_tiles64 = tl.cast(k_tiles, tl.int64)
        n_row_tiles64 = tl.cast(n_row_tiles, tl.int64)
        n_rows64 = tl.cast(n_rows, tl.int64)
        k_cols64 = tl.cast(k_cols, tl.int64)
        sf_k64 = tl.cast(sf_k, tl.int64)
        rn64 = tl.cast(rn, tl.int64)
        rk64 = tl.cast(rk, tl.int64)

        while pid < total_tiles:
            pid_bn = pid // k_tiles64
            pid_k = pid % k_tiles64
            b = pid_bn // n_row_tiles64
            pid_n = pid_bn % n_row_tiles64

            rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            row_mask = rows < n_rows64
            n_tile = rows >> 7
            n_in_tile = rows & 127
            n_sub4 = n_in_tile >> 5
            n_mod32 = n_in_tile & 31

            bk = pid_k * BLOCK_SF_K + tl.arange(0, BLOCK_SF_K).to(tl.int64)
            bk_mask = bk < sf_k64
            k_tile = bk >> 2
            k_inner = bk & 3

            sf_off = (
                ((b * rn64 + n_tile[:, None]) * rk64 + k_tile[None, :]) * 512
                + n_mod32[:, None] * 16
                + n_sub4[:, None] * 4
                + k_inner[None, :]
            )
            sf_mask = row_mask[:, None] & bk_mask[None, :]
            scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=sf_mask, other=0).to(tl.uint32)

            cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
            col_mask = cols < k_cols64
            elem_mask = row_mask[:, None] & col_mask[None, :]

            q_off = b * stride_qb + rows[:, None] * stride_qn + cols[None, :]
            o_off = b * stride_ob + rows[:, None] * stride_on + cols[None, :]

            q_f32 = tl.load(wq_ptr + q_off, mask=elem_mask, other=0.0).to(tl.float32)
            if NEGATE_Q:
                q_f32 = -q_f32
            if USE_FP64:
                scale_f64 = _decode_e8m0_to_f64(scale_u32)
                val_blk = tl.reshape(q_f32.to(tl.float64), [BLOCK_N, BLOCK_SF_K, 32]) * scale_f64[:, :, None]
                tl.store(out_ptr + o_off, tl.reshape(val_blk, [BLOCK_N, BLOCK_SF_K * 32]), mask=elem_mask)
            else:
                scale_f32 = _decode_e8m0_to_f32(scale_u32)
                val_blk = tl.reshape(q_f32, [BLOCK_N, BLOCK_SF_K, 32]) * scale_f32[:, :, None]
                val_2d = tl.reshape(val_blk, [BLOCK_N, BLOCK_SF_K * 32])
                out_cast = val_2d.to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + o_off, out_cast, mask=elem_mask)
                if HAS_BOUNDARY_FLAG:
                    sf_risk = (scale_u32 < 255) & ((scale_u32 >= 171) | (scale_u32 <= 72))
                    sf_risk_2d = tl.reshape(
                        tl.broadcast_to(sf_risk[:, :, None], [BLOCK_N, BLOCK_SF_K, 32]),
                        [BLOCK_N, BLOCK_SF_K * 32],
                    )
                    q_fin_nz = ((q_f32.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000) & (q_f32 != 0.0)
                    hit = elem_mask & q_fin_nz & sf_risk_2d
                    if tl.max(tl.reshape(hit.to(tl.int32), [BLOCK_N * BLOCK_SF_K * 32]), axis=0) != 0:
                        tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @triton.jit
    def _dequant_dense_3d_dimm2_kernel(
        wq_ptr,
        sf_u8_ptr,
        out_ptr,
        boundary_flag_ptr,
        k_rows,
        n_cols,
        sf_k,
        rn,
        r_sfk,
        n_tiles,
        stride_qb: tl.int64,
        stride_qk: tl.int64,
        stride_ob: tl.int64,
        stride_ok: tl.int64,
        total_tiles: tl.int64,
        BLOCK_N: tl.constexpr,
        NEGATE_Q: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Dequantize 3D (E, K, N) quantized along dim=-2 (K) with packed SF (E, rn, r_sfk, 32, 4, 4)."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        n_tiles64 = tl.cast(n_tiles, tl.int64)
        sf_k64 = tl.cast(sf_k, tl.int64)
        k_rows64 = tl.cast(k_rows, tl.int64)
        n_cols64 = tl.cast(n_cols, tl.int64)
        rn64 = tl.cast(rn, tl.int64)
        rsfk64 = tl.cast(r_sfk, tl.int64)

        while pid < total_tiles:
            pid_bk = pid // n_tiles64
            pid_n = pid % n_tiles64
            b = pid_bk // sf_k64
            bk = pid_bk % sf_k64

            cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            col_mask = cols < n_cols64

            n_tile = cols >> 7
            n_in_tile = cols & 127
            n_sub4 = n_in_tile >> 5
            n_mod32 = n_in_tile & 31
            k_tile = bk >> 2
            k_inner = bk & 3

            sf_off = (
                ((b * rn64 + n_tile) * rsfk64 + k_tile) * 512
                + n_mod32 * 16
                + n_sub4 * 4
                + k_inner
            )
            scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=col_mask, other=0).to(tl.uint32)

            rows = bk * 32 + tl.arange(0, 32).to(tl.int64)
            row_mask = rows < k_rows64
            elem_mask = row_mask[:, None] & col_mask[None, :]

            q_off = b * stride_qb + rows[:, None] * stride_qk + cols[None, :]
            o_off = b * stride_ob + rows[:, None] * stride_ok + cols[None, :]

            q_f32 = tl.load(wq_ptr + q_off, mask=elem_mask, other=0.0).to(tl.float32)
            if NEGATE_Q:
                q_f32 = -q_f32
            if USE_FP64:
                scale_f64 = _decode_e8m0_to_f64(scale_u32)
                tl.store(out_ptr + o_off, q_f32.to(tl.float64) * scale_f64[None, :], mask=elem_mask)
            else:
                scale_f32 = _decode_e8m0_to_f32(scale_u32)  # [BLOCK_N]
                val_f32 = q_f32 * scale_f32[None, :]
                out_cast = val_f32.to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + o_off, out_cast, mask=elem_mask)
                if HAS_BOUNDARY_FLAG:
                    sf_risk = ((scale_u32 < 255) & ((scale_u32 >= 171) | (scale_u32 <= 72)))[None, :]
                    q_fin_nz = ((q_f32.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000) & (q_f32 != 0.0)
                    hit = elem_mask & q_fin_nz & sf_risk
                    if tl.max(tl.reshape(hit.to(tl.int32), [32 * BLOCK_N]), axis=0) != 0:
                        tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @triton.jit
    def _dequant_weight_32x32_kernel(
        wq_ptr,
        sc_u8_ptr,
        out_ptr,
        boundary_flag_ptr,
        tiles_per_e: tl.int64,
        nk_tiles: tl.int64,
        stride_qb: tl.int64,
        stride_qm: tl.int64,
        stride_sb: tl.int64,
        stride_sm: tl.int64,
        stride_ob: tl.int64,
        stride_om: tl.int64,
        total_tiles: tl.int64,
        NEGATE_Q: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Direct dequantization from (qdata [E,M,K], tile_scales [E,M//32,K//32]) -> out_dtype."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        while pid < total_tiles:
            b = pid // tiles_per_e
            tile_id = pid % tiles_per_e
            bm = tile_id // nk_tiles
            bk = tile_id % nk_tiles

            scale_u32 = tl.load(
                sc_u8_ptr + b * stride_sb + bm * stride_sm + bk
            ).to(tl.uint32)

            rows = bm * 32 + tl.arange(0, 32).to(tl.int64)[:, None]
            cols = bk * 32 + tl.arange(0, 32).to(tl.int64)[None, :]
            q_off = b * stride_qb + rows * stride_qm + cols
            o_off = b * stride_ob + rows * stride_om + cols

            q_f32 = tl.load(wq_ptr + q_off).to(tl.float32)
            if NEGATE_Q:
                q_f32 = -q_f32
            if USE_FP64:
                scale_f64 = _decode_e8m0_to_f64(scale_u32)
                tl.store(out_ptr + o_off, q_f32.to(tl.float64) * scale_f64)
            else:
                scale_f32 = _decode_e8m0_to_f32(scale_u32)
                val_f32 = q_f32 * scale_f32
                out_cast = val_f32.to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + o_off, out_cast)
                if HAS_BOUNDARY_FLAG:
                    sf_risk = (scale_u32 < 255) & ((scale_u32 >= 171) | (scale_u32 <= 72))
                    if sf_risk:
                        q_fin_nz = ((q_f32.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000) & (q_f32 != 0.0)
                        if tl.max(tl.reshape(q_fin_nz.to(tl.int32), [1024]), axis=0) != 0:
                            tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @triton.jit
    def _dequant_varlen_k_to_row_kernel(
        q_row_ptr,
        sf_u8_ptr,
        cu_ptr,
        out_row_ptr,
        boundary_flag_ptr,
        total_k,
        mn,
        total_tiles,
        mn_tiles,
        num_experts,
        bsearch_steps,
        total_work: tl.int64,
        BLOCK_K: tl.constexpr,
        BLOCK_MN: tl.constexpr,
        NEGATE_Q: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Dequantize varlen_k (q_row [total_K, MN], sf [1, rm, T, 32, 4, 4]) -> out_row [total_K, MN]."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        mn_tiles64 = tl.cast(mn_tiles, tl.int64)
        tt64 = tl.cast(total_tiles, tl.int64)
        mn64 = tl.cast(mn, tl.int64)
        total_k64 = tl.cast(total_k, tl.int64)
        num_experts64 = tl.cast(num_experts, tl.int64)

        while pid < total_work:
            pid_k = pid // mn_tiles64
            pid_mn = pid % mn_tiles64

            ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = ks < total_k64
            ks_safe = tl.minimum(ks, total_k64 - 1)

            lo = tl.zeros([BLOCK_K], dtype=tl.int64)
            hi = tl.full([BLOCK_K], num_experts64, dtype=tl.int64)
            for _ in range(bsearch_steps):
                mid = lo + ((hi - lo) >> 1)
                c_mid = tl.load(cu_ptr + mid).to(tl.int64)
                go_right = c_mid <= ks_safe
                lo = tl.where(go_right, mid, lo)
                hi = tl.where(go_right, hi, mid)

            cu_start = tl.load(cu_ptr + lo).to(tl.int64)
            local_k = ks_safe - cu_start
            tile_offset = (cu_start >> 7) + lo
            k_tile = tile_offset + (local_k >> 7)
            k_inner = (local_k >> 5) & 3

            mns = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN).to(tl.int64)
            mn_mask = mns < mn64
            m_tile = mns >> 7
            m_in_tile = mns & 127
            m_sub4 = m_in_tile >> 5
            m_mod32 = m_in_tile & 31

            sf_off = (
                (m_tile[None, :] * tt64 + k_tile[:, None]) * 512
                + m_mod32[None, :] * 16
                + m_sub4[None, :] * 4
                + k_inner[:, None]
            )
            elem_mask = k_mask[:, None] & mn_mask[None, :]
            scale_u32 = tl.load(sf_u8_ptr + sf_off, mask=elem_mask, other=0).to(tl.uint32)

            off = ks[:, None] * mn64 + mns[None, :]
            q_f32 = tl.load(q_row_ptr + off, mask=elem_mask, other=0.0).to(tl.float32)
            if NEGATE_Q:
                q_f32 = -q_f32
            if USE_FP64:
                scale_f64 = _decode_e8m0_to_f64(scale_u32)
                tl.store(out_row_ptr + off, q_f32.to(tl.float64) * scale_f64, mask=elem_mask)
            else:
                scale_f32 = _decode_e8m0_to_f32(scale_u32)
                val_f32 = q_f32 * scale_f32
                out_cast = val_f32.to(out_row_ptr.dtype.element_ty)
                tl.store(out_row_ptr + off, out_cast, mask=elem_mask)
                if HAS_BOUNDARY_FLAG:
                    sf_risk = (scale_u32 < 255) & ((scale_u32 >= 171) | (scale_u32 <= 72))
                    q_fin_nz = ((q_f32.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000) & (q_f32 != 0.0)
                    hit = elem_mask & q_fin_nz & sf_risk
                    if tl.max(tl.reshape(hit.to(tl.int32), [BLOCK_K * BLOCK_MN]), axis=0) != 0:
                        tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    # -------------------------------------------------------------------------
    # B. Fused single-pass quant_dequant kernels: HP -> exact MXFP8-quantized BF16
    # -------------------------------------------------------------------------

    @_jit_no_spec(
        do_not_specialize=("total_m", "k_tiles", "total_tiles"),
        do_not_specialize_on_alignment=("boundary_flag_ptr",),
    )
    def _quant_dequant_1x32_row_bf16_kernel(
        x_ptr,
        out_ptr,
        boundary_flag_ptr,
        total_m: tl.int64,
        k_cols,
        k_tiles: tl.int64,
        total_tiles: tl.int64,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        k_tiles64 = tl.cast(k_tiles, tl.int64)
        total_m64 = tl.cast(total_m, tl.int64)
        k_cols64 = tl.cast(k_cols, tl.int64)

        while pid < total_tiles:
            pid_m = pid // k_tiles64
            pid_k = pid % k_tiles64

            rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            row_mask = rows < total_m64
            cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
            col_mask = cols < k_cols64
            mask = row_mask[:, None] & col_mask[None, :]
            offs = rows[:, None] * k_cols64 + cols[None, :]

            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            x_blk = tl.reshape(x, [BLOCK_M, BLOCK_SF_K, 32])
            _, inv_scale, scale_deq, sf_risk = _compute_e8m0_rceil_stats_risk(x_blk, axis=2)

            y = tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0)
            q_f32 = y.to(tl.float8e4nv).to(tl.float32)
            out_blk = q_f32 * scale_deq[:, :, None]
            out_2d = tl.reshape(out_blk, [BLOCK_M, BLOCK_SF_K * 32])
            out_bf16 = out_2d.to(tl.bfloat16)
            tl.store(out_ptr + offs, out_bf16, mask=mask)
            if HAS_BOUNDARY_FLAG:
                if tl.max(tl.reshape(sf_risk.to(tl.int32), [BLOCK_M * BLOCK_SF_K]), axis=0) != 0:
                    tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("m_rows", "n_tiles", "tiles_per_e", "total_tiles"),
        do_not_specialize_on_alignment=("boundary_flag_ptr",),
    )
    def _quant_dequant_1x32_col_bf16_kernel(
        x_ptr,
        out_ptr,
        boundary_flag_ptr,
        m_rows: tl.int64,
        n_cols: tl.int64,
        n_tiles: tl.int64,
        tiles_per_e: tl.int64,
        stride_xb: tl.int64,
        stride_xm: tl.int64,
        stride_ob: tl.int64,
        stride_om: tl.int64,
        total_tiles: tl.int64,
        BLOCK_N: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
    ):
        """Single-pass 1x32 col-wise (along dim=-2) quant_dequant -> BF16 (handles arbitrary M % 32 != 0)."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        m_rows64 = tl.cast(m_rows, tl.int64)
        n_cols64 = tl.cast(n_cols, tl.int64)

        while pid < total_tiles:
            b = pid // tiles_per_e
            rem = pid % tiles_per_e
            pid_n = rem % n_tiles
            bm = rem // n_tiles

            rows = bm * 32 + tl.arange(0, 32).to(tl.int64)
            row_mask = rows < m_rows64
            cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            col_mask = cols < n_cols64
            mask = row_mask[:, None] & col_mask[None, :]

            x_off = b * stride_xb + rows[:, None] * stride_xm + cols[None, :]
            o_off = b * stride_ob + rows[:, None] * stride_om + cols[None, :]

            x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
            _, inv_scale, scale_deq, sf_risk = _compute_e8m0_rceil_stats_risk(x, axis=0)

            y = tl.minimum(tl.maximum(x * inv_scale[None, :], -448.0), 448.0)
            q_f32 = y.to(tl.float8e4nv).to(tl.float32)
            out_f32 = q_f32 * scale_deq[None, :]
            out_bf16 = out_f32.to(tl.bfloat16)
            tl.store(out_ptr + o_off, out_bf16, mask=mask)
            if HAS_BOUNDARY_FLAG:
                if tl.max((col_mask & sf_risk).to(tl.int32), axis=0) != 0:
                    tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("tiles_per_e", "nk_tiles", "total_tiles"),
        do_not_specialize_on_alignment=("boundary_flag_ptr",),
    )
    def _quant_dequant_32x32_bf16_kernel(
        w_ptr,
        out_ptr,
        boundary_flag_ptr,
        tiles_per_e: tl.int64,
        nk_tiles: tl.int64,
        stride_wb: tl.int64,
        stride_wm: tl.int64,
        stride_ob: tl.int64,
        stride_om: tl.int64,
        total_tiles: tl.int64,
        HAS_BOUNDARY_FLAG: tl.constexpr,
    ):
        """Single-pass 2D 32x32 tile-constant RCEIL quant_dequant -> BF16."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        while pid < total_tiles:
            b = pid // tiles_per_e
            tile_id = pid % tiles_per_e
            bm = tile_id // nk_tiles
            bk = tile_id % nk_tiles

            rows = bm * 32 + tl.arange(0, 32).to(tl.int64)[:, None]
            cols = bk * 32 + tl.arange(0, 32).to(tl.int64)[None, :]
            w_off = b * stride_wb + rows * stride_wm + cols
            o_off = b * stride_ob + rows * stride_om + cols

            x = tl.load(w_ptr + w_off).to(tl.float32)
            x_flat = tl.reshape(x, [1024])
            _, inv_scale, scale_deq, sf_risk = _compute_e8m0_rceil_stats_risk(x_flat, axis=0)

            y = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0)
            q_f32 = y.to(tl.float8e4nv).to(tl.float32)
            out_f32 = q_f32 * scale_deq
            out_bf16 = out_f32.to(tl.bfloat16)
            tl.store(out_ptr + o_off, out_bf16)
            if HAS_BOUNDARY_FLAG:
                if sf_risk:
                    tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("n_tiles", "num_experts", "bsearch_steps"),
        do_not_specialize_on_alignment=("boundary_flag_ptr", "cu_ptr", "cu_blks_ptr"),
    )
    def _quant_dequant_varlen_k_bf16_kernel(
        x_ptr,
        out_ptr,
        boundary_flag_ptr,
        cu_ptr,
        cu_blks_ptr,
        mn,
        n_tiles: tl.int64,
        num_experts: tl.int64,
        bsearch_steps: tl.int64,
        BLOCK_N: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
    ):
        """Zero-sync per-expert isolated 1x32 col-wise quant_dequant along cu_seqlens_k -> BF16 [total_K, MN]."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        n_tiles64 = tl.cast(n_tiles, tl.int64)
        mn64 = tl.cast(mn, tl.int64)
        num_experts64 = tl.cast(num_experts, tl.int64)

        total_blks = tl.load(cu_blks_ptr + num_experts64).to(tl.int64)
        total_work = total_blks * n_tiles64

        while pid < total_work:
            pid_n = pid % n_tiles64
            pid_blk = pid // n_tiles64

            # int64 binary search over cu_blks[0..num_experts] for expert e owning pid_blk
            lo = tl.cast(0, tl.int64)
            hi = num_experts64
            for _ in range(bsearch_steps):
                mid = lo + ((hi - lo) >> 1)
                c_mid = tl.load(cu_blks_ptr + mid).to(tl.int64)
                go_right = c_mid <= pid_blk
                lo = tl.where(go_right, mid, lo)
                hi = tl.where(go_right, hi, mid)

            blk_base = tl.load(cu_blks_ptr + lo).to(tl.int64)
            local_blk = pid_blk - blk_base
            k_start = tl.load(cu_ptr + lo).to(tl.int64)
            k_end = tl.load(cu_ptr + lo + 1).to(tl.int64)

            rows = k_start + local_blk * 32 + tl.arange(0, 32).to(tl.int64)
            row_mask = rows < k_end
            cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            col_mask = cols < mn64
            mask = row_mask[:, None] & col_mask[None, :]
            offs = rows[:, None] * mn64 + cols[None, :]

            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            _, inv_scale, scale_deq, sf_risk = _compute_e8m0_rceil_stats_risk(x, axis=0)

            y = tl.minimum(tl.maximum(x * inv_scale[None, :], -448.0), 448.0)
            q_f32 = y.to(tl.float8e4nv).to(tl.float32)
            out_f32 = q_f32 * scale_deq[None, :]
            out_bf16 = out_f32.to(tl.bfloat16)
            tl.store(out_ptr + offs, out_bf16, mask=mask)
            if HAS_BOUNDARY_FLAG:
                if tl.max((col_mask & sf_risk).to(tl.int32), axis=0) != 0:
                    tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    # -------------------------------------------------------------------------
    # C. Fused Activation + quant_dequant kernels (MoE SwiGLU & tanh-GELU)
    # -------------------------------------------------------------------------

    @_jit_no_spec(
        do_not_specialize=("total_m", "k_tiles", "total_tiles"),
        do_not_specialize_on_alignment=("boundary_flag_ptr",),
    )
    def _fused_swiglu_quant_dequant_bf16_kernel(
        g13_ptr,
        h_hat_ptr,
        boundary_flag_ptr,
        total_m: tl.int64,
        he,
        k_tiles: tl.int64,
        total_tiles: tl.int64,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
    ):
        """Interleaved g13 [M, 2*H_e] -> exact 1x32 MXFP8 quant_dequant SwiGLU h_hat [M, H_e] BF16."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        k_tiles64 = tl.cast(k_tiles, tl.int64)
        total_m64 = tl.cast(total_m, tl.int64)
        he64 = tl.cast(he, tl.int64)

        while pid < total_tiles:
            pid_m = pid // k_tiles64
            pid_k = pid % k_tiles64

            rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            row_mask = rows < total_m64
            cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
            col_mask = cols < he64
            mask = row_mask[:, None] & col_mask[None, :]

            g_base = rows[:, None] * (2 * he64) + cols[None, :] * 2
            gate = tl.load(g13_ptr + g_base, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(g13_ptr + g_base + 1, mask=mask, other=0.0).to(tl.float32)
            h_f32 = gate * tl.sigmoid(gate) * up

            h_blk = tl.reshape(h_f32, [BLOCK_M, BLOCK_SF_K, 32])
            _, inv_scale, scale_deq, sf_risk = _compute_e8m0_rceil_stats_risk(h_blk, axis=2)

            y = tl.minimum(tl.maximum(h_blk * inv_scale[:, :, None], -448.0), 448.0)
            q_f32 = y.to(tl.float8e4nv).to(tl.float32)
            out_2d = tl.reshape(q_f32 * scale_deq[:, :, None], [BLOCK_M, BLOCK_SF_K * 32])
            out_bf16 = out_2d.to(tl.bfloat16)
            tl.store(h_hat_ptr + rows[:, None] * he64 + cols[None, :], out_bf16, mask=mask)
            if HAS_BOUNDARY_FLAG:
                if tl.max(tl.reshape(sf_risk.to(tl.int32), [BLOCK_M * BLOCK_SF_K]), axis=0) != 0:
                    tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("h_tiles", "num_experts", "bsearch_steps"),
        do_not_specialize_on_alignment=("cu_ptr", "cu_blks_ptr", "flags_ptr"),
    )
    def _fused_swiglu_bwd_dual_varlen_k_bf16_kernel(
        g13_ptr,
        dh_ptr,
        cu_ptr,
        cu_blks_ptr,
        h_col_hat_ptr,
        dg13_col_hat_ptr,
        dg13_row_hat_ptr,
        flags_ptr,
        he,
        h_tiles: tl.int64,
        num_experts: tl.int64,
        bsearch_steps: tl.int64,
        NEED_H_COL: tl.constexpr,
        NEED_DG13_COL: tl.constexpr,
        NEED_DG13_ROW: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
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
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        h_tiles64 = tl.cast(h_tiles, tl.int64)
        he64 = tl.cast(he, tl.int64)
        num_experts64 = tl.cast(num_experts, tl.int64)

        total_blks = tl.load(cu_blks_ptr + num_experts64).to(tl.int64)
        total_work = total_blks * h_tiles64

        while pid < total_work:
            pid_blk = pid // h_tiles64
            pid_h = pid % h_tiles64

            lo = tl.cast(0, tl.int64)
            hi = num_experts64
            for _ in range(bsearch_steps):
                mid = lo + ((hi - lo) >> 1)
                c_mid = tl.load(cu_blks_ptr + mid).to(tl.int64)
                go_right = c_mid <= pid_blk
                lo = tl.where(go_right, mid, lo)
                hi = tl.where(go_right, hi, mid)

            blk_base = tl.load(cu_blks_ptr + lo).to(tl.int64)
            local_blk = pid_blk - blk_base
            k_start = tl.load(cu_ptr + lo).to(tl.int64)
            k_end = tl.load(cu_ptr + lo + 1).to(tl.int64)

            rows = k_start + local_blk * 32 + tl.arange(0, 32).to(tl.int64)
            row_mask = rows < k_end

            cols_h = pid_h * 32 + tl.arange(0, 32).to(tl.int64)
            col_h_mask = cols_h < he64
            mask_h = row_mask[:, None] & col_h_mask[None, :]

            cols_g = pid_h * 64 + tl.arange(0, 64).to(tl.int64)
            col_g_mask = cols_g < (2 * he64)
            mask_g = row_mask[:, None] & col_g_mask[None, :]

            g_off = rows[:, None] * (2 * he64) + cols_g[None, :]
            h_off = rows[:, None] * he64 + cols_h[None, :]

            # Single coalesced 128B load of interleaved g13 [32, 64] -> split to gate/up [32, 32]
            g13_raw = tl.load(g13_ptr + g_off, mask=mask_g, other=0.0).to(tl.float32)
            gate, up = tl.split(tl.reshape(g13_raw, [32, 32, 2]))

            sig = tl.sigmoid(gate)
            silu = gate * sig
            if NEED_H_COL:
                h_f32 = silu * up
                _, inv_h, sdeq_h, r_h = _compute_e8m0_rceil_stats_risk(h_f32, axis=0)
                yh = tl.minimum(tl.maximum(h_f32 * inv_h[None, :], -448.0), 448.0)
                qh = yh.to(tl.float8e4nv).to(tl.float32)
                h_col_hat = qh * sdeq_h[None, :]
                h_col_bf16 = h_col_hat.to(tl.bfloat16)
                tl.store(h_col_hat_ptr + h_off, h_col_bf16, mask=mask_h)
                if HAS_BOUNDARY_FLAG:
                    if tl.max((col_h_mask & r_h).to(tl.int32), axis=0) != 0:
                        tl.atomic_or(flags_ptr + 0, tl.cast(1, tl.int32))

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
                    _, inv_g, sdeq_g, r_g = _compute_e8m0_rceil_stats_risk(d_gate, axis=0)
                    yg = tl.minimum(tl.maximum(d_gate * inv_g[None, :], -448.0), 448.0)
                    qg = yg.to(tl.float8e4nv).to(tl.float32)
                    dg_col_hat = qg * sdeq_g[None, :]

                    _, inv_u, sdeq_u, r_u = _compute_e8m0_rceil_stats_risk(d_up, axis=0)
                    yu = tl.minimum(tl.maximum(d_up * inv_u[None, :], -448.0), 448.0)
                    qu = yu.to(tl.float8e4nv).to(tl.float32)
                    du_col_hat = qu * sdeq_u[None, :]

                    dg_col_2d = tl.reshape(tl.join(dg_col_hat, du_col_hat), [32, 64])
                    dg_col_bf16 = dg_col_2d.to(tl.bfloat16)
                    tl.store(dg13_col_hat_ptr + g_off, dg_col_bf16, mask=mask_g)
                    if HAS_BOUNDARY_FLAG:
                        if tl.max((col_h_mask & (r_g | r_u)).to(tl.int32), axis=0) != 0:
                            tl.atomic_or(flags_ptr + 1, tl.cast(1, tl.int32))

                if NEED_DG13_ROW:
                    dg_blk = tl.reshape(tl.join(d_gate, d_up), [32, 2, 32])
                    _, inv_r, sdeq_r, r_row = _compute_e8m0_rceil_stats_risk(dg_blk, axis=2)
                    yr = tl.minimum(tl.maximum(dg_blk * inv_r[:, :, None], -448.0), 448.0)
                    qr = yr.to(tl.float8e4nv).to(tl.float32)
                    dg_row_2d = tl.reshape(qr * sdeq_r[:, :, None], [32, 64])
                    dg_row_bf16 = dg_row_2d.to(tl.bfloat16)
                    tl.store(dg13_row_hat_ptr + g_off, dg_row_bf16, mask=mask_g)
                    if HAS_BOUNDARY_FLAG:
                        if tl.max(tl.reshape(r_row.to(tl.int32), [64]), axis=0) != 0:
                            tl.atomic_or(flags_ptr + 2, tl.cast(1, tl.int32))
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("total_m", "k_tiles", "total_tiles"),
        do_not_specialize_on_alignment=("boundary_flag_ptr",),
    )
    def _fused_tanh_gelu_quant_dequant_bf16_kernel(
        pre_ptr,
        out_ptr,
        boundary_flag_ptr,
        total_m: tl.int64,
        n_cols,
        k_tiles: tl.int64,
        total_tiles: tl.int64,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
        HAS_BOUNDARY_FLAG: tl.constexpr,
    ):
        """Single-pass tanh-GELU + exact 1x32 RCEIL MXFP8 quant_dequant -> BF16."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        k_tiles64 = tl.cast(k_tiles, tl.int64)
        total_m64 = tl.cast(total_m, tl.int64)
        n_cols64 = tl.cast(n_cols, tl.int64)

        while pid < total_tiles:
            pid_m = pid // k_tiles64
            pid_k = pid % k_tiles64

            rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            row_mask = rows < total_m64
            cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
            col_mask = cols < n_cols64
            mask = row_mask[:, None] & col_mask[None, :]
            offs = rows[:, None] * n_cols64 + cols[None, :]

            x = tl.load(pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            x_bits = x.to(tl.uint32, bitcast=True)
            is_fin = (x_bits & 0x7F800000) != 0x7F800000
            large = is_fin & (tl.abs(x) > 15.0)
            xs = tl.where(large, 0.0, x)
            z = 0.7978845608028654 * (xs + 0.044715 * xs * xs * xs)
            t = _tanh_approx(z)
            post_s = 0.5 * xs * (1.0 + t)
            neg_zero = tl.cast(0x80000000, tl.uint32).to(tl.float32, bitcast=True)
            post = tl.where(large, tl.where(x > 0.0, x, neg_zero), post_s)

            p_blk = tl.reshape(post, [BLOCK_M, BLOCK_SF_K, 32])
            _, inv_scale, scale_deq, sf_risk = _compute_e8m0_rceil_stats_risk(p_blk, axis=2)

            y = tl.minimum(tl.maximum(p_blk * inv_scale[:, :, None], -448.0), 448.0)
            q_f32 = y.to(tl.float8e4nv).to(tl.float32)
            out_2d = tl.reshape(q_f32 * scale_deq[:, :, None], [BLOCK_M, BLOCK_SF_K * 32])
            out_bf16 = out_2d.to(tl.bfloat16)
            tl.store(out_ptr + offs, out_bf16, mask=mask)
            if HAS_BOUNDARY_FLAG:
                if tl.max(tl.reshape(sf_risk.to(tl.int32), [BLOCK_M * BLOCK_SF_K]), axis=0) != 0:
                    tl.atomic_or(boundary_flag_ptr, tl.cast(1, tl.int32))
            pid += grid_stride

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
        k_tiles,
        num_experts,
        bsearch_steps,
        total_tiles: tl.int64,
        BLOCK_M: tl.constexpr,
        BLOCK_SF_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        k_tiles64 = tl.cast(k_tiles, tl.int64)
        total_m64 = tl.cast(total_m, tl.int64)
        dim64 = tl.cast(dim, tl.int64)
        sf_k64 = tl.cast(sf_k, tl.int64)
        rk64 = tl.cast(rk, tl.int64)
        num_experts64 = tl.cast(num_experts, tl.int64)

        while pid < total_tiles:
            pid_m = pid // k_tiles64
            pid_k = pid % k_tiles64

            rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            row_mask = rows < total_m64
            rows_safe = tl.minimum(rows, total_m64 - 1)

            lo = tl.zeros([BLOCK_M], dtype=tl.int64)
            hi = tl.full([BLOCK_M], num_experts64, dtype=tl.int64)
            for _ in range(bsearch_steps):
                mid = lo + ((hi - lo) >> 1)
                c_mid = tl.load(cu_ptr + mid).to(tl.int64)
                go_right = c_mid <= rows_safe
                lo = tl.where(go_right, mid, lo)
                hi = tl.where(go_right, hi, mid)

            cu_start = tl.load(cu_ptr + lo).to(tl.int64)
            local_m = rows_safe - cu_start
            tile_offset = (cu_start >> 7) + lo
            m_tile = tile_offset + (local_m >> 7)
            m_in_tile = local_m & 127
            m_sub4 = m_in_tile >> 5
            m_mod32 = m_in_tile & 31

            cols = pid_k * (BLOCK_SF_K * 32) + tl.arange(0, BLOCK_SF_K * 32).to(tl.int64)
            col_mask = cols < dim64
            elem_mask = row_mask[:, None] & col_mask[None, :]
            elem_off = rows[:, None] * dim64 + cols[None, :]

            x = tl.load(x_ptr + elem_off, mask=elem_mask, other=0.0).to(tl.float32)
            x_blk = tl.reshape(x, [BLOCK_M, BLOCK_SF_K, 32])
            scale_u8_i32, inv_scale, _, is_nonfinite = _compute_e8m0_rceil_stats(x_blk, axis=2)

            y = tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0)
            q_u8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            q_u8 = tl.where(is_nonfinite, 0x7F, q_u8).to(tl.uint8)
            tl.store(q_u8_ptr + elem_off, tl.reshape(q_u8, [BLOCK_M, BLOCK_SF_K * 32]), mask=elem_mask)

            bk = pid_k * BLOCK_SF_K + tl.arange(0, BLOCK_SF_K).to(tl.int64)
            bk_mask = bk < sf_k64
            k_tile = bk >> 2
            k_inner = bk & 3
            sf_off = (
                (m_tile[:, None] * rk64 + k_tile[None, :]) * 512
                + m_mod32[:, None] * 16
                + m_sub4[:, None] * 4
                + k_inner[None, :]
            )
            sf_mask = row_mask[:, None] & bk_mask[None, :]
            tl.store(sf_u8_ptr + sf_off, scale_u8_i32.to(tl.uint8), mask=sf_mask)
            pid += grid_stride

    @triton.jit
    def _quant_varlen_k_packed_kernel(
        x_ptr,
        q_row_u8_ptr,
        sf_u8_ptr,
        cu_ptr,
        cu_blks_ptr,
        mn,
        total_tiles,
        n_tiles,
        num_experts,
        bsearch_steps,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-sync varlen_k per-expert col-wise quantizer -> q_row_u8 [total_K, MN] + sf [1, rm, T, 32, 4, 4]."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        n_tiles64 = tl.cast(n_tiles, tl.int64)
        mn64 = tl.cast(mn, tl.int64)
        tt64 = tl.cast(total_tiles, tl.int64)
        num_experts64 = tl.cast(num_experts, tl.int64)

        total_blks = tl.load(cu_blks_ptr + num_experts64).to(tl.int64)
        total_work = total_blks * n_tiles64

        while pid < total_work:
            pid_blk = pid // n_tiles64
            pid_n = pid % n_tiles64

            lo = tl.cast(0, tl.int64)
            hi = num_experts64
            for _ in range(bsearch_steps):
                mid = lo + ((hi - lo) >> 1)
                c_mid = tl.load(cu_blks_ptr + mid).to(tl.int64)
                go_right = c_mid <= pid_blk
                lo = tl.where(go_right, mid, lo)
                hi = tl.where(go_right, hi, mid)

            blk_base = tl.load(cu_blks_ptr + lo).to(tl.int64)
            local_blk = pid_blk - blk_base
            k_start = tl.load(cu_ptr + lo).to(tl.int64)
            k_end = tl.load(cu_ptr + lo + 1).to(tl.int64)

            rows = k_start + local_blk * 32 + tl.arange(0, 32).to(tl.int64)
            row_mask = rows < k_end
            cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            col_mask = cols < mn64
            mask = row_mask[:, None] & col_mask[None, :]
            offs = rows[:, None] * mn64 + cols[None, :]

            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            scale_u8_i32, inv_scale, _, is_nonfinite = _compute_e8m0_rceil_stats(x, axis=0)

            y = tl.minimum(tl.maximum(x * inv_scale[None, :], -448.0), 448.0)
            q_u8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            q_u8 = tl.where(is_nonfinite, 0x7F, q_u8).to(tl.uint8)
            tl.store(q_row_u8_ptr + offs, q_u8, mask=mask)

            tile_offset = (k_start >> 7) + lo
            k_tile = tile_offset + (local_blk >> 2)
            k_inner = local_blk & 3
            m_tile = cols >> 7
            m_in_tile = cols & 127
            m_sub4 = m_in_tile >> 5
            m_mod32 = m_in_tile & 31
            sf_off = (
                (m_tile * tt64 + k_tile) * 512
                + m_mod32 * 16
                + m_sub4 * 4
                + k_inner
            )
            tl.store(sf_u8_ptr + sf_off, scale_u8_i32.to(tl.uint8), mask=col_mask)
            pid += grid_stride

    @triton.jit
    def _quantize_32x32_packed_kernel(
        w_ptr,
        q_u8_ptr,
        sc_u8_ptr,
        tiles_per_e: tl.int64,
        stride_wb: tl.int64,
        stride_wm: tl.int64,
        stride_wk: tl.int64,
        stride_qb: tl.int64,
        stride_qm: tl.int64,
        stride_qk: tl.int64,
        stride_sb: tl.int64,
        stride_sm: tl.int64,
        stride_sk: tl.int64,
        nk_tiles: tl.int64,
        total_tiles: tl.int64,
    ):
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        while pid < total_tiles:
            b = pid // tiles_per_e
            tile_id = pid % tiles_per_e
            bm = tile_id // nk_tiles
            bk = tile_id % nk_tiles

            offs_m = (bm * 32 + tl.arange(0, 32)[:, None]).to(tl.int64)
            offs_k = (bk * 32 + tl.arange(0, 32)[None, :]).to(tl.int64)
            x = tl.load(w_ptr + b * stride_wb + offs_m * stride_wm + offs_k * stride_wk).to(tl.float32)

            x_flat = tl.reshape(x, [1024])
            scale_u8_i32, inv_scale, _, _ = _compute_e8m0_rceil_stats(x_flat, axis=0)
            bits = x.to(tl.uint32, bitcast=True)
            is_nonfinite = (bits & 0x7F800000) == 0x7F800000

            y = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0)
            q_u8 = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            q_u8 = tl.where(is_nonfinite, 0x7F, q_u8).to(tl.uint8)

            tl.store(q_u8_ptr + b * stride_qb + offs_m * stride_qm + offs_k * stride_qk, q_u8)
            tl.store(sc_u8_ptr + b * stride_sb + bm * stride_sm + bk * stride_sk, scale_u8_i32.to(tl.uint8))
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("num_groups", "slice_numel"),
        do_not_specialize_on_alignment=("out_ptr", "cu_ptr"),
    )
    def _zero_empty_groups_kernel(
        out_ptr,
        cu_ptr,
        num_groups: tl.int64,
        slice_numel: tl.int64,
        BLOCK: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        zeros = tl.zeros((BLOCK,), dtype=out_ptr.dtype.element_ty)
        offs = tl.arange(0, BLOCK).to(tl.int64)
        while e < num_groups:
            start = tl.load(cu_ptr + e)
            end = tl.load(cu_ptr + e + 1)
            if end <= start:
                base = e * slice_numel
                off = tl.cast(0, tl.int64)
                while off < slice_numel:
                    idx = off + offs
                    mask = idx < slice_numel
                    tl.store(out_ptr + base + idx, zeros, mask=mask)
                    off += BLOCK
            e += grid_stride

    @_jit_no_spec(
        do_not_specialize=("TOTAL_BLOCKS",),
    )
    def _tanh_gelu_fwd_bwd_bf16_kernel(
        PRE_PTR,
        DPOST_PTR,
        POST_PTR,
        DPRE_PTR,
        N_ELEM: tl.int64,
        TOTAL_BLOCKS: tl.int64,
        BLOCK: tl.constexpr,
    ):
        """1-pass coalesced 1D Triton tanh-GELU recompute + backward (stores in destination pointer dtype)."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        offs_base = tl.arange(0, BLOCK).to(tl.int64)
        while pid < TOTAL_BLOCKS:
            offs = pid * BLOCK + offs_base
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

            neg_zero = tl.cast(0x80000000, tl.uint32).to(tl.float32, bitcast=True)
            post = tl.where(large, tl.where(x > 0.0, x, neg_zero), post_s)
            dgelu = tl.where(large, tl.where(x > 0.0, 1.0, 0.0), dgelu_s)
            dpre = dp * dgelu

            tl.store(POST_PTR + offs, post.to(POST_PTR.dtype.element_ty), mask=mask)
            tl.store(DPRE_PTR + offs, dpre.to(DPRE_PTR.dtype.element_ty), mask=mask)
            pid += grid_stride

    @_jit_no_spec(
        do_not_specialize=("nbytes", "total_blocks"),
        do_not_specialize_on_alignment=("u8_ptr", "out_ptr"),
    )
    def _byte_digest_128_kernel(
        u8_ptr,
        out_ptr,
        nbytes: tl.int64,
        total_blocks: tl.int64,
        BLOCK: tl.constexpr,
    ):
        """Compute deterministic position-sensitive 128-bit digest of ``nbytes`` bytes into ``out_ptr[0..3]`` (int32)."""
        pid = tl.program_id(0).to(tl.int64)
        grid_stride = tl.num_programs(0).to(tl.int64)
        offs_base = tl.arange(0, BLOCK).to(tl.int64)
        acc0 = tl.zeros((BLOCK,), dtype=tl.uint32)
        acc1 = tl.zeros((BLOCK,), dtype=tl.uint32)
        acc2 = tl.zeros((BLOCK,), dtype=tl.uint32)
        acc3 = tl.zeros((BLOCK,), dtype=tl.uint32)
        c_a = tl.cast(0x85EBCA6B, tl.uint32)
        c_b = tl.cast(0xC2B2AE35, tl.uint32)
        while pid < total_blocks:
            offs = pid * BLOCK + offs_base
            mask = offs < nbytes
            b = tl.load(u8_ptr + offs, mask=mask, other=0).to(tl.uint32)
            idx_lo = (offs & 0xFFFFFFFF).to(tl.uint32)
            idx_hi = ((offs >> 32) & 0xFFFFFFFF).to(tl.uint32)

            h0 = (b + tl.cast(0x9E3779B9, tl.uint32)) ^ (idx_lo * c_a) ^ (idx_hi * c_b)
            h0 = (h0 ^ (h0 >> 16)) * c_a
            h0 = (h0 ^ (h0 >> 13)) * c_b
            h0 = h0 ^ (h0 >> 16)

            h1 = (b + tl.cast(0x7F4A7C15, tl.uint32)) ^ (idx_lo * c_b) ^ (idx_hi * tl.cast(0x9E3779B9, tl.uint32))
            h1 = (h1 ^ (h1 >> 16)) * c_b
            h1 = (h1 ^ (h1 >> 13)) * c_a
            h1 = h1 ^ (h1 >> 16)

            h2 = (b + tl.cast(0xB5297A4D, tl.uint32)) ^ ((idx_lo + 1) * tl.cast(0x68E31DA4, tl.uint32)) ^ (idx_hi * c_a)
            h2 = (h2 ^ (h2 >> 15)) * tl.cast(0x27D4EB2D, tl.uint32)
            h2 = (h2 ^ (h2 >> 13)) * c_a
            h2 = h2 ^ (h2 >> 16)

            h3 = (b + tl.cast(0x1B56C4E9, tl.uint32)) ^ ((idx_lo + 7) * tl.cast(0x165667B1, tl.uint32)) ^ (idx_hi * c_b)
            h3 = (h3 ^ (h3 >> 16)) * tl.cast(0x2C1B3C6D, tl.uint32)
            h3 = (h3 ^ (h3 >> 12)) * c_b
            h3 = h3 ^ (h3 >> 16)

            acc0 = tl.where(mask, acc0 + h0, acc0)
            acc1 = tl.where(mask, acc1 + h1, acc1)
            acc2 = tl.where(mask, acc2 + h2, acc2)
            acc3 = tl.where(mask, acc3 + h3, acc3)
            pid += grid_stride

        tl.atomic_add(out_ptr + 0, tl.sum(acc0.to(tl.int32, bitcast=True), axis=0))
        tl.atomic_add(out_ptr + 1, tl.sum(acc1.to(tl.int32, bitcast=True), axis=0))
        tl.atomic_add(out_ptr + 2, tl.sum(acc2.to(tl.int32, bitcast=True), axis=0))
        tl.atomic_add(out_ptr + 3, tl.sum(acc3.to(tl.int32, bitcast=True), axis=0))

    # -------------------------------------------------------------------------
    # E. Zero-sync Exponent-Boundary Block-Scaled FP64 Fallback & Capture Kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _zero_pair_if_flag_kernel(
        a_ptr,
        b_ptr,
        flag_a_ptr,
        flag_b_ptr,
        n_a,
        n_b,
        BLOCK: tl.constexpr,
    ):
        """Persistent early-exit conditional zero of (a, b) when either operand hit an exponent boundary."""
        if tl.load(flag_a_ptr) == 0 and tl.load(flag_b_ptr) == 0:
            return
        pid = tl.program_id(0).to(tl.int64)
        stride = tl.num_programs(0).to(tl.int64) * BLOCK
        offs_base = tl.arange(0, BLOCK).to(tl.int64)
        za = tl.zeros((BLOCK,), dtype=a_ptr.dtype.element_ty)
        base = pid * BLOCK
        while base < n_a:
            idx = base + offs_base
            tl.store(a_ptr + idx, za, mask=idx < n_a)
            base += stride
        zb = tl.zeros((BLOCK,), dtype=b_ptr.dtype.element_ty)
        base = pid * BLOCK
        while base < n_b:
            idx = base + offs_base
            tl.store(b_ptr + idx, zb, mask=idx < n_b)
            base += stride

    @triton.jit
    def _kulisch_add_f64(limbs, nonfin_acc, term_f64):
        """Accumulate exact normal FP64 ``term_f64`` [OUT_N] (exponent ``-460 <= E <= 499``) into 32x32-bit limbs [OUT_N, 32].

        Covers all MXFP8 block-scaled products (``E in [-272, 272]``) and all FP32/BF16/FP16 products (``E in [-298, 256]``).
        """
        bits = term_f64.to(tl.uint64, bitcast=True)
        exp_raw = ((bits >> 52) & 0x7FF).to(tl.int32)
        is_nonfin = exp_raw == 2047
        nonfin_acc = tl.where(is_nonfin, nonfin_acc + term_f64, nonfin_acc)

        is_zero = (bits & 0x7FFFFFFFFFFFFFFF) == 0
        is_normal = (~is_nonfin) & (~is_zero) & (exp_raw > 0)
        frac = bits & 0xFFFFFFFFFFFFF
        mant = tl.where(is_normal, frac | (tl.cast(1, tl.uint64) << 52), tl.cast(0, tl.uint64))
        e_lsb = tl.where(is_normal, exp_raw - 1075, 0)

        pos = e_lsb + 512
        in_range = is_normal & (pos >= 0) & (pos < 30 * 32)
        pos_safe = tl.where(in_range, pos, 0)
        k0 = pos_safe >> 5
        bit_off = (pos_safe & 31).to(tl.uint64)
        mant_safe = tl.where(in_range, mant, tl.cast(0, tl.uint64))

        mask32 = tl.cast(0xFFFFFFFF, tl.uint64)
        p0 = (mant_safe << bit_off) & mask32
        p1 = (mant_safe >> (tl.cast(32, tl.uint64) - bit_off)) & mask32
        sh2 = tl.where(bit_off >= 12, tl.cast(64, tl.uint64) - bit_off, tl.cast(63, tl.uint64))
        p2 = tl.where(bit_off >= 12, mant_safe >> sh2, tl.cast(0, tl.uint64))

        neg = (bits >> 63) != 0
        d0 = tl.where(neg, -p0.to(tl.int64), p0.to(tl.int64))
        d1 = tl.where(neg, -p1.to(tl.int64), p1.to(tl.int64))
        d2 = tl.where(neg, -p2.to(tl.int64), p2.to(tl.int64))

        j = tl.arange(0, 32)[None, :]
        z64 = tl.cast(0, tl.int64)
        limbs = (
            limbs
            + tl.where(j == k0[:, None], d0[:, None], z64)
            + tl.where(j == (k0 + 1)[:, None], d1[:, None], z64)
            + tl.where(j == (k0 + 2)[:, None], d2[:, None], z64)
        )
        return limbs, nonfin_acc

    @triton.jit
    def _kulisch_carry_propagate(limbs, OUT_N: tl.constexpr):
        """Carry-propagate signed 64-bit limbs [OUT_N, 32] back into canonical unsigned 32-bit digits [0, 2^32-1]."""
        j_idx = tl.arange(0, 32)[None, :]
        z64 = tl.cast(0, tl.int64)
        carry = tl.zeros((OUT_N,), dtype=tl.int64)
        for j in range(32):
            v = tl.sum(tl.where(j_idx == j, limbs, z64), axis=1) + carry
            u = v & 0xFFFFFFFF
            carry = v >> 32
            limbs = tl.where(j_idx == j, u[:, None], limbs)
        return limbs

    @triton.jit
    def _kulisch_finalize_to_f32(
        limbs,
        nonfin_acc,
        OUT_N: tl.constexpr,
        ROUND_TO_ODD: tl.constexpr,
    ):
        """Carry-propagate 32x32-bit Kulisch limbs [OUT_N, 32] and convert with exact single rounding to FP32.

        When ``ROUND_TO_ODD=True``, uses round-to-odd in FP32 so subsequent hardware ``.to(tl.float16)``
        or ``.to(tl.bfloat16)`` is exact single-rounded IEEE-754 RNE with zero double rounding.
        """
        j_idx = tl.arange(0, 32)[None, :]
        z64 = tl.cast(0, tl.int64)
        limbs = _kulisch_carry_propagate(limbs, OUT_N)

        top_u = tl.sum(tl.where(j_idx == 31, limbs, z64), axis=1)
        is_neg = (top_u & 0x80000000) != 0

        neg_carry = is_neg.to(tl.int64)
        for j in range(32):
            u = tl.sum(tl.where(j_idx == j, limbs, z64), axis=1)
            inv_u = tl.where(is_neg, (u ^ 0xFFFFFFFF) + neg_carry, u)
            m_j = inv_u & 0xFFFFFFFF
            neg_carry = tl.where(is_neg, inv_u >> 32, z64)
            limbs = tl.where(j_idx == j, m_j[:, None], limbs)

        top_j = tl.max(tl.where(limbs != 0, j_idx, -1), axis=1)
        is_exact_zero = top_j < 0
        w2 = tl.sum(tl.where(j_idx == top_j[:, None], limbs, z64), axis=1)
        w1 = tl.sum(tl.where(j_idx == (top_j - 1)[:, None], limbs, z64), axis=1)
        w0 = tl.sum(tl.where(j_idx == (top_j - 2)[:, None], limbs, z64), axis=1)
        sticky_below = tl.max(tl.where((j_idx < (top_j - 2)[:, None]) & (limbs != 0), 1, 0), axis=1) != 0

        w2_safe = tl.where(is_exact_zero, tl.cast(1, tl.int64), w2)
        msb = (((w2_safe.to(tl.float64).to(tl.uint64, bitcast=True) >> 52) & 0x7FF).to(tl.int32)) - 1023
        exp_e = top_j * 32 - 512 + msb

        lshift = (31 - msb).to(tl.uint64)
        rshift1 = (msb + 1).to(tl.uint64)
        w2_u = w2_safe.to(tl.uint64)
        w1_u = w1.to(tl.uint64)
        w0_u = w0.to(tl.uint64)
        mask32 = tl.cast(0xFFFFFFFF, tl.uint64)
        hi32 = ((w2_u << lshift) & mask32) | (w1_u >> rshift1)
        lo32 = ((w1_u << lshift) & mask32) | (w0_u >> rshift1)
        sig64 = (hi32 << 32) | lo32
        w0_drop = (w0_u << lshift) & mask32
        sticky = sticky_below | (w0_drop != 0)

        q24 = sig64 >> 40
        rem40 = sig64 & ((tl.cast(1, tl.uint64) << 40) - 1)
        if ROUND_TO_ODD:
            has_rem_n = (rem40 != 0) | sticky
            q24_r = q24 | tl.where(has_rem_n, tl.cast(1, tl.uint64), tl.cast(0, tl.uint64))
            exp_n = exp_e
        else:
            half40 = tl.cast(1, tl.uint64) << 39
            rup_n = (rem40 > half40) | ((rem40 == half40) & (sticky | ((q24 & 1) != 0)))
            q24_r = q24 + tl.where(rup_n, tl.cast(1, tl.uint64), tl.cast(0, tl.uint64))
            carry_n = q24_r >= (tl.cast(1, tl.uint64) << 24)
            exp_n = exp_e + carry_n.to(tl.int32)
            q24_r = tl.where(carry_n, tl.cast(0, tl.uint64), q24_r)
        f32_norm = tl.where(
            exp_n > 127,
            tl.cast(0x7F800000, tl.uint32),
            (((exp_n + 127).to(tl.uint32)) << 23) | (q24_r & 0x7FFFFF).to(tl.uint32),
        )

        sub_shift = -86 - exp_e
        in_63 = (sub_shift >= 41) & (sub_shift <= 63)
        sh_safe = tl.where(in_63, sub_shift, 41).to(tl.uint64)
        q_sub = tl.where(in_63, sig64 >> sh_safe, tl.cast(0, tl.uint64))
        rem_sub = tl.where(
            in_63,
            sig64 & ((tl.cast(1, tl.uint64) << sh_safe) - 1),
            tl.where(sub_shift == 64, sig64, tl.cast(0, tl.uint64)),
        )
        half_sub = tl.where(in_63, tl.cast(1, tl.uint64) << (sh_safe - 1), tl.cast(1, tl.uint64) << 63)
        sticky_sub = sticky | (sub_shift > 64)
        if ROUND_TO_ODD:
            has_rem_s = (rem_sub != 0) | sticky_sub
            f32_sub = (q_sub | tl.where(has_rem_s, tl.cast(1, tl.uint64), tl.cast(0, tl.uint64))).to(tl.uint32)
        else:
            rup_s = (rem_sub > half_sub) | ((rem_sub == half_sub) & (sticky_sub | ((q_sub & 1) != 0)))
            f32_sub = (q_sub + tl.where(rup_s, tl.cast(1, tl.uint64), tl.cast(0, tl.uint64))).to(tl.uint32)

        f32_mag = tl.where(
            is_exact_zero,
            tl.cast(0, tl.uint32),
            tl.where(exp_e > 127, tl.cast(0x7F800000, tl.uint32), tl.where(exp_e >= -126, f32_norm, f32_sub)),
        )
        sign_u32 = tl.where((~is_exact_zero) & is_neg, tl.cast(0x80000000, tl.uint32), tl.cast(0, tl.uint32))
        fin_f32 = (sign_u32 | f32_mag).to(tl.float32, bitcast=True)
        has_nonfin = (nonfin_acc.to(tl.uint64, bitcast=True) & 0x7FF0000000000000) == 0x7FF0000000000000
        return tl.where(has_nonfin, nonfin_acc.to(tl.float32), fin_f32)

    @_jit_no_spec(
        do_not_specialize=(
            "total_m", "n_out", "k_dim", "num_experts",
            "rk_a", "rn_b", "rk_b",
            "stride_b_e", "stride_b_d0", "stride_bsf_e", "stride_bsf_d0",
        ),
        do_not_specialize_on_alignment=(
            "a_ptr", "a_aux_ptr", "b_ptr", "b_sf_ptr",
            "cu_ptr", "out_ptr", "flag_a_ptr", "flag_b_ptr",
        ),
    )
    def _mxfp8_block_scaled_fallback_varlen_m_kernel(
        a_ptr,
        a_aux_ptr,
        b_ptr,
        b_sf_ptr,
        cu_ptr,
        out_ptr,
        flag_a_ptr,
        flag_b_ptr,
        total_m: tl.int64,
        n_out: tl.int64,
        k_dim: tl.int64,
        num_experts: tl.int64,
        rk_a: tl.int64,
        rn_b: tl.int64,
        rk_b: tl.int64,
        stride_b_e: tl.int64,
        stride_b_d0: tl.int64,
        stride_bsf_e: tl.int64,
        stride_bsf_d0: tl.int64,
        IS_VARLEN: tl.constexpr,
        A_KIND: tl.constexpr,
        B_KIND: tl.constexpr,
        B_IS_NK: tl.constexpr,
        NEGATE_A_Q: tl.constexpr,
        NEGATE_B_Q: tl.constexpr,
        FORCE_RUN: tl.constexpr,
        CARRY_MASK: tl.constexpr = 0x0FFFFFFF,
    ):
        """Zero-sync persistent exact Kulisch block-scaled fallback GEMM for varlen_m / dense E=1.

        Exits immediately (1 scalar load) when ``FORCE_RUN=False`` and both boundary flags are 0.
        A_KIND: 0=packed varlen_m (a_ptr=q, a_aux_ptr=sf), 1=HP 1x32 row, 2=SwiGLU fwd (g13),
                3=tanh-GELU fwd (preact), 4=SwiGLU bwd dg13_row (a_ptr=g13, a_aux_ptr=dh),
                5=raw BF16/HP (unit scale, used for capture fallback).
        B_KIND: 0=packed 32x32 (b_ptr=q, b_sf_ptr=tile_scales), 1=packed 128x4 (b_ptr=q, b_sf_ptr=sf),
                2=HP 32x32, 3=HP 1x32 along K, 4=raw BF16/HP (unit scale).
        """
        if not FORCE_RUN:
            if tl.load(flag_a_ptr) == 0 and tl.load(flag_b_ptr) == 0:
                return

        pid = tl.program_id(0).to(tl.int64)
        num_pids = tl.num_programs(0).to(tl.int64)
        n_out64 = tl.cast(n_out, tl.int64)
        k_dim64 = tl.cast(k_dim, tl.int64)
        rk_a64 = tl.cast(rk_a, tl.int64)
        rn_b64 = tl.cast(rn_b, tl.int64)
        rk_b64 = tl.cast(rk_b, tl.int64)
        sbe64 = tl.cast(stride_b_e, tl.int64)
        sbd064 = tl.cast(stride_b_d0, tl.int64)
        sbsfe64 = tl.cast(stride_bsf_e, tl.int64)
        sbsfd064 = tl.cast(stride_bsf_d0, tl.int64)
        n_tiles = tl.cdiv(n_out64, 8)
        k_blocks64 = tl.cdiv(k_dim64, 32)
        offs_m = tl.arange(0, 2).to(tl.int64)
        offs_n = tl.arange(0, 8).to(tl.int64)
        offs_k = tl.arange(0, 32).to(tl.int64)
        round_to_odd: tl.constexpr = out_ptr.dtype.element_ty != tl.float32

        tile_idx = pid
        for e in range(0, num_experts):
            e64 = tl.cast(e, tl.int64)
            if IS_VARLEN:
                m_start = tl.load(cu_ptr + e64).to(tl.int64)
                m_end = tl.load(cu_ptr + e64 + 1).to(tl.int64)
            else:
                m_start = tl.cast(0, tl.int64)
                m_end = tl.cast(total_m, tl.int64)
            m_len = m_end - m_start
            m_tiles_e = tl.cdiv(m_len, 2)
            e_total_tiles = m_tiles_e * n_tiles
            while tile_idx < e_total_tiles:
                tm = tile_idx // n_tiles
                tn = tile_idx % n_tiles
                rows = m_start + tm * 2 + offs_m
                r_mask = rows < m_end
                cols_n = tn * 8 + offs_n
                n_mask = cols_n < n_out64

                limbs = tl.zeros((16, 32), dtype=tl.int64)
                nonfin_acc = tl.zeros((16,), dtype=tl.float64)
                if A_KIND == 5 and B_KIND == 4:
                    # Raw BF16/FP16/FP32 capture fallback: accumulate each exact FP64 product individually
                    # so wildly differing exponents within a 32-element block never lose residuals before Kulisch,
                    # with periodic carry propagation every 2^28 steps preventing signed int64 limb wrap for huge K.
                    k_i = tl.cast(0, tl.int64)
                    while k_i < k_dim64:
                        a_vec = tl.load(a_ptr + rows * k_dim64 + k_i, mask=r_mask, other=0.0).to(tl.float64)
                        if B_IS_NK:
                            b_off_k = e64 * sbe64 + cols_n * sbd064 + k_i
                        else:
                            b_off_k = e64 * sbe64 + k_i * sbd064 + cols_n
                        b_vec = tl.load(b_ptr + b_off_k, mask=n_mask, other=0.0).to(tl.float64)
                        prod_f64 = a_vec[:, None] * b_vec[None, :]
                        limbs, nonfin_acc = _kulisch_add_f64(limbs, nonfin_acc, tl.reshape(prod_f64, [16]))
                        if (k_i & CARRY_MASK) == CARRY_MASK:
                            limbs = _kulisch_carry_propagate(limbs, 16)
                        k_i += 1
                else:
                    bk64 = tl.cast(0, tl.int64)
                    while bk64 < k_blocks64:
                        cols_k = bk64 * 32 + offs_k
                        k_mask = cols_k < k_dim64
                        ak_mask = r_mask[:, None] & k_mask[None, :]

                        # Decode / quantize A tile [2, 32] -> (a_q_f32 [2, 32], sa_f64 [2])
                        if A_KIND == 0:
                            a_q_f32 = tl.load(
                                a_ptr + rows[:, None] * k_dim64 + cols_k[None, :], mask=ak_mask, other=0.0
                            ).to(tl.float32)
                            if NEGATE_A_Q:
                                a_q_f32 = -a_q_f32
                            local_m = tl.where(r_mask, rows - m_start, 0)
                            tile_off_a = (m_start >> 7) + e64
                            m_tile = tile_off_a + (local_m >> 7)
                            m_in = local_m & 127
                            sf_a_off = (
                                (m_tile * rk_a64 + (bk64 >> 2)) * 512
                                + (m_in & 31) * 16
                                + (m_in >> 5) * 4
                                + (bk64 & 3)
                            )
                            sa_u = tl.load(a_aux_ptr + sf_a_off, mask=r_mask, other=0).to(tl.uint32)
                            sa_f64 = _decode_e8m0_to_f64(sa_u)
                        elif A_KIND == 1:
                            a_hp = tl.load(
                                a_ptr + rows[:, None] * k_dim64 + cols_k[None, :], mask=ak_mask, other=0.0
                            ).to(tl.float32)
                            a_q_f32, sa_f64 = _quant_e8m0_to_q_f32_and_scale_f64(a_hp, axis=1)
                        elif A_KIND == 2:
                            g_base = rows[:, None] * (2 * k_dim64) + cols_k[None, :] * 2
                            gate = tl.load(a_ptr + g_base, mask=ak_mask, other=0.0).to(tl.float32)
                            up = tl.load(a_ptr + g_base + 1, mask=ak_mask, other=0.0).to(tl.float32)
                            h_f32 = gate * tl.sigmoid(gate) * up
                            a_q_f32, sa_f64 = _quant_e8m0_to_q_f32_and_scale_f64(h_f32, axis=1)
                        elif A_KIND == 3:
                            x_pre = tl.load(
                                a_ptr + rows[:, None] * k_dim64 + cols_k[None, :], mask=ak_mask, other=0.0
                            ).to(tl.float32)
                            xb = x_pre.to(tl.uint32, bitcast=True)
                            is_fin = (xb & 0x7F800000) != 0x7F800000
                            large = is_fin & (tl.abs(x_pre) > 15.0)
                            xs = tl.where(large, 0.0, x_pre)
                            z = 0.7978845608028654 * (xs + 0.044715 * xs * xs * xs)
                            neg_zero = tl.cast(0x80000000, tl.uint32).to(tl.float32, bitcast=True)
                            post = tl.where(large, tl.where(x_pre > 0.0, x_pre, neg_zero), 0.5 * xs * (1.0 + _tanh_approx(z)))
                            a_q_f32, sa_f64 = _quant_e8m0_to_q_f32_and_scale_f64(post, axis=1)
                        elif A_KIND == 4:
                            he64 = k_dim64 // 2
                            g13_raw = tl.load(
                                a_ptr + rows[:, None] * k_dim64 + cols_k[None, :], mask=ak_mask, other=0.0
                            ).to(tl.float32)
                            gate, up = tl.split(tl.reshape(g13_raw, [2, 16, 2]))
                            h_cols = bk64 * 16 + tl.arange(0, 16).to(tl.int64)
                            dh_mask = r_mask[:, None] & (h_cols[None, :] < he64)
                            dh = tl.load(
                                a_aux_ptr + rows[:, None] * he64 + h_cols[None, :], mask=dh_mask, other=0.0
                            ).to(tl.float32)
                            sig = tl.sigmoid(gate)
                            silu = gate * sig
                            d_up = dh * silu
                            d_silu = sig * (1.0 + gate * (1.0 - sig))
                            prod_du = dh * up
                            prod_ovf = (prod_du.to(tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
                            dh_fin = (dh.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
                            up_fin = (up.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
                            d_gate = tl.where(prod_ovf & dh_fin & up_fin, dh * (up * d_silu), prod_du * d_silu)
                            dg_blk = tl.reshape(tl.join(d_gate, d_up), [2, 32])
                            a_q_f32, sa_f64 = _quant_e8m0_to_q_f32_and_scale_f64(dg_blk, axis=1)
                        else:
                            a_q_f32 = tl.load(
                                a_ptr + rows[:, None] * k_dim64 + cols_k[None, :], mask=ak_mask, other=0.0
                            ).to(tl.float32)
                            sa_f64 = tl.full((2,), 1.0, dtype=tl.float64)

                        # Decode / quantize B tile -> (b_q_f32 [32, 8] in (K, N) order, sb_f64 [8])
                        if B_IS_NK:
                            b_off = e64 * sbe64 + cols_n[:, None] * sbd064 + cols_k[None, :]
                            b_mask = n_mask[:, None] & k_mask[None, :]
                        else:
                            b_off = e64 * sbe64 + cols_k[:, None] * sbd064 + cols_n[None, :]
                            b_mask = k_mask[:, None] & n_mask[None, :]

                        b_raw = tl.load(b_ptr + b_off, mask=b_mask, other=0.0).to(tl.float32)
                        if B_KIND == 0:
                            if NEGATE_B_Q:
                                b_raw = -b_raw
                            b_q_f32 = tl.trans(b_raw) if B_IS_NK else b_raw
                            tn32 = tn >> 2
                            if B_IS_NK:
                                sb_u = tl.load(b_sf_ptr + e64 * sbsfe64 + tn32 * sbsfd064 + bk64).to(tl.uint32)
                            else:
                                sb_u = tl.load(b_sf_ptr + e64 * sbsfe64 + bk64 * sbsfd064 + tn32).to(tl.uint32)
                            sb_f64 = tl.full((8,), 0.0, dtype=tl.float64) + _decode_e8m0_to_f64(sb_u)
                        elif B_KIND == 1:
                            if NEGATE_B_Q:
                                b_raw = -b_raw
                            b_q_f32 = tl.trans(b_raw) if B_IS_NK else b_raw
                            n_tile = cols_n >> 7
                            n_in = cols_n & 127
                            sf_b_off = (
                                ((e64 * rn_b64 + n_tile) * rk_b64 + (bk64 >> 2)) * 512
                                + (n_in & 31) * 16
                                + (n_in >> 5) * 4
                                + (bk64 & 3)
                            )
                            sb_u = tl.load(b_sf_ptr + sf_b_off, mask=n_mask, other=0).to(tl.uint32)
                            sb_f64 = _decode_e8m0_to_f64(sb_u)
                        elif B_KIND == 2:
                            tn32 = tn >> 2
                            cols_n32 = tn32 * 32 + offs_k
                            n32_mask = cols_n32 < n_out64
                            if B_IS_NK:
                                b32_off = e64 * sbe64 + cols_n32[:, None] * sbd064 + cols_k[None, :]
                                b32_mask = n32_mask[:, None] & k_mask[None, :]
                            else:
                                b32_off = e64 * sbe64 + cols_k[:, None] * sbd064 + cols_n32[None, :]
                                b32_mask = k_mask[:, None] & n32_mask[None, :]
                            b32_raw = tl.load(b_ptr + b32_off, mask=b32_mask, other=0.0).to(tl.float32)
                            sb_u, inv_b, _, _ = _compute_e8m0_rceil_stats(tl.reshape(b32_raw, [1024]), axis=0)
                            b_nf = (b_raw.to(tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
                            b_q = tl.where(
                                b_nf,
                                float("nan"),
                                tl.minimum(tl.maximum(b_raw * inv_b, -448.0), 448.0).to(tl.float8e4nv).to(tl.float32),
                            )
                            b_q_f32 = tl.trans(b_q) if B_IS_NK else b_q
                            sb_f64 = tl.full((8,), 0.0, dtype=tl.float64) + _decode_e8m0_to_f64(sb_u.to(tl.uint32))
                        elif B_KIND == 3:
                            if B_IS_NK:
                                b_q, sb_f64 = _quant_e8m0_to_q_f32_and_scale_f64(b_raw, axis=1)
                                b_q_f32 = tl.trans(b_q)
                            else:
                                b_q_f32, sb_f64 = _quant_e8m0_to_q_f32_and_scale_f64(b_raw, axis=0)
                        else:
                            b_q_f32 = tl.trans(b_raw) if B_IS_NK else b_raw
                            sb_f64 = tl.full((8,), 1.0, dtype=tl.float64)

                        partial_f64 = tl.sum(
                            a_q_f32.to(tl.float64)[:, None, :] * tl.trans(b_q_f32).to(tl.float64)[None, :, :],
                            axis=2,
                        )
                        term_f64 = partial_f64 * (sa_f64[:, None] * sb_f64[None, :])
                        limbs, nonfin_acc = _kulisch_add_f64(limbs, nonfin_acc, tl.reshape(term_f64, [16]))
                        if (bk64 & CARRY_MASK) == CARRY_MASK:
                            limbs = _kulisch_carry_propagate(limbs, 16)
                        bk64 += 1

                res_f32 = tl.reshape(_kulisch_finalize_to_f32(limbs, nonfin_acc, 16, round_to_odd), [2, 8])
                o_off = rows[:, None] * n_out64 + cols_n[None, :]
                o_mask = r_mask[:, None] & n_mask[None, :]
                tl.store(out_ptr + o_off, res_f32.to(out_ptr.dtype.element_ty), mask=o_mask)
                tile_idx += num_pids
            tile_idx -= e_total_tiles

    @_jit_no_spec(
        do_not_specialize=(
            "total_k", "m_out", "n_out", "num_experts",
            "total_tiles_a", "total_tiles_b", "stride_oe", "stride_om",
        ),
        do_not_specialize_on_alignment=(
            "a_ptr", "a_aux_ptr", "b_ptr", "b_aux_ptr",
            "cu_ptr", "out_ptr", "flag_a_ptr", "flag_b_ptr",
        ),
    )
    def _mxfp8_block_scaled_fallback_varlen_k_kernel(
        a_ptr,
        a_aux_ptr,
        b_ptr,
        b_aux_ptr,
        cu_ptr,
        out_ptr,
        flag_a_ptr,
        flag_b_ptr,
        total_k: tl.int64,
        m_out: tl.int64,
        n_out: tl.int64,
        num_experts: tl.int64,
        total_tiles_a: tl.int64,
        total_tiles_b: tl.int64,
        stride_oe: tl.int64,
        stride_om: tl.int64,
        IS_VARLEN: tl.constexpr,
        A_KIND: tl.constexpr,
        B_KIND: tl.constexpr,
        NEGATE_A_Q: tl.constexpr,
        NEGATE_B_Q: tl.constexpr,
        ADD_TO_OUTPUT: tl.constexpr,
        FORCE_RUN: tl.constexpr,
        CARRY_MASK: tl.constexpr = 0x0FFFFFFF,
    ):
        """Zero-sync persistent exact Kulisch block-scaled fallback GEMM for varlen_k / dense E=1 wgrad.

        A_KIND: 0=packed varlen_k (a_ptr=q_row [K,M], a_aux_ptr=sf), 1=HP varlen_k [K,M],
                2=SwiGLU bwd dg13_col (a_ptr=g13 [K,M], a_aux_ptr=dh [K,M//2]), 3=raw BF16/HP [K,M].
        B_KIND: 0=packed varlen_k (b_ptr=q_row [K,N], b_aux_ptr=sf), 1=HP varlen_k [K,N],
                2=SwiGLU bwd h_col (b_ptr=g13 [K,2*N]), 3=raw BF16/HP [K,N].
        """
        if not FORCE_RUN:
            if tl.load(flag_a_ptr) == 0 and tl.load(flag_b_ptr) == 0:
                return

        pid = tl.program_id(0).to(tl.int64)
        num_pids = tl.num_programs(0).to(tl.int64)
        m_out64 = tl.cast(m_out, tl.int64)
        n_out64 = tl.cast(n_out, tl.int64)
        tta64 = tl.cast(total_tiles_a, tl.int64)
        ttb64 = tl.cast(total_tiles_b, tl.int64)
        soe64 = tl.cast(stride_oe, tl.int64)
        som64 = tl.cast(stride_om, tl.int64)
        m_tiles = tl.cdiv(m_out64, 4)
        n_tiles = tl.cdiv(n_out64, 4)
        tiles_per_e = m_tiles * n_tiles
        total_work = tl.cast(num_experts, tl.int64) * tiles_per_e

        offs_k = tl.arange(0, 32).to(tl.int64)
        offs_m = tl.arange(0, 4).to(tl.int64)
        offs_n = tl.arange(0, 4).to(tl.int64)
        round_to_odd: tl.constexpr = out_ptr.dtype.element_ty != tl.float32

        work = pid
        while work < total_work:
            e = work // tiles_per_e
            rem = work % tiles_per_e
            tm = rem // n_tiles
            tn = rem % n_tiles

            if IS_VARLEN:
                k_start = tl.load(cu_ptr + e).to(tl.int64)
                k_end = tl.load(cu_ptr + e + 1).to(tl.int64)
            else:
                k_start = tl.cast(0, tl.int64)
                k_end = tl.cast(total_k, tl.int64)
            k_len = k_end - k_start

            cols_m = tm * 4 + offs_m
            m_mask = cols_m < m_out64
            cols_n = tn * 4 + offs_n
            n_mask = cols_n < n_out64
            o_off = e * soe64 + cols_m[:, None] * som64 + cols_n[None, :]
            o_mask = m_mask[:, None] & n_mask[None, :]

            if k_len <= 0:
                if not ADD_TO_OUTPUT:
                    tl.store(out_ptr + o_off, tl.zeros((4, 4), dtype=out_ptr.dtype.element_ty), mask=o_mask)
            else:
                limbs = tl.zeros((16, 32), dtype=tl.int64)
                nonfin_acc = tl.zeros((16,), dtype=tl.float64)
                if A_KIND == 3 and B_KIND == 3:
                    # Raw BF16/FP16/FP32 capture fallback: accumulate each exact FP64 product individually
                    # so wildly differing exponents within a 32-element block never lose residuals before Kulisch,
                    # with periodic carry propagation every 2^28 steps preventing signed int64 limb wrap.
                    k_off = tl.cast(0, tl.int64)
                    while k_off < k_len:
                        ks = k_start + k_off
                        a_vec = tl.load(a_ptr + ks * m_out64 + cols_m, mask=m_mask, other=0.0).to(tl.float64)
                        b_vec = tl.load(b_ptr + ks * n_out64 + cols_n, mask=n_mask, other=0.0).to(tl.float64)
                        prod_f64 = a_vec[:, None] * b_vec[None, :]
                        limbs, nonfin_acc = _kulisch_add_f64(limbs, nonfin_acc, tl.reshape(prod_f64, [16]))
                        if (k_off & CARRY_MASK) == CARRY_MASK:
                            limbs = _kulisch_carry_propagate(limbs, 16)
                        k_off += 1
                else:
                    k_blks = tl.cdiv(k_len, 32)
                    lbk64 = tl.cast(0, tl.int64)
                    while lbk64 < k_blks:
                        ks = k_start + lbk64 * 32 + offs_k
                        k_mask = ks < k_end
                        am_mask = k_mask[:, None] & m_mask[None, :]
                        bn_mask = k_mask[:, None] & n_mask[None, :]

                        # Decode / quantize A [32, 4] -> (a_q_f32 [32, 4], sa_f64 [4])
                        if A_KIND == 0:
                            a_q_f32 = tl.load(
                                a_ptr + ks[:, None] * m_out64 + cols_m[None, :], mask=am_mask, other=0.0
                            ).to(tl.float32)
                            if NEGATE_A_Q:
                                a_q_f32 = -a_q_f32
                            k_tile_a = (k_start >> 7) + e + (lbk64 >> 2)
                            k_inner_a = lbk64 & 3
                            m_tile_a = cols_m >> 7
                            m_in_a = cols_m & 127
                            sf_a_off = (
                                (m_tile_a * tta64 + k_tile_a) * 512
                                + (m_in_a & 31) * 16
                                + (m_in_a >> 5) * 4
                                + k_inner_a
                            )
                            sa_u = tl.load(a_aux_ptr + sf_a_off, mask=m_mask, other=0).to(tl.uint32)
                            sa_f64 = _decode_e8m0_to_f64(sa_u)
                        elif A_KIND == 1:
                            a_hp = tl.load(
                                a_ptr + ks[:, None] * m_out64 + cols_m[None, :], mask=am_mask, other=0.0
                            ).to(tl.float32)
                            a_q_f32, sa_f64 = _quant_e8m0_to_q_f32_and_scale_f64(a_hp, axis=0)
                        elif A_KIND == 2:
                            he64 = m_out64 // 2
                            g13_raw = tl.load(
                                a_ptr + ks[:, None] * m_out64 + cols_m[None, :], mask=am_mask, other=0.0
                            ).to(tl.float32)
                            gate, up = tl.split(tl.reshape(g13_raw, [32, 2, 2]))
                            h_cols = tm * 2 + tl.arange(0, 2).to(tl.int64)
                            dh_mask = k_mask[:, None] & (h_cols[None, :] < he64)
                            dh = tl.load(
                                a_aux_ptr + ks[:, None] * he64 + h_cols[None, :], mask=dh_mask, other=0.0
                            ).to(tl.float32)
                            sig = tl.sigmoid(gate)
                            silu = gate * sig
                            d_up = dh * silu
                            d_silu = sig * (1.0 + gate * (1.0 - sig))
                            prod_du = dh * up
                            prod_ovf = (prod_du.to(tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
                            dh_fin = (dh.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
                            up_fin = (up.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
                            d_gate = tl.where(prod_ovf & dh_fin & up_fin, dh * (up * d_silu), prod_du * d_silu)
                            dg_blk = tl.reshape(tl.join(d_gate, d_up), [32, 4])
                            a_q_f32, sa_f64 = _quant_e8m0_to_q_f32_and_scale_f64(dg_blk, axis=0)
                        else:
                            a_q_f32 = tl.load(
                                a_ptr + ks[:, None] * m_out64 + cols_m[None, :], mask=am_mask, other=0.0
                            ).to(tl.float32)
                            sa_f64 = tl.full((4,), 1.0, dtype=tl.float64)

                        # Decode / quantize B [32, 4] -> (b_q_f32 [32, 4], sb_f64 [4])
                        if B_KIND == 0:
                            b_q_f32 = tl.load(
                                b_ptr + ks[:, None] * n_out64 + cols_n[None, :], mask=bn_mask, other=0.0
                            ).to(tl.float32)
                            if NEGATE_B_Q:
                                b_q_f32 = -b_q_f32
                            k_tile_b = (k_start >> 7) + e + (lbk64 >> 2)
                            k_inner_b = lbk64 & 3
                            n_tile_b = cols_n >> 7
                            n_in_b = cols_n & 127
                            sf_b_off = (
                                (n_tile_b * ttb64 + k_tile_b) * 512
                                + (n_in_b & 31) * 16
                                + (n_in_b >> 5) * 4
                                + k_inner_b
                            )
                            sb_u = tl.load(b_aux_ptr + sf_b_off, mask=n_mask, other=0).to(tl.uint32)
                            sb_f64 = _decode_e8m0_to_f64(sb_u)
                        elif B_KIND == 1:
                            b_hp = tl.load(
                                b_ptr + ks[:, None] * n_out64 + cols_n[None, :], mask=bn_mask, other=0.0
                            ).to(tl.float32)
                            b_q_f32, sb_f64 = _quant_e8m0_to_q_f32_and_scale_f64(b_hp, axis=0)
                        elif B_KIND == 2:
                            g_base = ks[:, None] * (2 * n_out64) + cols_n[None, :] * 2
                            gate = tl.load(b_ptr + g_base, mask=bn_mask, other=0.0).to(tl.float32)
                            up = tl.load(b_ptr + g_base + 1, mask=bn_mask, other=0.0).to(tl.float32)
                            h_f32 = gate * tl.sigmoid(gate) * up
                            b_q_f32, sb_f64 = _quant_e8m0_to_q_f32_and_scale_f64(h_f32, axis=0)
                        else:
                            b_q_f32 = tl.load(
                                b_ptr + ks[:, None] * n_out64 + cols_n[None, :], mask=bn_mask, other=0.0
                            ).to(tl.float32)
                            sb_f64 = tl.full((4,), 1.0, dtype=tl.float64)

                        partial_f64 = tl.sum(
                            tl.trans(a_q_f32).to(tl.float64)[:, None, :] * tl.trans(b_q_f32).to(tl.float64)[None, :, :],
                            axis=2,
                        )
                        term_f64 = partial_f64 * (sa_f64[:, None] * sb_f64[None, :])
                        limbs, nonfin_acc = _kulisch_add_f64(limbs, nonfin_acc, tl.reshape(term_f64, [16]))
                        if (lbk64 & CARRY_MASK) == CARRY_MASK:
                            limbs = _kulisch_carry_propagate(limbs, 16)
                        lbk64 += 1

                if ADD_TO_OUTPUT:
                    prev_f64 = tl.load(out_ptr + o_off, mask=o_mask, other=0.0).to(tl.float64)
                    limbs, nonfin_acc = _kulisch_add_f64(limbs, nonfin_acc, tl.reshape(prev_f64, [16]))
                res_f32 = tl.reshape(_kulisch_finalize_to_f32(limbs, nonfin_acc, 16, round_to_odd), [4, 4])
                tl.store(out_ptr + o_off, res_f32.to(out_ptr.dtype.element_ty), mask=o_mask)

            work += num_pids


# =============================================================================
# Python Launchers for Dequant, Quant-Dequant, and Zero-Sync Packed Quant
# =============================================================================

_FALLBACK_PERSISTENT_CTAS = 64


def _compute_varlen_k_cu_blks_i32(cu_i32: Tensor, *, _dev_ready: bool = False) -> Tensor:
    """Compute per-expert 32-row block prefix sums without signed int32 overflow at INT32_MAX."""
    num_experts = int(cu_i32.numel()) - 1
    if triton is not None and cu_i32.is_cuda and num_experts > 0:
        dev = cu_i32.device
        out = torch.empty((num_experts + 1,), dtype=torch.int32, device=dev)
        block_e = min(1024, max(16, 1 << (max(1, num_experts) - 1).bit_length()))
        n_warps = 4 if block_e >= 256 else 1
        kfn = _compute_varlen_k_cu_blks_i32_kernel
        ck_key = (id(kfn), dev.index, cu_i32.dtype, block_e, n_warps)
        _triton_launch_1d(
            kfn,
            1,
            dev,
            ck_key,
            (cu_i32, out, num_experts),
            {"BLOCK_E": block_e, "num_warps": n_warps},
            dev_ready=_dev_ready,
        )
        return out
    k_lens = cu_i32[1:] - cu_i32[:-1]
    blk_counts = (k_lens >> 5) + ((k_lens & (MXFP8_BLOCK_SIZE - 1)) != 0).to(torch.int32)
    return F.pad(blk_counts.cumsum(0, dtype=torch.int32), (1, 0))


def _alloc_boundary_flag(
    device: torch.device,
    n: int = 1,
    *,
    _dev_ready: bool = False,
    _is_capturing: Optional[bool] = None,
) -> Tensor:
    if (
        device.type == "cuda"
        and 0 < n <= 64
        and not torch.is_inference_mode_enabled()
        and not _is_torch_compiling()
        and not (callable(_LEN_TORCH_DISPATCH_STACK) and _LEN_TORCH_DISPATCH_STACK() > 0)
    ):
        cap = (
            _is_capturing
            if _is_capturing is not None
            else _is_cuda_stream_capturing(device, _dev_ready=_dev_ready)
        )
        if not cap:
            d_idx = device.index if device.index is not None else _CUDA_GET_DEVICE()
            raw_s = (
                int(_CUDA_GET_RAW_STREAM(d_idx))
                if callable(_CUDA_GET_RAW_STREAM)
                else int(torch.cuda.current_stream(device).cuda_stream)
            )
            holder: Optional[_FlagSlabHolder] = getattr(_FLAG_SLAB_TLS, "holder", None)
            cur_gen = _FLAG_SLAB_GEN[0]
            if holder is None:
                global _FLAG_SLAB_NEXT_ID
                holder = _FlagSlabHolder(cur_gen)
                _FLAG_SLAB_TLS.holder = holder
                with _FLAG_SLAB_LOCK:
                    _FLAG_SLAB_NEXT_ID += 1
                    hid = _FLAG_SLAB_NEXT_ID
                    _FLAG_SLAB_HOLDERS[hid] = weakref.ref(
                        holder, lambda r, k=hid: _evict_flag_slab_holder(k, r)
                    )
            elif holder.gen != cur_gen:
                holder.slabs.clear()
                holder.gen = cur_gen
            key = (d_idx, raw_s)
            slot = holder.slabs.get(key)
            if slot is None or (slot[1] + n) > _FLAG_SLAB_SIZE:
                if len(holder.slabs) >= _FLAG_SLAB_MAX_STREAMS and key not in holder.slabs:
                    holder.slabs.pop(next(iter(holder.slabs)))
                with torch.no_grad():
                    slab = torch.zeros((_FLAG_SLAB_SIZE,), dtype=torch.int32, device=device)
                slot = [slab, n]
                holder.slabs[key] = slot
                return slab[0:n]
            off = slot[1]
            slot[1] = off + n
            return slot[0][off : off + n]
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return torch.zeros((n,), dtype=torch.int32, device=device)
    return torch.zeros((n,), dtype=torch.int32, device=device)


def _zero_pair_if_flag(a_buf: Tensor, b_buf: Tensor, flag_a: Tensor, flag_b: Tensor) -> None:
    if triton is None:
        return
    with torch.cuda.device(a_buf.device):
        _zero_pair_if_flag_kernel[(_FALLBACK_PERSISTENT_CTAS,)](
            a_buf,
            b_buf,
            flag_a,
            flag_b,
            int(a_buf.numel()),
            int(b_buf.numel()),
            BLOCK=1024,
            num_warps=4,
        )


def _run_block_scaled_fallback_varlen_m(
    out: Tensor,
    *,
    a: Tensor,
    a_aux: Optional[Tensor],
    b: Tensor,
    b_sf: Optional[Tensor],
    cu_i32: Optional[Tensor],
    flag_a: Tensor,
    flag_b: Tensor,
    total_m: int,
    n_out: int,
    k_dim: int,
    num_experts: int,
    rk_a: int = 0,
    rn_b: int = 0,
    rk_b: int = 0,
    a_kind: int,
    b_kind: int,
    b_is_nk: bool,
    negate_a_q: bool = False,
    negate_b_q: bool = False,
    force_run: bool = False,
    _mark_out: bool = True,
    _inputs_ready: bool = False,
    _dev_ready: bool = False,
) -> None:
    if triton is None or total_m <= 0 or n_out <= 0 or k_dim <= 0 or num_experts <= 0:
        return
    assert (a_kind == 5) == (b_kind == 4), f"Raw varlen_m capture mode requires a_kind=5 and b_kind=4, got ({a_kind}, {b_kind})"
    if k_dim >= _FORCE_FALLBACK_K_THRESHOLD:
        force_run = True
    is_varlen = cu_i32 is not None
    cu_ptr = cu_i32 if cu_i32 is not None else flag_a
    if _inputs_ready:
        a_c = a
        a_aux_ptr = a_aux if a_aux is not None else a_c
        b_3d = b
        b_sf_3d = b_sf if b_sf is not None else b
        if b.ndim == 2:
            stride_b_d0 = int(b.stride(0))
            stride_b_e = int(b.shape[0]) * stride_b_d0
        else:
            stride_b_e = int(b.stride(0))
            stride_b_d0 = int(b.stride(1))
    else:
        a_c = a if (a_kind == 0 and a.is_contiguous()) else (a.contiguous() if a_kind == 0 else _to_contiguous_resolved(a))
        if a_aux is not None:
            a_aux_ptr = _to_contiguous_resolved(a_aux) if a_kind == 4 else (a_aux if a_aux.is_contiguous() else a_aux.contiguous())
        else:
            a_aux_ptr = a_c
        b_sf_ptr = b_sf if b_sf is not None else b
        b_3d = b.unsqueeze(0) if b.ndim == 2 else b
        if b_kind >= 2:
            b_3d = _to_contiguous_resolved(b_3d)
        elif not b_3d.is_contiguous():
            b_3d = b_3d.contiguous()
        b_sf_3d = b_sf_ptr.unsqueeze(0) if (b_kind == 0 and b_sf_ptr.ndim == 2) else b_sf_ptr
        if b_kind == 0 and b_sf_3d.stride(-1) != 1:
            b_sf_3d = b_sf_3d.contiguous()
        stride_b_e = int(b_3d.stride(0))
        stride_b_d0 = int(b_3d.stride(1))
    if b_kind == 0:
        if b_sf_3d.ndim == 2:
            stride_bsf_d0 = int(b_sf_3d.stride(0))
            stride_bsf_e = int(b_sf_3d.shape[0]) * stride_bsf_d0
        else:
            stride_bsf_e = int(b_sf_3d.stride(0))
            stride_bsf_d0 = int(b_sf_3d.stride(1))
    else:
        stride_bsf_e = 0
        stride_bsf_d0 = 0
    dev = out.device
    kfn = _mxfp8_block_scaled_fallback_varlen_m_kernel
    ck_key = (
        id(kfn),
        dev.index,
        a_c.dtype,
        a_aux_ptr.dtype,
        b_3d.dtype,
        b_sf_3d.dtype,
        cu_ptr.dtype,
        out.dtype,
        flag_a.dtype,
        flag_b.dtype,
        is_varlen,
        a_kind,
        b_kind,
        b_is_nk,
        negate_a_q,
        negate_b_q,
        force_run,
    )
    _triton_launch_1d(
        kfn,
        _FALLBACK_PERSISTENT_CTAS,
        dev,
        ck_key,
        (
            a_c,
            a_aux_ptr,
            b_3d,
            b_sf_3d,
            cu_ptr,
            out,
            flag_a,
            flag_b,
            total_m,
            n_out,
            k_dim,
            num_experts,
            rk_a,
            rn_b,
            rk_b,
            stride_b_e,
            stride_b_d0,
            stride_bsf_e,
            stride_bsf_d0,
        ),
        {
            "IS_VARLEN": is_varlen,
            "A_KIND": a_kind,
            "B_KIND": b_kind,
            "B_IS_NK": b_is_nk,
            "NEGATE_A_Q": negate_a_q,
            "NEGATE_B_Q": negate_b_q,
            "FORCE_RUN": force_run,
            "num_warps": 4,
        },
        dev_ready=_dev_ready,
    )
    if _mark_out:
        _mark_tensor_mutated(out)


def _run_block_scaled_fallback_varlen_k(
    out: Tensor,
    *,
    a: Tensor,
    a_aux: Optional[Tensor],
    b: Tensor,
    b_aux: Optional[Tensor],
    cu_i32: Optional[Tensor],
    flag_a: Tensor,
    flag_b: Tensor,
    total_k: int,
    m_out: int,
    n_out: int,
    num_experts: int,
    total_tiles_a: int = 0,
    total_tiles_b: int = 0,
    a_kind: int,
    b_kind: int,
    negate_a_q: bool = False,
    negate_b_q: bool = False,
    add_to_output: bool = False,
    force_run: bool = False,
    _mark_out: bool = True,
    _inputs_ready: bool = False,
    _dev_ready: bool = False,
) -> None:
    if triton is None or m_out <= 0 or n_out <= 0 or num_experts <= 0:
        return
    assert (a_kind == 3) == (b_kind == 3), f"Raw varlen_k capture mode requires a_kind=3 and b_kind=3, got ({a_kind}, {b_kind})"
    if total_k >= _FORCE_FALLBACK_K_THRESHOLD:
        force_run = True
    is_varlen = cu_i32 is not None
    cu_ptr = cu_i32 if cu_i32 is not None else flag_a
    if _inputs_ready:
        a_c = a
        a_aux_ptr = a_aux if a_aux is not None else a_c
        b_c = b
        b_aux_ptr = b_aux if b_aux is not None else b_c
    else:
        a_c = a if (a_kind == 0 and a.is_contiguous()) else (a.contiguous() if a_kind == 0 else _to_contiguous_resolved(a))
        if a_aux is not None:
            a_aux_ptr = _to_contiguous_resolved(a_aux) if a_kind == 2 else (a_aux if a_aux.is_contiguous() else a_aux.contiguous())
        else:
            a_aux_ptr = a_c
        b_c = b if (b_kind == 0 and b.is_contiguous()) else (b.contiguous() if b_kind == 0 else _to_contiguous_resolved(b))
        b_aux_ptr = (b_aux if b_aux.is_contiguous() else b_aux.contiguous()) if b_aux is not None else b_c
    if out.ndim == 2:
        out_3d = out
        stride_om = int(out.stride(0))
        stride_oe = int(out.shape[0]) * stride_om
    else:
        out_3d = out
        stride_oe = int(out.stride(0))
        stride_om = int(out.stride(1))
    dev = out.device
    kfn = _mxfp8_block_scaled_fallback_varlen_k_kernel
    ck_key = (
        id(kfn),
        dev.index,
        a_c.dtype,
        a_aux_ptr.dtype,
        b_c.dtype,
        b_aux_ptr.dtype,
        cu_ptr.dtype,
        out_3d.dtype,
        flag_a.dtype,
        flag_b.dtype,
        is_varlen,
        a_kind,
        b_kind,
        negate_a_q,
        negate_b_q,
        add_to_output,
        force_run,
    )
    _triton_launch_1d(
        kfn,
        _FALLBACK_PERSISTENT_CTAS,
        dev,
        ck_key,
        (
            a_c,
            a_aux_ptr,
            b_c,
            b_aux_ptr,
            cu_ptr,
            out_3d,
            flag_a,
            flag_b,
            total_k,
            m_out,
            n_out,
            num_experts,
            total_tiles_a,
            total_tiles_b,
            stride_oe,
            stride_om,
        ),
        {
            "IS_VARLEN": is_varlen,
            "A_KIND": a_kind,
            "B_KIND": b_kind,
            "NEGATE_A_Q": negate_a_q,
            "NEGATE_B_Q": negate_b_q,
            "ADD_TO_OUTPUT": add_to_output,
            "FORCE_RUN": force_run,
            "num_warps": 4,
        },
        dev_ready=_dev_ready,
    )
    if _mark_out:
        _mark_tensor_mutated(out)


def _validate_varlen_m_sf(
    sf_e8: Tensor,
    total_m: int,
    dim: int,
    cu_seqlens_m: Tensor,
    device: torch.device,
) -> Tuple[Tensor, int, Tensor]:
    """Validate ``varlen_m`` packed scale factor shape & tile extents and normalize ``cu_seqlens_m``."""
    sf_k = dim // MXFP8_BLOCK_SIZE
    rk = _ceil_div(sf_k, SF_TILE_K)
    sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
    if sf_6d.ndim != 6 or int(sf_6d.shape[0]) != 1 or tuple(sf_6d.shape[2:]) != (rk, 32, 4, 4):
        raise ValueError(
            f"Expected varlen_m SF shape (1, T, {rk}, 32, 4, 4), got {tuple(sf_e8.shape)}"
        )
    sf_tiles = int(sf_6d.shape[1])
    if total_m > 0 and sf_tiles < _ceil_div(total_m, SF_TILE_M):
        raise ValueError(
            f"varlen_m SF buffer has {sf_tiles} tiles, smaller than minimum {_ceil_div(total_m, SF_TILE_M)} for {total_m} rows"
        )
    cu_i32 = _cu_to_i32(
        cu_seqlens_m,
        device,
        expected_total_rows=total_m,
        max_sf_tiles=(sf_tiles if total_m > 0 else None),
    )
    return sf_6d, sf_tiles, cu_i32


def _validate_varlen_k_sf(
    sf_e8: Tensor,
    mn: int,
    total_k: int,
    cu_seqlens_k: Tensor,
    device: torch.device,
) -> Tuple[Tensor, int, Tensor]:
    """Validate ``varlen_k`` packed scale factor shape & tile extents and normalize ``cu_seqlens_k``."""
    sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
    rm = _ceil_div(mn, SF_TILE_M)
    if sf_6d.ndim != 6 or int(sf_6d.shape[0]) != 1 or int(sf_6d.shape[1]) != rm or tuple(sf_6d.shape[3:]) != (32, 4, 4):
        raise ValueError(
            f"Expected varlen_k SF shape (1, {rm}, T, 32, 4, 4), got {tuple(sf_e8.shape)}"
        )
    total_tiles = int(sf_6d.shape[2])
    if total_k > 0 and mn > 0 and total_tiles < _ceil_div(total_k, SF_TILE_M):
        raise ValueError(
            f"varlen_k SF buffer has {total_tiles} tiles, smaller than minimum {_ceil_div(total_k, SF_TILE_M)} for {total_k} rows"
        )
    cu_i32 = _cu_to_i32(
        cu_seqlens_k,
        device,
        expected_total_rows=total_k,
        max_sf_tiles=(total_tiles if (total_k > 0 and mn > 0) else None),
    )
    return sf_6d, total_tiles, cu_i32


def _validate_weight_container(
    w: Any,
    expected_shape: Tuple[int, int, int],
    device: torch.device,
    *,
    quant_dim: int,
) -> list[Tensor]:
    """Validate actual ``MXFP8Weight32x32`` backing tensors (including cached packed SF and ``qdata_t``)."""
    qdata = w.qdata
    if not isinstance(qdata, Tensor):
        raise TypeError(f"Expected Tensor for w.qdata, got {type(qdata).__name__}")
    q_fp8 = _as_e4m3(qdata)
    if q_fp8.device != device:
        raise ValueError(f"Device mismatch: expected w.qdata on {device}, got {q_fp8.device}")
    if tuple(q_fp8.shape) != tuple(expected_shape):
        raise ValueError(f"Expected w.qdata shape {tuple(expected_shape)}, got {tuple(q_fp8.shape)}")
    e, d0, d1 = expected_shape
    refs: list[Tensor] = [q_fp8]
    if w.tile_scales is not None:
        if not isinstance(w.tile_scales, Tensor):
            raise TypeError(f"Expected Tensor for w.tile_scales, got {type(w.tile_scales).__name__}")
        ts = _as_e8m0(w.tile_scales)
        if ts.device != device:
            raise ValueError(f"Device mismatch: expected w.tile_scales on {device}, got {ts.device}")
        if d0 % MXFP8_BLOCK_SIZE != 0 or d1 % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"w.qdata dims ({d0}, {d1}) must be divisible by {MXFP8_BLOCK_SIZE}")
        exp_ts = (e, d0 // MXFP8_BLOCK_SIZE, d1 // MXFP8_BLOCK_SIZE)
        if tuple(ts.shape) != exp_ts:
            raise ValueError(f"Expected w.tile_scales shape {exp_ts}, got {tuple(ts.shape)}")
        refs.append(ts)

    # Validate BOTH cached packed SF tensors whenever present (primary direction required when
    # tile_scales is None), because hooks may call fprop_scale(), dgrad_scale(), or dequantize()!
    for sf_attr, sf_qdim in (("fprop_sf_packed", -1), ("dgrad_sf_packed", -2)):
        sf_packed = getattr(w, sf_attr, None)
        if sf_packed is None:
            if w.tile_scales is None and sf_qdim == quant_dim:
                raise ValueError(f"Weight container has tile_scales=None and missing {sf_attr}")
            continue
        if not isinstance(sf_packed, Tensor):
            raise TypeError(f"Expected Tensor for w.{sf_attr}, got {type(sf_packed).__name__}")
        sf_e8 = _as_e8m0(sf_packed)
        if sf_e8.device != device:
            raise ValueError(f"Device mismatch: expected w.{sf_attr} on {device}, got {sf_e8.device}")
        if sf_e8.ndim not in (5, 6):
            raise ValueError(f"Expected 5D or 6D w.{sf_attr}, got shape {tuple(sf_e8.shape)}")
        sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
        if tuple(sf_6d.shape[3:]) != (32, 4, 4):
            raise ValueError(f"Expected packed w.{sf_attr} atom shape (..., 32, 4, 4), got {tuple(sf_e8.shape)}")
        if sf_qdim == -1:
            if d1 % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"w.qdata last dim ({d1}) must be divisible by {MXFP8_BLOCK_SIZE}")
            exp_sf = (e, _ceil_div(d0, SF_TILE_M), _ceil_div(d1 // MXFP8_BLOCK_SIZE, SF_TILE_K), 32, 4, 4)
        else:
            if d0 % MXFP8_BLOCK_SIZE != 0:
                raise ValueError(f"w.qdata dim=-2 ({d0}) must be divisible by {MXFP8_BLOCK_SIZE}")
            exp_sf = (e, _ceil_div(d1, SF_TILE_M), _ceil_div(d0 // MXFP8_BLOCK_SIZE, SF_TILE_K), 32, 4, 4)
        if tuple(sf_6d.shape) != exp_sf:
            raise ValueError(f"Expected w.{sf_attr} shape {exp_sf}, got {tuple(sf_e8.shape)}")
        refs.append(sf_e8)

    qdata_t = getattr(w, "qdata_t", None)
    if qdata_t is not None:
        if not isinstance(qdata_t, Tensor):
            raise TypeError(f"Expected Tensor for w.qdata_t, got {type(qdata_t).__name__}")
        qt_fp8 = _as_e4m3(qdata_t)
        if qt_fp8.device != device:
            raise ValueError(f"Device mismatch: expected w.qdata_t on {device}, got {qt_fp8.device}")
        if tuple(qt_fp8.shape) != (e, d1, d0):
            raise ValueError(f"Expected w.qdata_t shape {(e, d1, d0)}, got {tuple(qt_fp8.shape)}")
        refs.append(qt_fp8)
    return refs


def dequant_varlen_m_bf16(
    qx: Tensor,
    sf_x: Tensor,
    cu_seqlens_m: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
) -> Tensor:
    """Zero-sync Triton dequantization of packed ``varlen_m`` MXFP8 ``(qx, sf_x)`` -> ``out_dtype``."""
    _require_mxfp8_triton_cuda(qx.device, "dequant_varlen_m_bf16")
    _reject_unsupported_ad("dequant_varlen_m_bf16", ("qx", qx), ("sf_x", sf_x))
    qx_c, neg_q = _prep_e4m3_for_dequant(qx)
    sf_e8 = _as_e8m0(sf_x)
    _assert_same_device("qx", qx_c, "sf_x", sf_e8)
    if _boundary_flag is not None and not _flag_trusted:
        _validate_boundary_flag(
            _boundary_flag, qx_c.device, min_slots=1, disjoint_from=(qx, qx_c, sf_x, sf_e8, cu_seqlens_m)
        )
    if qx_c.ndim != 2:
        raise ValueError(f"Expected 2D qx, got shape {tuple(qx_c.shape)}")
    total_m, dim = int(qx_c.shape[0]), int(qx_c.shape[1])
    if dim % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"qx.shape[1] ({dim}) must be divisible by {MXFP8_BLOCK_SIZE}")

    sf_k = dim // MXFP8_BLOCK_SIZE
    rk = _ceil_div(sf_k, SF_TILE_K)
    sf_6d, _, cu_i32 = _validate_varlen_m_sf(sf_e8, total_m, dim, cu_seqlens_m, qx_c.device)
    if _boundary_flag is not None and not _flag_trusted:
        _validate_boundary_flag(_boundary_flag, qx_c.device, min_slots=1, disjoint_from=(cu_i32,))
    num_experts = int(cu_i32.numel()) - 1
    if total_m == 0 or dim == 0:
        return torch.empty((total_m, dim), dtype=out_dtype, device=qx_c.device)
    if num_experts <= 0:
        raise ValueError(f"Cannot dequantize {total_m} rows with {num_experts} experts")

    sf_u8 = (sf_6d if sf_6d.is_contiguous() else sf_6d.contiguous()).view(torch.uint8)
    out = torch.empty((total_m, dim), dtype=out_dtype, device=qx_c.device)

    block_m = 8
    block_sf_k = 8
    k_tiles = _ceil_div(sf_k, block_sf_k)
    total_tiles = _ceil_div(total_m, block_m) * k_tiles
    grid = (min(total_tiles, _MAX_TRITON_GRID_X),)
    use_f64 = out_dtype == torch.float64
    can_write_flag = (_boundary_flag is not None) and (not use_f64)
    flag_ptr = _boundary_flag if can_write_flag else cu_i32
    with _maybe_cuda_device(qx_c.device):
        _dequant_varlen_m_tiled_kernel[grid](
            qx_c,
            sf_u8,
            cu_i32,
            out,
            flag_ptr,
            total_m,
            dim,
            sf_k,
            rk,
            k_tiles,
            num_experts,
            _bsearch_steps(num_experts),
            total_tiles,
            BLOCK_M=block_m,
            BLOCK_SF_K=block_sf_k,
            NEGATE_Q=neg_q,
            HAS_BOUNDARY_FLAG=can_write_flag,
            USE_FP64=use_f64,
            num_warps=4,
        )
    if can_write_flag and not _flag_trusted:
        _mark_tensor_mutated(_boundary_flag)
    _record_graph_mutated_tensor(out, fresh=True)
    return out


def dequant_weight_32x32_bf16(
    qdata: Tensor,
    tile_scales: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
) -> Tensor:
    """Direct Triton dequantization of ``MXFP8Weight32x32`` ``(qdata, tile_scales)`` -> ``out_dtype``."""
    _require_mxfp8_triton_cuda(qdata.device, "dequant_weight_32x32_bf16")
    _reject_unsupported_ad("dequant_weight_32x32_bf16", ("qdata", qdata), ("tile_scales", tile_scales))
    q_c, neg_q = _prep_e4m3_for_dequant(qdata)
    sc_e8 = _as_e8m0(tile_scales)
    _assert_same_device("qdata", q_c, "tile_scales", sc_e8)
    if _boundary_flag is not None and not _flag_trusted:
        _validate_boundary_flag(
            _boundary_flag, q_c.device, min_slots=1, disjoint_from=(qdata, q_c, tile_scales, sc_e8)
        )
    if q_c.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D qdata, got shape {tuple(q_c.shape)}")
    is_2d = q_c.ndim == 2
    q3 = q_c.unsqueeze(0) if is_2d else q_c
    e, m, k = int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2])
    if m % MXFP8_BLOCK_SIZE != 0 or k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"qdata matrix dims ({m}, {k}) must be divisible by {MXFP8_BLOCK_SIZE}")
    nm_tiles = m // MXFP8_BLOCK_SIZE
    nk_tiles = k // MXFP8_BLOCK_SIZE
    expected_sc_shape = (nm_tiles, nk_tiles) if is_2d else (e, nm_tiles, nk_tiles)
    if tuple(sc_e8.shape) != expected_sc_shape:
        raise ValueError(f"Expected tile_scales shape {expected_sc_shape}, got {tuple(sc_e8.shape)}")
    sc3 = (sc_e8.unsqueeze(0) if is_2d else sc_e8).contiguous().view(torch.uint8)
    out3 = torch.empty((e, m, k), dtype=out_dtype, device=q3.device)
    if e > 0 and m > 0 and k > 0:
        tiles_per_e = nm_tiles * nk_tiles
        total_tiles = e * tiles_per_e
        grid = (min(total_tiles, _MAX_TRITON_GRID_X),)
        use_f64 = out_dtype == torch.float64
        can_write_flag = (_boundary_flag is not None) and (not use_f64)
        flag_ptr = _boundary_flag if can_write_flag else sc3
        with _maybe_cuda_device(q3.device):
            _dequant_weight_32x32_kernel[grid](
                q3,
                sc3,
                out3,
                flag_ptr,
                tiles_per_e,
                nk_tiles,
                q3.stride(0),
                q3.stride(1),
                sc3.stride(0),
                sc3.stride(1),
                out3.stride(0),
                out3.stride(1),
                total_tiles,
                NEGATE_Q=neg_q,
                HAS_BOUNDARY_FLAG=can_write_flag,
                USE_FP64=use_f64,
                num_warps=4,
            )
        if can_write_flag and not _flag_trusted:
            _mark_tensor_mutated(_boundary_flag)
        _record_graph_mutated_tensor(out3, fresh=True)
    return out3.squeeze(0) if is_2d else out3


def dequant_dense_3d_bf16(
    w_q: Tensor,
    w_sf: Tensor,
    *,
    quant_dim: int = -1,
    out_dtype: torch.dtype = torch.bfloat16,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
) -> Tensor:
    """Triton dequantization of packed 2D/3D MXFP8 tensor ``(w_q, w_sf)`` along ``quant_dim in (-1, -2)``."""
    _require_mxfp8_triton_cuda(w_q.device, "dequant_dense_3d_bf16")
    _reject_unsupported_ad("dequant_dense_3d_bf16", ("w_q", w_q), ("w_sf", w_sf))
    q_c, neg_q = _prep_e4m3_for_dequant(w_q)
    sf_e8 = _as_e8m0(w_sf)
    _assert_same_device("w_q", q_c, "w_sf", sf_e8)
    if _boundary_flag is not None and not _flag_trusted:
        _validate_boundary_flag(
            _boundary_flag, q_c.device, min_slots=1, disjoint_from=(w_q, q_c, w_sf, sf_e8)
        )
    if q_c.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D w_q, got shape {tuple(q_c.shape)}")
    norm_dim = quant_dim if quant_dim < 0 else quant_dim - q_c.ndim
    if norm_dim not in (-1, -2):
        raise ValueError(f"quant_dim must normalize to -1 or -2, got {quant_dim}")

    is_2d = q_c.ndim == 2
    q3 = q_c.unsqueeze(0) if is_2d else q_c
    e, d0, d1 = int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2])
    if norm_dim == -1:
        if d1 % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"w_q last dim ({d1}) must be divisible by {MXFP8_BLOCK_SIZE}")
        sf_k = d1 // MXFP8_BLOCK_SIZE
        mn_logical = d0
    else:
        if d0 % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"w_q dim=-2 ({d0}) must be divisible by {MXFP8_BLOCK_SIZE}")
        sf_k = d0 // MXFP8_BLOCK_SIZE
        mn_logical = d1

    rn = _ceil_div(mn_logical, SF_TILE_M)
    rk = _ceil_div(sf_k, SF_TILE_K)
    exp_packed_shape = (e, rn, rk, 32, 4, 4)

    if sf_e8.ndim in (2, 3):
        sf_3d = sf_e8.unsqueeze(0) if sf_e8.ndim == 2 else sf_e8
        if (is_2d and sf_e8.ndim == 3 and int(sf_3d.shape[0]) != 1) or (not is_2d and sf_e8.ndim != 3):
            raise ValueError(
                f"Expected unpacked SF shape {(mn_logical, sf_k) if is_2d else (e, mn_logical, sf_k)}, got {tuple(sf_e8.shape)}"
            )
        if tuple(sf_3d.shape) != (e, mn_logical, sf_k):
            raise ValueError(
                f"Expected unpacked SF shape {(mn_logical, sf_k) if is_2d else (e, mn_logical, sf_k)}, got {tuple(sf_e8.shape)}"
            )
        if e > 0 and d0 > 0 and d1 > 0:
            sf_e8 = pack_sf_128x4(sf_3d)
    elif sf_e8.ndim in (5, 6):
        sf_6d_chk = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
        if tuple(sf_6d_chk.shape[3:]) != (32, 4, 4):
            raise ValueError(f"Expected packed SF atom shape (..., 32, 4, 4), got {tuple(sf_e8.shape)}")
        if tuple(sf_6d_chk.shape) != exp_packed_shape:
            raise ValueError(f"Expected packed SF shape {exp_packed_shape}, got {tuple(sf_e8.shape)}")
    else:
        raise ValueError(f"Expected 2D/3D unpacked or 5D/6D packed SF tensor, got shape {tuple(sf_e8.shape)}")

    if e == 0 or d0 == 0 or d1 == 0:
        out_empty = torch.empty((e, d0, d1), dtype=out_dtype, device=q3.device)
        return out_empty.squeeze(0) if is_2d else out_empty

    sf_6d = sf_e8.unsqueeze(0) if sf_e8.ndim == 5 else sf_e8
    sf_u8 = (sf_6d if sf_6d.is_contiguous() else sf_6d.contiguous()).view(torch.uint8)
    out3 = torch.empty((e, d0, d1), dtype=out_dtype, device=q3.device)
    use_f64 = out_dtype == torch.float64
    can_write_flag = (_boundary_flag is not None) and (not use_f64)
    flag_ptr = _boundary_flag if can_write_flag else sf_u8

    if norm_dim == -1:
        block_n = 8
        block_sf_k = 8
        n_row_tiles = _ceil_div(d0, block_n)
        k_tiles = _ceil_div(sf_k, block_sf_k)
        total_tiles = e * n_row_tiles * k_tiles
        grid = (min(total_tiles, _MAX_TRITON_GRID_X),)
        with _maybe_cuda_device(q3.device):
            _dequant_dense_3d_dimm1_kernel[grid](
                q3,
                sf_u8,
                out3,
                flag_ptr,
                d0,
                d1,
                sf_k,
                rn,
                rk,
                n_row_tiles,
                k_tiles,
                q3.stride(0),
                q3.stride(1),
                out3.stride(0),
                out3.stride(1),
                total_tiles,
                BLOCK_N=block_n,
                BLOCK_SF_K=block_sf_k,
                NEGATE_Q=neg_q,
                HAS_BOUNDARY_FLAG=can_write_flag,
                USE_FP64=use_f64,
                num_warps=4,
            )
    else:
        r_sfk = rk
        block_n = 64
        n_tiles = _ceil_div(d1, block_n)
        total_tiles = e * sf_k * n_tiles
        grid = (min(total_tiles, _MAX_TRITON_GRID_X),)
        with _maybe_cuda_device(q3.device):
            _dequant_dense_3d_dimm2_kernel[grid](
                q3,
                sf_u8,
                out3,
                flag_ptr,
                d0,
                d1,
                sf_k,
                rn,
                r_sfk,
                n_tiles,
                q3.stride(0),
                q3.stride(1),
                out3.stride(0),
                out3.stride(1),
                total_tiles,
                BLOCK_N=block_n,
                NEGATE_Q=neg_q,
                HAS_BOUNDARY_FLAG=can_write_flag,
                USE_FP64=use_f64,
                num_warps=4,
            )
    if can_write_flag and not _flag_trusted:
        _mark_tensor_mutated(_boundary_flag)
    _record_graph_mutated_tensor(out3, fresh=True)
    return out3.squeeze(0) if is_2d else out3


def dequant_varlen_k_bf16(
    q_mn_k: Tensor,
    sf_mn_k: Tensor,
    cu_seqlens_k: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
) -> Tensor:
    """Zero-sync Triton dequantization of ``varlen_k`` ``(MN, total_K)`` -> row-major ``(total_K, MN)``."""
    _require_mxfp8_triton_cuda(q_mn_k.device, "dequant_varlen_k_bf16")
    _reject_unsupported_ad("dequant_varlen_k_bf16", ("q_mn_k", q_mn_k), ("sf_mn_k", sf_mn_k))
    q_fp8 = _as_e4m3(q_mn_k)
    neg_q = bool(q_fp8.is_neg())
    if neg_q:
        q_fp8 = torch._neg_view(q_fp8)
    sf_e8 = _as_e8m0(sf_mn_k)
    _assert_same_device("q_mn_k", q_fp8, "sf_mn_k", sf_e8)
    if _boundary_flag is not None and not _flag_trusted:
        _validate_boundary_flag(
            _boundary_flag, q_fp8.device, min_slots=1, disjoint_from=(q_mn_k, q_fp8, sf_mn_k, sf_e8, cu_seqlens_k)
        )
    if q_fp8.ndim != 2:
        raise ValueError(f"Expected 2D q_mn_k, got shape {tuple(q_fp8.shape)}")
    mn, total_k = int(q_fp8.shape[0]), int(q_fp8.shape[1])

    sf_6d, total_tiles, cu_i32 = _validate_varlen_k_sf(sf_e8, mn, total_k, cu_seqlens_k, q_fp8.device)
    if _boundary_flag is not None and not _flag_trusted:
        _validate_boundary_flag(_boundary_flag, q_fp8.device, min_slots=1, disjoint_from=(cu_i32,))
    num_experts = int(cu_i32.numel()) - 1
    if total_k == 0 or mn == 0:
        return torch.empty((total_k, mn), dtype=out_dtype, device=q_fp8.device)
    if num_experts <= 0:
        raise ValueError(f"Cannot dequantize {total_k} rows with {num_experts} experts")

    # q_mn_k is typically MN-major stride (1, MN), so q_mn_k.t() is contiguous (total_K, MN).
    q_row = q_fp8.t()
    if not q_row.is_contiguous():
        q_row = q_row.contiguous()

    sf_u8 = (sf_6d if sf_6d.is_contiguous() else sf_6d.contiguous()).view(torch.uint8)
    out_row = torch.empty((total_k, mn), dtype=out_dtype, device=q_row.device)

    block_k = 8
    block_mn = 64
    mn_tiles = _ceil_div(mn, block_mn)
    total_work = _ceil_div(total_k, block_k) * mn_tiles
    grid = (min(total_work, _MAX_TRITON_GRID_X),)
    use_f64 = out_dtype == torch.float64
    can_write_flag = (_boundary_flag is not None) and (not use_f64)
    flag_ptr = _boundary_flag if can_write_flag else cu_i32
    with _maybe_cuda_device(q_row.device):
        _dequant_varlen_k_to_row_kernel[grid](
            q_row,
            sf_u8,
            cu_i32,
            out_row,
            flag_ptr,
            total_k,
            mn,
            total_tiles,
            mn_tiles,
            num_experts,
            _bsearch_steps(num_experts),
            total_work,
            BLOCK_K=block_k,
            BLOCK_MN=block_mn,
            NEGATE_Q=neg_q,
            HAS_BOUNDARY_FLAG=can_write_flag,
            USE_FP64=use_f64,
            num_warps=4,
        )
    if can_write_flag and not _flag_trusted:
        _mark_tensor_mutated(_boundary_flag)
    _record_graph_mutated_tensor(out_row, fresh=True)
    return out_row


def quant_dequant_1x32_row_bf16(
    x: Tensor,
    *,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tensor:
    """Single-pass Triton exact B300 1x32 RCEIL MXFP8 quant+dequant along ``dim=-1`` -> BF16."""
    if _trusted:
        x_c = x
        orig_shape = x_c.shape
        k = int(orig_shape[-1])
        m = int(orig_shape[0]) if x_c.ndim == 2 else int(math.prod(orig_shape[:-1]))
    else:
        _require_mxfp8_triton_cuda(x.device, "quant_dequant_1x32_row_bf16")
        _assert_supported_mxfp8_dtype("x", x)
        _reject_unsupported_ad("quant_dequant_1x32_row_bf16", ("x", x))
        if x.ndim < 1 or int(x.shape[-1]) % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"Last dim {x.shape[-1] if x.ndim >= 1 else None} must be divisible by 32")
        x_c = _to_contiguous_resolved(x)
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(_boundary_flag, x_c.device, min_slots=1, disjoint_from=(x, x_c))
        orig_shape = x_c.shape
        k = int(orig_shape[-1])
        m = int(orig_shape[0]) if x_c.ndim == 2 else int(math.prod(orig_shape[:-1]))
    dev = x_c.device
    if m == 0 or k == 0:
        return torch.empty(orig_shape, dtype=torch.bfloat16, device=dev)
    x_2d = x_c if x_c.ndim == 2 else x_c.view(m, k)
    out_2d = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
    sf_k = k >> 5
    k_tiles = (sf_k + 7) >> 3
    total_tiles = ((m + 15) >> 4) * k_tiles
    grid_x = total_tiles if total_tiles < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
    has_flag = _boundary_flag is not None
    flag_ptr = _boundary_flag if has_flag else out_2d
    kfn = _quant_dequant_1x32_row_bf16_kernel
    ck_key = (
        (id(kfn), dev.index, x_2d.dtype, flag_ptr.dtype, has_flag)
        if (
            _CAN_TRITON_FAST_LAUNCH
            and not _is_torch_compiling()
            and ((x_2d.data_ptr() | out_2d.data_ptr()) & 15) == 0
            and 16 <= k <= _INT32_MAX
            and (k & 15) == 0
        )
        else None
    )
    _triton_launch_1d(
        kfn,
        grid_x,
        dev,
        ck_key,
        (x_2d, out_2d, flag_ptr, m, k, k_tiles, total_tiles),
        {"BLOCK_M": 16, "BLOCK_SF_K": 8, "HAS_BOUNDARY_FLAG": has_flag, "num_warps": 4},
        dev_ready=_dev_ready,
    )
    if not _trusted:
        if has_flag and not _flag_trusted:
            _mark_tensor_mutated(_boundary_flag)
        _record_graph_mutated_tensor(out_2d, fresh=True)
    return out_2d if x_c.ndim == 2 else out_2d.view(orig_shape)


def quant_dequant_1x32_col_bf16(
    x: Tensor,
    *,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tensor:
    """Single-pass Triton exact B300 1x32 RCEIL MXFP8 quant+dequant along ``dim=-2`` -> BF16."""
    if _trusted:
        x_c = x
    else:
        _require_mxfp8_triton_cuda(x.device, "quant_dequant_1x32_col_bf16")
        _assert_supported_mxfp8_dtype("x", x)
        _reject_unsupported_ad("quant_dequant_1x32_col_bf16", ("x", x))
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(x.shape)}")
        x_c = _to_contiguous_resolved(x)
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(_boundary_flag, x_c.device, min_slots=1, disjoint_from=(x, x_c))
    is_2d = x_c.ndim == 2
    dev = x_c.device
    if is_2d:
        e = 1
        m, n = int(x_c.shape[0]), int(x_c.shape[1])
        x3 = x_c
        out3 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        s_xb = m * n
        s_xm = n
        s_ob = s_xb
        s_om = n
    else:
        e, m, n = int(x_c.shape[0]), int(x_c.shape[1]), int(x_c.shape[2])
        x3 = x_c
        out3 = torch.empty((e, m, n), dtype=torch.bfloat16, device=dev)
        s_xb, s_xm = int(x3.stride(0)), int(x3.stride(1))
        s_ob, s_om = int(out3.stride(0)), int(out3.stride(1))
    if e > 0 and m > 0 and n > 0:
        nm_blks = (m + 31) >> 5
        n_tiles = (n + 63) >> 6
        tiles_per_e = nm_blks * n_tiles
        total_tiles = e * tiles_per_e
        grid_x = total_tiles if total_tiles < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
        has_flag = _boundary_flag is not None
        flag_ptr = _boundary_flag if has_flag else out3
        kfn = _quant_dequant_1x32_col_bf16_kernel
        ck_key = (
            (id(kfn), dev.index, x3.dtype, flag_ptr.dtype, has_flag)
            if (
                _CAN_TRITON_FAST_LAUNCH
                and not _is_torch_compiling()
                and ((x3.data_ptr() | out3.data_ptr()) & 15) == 0
                and n >= 16
                and (n & 15) == 0
                and s_xb >= 16
                and (s_xb & 15) == 0
                and s_xm >= 16
                and (s_xm & 15) == 0
                and s_ob >= 16
                and (s_ob & 15) == 0
                and s_om >= 16
                and (s_om & 15) == 0
            )
            else None
        )
        _triton_launch_1d(
            kfn,
            grid_x,
            dev,
            ck_key,
            (x3, out3, flag_ptr, m, n, n_tiles, tiles_per_e, s_xb, s_xm, s_ob, s_om, total_tiles),
            {"BLOCK_N": 64, "HAS_BOUNDARY_FLAG": has_flag, "num_warps": 2},
            dev_ready=_dev_ready,
        )
        if not _trusted:
            if has_flag and not _flag_trusted:
                _mark_tensor_mutated(_boundary_flag)
            _record_graph_mutated_tensor(out3, fresh=True)
    return out3


def quant_dequant_32x32_bf16(
    w: Tensor,
    *,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tensor:
    """Single-pass Triton exact B300 32x32 tile-constant RCEIL MXFP8 quant+dequant -> BF16."""
    if _trusted:
        w_c = w
        m, k = int(w_c.shape[-2]), int(w_c.shape[-1])
    else:
        _require_mxfp8_triton_cuda(w.device, "quant_dequant_32x32_bf16")
        _assert_supported_mxfp8_dtype("w", w)
        _reject_unsupported_ad("quant_dequant_32x32_bf16", ("w", w))
        if w.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(w.shape)}")
        m, k = int(w.shape[-2]), int(w.shape[-1])
        if m % MXFP8_BLOCK_SIZE != 0 or k % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"Both matrix dims ({m}, {k}) must be divisible by 32")
        w_c = _to_contiguous_resolved(w)
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(_boundary_flag, w_c.device, min_slots=1, disjoint_from=(w, w_c))
    is_2d = w_c.ndim == 2
    dev = w_c.device
    if is_2d:
        e = 1
        w3 = w_c
        out3 = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
        s_wb = m * k
        s_wm = k
        s_ob = s_wb
        s_om = k
    else:
        e = int(w_c.shape[0])
        w3 = w_c
        out3 = torch.empty((e, m, k), dtype=torch.bfloat16, device=dev)
        s_wb, s_wm = int(w3.stride(0)), int(w3.stride(1))
        s_ob, s_om = int(out3.stride(0)), int(out3.stride(1))
    if e > 0 and m > 0 and k > 0:
        nm_tiles = m >> 5
        nk_tiles = k >> 5
        tiles_per_e = nm_tiles * nk_tiles
        total_tiles = e * tiles_per_e
        grid_x = total_tiles if total_tiles < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
        has_flag = _boundary_flag is not None
        flag_ptr = _boundary_flag if has_flag else out3
        kfn = _quant_dequant_32x32_bf16_kernel
        ck_key = (
            (id(kfn), dev.index, w3.dtype, flag_ptr.dtype, has_flag)
            if (
                _CAN_TRITON_FAST_LAUNCH
                and not _is_torch_compiling()
                and ((w3.data_ptr() | out3.data_ptr()) & 15) == 0
                and s_wb >= 16
                and (s_wb & 15) == 0
                and s_wm >= 16
                and (s_wm & 15) == 0
                and s_ob >= 16
                and (s_ob & 15) == 0
                and s_om >= 16
                and (s_om & 15) == 0
            )
            else None
        )
        _triton_launch_1d(
            kfn,
            grid_x,
            dev,
            ck_key,
            (
                w3,
                out3,
                flag_ptr,
                tiles_per_e,
                nk_tiles,
                s_wb,
                s_wm,
                s_ob,
                s_om,
                total_tiles,
            ),
            {"HAS_BOUNDARY_FLAG": has_flag, "num_warps": 4},
            dev_ready=_dev_ready,
        )
        if not _trusted:
            if has_flag and not _flag_trusted:
                _mark_tensor_mutated(_boundary_flag)
            _record_graph_mutated_tensor(out3, fresh=True)
    return out3


def quant_dequant_varlen_k_bf16(
    x_rows: Tensor,
    cu_seqlens_k: Tensor,
    *,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _cu_blks: Optional[Tensor] = None,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tensor:
    """Zero-sync per-expert isolated 1x32 col-wise quant+dequant along ``cu_seqlens_k`` -> BF16 ``(total_K, MN)``."""
    if _trusted:
        x_c = x_rows
        cu_i32 = cu_seqlens_k
        total_k, mn = int(x_c.shape[0]), int(x_c.shape[1])
    else:
        _require_mxfp8_triton_cuda(x_rows.device, "quant_dequant_varlen_k_bf16")
        _assert_supported_mxfp8_dtype("x_rows", x_rows)
        _reject_unsupported_ad("quant_dequant_varlen_k_bf16", ("x_rows", x_rows))
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(
                _boundary_flag, x_rows.device, min_slots=1, disjoint_from=(x_rows, cu_seqlens_k)
            )
        if x_rows.ndim != 2:
            raise ValueError(f"Expected 2D x_rows, got shape {tuple(x_rows.shape)}")
        x_c = _to_contiguous_resolved(x_rows)
        total_k, mn = int(x_c.shape[0]), int(x_c.shape[1])
        cu_i32 = _cu_to_i32(cu_seqlens_k, x_c.device, expected_total_rows=total_k)
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(_boundary_flag, x_c.device, min_slots=1, disjoint_from=(x_c, cu_i32))
    dev = x_c.device
    num_experts = int(cu_i32.numel()) - 1
    if total_k == 0 or mn == 0:
        return torch.empty((total_k, mn), dtype=torch.bfloat16, device=dev)
    if num_experts <= 0:
        raise ValueError(f"Cannot quantize {total_k} rows with {num_experts} experts")
    if num_experts == 1:
        return quant_dequant_1x32_col_bf16(
            x_c, _boundary_flag=_boundary_flag, _flag_trusted=_flag_trusted, _trusted=_trusted, _dev_ready=_dev_ready
        )

    cu_blks = (
        _cu_blks
        if (_trusted and _cu_blks is not None)
        else _compute_varlen_k_cu_blks_i32(cu_i32, _dev_ready=_dev_ready)
    )
    max_blks = min(total_k, (total_k >> 5) + num_experts)

    out = torch.empty((total_k, mn), dtype=torch.bfloat16, device=dev)
    n_tiles = (mn + 63) >> 6
    grid_x = min(max_blks * n_tiles, _MAX_TRITON_GRID_X)
    has_flag = _boundary_flag is not None
    flag_ptr = _boundary_flag if has_flag else cu_i32
    kfn = _quant_dequant_varlen_k_bf16_kernel
    ck_key = (
        (id(kfn), dev.index, x_c.dtype, flag_ptr.dtype, cu_i32.dtype, cu_blks.dtype, has_flag)
        if (
            _CAN_TRITON_FAST_LAUNCH
            and not _is_torch_compiling()
            and ((x_c.data_ptr() | out.data_ptr()) & 15) == 0
            and 16 <= mn <= _INT32_MAX
            and (mn & 15) == 0
        )
        else None
    )
    _triton_launch_1d(
        kfn,
        grid_x,
        dev,
        ck_key,
        (x_c, out, flag_ptr, cu_i32, cu_blks, mn, n_tiles, num_experts, _bsearch_steps(num_experts)),
        {"BLOCK_N": 64, "HAS_BOUNDARY_FLAG": has_flag, "num_warps": 2},
        dev_ready=_dev_ready,
    )
    if not _trusted:
        if has_flag and not _flag_trusted:
            _mark_tensor_mutated(_boundary_flag)
        _record_graph_mutated_tensor(out, fresh=True)
    return out


def fused_swiglu_quant_dequant_1x32_bf16(
    g13: Tensor,
    *,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tensor:
    """Single-pass Triton SwiGLU + 1x32 RCEIL MXFP8 quant_dequant -> BF16 ``(R, H_e)``."""
    if _trusted:
        g13_c = g13
        rows, two_he = int(g13_c.shape[0]), int(g13_c.shape[1])
        he = two_he >> 1
    else:
        _require_mxfp8_triton_cuda(g13.device, "fused_swiglu_quant_dequant_1x32_bf16")
        _assert_supported_mxfp8_dtype("g13", g13)
        _reject_unsupported_ad("fused_swiglu_quant_dequant_1x32_bf16", ("g13", g13))
        if g13.ndim != 2 or int(g13.shape[1]) % 2 != 0:
            raise ValueError(f"Expected 2D g13 with even last dim, got {tuple(g13.shape)}")
        g13_c = _to_contiguous_resolved(g13)
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(_boundary_flag, g13_c.device, min_slots=1, disjoint_from=(g13, g13_c))
        rows, two_he = int(g13_c.shape[0]), int(g13_c.shape[1])
        he = two_he >> 1
        if he % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"SwiGLU hidden dim {he} must be divisible by {MXFP8_BLOCK_SIZE}")
    dev = g13_c.device
    out = torch.empty((rows, he), dtype=torch.bfloat16, device=dev)
    if rows == 0 or he == 0:
        return out
    sf_k = he >> 5
    k_tiles = (sf_k + 7) >> 3
    total_tiles = ((rows + 7) >> 3) * k_tiles
    grid_x = total_tiles if total_tiles < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
    has_flag = _boundary_flag is not None
    flag_ptr = _boundary_flag if has_flag else out
    kfn = _fused_swiglu_quant_dequant_bf16_kernel
    ck_key = (
        (id(kfn), dev.index, g13_c.dtype, flag_ptr.dtype, has_flag)
        if (
            _CAN_TRITON_FAST_LAUNCH
            and not _is_torch_compiling()
            and ((g13_c.data_ptr() | out.data_ptr()) & 15) == 0
            and 16 <= he <= _INT32_MAX
            and (he & 15) == 0
        )
        else None
    )
    _triton_launch_1d(
        kfn,
        grid_x,
        dev,
        ck_key,
        (g13_c, out, flag_ptr, rows, he, k_tiles, total_tiles),
        {"BLOCK_M": 8, "BLOCK_SF_K": 8, "HAS_BOUNDARY_FLAG": has_flag, "num_warps": 4},
        dev_ready=_dev_ready,
    )
    if not _trusted:
        if has_flag and not _flag_trusted:
            _mark_tensor_mutated(_boundary_flag)
        _record_graph_mutated_tensor(out, fresh=True)
    return out


def fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
    g13: Tensor,
    dh: Optional[Tensor],
    cu_seqlens_m: Tensor,
    *,
    need_h_col: bool = True,
    need_dg13_col: bool = True,
    need_dg13_row: bool = True,
    _boundary_flags: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _cu_blks: Optional[Tensor] = None,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    """Single-pass K5-dual exact FP32 SwiGLU bwd emitting ``(h_col_hat, dg13_col_hat, dg13_row_hat)`` BF16."""
    if _trusted:
        g13_c = g13
        rows, two_he = int(g13_c.shape[0]), int(g13_c.shape[1])
        he = two_he >> 1
        dh_c = dh if dh is not None else g13_c
        cu_i32 = cu_seqlens_m
    else:
        _require_mxfp8_triton_cuda(g13.device, "fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16")
        _assert_supported_mxfp8_dtype("g13", g13)
        _reject_unsupported_ad("fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16", ("g13", g13), ("dh", dh))
        if _boundary_flags is not None and not _flag_trusted:
            _validate_boundary_flag(
                _boundary_flags, g13.device, min_slots=3, name="_boundary_flags", disjoint_from=(g13, dh, cu_seqlens_m)
            )
        g13_c = _to_contiguous_resolved(g13)
        if g13_c.ndim != 2 or int(g13_c.shape[1]) % 2 != 0:
            raise ValueError(f"Expected 2D g13 with even last dim, got {tuple(g13_c.shape)}")
        rows, two_he = int(g13_c.shape[0]), int(g13_c.shape[1])
        he = two_he >> 1
        if he % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"SwiGLU hidden dim {he} must be divisible by {MXFP8_BLOCK_SIZE}")
        need_dh = bool(need_dg13_col or need_dg13_row)
        if need_dh:
            if dh is None:
                raise ValueError("dh is required when need_dg13_col or need_dg13_row is True")
            _assert_supported_mxfp8_dtype("dh", dh)
            dh_c = _to_contiguous_resolved(dh)
            _assert_same_device("g13", g13_c, "dh", dh_c)
            if tuple(dh_c.shape) != (rows, he):
                raise ValueError(f"Expected dh shape {(rows, he)}, got {tuple(dh_c.shape)}")
        else:
            dh_c = g13_c
        cu_i32 = _cu_to_i32(cu_seqlens_m, g13_c.device, expected_total_rows=rows)
        if _boundary_flags is not None and not _flag_trusted:
            _validate_boundary_flag(
                _boundary_flags, g13_c.device, min_slots=3, name="_boundary_flags", disjoint_from=(g13_c, dh_c, cu_i32)
            )
    dev = g13_c.device
    num_experts = int(cu_i32.numel()) - 1

    h_col = torch.empty((rows, he), dtype=torch.bfloat16, device=dev) if need_h_col else None
    dg13_col = torch.empty((rows, two_he), dtype=torch.bfloat16, device=dev) if need_dg13_col else None
    dg13_row = torch.empty((rows, two_he), dtype=torch.bfloat16, device=dev) if need_dg13_row else None
    if rows == 0 or he == 0 or not (need_h_col or need_dg13_col or need_dg13_row):
        return h_col, dg13_col, dg13_row
    if num_experts <= 0:
        raise ValueError(f"Cannot run SwiGLU backward on {rows} rows with {num_experts} experts")

    cu_blks = (
        _cu_blks
        if (_trusted and _cu_blks is not None)
        else _compute_varlen_k_cu_blks_i32(cu_i32, _dev_ready=_dev_ready)
    )
    max_blks = min(rows, (rows >> 5) + num_experts)

    dummy = h_col if h_col is not None else (dg13_col if dg13_col is not None else dg13_row)
    assert dummy is not None
    h_p = h_col if h_col is not None else dummy
    dc_p = dg13_col if dg13_col is not None else dummy
    dr_p = dg13_row if dg13_row is not None else dummy
    has_flag = _boundary_flags is not None
    flags_ptr = _boundary_flags if has_flag else cu_i32
    h_tiles = he >> 5
    grid_x = min(max_blks * h_tiles, _MAX_TRITON_GRID_X)
    kfn = _fused_swiglu_bwd_dual_varlen_k_bf16_kernel
    ck_key = (
        (
            id(kfn),
            dev.index,
            g13_c.dtype,
            dh_c.dtype,
            cu_i32.dtype,
            cu_blks.dtype,
            flags_ptr.dtype,
            bool(need_h_col),
            bool(need_dg13_col),
            bool(need_dg13_row),
            has_flag,
        )
        if (
            _CAN_TRITON_FAST_LAUNCH
            and not _is_torch_compiling()
            and ((g13_c.data_ptr() | dh_c.data_ptr() | h_p.data_ptr() | dc_p.data_ptr() | dr_p.data_ptr()) & 15) == 0
            and 16 <= he <= _INT32_MAX
            and (he & 15) == 0
        )
        else None
    )
    _triton_launch_1d(
        kfn,
        grid_x,
        dev,
        ck_key,
        (g13_c, dh_c, cu_i32, cu_blks, h_p, dc_p, dr_p, flags_ptr, he, h_tiles, num_experts, _bsearch_steps(num_experts)),
        {
            "NEED_H_COL": bool(need_h_col),
            "NEED_DG13_COL": bool(need_dg13_col),
            "NEED_DG13_ROW": bool(need_dg13_row),
            "HAS_BOUNDARY_FLAG": has_flag,
            "num_warps": 4,
        },
        dev_ready=_dev_ready,
    )
    if not _trusted:
        if has_flag and not _flag_trusted:
            _mark_tensor_mutated(_boundary_flags)
        _record_graph_mutated_tensor(h_col, fresh=True)
        _record_graph_mutated_tensor(dg13_col, fresh=True)
        _record_graph_mutated_tensor(dg13_row, fresh=True)
    return h_col, dg13_col, dg13_row


def fused_tanh_gelu_quant_dequant_1x32_bf16(
    preact: Tensor,
    *,
    _boundary_flag: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tensor:
    """Single-pass Triton tanh-GELU + exact 1x32 RCEIL MXFP8 quant_dequant -> BF16."""
    if _trusted:
        pre_c = preact
        rows, cols = int(pre_c.shape[0]), int(pre_c.shape[1])
    else:
        _require_mxfp8_triton_cuda(preact.device, "fused_tanh_gelu_quant_dequant_1x32_bf16")
        _assert_supported_mxfp8_dtype("preact", preact)
        _reject_unsupported_ad("fused_tanh_gelu_quant_dequant_1x32_bf16", ("preact", preact))
        pre_c = _to_contiguous_resolved(preact)
        if _boundary_flag is not None and not _flag_trusted:
            _validate_boundary_flag(_boundary_flag, pre_c.device, min_slots=1, disjoint_from=(preact, pre_c))
        if pre_c.ndim != 2:
            raise ValueError(f"Expected 2D preact, got shape {tuple(pre_c.shape)}")
        rows, cols = int(pre_c.shape[0]), int(pre_c.shape[1])
        if cols % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"preact cols ({cols}) must be divisible by {MXFP8_BLOCK_SIZE}")
    dev = pre_c.device
    out = torch.empty((rows, cols), dtype=torch.bfloat16, device=dev)
    if rows == 0 or cols == 0:
        return out
    sf_k = cols >> 5
    k_tiles = (sf_k + 7) >> 3
    total_tiles = ((rows + 7) >> 3) * k_tiles
    grid_x = total_tiles if total_tiles < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
    has_flag = _boundary_flag is not None
    flag_ptr = _boundary_flag if has_flag else out
    kfn = _fused_tanh_gelu_quant_dequant_bf16_kernel
    ck_key = (
        (id(kfn), dev.index, pre_c.dtype, flag_ptr.dtype, has_flag)
        if (
            _CAN_TRITON_FAST_LAUNCH
            and not _is_torch_compiling()
            and ((pre_c.data_ptr() | out.data_ptr()) & 15) == 0
            and 16 <= cols <= _INT32_MAX
            and (cols & 15) == 0
        )
        else None
    )
    _triton_launch_1d(
        kfn,
        grid_x,
        dev,
        ck_key,
        (pre_c, out, flag_ptr, rows, cols, k_tiles, total_tiles),
        {"BLOCK_M": 8, "BLOCK_SF_K": 8, "HAS_BOUNDARY_FLAG": has_flag, "num_warps": 4},
        dev_ready=_dev_ready,
    )
    if not _trusted:
        if has_flag and not _flag_trusted:
            _mark_tensor_mutated(_boundary_flag)
        _record_graph_mutated_tensor(out, fresh=True)
    return out


def quantize_varlen_m_packed_sm90(
    x: Tensor,
    cu_seqlens_m: Tensor,
    *,
    sf_pad_byte: int = 0,
    out: Optional[Tuple[Tensor, Tensor]] = None,
) -> Tuple[Tensor, Tensor]:
    """Zero-sync Triton ``varlen_m`` 1x32 RCEIL MXFP8 quantizer emitting ``(q_e4m3, sf_128x4)``."""
    _require_mxfp8_triton_cuda(x.device, "quantize_varlen_m_packed_sm90")
    _assert_supported_mxfp8_dtype("x", x)
    if out is not None and (not isinstance(out, (tuple, list)) or len(out) != 2):
        raise ValueError("Expected `out` to be a 2-tuple of (q_out, sf_out)")
    _reject_unsupported_ad(
        "quantize_varlen_m_packed_sm90",
        ("x", x),
        ("out[0]", out[0] if out is not None else None),
        ("out[1]", out[1] if out is not None else None),
    )
    x_c = _to_contiguous_resolved(x)
    if x_c.ndim != 2:
        raise ValueError(f"Expected 2D x, got shape {tuple(x_c.shape)}")
    rows, dim = int(x_c.shape[0]), int(x_c.shape[1])
    if dim % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"x last dim ({dim}) must be divisible by {MXFP8_BLOCK_SIZE}")
    cu_i32 = _cu_to_i32(cu_seqlens_m, x_c.device, expected_total_rows=rows)
    num_experts = int(cu_i32.numel()) - 1
    if num_experts <= 0 and rows > 0:
        raise ValueError(f"Cannot quantize {rows} rows with {num_experts} experts")
    total_tiles = _varlen_total_tiles_no_sync(rows, num_experts)
    sf_k = dim // MXFP8_BLOCK_SIZE
    rk = _ceil_div(sf_k, SF_TILE_K)
    sf_shape = (1, total_tiles, rk, 32, 4, 4)

    stage_q = False
    stage_sf = False
    if out is not None:
        q_out = _as_e4m3(out[0])
        sf_out = _as_e8m0(out[1])
        _assert_same_device("x", x_c, "out[0]", q_out)
        _assert_same_device("x", x_c, "out[1]", sf_out)
        _reject_grad_tracked_out("out[0]", out[0])
        _reject_grad_tracked_out("out[1]", out[1])
        if tuple(q_out.shape) != (rows, dim) or tuple(sf_out.shape) != sf_shape:
            raise ValueError(
                f"Expected out shapes ({(rows, dim)}, {sf_shape}), got ({tuple(q_out.shape)}, {tuple(sf_out.shape)})"
            )
        if q_out.is_neg() or sf_out.is_neg():
            raise ValueError("out[0] and out[1] cannot be lazy negative views")
        if _tensor_has_internal_overlap(q_out) or _tensor_has_internal_overlap(sf_out):
            raise ValueError("out[0] and out[1] must not have internal memory overlap")
        if _tensors_overlap_bytes_exact(q_out, sf_out):
            raise ValueError("out[0] and out[1] must not overlap in memory")
        stage_q = (not q_out.is_contiguous()) or _tensors_overlap_bytes(q_out, x, x_c, cu_i32)
        stage_sf = (not sf_out.is_contiguous()) or _tensors_overlap_bytes(sf_out, x, x_c, cu_i32)
        q_u8 = torch.empty((rows, dim), dtype=torch.uint8, device=x_c.device) if stage_q else q_out.view(torch.uint8)
        sf_u8 = torch.empty(sf_shape, dtype=torch.uint8, device=x_c.device) if stage_sf else sf_out.view(torch.uint8)
        sf_u8.fill_(int(sf_pad_byte) & 0xFF)
    else:
        q_u8 = torch.empty((rows, dim), dtype=torch.uint8, device=x_c.device)
        sf_u8 = torch.full(sf_shape, int(sf_pad_byte) & 0xFF, dtype=torch.uint8, device=x_c.device)

    if rows > 0 and dim > 0 and num_experts > 0:
        block_m = 8
        block_sf_k = 8
        k_tiles = _ceil_div(sf_k, block_sf_k)
        total_work = _ceil_div(rows, block_m) * k_tiles
        grid = (min(total_work, _MAX_TRITON_GRID_X),)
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
                k_tiles,
                num_experts,
                _bsearch_steps(num_experts),
                total_work,
                BLOCK_M=block_m,
                BLOCK_SF_K=block_sf_k,
                num_warps=4,
            )

    if out is not None:
        q_out = _as_e4m3(out[0])
        sf_out = _as_e8m0(out[1])
        if stage_q:
            q_out.view(torch.uint8).copy_(q_u8)
            _record_graph_mutated_tensor(q_out)
        elif rows > 0 and dim > 0 and num_experts > 0:
            _mark_tensor_mutated(q_out)
        if stage_sf:
            sf_out.view(torch.uint8).copy_(sf_u8)
            _record_graph_mutated_tensor(sf_out)
        elif rows > 0 and dim > 0 and num_experts > 0:
            _mark_tensor_mutated(sf_out)
        else:
            _record_graph_mutated_tensor(sf_out)
        return q_out, sf_out
    q_res = q_u8.view(torch.float8_e4m3fn)
    sf_res = sf_u8.view(torch.float8_e8m0fnu)
    _record_graph_mutated_tensor(q_res, fresh=True)
    _record_graph_mutated_tensor(sf_res, fresh=True)
    return q_res, sf_res


def quantize_varlen_k_packed_sm90(
    x_rows: Tensor,
    cu_seqlens_k: Tensor,
    *,
    sf_pad_byte: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Zero-sync Triton ``varlen_k`` per-expert col-wise quantizer -> ``(q_mn_k [MN, total_K] stride=(1,MN), sf_128x4)``."""
    _require_mxfp8_triton_cuda(x_rows.device, "quantize_varlen_k_packed_sm90")
    _assert_supported_mxfp8_dtype("x_rows", x_rows)
    _reject_unsupported_ad("quantize_varlen_k_packed_sm90", ("x_rows", x_rows))
    x_c = _to_contiguous_resolved(x_rows)
    if x_c.ndim != 2:
        raise ValueError(f"Expected 2D x_rows, got shape {tuple(x_c.shape)}")
    total_k, mn = int(x_c.shape[0]), int(x_c.shape[1])
    cu_i32 = _cu_to_i32(cu_seqlens_k, x_c.device, expected_total_rows=total_k)
    num_experts = int(cu_i32.numel()) - 1
    if num_experts <= 0 and total_k > 0:
        raise ValueError(f"Cannot quantize {total_k} rows with {num_experts} experts")
    total_tiles = _varlen_total_tiles_no_sync(total_k, num_experts)
    rm = _ceil_div(mn, SF_TILE_M)
    sf_shape = (1, rm, total_tiles, 32, 4, 4)

    q_row_u8 = torch.empty((total_k, mn), dtype=torch.uint8, device=x_c.device)
    sf_u8 = torch.full(sf_shape, int(sf_pad_byte) & 0xFF, dtype=torch.uint8, device=x_c.device)

    if total_k > 0 and mn > 0 and num_experts > 0:
        cu_blks = _compute_varlen_k_cu_blks_i32(cu_i32)
        max_blks = min(total_k, (total_k // MXFP8_BLOCK_SIZE) + num_experts)

        block_n = 64
        n_tiles = _ceil_div(mn, block_n)
        grid = (min(max_blks * n_tiles, _MAX_TRITON_GRID_X),)
        with torch.cuda.device(x_c.device):
            _quant_varlen_k_packed_kernel[grid](
                x_c,
                q_row_u8,
                sf_u8,
                cu_i32,
                cu_blks,
                mn,
                total_tiles,
                n_tiles,
                num_experts,
                _bsearch_steps(num_experts),
                BLOCK_N=block_n,
                num_warps=4,
            )

    q_mn_k = q_row_u8.view(torch.float8_e4m3fn).t()  # (MN, total_K) with exact MN-major stride (1, MN)
    sf_res = sf_u8.view(torch.float8_e8m0fnu)
    _record_graph_mutated_tensor(q_mn_k, fresh=True)
    _record_graph_mutated_tensor(sf_res, fresh=True)
    return q_mn_k, sf_res


def quantize_mxfp8_weight_32x32(w: Tensor, *, sf_pad_byte: int = 0) -> MXFP8Weight32x32:
    """Quantize a 2D or 3D weight tensor to exact B300 2D ``32x32`` tile-constant ``MXFP8Weight32x32``."""
    _assert_supported_mxfp8_dtype("w", w)
    _reject_unsupported_ad("quantize_mxfp8_weight_32x32", ("w", w))
    if w.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(w.shape)}")
    m, k = int(w.shape[-2]), int(w.shape[-1])
    if m % MXFP8_BLOCK_SIZE != 0 or k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"Both matrix dims ({m}, {k}) must be divisible by {MXFP8_BLOCK_SIZE}")
    w_res = _to_contiguous_resolved(w)
    if triton is not None and w_res.is_cuda and _is_supported_mxfp8_cuda(w_res.device):
        is_2d = w_res.ndim == 2
        w3 = w_res.unsqueeze(0) if is_2d else w_res
        e = int(w3.shape[0])
        nm_tiles = m // MXFP8_BLOCK_SIZE
        nk_tiles = k // MXFP8_BLOCK_SIZE
        q_u8 = torch.empty((e, m, k), dtype=torch.uint8, device=w3.device)
        sc_u8 = torch.empty((e, nm_tiles, nk_tiles), dtype=torch.uint8, device=w3.device)
        if e > 0 and m > 0 and k > 0:
            tiles_per_e = nm_tiles * nk_tiles
            total_tiles = e * tiles_per_e
            grid = (min(total_tiles, _MAX_TRITON_GRID_X),)
            with torch.cuda.device(w3.device):
                _quantize_32x32_packed_kernel[grid](
                    w3,
                    q_u8,
                    sc_u8,
                    tiles_per_e,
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
                    total_tiles,
                    num_warps=4,
                )
        qdata = (q_u8.squeeze(0) if is_2d else q_u8).view(torch.float8_e4m3fn)
        tile_scales = (sc_u8.squeeze(0) if is_2d else sc_u8).view(torch.float8_e8m0fnu)
        _record_graph_mutated_tensor(qdata, fresh=True)
        _record_graph_mutated_tensor(tile_scales, fresh=True)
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
    _record_graph_mutated_tensor(qdata, fresh=True)
    _record_graph_mutated_tensor(tile_scales, fresh=True)
    return MXFP8Weight32x32(
        qdata=qdata,
        tile_scales=tile_scales,
        orig_dtype=w.dtype,
        packed_sf_pad_byte=int(sf_pad_byte) & 0xFF,
    )


def fused_tanh_gelu_fwd_bwd_bf16(
    preact: Tensor,
    dpost: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    _trusted: bool = False,
    _dev_ready: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Single-pass coalesced ``(post, dpre)`` from ``(preact, dpost)`` in ``out_dtype`` (default BF16)."""
    if _trusted:
        pre_c = preact
        dp_c = dpost
    else:
        _require_mxfp8_triton_cuda(preact.device, "fused_tanh_gelu_fwd_bwd_bf16")
        _assert_supported_mxfp8_dtype("preact", preact)
        _assert_supported_mxfp8_dtype("dpost", dpost)
        _reject_unsupported_ad("fused_tanh_gelu_fwd_bwd_bf16", ("preact", preact), ("dpost", dpost))
        if out_dtype not in _SUPPORTED_GEMM_OUT_DTYPES:
            raise ValueError(
                f"Unsupported out_dtype {out_dtype}; expected one of {_SUPPORTED_GEMM_OUT_DTYPES}"
            )
        pre_c = _to_contiguous_resolved(preact)
        dp_c = _to_contiguous_resolved(dpost)
        _assert_same_device("preact", pre_c, "dpost", dp_c)
        if pre_c.shape != dp_c.shape:
            raise ValueError(f"Shape mismatch: preact={tuple(pre_c.shape)} vs dpost={tuple(dp_c.shape)}")
    dev = pre_c.device
    post = torch.empty(pre_c.shape, dtype=out_dtype, device=dev)
    dpre = torch.empty(pre_c.shape, dtype=out_dtype, device=dev)
    n = int(pre_c.numel())
    if n > 0:
        total_blocks = (n + 4095) >> 12
        grid_x = total_blocks if total_blocks < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
        kfn = _tanh_gelu_fwd_bwd_bf16_kernel
        ck_key = (
            (id(kfn), dev.index, pre_c.dtype, dp_c.dtype, out_dtype)
            if (
                _CAN_TRITON_FAST_LAUNCH
                and not _is_torch_compiling()
                and ((pre_c.data_ptr() | dp_c.data_ptr() | post.data_ptr() | dpre.data_ptr()) & 15) == 0
                and n >= 16
                and (n & 15) == 0
            )
            else None
        )
        _triton_launch_1d(
            kfn,
            grid_x,
            dev,
            ck_key,
            (pre_c, dp_c, post, dpre, n, total_blocks),
            {"BLOCK": 4096, "num_warps": 8},
            dev_ready=_dev_ready,
        )
        if not _trusted:
            _record_graph_mutated_tensor(post, fresh=True)
            _record_graph_mutated_tensor(dpre, fresh=True)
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
    Non-BF16 outputs (FP32 / FP16) accumulate in FP32 and round once to the destination dtype.
    """
    _assert_same_device("a_bf16", a_bf16, "b_bf16", b_bf16)
    _assert_supported_mxfp8_dtype("a_bf16", a_bf16)
    _assert_supported_mxfp8_dtype("b_bf16", b_bf16)
    _require_aligned_tensor("a_bf16", a_bf16)
    _require_aligned_tensor("b_bf16", b_bf16)
    _reject_unsupported_ad("_sm90_bf16_grouped_varlen_m", ("a_bf16", a_bf16), ("b_bf16", b_bf16), ("out", out))
    if a_bf16.ndim != 2 or b_bf16.ndim != 3:
        raise ValueError(f"Expected 2D a_bf16 and 3D b_bf16, got {tuple(a_bf16.shape)} and {tuple(b_bf16.shape)}")
    total_m = int(a_bf16.shape[0])
    k_dim = int(a_bf16.shape[1])
    b_k = int(b_bf16.shape[2] if b_is_nk else b_bf16.shape[1])
    if b_k != k_dim:
        raise ValueError(
            f"varlen_m K mismatch: a_bf16.shape[1]={k_dim} vs b_bf16 K={b_k} (b_is_nk={b_is_nk})"
        )
    n = int(b_bf16.shape[1] if b_is_nk else b_bf16.shape[2])
    dev = a_bf16.device
    cu_i32 = _cu_to_i32(cu_seqlens_m, dev, expected_total_rows=total_m)
    num_experts = int(cu_i32.numel()) - 1
    if int(b_bf16.shape[0]) != num_experts:
        raise ValueError(f"Expected b_bf16.shape[0] == {num_experts}, got {int(b_bf16.shape[0])}")
    eff_dtype = _validate_gemm_out(out, (total_m, n), dev, out_dtype)

    if total_m == 0:
        return out if out is not None else torch.empty((0, n), dtype=eff_dtype, device=dev)
    if k_dim == 0 or n == 0 or num_experts == 0:
        res_z = out if out is not None else torch.zeros((total_m, n), dtype=eff_dtype, device=dev)
        if out is not None and total_m > 0 and n > 0:
            _zero_tensor_logical(res_z)
            _record_graph_mutated_tensor(out)
        elif out is None and res_z.numel() > 0:
            _record_graph_mutated_tensor(res_z, fresh=True)
        return res_z

    out_direct = (
        out is not None
        and out.is_contiguous()
        and not out.is_neg()
        and not _tensors_overlap_bytes(out, a_bf16, b_bf16, cu_i32)
    )

    if num_experts == 1:
        rhs = b_bf16[0].t() if b_is_nk else b_bf16[0]
        if eff_dtype == torch.bfloat16 and a_bf16.dtype == torch.bfloat16 and rhs.dtype == torch.bfloat16:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                if out_direct:
                    assert out is not None
                    torch.mm(a_bf16, rhs, out=out)
                    _record_graph_mutated_tensor(out)
                    return out
                y = torch.mm(a_bf16, rhs)
            if out is not None:
                out.copy_(y)
                _record_graph_mutated_tensor(out)
                return out
            _record_graph_mutated_tensor(y, fresh=True)
            return y
        y_f32 = _mm_f32_exact(a_bf16, rhs)
        if out is not None:
            out.copy_(y_f32 if out.dtype == torch.float32 else y_f32.to(out.dtype))
            _record_graph_mutated_tensor(out)
            return out
        res_e1 = y_f32 if out_dtype == torch.float32 else y_f32.to(out_dtype)
        _record_graph_mutated_tensor(res_e1, fresh=True)
        return res_e1

    # E > 1 grouped GEMM: ensure contiguous non-negative operands before quack/grouped_mm/Triton dispatch.
    a_c = _to_contiguous_resolved(a_bf16)
    b_c = _to_contiguous_resolved(b_bf16)
    rhs_3d = b_c.transpose(1, 2) if b_is_nk else b_c
    sel = sm90_mxfp8_grouped_backend()
    quack_ok = _can_use_quack_sm90_bf16(dev)
    out_el = 4 if eff_dtype == torch.float32 else 2
    ops_16b_ok = _is_16b_pitched_aligned(a_c) and _is_16b_pitched_aligned(rhs_3d) and (((n * out_el) & 15) == 0)
    out_quack_direct = out_direct and out is not None and _is_16b_pitched_aligned(out)

    if eff_dtype == torch.bfloat16:
        use_quack = (
            quack_ok
            and ops_16b_ok
            and (sel == "quack" or (sel == "auto" and n > 256))
            and a_c.dtype == torch.bfloat16
            and rhs_3d.dtype == torch.bfloat16
        )
        if use_quack:
            import quack.gemm_interface as gi

            with _maybe_cuda_device(dev):
                if out_quack_direct:
                    assert out is not None
                    gi.gemm(a_c, rhs_3d, out=out, cu_seqlens_m=cu_i32, tuned=False)
                    _mark_tensor_mutated(out)
                    return out
                y_bf16 = torch.empty((total_m, n), dtype=torch.bfloat16, device=dev)
                gi.gemm(a_c, rhs_3d, out=y_bf16, cu_seqlens_m=cu_i32, tuned=False)
            if out is not None:
                out.copy_(y_bf16)
                _record_graph_mutated_tensor(out)
                return out
            _record_graph_mutated_tensor(y_bf16, fresh=True)
            return y_bf16

        grouped_mm_fn = (
            (getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None))
            if _can_use_torch_grouped_mm_bf16(dev)
            else None
        )
        if grouped_mm_fn is not None and ops_16b_ok and a_c.dtype == torch.bfloat16 and rhs_3d.dtype == torch.bfloat16:
            with _maybe_cuda_device(dev), torch.amp.autocast(device_type=dev.type, enabled=False):
                offs = cu_i32[1:].contiguous()
                y_bf16 = grouped_mm_fn(a_c, rhs_3d, offs=offs)
        elif _is_cuda_stream_capturing(dev):
            y_bf16 = out if out_direct else torch.empty((total_m, n), dtype=torch.bfloat16, device=dev)
            assert y_bf16 is not None
            _run_block_scaled_fallback_varlen_m(
                y_bf16,
                a=a_c,
                a_aux=None,
                b=b_c,
                b_sf=None,
                cu_i32=cu_i32,
                flag_a=cu_i32,
                flag_b=cu_i32,
                total_m=total_m,
                n_out=n,
                k_dim=k_dim,
                num_experts=num_experts,
                a_kind=5,
                b_kind=4,
                b_is_nk=b_is_nk,
                force_run=True,
                _mark_out=out_direct,
            )
            if out is not None and not out_direct:
                out.copy_(y_bf16)
                _record_graph_mutated_tensor(out)
                return out
            if out is None:
                _record_graph_mutated_tensor(y_bf16, fresh=True)
            return y_bf16
        else:
            cu_list = cu_i32.cpu().tolist()
            y_bf16 = torch.empty((total_m, n), dtype=torch.bfloat16, device=dev)
            both_bf16 = a_c.dtype == torch.bfloat16 and rhs_3d.dtype == torch.bfloat16
            with torch.cuda.device(dev), torch.amp.autocast(device_type=dev.type, enabled=False):
                for idx in range(num_experts):
                    s0, s1 = cu_list[idx], cu_list[idx + 1]
                    if s1 > s0:
                        if both_bf16:
                            torch.mm(a_c[s0:s1], rhs_3d[idx], out=y_bf16[s0:s1])
                        else:
                            y_bf16[s0:s1].copy_(_mm_f32_exact(a_c[s0:s1], rhs_3d[idx]).to(torch.bfloat16))
        if out is not None:
            out.copy_(y_bf16)
            _record_graph_mutated_tensor(out)
            return out
        _record_graph_mutated_tensor(y_bf16, fresh=True)
        return y_bf16

    # Non-BF16 output (FP32 / FP16): emit directly from FP32 accumulator (single round to eff_dtype).
    use_quack_hp = quack_ok and ops_16b_ok and sel != "torch" and a_c.dtype == torch.bfloat16 and rhs_3d.dtype == torch.bfloat16
    if use_quack_hp:
        import quack.gemm_interface as gi

        with _maybe_cuda_device(dev):
            if out_quack_direct and out is not None and out.dtype in (torch.float32, torch.float16):
                gi.gemm(a_c, rhs_3d, out=out, cu_seqlens_m=cu_i32, tuned=False)
                _mark_tensor_mutated(out)
                return out
            tmp_dtype = torch.float16 if eff_dtype == torch.float16 else torch.float32
            y_hp = torch.empty((total_m, n), dtype=tmp_dtype, device=dev)
            gi.gemm(a_c, rhs_3d, out=y_hp, cu_seqlens_m=cu_i32, tuned=False)
        if out is not None:
            out.copy_(y_hp if out.dtype == y_hp.dtype else y_hp.to(out.dtype))
            _record_graph_mutated_tensor(out)
            return out
        res_hp_q = y_hp if out_dtype == y_hp.dtype else y_hp.to(out_dtype)
        _record_graph_mutated_tensor(res_hp_q, fresh=True)
        return res_hp_q

    if _is_cuda_stream_capturing(dev):
        res_hp = out if out_direct else torch.empty((total_m, n), dtype=eff_dtype, device=dev)
        assert res_hp is not None
        _run_block_scaled_fallback_varlen_m(
            res_hp,
            a=a_c,
            a_aux=None,
            b=b_c,
            b_sf=None,
            cu_i32=cu_i32,
            flag_a=cu_i32,
            flag_b=cu_i32,
            total_m=total_m,
            n_out=n,
            k_dim=k_dim,
            num_experts=num_experts,
            a_kind=5,
            b_kind=4,
            b_is_nk=b_is_nk,
            force_run=True,
            _mark_out=out_direct,
        )
        if out is not None and not out_direct:
            out.copy_(res_hp)
            _record_graph_mutated_tensor(out)
            return out
        if out is None:
            _record_graph_mutated_tensor(res_hp, fresh=True)
        return res_hp

    cu_list = cu_i32.cpu().tolist()
    y_f32 = torch.empty((total_m, n), dtype=torch.float32, device=dev)
    with torch.cuda.device(dev):
        for idx in range(num_experts):
            s0, s1 = cu_list[idx], cu_list[idx + 1]
            if s1 > s0:
                _mm_f32_exact(a_c[s0:s1], rhs_3d[idx], out=y_f32[s0:s1])
    if out is not None:
        out.copy_(y_f32 if out.dtype == torch.float32 else y_f32.to(out.dtype))
        return out
    return y_f32 if out_dtype == torch.float32 else y_f32.to(out_dtype)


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
    ``out[e]`` untouched (including ``-0.0`` signbit) when ``add_to_output=True``.
    All additive and non-BF16 paths accumulate in FP32 (or exact Kulisch under capture) and round
    once to the destination dtype.
    """
    _assert_same_device("a_row_bf16", a_row_bf16, "b_row_bf16", b_row_bf16)
    _assert_supported_mxfp8_dtype("a_row_bf16", a_row_bf16)
    _assert_supported_mxfp8_dtype("b_row_bf16", b_row_bf16)
    _require_aligned_tensor("a_row_bf16", a_row_bf16)
    _require_aligned_tensor("b_row_bf16", b_row_bf16)
    _reject_unsupported_ad(
        "_sm90_bf16_grouped_varlen_k",
        ("a_row_bf16", a_row_bf16),
        ("b_row_bf16", b_row_bf16),
        ("out", out),
    )
    if a_row_bf16.ndim != 2 or b_row_bf16.ndim != 2:
        raise ValueError(
            f"Expected 2D a_row_bf16 and b_row_bf16, got {tuple(a_row_bf16.shape)} and {tuple(b_row_bf16.shape)}"
        )
    total_k, m_out = int(a_row_bf16.shape[0]), int(a_row_bf16.shape[1])
    if int(b_row_bf16.shape[0]) != total_k:
        raise ValueError(f"varlen_k K mismatch: {total_k} vs {int(b_row_bf16.shape[0])}")
    n_out = int(b_row_bf16.shape[1])
    dev = a_row_bf16.device
    cu_i32 = _cu_to_i32(cu_seqlens_k, dev, expected_total_rows=total_k)
    num_experts = int(cu_i32.numel()) - 1
    eff_dtype = _validate_gemm_out(
        out, (num_experts, m_out, n_out), dev, out_dtype, require_out=add_to_output
    )

    if total_k == 0 or num_experts == 0 or m_out == 0 or n_out == 0:
        if add_to_output:
            assert out is not None
            return out
        res = out if out is not None else torch.zeros((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        if out is not None and res.numel() > 0:
            _zero_tensor_logical(res)
            _record_graph_mutated_tensor(out)
        elif out is None and res.numel() > 0:
            _record_graph_mutated_tensor(res, fresh=True)
        return res

    out_direct = (
        out is not None
        and out.is_contiguous()
        and not out.is_neg()
        and not _tensors_overlap_bytes(out, a_row_bf16, b_row_bf16, cu_i32)
    )

    if num_experts == 1:
        a_t = a_row_bf16.t()  # (M, K)
        if add_to_output:
            assert out is not None
            contrib_f32 = _mm_f32_exact(a_t, b_row_bf16)
            if out.dtype == torch.float32:
                out[0].copy_(out[0] + contrib_f32)
            else:
                out[0].copy_(_add_seed_single_round(out[0], contrib_f32))
            _record_graph_mutated_tensor(out)
            return out
        if eff_dtype == torch.bfloat16 and a_t.dtype == torch.bfloat16 and b_row_bf16.dtype == torch.bfloat16:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                if out_direct:
                    assert out is not None
                    torch.mm(a_t, b_row_bf16, out=out[0])
                    _record_graph_mutated_tensor(out)
                    return out
                res = torch.empty((1, m_out, n_out), dtype=torch.bfloat16, device=dev)
                torch.mm(a_t, b_row_bf16, out=res[0])
            if out is not None:
                out.copy_(res)
                _record_graph_mutated_tensor(out)
                return out
            _record_graph_mutated_tensor(res, fresh=True)
            return res
        y_f32 = _mm_f32_exact(a_t, b_row_bf16).unsqueeze(0)
        if out is not None:
            out.copy_(y_f32 if out.dtype == torch.float32 else y_f32.to(out.dtype))
            _record_graph_mutated_tensor(out)
            return out
        res_e1 = y_f32 if out_dtype == torch.float32 else y_f32.to(out_dtype)
        _record_graph_mutated_tensor(res_e1, fresh=True)
        return res_e1

    # E > 1 varlen_k: resolve contiguous non-negative operands before quack/grouped_mm/Triton dispatch.
    a_c = _to_contiguous_resolved(a_row_bf16)
    b_c = _to_contiguous_resolved(b_row_bf16)
    a_t = a_c.t()  # (M, total_K) stride (1, M)
    sel = sm90_mxfp8_grouped_backend()
    out_el = 4 if eff_dtype == torch.float32 else 2
    ops_16b_ok = _is_16b_pitched_aligned(a_t) and _is_16b_pitched_aligned(b_c) and (((n_out * out_el) & 15) == 0)
    out_quack_direct = out_direct and out is not None and _is_16b_pitched_aligned(out)
    use_quack = (
        _can_use_quack_sm90_bf16(dev)
        and ops_16b_ok
        and sel != "torch"
        and a_c.dtype == torch.bfloat16
        and b_c.dtype == torch.bfloat16
    )

    if use_quack:
        import quack.gemm_interface as gi

        with _maybe_cuda_device(dev):
            a_safe = _ensure_quack_varlen_k_min_mapped_bytes(a_c)
            b_safe = _ensure_quack_varlen_k_min_mapped_bytes(b_c)
            a_t_q = a_safe.t()
            if add_to_output:
                assert out is not None
                if out.dtype == torch.float32:
                    if out_quack_direct:
                        gi.gemm_add_inplace(a_t_q, b_safe, out, alpha=1.0, beta=1.0, cu_seqlens_k=cu_i32, tuned=False)
                        _mark_tensor_mutated(out)
                        return out
                    work = _alloc_staged_additive_work(out, torch.float32)
                    gi.gemm_add_inplace(a_t_q, b_safe, work, alpha=1.0, beta=1.0, cu_seqlens_k=cu_i32, tuned=False)
                    out.copy_(work)
                    _record_graph_mutated_tensor(out)
                    return out
                # BF16/FP16 add_to_output: compute FP32 contribution and add via FP64 TwoSum+RTO (single round, -0.0 safe).
                tmp_f32 = torch.empty((num_experts, m_out, n_out), dtype=torch.float32, device=dev)
                _zero_empty_groups_sm90(tmp_f32, cu_i32, _trusted_fresh=True)
                gi.gemm(a_t_q, b_safe, out=tmp_f32, cu_seqlens_k=cu_i32, tuned=False)
                nonempty = (cu_i32[1:] > cu_i32[:-1]).view(-1, 1, 1)
                out.copy_(torch.where(nonempty, _add_seed_single_round(out, tmp_f32), out))
                _record_graph_mutated_tensor(out)
                return out

            if out_quack_direct and out is not None and out.dtype in _SUPPORTED_GEMM_OUT_DTYPES:
                _zero_empty_groups_sm90(out, cu_i32)
                gi.gemm(a_t_q, b_safe, out=out, cu_seqlens_k=cu_i32, tuned=False)
                _mark_tensor_mutated(out)
                return out
            res_q = torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
            _zero_empty_groups_sm90(res_q, cu_i32, _trusted_fresh=True)
            gi.gemm(a_t_q, b_safe, out=res_q, cu_seqlens_k=cu_i32, tuned=False)
        if out is not None:
            out.copy_(res_q)
            _record_graph_mutated_tensor(out)
            return out
        _record_graph_mutated_tensor(res_q, fresh=True)
        return res_q

    # Non-quack paths:
    # 1. Non-additive BF16: fast F.grouped_mm when available on SM90+.
    if eff_dtype == torch.bfloat16 and not add_to_output:
        grouped_mm_fn = (
            (getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None))
            if _can_use_torch_grouped_mm_bf16(dev)
            else None
        )
        if grouped_mm_fn is not None and ops_16b_ok and a_t.dtype == torch.bfloat16 and b_c.dtype == torch.bfloat16:
            with _maybe_cuda_device(dev), torch.amp.autocast(device_type=dev.type, enabled=False):
                offs = cu_i32[1:].contiguous()
                res_bf16 = grouped_mm_fn(a_t, b_c, offs=offs)
            if out is not None:
                out.copy_(res_bf16)
                _record_graph_mutated_tensor(out)
                return out
            _record_graph_mutated_tensor(res_bf16, fresh=True)
            return res_bf16

    # 2. Capture fallback (for BF16 add_to_output, non-BF16, or SM < 9.0): exact Kulisch single-round!
    if _is_cuda_stream_capturing(dev):
        if add_to_output:
            assert out is not None
            work = out if out_direct else _alloc_staged_additive_work(out, out.dtype)
            _run_block_scaled_fallback_varlen_k(
                work,
                a=a_c,
                a_aux=None,
                b=b_c,
                b_aux=None,
                cu_i32=cu_i32,
                flag_a=cu_i32,
                flag_b=cu_i32,
                total_k=total_k,
                m_out=m_out,
                n_out=n_out,
                num_experts=num_experts,
                a_kind=3,
                b_kind=3,
                add_to_output=True,
                force_run=True,
            )
            if not out_direct:
                out.copy_(work)
                _record_graph_mutated_tensor(out)
            return out
        res_cap = out if out_direct else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        assert res_cap is not None
        _run_block_scaled_fallback_varlen_k(
            res_cap,
            a=a_c,
            a_aux=None,
            b=b_c,
            b_aux=None,
            cu_i32=cu_i32,
            flag_a=cu_i32,
            flag_b=cu_i32,
            total_k=total_k,
            m_out=m_out,
            n_out=n_out,
            num_experts=num_experts,
            a_kind=3,
            b_kind=3,
            add_to_output=False,
            force_run=True,
            _mark_out=out_direct,
        )
        if out is not None and not out_direct:
            out.copy_(res_cap)
            _record_graph_mutated_tensor(out)
            return out
        if out is None:
            _record_graph_mutated_tensor(res_cap, fresh=True)
        return res_cap

    # 3. Eager per-expert fallback (single-round FP64 TwoSum+RTO seed addition; empty experts untouched on add_to_output).
    cu_list = cu_i32.cpu().tolist()
    if add_to_output:
        assert out is not None
        work = out if out_direct else _alloc_staged_additive_work(out, out.dtype)
        with torch.cuda.device(dev):
            for idx in range(num_experts):
                s0, s1 = cu_list[idx], cu_list[idx + 1]
                if s1 > s0:
                    contrib_f32 = _mm_f32_exact(a_c[s0:s1].t(), b_c[s0:s1])
                    if work.dtype == torch.float32:
                        work[idx].copy_(work[idx] + contrib_f32)
                    else:
                        work[idx].copy_(_add_seed_single_round(work[idx], contrib_f32))
        if not out_direct:
            out.copy_(work)
        return out

    if eff_dtype == torch.bfloat16 and a_c.dtype == torch.bfloat16 and b_c.dtype == torch.bfloat16:
        res_bf16 = torch.zeros((num_experts, m_out, n_out), dtype=torch.bfloat16, device=dev)
        with torch.cuda.device(dev), torch.amp.autocast(device_type=dev.type, enabled=False):
            for idx in range(num_experts):
                s0, s1 = cu_list[idx], cu_list[idx + 1]
                if s1 > s0:
                    torch.mm(a_c[s0:s1].t(), b_c[s0:s1], out=res_bf16[idx])
        if out is not None:
            out.copy_(res_bf16)
            return out
        return res_bf16

    res_f32 = torch.zeros((num_experts, m_out, n_out), dtype=torch.float32, device=dev)
    with torch.cuda.device(dev):
        for idx in range(num_experts):
            s0, s1 = cu_list[idx], cu_list[idx + 1]
            if s1 > s0:
                _mm_f32_exact(a_c[s0:s1].t(), b_c[s0:s1], out=res_f32[idx])
    if out is not None:
        out.copy_(res_f32 if out.dtype == torch.float32 else res_f32.to(out.dtype))
        return out
    return res_f32 if out_dtype == torch.float32 else res_f32.to(out_dtype)


def zero_empty_groups_triton(out: Tensor, cu_seqlens: Tensor) -> bool:
    """Zero only empty group slices ``out[e]`` where ``cu_seqlens[e + 1] <= cu_seqlens[e]`` without host sync."""
    if out.ndim < 1:
        raise ValueError(f"Expected out.ndim >= 1, got {out.ndim}")
    _require_aligned_tensor("out", out)
    _reject_grad_tracked_out("out", out)
    if _tensor_has_internal_overlap(out):
        raise ValueError("Output tensor `out` has internal memory overlap and cannot be safely zeroed")
    if cu_seqlens.ndim != 1:
        raise ValueError(f"Expected 1D cu_seqlens, got shape {tuple(cu_seqlens.shape)}")
    if cu_seqlens.is_floating_point() or cu_seqlens.is_complex() or cu_seqlens.dtype == torch.bool:
        raise ValueError(f"cu_seqlens must have integer dtype, got {cu_seqlens.dtype}")
    _require_aligned_tensor("cu_seqlens", cu_seqlens)
    num_groups = int(out.shape[0])
    if int(cu_seqlens.numel()) != num_groups + 1:
        raise ValueError(
            f"Expected cu_seqlens.numel() == out.shape[0] + 1 ({num_groups + 1}), got {int(cu_seqlens.numel())}"
        )
    _assert_same_device("out", out, "cu_seqlens", cu_seqlens)
    if num_groups <= 0:
        return True
    if triton is None or not (out.is_cuda and cu_seqlens.is_cuda and out.is_contiguous() and not out.is_neg()):
        return False
    cu_c = _to_contiguous_resolved(cu_seqlens)
    if _tensors_overlap_bytes(out, cu_c):
        # Snapshot routing offsets before empty-group writes can mutate overlapping memory!
        cu_c = cu_c.clone()
    slice_numel = int(out.numel() // num_groups)
    if slice_numel > 0:
        grid = (min(num_groups, _MAX_TRITON_GRID_X),)
        with torch.cuda.device(out.device):
            _zero_empty_groups_kernel[grid](out, cu_c, num_groups, slice_numel, BLOCK=4096, num_warps=8)
        _mark_tensor_mutated(out)
    return True


def _zero_empty_groups_sm90(buf: Tensor, cu_i32: Tensor, *, _trusted_fresh: bool = False) -> None:
    """Zero only empty expert slices ``buf[e]`` where ``cu[e+1] <= cu[e]`` without host sync."""
    if _trusted_fresh and triton is not None and buf.is_cuda and cu_i32.is_cuda:
        num_groups = int(buf.shape[0])
        if num_groups <= 0:
            return
        slice_numel = int(buf.numel() // num_groups)
        if slice_numel > 0:
            dev = buf.device
            grid_x = num_groups if num_groups < _MAX_TRITON_GRID_X else _MAX_TRITON_GRID_X
            kfn = _zero_empty_groups_kernel
            ck_key = (id(kfn), dev.index, buf.dtype, cu_i32.dtype)
            _triton_launch_1d(
                kfn,
                grid_x,
                dev,
                ck_key,
                (buf, cu_i32, num_groups, slice_numel),
                {"BLOCK": 4096, "num_warps": 8},
            )
        return
    if not zero_empty_groups_triton(buf, cu_i32):
        buf.zero_()
        _record_graph_mutated_tensor(buf)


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
    a_q_fp8 = _as_e4m3(a_q)
    a_sf_e8 = _as_e8m0(a_sf)
    _assert_same_device("a_q", a_q_fp8, "a_sf", a_sf_e8)
    if a_q_fp8.ndim != 2:
        raise ValueError(f"Expected 2D a_q, got shape {tuple(a_q_fp8.shape)}")
    total_m, k = int(a_q_fp8.shape[0]), int(a_q_fp8.shape[1])
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"a_q.shape[1] ({k}) must be divisible by {MXFP8_BLOCK_SIZE}")
    dev = a_q_fp8.device
    a_sf_6d, a_sf_tiles, cu_i32 = _validate_varlen_m_sf(a_sf_e8, total_m, k, cu_seqlens_m, dev)
    num_experts = int(cu_i32.numel()) - 1

    is_weight_container = hasattr(w, "qdata") and hasattr(w, "tile_scales")
    if not is_weight_container and not isinstance(w, Tensor):
        raise TypeError(
            f"Expected Tensor or MXFP8Weight32x32 weight container for w, got {type(w).__name__}"
        )
    if is_weight_container:
        if not isinstance(w.qdata, Tensor):
            raise TypeError(f"Expected Tensor for w.qdata, got {type(w.qdata).__name__}")
        w_shape = tuple(w.qdata.shape)
        if hasattr(w, "shape") and tuple(w.shape) != w_shape:
            raise ValueError(f"Weight container shape {tuple(w.shape)} does not match w.qdata shape {w_shape}")
    else:
        w_shape = tuple(w.shape)
    if len(w_shape) != 3 or int(w_shape[0]) != num_experts or int(w_shape[2]) != k:
        raise ValueError(f"Expected 3D w of shape ({num_experts}, N, {k}), got {w_shape}")
    n = int(w_shape[1])
    eff_dtype = _validate_gemm_out(out, (total_m, n), dev, out_dtype)
    _reject_unsupported_ad(
        "sm90_mxfp8_grouped_gemm_fwd",
        ("a_q", a_q_fp8),
        ("a_sf", a_sf_e8),
        ("w", w if isinstance(w, Tensor) else None),
        ("w_q", w_q),
        ("w_sf", w_sf),
        ("out", out),
    )

    if (w_q is None) != (w_sf is None):
        raise ValueError("w_q and w_sf must be provided together (got only one)")
    w_q_fp8: Optional[Tensor] = None
    w_sf_e8: Optional[Tensor] = None
    w_storage_refs: list[Optional[Tensor]] = []
    if w_q is not None and w_sf is not None:
        if is_weight_container:
            w_storage_refs.extend(_validate_weight_container(w, (num_experts, n, k), dev, quant_dim=-1))
        if isinstance(w, Tensor):
            _assert_same_device("a_q", a_q_fp8, "w", w)
            _require_aligned_tensor("w", w)
            w_storage_refs.append(w)
        w_q_fp8 = _as_e4m3(w_q)
        w_sf_e8 = _as_e8m0(w_sf)
        _assert_same_device("a_q", a_q_fp8, "w_q", w_q_fp8)
        _assert_same_device("a_q", a_q_fp8, "w_sf", w_sf_e8)
        if tuple(w_q_fp8.shape) != (num_experts, n, k):
            raise ValueError(
                f"Expected w_q shape {(num_experts, n, k)} matching w, got {tuple(w_q_fp8.shape)}"
            )
        sf_k_w = k // MXFP8_BLOCK_SIZE
        if w_sf_e8.ndim in (2, 3):
            if w_sf_e8.ndim != 3 or tuple(w_sf_e8.shape) != (num_experts, n, sf_k_w):
                raise ValueError(
                    f"Expected unpacked w_sf shape {(num_experts, n, sf_k_w)}, got {tuple(w_sf_e8.shape)}"
                )
        elif w_sf_e8.ndim in (5, 6):
            wsf_chk = w_sf_e8.unsqueeze(0) if w_sf_e8.ndim == 5 else w_sf_e8
            if tuple(wsf_chk.shape[3:]) != (32, 4, 4):
                raise ValueError(
                    f"Expected packed w_sf atom shape (..., 32, 4, 4), got {tuple(w_sf_e8.shape)}"
                )
            exp_sf_shape = (num_experts, _ceil_div(n, SF_TILE_M), _ceil_div(sf_k_w, SF_TILE_K), 32, 4, 4)
            if tuple(wsf_chk.shape) != exp_sf_shape:
                raise ValueError(
                    f"Expected packed w_sf shape {exp_sf_shape}, got {tuple(w_sf_e8.shape)}"
                )
        else:
            raise ValueError(f"Expected 3D unpacked or 5D/6D packed w_sf, got shape {tuple(w_sf_e8.shape)}")
        w_storage_refs.extend([w_q_fp8, w_sf_e8])
    elif is_weight_container:
        w_storage_refs.extend(_validate_weight_container(w, (num_experts, n, k), dev, quant_dim=-1))
        if isinstance(w, Tensor):
            _assert_same_device("a_q", a_q_fp8, "w", w)
            _require_aligned_tensor("w", w)
            w_storage_refs.append(w)
    else:
        _assert_same_device("a_q", a_q_fp8, "w", w)
        _assert_supported_mxfp8_dtype("w", w)
        _require_aligned_tensor("w", w)
        w_storage_refs.append(w)

    if w_storage_refs:
        _reject_unsupported_ad(
            "sm90_mxfp8_grouped_gemm_fwd",
            *((f"w_ref[{i}]", ref) for i, ref in enumerate(w_storage_refs)),
        )

    res = out if out is not None else torch.empty((total_m, n), dtype=eff_dtype, device=dev)
    if total_m == 0:
        return res
    if k == 0 or n == 0 or num_experts == 0:
        _zero_tensor_logical(res)
        if res.numel() > 0:
            _record_graph_mutated_tensor(res, fresh=(out is None))
        return res

    need_work = (
        out is not None
        and (
            (not res.is_contiguous())
            or bool(res.is_neg())
            or _tensors_overlap_bytes(res, a_q_fp8, a_sf_e8, cu_i32, *w_storage_refs)
        )
    )
    res_c = torch.empty((total_m, n), dtype=eff_dtype, device=dev) if need_work else res

    # Optional native SM90 wgmma K=32 hook (atomic (hook, predicate) resolution; defaults strictly to Hopper SM90)
    if sm90_mxfp8_gemm_backend() == "wgmma":
        hook, cap_pred = _resolve_wgmma_entry("fwd")
        if hook is not None and _can_use_sm90_wgmma(dev, hook=hook, pred=cap_pred):
            out_allowed_grad = bool(out is not None and out.requires_grad and not torch.is_grad_enabled())
            # P0 #19: Pass a dedicated scratch buffer when out is None or need_work=True so a hook that
            # rebinds out.set_(p.untyped_storage(), ...) and returns None can NEVER redirect fallback writes into p!
            hook_out = torch.empty((total_m, n), dtype=eff_dtype, device=dev) if (out is None or need_work) else res_c
            orig_fresh_storage = hook_out.untyped_storage() if (out is None and hook_out.numel() > 0) else None
            with torch.cuda.device(dev), torch.no_grad():
                ret = hook(
                    a_q_fp8,
                    a_sf_e8,
                    w,
                    cu_i32,
                    w_q=w_q_fp8,
                    w_sf=w_sf_e8,
                    out_dtype=eff_dtype,
                    out=hook_out,
                    sf_pad_byte=sf_pad_byte,
                )
            if ret is not None:
                return _finalize_wgmma_hook_return(
                    ret,
                    out,
                    (total_m, n),
                    dev,
                    eff_dtype,
                    wrapper_fresh_storage=orig_fresh_storage,
                    out_allowed_grad=out_allowed_grad,
                )
            if out is not None and not need_work:
                # Re-verify caller-supplied out in case a declining hook rebound or invalidated it.
                _validate_gemm_out(out, (total_m, n), dev, out_dtype)
                if (
                    (not res.is_contiguous())
                    or bool(res.is_neg())
                    or _tensors_overlap_bytes(res, a_q_fp8, a_sf_e8, cu_i32, *w_storage_refs)
                ):
                    need_work = True
                    res_c = torch.empty((total_m, n), dtype=eff_dtype, device=dev)

    flags = _alloc_boundary_flag(dev, 2)
    flag_a, flag_w = flags[0:1], flags[1:2]

    with _suppress_internal_capture_recording():
        with _trust_validated_cu(cu_i32, total_m, max_sf_tiles=a_sf_tiles):
            a_bf16 = dequant_varlen_m_bf16(
                a_q_fp8, a_sf_e8, cu_i32, out_dtype=torch.bfloat16, _boundary_flag=flag_a, _flag_trusted=True
            )

        sf_k = k // MXFP8_BLOCK_SIZE
        rk_a = _ceil_div(sf_k, SF_TILE_K)
        a_q_c, neg_a_q = _prep_e4m3_for_dequant(a_q_fp8)
        a_sf_u8 = (a_sf_6d if a_sf_6d.is_contiguous() else a_sf_6d.contiguous()).view(torch.uint8)

        b_kind = 3
        b_src: Tensor
        b_sf_src: Optional[Tensor] = None
        neg_b_q = False
        rn_b = 0
        rk_b = 0

        if w_q_fp8 is not None and w_sf_e8 is not None:
            w_bf16 = dequant_dense_3d_bf16(
                w_q_fp8, w_sf_e8, quant_dim=-1, out_dtype=torch.bfloat16, _boundary_flag=flag_w, _flag_trusted=True
            )
            b_kind = 1
            b_src, neg_b_q = _prep_e4m3_for_dequant(w_q_fp8)
            wsf_e8 = w_sf_e8
            if wsf_e8.ndim in (2, 3):
                wsf_e8 = pack_sf_128x4(wsf_e8)
            wsf_6d = wsf_e8.unsqueeze(0) if wsf_e8.ndim == 5 else wsf_e8
            b_sf_src = (wsf_6d if wsf_6d.is_contiguous() else wsf_6d.contiguous()).view(torch.uint8)
            rn_b = _ceil_div(n, SF_TILE_M)
            rk_b = rk_a
        elif is_weight_container:
            if w.tile_scales is not None:
                w_bf16 = dequant_weight_32x32_bf16(
                    w.qdata, w.tile_scales, out_dtype=torch.bfloat16, _boundary_flag=flag_w, _flag_trusted=True
                )
                b_kind = 0
                b_src, neg_b_q = _prep_e4m3_for_dequant(w.qdata)
                b_sf_src = _as_e8m0(w.tile_scales).contiguous().view(torch.uint8)
            else:
                wsf_packed = w.fprop_scale(sf_pad_byte=sf_pad_byte)
                w_bf16 = dequant_dense_3d_bf16(
                    w.qdata, wsf_packed, quant_dim=-1, out_dtype=torch.bfloat16, _boundary_flag=flag_w, _flag_trusted=True
                )
                b_kind = 1
                b_src, neg_b_q = _prep_e4m3_for_dequant(w.qdata)
                wsf_6d = _as_e8m0(wsf_packed).unsqueeze(0) if wsf_packed.ndim == 5 else _as_e8m0(wsf_packed)
                b_sf_src = (wsf_6d if wsf_6d.is_contiguous() else wsf_6d.contiguous()).view(torch.uint8)
                rn_b = _ceil_div(n, SF_TILE_M)
                rk_b = rk_a
        else:
            b_src = _to_contiguous_resolved(w)
            w_bf16 = quant_dequant_1x32_row_bf16(b_src, _boundary_flag=flag_w, _flag_trusted=True)
            b_kind = 3

        with _trust_validated_cu(cu_i32, total_m):
            _sm90_bf16_grouped_varlen_m(
                a_bf16, w_bf16, cu_i32, b_is_nk=True, out_dtype=res_c.dtype, out=res_c
            )
        _run_block_scaled_fallback_varlen_m(
            res_c,
            a=a_q_c,
            a_aux=a_sf_u8,
            b=b_src,
            b_sf=b_sf_src,
            cu_i32=cu_i32,
            flag_a=flag_a,
            flag_b=flag_w,
            total_m=total_m,
            n_out=n,
            k_dim=k,
            num_experts=num_experts,
            rk_a=rk_a,
            rn_b=rn_b,
            rk_b=rk_b,
            a_kind=0,
            b_kind=b_kind,
            b_is_nk=True,
            negate_a_q=neg_a_q,
            negate_b_q=neg_b_q,
            _mark_out=False,
            _inputs_ready=True,
        )
    if need_work:
        res.copy_(res_c)
    _record_graph_mutated_tensor(res, fresh=(out is None))
    return res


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
    dy_q_fp8 = _as_e4m3(dy_q)
    dy_sf_e8 = _as_e8m0(dy_sf)
    _assert_same_device("dy_q", dy_q_fp8, "dy_sf", dy_sf_e8)
    if dy_q_fp8.ndim != 2:
        raise ValueError(f"Expected 2D dy_q, got shape {tuple(dy_q_fp8.shape)}")
    total_m, n_fwd = int(dy_q_fp8.shape[0]), int(dy_q_fp8.shape[1])
    if n_fwd % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"dy_q.shape[1] ({n_fwd}) must be divisible by {MXFP8_BLOCK_SIZE}")
    dev = dy_q_fp8.device
    dy_sf_6d, dy_sf_tiles, cu_i32 = _validate_varlen_m_sf(dy_sf_e8, total_m, n_fwd, cu_seqlens_m, dev)
    num_experts = int(cu_i32.numel()) - 1

    is_weight_container = hasattr(w, "qdata") and hasattr(w, "tile_scales")
    if not is_weight_container and not isinstance(w, Tensor):
        raise TypeError(
            f"Expected Tensor or MXFP8Weight32x32 weight container for w, got {type(w).__name__}"
        )
    if is_weight_container:
        if not isinstance(w.qdata, Tensor):
            raise TypeError(f"Expected Tensor for w.qdata, got {type(w.qdata).__name__}")
        w_shape = tuple(w.qdata.shape)
        if hasattr(w, "shape") and tuple(w.shape) != w_shape:
            raise ValueError(f"Weight container shape {tuple(w.shape)} does not match w.qdata shape {w_shape}")
    else:
        w_shape = tuple(w.shape)
    if len(w_shape) != 3 or int(w_shape[0]) != num_experts or int(w_shape[1]) != n_fwd:
        raise ValueError(f"Expected 3D w of shape ({num_experts}, {n_fwd}, K), got {w_shape}")
    k_fwd = int(w_shape[2])
    eff_dtype = _validate_gemm_out(out, (total_m, k_fwd), dev, out_dtype)
    _reject_unsupported_ad(
        "sm90_mxfp8_grouped_gemm_dgrad",
        ("dy_q", dy_q_fp8),
        ("dy_sf", dy_sf_e8),
        ("w", w if isinstance(w, Tensor) else None),
        ("out", out),
    )

    w_storage_refs: list[Optional[Tensor]] = []
    if is_weight_container:
        w_storage_refs.extend(_validate_weight_container(w, (num_experts, n_fwd, k_fwd), dev, quant_dim=-2))
        if isinstance(w, Tensor):
            _assert_same_device("dy_q", dy_q_fp8, "w", w)
            _require_aligned_tensor("w", w)
            w_storage_refs.append(w)
    else:
        _assert_same_device("dy_q", dy_q_fp8, "w", w)
        _assert_supported_mxfp8_dtype("w", w)
        _require_aligned_tensor("w", w)
        w_storage_refs.append(w)

    if w_storage_refs:
        _reject_unsupported_ad(
            "sm90_mxfp8_grouped_gemm_dgrad",
            *((f"w_ref[{i}]", ref) for i, ref in enumerate(w_storage_refs)),
        )

    res = out if out is not None else torch.empty((total_m, k_fwd), dtype=eff_dtype, device=dev)
    if total_m == 0:
        return res
    if n_fwd == 0 or k_fwd == 0 or num_experts == 0:
        _zero_tensor_logical(res)
        if res.numel() > 0:
            _record_graph_mutated_tensor(res, fresh=(out is None))
        return res

    need_work = (
        out is not None
        and (
            (not res.is_contiguous())
            or bool(res.is_neg())
            or _tensors_overlap_bytes(res, dy_q_fp8, dy_sf_e8, cu_i32, *w_storage_refs)
        )
    )
    res_c = torch.empty((total_m, k_fwd), dtype=eff_dtype, device=dev) if need_work else res

    # Optional native SM90 wgmma K=32 hook (atomic (hook, predicate) resolution; defaults strictly to Hopper SM90)
    if sm90_mxfp8_gemm_backend() == "wgmma":
        hook, cap_pred = _resolve_wgmma_entry("dgrad")
        if hook is not None and _can_use_sm90_wgmma(dev, hook=hook, pred=cap_pred):
            out_allowed_grad = bool(out is not None and out.requires_grad and not torch.is_grad_enabled())
            # P0 #19: Pass a dedicated scratch buffer when out is None or need_work=True so a hook that
            # rebinds out.set_(p.untyped_storage(), ...) and returns None can NEVER redirect fallback writes into p!
            hook_out = torch.empty((total_m, k_fwd), dtype=eff_dtype, device=dev) if (out is None or need_work) else res_c
            orig_fresh_storage = hook_out.untyped_storage() if (out is None and hook_out.numel() > 0) else None
            with torch.cuda.device(dev), torch.no_grad():
                ret = hook(
                    dy_q_fp8,
                    dy_sf_e8,
                    w,
                    cu_i32,
                    out_dtype=eff_dtype,
                    out=hook_out,
                    sf_pad_byte=sf_pad_byte,
                )
            if ret is not None:
                return _finalize_wgmma_hook_return(
                    ret,
                    out,
                    (total_m, k_fwd),
                    dev,
                    eff_dtype,
                    wrapper_fresh_storage=orig_fresh_storage,
                    out_allowed_grad=out_allowed_grad,
                )
            if out is not None and not need_work:
                _validate_gemm_out(out, (total_m, k_fwd), dev, out_dtype)
                if (
                    (not res.is_contiguous())
                    or bool(res.is_neg())
                    or _tensors_overlap_bytes(res, dy_q_fp8, dy_sf_e8, cu_i32, *w_storage_refs)
                ):
                    need_work = True
                    res_c = torch.empty((total_m, k_fwd), dtype=eff_dtype, device=dev)

    flags = _alloc_boundary_flag(dev, 2)
    flag_a, flag_w = flags[0:1], flags[1:2]

    with _suppress_internal_capture_recording():
        with _trust_validated_cu(cu_i32, total_m, max_sf_tiles=dy_sf_tiles):
            dy_bf16 = dequant_varlen_m_bf16(
                dy_q_fp8, dy_sf_e8, cu_i32, out_dtype=torch.bfloat16, _boundary_flag=flag_a, _flag_trusted=True
            )

        sf_k = n_fwd // MXFP8_BLOCK_SIZE
        rk_a = _ceil_div(sf_k, SF_TILE_K)
        dy_q_c, neg_a_q = _prep_e4m3_for_dequant(dy_q_fp8)
        dy_sf_u8 = (dy_sf_6d if dy_sf_6d.is_contiguous() else dy_sf_6d.contiguous()).view(torch.uint8)

        b_kind = 3
        b_src: Tensor
        b_sf_src: Optional[Tensor] = None
        neg_b_q = False
        rn_b = 0
        rk_b = 0

        if is_weight_container:
            if w.tile_scales is not None:
                w_bf16 = dequant_weight_32x32_bf16(
                    w.qdata, w.tile_scales, out_dtype=torch.bfloat16, _boundary_flag=flag_w, _flag_trusted=True
                )
                b_kind = 0
                b_src, neg_b_q = _prep_e4m3_for_dequant(w.qdata)
                b_sf_src = _as_e8m0(w.tile_scales).contiguous().view(torch.uint8)
            else:
                wsf_packed = w.dgrad_scale(sf_pad_byte=sf_pad_byte)
                w_bf16 = dequant_dense_3d_bf16(
                    w.qdata, wsf_packed, quant_dim=-2, out_dtype=torch.bfloat16, _boundary_flag=flag_w, _flag_trusted=True
                )
                b_kind = 1
                b_src, neg_b_q = _prep_e4m3_for_dequant(w.qdata)
                wsf_6d = _as_e8m0(wsf_packed).unsqueeze(0) if wsf_packed.ndim == 5 else _as_e8m0(wsf_packed)
                b_sf_src = (wsf_6d if wsf_6d.is_contiguous() else wsf_6d.contiguous()).view(torch.uint8)
                rn_b = _ceil_div(k_fwd, SF_TILE_M)
                rk_b = rk_a
        else:
            b_src = _to_contiguous_resolved(w)
            w_bf16 = quant_dequant_1x32_col_bf16(b_src, _boundary_flag=flag_w, _flag_trusted=True)
            b_kind = 3

        with _trust_validated_cu(cu_i32, total_m):
            _sm90_bf16_grouped_varlen_m(
                dy_bf16, w_bf16, cu_i32, b_is_nk=False, out_dtype=res_c.dtype, out=res_c
            )
        _run_block_scaled_fallback_varlen_m(
            res_c,
            a=dy_q_c,
            a_aux=dy_sf_u8,
            b=b_src,
            b_sf=b_sf_src,
            cu_i32=cu_i32,
            flag_a=flag_a,
            flag_b=flag_w,
            total_m=total_m,
            n_out=k_fwd,
            k_dim=n_fwd,
            num_experts=num_experts,
            rk_a=rk_a,
            rn_b=rn_b,
            rk_b=rk_b,
            a_kind=0,
            b_kind=b_kind,
            b_is_nk=False,
            negate_a_q=neg_a_q,
            negate_b_q=neg_b_q,
            _mark_out=False,
            _inputs_ready=True,
        )
    if need_work:
        res.copy_(res_c)
    _record_graph_mutated_tensor(res, fresh=(out is None))
    return res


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
    qa_fp8 = _as_e4m3(qa)
    a_sf_e8 = _as_e8m0(a_sf)
    qb_fp8 = _as_e4m3(qb)
    b_sf_e8 = _as_e8m0(b_sf)
    _assert_same_device("qa", qa_fp8, "qb", qb_fp8)
    _assert_same_device("qa", qa_fp8, "a_sf", a_sf_e8)
    _assert_same_device("qa", qa_fp8, "b_sf", b_sf_e8)
    if qa_fp8.ndim != 2 or qb_fp8.ndim != 2:
        raise ValueError(f"Expected 2D qa and qb, got {tuple(qa_fp8.shape)} and {tuple(qb_fp8.shape)}")
    m_out, total_k = int(qa_fp8.shape[0]), int(qa_fp8.shape[1])
    n_out, b_k = int(qb_fp8.shape[0]), int(qb_fp8.shape[1])
    if total_k != b_k:
        raise ValueError(f"K mismatch: {total_k} vs {b_k}")
    dev = qa_fp8.device
    asf_6d, tiles_a, cu_i32 = _validate_varlen_k_sf(a_sf_e8, m_out, total_k, cu_seqlens_k, dev)
    bsf_6d, tiles_b, cu_i32 = _validate_varlen_k_sf(b_sf_e8, n_out, total_k, cu_i32, dev)
    num_experts = int(cu_i32.numel()) - 1
    eff_dtype = _validate_gemm_out(
        out, (num_experts, m_out, n_out), dev, out_dtype, require_out=add_to_output
    )
    _reject_unsupported_ad(
        "sm90_mxfp8_grouped_gemm_wgrad",
        ("qa", qa_fp8),
        ("a_sf", a_sf_e8),
        ("qb", qb_fp8),
        ("b_sf", b_sf_e8),
        ("out", out),
    )

    if total_k == 0 or num_experts == 0 or m_out == 0 or n_out == 0:
        if add_to_output:
            assert out is not None
            return out
        res = out if out is not None else torch.zeros((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        if out is not None and res.numel() > 0:
            _zero_tensor_logical(res)
            _record_graph_mutated_tensor(out)
        elif out is None and res.numel() > 0:
            _record_graph_mutated_tensor(res, fresh=True)
        return res

    need_work = (
        out is not None
        and (
            (not out.is_contiguous())
            or bool(out.is_neg())
            or _tensors_overlap_bytes(out, qa_fp8, qb_fp8, a_sf_e8, b_sf_e8, cu_i32)
        )
    )
    if need_work:
        assert out is not None
        work: Optional[Tensor] = (
            _alloc_staged_additive_work(out, out.dtype)
            if add_to_output
            else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        )
    else:
        work = out

    # Optional native SM90 wgmma K=32 hook (atomic (hook, predicate) resolution; defaults strictly to Hopper SM90)
    if sm90_mxfp8_gemm_backend() == "wgmma":
        hook, cap_pred = _resolve_wgmma_entry("wgrad")
        if hook is not None and _can_use_sm90_wgmma(dev, hook=hook, pred=cap_pred):
            out_allowed_grad = bool(out is not None and out.requires_grad and not torch.is_grad_enabled())
            hook_work: Optional[Tensor] = (
                (
                    _alloc_staged_additive_work(out, out.dtype)
                    if add_to_output
                    else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
                )
                if (need_work and out is not None)
                else work
            )
            with torch.cuda.device(dev), torch.no_grad():
                ret = hook(
                    qa_fp8,
                    a_sf_e8,
                    qb_fp8,
                    b_sf_e8,
                    cu_i32,
                    out_dtype=eff_dtype,
                    out=hook_work,
                    add_to_output=add_to_output,
                )
            if ret is not None:
                return _finalize_wgmma_hook_return(
                    ret,
                    out,
                    (num_experts, m_out, n_out),
                    dev,
                    eff_dtype,
                    out_allowed_grad=out_allowed_grad,
                )
            if out is not None and not need_work:
                _validate_gemm_out(out, (num_experts, m_out, n_out), dev, out_dtype, require_out=add_to_output)
                if (
                    (not out.is_contiguous())
                    or bool(out.is_neg())
                    or _tensors_overlap_bytes(out, qa_fp8, qb_fp8, a_sf_e8, b_sf_e8, cu_i32)
                ):
                    need_work = True
                    work = (
                        _alloc_staged_additive_work(out, out.dtype)
                        if add_to_output
                        else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
                    )

    _require_mxfp8_triton_cuda(dev, "sm90_mxfp8_grouped_gemm_wgrad")
    neg_a = bool(qa_fp8.is_neg())
    qa_raw = torch._neg_view(qa_fp8) if neg_a else qa_fp8
    qa_row = qa_raw.t()
    if not qa_row.is_contiguous():
        qa_row = qa_row.contiguous()
    neg_b = bool(qb_fp8.is_neg())
    qb_raw = torch._neg_view(qb_fp8) if neg_b else qb_fp8
    qb_row = qb_raw.t()
    if not qb_row.is_contiguous():
        qb_row = qb_row.contiguous()
    asf_u8 = (asf_6d if asf_6d.is_contiguous() else asf_6d.contiguous()).view(torch.uint8)
    bsf_u8 = (bsf_6d if bsf_6d.is_contiguous() else bsf_6d.contiguous()).view(torch.uint8)

    force_k = total_k >= _FORCE_FALLBACK_K_THRESHOLD
    if force_k:
        res_target = work if work is not None else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        _run_block_scaled_fallback_varlen_k(
            res_target,
            a=qa_row,
            a_aux=asf_u8,
            b=qb_row,
            b_aux=bsf_u8,
            cu_i32=cu_i32,
            flag_a=cu_i32,
            flag_b=cu_i32,
            total_k=total_k,
            m_out=m_out,
            n_out=n_out,
            num_experts=num_experts,
            total_tiles_a=int(asf_u8.shape[2]),
            total_tiles_b=int(bsf_u8.shape[2]),
            a_kind=0,
            b_kind=0,
            negate_a_q=neg_a,
            negate_b_q=neg_b,
            add_to_output=add_to_output,
            force_run=True,
            _mark_out=(out is not None and not need_work),
        )
        if need_work:
            assert out is not None
            out.copy_(res_target)
            _record_graph_mutated_tensor(out)
            return out
        if out is None:
            _record_graph_mutated_tensor(res_target, fresh=True)
        return res_target

    flags = _alloc_boundary_flag(dev, 2)
    flag_a, flag_b = flags[0:1], flags[1:2]

    with _suppress_internal_capture_recording():
        with _trust_validated_cu(cu_i32, total_k, max_sf_tiles=min(tiles_a, tiles_b)):
            a_row_bf16 = dequant_varlen_k_bf16(
                qa_fp8, a_sf_e8, cu_i32, out_dtype=torch.bfloat16, _boundary_flag=flag_a, _flag_trusted=True
            )
            b_row_bf16 = dequant_varlen_k_bf16(
                qb_fp8, b_sf_e8, cu_i32, out_dtype=torch.bfloat16, _boundary_flag=flag_b, _flag_trusted=True
            )
        if add_to_output:
            assert work is not None
            # Prevent fast BF16 add_inplace from polluting `work` with Inf/NaN when either operand hit boundary.
            _zero_pair_if_flag(a_row_bf16, b_row_bf16, flag_a, flag_b)

        with _trust_validated_cu(cu_i32, total_k):
            res_target = _sm90_bf16_grouped_varlen_k(
                a_row_bf16,
                b_row_bf16,
                cu_i32,
                out_dtype=(work.dtype if work is not None else eff_dtype),
                out=work,
                add_to_output=add_to_output,
            )
        _run_block_scaled_fallback_varlen_k(
            res_target,
            a=qa_row,
            a_aux=asf_u8,
            b=qb_row,
            b_aux=bsf_u8,
            cu_i32=cu_i32,
            flag_a=flag_a,
            flag_b=flag_b,
            total_k=total_k,
            m_out=m_out,
            n_out=n_out,
            num_experts=num_experts,
            total_tiles_a=int(asf_u8.shape[2]),
            total_tiles_b=int(bsf_u8.shape[2]),
            a_kind=0,
            b_kind=0,
            negate_a_q=neg_a,
            negate_b_q=neg_b,
            add_to_output=add_to_output,
            _mark_out=False,
            _inputs_ready=True,
        )
    if need_work:
        assert out is not None
        out.copy_(res_target)
        _record_graph_mutated_tensor(out)
        return out
    _record_graph_mutated_tensor(res_target, fresh=(out is None))
    return res_target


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
    _require_mxfp8_triton_cuda(lhs.device, "sm90_mxfp8_grouped_gemm_wgrad_hp")
    _assert_supported_mxfp8_dtype("lhs", lhs)
    _assert_supported_mxfp8_dtype("rhs", rhs)
    lhs_rows = _to_contiguous_resolved(lhs.t() if lhs_is_already_t else lhs)
    rhs_rows = _to_contiguous_resolved(rhs.t() if rhs_is_already_t else rhs)
    _assert_same_device("lhs", lhs_rows, "rhs", rhs_rows)
    if lhs_rows.ndim != 2 or rhs_rows.ndim != 2:
        raise ValueError(f"Expected 2D lhs and rhs, got {tuple(lhs_rows.shape)} and {tuple(rhs_rows.shape)}")
    total_k, m_out = int(lhs_rows.shape[0]), int(lhs_rows.shape[1])
    if int(rhs_rows.shape[0]) != total_k:
        raise ValueError(f"wgrad_hp row count mismatch: lhs={total_k} vs rhs={int(rhs_rows.shape[0])}")
    n_out = int(rhs_rows.shape[1])
    dev = lhs_rows.device
    cu_i32 = _cu_to_i32(cu_seqlens_k, dev, expected_total_rows=total_k)
    num_experts = int(cu_i32.numel()) - 1
    eff_dtype = _validate_gemm_out(
        out, (num_experts, m_out, n_out), dev, out_dtype, require_out=add_to_output
    )
    _reject_unsupported_ad("sm90_mxfp8_grouped_gemm_wgrad_hp", ("lhs", lhs), ("rhs", rhs), ("out", out))

    if total_k == 0 or num_experts == 0 or m_out == 0 or n_out == 0:
        if add_to_output:
            assert out is not None
            return out
        res = out if out is not None else torch.zeros((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        if out is not None and res.numel() > 0:
            _zero_tensor_logical(res)
            _record_graph_mutated_tensor(out)
        elif out is None and res.numel() > 0:
            _record_graph_mutated_tensor(res, fresh=True)
        return res

    need_work = (
        out is not None
        and (
            (not out.is_contiguous())
            or bool(out.is_neg())
            or _tensors_overlap_bytes(out, lhs, rhs, lhs_rows, rhs_rows, cu_i32)
        )
    )
    if need_work:
        assert out is not None
        work: Optional[Tensor] = (
            _alloc_staged_additive_work(out, out.dtype)
            if add_to_output
            else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        )
    else:
        work = out

    force_k = total_k >= _FORCE_FALLBACK_K_THRESHOLD
    if force_k:
        res_target = work if work is not None else torch.empty((num_experts, m_out, n_out), dtype=eff_dtype, device=dev)
        _run_block_scaled_fallback_varlen_k(
            res_target,
            a=lhs_rows,
            a_aux=None,
            b=rhs_rows,
            b_aux=None,
            cu_i32=cu_i32,
            flag_a=cu_i32,
            flag_b=cu_i32,
            total_k=total_k,
            m_out=m_out,
            n_out=n_out,
            num_experts=num_experts,
            a_kind=1,
            b_kind=1,
            add_to_output=add_to_output,
            force_run=True,
            _mark_out=(out is not None and not need_work),
        )
        if need_work:
            assert out is not None
            out.copy_(res_target)
            _record_graph_mutated_tensor(out)
            return out
        if out is None:
            _record_graph_mutated_tensor(res_target, fresh=True)
        return res_target

    flags = _alloc_boundary_flag(dev, 2)
    flag_a, flag_b = flags[0:1], flags[1:2]
    with _suppress_internal_capture_recording():
        cu_blks = _compute_varlen_k_cu_blks_i32(cu_i32) if num_experts > 1 else None
        with _trust_validated_cu(cu_i32, total_k):
            a_row_bf16 = quant_dequant_varlen_k_bf16(
                lhs_rows, cu_i32, _boundary_flag=flag_a, _flag_trusted=True, _cu_blks=cu_blks, _trusted=True
            )
            b_row_bf16 = quant_dequant_varlen_k_bf16(
                rhs_rows, cu_i32, _boundary_flag=flag_b, _flag_trusted=True, _cu_blks=cu_blks, _trusted=True
            )
        if add_to_output:
            assert work is not None
            _zero_pair_if_flag(a_row_bf16, b_row_bf16, flag_a, flag_b)

        with _trust_validated_cu(cu_i32, total_k):
            res_target = _sm90_bf16_grouped_varlen_k(
                a_row_bf16,
                b_row_bf16,
                cu_i32,
                out_dtype=(work.dtype if work is not None else eff_dtype),
                out=work,
                add_to_output=add_to_output,
            )
        _run_block_scaled_fallback_varlen_k(
            res_target,
            a=lhs_rows,
            a_aux=None,
            b=rhs_rows,
            b_aux=None,
            cu_i32=cu_i32,
            flag_a=flag_a,
            flag_b=flag_b,
            total_k=total_k,
            m_out=m_out,
            n_out=n_out,
            num_experts=num_experts,
            a_kind=1,
            b_kind=1,
            add_to_output=add_to_output,
            _mark_out=False,
            _inputs_ready=True,
        )
    if need_work:
        assert out is not None
        out.copy_(res_target)
        _record_graph_mutated_tensor(out)
        return out
    _record_graph_mutated_tensor(res_target, fresh=(out is None))
    return res_target


# =============================================================================
# Scoped Activation Quant-Dequant Compatibility Wrapper (Always-Fresh Fail-Closed)
# =============================================================================


class _Sm90ActQdDedupScopeCtx:
    """Zero-overhead re-entrant context manager for ``sm90_act_qd_dedup_scope``."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


_SM90_ACT_QD_NOOP_SCOPE = _Sm90ActQdDedupScopeCtx()


def sm90_act_qd_dedup_scope(*tensors: Tensor) -> _Sm90ActQdDedupScopeCtx:
    """Compatibility scope for E=1 dense sibling projections (always computes fresh quant-dequant).

    Cross-call activation quant-dequant caching is intentionally disabled so writes through an
    independent version counter (such as ``set_(storage, ...)`` aliases from either the same
    thread or another host thread) and ``torch.cuda.CUDAGraph.replay()`` can never produce stale
    reads, and no ``TorchDispatchMode`` is ever pushed onto the dispatch stack.
    """
    return _SM90_ACT_QD_NOOP_SCOPE


def clear_sm90_act_qd_cache() -> None:
    """Invalidate per-thread boundary-flag slabs, prune completed event releases, and advance clear generation."""
    global _SM90_ACT_QD_CLEAR_GEN
    with _SM90_ACT_QD_LOCK:
        _SM90_ACT_QD_CLEAR_GEN += 1
        _SM90_ACT_QD_CACHE.clear()
        _SM90_ACT_QD_ACTIVE_SCOPES.clear()
    _invalidate_flag_slabs()
    state = _CG_REPLAY_STATE
    if state is not None:
        pending = state.get("pending_event_releases")
        if pending:
            with state["lock"]:
                kept: list[Any] = []
                for ev, obj in pending:
                    done = False
                    try:
                        done = bool(ev.query())
                    except Exception:
                        done = True
                    if not done:
                        kept.append((ev, obj))
                pending[:] = kept


def _cleanup_sm90_act_qd_cache_at_exit() -> None:
    global _SM90_ACT_QD_CLEAR_GEN
    had_slabs = _clear_all_flag_slabs_at_exit()
    with _SM90_ACT_QD_LOCK:
        _SM90_ACT_QD_CLEAR_GEN += 1
        had_entries = had_slabs or bool(_SM90_ACT_QD_CACHE)
        _SM90_ACT_QD_CACHE.clear()
        _SM90_ACT_QD_ACTIVE_SCOPES.clear()
    state = _CG_REPLAY_STATE
    if state is not None:
        snap_lock = state.get("snap_lock")
        lock_ctx = snap_lock if snap_lock is not None else _NULL_CTX
        had_pending_rel = False
        with lock_ctx, state["lock"]:
            if (
                state["graph_records"]
                or state.get("unreg_bump_views")
                or state.get("live_eager_holders")
                or state.get("graph_pinned_snaps")
                or state.get("unreg_pinned_snaps")
                or state.get("graph_pinned_wait_evs")
                or state.get("unreg_pinned_wait_evs")
                or state.get("pending_event_releases")
                or state.get("snap_streams")
            ):
                had_entries = True
            had_pending_rel = bool(state.get("pending_event_releases"))
        if had_pending_rel and torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        with lock_ctx, state["lock"]:
            holders_set = state.get("live_eager_holders")
            if holders_set is not None:
                h_refs = list(holders_set)
                holders_set.clear()
                for ref in h_refs:
                    h = ref()
                    if h is not None:
                        h.clear_refs()
            state.get("unreg_bump_views", []).clear()
            state.get("unreg_guards", []).clear()
            state.get("unreg_graph_replays", {}).clear()
            state.get("graph_pinned_snaps", {}).clear()
            state.get("unreg_pinned_snaps", []).clear()
            state.get("graph_pinned_wait_evs", {}).clear()
            state.get("unreg_pinned_wait_evs", []).clear()
            state.get("pending_event_releases", []).clear()
            state.get("pending_bumps", []).clear()
            state.get("pre_replay_stack", []).clear()
            state.get("snap_streams", {}).clear()
            state.get("cap_id_to_graph", {}).clear()
            state.get("graph_cap_id", {}).clear()
            state.get("graph_cap_dev", {}).clear()
            state.get("cnt_to_ev", {}).clear()
            state["graph_records"].clear()
            state["active_by_dev"].clear()
            state["active_tokens"].clear()
            state["graph_token"].clear()
            state["graph_stream"].clear()
            state["zero_storages"].clear()
    _TRITON_FAST_CACHE.clear()
    if had_entries and torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _install_cuda_graph_replay_hooks() -> None:
    """Install process-wide ``torch.cuda.CUDAGraph`` replay hooks and subscribe this module's dedup cache."""
    global _CG_REPLAY_STATE, _CG_ACTIVE_BY_DEV, _CG_REPLAY_GEN, _CG_SNAP_LOCK, _CG_EAGER_LOCK, _CG_EAGER_HOLDERS, _CG_EAGER_PRUNE, _CG_EAGER_PRUNE_THRESH, _CG_PRE_CAP_DEPTH, _CG_PRE_REPLAY_STACK, _CG_FLUSH_PENDING_BUMPS, _CG_SNAPSHOT_PENDING_HOLDER
    cg_cls = getattr(torch.cuda, "CUDAGraph", None)
    if cg_cls is None:
        return
    install_lock = torch.cuda.__dict__.setdefault("_xllm_sm90_install_lock", threading.RLock())
    with install_lock:
        state = getattr(cg_cls, "_xllm_sm90_replay_state", None)
        if state is None:
            if not (
                callable(getattr(cg_cls, "capture_begin", None))
                and callable(getattr(cg_cls, "capture_end", None))
                and callable(getattr(cg_cls, "replay", None))
            ):
                return

            snap_rlock = threading.RLock()
            state = {
                "lock": threading.RLock(),
                "snap_lock": snap_rlock,
                "tls": threading.local(),
                "active_by_dev": {},
                "active_tokens": set(),
                "graph_token": {},
                "graph_stream": {},
                "cap_id_to_graph": {},
                "graph_cap_id": {},
                "graph_cap_dev": {},
                "cnt_to_ev": {},
                "next_token": 0,
                "replay_gen": [0],
                "pre_cap_depth": [0],
                "zero_storages": {},
                "snap_streams": {},
                "graph_records": {},
                "graph_pinned_snaps": {},
                "unreg_pinned_snaps": [],
                "graph_pinned_wait_evs": {},
                "unreg_pinned_wait_evs": [],
                "pending_event_releases": [],
                "pre_replay_stack": [],
                "pending_bumps": [],
                "unreg_bump_views": [],
                "unreg_guards": [],
                "unreg_graph_replays": {},
                "eager_lock": snap_rlock,
                "live_eager_holders": [],
                "eager_prune_thresh": [2048],
                "clear_callbacks": weakref.WeakSet(),
            }

            def _prune_pending_event_releases() -> None:
                pending = state["pending_event_releases"]
                if not pending:
                    return
                with state["lock"]:
                    if not pending:
                        return
                    kept: list[Any] = []
                    for ev, obj in pending:
                        done = False
                        try:
                            done = bool(ev.query())
                        except Exception:
                            done = True
                        if not done:
                            kept.append((ev, obj))
                    pending[:] = kept

            def _keep_alive_until_event(obj: Any, ev: Any) -> None:
                if obj is None or ev is None:
                    return
                _prune_pending_event_releases()
                try:
                    if ev.query():
                        return
                except Exception:
                    return
                with state["lock"]:
                    state["pending_event_releases"].append((ev, obj))

            def _get_non_capturing_snap_stream(d_idx: int) -> Any:
                with state["lock"]:
                    s_obj = state["snap_streams"].get(d_idx)
                if s_obj is not None:
                    return s_obj
                with _maybe_cuda_device(torch.device("cuda", d_idx)):
                    s_cand = torch.cuda.Stream(device=torch.device("cuda", d_idx))
                with state["lock"]:
                    return state["snap_streams"].setdefault(d_idx, s_cand)

            def _prune_eager_holders() -> None:
                holders = state["live_eager_holders"]
                if not isinstance(holders, list):
                    return
                with state["snap_lock"]:
                    if len(holders) < state["eager_prune_thresh"][0]:
                        return
                    kept: list[Any] = []
                    for r in holders:
                        h_chk = r()
                        if h_chk is not None and not h_chk.evicted:
                            kept.append(r)
                    holders[:] = kept
                    state["eager_prune_thresh"][0] = max(2048, len(holders) * 2)

            state["prune_eager_holders"] = _prune_eager_holders

            def _trip_unreg_guards_for(gid: int, rc_val: int) -> None:
                # Must be called under state["lock"].
                live_g = []
                for g_dev, g_stream, g_cid, g_wref in state["unreg_guards"]:
                    g_obj = g_wref()
                    if g_obj is None:
                        continue
                    if g_obj.bound_cnt is None:
                        # P0 #13: While guard's capture is still open, any replaying graph CANNOT be its owner!
                        if _is_unreg_guard_still_capturing(g_obj):
                            g_obj.not_owner_gids.add(gid)
                        elif gid not in g_obj.not_owner_gids and (rc_val - g_obj.unreg_snap.get(gid, 0)) > 1:
                            g_obj.tripped = True
                    live_g.append((g_dev, g_stream, g_cid, g_wref))
                state["unreg_guards"][:] = live_g

            def _evict_record(gid: int, ref: Any) -> None:
                with state["lock"]:
                    entry = state["graph_records"].get(gid)
                    if entry is not None and entry[0] is ref:
                        state["graph_records"].pop(gid, None)
                        state["cnt_to_ev"].pop(id(entry[3]), None)
                        state["graph_pinned_snaps"].pop(gid, None)
                        state["graph_pinned_wait_evs"].pop(gid, None)
                        tok = state["graph_token"].pop(gid, None)
                        state["graph_stream"].pop(gid, None)
                        cid = state["graph_cap_id"].pop(gid, None)
                        state["graph_cap_dev"].pop(gid, None)
                        if cid is not None and state["cap_id_to_graph"].get(cid) is ref:
                            state["cap_id_to_graph"].pop(cid, None)
                        if tok is not None:
                            state["active_tokens"].discard(tok)
                    else:
                        pin_ref = state.get("graph_pin_refs", {}).get(gid)
                        if pin_ref is ref:
                            state["graph_pin_refs"].pop(gid, None)
                            state["graph_pinned_snaps"].pop(gid, None)
                            state["graph_pinned_wait_evs"].pop(gid, None)

            def _evict_unreg_graph(gid: int, ref: Any) -> None:
                with state["lock"]:
                    u_entry = state["unreg_graph_replays"].get(gid)
                    if u_entry is not None and u_entry[0] is ref:
                        _trip_unreg_guards_for(gid, u_entry[1][0])
                        state["unreg_graph_replays"].pop(gid, None)

            def _clear_all_subscribers() -> None:
                with state["lock"]:
                    cbs = list(state["clear_callbacks"])
                for cb in cbs:
                    try:
                        cb()
                    except Exception:
                        pass

            def _wait_events_on_replay_streams(
                events: Dict[int, Any],
                cur_dev_idx: int,
                self_cap_dev: Optional[int],
                extra_streams: Optional[list[Tuple[int, Any]]] = None,
            ) -> None:
                if not events:
                    return
                for d_idx, ev in events.items():
                    if ev is None:
                        continue
                    try:
                        if not _is_cuda_stream_capturing(torch.device("cuda", d_idx)):
                            torch.cuda.current_stream(d_idx).wait_event(ev)
                    except Exception:
                        pass
                    if cur_dev_idx != d_idx:
                        try:
                            if not _is_cuda_stream_capturing(torch.device("cuda", cur_dev_idx)):
                                torch.cuda.current_stream(cur_dev_idx).wait_event(ev)
                        except Exception:
                            pass
                    if self_cap_dev is not None and self_cap_dev != d_idx and self_cap_dev != cur_dev_idx:
                        try:
                            if not _is_cuda_stream_capturing(torch.device("cuda", self_cap_dev)):
                                torch.cuda.current_stream(self_cap_dev).wait_event(ev)
                        except Exception:
                            pass
                    if extra_streams:
                        for es_dev, es_obj in extra_streams:
                            if es_obj is not None:
                                try:
                                    if not _is_raw_stream_capturing(es_dev, int(es_obj.cuda_stream)):
                                        es_obj.wait_event(ev)
                                except Exception:
                                    pass

            def _snapshot_single_holder(
                h: Any,
                cur_dev_idx: int,
                self_cap_dev: Optional[int],
                owner_wait_evs: list[Any],
                *,
                allow_force_on_pack: bool = True,
                extra_wait_streams: Optional[list[Tuple[int, Any]]] = None,
            ) -> bool:
                """Snapshot one live holder with write-once semantics (P0 #4), non-capturing stream (P0 #15),
                DLPack retention (P0 #18), exact builtin pack check (P0 #8/#10/#14), and empty-tensor version tracking (P1 #3).
                Returns True if ``h`` should be tracked for version bumps.
                """
                if h.evicted:
                    return False
                if h.bwd_ran and h.is_ctx_released():
                    h.clear_refs()
                    return False
                bundle = h.snap_bundle
                if bundle is not None:
                    _wait_events_on_replay_streams(bundle[1], cur_dev_idx, self_cap_dev, extra_wait_streams)
                    src_cur = h.resolve_live_tensors()
                    if src_cur is not None and h.post_bump_vers is not None:
                        any_track = False
                        for idx, (t_live, pv) in enumerate(zip(src_cur, h.post_bump_vers)):
                            if t_live is not None and pv >= 0:
                                if _safe_tensor_version(t_live) != pv:
                                    h.post_bump_vers[idx] = -2
                                else:
                                    any_track = True
                        return any_track
                    return False

                src_tensors = h.resolve_live_tensors()
                if src_tensors is None:
                    return False
                raw_hook_ctx: Optional[Tuple[Any, ...]] = None
                if h.hooks_active:
                    ctx_obj_h = h.ctx_ref() if h.ctx_ref is not None else None
                    if ctx_obj_h is not None:
                        try:
                            raw_hook_ctx = ctx_obj_h._raw_saved_tensors
                        except RuntimeError as exc:
                            msg = str(exc)
                            if "already been freed" in msg or "second time" in msg:
                                h.clear_refs()
                                return False
                            raw_hook_ctx = None
                        except Exception:
                            raw_hook_ctx = None
                snaps: list[Optional[Tensor]] = []
                snap_digs: list[Optional[Tensor]] = []
                force_flags: list[bool] = []
                events_new: Dict[int, Any] = {}
                pre_vers: list[int] = []
                any_snap = False
                any_force = False
                any_dig = False
                any_track = False
                prev_pb = h.post_bump_vers
                weak_specs_h = h.weak_specs
                aborted_by_nested = False

                for idx, t in enumerate(src_tensors):
                    if h.evicted or h.snap_bundle is not None:
                        aborted_by_nested = True
                        break
                    if t is None or not t.is_cuda:
                        snaps.append(None)
                        snap_digs.append(None)
                        force_flags.append(False)
                        pre_vers.append(-1)
                        continue
                    if prev_pb is not None and idx < len(prev_pb):
                        exp_v = prev_pb[idx]
                    else:
                        exp_v = h.fwd_vers[idx] if idx < len(h.fwd_vers) else -1
                    cur_v = _safe_tensor_version(t)
                    # P1 #3: Empty saved tensors still carry valid version counters and must be validated!
                    if t.numel() == 0:
                        snaps.append(None)
                        snap_digs.append(None)
                        force_flags.append(False)
                        if exp_v == -2 or (exp_v >= 0 and cur_v != exp_v):
                            pre_vers.append(-2)
                        else:
                            pre_vers.append(cur_v)
                            if cur_v >= 0:
                                any_track = True
                        continue
                    slot_forced = False
                    if h.hooks_active:
                        # P1 #4: Use exact C++ packing state (in_flight or slot not yet in _raw_saved_tensors);
                        # zero post-apply packing_active window!
                        in_pack_slot = (
                            (h.in_flight_tensors is not None)
                            or (raw_hook_ctx is None)
                            or (idx >= len(raw_hook_ctx))
                        )
                        if in_pack_slot:
                            slot_forced = bool(allow_force_on_pack)
                        else:
                            spec_h = (
                                weak_specs_h[idx]
                                if (weak_specs_h is not None and idx < len(weak_specs_h))
                                else None
                            )
                            view_fp_h = spec_h[7] if (spec_h is not None and len(spec_h) > 7) else None
                            packed_data = getattr(raw_hook_ctx[idx], "data", None)
                            # P0 #8 & #10: Strict exact built-in type check only (zero user methods under snap_lock!).
                            if _packed_is_proven_independent(packed_data, view_fp_h):
                                if h.fwd_digests is not None and idx < len(h.fwd_digests):
                                    h.fwd_digests[idx] = None
                                snaps.append(None)
                                snap_digs.append(None)
                                force_flags.append(False)
                                pre_vers.append(-1)
                                continue
                    if exp_v == -2 or (exp_v >= 0 and cur_v != exp_v):
                        snaps.append(None)
                        snap_digs.append(None)
                        force_flags.append(False)
                        pre_vers.append(-2)
                        continue
                    pre_vers.append(cur_v)
                    if cur_v >= 0:
                        any_track = True
                    t_dev = t.device
                    d_idx = t_dev.index if t_dev.index is not None else cur_dev_idx
                    with _maybe_cuda_device(t_dev):
                        cur_s_t = torch.cuda.current_stream(t_dev)
                        # P0 #15: NEVER execute snapshot t.clone() on a capturing stream (e.g., GPU 0 joined
                        # into relaxed capture while GPU 1 replays); switch to a per-device non-capturing stream!
                        use_helper_s = _is_cuda_stream_capturing(t_dev, _dev_ready=True)
                        exec_s = _get_non_capturing_snap_stream(d_idx) if use_helper_s else cur_s_t
                        s_ctx = torch.cuda.stream(exec_s) if use_helper_s else _NULL_CTX
                        with s_ctx:
                            if h.fwd_ev is not None:
                                try:
                                    exec_s.wait_event(h.fwd_ev)
                                except Exception:
                                    pass
                            elif h.fwd_stream is not None:
                                try:
                                    fs_dev, fs_raw, fs_obj = h.fwd_stream
                                    if int(exec_s.cuda_stream) != fs_raw:
                                        prod_s = fs_obj if fs_obj is not None else torch.cuda.default_stream(fs_dev)
                                        if not _is_raw_stream_capturing(fs_dev, fs_raw):
                                            p_ev = torch.cuda.Event()
                                            p_ev.record(prod_s)
                                            h.fwd_ev = p_ev
                                            exec_s.wait_event(p_ev)
                                except Exception:
                                    pass
                            for o_ev in owner_wait_evs:
                                try:
                                    exec_s.wait_event(o_ev)
                                except Exception:
                                    pass
                            t_snap = _to_contiguous_resolved(t).clone() if t.is_neg() else t.clone()
                            sd_i: Optional[Tensor] = None
                            if h.hooks_active and not slot_forced and h.fwd_digests is not None and idx < len(h.fwd_digests) and h.fwd_digests[idx] is not None:
                                sd_i = _compute_tensor_bit_digest(t_snap)
                            ev = torch.cuda.Event()
                            ev.record(exec_s)
                            # P0 #8 (R14) & P0 #18 (R15): record_stream protects caching-allocator blocks;
                            # for non-resizable / DLPack / external-deleter tensors (or record_stream failure),
                            # retain storage until ev completes so external deleters cannot prematurely free it!
                            rs_ok = False
                            try:
                                t.record_stream(exec_s)
                                rs_ok = True
                            except Exception:
                                rs_ok = False
                            is_res = False
                            if rs_ok:
                                try:
                                    is_res = bool(t.untyped_storage().resizable())
                                except Exception:
                                    is_res = False
                            if not rs_ok or not is_res:
                                try:
                                    _keep_alive_until_event(t.untyped_storage(), ev)
                                except Exception:
                                    _keep_alive_until_event(t.detach(), ev)
                            snaps.append(t_snap)
                            snap_digs.append(sd_i)
                            force_flags.append(slot_forced)
                            any_snap = True
                            if slot_forced:
                                any_force = True
                            if sd_i is not None:
                                any_dig = True
                            events_new[d_idx] = ev

                # P0 #4: Strictly write-once publication! If a nested replay ran during cloning and already
                # published the earlier pre-write snapshot (or evicted h), discard our stale clone!
                if aborted_by_nested or h.evicted or h.snap_bundle is not None:
                    if not h.evicted and h.snap_bundle is not None:
                        _wait_events_on_replay_streams(h.snap_bundle[1], cur_dev_idx, self_cap_dev, extra_wait_streams)
                        return h.post_bump_vers is not None
                    return False

                h.post_bump_vers = pre_vers
                if any_snap:
                    if any_force:
                        h.force_snap = force_flags
                    if any_dig:
                        h.snap_digests = tuple(snap_digs)
                    h.snap_bundle = (tuple(snaps), events_new)
                    _wait_events_on_replay_streams(events_new, cur_dev_idx, self_cap_dev, extra_wait_streams)
                    if h.bwd_ran:
                        try:
                            torch.autograd.graph.queue_callback(h.release_if_freed)
                        except Exception:
                            pass
                return bool(any_track and (any_snap or any(v >= 0 for v in pre_vers)))

            def _snapshot_holder_for_enclosing_replays(h: Any) -> None:
                # Caller holds state["snap_lock"] (re-entrant eager forward inside active pre_replay_stack, P0 #3).
                stack = state["pre_replay_stack"]
                if not stack or h is None or h.evicted or h.is_captured:
                    return
                extra_streams: list[Tuple[int, Any]] = []
                cur_dev_idx = _CUDA_GET_DEVICE()
                for _etrk, r_dev, r_s_cur, r_cap_dev, r_s_cap in stack:
                    if r_s_cur is not None:
                        extra_streams.append((r_dev, r_s_cur))
                    if r_s_cap is not None and r_s_cap is not r_s_cur:
                        extra_streams.append((r_cap_dev, r_s_cap))
                with torch.inference_mode(False), torch.no_grad():
                    tracked = _snapshot_single_holder(
                        h,
                        cur_dev_idx,
                        None,
                        [],
                        allow_force_on_pack=False,
                        extra_wait_streams=extra_streams,
                    )
                if tracked:
                    for etrk, _, _, _, _ in stack:
                        etrk.append(h)

            state["snapshot_pending_holder"] = _snapshot_holder_for_enclosing_replays

            def _snapshot_live_eager_holders(graph_obj: Any) -> Tuple[list[Any], list[Any]]:
                # Caller holds state["snap_lock"].
                holders = state["live_eager_holders"]
                if not holders:
                    return [], []
                gid = id(graph_obj)
                self_cnt: Optional[List[int]] = None
                self_cap_dev: Optional[int] = None
                unreg_replays_snap: Dict[int, Tuple[int, Any]] = {}
                with state["lock"]:
                    g_entry = state["graph_records"].get(gid)
                    if g_entry is not None and g_entry[0]() is graph_obj:
                        self_cnt = g_entry[3]
                    self_cap_dev = state.get("graph_cap_dev", {}).get(gid)
                    if state["unreg_graph_replays"]:
                        unreg_replays_snap = {
                            ugid: (int(rec[1][0]), rec[2][0] if len(rec) > 2 else None)
                            for ugid, rec in state["unreg_graph_replays"].items()
                        }
                    cnt_to_ev_snap = dict(state["cnt_to_ev"])
                track_bump: list[Any] = []
                own_first_holders: list[Any] = []
                cur_dev_idx = _CUDA_GET_DEVICE()
                live_holders: list[Any] = []
                if isinstance(holders, list):
                    kept: list[Any] = []
                    for ref in holders:
                        h_chk = ref()
                        if h_chk is None or h_chk.evicted:
                            continue
                        kept.append(ref)
                        live_holders.append(h_chk)
                    holders[:] = kept
                    state["eager_prune_thresh"][0] = max(2048, len(holders) * 2)
                else:
                    for ref in list(holders):
                        h_chk = ref()
                        if h_chk is None or h_chk.evicted:
                            continue
                        live_holders.append(h_chk)
                if not live_holders:
                    return [], []
                with torch.inference_mode(False), torch.no_grad():
                    for h in live_holders:
                        if h.evicted:
                            continue
                        if h.bwd_ran and h.is_ctx_released():
                            h.clear_refs()
                            continue
                        owner_wait_evs: list[Any] = []
                        if h.is_captured:
                            own_rc = 0
                            if h.owner_cnts:
                                for rc in h.owner_cnts:
                                    own_rc = max(own_rc, rc[0])
                                    ev_box = cnt_to_ev_snap.get(id(rc))
                                    if ev_box is not None and ev_box[0] is not None:
                                        owner_wait_evs.append(ev_box[0])
                            elif h.owner_guard is not None:
                                if h.owner_guard.bound_cnt is not None:
                                    own_rc = h.owner_guard.bound_cnt[0]
                                    ev_box = cnt_to_ev_snap.get(id(h.owner_guard.bound_cnt))
                                    if ev_box is not None and ev_box[0] is not None:
                                        owner_wait_evs.append(ev_box[0])
                                elif _is_unreg_guard_still_capturing(h.owner_guard):
                                    # P0 #13: Capture is still open -> CANNOT have replayed yet, and graph_obj is NOT its owner!
                                    h.owner_guard.not_owner_gids.add(gid)
                                    own_rc = 0
                                elif unreg_replays_snap:
                                    for ugid, (urc, uev) in unreg_replays_snap.items():
                                        if ugid in h.owner_guard.not_owner_gids:
                                            continue
                                        if urc > h.owner_guard.unreg_snap.get(ugid, 0):
                                            own_rc = max(own_rc, urc - h.owner_guard.unreg_snap.get(ugid, 0))
                                            if uev is not None:
                                                owner_wait_evs.append(uev)
                            is_owned_by_self = self_cnt is not None and (
                                any(rc is self_cnt for rc in h.owner_cnts)
                                or (h.owner_guard is not None and h.owner_guard.bound_cnt is self_cnt)
                            )
                            if own_rc < 1:
                                if is_owned_by_self:
                                    src_own = h.resolve_live_tensors()
                                    if src_own is not None:
                                        own_pv: list[int] = []
                                        any_ok = False
                                        for idx_o, t_o in enumerate(src_own):
                                            if t_o is None or not t_o.is_cuda:
                                                own_pv.append(-1)
                                                continue
                                            fv_o = h.fwd_vers[idx_o] if idx_o < len(h.fwd_vers) else -1
                                            cv_o = _safe_tensor_version(t_o)
                                            if fv_o >= 0 and cv_o != fv_o:
                                                own_pv.append(-2)
                                            else:
                                                own_pv.append(cv_o)
                                                if cv_o >= 0:
                                                    any_ok = True
                                        h.post_bump_vers = own_pv
                                        if any_ok:
                                            own_first_holders.append(h)
                                continue
                            if is_owned_by_self:
                                continue
                        if _snapshot_single_holder(h, cur_dev_idx, self_cap_dev, owner_wait_evs):
                            track_bump.append(h)
                return track_bump, own_first_holders

            def _flush_pending_bumps() -> None:
                """Apply any C-level bump/version-probe readings to holders (under ``snap_lock``, P0 #2 + P1 #2)."""
                pending = state["pending_bumps"]
                while pending:
                    check_slots, n_struct, do_confirm, res = pending.pop(0)
                    n_all = len(check_slots)
                    bv_b = int(res[0])
                    t_bs = res[1 : 1 + n_all]
                    off1 = 1 + n_all + 1  # skip bv.zero_() return value
                    bv_a1 = int(res[off1])
                    t_a1s = res[off1 + 1 : off1 + 1 + n_all]
                    if do_confirm:
                        off2 = off1 + 1 + n_all + 1  # skip 2nd bv.zero_() return value
                        bv_a2 = int(res[off2])
                        t_a2s = res[off2 + 1 : off2 + 1 + n_all]
                        bv_clean = (bv_a1 == bv_b + 1) and (bv_a2 == bv_a1 + 1)
                    else:
                        bv_a2 = bv_a1
                        t_a2s = t_a1s
                        bv_clean = bv_a1 == bv_b + 1

                    for k, (h, idx, _t_live) in enumerate(check_slots):
                        pb = h.post_bump_vers
                        if pb is None or idx >= len(pb) or pb[idx] < 0:
                            continue
                        exp0 = pb[idx]
                        tb = int(t_bs[k])
                        ta1 = int(t_a1s[k])
                        if tb != exp0:
                            # Eager increment occurred BEFORE bv.zero_() -> fail closed!
                            pb[idx] = -2
                            continue
                        if k < n_struct:
                            if bv_clean and ta1 == tb + 1 and ((not do_confirm) or (int(t_a2s[k]) == ta1 + 1)):
                                pb[idx] = int(t_a2s[k]) if do_confirm else ta1
                                h.graph_bumped = True
                            else:
                                pb[idx] = -2
                        else:
                            ta2 = int(t_a2s[k])
                            if (
                                bv_clean
                                and tb == bv_b
                                and ta1 == bv_a1
                                and ta2 == bv_a2
                                and ta1 == tb + 1
                                and ta2 == ta1 + 1
                            ):
                                # Proven identical C++ VariableVersion counter across two atomic bumps!
                                pb[idx] = ta2
                                h.graph_bumped = True
                            elif ta1 != tb or ta2 != tb:
                                # Concurrent independent eager increment during bump -> fail closed!
                                pb[idx] = -2

            state["flush_pending_bumps"] = _flush_pending_bumps

            def _bump_and_attribute_graph_targets(
                graph_obj: Any,
                all_track: list[Any],
                replay_ev: Any = None,
            ) -> None:
                gid = id(graph_obj)
                is_registered = False
                views_snapshot: list[Tuple[Any, ...]] = []
                rc = 0
                unreg_snapshot: list[list[Any]] = []
                with state["lock"]:
                    entry = state["graph_records"].get(gid)
                    if entry is not None:
                        if entry[0]() is graph_obj:
                            is_registered = True
                            entry[3][0] += 1
                            rc = entry[3][0]
                            if replay_ev is not None and len(entry) > 6:
                                entry[6][0] = replay_ev
                            views_snapshot = list(entry[1])
                        else:
                            state["graph_records"].pop(gid, None)
                    if not is_registered:
                        u_entry = state["unreg_graph_replays"].get(gid)
                        if u_entry is None or u_entry[0]() is not graph_obj:
                            try:
                                ug_ref = weakref.ref(graph_obj, lambda r, k=gid: _evict_unreg_graph(k, r))
                            except TypeError:
                                ug_ref = None
                            rc = 1
                            if ug_ref is not None:
                                state["unreg_graph_replays"][gid] = (ug_ref, [1], [replay_ev])
                        else:
                            u_entry[1][0] += 1
                            rc = u_entry[1][0]
                            if replay_ev is not None and len(u_entry) > 2:
                                u_entry[2][0] = replay_ev
                        _trip_unreg_guards_for(gid, rc)
                        unreg_snapshot = list(state["unreg_bump_views"])

                # Collect unique live tracked slots and fail closed any slot eagerly mutated before bumping.
                live_slots: list[Tuple[Any, int, Tensor]] = []
                seen_h: set[int] = set()
                for h in all_track:
                    hid = id(h)
                    if hid in seen_h or h.evicted or h.post_bump_vers is None:
                        continue
                    seen_h.add(hid)
                    src_cur = h.resolve_live_tensors()
                    if src_cur is None or len(src_cur) != len(h.post_bump_vers):
                        continue
                    for idx, t_live in enumerate(src_cur):
                        if t_live is None or h.post_bump_vers[idx] < 0:
                            continue
                        cur_v = _safe_tensor_version(t_live)
                        if cur_v != h.post_bump_vers[idx]:
                            h.post_bump_vers[idx] = -2
                        else:
                            live_slots.append((h, idx, t_live))

                pending_bumps = state["pending_bumps"]

                def _bump_one_bv(bv: Tensor, t_weak: Any) -> None:
                    if not live_slots:
                        bv.zero_()
                        return
                    v0_bv = int(_TENSOR_VER_GET(bv))
                    v_owner = t_weak() if t_weak is not None else None
                    struct_slots: list[Tuple[Any, int, Tensor]] = []
                    cand_slots: list[Tuple[Any, int, Tensor]] = []
                    for slot in live_slots:
                        h_s, idx_s, t_s = slot
                        pb_s = h_s.post_bump_vers
                        if pb_s is None or idx_s >= len(pb_s) or pb_s[idx_s] < 0:
                            continue
                        if v_owner is not None and _shares_version_counter(t_s, v_owner):
                            struct_slots.append(slot)
                        elif pb_s[idx_s] == v0_bv:
                            # P1 #2b: Do NOT filter by storage equality so a=x.detach(); a.set_(other_storage) matches!
                            cand_slots.append(slot)
                    if not struct_slots and not cand_slots:
                        bv.zero_()
                        return
                    check_slots = struct_slots + cand_slots
                    n_struct = len(struct_slots)
                    do_confirm = len(cand_slots) > 0
                    bv_get = functools.partial(_TENSOR_VER_GET, bv)
                    slot_gets = [functools.partial(_TENSOR_VER_GET, t_s) for (_, _, t_s) in check_slots]
                    c_ops: list[Any] = [bv_get, *slot_gets, bv.zero_, bv_get, *slot_gets]
                    if do_confirm:
                        c_ops.extend((bv.zero_, bv_get, *slot_gets))
                    # Single C-builtin line: zero Python frame/line boundaries between bv.zero_() and publishing!
                    pending_bumps.append((check_slots, n_struct, do_confirm, tuple(map(_OP_CALL, c_ops))))

                if is_registered:
                    with torch.inference_mode(False), torch.no_grad():
                        for v_item in views_snapshot:
                            bv, is_fresh, cap_ver = v_item[0], v_item[1], v_item[2]
                            t_weak = v_item[4] if len(v_item) > 4 else None
                            try:
                                v0 = int(_TENSOR_VER_GET(bv))
                                if is_fresh and rc == 1 and v0 == cap_ver:
                                    continue
                                _bump_one_bv(bv, t_weak)
                            except Exception:
                                pass
                            _flush_pending_bumps()
                elif unreg_snapshot:
                    with torch.inference_mode(False), torch.no_grad():
                        for rec in unreg_snapshot:
                            (
                                bv,
                                is_fresh,
                                cap_ver,
                                _st_key,
                                t_dev,
                                _t_stream,
                                u_snap,
                                detached,
                                _tid,
                                t_weak,
                                _cid,
                                not_owner,
                                cap_closed,
                            ) = rec
                            try:
                                # P0 #13: While this unregistered capture is still open, no replaying graph can own it.
                                if not cap_closed and _t_stream is not None:
                                    still_open = (
                                        _cuda_stream_capture_id(_t_stream) == _cid
                                        if _cid > 0
                                        else _is_raw_stream_capturing(t_dev, _t_stream)
                                    )
                                    if still_open:
                                        not_owner.add(gid)
                                        u_snap[gid] = rc
                                        continue
                                    rec[12] = True
                                if gid in not_owner:
                                    continue
                                delta = rc - u_snap.get(gid, 0)
                                v0 = int(_TENSOR_VER_GET(bv))
                                if is_fresh and delta <= 1 and v0 == cap_ver:
                                    continue
                                _bump_one_bv(bv, t_weak)
                                if not detached:
                                    with state["lock"]:
                                        zero_st = state["zero_storages"].get(t_dev)
                                    if zero_st is None and not _is_cuda_stream_capturing(torch.device("cuda", t_dev)):
                                        zero_st = torch.empty(
                                            (0,), dtype=torch.uint8, device=torch.device("cuda", t_dev)
                                        ).untyped_storage()
                                        with state["lock"]:
                                            zero_st = state["zero_storages"].setdefault(t_dev, zero_st)
                                    if zero_st is not None:
                                        try:
                                            vh = bv.detach()
                                            vh.set_(zero_st, 0, (0,), (1,))
                                            rec[0] = vh
                                            rec[7] = True
                                        except Exception:
                                            pass
                            except Exception:
                                pass
                            _flush_pending_bumps()

                # Final verification: fail closed any live slot whose version drifted due to extraneous eager writes.
                for h_s, idx_s, t_s in live_slots:
                    pb_s = h_s.post_bump_vers
                    if pb_s is not None and idx_s < len(pb_s) and pb_s[idx_s] >= 0:
                        if _safe_tensor_version(t_s) != pb_s[idx_s]:
                            pb_s[idx_s] = -2

            def _make_capture_begin(orig_begin: Any) -> Any:
                def _wrapped_capture_begin(self, *args: Any, **kwargs: Any):
                    pre_dev = torch.cuda.current_device()
                    with state["lock"]:
                        has_zero = pre_dev in state["zero_storages"]
                        has_snap_s = pre_dev in state["snap_streams"]
                    if not has_zero:
                        with torch.inference_mode(False), torch.no_grad():
                            zero_st = torch.empty(
                                (0,), dtype=torch.uint8, device=torch.device("cuda", pre_dev)
                            ).untyped_storage()
                        with state["lock"]:
                            state["zero_storages"].setdefault(pre_dev, zero_st)
                    if not has_snap_s:
                        try:
                            _get_non_capturing_snap_stream(pre_dev)
                        except Exception:
                            pass
                    # P0 #6: Hold snap_lock atomically across producer-event pre-recording, orig_begin,
                    # and graph_records publication so no eager forward can slip into the gap before capture!
                    with state["snap_lock"]:
                        state["pre_cap_depth"][0] += 1
                        try:
                            if state["live_eager_holders"]:
                                try:
                                    pre_s_obj = torch.cuda.current_stream(pre_dev)
                                    ev_by_stream: Dict[Tuple[int, int], Any] = {}
                                    for ref in state["live_eager_holders"]:
                                        h_pre = ref()
                                        if h_pre is None or h_pre.evicted:
                                            continue
                                        if h_pre.snap_bundle is not None:
                                            ev_snap = h_pre.snap_bundle[1].get(pre_dev)
                                            if ev_snap is not None:
                                                try:
                                                    pre_s_obj.wait_event(ev_snap)
                                                except Exception:
                                                    pass
                                        if h_pre.fwd_ev is None and h_pre.fwd_stream is not None:
                                            fs_dev, fs_raw, fs_obj = h_pre.fwd_stream
                                            s_key = (fs_dev, fs_raw)
                                            ev_pre = ev_by_stream.get(s_key)
                                            if ev_pre is None:
                                                if not _is_raw_stream_capturing(fs_dev, fs_raw):
                                                    prod_s = (
                                                        fs_obj
                                                        if fs_obj is not None
                                                        else torch.cuda.default_stream(fs_dev)
                                                    )
                                                    ev_pre = torch.cuda.Event()
                                                    ev_pre.record(prod_s)
                                                    ev_by_stream[s_key] = ev_pre
                                            if ev_pre is not None:
                                                h_pre.fwd_ev = ev_pre
                                except Exception:
                                    pass
                            ret = orig_begin(self, *args, **kwargs)
                        finally:
                            state["pre_cap_depth"][0] -= 1
                        cur_dev = torch.cuda.current_device()
                        cur_stream = int(torch.cuda.current_stream(cur_dev).cuda_stream)
                        cap_id = _cuda_stream_capture_id(cur_stream)
                        gid = id(self)
                        try:
                            g_ref = weakref.ref(self, lambda r, k=gid: _evict_record(k, r))
                        except TypeError:
                            g_ref = None
                        if g_ref is not None:
                            stack = getattr(state["tls"], "stack", None)
                            if stack is None:
                                stack = []
                                state["tls"].stack = stack
                            with state["lock"]:
                                active_tokens = state["active_tokens"]
                                if stack:
                                    stack[:] = [it for it in stack if it[3] in active_tokens and it[0]() is not None]
                                state["next_token"] += 1
                                cap_token = state["next_token"]
                                active_tokens.add(cap_token)
                                state["graph_token"][gid] = cap_token
                                state["graph_stream"][gid] = (cur_dev, cur_stream)
                                state["graph_cap_dev"][gid] = cur_dev
                                state["graph_pinned_snaps"].pop(gid, None)
                                state["graph_pinned_wait_evs"].pop(gid, None)
                                if cap_id > 0:
                                    state["cap_id_to_graph"][cap_id] = g_ref
                                    state["graph_cap_id"][gid] = cap_id
                                dev_list = state["active_by_dev"].setdefault(cur_dev, [])
                                dev_list.append((g_ref, cur_stream, cap_token))
                                replay_cnt = [0]
                                last_ev = [None]
                                state["cnt_to_ev"][id(replay_cnt)] = last_ev
                                state["graph_records"][gid] = (g_ref, [], {}, replay_cnt, set(), {}, last_ev)
                            stack.append((g_ref, cur_dev, cur_stream, cap_token))
                    return ret
                return _wrapped_capture_begin

            def _retire_capture(
                graph_obj: Any,
                *,
                finalize_versions: bool,
                pre_dev: Optional[int] = None,
                pre_stream: Optional[int] = None,
                pre_cap_id: int = 0,
                pre_end_vers: Optional[Dict[int, int]] = None,
            ) -> None:
                gid = id(graph_obj)
                removed_dev: Optional[int] = None
                stack = getattr(state["tls"], "stack", None)
                if stack:
                    stack[:] = [it for it in stack if it[0]() is not None]
                    for i in range(len(stack) - 1, -1, -1):
                        if stack[i][0]() is graph_obj:
                            removed_dev = stack[i][1]
                            stack.pop(i)
                            break
                with state["lock"]:
                    tok = state["graph_token"].pop(gid, None)
                    cap_loc_old = state["graph_stream"].pop(gid, None)
                    cid_old = state["graph_cap_id"].pop(gid, None)
                    if cid_old is not None:
                        state["cap_id_to_graph"].pop(cid_old, None)
                    if tok is not None:
                        state["active_tokens"].discard(tok)
                    if removed_dev is not None:
                        dev_list = state["active_by_dev"].get(removed_dev)
                        if dev_list:
                            dev_list[:] = [it for it in dev_list if it[0]() is not None]
                            for i in range(len(dev_list) - 1, -1, -1):
                                if dev_list[i][0]() is graph_obj:
                                    state["active_tokens"].discard(dev_list[i][2])
                                    dev_list.pop(i)
                                    break
                            if not dev_list:
                                state["active_by_dev"].pop(removed_dev, None)
                    else:
                        for d_key, dev_list in list(state["active_by_dev"].items()):
                            for i in range(len(dev_list) - 1, -1, -1):
                                cand_g = dev_list[i][0]()
                                if cand_g is None or cand_g is graph_obj:
                                    state["active_tokens"].discard(dev_list[i][2])
                                    dev_list.pop(i)
                            if not dev_list:
                                state["active_by_dev"].pop(d_key, None)

                    eff_cid = pre_cap_id if pre_cap_id > 0 else (cid_old or 0)
                    eff_dev = pre_dev if pre_dev is not None else (cap_loc_old[0] if cap_loc_old is not None else removed_dev)
                    eff_stream = pre_stream if pre_stream is not None else (cap_loc_old[1] if cap_loc_old is not None else None)

                    matched_views: list[list[Any]] = []
                    matched_guards: list[Any] = []
                    matched_pinned: list[Tuple[Tensor, ...]] = []
                    matched_wait_evs: list[Tuple[int, Any]] = []
                    if eff_cid > 0 or (eff_dev is not None and eff_stream is not None):
                        rem_views = []
                        for rec in state["unreg_bump_views"]:
                            rec_cid = rec[10]
                            is_match = (
                                (eff_cid > 0 and rec_cid == eff_cid)
                                or (
                                    rec_cid == 0
                                    and eff_dev is not None
                                    and eff_stream is not None
                                    and rec[4] == eff_dev
                                    and rec[5] == eff_stream
                                )
                            )
                            if is_match:
                                matched_views.append(rec)
                            else:
                                rem_views.append(rec)
                        state["unreg_bump_views"][:] = rem_views
                        rem_guards = []
                        for g_dev, g_stream, g_cid, g_wref in state["unreg_guards"]:
                            g_obj = g_wref()
                            if g_obj is None:
                                continue
                            is_match = (
                                (eff_cid > 0 and g_cid == eff_cid)
                                or (
                                    g_cid == 0
                                    and eff_dev is not None
                                    and eff_stream is not None
                                    and g_dev == eff_dev
                                    and g_stream == eff_stream
                                )
                            )
                            if is_match:
                                matched_guards.append(g_obj)
                            else:
                                rem_guards.append((g_dev, g_stream, g_cid, g_wref))
                        state["unreg_guards"][:] = rem_guards
                        rem_pinned = []
                        for p_dev, p_stream, p_cid, p_tup in state.setdefault("unreg_pinned_snaps", []):
                            is_match = (
                                (eff_cid > 0 and p_cid == eff_cid)
                                or (
                                    p_cid == 0
                                    and eff_dev is not None
                                    and eff_stream is not None
                                    and p_dev == eff_dev
                                    and p_stream == eff_stream
                                )
                            )
                            if is_match:
                                matched_pinned.append(p_tup)
                            else:
                                rem_pinned.append((p_dev, p_stream, p_cid, p_tup))
                        state["unreg_pinned_snaps"][:] = rem_pinned
                        rem_wevs = []
                        for w_dev, w_stream, w_cid, w_items in state.setdefault("unreg_pinned_wait_evs", []):
                            is_match = (
                                (eff_cid > 0 and w_cid == eff_cid)
                                or (
                                    w_cid == 0
                                    and eff_dev is not None
                                    and eff_stream is not None
                                    and w_dev == eff_dev
                                    and w_stream == eff_stream
                                )
                            )
                            if is_match:
                                matched_wait_evs.extend(w_items)
                            else:
                                rem_wevs.append((w_dev, w_stream, w_cid, w_items))
                        state["unreg_pinned_wait_evs"][:] = rem_wevs

                    if not finalize_versions:
                        state["graph_pinned_snaps"].pop(gid, None)
                        state["graph_pinned_wait_evs"].pop(gid, None)
                    else:
                        if matched_pinned:
                            state["graph_pinned_snaps"].setdefault(gid, []).extend(matched_pinned)
                        if matched_wait_evs:
                            state["graph_pinned_wait_evs"].setdefault(gid, []).extend(matched_wait_evs)

                    entry = state["graph_records"].get(gid)
                    if entry is not None and entry[0]() is graph_obj:
                        bump_views = entry[1]
                        replay_cnt = entry[3]
                        if finalize_versions:
                            for rec in matched_views:
                                bv_u, is_fresh_u, st_u, tw_u = rec[0], rec[1], rec[3], rec[9]
                                # P0 #12: Use pre-orig_end sampled version so post-capture eager mutations are NEVER absorbed!
                                v_now = (
                                    pre_end_vers[id(bv_u)]
                                    if (pre_end_vers is not None and id(bv_u) in pre_end_vers)
                                    else rec[2]
                                )
                                bump_views.append((bv_u, is_fresh_u, v_now, st_u, tw_u))
                            for g_obj in matched_guards:
                                g_obj.bound_cnt = replay_cnt
                            for idx_e, item_e in enumerate(bump_views):
                                bv_e, is_fresh_e = item_e[0], item_e[1]
                                st_e = item_e[3] if len(item_e) > 3 else None
                                tw_e = item_e[4] if len(item_e) > 4 else None
                                v_e = (
                                    pre_end_vers[id(bv_e)]
                                    if (pre_end_vers is not None and id(bv_e) in pre_end_vers)
                                    else item_e[2]
                                )
                                bump_views[idx_e] = (bv_e, is_fresh_e, v_e, st_e, tw_e)
                    elif finalize_versions and (matched_views or matched_guards or matched_pinned or matched_wait_evs):
                        try:
                            g_ref = weakref.ref(graph_obj, lambda r, k=gid: _evict_record(k, r))
                        except TypeError:
                            g_ref = None
                        if g_ref is not None:
                            promoted_views: list[Tuple[Any, ...]] = []
                            for rec in matched_views:
                                bv_u, is_fresh_u, st_u, tw_u = rec[0], rec[1], rec[3], rec[9]
                                v_now = (
                                    pre_end_vers[id(bv_u)]
                                    if (pre_end_vers is not None and id(bv_u) in pre_end_vers)
                                    else rec[2]
                                )
                                promoted_views.append((bv_u, is_fresh_u, v_now, st_u, tw_u))
                            replay_cnt = [0]
                            last_ev = [None]
                            state["cnt_to_ev"][id(replay_cnt)] = last_ev
                            if eff_dev is not None:
                                state["graph_cap_dev"][gid] = eff_dev
                            state["graph_records"][gid] = (g_ref, promoted_views, {}, replay_cnt, set(), {}, last_ev)
                            for g_obj in matched_guards:
                                g_obj.bound_cnt = replay_cnt

            def _make_capture_end(orig_end: Any) -> Any:
                def _wrapped_capture_end(self, *args: Any, **kwargs: Any):
                    pre_end_dev: Optional[int] = None
                    pre_end_stream: Optional[int] = None
                    pre_end_cid: int = 0
                    try:
                        pre_end_dev = torch.cuda.current_device()
                        pre_end_stream = int(torch.cuda.current_stream(pre_end_dev).cuda_stream)
                        pre_end_cid = _cuda_stream_capture_id(pre_end_stream)
                    except Exception:
                        pass
                    # P0 #12: Sample capture-final versions BEFORE orig_end so eager mutations after orig_end
                    # (before _retire_capture runs) are NEVER absorbed into cap_ver!
                    pre_end_vers: Dict[int, int] = {}
                    gid = id(self)
                    with state["lock"]:
                        entry_pre = state["graph_records"].get(gid)
                        if entry_pre is not None and entry_pre[0]() is self:
                            for item_e in entry_pre[1]:
                                bv_e = item_e[0]
                                try:
                                    pre_end_vers[id(bv_e)] = int(_TENSOR_VER_GET(bv_e))
                                except Exception:
                                    pass
                        cid_old_pre = state["graph_cap_id"].get(gid)
                        cap_loc_pre = state["graph_stream"].get(gid)
                        eff_cid_pre = pre_end_cid if pre_end_cid > 0 else (cid_old_pre or 0)
                        eff_dev_pre = pre_end_dev if pre_end_dev is not None else (cap_loc_pre[0] if cap_loc_pre is not None else None)
                        eff_stream_pre = pre_end_stream if pre_end_stream is not None else (cap_loc_pre[1] if cap_loc_pre is not None else None)
                        if eff_cid_pre > 0 or (eff_dev_pre is not None and eff_stream_pre is not None):
                            for rec in state["unreg_bump_views"]:
                                rec_cid = rec[10]
                                is_match = (
                                    (eff_cid_pre > 0 and rec_cid == eff_cid_pre)
                                    or (
                                        rec_cid == 0
                                        and eff_dev_pre is not None
                                        and eff_stream_pre is not None
                                        and rec[4] == eff_dev_pre
                                        and rec[5] == eff_stream_pre
                                    )
                                )
                                if is_match:
                                    bv_u = rec[0]
                                    try:
                                        pre_end_vers[id(bv_u)] = int(_TENSOR_VER_GET(bv_u))
                                    except Exception:
                                        pass
                    try:
                        ret = orig_end(self, *args, **kwargs)
                    except BaseException as exc:
                        if isinstance(exc, TypeError) and (args or kwargs):
                            raise
                        with state["lock"]:
                            cap_loc = state["graph_stream"].get(id(self))
                        still_capturing = False
                        if cap_loc is not None:
                            still_capturing = _is_raw_stream_capturing(cap_loc[0], cap_loc[1])
                        else:
                            try:
                                still_capturing = bool(torch.cuda.is_current_stream_capturing())
                            except Exception:
                                pass
                        if still_capturing:
                            raise
                        _retire_capture(
                            self,
                            finalize_versions=False,
                            pre_dev=pre_end_dev,
                            pre_stream=pre_end_stream,
                            pre_cap_id=pre_end_cid,
                        )
                        raise
                    _retire_capture(
                        self,
                        finalize_versions=True,
                        pre_dev=pre_end_dev,
                        pre_stream=pre_end_stream,
                        pre_cap_id=pre_end_cid,
                        pre_end_vers=pre_end_vers,
                    )
                    return ret
                return _wrapped_capture_end

            def _prepare_graph_pins_for_replay(
                graph_obj: Any, gid: int, cur_dev_idx: int, ev_dev_idx: int
            ) -> list[Any]:
                """Wait pinned snapshot events on the replay stream (P0 #14) and record_stream pinned buffers (P0 #17)."""
                ext_storages: list[Any] = []
                wait_evs: list[Tuple[int, Any]] = []
                pinned_tups: list[Tuple[Tensor, ...]] = []
                with state["lock"]:
                    is_reg = gid in state["graph_records"] and state["graph_records"][gid][0]() is graph_obj
                    w_list = state["graph_pinned_wait_evs"].get(gid)
                    if w_list:
                        still_pending: list[Tuple[int, Any]] = []
                        for ev_d, ev_obj in w_list:
                            done = False
                            try:
                                done = bool(ev_obj.query())
                            except Exception:
                                done = True
                            if not done:
                                still_pending.append((ev_d, ev_obj))
                                wait_evs.append((ev_d, ev_obj))
                        if still_pending:
                            w_list[:] = still_pending
                        else:
                            state["graph_pinned_wait_evs"].pop(gid, None)
                    p_list = state["graph_pinned_snaps"].get(gid)
                    if p_list:
                        pinned_tups.extend(p_list)
                    if not is_reg:
                        if state["unreg_pinned_wait_evs"]:
                            kept_uw: list[Any] = []
                            for w_dev, w_stream, w_cid, w_items in state["unreg_pinned_wait_evs"]:
                                rem_items = []
                                for ev_d, ev_obj in w_items:
                                    done = False
                                    try:
                                        done = bool(ev_obj.query())
                                    except Exception:
                                        done = True
                                    if not done:
                                        rem_items.append((ev_d, ev_obj))
                                        wait_evs.append((ev_d, ev_obj))
                                if rem_items:
                                    kept_uw.append((w_dev, w_stream, w_cid, tuple(rem_items)))
                            state["unreg_pinned_wait_evs"][:] = kept_uw
                        if state["unreg_pinned_snaps"]:
                            for _, _, _, p_tup in state["unreg_pinned_snaps"]:
                                pinned_tups.append(p_tup)
                # P0 #14: Order current replay stream T after any pending snapshot clones from capture time!
                for ev_d, ev_obj in wait_evs:
                    try:
                        if not _is_cuda_stream_capturing(torch.device("cuda", ev_d)):
                            torch.cuda.current_stream(ev_d).wait_event(ev_obj)
                    except Exception:
                        pass
                    if cur_dev_idx != ev_d:
                        try:
                            if not _is_cuda_stream_capturing(torch.device("cuda", cur_dev_idx)):
                                torch.cuda.current_stream(cur_dev_idx).wait_event(ev_obj)
                        except Exception:
                            pass
                    if ev_dev_idx != ev_d and ev_dev_idx != cur_dev_idx:
                        try:
                            if not _is_cuda_stream_capturing(torch.device("cuda", ev_dev_idx)):
                                torch.cuda.current_stream(ev_dev_idx).wait_event(ev_obj)
                        except Exception:
                            pass
                # P0 #17: Protect all pinned buffers on the replay stream T so immediate reset()/GC cannot free them early!
                for p_tup in pinned_tups:
                    for t_pin in p_tup:
                        if t_pin is None or not t_pin.is_cuda:
                            continue
                        rs_ok = False
                        try:
                            t_pin.record_stream(torch.cuda.current_stream(t_pin.device))
                            rs_ok = True
                        except Exception:
                            rs_ok = False
                        is_res = False
                        if rs_ok:
                            try:
                                is_res = bool(t_pin.untyped_storage().resizable())
                            except Exception:
                                is_res = False
                        if not rs_ok or not is_res:
                            try:
                                ext_storages.append(t_pin.untyped_storage())
                            except Exception:
                                ext_storages.append(t_pin.detach())
                return ext_storages

            def _make_replay(orig_replay: Any) -> Any:
                def _wrapped_replay(self, *args: Any, **kwargs: Any):
                    with state["snap_lock"]:
                        gid = id(self)
                        cur_dev_idx = _CUDA_GET_DEVICE()
                        with state["lock"]:
                            cap_dev = state.get("graph_cap_dev", {}).get(gid)
                        ev_dev_idx = cap_dev if cap_dev is not None else cur_dev_idx
                        replay_s_cur: Any = None
                        replay_s_cap: Any = None
                        try:
                            replay_s_cur = torch.cuda.current_stream(cur_dev_idx)
                            replay_s_cap = (
                                torch.cuda.current_stream(ev_dev_idx)
                                if ev_dev_idx != cur_dev_idx
                                else replay_s_cur
                            )
                        except Exception:
                            pass
                        extra_track: list[Any] = []
                        replay_entry = (extra_track, cur_dev_idx, replay_s_cur, ev_dev_idx, replay_s_cap)
                        state["pre_replay_stack"].append(replay_entry)
                        ext_pin_storages: list[Any] = []
                        try:
                            _prune_pending_event_releases()
                            track_bump, own_first_holders = _snapshot_live_eager_holders(self)
                            _clear_all_subscribers()
                            ext_pin_storages = _prepare_graph_pins_for_replay(self, gid, cur_dev_idx, ev_dev_idx)
                            ret = orig_replay(self, *args, **kwargs)
                        finally:
                            stack = state["pre_replay_stack"]
                            if stack and stack[-1] is replay_entry:
                                stack.pop()
                            else:
                                try:
                                    stack.remove(replay_entry)
                                except ValueError:
                                    pass
                        replay_ev: Any = None
                        try:
                            with _maybe_cuda_device(torch.device("cuda", ev_dev_idx)):
                                replay_ev = torch.cuda.Event()
                                replay_ev.record(torch.cuda.current_stream(ev_dev_idx))
                        except Exception:
                            replay_ev = None
                        if ext_pin_storages and replay_ev is not None:
                            for st_ext in ext_pin_storages:
                                _keep_alive_until_event(st_ext, replay_ev)
                        with state["lock"]:
                            state["replay_gen"][0] += 1
                        _clear_all_subscribers()
                        all_track = track_bump + own_first_holders + extra_track
                        _bump_and_attribute_graph_targets(self, all_track, replay_ev=replay_ev)
                    return ret
                return _wrapped_replay

            def _make_reset(orig_reset: Any) -> Any:
                def _wrapped_reset(self, *args: Any, **kwargs: Any):
                    ret = orig_reset(self, *args, **kwargs)
                    gid = id(self)
                    with state["lock"]:
                        entry = state["graph_records"].get(gid)
                        if entry is not None and entry[0]() is self:
                            state["graph_records"].pop(gid, None)
                            state["cnt_to_ev"].pop(id(entry[3]), None)
                        state["graph_pinned_snaps"].pop(gid, None)
                        state["graph_pinned_wait_evs"].pop(gid, None)
                        cid_old = state["graph_cap_id"].pop(gid, None)
                        state["graph_cap_dev"].pop(gid, None)
                        if cid_old is not None:
                            state["cap_id_to_graph"].pop(cid_old, None)
                        u_entry = state["unreg_graph_replays"].get(gid)
                        if u_entry is not None and u_entry[0]() is self:
                            _trip_unreg_guards_for(gid, u_entry[1][0])
                            state["unreg_graph_replays"].pop(gid, None)
                    _prune_pending_event_releases()
                    return ret
                return _wrapped_reset

            def _patch_method_in_place(cls_obj: Any, attr_name: str, make_fn: Callable[[Any], Any]) -> None:
                raw = cls_obj.__dict__.get(attr_name, None)
                if raw is None:
                    raw = getattr(cls_obj, attr_name, None)
                if not callable(raw):
                    return
                if isinstance(raw, types.FunctionType):
                    saved_orig = types.FunctionType(
                        raw.__code__, raw.__globals__, raw.__name__, raw.__defaults__, raw.__closure__
                    )
                    saved_orig.__kwdefaults__ = raw.__kwdefaults__
                    wrapper = make_fn(saved_orig)
                    disp_key = f"_xllm_sm90_cg_dispatch_{attr_name}"
                    raw.__globals__[disp_key] = wrapper
                    n_free = len(raw.__closure__) if raw.__closure__ else 0
                    ns: Dict[str, Any] = {}
                    if n_free == 0:
                        exec(
                            f"def _stub(self, *args, **kwargs):\n    return {disp_key}(self, *args, **kwargs)\n",
                            ns,
                        )
                        stub_code = ns["_stub"].__code__
                    else:
                        cvars = ", ".join(f"_c{i}" for i in range(n_free))
                        inits = "\n".join(f"    _c{i} = None" for i in range(n_free))
                        exec(
                            f"def _mk():\n{inits}\n    def _stub(self, *args, **kwargs):\n"
                            f"        if False:\n            _ = ({cvars},)\n"
                            f"        return {disp_key}(self, *args, **kwargs)\n"
                            f"    return _stub\n",
                            ns,
                        )
                        stub_code = ns["_mk"]().__code__
                    raw.__code__ = stub_code
                    raw.__defaults__ = None
                    raw.__kwdefaults__ = None
                    raw.__wrapped__ = saved_orig
                    return
                setattr(cls_obj, attr_name, make_fn(raw))

            _patch_method_in_place(cg_cls, "capture_begin", _make_capture_begin)
            _patch_method_in_place(cg_cls, "capture_end", _make_capture_end)
            _patch_method_in_place(cg_cls, "replay", _make_replay)
            if callable(getattr(cg_cls, "reset", None)):
                _patch_method_in_place(cg_cls, "reset", _make_reset)
            cg_cls._xllm_sm90_replay_state = state  # type: ignore[attr-defined]
            cg_cls._xllm_sm90_replay_hooked = True  # type: ignore[attr-defined]

        with state["lock"]:
            state["clear_callbacks"].add(clear_sm90_act_qd_cache)
            replay_gen = state.setdefault("replay_gen", [0])
            pre_cap_depth = state.setdefault("pre_cap_depth", [0])
            snap_l = state.setdefault("snap_lock", threading.RLock())
            state.setdefault("cap_id_to_graph", {})
            state.setdefault("graph_cap_id", {})
            state.setdefault("graph_cap_dev", {})
            state.setdefault("cnt_to_ev", {})
            state.setdefault("unreg_bump_views", [])
            state.setdefault("unreg_guards", [])
            state.setdefault("unreg_graph_replays", {})
            state.setdefault("graph_pinned_snaps", {})
            state.setdefault("unreg_pinned_snaps", [])
            state.setdefault("graph_pinned_wait_evs", {})
            state.setdefault("unreg_pinned_wait_evs", [])
            state.setdefault("pending_event_releases", [])
            state.setdefault("pre_replay_stack", [])
            state.setdefault("pending_bumps", [])
            state.setdefault("snap_streams", {})
            state.setdefault("eager_lock", snap_l)
            state.setdefault("live_eager_holders", [])
            state.setdefault("eager_prune_thresh", [2048])
            if "prune_eager_holders" not in state:
                def _prune_eager_holders_fallback(st: Dict[str, Any] = state) -> None:
                    hl = st["live_eager_holders"]
                    if not isinstance(hl, list):
                        return
                    with st["snap_lock"]:
                        if len(hl) < st["eager_prune_thresh"][0]:
                            return
                        hl[:] = [r for r in hl if (h_c := r()) is not None and not h_c.evicted]
                        st["eager_prune_thresh"][0] = max(2048, len(hl) * 2)
                state["prune_eager_holders"] = _prune_eager_holders_fallback
        _CG_REPLAY_STATE = state
        _CG_ACTIVE_BY_DEV = state["active_by_dev"]
        _CG_REPLAY_GEN = replay_gen
        _CG_SNAP_LOCK = state["snap_lock"]
        _CG_EAGER_LOCK = state["eager_lock"]
        _CG_EAGER_HOLDERS = state["live_eager_holders"]
        _CG_EAGER_PRUNE = state["prune_eager_holders"]
        _CG_EAGER_PRUNE_THRESH = state["eager_prune_thresh"]
        _CG_PRE_CAP_DEPTH = pre_cap_depth
        _CG_PRE_REPLAY_STACK = state["pre_replay_stack"]
        _CG_FLUSH_PENDING_BUMPS = state.get("flush_pending_bumps")
        _CG_SNAPSHOT_PENDING_HOLDER = state.get("snapshot_pending_holder")


_install_cuda_graph_replay_hooks()
atexit.register(_cleanup_sm90_act_qd_cache_at_exit)


def _quant_dequant_e1_row_dedup(
    x_c: Tensor,
    owner_hint: Optional[Tensor] = None,
    *,
    return_boundary_flag: bool = False,
    flag_slot: Optional[Tensor] = None,
    _flag_trusted: bool = False,
    _trusted: bool = False,
    _dev_ready: bool = False,
    _is_capturing: Optional[bool] = None,
) -> Any:
    """Compute fresh ``quant_dequant_1x32_row_bf16(x_c)`` (cross-call caching disabled for cross-thread alias safety)."""
    if return_boundary_flag:
        flag = (
            flag_slot
            if flag_slot is not None
            else _alloc_boundary_flag(x_c.device, _dev_ready=_dev_ready, _is_capturing=_is_capturing)
        )
        return quant_dequant_1x32_row_bf16(
            x_c,
            _boundary_flag=flag,
            _flag_trusted=(_flag_trusted or flag_slot is None),
            _trusted=_trusted,
            _dev_ready=_dev_ready,
        ), flag
    return quant_dequant_1x32_row_bf16(x_c, _trusted=_trusted, _dev_ready=_dev_ready)


# =============================================================================
# Fast Single-Pass SM90 Autograd Paths (bf16 GEMM backend, zero sf_128x4 traffic)
# =============================================================================


def _reduce_grad_to_shape(grad: Tensor, target_shape: Tuple[int, ...]) -> Tensor:
    """Reduce broadcast upstream gradient to ``target_shape`` matching PyTorch ``AddBackward``."""
    if tuple(grad.shape) == target_shape:
        return grad
    g = grad
    extra_dims = g.ndim - len(target_shape)
    reduce_dims = list(range(extra_dims))
    for i, s in enumerate(target_shape):
        if s == 1 and int(g.shape[extra_dims + i]) != 1:
            reduce_dims.append(extra_dims + i)
    if reduce_dims:
        g = g.sum(dim=reduce_dims, keepdim=True)
    return g.reshape(target_shape)


def _mm_with_dtype(
    a: Tensor,
    b: Tensor,
    out_dtype: torch.dtype,
    *,
    _aligned: bool = False,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Execute dense GEMM, keeping fast BF16 cuBLAS for BF16 and exact IEEE FP32 for FP32/FP16."""
    if not _aligned:
        _require_aligned_tensor("a", a)
        _require_aligned_tensor("b", b)
    if out_dtype == torch.bfloat16:
        dev_type = "cuda" if a.is_cuda else a.device.type
        if torch.is_autocast_enabled(dev_type):
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                res = torch.mm(a, b, out=out) if out is not None else torch.mm(a, b)
        else:
            res = torch.mm(a, b, out=out) if out is not None else torch.mm(a, b)
        _record_graph_mutated_tensor(res, fresh=(out is None))
        return res
    if out_dtype == torch.float32:
        res = _mm_f32_exact(a, b, out=out)
    else:
        y_f32 = _mm_f32_exact(a, b)
        if out is not None:
            out.copy_(y_f32)
            res = out
        else:
            res = y_f32.to(out_dtype)
    _record_graph_mutated_tensor(res, fresh=(out is None))
    return res


class _Sm90Mxfp8LinearFunc(torch.autograd.Function):
    """Fused single-pass ``E == 1`` exact MXFP8 linear (``32x32`` or ``1x32`` weights, ``bf16`` backend).

    - Forward: ``quant_dequant_1x32_row_bf16(x)`` (scoped 1-slot dedup) @ ``w_fwd_hat^T`` (+ optional ``bias``)
    - Dgrad: ``quant_dequant_1x32_row_bf16(dy)`` @ ``w_dg_hat`` (cached when ``32x32``)
    - Wgrad: ``quant_dequant_1x32_col_bf16(dy)^T`` @ ``quant_dequant_1x32_col_bf16(x)``
    """

    @staticmethod
    def forward(
        ctx,
        x_in: Tensor,
        weight: Tensor,
        orig_x: Optional[Tensor],
        use_32x32_weights: bool,
        cache_mxfp8_weights: bool,
        bias: Optional[Tensor] = None,
    ) -> Tensor:
        _assert_supported_mxfp8_dtype("x", x_in)
        _assert_supported_mxfp8_dtype("weight", weight)
        _assert_same_device("x", x_in, "weight", weight)
        dev = x_in.device
        _require_mxfp8_triton_cuda(dev, "_Sm90Mxfp8LinearFunc")
        if bias is not None:
            _assert_supported_mxfp8_dtype("bias", bias)
            _assert_same_device("x", x_in, "bias", bias)
            _require_aligned_tensor("bias", bias)
        if x_in.ndim < 1:
            raise ValueError(f"Expected x.ndim >= 1, got shape {tuple(x_in.shape)}")
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
        orig_shape = tuple(x_in.shape)
        k = int(orig_shape[-1])
        n = int(weight.shape[0])
        if int(weight.shape[1]) != k:
            raise ValueError(
                f"Linear weight shape mismatch: x={orig_shape}, weight={tuple(weight.shape)}"
            )
        if k % MXFP8_BLOCK_SIZE != 0 or n % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"Linear dims ({n}, {k}) must be divisible by {MXFP8_BLOCK_SIZE}")
        m = int(orig_shape[0]) if x_in.ndim == 2 else int(math.prod(orig_shape[:-1]))
        x_dtype = x_in.dtype

        need_dx_fwd = bool(ctx.needs_input_grad[0])
        need_dw_fwd = bool(ctx.needs_input_grad[1])
        need_any_fwd = need_dx_fwd or need_dw_fwd
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        bwd_flags: Optional[Tensor] = None
        holder: Optional[_EagerSavedHolder] = None
        with snap_ctx:
            try:
                with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                    fwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                    in_flight_orig: Tuple[Optional[Tensor], ...] = (
                        (x_in, weight, bias) if bias is not None else (x_in, weight)
                    )
                    if fwd_capturing:
                        x_c = _to_contiguous_resolved(x_in)
                        x_2d = x_c if x_c.ndim == 2 else x_c.view(m, k)
                        w_in = _to_contiguous_resolved(weight)
                        # P0 #2: Capture private copies of saved caller inputs inside the graph so
                        # intermediate values overwritten later in the same graph are preserved!
                        if need_dw_fwd and x_2d.numel() > 0 and _shares_version_counter(x_2d, x_in):
                            x_2d = x_2d.clone()
                        if need_dx_fwd and w_in.numel() > 0 and _shares_version_counter(w_in, weight):
                            w_in = w_in.clone()
                        save_x: Optional[Tensor] = x_2d if need_dw_fwd else None
                        save_w: Optional[Tensor] = w_in if need_dx_fwd else None
                        w_ver = -1
                        can_cache = False
                    else:
                        if cache_mxfp8_weights and use_32x32_weights:
                            w_ver = _safe_tensor_version(weight)
                            can_cache = w_ver >= 0
                        else:
                            w_ver = -1
                            can_cache = False
                        # P0 #5 & #6: Register ALL forward inputs BEFORE normalizing non-contiguous operands
                        # so any replay during normalization or GEMM snapshots every operand consistently!
                        holder = _register_eager_saved_holder(
                            ctx,
                            in_flight_orig,
                            is_captured=False,
                            dev=dev,
                            keep_in_flight=True,
                        )
                    y_shape = (*orig_shape[:-1], n)
                    while True:
                        _fwd_rgen = _CG_REPLAY_GEN[0]
                        if fwd_capturing:
                            x_op = x_2d
                            w_op = w_in
                            bias_op = bias
                        else:
                            x_src = x_in
                            w_src = weight
                            bias_op = bias
                            if holder is not None and holder.snap_bundle is not None:
                                s_tup, s_evs = holder.snap_bundle
                                _wait_and_record_snap_events(s_evs, s_tup, dev)
                                if s_tup[0] is not None:
                                    x_src = s_tup[0]
                                if s_tup[1] is not None:
                                    w_src = s_tup[1]
                                    can_cache = False
                                    w_ver = -1
                                if bias is not None and len(s_tup) > 2 and s_tup[2] is not None:
                                    bias_op = s_tup[2]
                            x_c = _to_contiguous_resolved(x_src)
                            x_2d = x_c if x_c.ndim == 2 else x_c.view(m, k)
                            x_op = x_2d
                            w_op = _to_contiguous_resolved(w_src)
                        if not fwd_capturing and need_any_fwd:
                            flags = _alloc_boundary_flag(dev, 4, _dev_ready=True, _is_capturing=False)
                            flag_w, flag_x_slot, bwd_flags = flags[0:1], flags[1:2], flags[2:4]
                        elif can_cache:
                            flags = _alloc_boundary_flag(dev, 2, _dev_ready=True, _is_capturing=fwd_capturing)
                            flag_w, flag_x_slot = flags[0:1], flags[1:2]
                        else:
                            flag_w = _alloc_boundary_flag(dev, 1, _dev_ready=True, _is_capturing=fwd_capturing)
                            flag_x_slot = flag_w
                        w_hat = (
                            quant_dequant_32x32_bf16(w_op, _boundary_flag=flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            if use_32x32_weights
                            else quant_dequant_1x32_row_bf16(w_op, _boundary_flag=flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        )
                        x_hat, flag_x = _quant_dequant_e1_row_dedup(
                            x_op,
                            owner_hint=(orig_x if orig_x is not None else x_in),
                            return_boundary_flag=True,
                            flag_slot=flag_x_slot,
                            _flag_trusted=True,
                            _trusted=True,
                            _dev_ready=True,
                            _is_capturing=fwd_capturing,
                        )
                        if x_dtype == torch.bfloat16:
                            if len(y_shape) == 2:
                                if torch.is_autocast_enabled("cuda"):
                                    with torch.amp.autocast(device_type="cuda", enabled=False):
                                        y_2d = torch.mm(x_hat, w_hat.t())
                                else:
                                    y_2d = torch.mm(x_hat, w_hat.t())
                                out = y_2d
                            else:
                                out = torch.empty(y_shape, dtype=x_dtype, device=dev)
                                y_2d = out.view(m, n)
                                if torch.is_autocast_enabled("cuda"):
                                    with torch.amp.autocast(device_type="cuda", enabled=False):
                                        torch.mm(x_hat, w_hat.t(), out=y_2d)
                                else:
                                    torch.mm(x_hat, w_hat.t(), out=y_2d)
                        elif len(y_shape) == 2:
                            y_2d = _mm_with_dtype(x_hat, w_hat.t(), x_dtype, _aligned=True)
                            out = y_2d
                        else:
                            out = torch.empty(y_shape, dtype=x_dtype, device=dev)
                            y_2d = out.view(m, n)
                            _mm_with_dtype(x_hat, w_hat.t(), x_dtype, _aligned=True, out=y_2d)
                        _run_block_scaled_fallback_varlen_m(
                            y_2d,
                            a=x_op,
                            a_aux=None,
                            b=w_op,
                            b_sf=None,
                            cu_i32=None,
                            flag_a=flag_x,
                            flag_b=flag_w,
                            total_m=m,
                            n_out=n,
                            k_dim=k,
                            num_experts=1,
                            a_kind=1,
                            b_kind=(2 if use_32x32_weights else 3),
                            b_is_nk=True,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        del y_2d
                        if bias_op is not None:
                            out = out + bias_op
                        if fwd_capturing or _CG_REPLAY_GEN[0] == _fwd_rgen:
                            break
                if fwd_capturing:
                    _record_graph_mutated_tensor(out, fresh=True)
                    if save_x is not None and not _shares_version_counter(save_x, x_in):
                        _record_graph_mutated_tensor(save_x, fresh=True)
                    if save_w is not None and not _shares_version_counter(save_w, weight):
                        _record_graph_mutated_tensor(save_w, fresh=True)
                    ctx._cg_replay_cnts, ctx._cg_unreg_guard = _capture_replay_guard_state(dev)
                    ctx.save_for_backward(save_x, save_w)
                    ctx._cg_eager_holder = (
                        _register_eager_saved_holder(
                            ctx,
                            (save_x, save_w),
                            owner_cnts=ctx._cg_replay_cnts,
                            owner_guard=ctx._cg_unreg_guard,
                            is_captured=True,
                            dev=dev,
                        )
                        if need_any_fwd
                        else None
                    )
                else:
                    save_x = x_2d if need_dw_fwd else None
                    save_w = weight if need_dx_fwd else None
                    ctx._cg_replay_cnts = ()
                    ctx._cg_unreg_guard = None
                    ctx.save_for_backward(save_x, save_w)
                    if holder is not None:
                        if need_any_fwd:
                            holder.finalize_saved_slots((save_x, save_w), in_flight_orig)
                            _refresh_holder_pre_cap_ev(holder, dev)
                            _snapshot_holder_if_replay_pending(holder)
                            ctx._cg_eager_holder = holder
                        else:
                            holder.clear_refs()
                            ctx._cg_eager_holder = None
                    else:
                        ctx._cg_eager_holder = None
            except BaseException:
                if holder is not None:
                    holder.clear_refs()
                raise

        ctx.dev = dev
        ctx.m = m
        ctx.n = n
        ctx.w_dtype = weight.dtype
        ctx.orig_shape = orig_shape
        ctx.y_shape = y_shape
        ctx.x_dtype = x_dtype
        ctx.has_bias = bias is not None
        ctx.bias_shape = tuple(bias.shape) if bias is not None else ()
        ctx.bias_dtype = bias.dtype if bias is not None else x_dtype
        ctx.use_32x32_weights = bool(use_32x32_weights)
        ctx.w_version = w_ver
        ctx.cached_w_hat = w_hat if can_cache else None
        ctx.cached_w_flag = flag_w if can_cache else None
        ctx.bwd_flags = bwd_flags
        return out

    @staticmethod
    def backward(ctx, dy: Tensor):
        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
        dev = ctx.dev
        holder = getattr(ctx, "_cg_eager_holder", None)
        raw_x_2d, raw_weight = _unpack_saved_with_holder(ctx, holder, dev)
        x_dtype = ctx.x_dtype
        w_hat: Optional[Tensor] = ctx.cached_w_hat
        flag_w: Optional[Tensor] = ctx.cached_w_flag
        bwd_flags: Optional[Tensor] = getattr(ctx, "bwd_flags", None)
        ctx.cached_w_hat = None
        ctx.cached_w_flag = None
        ctx.bwd_flags = None

        if dy.device != dev:
            raise ValueError(f"Device mismatch: expected dy on {dev}, got {dy.device}")
        _assert_supported_mxfp8_dtype("dy", dy)
        _require_aligned_tensor("dy", dy)

        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        n_inputs = len(ctx.needs_input_grad)
        need_dbias = bool(ctx.has_bias and n_inputs > 5 and ctx.needs_input_grad[5])
        if not (need_dx or need_dw or need_dbias):
            _mark_holder_bwd_done(holder)
            return (None, None, None, None, None) if n_inputs == 5 else (None, None, None, None, None, None)

        dbias: Optional[Tensor] = None
        dx: Optional[Tensor] = None
        dw: Optional[Tensor] = None
        bwd_capturing = False
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        with snap_ctx:
            with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                bwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                if need_dbias:
                    db = _reduce_grad_to_shape(dy, ctx.bias_shape)
                    dbias = db if db.dtype == ctx.bias_dtype else db.to(dtype=ctx.bias_dtype)
                    if not (need_dx or need_dw) and (ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None):
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)

                if need_dx or need_dw:
                    dy_y = _reduce_grad_to_shape(dy, ctx.y_shape) if ctx.has_bias else dy
                    if ctx.has_bias and dy_y.dtype != x_dtype:
                        dy_y = dy_y.to(dtype=x_dtype)
                    dy_res = _to_contiguous_resolved(dy_y)
                    m = int(ctx.m)
                    n = int(ctx.n)
                    dy_c = dy_res if dy_res.ndim == 2 else dy_res.view(m, n)

                    # P0 #1: Guard live operand selection + backward GEMM under snap_lock with replay-epoch retry
                    # and re-check owner replay counts on EVERY iteration (entry and exit)!
                    while True:
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        _bwd_rgen = _CG_REPLAY_GEN[0]
                        x_2d, weight = _upgrade_bwd_operands_from_holder(
                            holder, (raw_x_2d, raw_weight), dev, bwd_capturing
                        )
                        cur_w_hat = w_hat
                        cur_flag_w = flag_w
                        if weight is not raw_weight:
                            cur_w_hat = None
                            cur_flag_w = None
                        if need_dw:
                            assert x_2d is not None
                            x_2d = _normalize_unpacked_saved(x_2d, dev)
                            if x_2d.ndim != 2:
                                x_2d = x_2d.view(m, int(x_2d.numel() // m) if m > 0 else int(x_2d.shape[-1]))
                        if cur_w_hat is not None:
                            if bwd_capturing or weight is None or _safe_tensor_version(weight) != ctx.w_version:
                                cur_w_hat = None
                                cur_flag_w = None
                        if need_dx:
                            assert weight is not None
                            weight = _normalize_unpacked_saved(weight, dev)

                        flags = (
                            bwd_flags
                            if (bwd_flags is not None and not bwd_capturing)
                            else _alloc_boundary_flag(dev, 2, _dev_ready=True, _is_capturing=bwd_capturing)
                        )
                        flag_dx, flag_dw = flags[0:1], flags[1:2]
                        dy_hat: Optional[Tensor] = (
                            quant_dequant_1x32_row_bf16(dy_c, _boundary_flag=flag_dx, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            if need_dx
                            else None
                        )
                        dy_col: Optional[Tensor] = (
                            quant_dequant_1x32_col_bf16(dy_c, _boundary_flag=flag_dw, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            if need_dw
                            else None
                        )

                        if need_dx:
                            assert dy_hat is not None and weight is not None
                            w_in = weight
                            if cur_w_hat is None or cur_flag_w is None:
                                cur_flag_w = flag_dx
                                cur_w_hat = (
                                    quant_dequant_32x32_bf16(w_in, _boundary_flag=cur_flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                    if ctx.use_32x32_weights
                                    else quant_dequant_1x32_col_bf16(w_in, _boundary_flag=cur_flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                )
                            if x_dtype == torch.bfloat16:
                                if torch.is_autocast_enabled("cuda"):
                                    with torch.amp.autocast(device_type="cuda", enabled=False):
                                        dx_2d = torch.mm(dy_hat, cur_w_hat)
                                else:
                                    dx_2d = torch.mm(dy_hat, cur_w_hat)
                            else:
                                dx_2d = _mm_with_dtype(dy_hat, cur_w_hat, x_dtype, _aligned=True)
                            _run_block_scaled_fallback_varlen_m(
                                dx_2d,
                                a=dy_c,
                                a_aux=None,
                                b=w_in,
                                b_sf=None,
                                cu_i32=None,
                                flag_a=flag_dx,
                                flag_b=cur_flag_w,
                                total_m=m,
                                n_out=int(w_in.shape[1]),
                                k_dim=n,
                                num_experts=1,
                                a_kind=1,
                                b_kind=(2 if ctx.use_32x32_weights else 3),
                                b_is_nk=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            dx = dx_2d if dx_2d.shape == ctx.orig_shape else dx_2d.view(ctx.orig_shape)
                        del dy_hat, cur_w_hat

                        if need_dw:
                            assert dy_col is not None and x_2d is not None
                            x_col = quant_dequant_1x32_col_bf16(x_2d, _boundary_flag=flag_dw, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            if ctx.w_dtype == torch.bfloat16:
                                if torch.is_autocast_enabled("cuda"):
                                    with torch.amp.autocast(device_type="cuda", enabled=False):
                                        dw = torch.mm(dy_col.t(), x_col)
                                else:
                                    dw = torch.mm(dy_col.t(), x_col)
                            else:
                                dw = _mm_with_dtype(dy_col.t(), x_col, ctx.w_dtype, _aligned=True)
                            _run_block_scaled_fallback_varlen_k(
                                dw,
                                a=dy_c,
                                a_aux=None,
                                b=x_2d,
                                b_aux=None,
                                cu_i32=None,
                                flag_a=flag_dw,
                                flag_b=flag_dw,
                                total_k=m,
                                m_out=n,
                                n_out=int(x_2d.shape[1]),
                                num_experts=1,
                                a_kind=1,
                                b_kind=1,
                                add_to_output=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            del dy_col, x_col
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        if bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                            break
                        w_hat = None
                        flag_w = None
                        bwd_flags = None
        if bwd_capturing:
            _record_graph_mutated_tensor(dx, fresh=True)
            _record_graph_mutated_tensor(dw, fresh=True)
            if dbias is not None and not _shares_version_counter(dbias, dy):
                _record_graph_mutated_tensor(dbias, fresh=True)
        _mark_holder_bwd_done(holder)

        if n_inputs == 5:
            return dx, dw, None, None, None
        return dx, dw, None, None, None, dbias


class _LinearFallbackMatmulFunc(torch.autograd.Function):
    """Exact IEEE-754 FP32 / non-TF32 fallback dense matmul ``X @ W^T`` with CUDAGraph & higher-order AD safety."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor) -> Tensor:
        _assert_same_device("x", x, "weight", weight)
        dev = x.device
        orig_shape = tuple(x.shape)
        k = int(orig_shape[-1])
        n = int(weight.shape[0])
        m = int(orig_shape[0]) if x.ndim == 2 else int(math.prod(orig_shape[:-1]))
        use_f32 = (x.dtype == torch.float32) or (x.dtype != weight.dtype)
        dev_ctx = _maybe_cuda_device(dev) if dev.type == "cuda" else _NULL_CTX
        snap_ctx = (_CG_SNAP_LOCK if (dev.type == "cuda" and _CG_SNAP_LOCK is not None) else _NULL_CTX)
        need_dx_fwd = bool(ctx.needs_input_grad[0])
        need_dw_fwd = bool(ctx.needs_input_grad[1])
        need_any_fwd = need_dx_fwd or need_dw_fwd
        holder: Optional[_EagerSavedHolder] = None
        with snap_ctx:
            rgen_box = getattr(_INNER_FWD_RGEN_TLS, "box", None)
            if rgen_box is not None and rgen_box[0] < 0:
                rgen_box[0] = _CG_REPLAY_GEN[0]
            try:
                with dev_ctx, _suppress_internal_capture_recording():
                    fwd_capturing = dev.type == "cuda" and _is_cuda_stream_capturing(dev, _dev_ready=True)
                    in_flight_orig: Tuple[Optional[Tensor], ...] = (x, weight)
                    if fwd_capturing:
                        # P0 #2: Capture private clones of caller-owned saved inputs inside the graph so
                        # intermediate values overwritten later in the same graph are preserved for Replay #1!
                        x_c = _to_contiguous_resolved(x)
                        if need_dw_fwd and x_c.numel() > 0 and _shares_version_counter(x_c, x):
                            x_c = x_c.clone()
                        x_2d = x_c if x_c.ndim == 2 else x_c.view(m, k)
                        w_c = _to_contiguous_resolved(weight)
                        if need_dx_fwd and w_c.numel() > 0 and _shares_version_counter(w_c, weight):
                            w_c = w_c.clone()
                        if m == 0 or n == 0:
                            y_2d = torch.empty((m, n), dtype=x.dtype, device=dev)
                        elif k == 0:
                            y_2d = torch.zeros((m, n), dtype=x.dtype, device=dev)
                        elif use_f32:
                            y_f32 = _mm_f32_exact(x_2d, w_c.t())
                            y_2d = y_f32 if y_f32.dtype == x.dtype else y_f32.to(dtype=x.dtype)
                        else:
                            with torch.amp.autocast(device_type=dev.type, enabled=False):
                                y_2d = torch.mm(x_2d, w_c.t())
                        out = y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], n)
                    else:
                        # P1 #6: Save the original input ``x`` (not contiguous copy ``x_2d``) so higher-order AD
                        # preserves the autograd edge to non-contiguous leaf/intermediate inputs.
                        save_x = x if need_dw_fwd else None
                        save_w = weight if need_dx_fwd else None
                        # P0 #6: Register BOTH x and weight in in_flight_tensors BEFORE forward GEMM regardless
                        # of need_dx/need_dw so a replay mid-forward never yields torn (old x, new w) operands!
                        if dev.type == "cuda":
                            holder = _register_eager_saved_holder(
                                ctx,
                                in_flight_orig,
                                is_captured=False,
                                dev=dev,
                                keep_in_flight=True,
                            )
                        while True:
                            _fwd_rgen = _CG_REPLAY_GEN[0]
                            x_src = x
                            w_src = weight
                            if holder is not None and holder.snap_bundle is not None:
                                s_tup, s_evs = holder.snap_bundle
                                _wait_and_record_snap_events(s_evs, s_tup, dev)
                                if s_tup[0] is not None:
                                    x_src = s_tup[0]
                                if s_tup[1] is not None:
                                    w_src = s_tup[1]
                            x_c = _to_contiguous_resolved(x_src)
                            x_2d = x_c if x_c.ndim == 2 else x_c.view(m, k)
                            w_c = _to_contiguous_resolved(w_src)
                            if m == 0 or n == 0:
                                y_2d = torch.empty((m, n), dtype=x.dtype, device=dev)
                            elif k == 0:
                                y_2d = torch.zeros((m, n), dtype=x.dtype, device=dev)
                            elif use_f32:
                                y_f32 = _mm_f32_exact(x_2d, w_c.t())
                                y_2d = y_f32 if y_f32.dtype == x.dtype else y_f32.to(dtype=x.dtype)
                            else:
                                with torch.amp.autocast(device_type=dev.type, enabled=False):
                                    y_2d = torch.mm(x_2d, w_c.t())
                            out = y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], n)
                            if dev.type != "cuda" or _CG_REPLAY_GEN[0] == _fwd_rgen:
                                break
                if fwd_capturing:
                    _record_graph_mutated_tensor(out, fresh=True)
                    if need_dw_fwd and x_c.numel() > 0 and not _shares_version_counter(x_c, x):
                        _record_graph_mutated_tensor(x_c, fresh=True)
                    if need_dx_fwd and w_c.numel() > 0 and not _shares_version_counter(w_c, weight):
                        _record_graph_mutated_tensor(w_c, fresh=True)
                    ctx._cg_replay_cnts, ctx._cg_unreg_guard = _capture_replay_guard_state(dev)
                    x_cap_extra = x_c if (need_dw_fwd and x.requires_grad and x_c.numel() > 0) else None
                    w_cap_extra = w_c if (need_dx_fwd and weight.requires_grad and w_c.numel() > 0) else None
                    save_x_cap = (x if (x.requires_grad or x.numel() == 0) else x_c) if need_dw_fwd else None
                    save_w_cap = (weight if (weight.requires_grad or weight.numel() == 0) else w_c) if need_dx_fwd else None
                    save_tuple_cap: Tuple[Optional[Tensor], ...] = (
                        (save_x_cap, save_w_cap, x_cap_extra, w_cap_extra)
                        if (x_cap_extra is not None or w_cap_extra is not None)
                        else (save_x_cap, save_w_cap)
                    )
                    ctx.save_for_backward(*save_tuple_cap)
                    ctx._cg_eager_holder = (
                        _register_eager_saved_holder(
                            ctx,
                            save_tuple_cap,
                            owner_cnts=ctx._cg_replay_cnts,
                            owner_guard=ctx._cg_unreg_guard,
                            is_captured=True,
                            dev=dev,
                        )
                        if need_any_fwd
                        else None
                    )
                else:
                    ctx._cg_replay_cnts = ()
                    ctx._cg_unreg_guard = None
                    ctx.save_for_backward(save_x, save_w)
                    if holder is not None:
                        if need_any_fwd:
                            holder.finalize_saved_slots((save_x, save_w), in_flight_orig)
                            _refresh_holder_pre_cap_ev(holder, dev)
                            _snapshot_holder_if_replay_pending(holder)
                            ctx._cg_eager_holder = holder
                        else:
                            holder.clear_refs()
                            ctx._cg_eager_holder = None
                    else:
                        ctx._cg_eager_holder = None
            except BaseException:
                if holder is not None:
                    holder.clear_refs()
                raise
        ctx.dev = dev
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.use_f32 = use_f32
        ctx.m = m
        ctx.k = k
        ctx.n = n
        return out

    @staticmethod
    def backward(ctx, dy: Tensor):
        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
        dev = ctx.dev
        holder = getattr(ctx, "_cg_eager_holder", None)
        unpacked = _unpack_saved_with_holder(ctx, holder, dev)
        if len(unpacked) == 4:
            raw_x_saved, raw_weight, x_cap_saved, w_cap_saved = unpacked
        else:
            raw_x_saved, raw_weight = unpacked
            x_cap_saved = w_cap_saved = None
        if dy.device != dev:
            raise ValueError(f"Device mismatch: expected dy on {dev}, got {dy.device}")
        _assert_supported_mxfp8_dtype("dy", dy)
        _require_aligned_tensor("dy", dy)
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            _mark_holder_bwd_done(holder)
            return None, None
        dx: Optional[Tensor] = None
        dw: Optional[Tensor] = None
        bwd_capturing = False
        grad_mode = torch.is_grad_enabled()
        dev_ctx = _maybe_cuda_device(dev) if dev.type == "cuda" else _NULL_CTX
        snap_ctx = (_CG_SNAP_LOCK if (dev.type == "cuda" and _CG_SNAP_LOCK is not None) else _NULL_CTX)
        if grad_mode:
            # Higher-order AD: NEVER hold snap_lock across nested _call_autograd_apply (prevents pack_hook deadlock P0 #5);
            # record inner forward's snap_lock entry epoch via _INNER_FWD_RGEN_TLS (survives dtype casts & grad_fn=None, P0 #7).
            with dev_ctx, _suppress_internal_capture_recording():
                bwd_capturing = dev.type == "cuda" and _is_cuda_stream_capturing(dev, _dev_ready=True)
                if bwd_capturing:
                    _pin_tensors_to_active_capture(dev, (raw_x_saved, raw_weight, x_cap_saved, w_cap_saved))
                dy_res = _to_contiguous_resolved(dy)
                dy_2d = dy_res if dy_res.ndim == 2 else dy_res.reshape(ctx.m, ctx.n)
                if need_dx:
                    while True:
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        _bwd_rgen = _CG_REPLAY_GEN[0]
                        _, weight = _upgrade_bwd_operands_from_holder(
                            holder, (raw_x_saved, raw_weight), dev, bwd_capturing, grad_mode=True
                        )
                        if w_cap_saved is not None:
                            weight = (
                                _AttachGradSourceFunc.apply(weight, w_cap_saved)
                                if (weight is not None and weight.requires_grad)
                                else w_cap_saved
                            )
                        assert weight is not None
                        w_in = _normalize_unpacked_saved(weight, dev)
                        prev_box = getattr(_INNER_FWD_RGEN_TLS, "box", None)
                        rgen_box = [-1]
                        _INNER_FWD_RGEN_TLS.box = rgen_box
                        try:
                            with _restore_capture_recording():
                                if ctx.use_f32:
                                    dy_f32 = dy_2d if dy_2d.dtype == torch.float32 else dy_2d.to(dtype=torch.float32)
                                    w_f32 = w_in if w_in.dtype == torch.float32 else w_in.to(dtype=torch.float32)
                                    dx_raw = _call_autograd_apply(_LinearFallbackMatmulFunc, dy_f32, w_f32.t())
                                else:
                                    dx_raw = _call_autograd_apply(_LinearFallbackMatmulFunc, dy_2d, w_in.t())
                        finally:
                            _INNER_FWD_RGEN_TLS.box = prev_box
                        dx_2d = dx_raw if dx_raw.dtype == ctx.x_dtype else dx_raw.to(dtype=ctx.x_dtype)
                        dx = dx_2d if dx_2d.shape == ctx.orig_shape else dx_2d.reshape(ctx.orig_shape)
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        if dev.type != "cuda" or bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                            break
                        if rgen_box[0] == _bwd_rgen:
                            break
                        if holder is None or holder.snap_bundle is None:
                            break
                if need_dw:
                    while True:
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        _bwd_rgen = _CG_REPLAY_GEN[0]
                        x_saved, _ = _upgrade_bwd_operands_from_holder(
                            holder, (raw_x_saved, raw_weight), dev, bwd_capturing, grad_mode=True
                        )
                        if x_cap_saved is not None:
                            x_saved = (
                                _AttachGradSourceFunc.apply(x_saved, x_cap_saved)
                                if (x_saved is not None and x_saved.requires_grad)
                                else x_cap_saved
                            )
                        assert x_saved is not None
                        x_in = _normalize_unpacked_saved(x_saved, dev)
                        x_2d_in = x_in if x_in.ndim == 2 else x_in.reshape(ctx.m, ctx.k)
                        prev_box = getattr(_INNER_FWD_RGEN_TLS, "box", None)
                        rgen_box = [-1]
                        _INNER_FWD_RGEN_TLS.box = rgen_box
                        try:
                            with _restore_capture_recording():
                                if ctx.use_f32:
                                    # Multiply in exact FP32 before downcasting to w_dtype so finite mixed-dtype
                                    # gradients (e.g. FP32 dy=65536 * FP32 x=0.5 -> FP16 32768) never overflow to +inf.
                                    dy_f32 = dy_2d if dy_2d.dtype == torch.float32 else dy_2d.to(dtype=torch.float32)
                                    x_f32 = x_2d_in if x_2d_in.dtype == torch.float32 else x_2d_in.to(dtype=torch.float32)
                                    dw_raw = _call_autograd_apply(_LinearFallbackMatmulFunc, dy_f32.t(), x_f32.t())
                                else:
                                    dw_raw = _call_autograd_apply(_LinearFallbackMatmulFunc, dy_2d.t(), x_2d_in.t())
                        finally:
                            _INNER_FWD_RGEN_TLS.box = prev_box
                        dw = dw_raw if dw_raw.dtype == ctx.w_dtype else dw_raw.to(dtype=ctx.w_dtype)
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        if dev.type != "cuda" or bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                            break
                        if rgen_box[0] == _bwd_rgen:
                            break
                        if holder is None or holder.snap_bundle is None:
                            break
        else:
            # P0 #1: Guard live operand selection + backward GEMM under snap_lock with replay-epoch retry
            # and re-check owner replay counts on EVERY iteration!
            with snap_ctx:
                with dev_ctx, _suppress_internal_capture_recording():
                    bwd_capturing = dev.type == "cuda" and _is_cuda_stream_capturing(dev, _dev_ready=True)
                    if bwd_capturing and (x_cap_saved is not None or w_cap_saved is not None):
                        _pin_tensors_to_active_capture(dev, (x_cap_saved, w_cap_saved))
                    dy_res = _to_contiguous_resolved(dy)
                    dy_2d = dy_res if dy_res.ndim == 2 else dy_res.reshape(ctx.m, ctx.n)
                    while True:
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        _bwd_rgen = _CG_REPLAY_GEN[0]
                        x_saved, weight = _upgrade_bwd_operands_from_holder(
                            holder, (raw_x_saved, raw_weight), dev, bwd_capturing
                        )
                        if x_cap_saved is not None:
                            x_saved = x_cap_saved
                        if w_cap_saved is not None:
                            weight = w_cap_saved
                        if need_dx:
                            assert weight is not None
                            if ctx.m == 0 or ctx.k == 0:
                                dx = torch.empty(ctx.orig_shape, dtype=ctx.x_dtype, device=dev)
                            elif ctx.n == 0:
                                dx = torch.zeros(ctx.orig_shape, dtype=ctx.x_dtype, device=dev)
                            else:
                                w_in = _normalize_unpacked_saved(weight, dev)
                                if ctx.use_f32:
                                    dx_f32 = _mm_f32_exact(dy_2d, w_in)
                                    dx_2d = dx_f32 if dx_f32.dtype == ctx.x_dtype else dx_f32.to(dtype=ctx.x_dtype)
                                else:
                                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                                        dx_2d = torch.mm(dy_2d, w_in)
                                dx = dx_2d if dx_2d.shape == ctx.orig_shape else dx_2d.view(ctx.orig_shape)
                        if need_dw:
                            assert x_saved is not None
                            if ctx.n == 0 or ctx.k == 0:
                                dw = torch.empty((ctx.n, ctx.k), dtype=ctx.w_dtype, device=dev)
                            elif ctx.m == 0:
                                dw = torch.zeros((ctx.n, ctx.k), dtype=ctx.w_dtype, device=dev)
                            else:
                                x_in = _normalize_unpacked_saved(x_saved, dev)
                                x_2d_in = x_in if x_in.ndim == 2 else x_in.view(ctx.m, ctx.k)
                                if ctx.use_f32:
                                    dw_f32 = _mm_f32_exact(dy_2d.t(), x_2d_in)
                                    dw = dw_f32 if dw_f32.dtype == ctx.w_dtype else dw_f32.to(dtype=ctx.w_dtype)
                                else:
                                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                                        dw = torch.mm(dy_2d.t(), x_2d_in)
                        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                        if dev.type != "cuda" or bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                            break
        if bwd_capturing:
            _record_graph_mutated_tensor(dx, fresh=True)
            _record_graph_mutated_tensor(dw, fresh=True)
        _mark_holder_bwd_done(holder)
        return dx, dw


def _linear_fallback(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """Shape/empty dense linear fallback preserving mixed supported dtypes (bf16/fp16/fp32)."""
    _assert_supported_mxfp8_dtype("x", x)
    _assert_supported_mxfp8_dtype("weight", weight)
    if bias is not None:
        _assert_supported_mxfp8_dtype("bias", bias)
    _require_aligned_tensor("x", x)
    _require_aligned_tensor("weight", weight)
    if bias is not None:
        _require_aligned_tensor("bias", bias)
    if _FWD_AD_MOD._current_level >= 0:
        for nm, t_chk in (("x", x), ("weight", weight), ("bias", bias)):
            if _has_forward_ad_tangent(t_chk):
                raise RuntimeError(
                    f"`_linear_fallback` does not support forward-mode automatic differentiation on `{nm}` "
                    f"(dual tensor with tangent detected)."
                )
    out = _call_autograd_apply(_LinearFallbackMatmulFunc, x, weight)
    if bias is not None:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            res = out + bias
        _record_graph_mutated_tensor(res, fresh=True)
        return res
    return out


def sm90_mxfp8_linear_fn(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    *,
    use_32x32_weights: bool = True,
    cache_mxfp8_weights: bool = False,
) -> Tensor:
    """Fused single-pass exact MXFP8 dense linear ``Y = X @ W^T (+ b)``."""
    _assert_supported_mxfp8_dtype("x", x)
    _assert_supported_mxfp8_dtype("weight", weight)
    if bias is not None:
        _assert_supported_mxfp8_dtype("bias", bias)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got shape {tuple(x.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    orig_shape = x.shape
    k = int(orig_shape[-1])
    n = int(weight.shape[0])
    if int(weight.shape[1]) != k:
        raise ValueError(
            f"Linear weight shape mismatch: x={tuple(orig_shape)}, weight={tuple(weight.shape)}"
        )
    m = int(orig_shape[0]) if x.ndim == 2 else int(math.prod(orig_shape[:-1]))
    if (
        m == 0
        or k == 0
        or n == 0
        or (k & 31) != 0
        or (n & 31) != 0
    ):
        return _linear_fallback(x, weight, bias)
    return _call_autograd_apply(
        _Sm90Mxfp8LinearFunc,
        x,
        weight,
        x,
        bool(use_32x32_weights),
        bool(cache_mxfp8_weights),
        bias,
    )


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
        if x.ndim != 2:
            raise ValueError(f"Expected 2D x, got shape {tuple(x.shape)}")
        dev = x.device
        _require_mxfp8_triton_cuda(dev, "_Sm90Mxfp8GroupedLinearFunc")
        _assert_same_device("x", x, "w", w)
        _assert_supported_mxfp8_dtype("x", x)
        _assert_supported_mxfp8_dtype("w", w)
        x_dtype = x.dtype
        w_was_2d = w.ndim == 2 and num_groups > 0
        if w_was_2d:
            if int(w.shape[0]) % num_groups != 0:
                raise ValueError(f"weight.shape[0] ({int(w.shape[0])}) not divisible by num_groups ({num_groups})")
            e_w = int(num_groups)
            n_out = int(w.shape[0]) // num_groups
            k_w = int(w.shape[1])
        else:
            if w.ndim != 3:
                raise ValueError(f"Expected 3D weight tensor (or 2D with num_groups > 0), got shape {tuple(w.shape)}")
            e_w = int(w.shape[0])
            n_out = int(w.shape[1])
            k_w = int(w.shape[2])
        total_rows = int(x.shape[0])
        k_in = int(x.shape[1])
        if (k_in & 31) != 0 or (n_out & 31) != 0:
            raise ValueError(f"Grouped linear dims ({n_out}, {k_in}) must be divisible by {MXFP8_BLOCK_SIZE}")
        if k_w != k_in:
            raise ValueError(f"x.shape[1] ({k_in}) != weight in_dim ({k_w})")
        need_dx_fwd = bool(ctx.needs_input_grad[0])
        need_dw_fwd = bool(ctx.needs_input_grad[1])
        need_any_fwd = need_dx_fwd or need_dw_fwd
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        holder: Optional[_EagerSavedHolder] = None
        with snap_ctx:
            try:
                was_trusted = _is_trusted_cu(cu_seqlens_m, total_rows)
                cu_i32 = _cu_to_i32(cu_seqlens_m, dev, expected_total_rows=total_rows)
                if not was_trusted and cu_i32 is cu_seqlens_m:
                    # Own an immutable private copy so direct .apply() callers cannot mutate saved offsets before backward.
                    cu_i32 = cu_i32.clone()
                    _record_graph_mutated_tensor(cu_i32, fresh=True)
                num_e = int(cu_i32.numel()) - 1
                if e_w != num_e:
                    raise ValueError(f"Expert count mismatch: cu_seqlens_m has {num_e} experts vs weight.shape[0]={e_w}")
                with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                    fwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                    in_flight_orig: Tuple[Optional[Tensor], ...] = (x, w, cu_i32)
                    if fwd_capturing:
                        x_c = _to_contiguous_resolved(x)
                        w_c = _to_contiguous_resolved(w)
                        if need_dw_fwd and x_c.numel() > 0 and _shares_version_counter(x_c, x):
                            x_c = x_c.clone()
                        if need_dx_fwd and w_c.numel() > 0 and _shares_version_counter(w_c, w):
                            w_c = w_c.clone()
                        if need_any_fwd and cu_i32.numel() > 0 and _shares_version_counter(cu_i32, cu_seqlens_m):
                            cu_i32 = cu_i32.clone()
                        save_x: Optional[Tensor] = x_c if need_dw_fwd else None
                        save_w: Optional[Tensor] = w_c if need_dx_fwd else None
                        save_cu: Optional[Tensor] = cu_i32 if need_any_fwd else None
                        w_ver = -1
                        can_cache = False
                    else:
                        if cache_mxfp8_weights and use_32x32_weights:
                            w_ver = _safe_tensor_version(w)
                            can_cache = w_ver >= 0
                        else:
                            w_ver = -1
                            can_cache = False
                        # P0 #5 & #6: Register ALL forward inputs BEFORE normalizing non-contiguous operands!
                        holder = _register_eager_saved_holder(
                            ctx,
                            in_flight_orig,
                            is_captured=False,
                            dev=dev,
                            keep_in_flight=True,
                        )
                    while True:
                        _fwd_rgen = _CG_REPLAY_GEN[0]
                        if fwd_capturing:
                            x_op = x_c
                            w_op_base = w_c
                            cu_op = cu_i32
                        else:
                            x_src = x
                            w_src = w
                            cu_src = cu_i32
                            if holder is not None and holder.snap_bundle is not None:
                                s_tup, s_evs = holder.snap_bundle
                                _wait_and_record_snap_events(s_evs, s_tup, dev)
                                if s_tup[0] is not None:
                                    x_src = s_tup[0]
                                if s_tup[1] is not None:
                                    w_src = s_tup[1]
                                    can_cache = False
                                    w_ver = -1
                                if s_tup[2] is not None:
                                    cu_src = s_tup[2]
                            x_c = _to_contiguous_resolved(x_src)
                            x_op = x_c
                            w_op_base = _to_contiguous_resolved(w_src)
                            cu_op = _to_contiguous_resolved(cu_src)
                        w_in = w_op_base.view(num_groups, n_out, k_w) if w_was_2d else w_op_base
                        if can_cache:
                            flags = _alloc_boundary_flag(dev, 2, _dev_ready=True, _is_capturing=fwd_capturing)
                            flag_x, flag_w = flags[0:1], flags[1:2]
                        else:
                            flag_x = _alloc_boundary_flag(dev, 1, _dev_ready=True, _is_capturing=fwd_capturing)
                            flag_w = flag_x
                        w_hat = (
                            quant_dequant_32x32_bf16(w_in, _boundary_flag=flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            if use_32x32_weights
                            else quant_dequant_1x32_row_bf16(w_in, _boundary_flag=flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        )
                        x_hat = quant_dequant_1x32_row_bf16(x_op, _boundary_flag=flag_x, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        with _trust_validated_cu(cu_op, total_rows):
                            y = _sm90_bf16_grouped_varlen_m(
                                x_hat, w_hat, cu_op, b_is_nk=True, out_dtype=x_dtype
                            )
                        _run_block_scaled_fallback_varlen_m(
                            y,
                            a=x_op,
                            a_aux=None,
                            b=w_in,
                            b_sf=None,
                            cu_i32=cu_op,
                            flag_a=flag_x,
                            flag_b=flag_w,
                            total_m=total_rows,
                            n_out=n_out,
                            k_dim=k_in,
                            num_experts=num_e,
                            a_kind=1,
                            b_kind=(2 if use_32x32_weights else 3),
                            b_is_nk=True,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        if fwd_capturing or _CG_REPLAY_GEN[0] == _fwd_rgen:
                            break
                if fwd_capturing:
                    _record_graph_mutated_tensor(y, fresh=True)
                    if save_x is not None and not _shares_version_counter(save_x, x):
                        _record_graph_mutated_tensor(save_x, fresh=True)
                    if save_w is not None and not _shares_version_counter(save_w, w):
                        _record_graph_mutated_tensor(save_w, fresh=True)
                    if save_cu is not None and not _shares_version_counter(save_cu, cu_seqlens_m):
                        _record_graph_mutated_tensor(save_cu, fresh=True)
                    ctx._cg_replay_cnts, ctx._cg_unreg_guard = _capture_replay_guard_state(dev)
                    ctx.save_for_backward(save_x, save_w, save_cu)
                    ctx._cg_eager_holder = (
                        _register_eager_saved_holder(
                            ctx,
                            (save_x, save_w, save_cu),
                            owner_cnts=ctx._cg_replay_cnts,
                            owner_guard=ctx._cg_unreg_guard,
                            is_captured=True,
                            dev=dev,
                        )
                        if need_any_fwd
                        else None
                    )
                else:
                    save_x = x_c if need_dw_fwd else None
                    save_w = w if need_dx_fwd else None
                    save_cu = cu_i32 if need_any_fwd else None
                    ctx._cg_replay_cnts = ()
                    ctx._cg_unreg_guard = None
                    ctx.save_for_backward(save_x, save_w, save_cu)
                    if holder is not None:
                        if need_any_fwd:
                            holder.finalize_saved_slots((save_x, save_w, save_cu), in_flight_orig)
                            _refresh_holder_pre_cap_ev(holder, dev)
                            _snapshot_holder_if_replay_pending(holder)
                            ctx._cg_eager_holder = holder
                        else:
                            holder.clear_refs()
                            ctx._cg_eager_holder = None
                    else:
                        ctx._cg_eager_holder = None
            except BaseException:
                if holder is not None:
                    holder.clear_refs()
                raise

        ctx.dev = dev
        ctx.total_rows = total_rows
        ctx.w_dtype = w.dtype
        ctx.w_shape = tuple(w.shape)
        ctx.x_dtype = x_dtype
        ctx.w_was_2d = bool(w_was_2d)
        ctx.num_groups = int(num_groups)
        ctx.use_32x32_weights = bool(use_32x32_weights)
        ctx.w_version = w_ver
        ctx.cached_w_hat = w_hat if can_cache else None
        ctx.cached_w_flag = flag_w if can_cache else None
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
        dev = ctx.dev
        holder = getattr(ctx, "_cg_eager_holder", None)
        raw_x_c, raw_w, raw_cu = _unpack_saved_with_holder(ctx, holder, dev)
        if dy.device != dev:
            raise ValueError(f"Device mismatch: expected dy on {dev}, got {dy.device}")
        _assert_supported_mxfp8_dtype("dy", dy)
        _require_aligned_tensor("dy", dy)
        x_dtype = ctx.x_dtype
        w_hat: Optional[Tensor] = ctx.cached_w_hat
        flag_w: Optional[Tensor] = ctx.cached_w_flag
        ctx.cached_w_hat = None
        ctx.cached_w_flag = None

        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            _mark_holder_bwd_done(holder)
            return None, None, None, None, None, None

        dy_c = _to_contiguous_resolved(dy)
        total_rows = int(ctx.total_rows)
        dx: Optional[Tensor] = None
        dw: Optional[Tensor] = None
        bwd_capturing = False
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        with snap_ctx:
            with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                bwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                while True:
                    if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                    _bwd_rgen = _CG_REPLAY_GEN[0]
                    x_c, w, cu_seqlens_m = _upgrade_bwd_operands_from_holder(
                        holder, (raw_x_c, raw_w, raw_cu), dev, bwd_capturing
                    )
                    cur_w_hat = w_hat
                    cur_flag_w = flag_w
                    if w is not raw_w:
                        cur_w_hat = None
                        cur_flag_w = None
                    if need_dw:
                        assert x_c is not None
                        x_c = _normalize_unpacked_saved(x_c, dev)
                    assert cu_seqlens_m is not None
                    cu_seqlens_m = _normalize_unpacked_saved(cu_seqlens_m, dev)
                    if (
                        cu_seqlens_m.dtype != torch.int32
                        or cu_seqlens_m.ndim != 1
                        or int(cu_seqlens_m.numel()) < 1
                    ):
                        cu_seqlens_m = _cu_to_i32(cu_seqlens_m, dev, expected_total_rows=total_rows)
                    num_e = int(cu_seqlens_m.numel()) - 1
                    with _trust_validated_cu(cu_seqlens_m, total_rows):
                        if cur_w_hat is not None:
                            if bwd_capturing or w is None or _safe_tensor_version(w) != ctx.w_version:
                                cur_w_hat = None
                                cur_flag_w = None
                        if need_dx:
                            assert w is not None
                            w = _normalize_unpacked_saved(w, dev)
                        cu_blks = _compute_varlen_k_cu_blks_i32(cu_seqlens_m, _dev_ready=True) if (need_dw and num_e > 1) else None
                        flags = _alloc_boundary_flag(dev, 2, _dev_ready=True, _is_capturing=bwd_capturing)
                        flag_dx, flag_dw = flags[0:1], flags[1:2]
                        dy_hat: Optional[Tensor] = (
                            quant_dequant_1x32_row_bf16(dy_c, _boundary_flag=flag_dx, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            if need_dx
                            else None
                        )
                        dy_col: Optional[Tensor] = (
                            quant_dequant_varlen_k_bf16(
                                dy_c, cu_seqlens_m, _boundary_flag=flag_dw, _flag_trusted=True, _cu_blks=cu_blks, _trusted=True, _dev_ready=True
                            )
                            if need_dw
                            else None
                        )

                        if need_dx:
                            assert dy_hat is not None
                            w_3d = (
                                _to_contiguous_resolved(w).view(ctx.num_groups, int(w.shape[0]) // ctx.num_groups, int(w.shape[1]))
                                if ctx.w_was_2d
                                else _to_contiguous_resolved(w)
                            )
                            w_in = w_3d
                            if cur_w_hat is None or cur_flag_w is None:
                                cur_flag_w = flag_dx
                                cur_w_hat = (
                                    quant_dequant_32x32_bf16(w_in, _boundary_flag=cur_flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                    if ctx.use_32x32_weights
                                    else quant_dequant_1x32_col_bf16(w_in, _boundary_flag=cur_flag_w, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                )
                            dx = _sm90_bf16_grouped_varlen_m(
                                dy_hat, cur_w_hat, cu_seqlens_m, b_is_nk=False, out_dtype=x_dtype
                            )
                            _run_block_scaled_fallback_varlen_m(
                                dx,
                                a=dy_c,
                                a_aux=None,
                                b=w_in,
                                b_sf=None,
                                cu_i32=cu_seqlens_m,
                                flag_a=flag_dx,
                                flag_b=cur_flag_w,
                                total_m=int(dy_c.shape[0]),
                                n_out=int(w_in.shape[2]),
                                k_dim=int(dy_c.shape[1]),
                                num_experts=num_e,
                                a_kind=1,
                                b_kind=(2 if ctx.use_32x32_weights else 3),
                                b_is_nk=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                        del dy_hat, cur_w_hat

                        if need_dw:
                            assert dy_col is not None and x_c is not None
                            x_col = quant_dequant_varlen_k_bf16(
                                x_c, cu_seqlens_m, _boundary_flag=flag_dw, _flag_trusted=True, _cu_blks=cu_blks, _trusted=True, _dev_ready=True
                            )
                            dw_3d = _sm90_bf16_grouped_varlen_k(
                                dy_col, x_col, cu_seqlens_m, out_dtype=ctx.w_dtype
                            )
                            _run_block_scaled_fallback_varlen_k(
                                dw_3d,
                                a=dy_c,
                                a_aux=None,
                                b=x_c,
                                b_aux=None,
                                cu_i32=cu_seqlens_m,
                                flag_a=flag_dw,
                                flag_b=flag_dw,
                                total_k=int(dy_c.shape[0]),
                                m_out=int(dy_c.shape[1]),
                                n_out=int(x_c.shape[1]),
                                num_experts=num_e,
                                a_kind=1,
                                b_kind=1,
                                add_to_output=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            dw = dw_3d.reshape(ctx.w_shape) if ctx.w_was_2d else dw_3d
                            del dy_col, x_col
                    if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                    if bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                        break
                    w_hat = None
                    flag_w = None
        if bwd_capturing:
            _record_graph_mutated_tensor(dx, fresh=True)
            _record_graph_mutated_tensor(dw, fresh=True)
        _mark_holder_bwd_done(holder)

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
    _assert_supported_mxfp8_dtype("x", x)
    _assert_supported_mxfp8_dtype("weight", weight)
    _require_aligned_tensor("x", x)
    _require_aligned_tensor("weight", weight)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x, got {tuple(x.shape)}")
    n_groups = int(num_groups) if (weight.ndim == 2 and num_groups > 0) else (int(weight.shape[0]) if weight.ndim >= 1 else 0)
    if n_groups <= 0:
        raise ValueError(f"num_groups must be > 0, got {n_groups}")
    if weight.ndim == 2:
        if int(weight.shape[0]) % n_groups != 0:
            raise ValueError(f"weight.shape[0] ({weight.shape[0]}) not divisible by {n_groups}")
        out_dim = int(weight.shape[0]) // n_groups
        in_dim = int(weight.shape[1])
    else:
        if weight.ndim != 3 or int(weight.shape[0]) != n_groups:
            raise ValueError(f"Expected 3D weight with shape[0]=={n_groups}, got {tuple(weight.shape)}")
        out_dim = int(weight.shape[1])
        in_dim = int(weight.shape[2])
    if int(x.shape[1]) != in_dim:
        raise ValueError(f"x.shape[1] ({x.shape[1]}) != weight in_dim ({in_dim})")
    if in_dim % MXFP8_BLOCK_SIZE != 0 or out_dim % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"Grouped linear dims ({out_dim}, {in_dim}) must be divisible by {MXFP8_BLOCK_SIZE}"
        )
    total_rows = int(x.shape[0])
    cu_seqlens_m = _group_sizes_to_cu_seqlens_i32(
        group_sizes, n_groups, x.device, expected_total_rows=total_rows
    )
    with _trust_validated_cu(cu_seqlens_m, total_rows):
        return _call_autograd_apply(
            _Sm90Mxfp8GroupedLinearFunc,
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
        if x.ndim != 2:
            raise ValueError(f"Expected 2D x, got shape {tuple(x.shape)}")
        dev = x.device
        _require_mxfp8_triton_cuda(dev, "_Sm90Mxfp8GroupedExpertsFunc")
        _assert_supported_mxfp8_dtype("x", x)
        _assert_supported_mxfp8_dtype("w2", w2)
        _assert_same_device("x", x, "w2", w2)
        if w13 is not None:
            _assert_supported_mxfp8_dtype("w13", w13)
            _assert_same_device("x", x, "w13", w13)
        else:
            if w1 is None or w3 is None:
                raise ValueError("Must pass either w13 or both (w1, w3)")
            _assert_supported_mxfp8_dtype("w1", w1)
            _assert_supported_mxfp8_dtype("w3", w3)
            _assert_same_device("x", x, "w1", w1)
            _assert_same_device("x", x, "w3", w3)
        rows, dim = int(x.shape[0]), int(x.shape[1])
        x_dtype = x.dtype
        need_dx_f = bool(ctx.needs_input_grad[0])
        need_w2_f = bool(ctx.needs_input_grad[1])
        need_w1_f = (w13 is None) and bool(ctx.needs_input_grad[2])
        need_w3_f = (w13 is None) and bool(ctx.needs_input_grad[3])
        need_w13_f = bool(ctx.needs_input_grad[4] if w13 is not None else (need_w1_f or need_w3_f))
        need_any_f = need_dx_f or need_w2_f or need_w13_f
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        holder: Optional[_EagerSavedHolder] = None
        with snap_ctx:
            try:
                was_trusted = _is_trusted_cu(cu_seqlens_m, rows)
                cu_i32 = _cu_to_i32(cu_seqlens_m, dev, expected_total_rows=rows)
                if not was_trusted and cu_i32 is cu_seqlens_m:
                    cu_i32 = cu_i32.clone()
                    _record_graph_mutated_tensor(cu_i32, fresh=True)
                if int(cu_i32.numel()) - 1 != int(n_local):
                    raise ValueError(
                        f"Expert count mismatch: cu_seqlens_m has {int(cu_i32.numel()) - 1} experts vs n_local={int(n_local)}"
                    )
                with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                    fwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                    in_flight_orig: Tuple[Optional[Tensor], ...] = (x, None, cu_i32, w2, w1, w3, w13)
                    if fwd_capturing:
                        x_c = _to_contiguous_resolved(x)
                        w2_c = _to_contiguous_resolved(w2)
                        w1_c: Optional[Tensor] = w1
                        w3_c: Optional[Tensor] = w3
                        w13_c: Optional[Tensor] = w13
                        if need_w13_f and x_c.numel() > 0 and _shares_version_counter(x_c, x):
                            x_c = x_c.clone()
                        if (need_dx_f or need_w13_f) and w2_c.numel() > 0 and _shares_version_counter(w2_c, w2):
                            w2_c = w2_c.clone()
                        if need_dx_f:
                            if w13_c is not None and w13_c.numel() > 0:
                                w13_c = w13_c.clone()
                            else:
                                if w1_c is not None and w1_c.numel() > 0:
                                    w1_c = w1_c.clone()
                                if w3_c is not None and w3_c.numel() > 0:
                                    w3_c = w3_c.clone()
                        if need_any_f and cu_i32.numel() > 0 and _shares_version_counter(cu_i32, cu_seqlens_m):
                            cu_i32 = cu_i32.clone()
                        w13_ver = w1_ver = w3_ver = w2_ver = -1
                        can_cache_w13 = False
                        can_cache_w2 = False
                    else:
                        if cache_mxfp8_weights and use_32x32_weights:
                            w13_ver = _safe_tensor_version(w13) if w13 is not None else -1
                            w1_ver = _safe_tensor_version(w1)
                            w3_ver = _safe_tensor_version(w3)
                            w2_ver = _safe_tensor_version(w2)
                            can_cache_w13 = (w13_ver >= 0) if w13 is not None else (w1_ver >= 0 and w3_ver >= 0)
                            can_cache_w2 = w2_ver >= 0
                        else:
                            w13_ver = w1_ver = w3_ver = w2_ver = -1
                            can_cache_w13 = False
                            can_cache_w2 = False
                        # P0 #5 & #6: Register ALL forward inputs BEFORE normalizing non-contiguous operands!
                        holder = _register_eager_saved_holder(
                            ctx,
                            in_flight_orig,
                            is_captured=False,
                            dev=dev,
                            keep_in_flight=True,
                        )
                    while True:
                        _fwd_rgen = _CG_REPLAY_GEN[0]
                        if fwd_capturing:
                            x_op = x_c
                            cu_op = cu_i32
                            w2_op = w2_c
                            w1_op = w1_c
                            w3_op = w3_c
                            w13_op = w13_c
                        else:
                            x_src = x
                            cu_src = cu_i32
                            w2_src = w2
                            w1_op = w1
                            w3_op = w3
                            w13_op = w13
                            if holder is not None and holder.snap_bundle is not None:
                                s_tup, s_evs = holder.snap_bundle
                                _wait_and_record_snap_events(s_evs, s_tup, dev)
                                if s_tup[0] is not None:
                                    x_src = s_tup[0]
                                if s_tup[2] is not None:
                                    cu_src = s_tup[2]
                                if s_tup[3] is not None:
                                    w2_src = s_tup[3]
                                    can_cache_w2 = False
                                    w2_ver = -1
                                if s_tup[4] is not None:
                                    w1_op = s_tup[4]
                                    can_cache_w13 = False
                                    w1_ver = -1
                                if s_tup[5] is not None:
                                    w3_op = s_tup[5]
                                    can_cache_w13 = False
                                    w3_ver = -1
                                if s_tup[6] is not None:
                                    w13_op = s_tup[6]
                                    can_cache_w13 = False
                                    w13_ver = -1
                            x_c = _to_contiguous_resolved(x_src)
                            x_op = x_c
                            cu_op = _to_contiguous_resolved(cu_src)
                            w2_op = _to_contiguous_resolved(w2_src)
                        e, w13_3d = _unpack_w13_3d(w1_op, w3_op, w13_op, n_local, dim)
                        if w2_op.ndim != 2 or tuple(w2_op.shape) != (n_local * dim, e):
                            raise ValueError(
                                f"Expected 2D w2 of shape ({n_local * dim}, {e}), got {tuple(w2_op.shape)}"
                            )
                        if (dim & 31) != 0 or (e & 31) != 0:
                            raise ValueError(f"Grouped experts dims (dim={dim}, e={e}) must be divisible by {MXFP8_BLOCK_SIZE}")
                        w13_in = w13_3d
                        flags = _alloc_boundary_flag(dev, 4, _dev_ready=True, _is_capturing=fwd_capturing)
                        flag_x, flag_w13, flag_h, flag_w2 = flags[0:1], flags[1:2], flags[2:3], flags[3:4]

                        with _trust_validated_cu(cu_op, rows):
                            if use_32x32_weights:
                                w13_hat = quant_dequant_32x32_bf16(w13_in, _boundary_flag=flag_w13, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            else:
                                w13_hat = quant_dequant_1x32_row_bf16(w13_in, _boundary_flag=flag_w13, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            x_hat = quant_dequant_1x32_row_bf16(x_op, _boundary_flag=flag_x, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            g13 = _sm90_bf16_grouped_varlen_m(
                                x_hat, w13_hat, cu_op, b_is_nk=True, out_dtype=x_dtype
                            )
                            _run_block_scaled_fallback_varlen_m(
                                g13,
                                a=x_op,
                                a_aux=None,
                                b=w13_in,
                                b_sf=None,
                                cu_i32=cu_op,
                                flag_a=flag_x,
                                flag_b=flag_w13,
                                total_m=rows,
                                n_out=2 * e,
                                k_dim=dim,
                                num_experts=n_local,
                                a_kind=1,
                                b_kind=(2 if use_32x32_weights else 3),
                                b_is_nk=True,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            cached_w13 = w13_hat if can_cache_w13 else None
                            cached_w13_flag = flag_w13 if can_cache_w13 else None
                            del x_hat, w13_hat, w13_3d, w13_in

                            h_hat = fused_swiglu_quant_dequant_1x32_bf16(g13, _boundary_flag=flag_h, _flag_trusted=True, _trusted=True, _dev_ready=True)

                            w2_3d = w2_op.view(n_local, dim, e)
                            w2_in = w2_3d
                            if use_32x32_weights:
                                w2_hat = quant_dequant_32x32_bf16(w2_in, _boundary_flag=flag_w2, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            else:
                                w2_hat = quant_dequant_1x32_row_bf16(w2_in, _boundary_flag=flag_w2, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            y = _sm90_bf16_grouped_varlen_m(
                                h_hat, w2_hat, cu_op, b_is_nk=True, out_dtype=x_dtype
                            )
                            _run_block_scaled_fallback_varlen_m(
                                y,
                                a=g13,
                                a_aux=None,
                                b=w2_in,
                                b_sf=None,
                                cu_i32=cu_op,
                                flag_a=flag_h,
                                flag_b=flag_w2,
                                total_m=rows,
                                n_out=dim,
                                k_dim=e,
                                num_experts=n_local,
                                a_kind=2,
                                b_kind=(2 if use_32x32_weights else 3),
                                b_is_nk=True,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                        if fwd_capturing or _CG_REPLAY_GEN[0] == _fwd_rgen:
                            break
                if fwd_capturing:
                    save_tuple = (
                        x_c if need_w13_f else None,
                        g13 if need_any_f else None,
                        cu_i32 if need_any_f else None,
                        w2_c if (need_dx_f or need_w13_f) else None,
                        w1_c if (need_dx_f and w1_c is not None) else None,
                        w3_c if (need_dx_f and w3_c is not None) else None,
                        w13_c if (need_dx_f and w13_c is not None) else None,
                    )
                    _record_graph_mutated_tensor(y, fresh=True)
                    _record_graph_mutated_tensor(g13, fresh=True)
                    if save_tuple[0] is not None and not _shares_version_counter(save_tuple[0], x):
                        _record_graph_mutated_tensor(save_tuple[0], fresh=True)
                    if save_tuple[2] is not None and not _shares_version_counter(save_tuple[2], cu_seqlens_m):
                        _record_graph_mutated_tensor(save_tuple[2], fresh=True)
                    if save_tuple[3] is not None and not _shares_version_counter(save_tuple[3], w2):
                        _record_graph_mutated_tensor(save_tuple[3], fresh=True)
                    if save_tuple[4] is not None and w1 is not None and not _shares_version_counter(save_tuple[4], w1):
                        _record_graph_mutated_tensor(save_tuple[4], fresh=True)
                    if save_tuple[5] is not None and w3 is not None and not _shares_version_counter(save_tuple[5], w3):
                        _record_graph_mutated_tensor(save_tuple[5], fresh=True)
                    if save_tuple[6] is not None and w13 is not None and not _shares_version_counter(save_tuple[6], w13):
                        _record_graph_mutated_tensor(save_tuple[6], fresh=True)
                    ctx._cg_replay_cnts, ctx._cg_unreg_guard = _capture_replay_guard_state(dev)
                    ctx.save_for_backward(*save_tuple)
                    ctx._cg_eager_holder = (
                        _register_eager_saved_holder(
                            ctx,
                            save_tuple,
                            owner_cnts=ctx._cg_replay_cnts,
                            owner_guard=ctx._cg_unreg_guard,
                            is_captured=True,
                            dev=dev,
                        )
                        if need_any_f
                        else None
                    )
                else:
                    save_tuple = (
                        x_c if need_w13_f else None,
                        g13 if need_any_f else None,
                        cu_i32 if need_any_f else None,
                        w2 if (need_dx_f or need_w13_f) else None,
                        w1 if (need_dx_f and w1 is not None) else None,
                        w3 if (need_dx_f and w3 is not None) else None,
                        w13 if (need_dx_f and w13 is not None) else None,
                    )
                    ctx._cg_replay_cnts = ()
                    ctx._cg_unreg_guard = None
                    ctx.save_for_backward(*save_tuple)
                    if holder is not None:
                        if need_any_f:
                            holder.finalize_saved_slots(save_tuple, in_flight_orig)
                            _refresh_holder_pre_cap_ev(holder, dev)
                            _snapshot_holder_if_replay_pending(holder)
                            ctx._cg_eager_holder = holder
                        else:
                            holder.clear_refs()
                            ctx._cg_eager_holder = None
                    else:
                        ctx._cg_eager_holder = None
            except BaseException:
                if holder is not None:
                    holder.clear_refs()
                raise
        cached_w2 = w2_hat if can_cache_w2 else None
        cached_w2_flag = flag_w2 if can_cache_w2 else None
        del h_hat, w2_hat, w2_3d, w2_in

        ctx.dev = dev
        ctx.rows = rows
        ctx.w2_dtype = w2.dtype
        ctx.w2_shape = tuple(w2.shape)
        ctx.w1_dtype = w1.dtype if w1 is not None else w2.dtype
        ctx.w3_dtype = w3.dtype if w3 is not None else w2.dtype
        ctx.w13_dtype = w13.dtype if w13 is not None else w2.dtype
        ctx.w13_shape = tuple(w13.shape) if w13 is not None else ()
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
        ctx.cached_w13_flag = cached_w13_flag
        ctx.cached_w2_flag = cached_w2_flag
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
        dev = ctx.dev
        holder = getattr(ctx, "_cg_eager_holder", None)
        raw_x_c, raw_g13, raw_cu, raw_w2, raw_w1_s, raw_w3_s, raw_w13_s = _unpack_saved_with_holder(ctx, holder, dev)
        if dy.device != dev:
            raise ValueError(f"Device mismatch: expected dy on {dev}, got {dy.device}")
        _assert_supported_mxfp8_dtype("dy", dy)
        _require_aligned_tensor("dy", dy)
        x_dtype = ctx.x_dtype
        n_local = ctx.n_local
        e = ctx.e
        dim = ctx.dim
        rows = int(ctx.rows)

        cached_w2 = ctx.cached_w2
        cached_w13 = ctx.cached_w13
        cached_w2_flag = ctx.cached_w2_flag
        cached_w13_flag = ctx.cached_w13_flag
        ctx.cached_w2 = None
        ctx.cached_w13 = None
        ctx.cached_w2_flag = None
        ctx.cached_w13_flag = None

        need_dx = bool(ctx.needs_input_grad[0])
        need_w2 = bool(ctx.needs_input_grad[1])
        need_w1 = (not ctx.has_w13) and bool(ctx.needs_input_grad[2])
        need_w3 = (not ctx.has_w13) and bool(ctx.needs_input_grad[3])
        need_w13 = bool(ctx.needs_input_grad[4] if ctx.has_w13 else (need_w1 or need_w3))
        if not (need_dx or need_w2 or need_w13):
            _mark_holder_bwd_done(holder)
            return None, None, None, None, None, None, None, None, None

        dy_c_orig = _to_contiguous_resolved(dy)
        dw2: Optional[Tensor] = None
        dw1: Optional[Tensor] = None
        dw3: Optional[Tensor] = None
        dw13: Optional[Tensor] = None
        dx: Optional[Tensor] = None

        bwd_capturing = False
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        with snap_ctx:
            with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                bwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                while True:
                    if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                    _bwd_rgen = _CG_REPLAY_GEN[0]
                    x_c, g13, cu_seqlens_m, w2, w1_s, w3_s, w13_s = _upgrade_bwd_operands_from_holder(
                        holder,
                        (raw_x_c, raw_g13, raw_cu, raw_w2, raw_w1_s, raw_w3_s, raw_w13_s),
                        dev,
                        bwd_capturing,
                    )
                    w1 = None if ctx.has_w13 else w1_s
                    w3 = None if ctx.has_w13 else w3_s
                    w13 = w13_s if ctx.has_w13 else None
                    cur_cached_w2 = None if (w2 is not raw_w2) else cached_w2
                    cur_cached_w2_flag = None if (w2 is not raw_w2) else cached_w2_flag
                    w13_upgraded = (w13_s is not raw_w13_s) if ctx.has_w13 else ((w1_s is not raw_w1_s) or (w3_s is not raw_w3_s))
                    cur_cached_w13 = None if w13_upgraded else cached_w13
                    cur_cached_w13_flag = None if w13_upgraded else cached_w13_flag
                    dy_c = dy_c_orig
                    if need_w13:
                        assert x_c is not None
                        x_c = _normalize_unpacked_saved(x_c, dev)
                    assert g13 is not None and cu_seqlens_m is not None
                    g13 = _normalize_unpacked_saved(g13, dev)
                    cu_seqlens_m = _normalize_unpacked_saved(cu_seqlens_m, dev)
                    if (
                        cu_seqlens_m.dtype != torch.int32
                        or cu_seqlens_m.ndim != 1
                        or int(cu_seqlens_m.numel()) < 1
                    ):
                        cu_seqlens_m = _cu_to_i32(cu_seqlens_m, dev, expected_total_rows=rows)
                    with _trust_validated_cu(cu_seqlens_m, rows):
                        if cur_cached_w2 is not None or cur_cached_w13 is not None:
                            if cur_cached_w2 is not None and (bwd_capturing or w2 is None or _safe_tensor_version(w2) != ctx.w2_ver):
                                cur_cached_w2 = None
                                cur_cached_w2_flag = None
                            if cur_cached_w13 is not None and (
                                bwd_capturing
                                or (
                                    (w13 is None or _safe_tensor_version(w13) != ctx.w13_ver)
                                    if ctx.has_w13
                                    else (w1 is None or w3 is None or _safe_tensor_version(w1) != ctx.w1_ver or _safe_tensor_version(w3) != ctx.w3_ver)
                                )
                            ):
                                cur_cached_w13 = None
                                cur_cached_w13_flag = None
                        if need_dx or need_w13:
                            assert w2 is not None
                            w2 = _normalize_unpacked_saved(w2, dev)
                        if need_dx:
                            if ctx.has_w13 and w13 is not None:
                                w13 = _normalize_unpacked_saved(w13, dev)
                            else:
                                if w1 is not None:
                                    w1 = _normalize_unpacked_saved(w1, dev)
                                if w3 is not None:
                                    w3 = _normalize_unpacked_saved(w3, dev)
                        cu_blks = _compute_varlen_k_cu_blks_i32(cu_seqlens_m, _dev_ready=True) if rows > 0 else None
                        b_flags = _alloc_boundary_flag(dev, 8, _dev_ready=True, _is_capturing=bwd_capturing)
                        f_dy_col, f_dy_row, f_w2, f_x_col, f_w13 = (
                            b_flags[0:1], b_flags[1:2], b_flags[2:3], b_flags[3:4], b_flags[4:5]
                        )
                        f_swiglu = b_flags[5:8]  # [h_col, dg13_col, dg13_row]

                        # 1. w2 dgrad -> dh (skipped when only w2 grad is requested) + dy_col for w2 wgrad
                        dy_col: Optional[Tensor] = (
                            quant_dequant_varlen_k_bf16(
                                dy_c, cu_seqlens_m, _boundary_flag=f_dy_col, _flag_trusted=True, _cu_blks=cu_blks, _trusted=True, _dev_ready=True
                            )
                            if need_w2
                            else None
                        )
                        dh: Optional[Tensor] = None
                        if need_dx or need_w13:
                            w2_3d = _to_contiguous_resolved(w2).view(n_local, dim, e)
                            w2_in = w2_3d
                            if cur_cached_w2 is not None and cur_cached_w2_flag is not None:
                                w2_dg_hat = cur_cached_w2
                                w2_dg_flag = cur_cached_w2_flag
                            else:
                                w2_dg_hat = (
                                    quant_dequant_32x32_bf16(w2_in, _boundary_flag=f_w2, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                    if ctx.use_32x32_weights
                                    else quant_dequant_1x32_col_bf16(w2_in, _boundary_flag=f_w2, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                )
                                w2_dg_flag = f_w2
                            dy_row_hat = quant_dequant_1x32_row_bf16(dy_c, _boundary_flag=f_dy_row, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            dh = _sm90_bf16_grouped_varlen_m(
                                dy_row_hat, w2_dg_hat, cu_seqlens_m, b_is_nk=False, out_dtype=x_dtype
                            )
                            _run_block_scaled_fallback_varlen_m(
                                dh,
                                a=dy_c,
                                a_aux=None,
                                b=w2_in,
                                b_sf=None,
                                cu_i32=cu_seqlens_m,
                                flag_a=f_dy_row,
                                flag_b=w2_dg_flag,
                                total_m=rows,
                                n_out=e,
                                k_dim=dim,
                                num_experts=n_local,
                                a_kind=1,
                                b_kind=(2 if ctx.use_32x32_weights else 3),
                                b_is_nk=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            del dy_row_hat, w2_dg_hat, w2_3d, w2_in

                        # 2. Single-pass K5-dual FP32 SwiGLU backward -> (h_col_hat, dg13_col_hat, dg13_row_hat)
                        h_col, dg13_col, dg13_row_hat = fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
                            g13,
                            dh,
                            cu_seqlens_m,
                            need_h_col=need_w2,
                            need_dg13_col=need_w13,
                            need_dg13_row=need_dx,
                            _boundary_flags=f_swiglu,
                            _flag_trusted=True,
                            _cu_blks=cu_blks,
                            _trusted=True,
                            _dev_ready=True,
                        )

                        # 3. w2 wgrad
                        if need_w2:
                            assert h_col is not None and dy_col is not None
                            dw2_3d = _sm90_bf16_grouped_varlen_k(
                                dy_col, h_col, cu_seqlens_m, out_dtype=ctx.w2_dtype
                            )
                            _run_block_scaled_fallback_varlen_k(
                                dw2_3d,
                                a=dy_c,
                                a_aux=None,
                                b=g13,
                                b_aux=None,
                                cu_i32=cu_seqlens_m,
                                flag_a=f_dy_col,
                                flag_b=f_swiglu[0:1],
                                total_k=rows,
                                m_out=dim,
                                n_out=e,
                                num_experts=n_local,
                                a_kind=1,
                                b_kind=2,
                                add_to_output=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            dw2 = dw2_3d.reshape(ctx.w2_shape)
                            del dw2_3d
                        del h_col, dy_col

                        # 4. w13 wgrad (preserves exact per-weight dtype & single-round finalization for mixed-dtype w1/w3!)
                        if need_w13:
                            assert dg13_col is not None and dh is not None and x_c is not None
                            x_col = quant_dequant_varlen_k_bf16(
                                x_c, cu_seqlens_m, _boundary_flag=f_x_col, _flag_trusted=True, _cu_blks=cu_blks, _trusted=True, _dev_ready=True
                            )

                            def _compute_w13_grad_for_dtype(target_dtype: torch.dtype) -> Tensor:
                                buf = _sm90_bf16_grouped_varlen_k(
                                    dg13_col, x_col, cu_seqlens_m, out_dtype=target_dtype
                                )
                                _run_block_scaled_fallback_varlen_k(
                                    buf,
                                    a=g13,
                                    a_aux=dh,
                                    b=x_c,
                                    b_aux=None,
                                    cu_i32=cu_seqlens_m,
                                    flag_a=f_swiglu[1:2],
                                    flag_b=f_x_col,
                                    total_k=rows,
                                    m_out=2 * e,
                                    n_out=dim,
                                    num_experts=n_local,
                                    a_kind=2,
                                    b_kind=1,
                                    add_to_output=False,
                                    _mark_out=False,
                                    _inputs_ready=True,
                                    _dev_ready=True,
                                )
                                return buf

                            if ctx.has_w13:
                                dw13_3d = _compute_w13_grad_for_dtype(ctx.w13_dtype)
                                dw13 = dw13_3d.reshape(ctx.w13_shape)
                                del dw13_3d
                            else:
                                if need_w1 and need_w3 and ctx.w1_dtype != ctx.w3_dtype:
                                    dw13_w1 = _compute_w13_grad_for_dtype(ctx.w1_dtype)
                                    dw1 = dw13_w1.reshape(n_local * e, 2, dim)[:, 0].contiguous()
                                    del dw13_w1
                                    dw13_w3 = _compute_w13_grad_for_dtype(ctx.w3_dtype)
                                    dw3 = dw13_w3.reshape(n_local * e, 2, dim)[:, 1].contiguous()
                                    del dw13_w3
                                else:
                                    acc_dtype = ctx.w1_dtype if need_w1 else ctx.w3_dtype
                                    dw13_3d = _compute_w13_grad_for_dtype(acc_dtype)
                                    if need_w1:
                                        dw1 = dw13_3d.reshape(n_local * e, 2, dim)[:, 0].contiguous()
                                    if need_w3:
                                        dw3 = dw13_3d.reshape(n_local * e, 2, dim)[:, 1].contiguous()
                                    del dw13_3d
                            del x_col
                        del dg13_col

                        # 5. w13 dgrad -> dx
                        if need_dx:
                            assert dg13_row_hat is not None and dh is not None
                            _, w13_3d = _unpack_w13_3d(w1, w3, w13, n_local, dim)
                            w13_in = w13_3d
                            if cur_cached_w13 is not None and cur_cached_w13_flag is not None:
                                w13_dg_hat = cur_cached_w13
                                w13_dg_flag = cur_cached_w13_flag
                            else:
                                w13_dg_hat = (
                                    quant_dequant_32x32_bf16(w13_in, _boundary_flag=f_w13, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                    if ctx.use_32x32_weights
                                    else quant_dequant_1x32_col_bf16(w13_in, _boundary_flag=f_w13, _flag_trusted=True, _trusted=True, _dev_ready=True)
                                )
                                w13_dg_flag = f_w13
                            dx = _sm90_bf16_grouped_varlen_m(
                                dg13_row_hat, w13_dg_hat, cu_seqlens_m, b_is_nk=False, out_dtype=x_dtype
                            )
                            _run_block_scaled_fallback_varlen_m(
                                dx,
                                a=g13,
                                a_aux=dh,
                                b=w13_in,
                                b_sf=None,
                                cu_i32=cu_seqlens_m,
                                flag_a=f_swiglu[2:3],
                                flag_b=w13_dg_flag,
                                total_m=rows,
                                n_out=dim,
                                k_dim=2 * e,
                                num_experts=n_local,
                                a_kind=4,
                                b_kind=(2 if ctx.use_32x32_weights else 3),
                                b_is_nk=False,
                                _mark_out=False,
                                _inputs_ready=True,
                                _dev_ready=True,
                            )
                            del w13_dg_hat, w13_3d, w13_in
                        del dg13_row_hat, dh
                    if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                    if bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                        break
                    cached_w2 = None
                    cached_w13 = None
                    cached_w2_flag = None
                    cached_w13_flag = None

        if bwd_capturing:
            _record_graph_mutated_tensor(dx, fresh=True)
            _record_graph_mutated_tensor(dw2, fresh=True)
            _record_graph_mutated_tensor(dw1, fresh=True)
            _record_graph_mutated_tensor(dw3, fresh=True)
            _record_graph_mutated_tensor(dw13, fresh=True)
        _mark_holder_bwd_done(holder)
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
    _assert_supported_mxfp8_dtype("x", x)
    _assert_supported_mxfp8_dtype("w2", w2)
    if w1 is not None:
        _assert_supported_mxfp8_dtype("w1", w1)
    if w3 is not None:
        _assert_supported_mxfp8_dtype("w3", w3)
    if w13 is not None:
        _assert_supported_mxfp8_dtype("w13", w13)
    _require_aligned_tensor("x", x)
    _require_aligned_tensor("w2", w2)
    if w1 is not None:
        _require_aligned_tensor("w1", w1)
    if w3 is not None:
        _require_aligned_tensor("w3", w3)
    if w13 is not None:
        _require_aligned_tensor("w13", w13)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x, got {tuple(x.shape)}")
    total_rows = int(x.shape[0])
    cu_seqlens_m = _group_sizes_to_cu_seqlens_i32(
        group_sizes, n_local_experts, x.device, expected_total_rows=total_rows
    )
    with _trust_validated_cu(cu_seqlens_m, total_rows):
        return _call_autograd_apply(
            _Sm90Mxfp8GroupedExpertsFunc,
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


def sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x_2d: Tensor, w0: Tensor, w1: Tensor) -> Tensor:
    """No-grad MXFP8 tanh-GELU MLP on SM90 (zero ``sf_128x4`` traffic)."""
    _assert_supported_mxfp8_dtype("x_2d", x_2d)
    _assert_supported_mxfp8_dtype("w0", w0)
    _assert_supported_mxfp8_dtype("w1", w1)
    _require_aligned_tensor("x_2d", x_2d)
    _require_aligned_tensor("w0", w0)
    _require_aligned_tensor("w1", w1)
    _reject_unsupported_ad("sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad", ("x_2d", x_2d), ("w0", w0), ("w1", w1))
    if x_2d.ndim < 1:
        raise ValueError(f"Expected x_2d.ndim >= 1, got shape {tuple(x_2d.shape)}")
    if w0.ndim != 2 or w1.ndim != 2:
        raise ValueError(f"Expected 2D weights w0, w1, got {tuple(w0.shape)} and {tuple(w1.shape)}")
    dev = x_2d.device
    _require_mxfp8_triton_cuda(dev, "sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad")
    orig_shape = tuple(x_2d.shape)
    k = int(orig_shape[-1])
    m = int(orig_shape[0]) if x_2d.ndim == 2 else int(math.prod(orig_shape[:-1]))
    h = int(w0.shape[0])
    n = int(w1.shape[0])
    if int(w0.shape[1]) != k or int(w1.shape[1]) != h:
        raise ValueError(
            f"MLP weight shape mismatch: x={orig_shape}, w0={tuple(w0.shape)}, w1={tuple(w1.shape)}"
        )
    if (k & 31) != 0 or (h & 31) != 0 or (n & 31) != 0:
        raise ValueError(f"MLP dims (k={k}, h={h}, n={n}) must be divisible by {MXFP8_BLOCK_SIZE}")
    _assert_same_device("x_2d", x_2d, "w0", w0)
    _assert_same_device("x_2d", x_2d, "w1", w1)
    x_dtype = x_2d.dtype
    with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
        x_res = _to_contiguous_resolved(x_2d)
        x_c = x_res if x_res.ndim == 2 else x_res.view(m, k)
        flags = _alloc_boundary_flag(dev, 2)
        f0, f1 = flags[0:1], flags[1:2]

        w0_in = _to_contiguous_resolved(w0)
        w0_hat = quant_dequant_32x32_bf16(w0_in, _boundary_flag=f0, _flag_trusted=True, _trusted=True, _dev_ready=True)
        x_hat = quant_dequant_1x32_row_bf16(x_c, _boundary_flag=f0, _flag_trusted=True, _trusted=True, _dev_ready=True)
        preact = _mm_with_dtype(x_hat, w0_hat.t(), x_dtype, _aligned=True)
        _run_block_scaled_fallback_varlen_m(
            preact,
            a=x_c,
            a_aux=None,
            b=w0_in,
            b_sf=None,
            cu_i32=None,
            flag_a=f0,
            flag_b=f0,
            total_m=m,
            n_out=h,
            k_dim=k,
            num_experts=1,
            a_kind=1,
            b_kind=2,
            b_is_nk=True,
            _mark_out=False,
            _inputs_ready=True,
            _dev_ready=True,
        )
        del x_hat, w0_hat, w0_in

        post_hat = fused_tanh_gelu_quant_dequant_1x32_bf16(preact, _boundary_flag=f1, _flag_trusted=True, _trusted=True, _dev_ready=True)
        w1_in = _to_contiguous_resolved(w1)
        w1_hat = quant_dequant_32x32_bf16(w1_in, _boundary_flag=f1, _flag_trusted=True, _trusted=True, _dev_ready=True)
        out_2d = _mm_with_dtype(post_hat, w1_hat.t(), x_dtype, _aligned=True)
        _run_block_scaled_fallback_varlen_m(
            out_2d,
            a=preact,
            a_aux=None,
            b=w1_in,
            b_sf=None,
            cu_i32=None,
            flag_a=f1,
            flag_b=f1,
            total_m=m,
            n_out=n,
            k_dim=h,
            num_experts=1,
            a_kind=3,
            b_kind=2,
            b_is_nk=True,
            _mark_out=False,
            _inputs_ready=True,
            _dev_ready=True,
        )
        out_shape = (*orig_shape[:-1], n)
        out = out_2d if out_2d.shape == out_shape else out_2d.view(out_shape)
    _record_graph_mutated_tensor(out, fresh=True)
    return out


class _Sm90Mxfp8TanhGeluMLPFunc(torch.autograd.Function):
    """Fused 2-layer MXFP8 tanh-GELU MLP on SM90 (``bf16`` backend, FP32-direct bwd activation quant)."""

    @staticmethod
    def forward(ctx, x_in: Tensor, w0: Tensor, w1: Tensor, cache_mxfp8_weights: bool) -> Tensor:
        _assert_supported_mxfp8_dtype("x", x_in)
        _assert_supported_mxfp8_dtype("w0", w0)
        _assert_supported_mxfp8_dtype("w1", w1)
        _assert_same_device("x", x_in, "w0", w0)
        _assert_same_device("x", x_in, "w1", w1)
        dev = x_in.device
        _require_mxfp8_triton_cuda(dev, "_Sm90Mxfp8TanhGeluMLPFunc")
        if x_in.ndim < 1:
            raise ValueError(f"Expected x.ndim >= 1, got shape {tuple(x_in.shape)}")
        if w0.ndim != 2 or w1.ndim != 2:
            raise ValueError(f"Expected 2D weights w0, w1, got {tuple(w0.shape)} and {tuple(w1.shape)}")
        orig_shape = tuple(x_in.shape)
        k = int(orig_shape[-1])
        m = int(orig_shape[0]) if x_in.ndim == 2 else int(math.prod(orig_shape[:-1]))
        h = int(w0.shape[0])
        n = int(w1.shape[0])
        if int(w0.shape[1]) != k or int(w1.shape[1]) != h:
            raise ValueError(
                f"MLP weight shape mismatch: x={orig_shape}, w0={tuple(w0.shape)}, w1={tuple(w1.shape)}"
            )
        if (k & 31) != 0 or (h & 31) != 0 or (n & 31) != 0:
            raise ValueError(f"MLP dims (k={k}, h={h}, n={n}) must be divisible by {MXFP8_BLOCK_SIZE}")
        x_dtype = x_in.dtype

        need_x_f = bool(ctx.needs_input_grad[0])
        need_w0_f = bool(ctx.needs_input_grad[1])
        need_w1_f = bool(ctx.needs_input_grad[2])
        need_any_f = need_x_f or need_w0_f or need_w1_f
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        holder: Optional[_EagerSavedHolder] = None
        with snap_ctx:
            try:
                with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                    fwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                    in_flight_orig: Tuple[Optional[Tensor], ...] = (x_in, None, w0, w1)
                    if fwd_capturing:
                        x_res = _to_contiguous_resolved(x_in)
                        x_c = x_res if x_res.ndim == 2 else x_res.view(m, k)
                        w0_c = _to_contiguous_resolved(w0)
                        w1_c = _to_contiguous_resolved(w1)
                        if need_w0_f and x_c.numel() > 0 and _shares_version_counter(x_c, x_in):
                            x_c = x_c.clone()
                        if need_x_f and w0_c.numel() > 0 and _shares_version_counter(w0_c, w0):
                            w0_c = w0_c.clone()
                        if (need_x_f or need_w0_f) and w1_c.numel() > 0 and _shares_version_counter(w1_c, w1):
                            w1_c = w1_c.clone()
                        w0_ver = w1_ver = -1
                        can_cache_w0 = False
                        can_cache_w1 = False
                    else:
                        if cache_mxfp8_weights:
                            w0_ver = _safe_tensor_version(w0)
                            w1_ver = _safe_tensor_version(w1)
                            can_cache_w0 = w0_ver >= 0
                            can_cache_w1 = w1_ver >= 0
                        else:
                            w0_ver = w1_ver = -1
                            can_cache_w0 = False
                            can_cache_w1 = False
                        # P0 #5 & #6: Register ALL forward inputs BEFORE normalizing non-contiguous operands!
                        holder = _register_eager_saved_holder(
                            ctx,
                            in_flight_orig,
                            is_captured=False,
                            dev=dev,
                            keep_in_flight=True,
                        )
                    while True:
                        _fwd_rgen = _CG_REPLAY_GEN[0]
                        if fwd_capturing:
                            x_op = x_c
                            w0_in = w0_c
                            w1_in = w1_c
                        else:
                            x_src = x_in
                            w0_src = w0
                            w1_src = w1
                            if holder is not None and holder.snap_bundle is not None:
                                s_tup, s_evs = holder.snap_bundle
                                _wait_and_record_snap_events(s_evs, s_tup, dev)
                                if s_tup[0] is not None:
                                    x_src = s_tup[0]
                                if s_tup[2] is not None:
                                    w0_src = s_tup[2]
                                    can_cache_w0 = False
                                    w0_ver = -1
                                if s_tup[3] is not None:
                                    w1_src = s_tup[3]
                                    can_cache_w1 = False
                                    w1_ver = -1
                            x_res = _to_contiguous_resolved(x_src)
                            x_c = x_res if x_res.ndim == 2 else x_res.view(m, k)
                            x_op = x_c
                            w0_in = _to_contiguous_resolved(w0_src)
                            w1_in = _to_contiguous_resolved(w1_src)
                        flags = _alloc_boundary_flag(dev, 4, _dev_ready=True, _is_capturing=fwd_capturing)
                        f_x, f_w0, f_post, f_w1 = flags[0:1], flags[1:2], flags[2:3], flags[3:4]

                        w0_hat = quant_dequant_32x32_bf16(w0_in, _boundary_flag=f_w0, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        x_hat = quant_dequant_1x32_row_bf16(x_op, _boundary_flag=f_x, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        preact = _mm_with_dtype(x_hat, w0_hat.t(), x_dtype, _aligned=True)
                        _run_block_scaled_fallback_varlen_m(
                            preact,
                            a=x_op,
                            a_aux=None,
                            b=w0_in,
                            b_sf=None,
                            cu_i32=None,
                            flag_a=f_x,
                            flag_b=f_w0,
                            total_m=m,
                            n_out=h,
                            k_dim=k,
                            num_experts=1,
                            a_kind=1,
                            b_kind=2,
                            b_is_nk=True,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        del x_hat
                        ctx.cached_w0 = w0_hat if can_cache_w0 else None
                        ctx.cached_w0_flag = f_w0 if can_cache_w0 else None
                        del w0_hat

                        post_hat = fused_tanh_gelu_quant_dequant_1x32_bf16(preact, _boundary_flag=f_post, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        w1_hat = quant_dequant_32x32_bf16(w1_in, _boundary_flag=f_w1, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        out_shape = (*orig_shape[:-1], n)
                        if len(out_shape) == 2:
                            out_2d = _mm_with_dtype(post_hat, w1_hat.t(), x_dtype, _aligned=True)
                            out = out_2d
                        else:
                            out = torch.empty(out_shape, dtype=x_dtype, device=dev)
                            out_2d = out.view(m, n)
                            _mm_with_dtype(post_hat, w1_hat.t(), x_dtype, _aligned=True, out=out_2d)
                        _run_block_scaled_fallback_varlen_m(
                            out_2d,
                            a=preact,
                            a_aux=None,
                            b=w1_in,
                            b_sf=None,
                            cu_i32=None,
                            flag_a=f_post,
                            flag_b=f_w1,
                            total_m=m,
                            n_out=n,
                            k_dim=h,
                            num_experts=1,
                            a_kind=3,
                            b_kind=2,
                            b_is_nk=True,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        del post_hat, out_2d
                        ctx.cached_w1 = w1_hat if can_cache_w1 else None
                        ctx.cached_w1_flag = f_w1 if can_cache_w1 else None
                        del w1_hat
                        if fwd_capturing or _CG_REPLAY_GEN[0] == _fwd_rgen:
                            break
                if fwd_capturing:
                    save_tuple = (
                        x_c if need_w0_f else None,
                        preact if need_any_f else None,
                        w0_c if need_x_f else None,
                        w1_c if (need_x_f or need_w0_f) else None,
                    )
                    _record_graph_mutated_tensor(out, fresh=True)
                    _record_graph_mutated_tensor(preact, fresh=True)
                    if save_tuple[0] is not None and not _shares_version_counter(save_tuple[0], x_in):
                        _record_graph_mutated_tensor(save_tuple[0], fresh=True)
                    if save_tuple[2] is not None and not _shares_version_counter(save_tuple[2], w0):
                        _record_graph_mutated_tensor(save_tuple[2], fresh=True)
                    if save_tuple[3] is not None and not _shares_version_counter(save_tuple[3], w1):
                        _record_graph_mutated_tensor(save_tuple[3], fresh=True)
                    ctx._cg_replay_cnts, ctx._cg_unreg_guard = _capture_replay_guard_state(dev)
                    ctx.save_for_backward(*save_tuple)
                    ctx._cg_eager_holder = (
                        _register_eager_saved_holder(
                            ctx,
                            save_tuple,
                            owner_cnts=ctx._cg_replay_cnts,
                            owner_guard=ctx._cg_unreg_guard,
                            is_captured=True,
                            dev=dev,
                        )
                        if need_any_f
                        else None
                    )
                else:
                    save_tuple = (
                        x_c if need_w0_f else None,
                        preact if need_any_f else None,
                        w0 if need_x_f else None,
                        w1 if (need_x_f or need_w0_f) else None,
                    )
                    ctx._cg_replay_cnts = ()
                    ctx._cg_unreg_guard = None
                    ctx.save_for_backward(*save_tuple)
                    if holder is not None:
                        if need_any_f:
                            holder.finalize_saved_slots(save_tuple, in_flight_orig)
                            _refresh_holder_pre_cap_ev(holder, dev)
                            _snapshot_holder_if_replay_pending(holder)
                            ctx._cg_eager_holder = holder
                        else:
                            holder.clear_refs()
                            ctx._cg_eager_holder = None
                    else:
                        ctx._cg_eager_holder = None
            except BaseException:
                if holder is not None:
                    holder.clear_refs()
                raise

        ctx.dev = dev
        ctx.m = m
        ctx.n = n
        ctx.w0_dtype = w0.dtype
        ctx.w1_dtype = w1.dtype
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x_dtype
        ctx.w0_ver = w0_ver
        ctx.w1_ver = w1_ver
        return out

    @staticmethod
    def backward(ctx, dy: Tensor):
        if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
            _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
        dev = ctx.dev
        holder = getattr(ctx, "_cg_eager_holder", None)
        raw_x_c, raw_preact, raw_w0, raw_w1 = _unpack_saved_with_holder(ctx, holder, dev)
        if dy.device != dev:
            raise ValueError(f"Device mismatch: expected dy on {dev}, got {dy.device}")
        _assert_supported_mxfp8_dtype("dy", dy)
        _require_aligned_tensor("dy", dy)
        x_dtype = ctx.x_dtype
        w0_hat = ctx.cached_w0
        w1_hat = ctx.cached_w1
        w0_flag = ctx.cached_w0_flag
        w1_flag = ctx.cached_w1_flag
        ctx.cached_w0 = None
        ctx.cached_w1 = None
        ctx.cached_w0_flag = None
        ctx.cached_w1_flag = None

        need_x = bool(ctx.needs_input_grad[0])
        need_w0 = bool(ctx.needs_input_grad[1])
        need_w1 = bool(ctx.needs_input_grad[2])
        if not (need_x or need_w0 or need_w1):
            _mark_holder_bwd_done(holder)
            return None, None, None, None

        dx: Optional[Tensor] = None
        dw0: Optional[Tensor] = None
        dw1: Optional[Tensor] = None
        need_dpost = need_x or need_w0
        bwd_capturing = False
        m = int(ctx.m)
        n = int(ctx.n)
        dy_res = _to_contiguous_resolved(dy)
        dy_c_orig = dy_res if dy_res.ndim == 2 else dy_res.view(m, n)
        snap_ctx = _CG_SNAP_LOCK if _CG_SNAP_LOCK is not None else _NULL_CTX
        with snap_ctx:
            with _maybe_cuda_device(dev), _suppress_internal_capture_recording():
                bwd_capturing = _is_cuda_stream_capturing(dev, _dev_ready=True)
                while True:
                    if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                    _bwd_rgen = _CG_REPLAY_GEN[0]
                    x_c, preact, w0, w1 = _upgrade_bwd_operands_from_holder(
                        holder, (raw_x_c, raw_preact, raw_w0, raw_w1), dev, bwd_capturing
                    )
                    cur_w0_hat = None if (w0 is not raw_w0) else w0_hat
                    cur_w0_flag = None if (w0 is not raw_w0) else w0_flag
                    cur_w1_hat = None if (w1 is not raw_w1) else w1_hat
                    cur_w1_flag = None if (w1 is not raw_w1) else w1_flag
                    dy_c = dy_c_orig
                    if need_w0:
                        assert x_c is not None
                        x_c = _normalize_unpacked_saved(x_c, dev)
                        if x_c.ndim != 2:
                            x_c = x_c.view(m, int(x_c.numel() // m) if m > 0 else int(x_c.shape[-1]))
                    assert preact is not None
                    preact = _normalize_unpacked_saved(preact, dev)
                    if cur_w0_hat is not None or cur_w1_hat is not None:
                        if cur_w0_hat is not None and (bwd_capturing or w0 is None or _safe_tensor_version(w0) != ctx.w0_ver):
                            cur_w0_hat = None
                            cur_w0_flag = None
                        if cur_w1_hat is not None and (bwd_capturing or w1 is None or _safe_tensor_version(w1) != ctx.w1_ver):
                            cur_w1_hat = None
                            cur_w1_flag = None
                    if need_dpost:
                        assert w1 is not None
                        w1 = _normalize_unpacked_saved(w1, dev)
                    if need_x:
                        assert w0 is not None
                        w0 = _normalize_unpacked_saved(w0, dev)
                    flags = _alloc_boundary_flag(dev, 4, _dev_ready=True, _is_capturing=bwd_capturing)
                    f_dpost, f_dw1, f_dx, f_dw0 = flags[0:1], flags[1:2], flags[2:3], flags[3:4]

                    dy_col: Optional[Tensor] = (
                        quant_dequant_1x32_col_bf16(dy_c, _boundary_flag=f_dw1, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        if need_w1
                        else None
                    )
                    if need_dpost:
                        assert w1 is not None
                        w1_in = _to_contiguous_resolved(w1)
                        if cur_w1_hat is None or cur_w1_flag is None:
                            cur_w1_hat = quant_dequant_32x32_bf16(w1_in, _boundary_flag=f_dpost, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            cur_w1_flag = f_dpost
                        dy_row_hat = quant_dequant_1x32_row_bf16(dy_c, _boundary_flag=f_dpost, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        dpost = _mm_with_dtype(dy_row_hat, cur_w1_hat, x_dtype, _aligned=True)
                        _run_block_scaled_fallback_varlen_m(
                            dpost,
                            a=dy_c,
                            a_aux=None,
                            b=w1_in,
                            b_sf=None,
                            cu_i32=None,
                            flag_a=f_dpost,
                            flag_b=cur_w1_flag,
                            total_m=m,
                            n_out=int(w1_in.shape[1]),
                            k_dim=n,
                            num_experts=1,
                            a_kind=1,
                            b_kind=2,
                            b_is_nk=False,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        del dy_row_hat, cur_w1_hat, w1_in
                        # Quantize recomputed post and dpre directly from FP32 (matching forward's FP32->E4M3 semantics!)
                        post_f32, dpre_f32 = fused_tanh_gelu_fwd_bwd_bf16(
                            preact, dpost, out_dtype=torch.float32, _trusted=True, _dev_ready=True
                        )
                        del dpost
                    else:
                        post_f32, dpre_f32 = fused_tanh_gelu_fwd_bwd_bf16(
                            preact, torch.zeros_like(preact), out_dtype=torch.float32, _trusted=True, _dev_ready=True
                        )

                    if need_w1:
                        assert dy_col is not None
                        post_col = quant_dequant_1x32_col_bf16(post_f32, _boundary_flag=f_dw1, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        dw1 = _mm_with_dtype(dy_col.t(), post_col, ctx.w1_dtype, _aligned=True)
                        _run_block_scaled_fallback_varlen_k(
                            dw1,
                            a=dy_c,
                            a_aux=None,
                            b=post_f32,
                            b_aux=None,
                            cu_i32=None,
                            flag_a=f_dw1,
                            flag_b=f_dw1,
                            total_k=m,
                            m_out=n,
                            n_out=int(post_f32.shape[1]),
                            num_experts=1,
                            a_kind=1,
                            b_kind=1,
                            add_to_output=False,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        del post_col
                    del dy_col, post_f32

                    dpre_row_hat: Optional[Tensor] = (
                        quant_dequant_1x32_row_bf16(dpre_f32, _boundary_flag=f_dx, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        if need_x
                        else None
                    )
                    dpre_col: Optional[Tensor] = (
                        quant_dequant_1x32_col_bf16(dpre_f32, _boundary_flag=f_dw0, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        if need_w0
                        else None
                    )

                    if need_x:
                        assert dpre_row_hat is not None
                        w0_in = _to_contiguous_resolved(w0)
                        if cur_w0_hat is None or cur_w0_flag is None:
                            cur_w0_hat = quant_dequant_32x32_bf16(w0_in, _boundary_flag=f_dx, _flag_trusted=True, _trusted=True, _dev_ready=True)
                            cur_w0_flag = f_dx
                        dx_2d = _mm_with_dtype(dpre_row_hat, cur_w0_hat, x_dtype, _aligned=True)
                        _run_block_scaled_fallback_varlen_m(
                            dx_2d,
                            a=dpre_f32,
                            a_aux=None,
                            b=w0_in,
                            b_sf=None,
                            cu_i32=None,
                            flag_a=f_dx,
                            flag_b=cur_w0_flag,
                            total_m=m,
                            n_out=int(w0_in.shape[1]),
                            k_dim=int(dpre_f32.shape[1]),
                            num_experts=1,
                            a_kind=1,
                            b_kind=2,
                            b_is_nk=False,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        dx = dx_2d if dx_2d.shape == ctx.orig_shape else dx_2d.view(ctx.orig_shape)
                        del cur_w0_hat, w0_in
                    else:
                        del cur_w0_hat
                    del dpre_row_hat

                    if need_w0:
                        assert dpre_col is not None and x_c is not None
                        x_col = quant_dequant_1x32_col_bf16(x_c, _boundary_flag=f_dw0, _flag_trusted=True, _trusted=True, _dev_ready=True)
                        dw0 = _mm_with_dtype(dpre_col.t(), x_col, ctx.w0_dtype, _aligned=True)
                        _run_block_scaled_fallback_varlen_k(
                            dw0,
                            a=dpre_f32,
                            a_aux=None,
                            b=x_c,
                            b_aux=None,
                            cu_i32=None,
                            flag_a=f_dw0,
                            flag_b=f_dw0,
                            total_k=m,
                            m_out=int(dpre_f32.shape[1]),
                            n_out=int(x_c.shape[1]),
                            num_experts=1,
                            a_kind=1,
                            b_kind=1,
                            add_to_output=False,
                            _mark_out=False,
                            _inputs_ready=True,
                            _dev_ready=True,
                        )
                        del x_col
                    del dpre_col, dpre_f32
                    if ctx._cg_replay_cnts or ctx._cg_unreg_guard is not None:
                        _check_cg_replay_cnts(ctx._cg_replay_cnts, ctx._cg_unreg_guard)
                    if bwd_capturing or _CG_REPLAY_GEN[0] == _bwd_rgen:
                        break
                    w0_hat = None
                    w1_hat = None
                    w0_flag = None
                    w1_flag = None
        if bwd_capturing:
            _record_graph_mutated_tensor(dx, fresh=True)
            _record_graph_mutated_tensor(dw0, fresh=True)
            _record_graph_mutated_tensor(dw1, fresh=True)
        _mark_holder_bwd_done(holder)

        return dx, dw0, dw1, None


def sm90_mxfp8_tanh_gelu_mlp_fn(
    x: Tensor,
    w0: Tensor,
    w1: Tensor,
    *,
    cache_mxfp8_weights: bool = False,
) -> Tensor:
    """Exact MXFP8 2-layer tanh-GELU MLP ``fc1(tanh_gelu(fc0(x)))``."""
    _assert_supported_mxfp8_dtype("x", x)
    _assert_supported_mxfp8_dtype("w0", w0)
    _assert_supported_mxfp8_dtype("w1", w1)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got shape {tuple(x.shape)}")
    if w0.ndim != 2 or w1.ndim != 2:
        raise ValueError(f"Expected 2D weights w0, w1, got {tuple(w0.shape)} and {tuple(w1.shape)}")
    orig_shape = x.shape
    k = int(orig_shape[-1])
    h = int(w0.shape[0])
    n = int(w1.shape[0])
    if int(w0.shape[1]) != k or int(w1.shape[1]) != h:
        raise ValueError(
            f"MLP weight shape mismatch: x={tuple(orig_shape)}, w0={tuple(w0.shape)}, w1={tuple(w1.shape)}"
        )
    m = int(orig_shape[0]) if x.ndim == 2 else int(math.prod(orig_shape[:-1]))
    if (
        m == 0
        or k == 0
        or h == 0
        or n == 0
        or (k & 31) != 0
        or (h & 31) != 0
        or (n & 31) != 0
    ):
        return _linear_fallback(F.gelu(_linear_fallback(x, w0), approximate="tanh"), w1)
    if not torch.is_grad_enabled():
        return sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x, w0, w1)
    return _call_autograd_apply(_Sm90Mxfp8TanhGeluMLPFunc, x, w0, w1, bool(cache_mxfp8_weights))


__all__ = [
    "sm90_mxfp8_enabled",
    "sm90_mxfp8_available",
    "sm90_mxfp8_gemm_backend",
    "sm90_mxfp8_grouped_backend",
    "register_sm90_wgmma_backend",
    "sm90_act_qd_dedup_scope",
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
