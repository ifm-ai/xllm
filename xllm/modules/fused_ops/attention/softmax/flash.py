from contextlib import nullcontext
import math
import os
from typing import Dict, Optional, Tuple

import torch
from torch.autograd.function import FunctionCtx

FLASH_ATTN_3 = os.getenv("ENABLE_FLASH_ATTENTION_3", "FALSE").lower() == "true"
FLASH_ATTN_4 = os.getenv("ENABLE_FLASH_ATTENTION_4", "FALSE").lower() == "true"
if FLASH_ATTN_4:
    from flash_attn.cute.interface import _flash_attn_fwd as _flash_attn_4_fwd
    from flash_attn.cute.interface import _flash_attn_bwd as _flash_attn_4_bwd
    FLASH_ATTN_4 = True
    FLASH_ATTN_3 = False
elif FLASH_ATTN_3:
    # We need to import the CUDA kernels after importing torch
    import flash_attn_3._C  # Registers operators with PyTorch
    flash_attn_gpu = torch.ops.flash_attn_3
    FLASH_ATTN_4 = False
    FLASH_ATTN_3 = True
else:
    import flash_attn_2_cuda as flash_attn_gpu
    FLASH_ATTN_4 = False
    FLASH_ATTN_3 = False


# Locked FlashAttention-4 SM100 backward (`FlashAttentionBackwardSm100`) issues
# 1D bulk TMA transfers (`cp.reduce.async.bulk...add.f32` of 4-64 KiB on
# `dq_accum`/`dk_accum`/`dv_accum`, and `CopyBulkG2SOp` of 512 B on
# `dpsum`/`lse_log2`). Under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
# PyTorch maps 20 MiB VMM physical slabs while only guaranteeing 512 B tensor
# alignment; any 1D bulk TMA op crossing a 20 MiB slab boundary faults.
# Aligning those internal FP32 scratch buffers to 64 KiB (which divides both
# 2 MiB VMM pages and 20 MiB expandable segments exactly) eliminates all slab
# straddles without modifying locked FA4 or adding persistent HBM.
_FA4_VMM_DEFAULT_ALIGN_BYTES: int = 65536
_FA4_VMM_SLAB_BYTES: int = 20 * 1024 * 1024
_FA4_VMM_SAFE_CACHE_KEY: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None
_FA4_VMM_SAFE_CACHE_VAL: bool = False
_FA4_VMM_ALIGN_CACHE_KEY: Optional[str] = "__unset__"
_FA4_VMM_ALIGN_CACHE_VAL: int = _FA4_VMM_DEFAULT_ALIGN_BYTES
_FA4_VMM_MODE_CACHE: Dict[int, "_FA4VMMAlignedAllocMode"] = {}
_FA4_VMM_STATS: Dict[str, int] = {
    "bwd_calls_wrapped": 0,
    "aligned_allocs": 0,
    "aligned_zeros": 0,
}


def _alloc_conf_has_expandable_segments(conf: Optional[str]) -> bool:
    if not conf:
        return False
    for token in conf.split(","):
        parts = token.strip().split(":", 1)
        if len(parts) == 2 and parts[0].strip().lower() == "expandable_segments":
            return parts[1].strip().lower() in ("true", "1", "yes", "on")
    return False


def fa4_vmm_safe_alloc_enabled() -> bool:
    """Return True when FA4 backward FP32 scratch allocations should be VMM-aligned.

    Defaults to enabled whenever ``expandable_segments:True`` is active in
    ``PYTORCH_CUDA_ALLOC_CONF`` / ``PYTORCH_ALLOC_CONF``. Can be explicitly
    forced on/off with ``XLLM_FA4_VMM_SAFE_ALLOC=1|0``.
    """
    global _FA4_VMM_SAFE_CACHE_KEY, _FA4_VMM_SAFE_CACHE_VAL
    env_flag = os.getenv("XLLM_FA4_VMM_SAFE_ALLOC")
    cuda_conf = os.getenv("PYTORCH_CUDA_ALLOC_CONF")
    alloc_conf = os.getenv("PYTORCH_ALLOC_CONF")
    key = (env_flag, cuda_conf, alloc_conf)
    if key == _FA4_VMM_SAFE_CACHE_KEY:
        return _FA4_VMM_SAFE_CACHE_VAL

    if env_flag is not None and env_flag.strip().lower() not in ("", "auto"):
        val = env_flag.strip().lower() in ("1", "true", "yes", "on")
    else:
        val = (
            _alloc_conf_has_expandable_segments(cuda_conf)
            or _alloc_conf_has_expandable_segments(alloc_conf)
        )
    _FA4_VMM_SAFE_CACHE_KEY = key
    _FA4_VMM_SAFE_CACHE_VAL = val
    return val


def _fa4_vmm_align_bytes() -> int:
    global _FA4_VMM_ALIGN_CACHE_KEY, _FA4_VMM_ALIGN_CACHE_VAL
    raw = os.getenv("XLLM_FA4_VMM_ALIGN_BYTES")
    if raw == _FA4_VMM_ALIGN_CACHE_KEY:
        return _FA4_VMM_ALIGN_CACHE_VAL
    if raw is None or not raw.strip():
        align = _FA4_VMM_DEFAULT_ALIGN_BYTES
    else:
        align = int(raw.strip())
        if align < _FA4_VMM_DEFAULT_ALIGN_BYTES or (align & (align - 1)) != 0 or (_FA4_VMM_SLAB_BYTES % align) != 0:
            raise ValueError(
                f"XLLM_FA4_VMM_ALIGN_BYTES must be a power of 2 in [{_FA4_VMM_DEFAULT_ALIGN_BYTES}, 4194304] "
                f"dividing 20 MiB, got {align}"
            )
    _FA4_VMM_ALIGN_CACHE_KEY = raw
    _FA4_VMM_ALIGN_CACHE_VAL = align
    return align


def get_fa4_vmm_safe_alloc_stats() -> Dict[str, int]:
    return dict(_FA4_VMM_STATS)


def reset_fa4_vmm_safe_alloc_stats() -> None:
    for k in _FA4_VMM_STATS:
        _FA4_VMM_STATS[k] = 0


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None)
    return bool(fn()) if fn is not None else False


def _parse_empty_shape(args: tuple, kwargs: dict) -> Optional[Tuple[int, ...]]:
    if args:
        if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)):
            shape = tuple(args[0])
        else:
            shape = tuple(args)
    elif "size" in kwargs:
        s = kwargs["size"]
        if isinstance(s, (tuple, list, torch.Size)):
            shape = tuple(s)
        else:
            return None
    else:
        return None
    for d in shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            return None
    return shape


class _FA4VMMAlignedAllocMode(torch.overrides.TorchFunctionMode):
    """Thread-local mode aligning FA4 backward FP32 CUDA scratch tensors to ``align_bytes``."""

    def __init__(self, align_bytes: int) -> None:
        super().__init__()
        self._align_bytes = align_bytes
        self._align_mask = align_bytes - 1

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func is not torch.empty and func is not torch.zeros:
            return func(*args, **kwargs)
        if (
            kwargs.get("out") is not None
            or kwargs.get("pin_memory", False)
            or kwargs.get("requires_grad", False)
            or kwargs.get("layout", torch.strided) != torch.strided
            or kwargs.get("memory_format", torch.contiguous_format)
            not in (None, torch.contiguous_format)
        ):
            return func(*args, **kwargs)

        dtype = kwargs.get("dtype")
        if dtype is None:
            dtype = torch.get_default_dtype()
        if dtype != torch.float32:
            return func(*args, **kwargs)

        dev = kwargs.get("device")
        if dev is None:
            dev = torch.get_default_device()
        elif isinstance(dev, str):
            dev = torch.device(dev)
        elif isinstance(dev, int):
            dev = torch.device("cuda", dev)
        if not isinstance(dev, torch.device) or dev.type != "cuda":
            return func(*args, **kwargs)

        shape = _parse_empty_shape(args, kwargs)
        if not shape:
            return func(*args, **kwargs)
        numel = math.prod(shape)
        if numel == 0:
            return func(*args, **kwargs)

        elem_size = 4  # torch.float32
        pad_elems = self._align_bytes // elem_size
        raw = torch.empty((numel + pad_elems,), dtype=dtype, device=dev)
        ptr = raw.data_ptr()
        rem = ptr & self._align_mask
        off_bytes = 0 if rem == 0 else (self._align_bytes - rem)
        off_elems = off_bytes // elem_size
        aligned = raw[off_elems : off_elems + numel].view(shape)
        if func is torch.zeros:
            aligned.zero_()
            _FA4_VMM_STATS["aligned_zeros"] += 1
        else:
            _FA4_VMM_STATS["aligned_allocs"] += 1
        return aligned


def _fa4_vmm_safe_alloc_ctx():
    if not fa4_vmm_safe_alloc_enabled() or _is_torch_compiling():
        return nullcontext()
    align = _fa4_vmm_align_bytes()
    mode = _FA4_VMM_MODE_CACHE.get(align)
    if mode is None:
        mode = _FA4VMMAlignedAllocMode(align)
        _FA4_VMM_MODE_CACHE[align] = mode
    _FA4_VMM_STATS["bwd_calls_wrapped"] += 1
    return mode


class FlashAttentionFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: Optional[torch.Tensor],
        cu_seqlens_k: Optional[torch.Tensor],
        max_seqlen_q: Optional[int],
        max_seqlen_k: Optional[int],
        scale: float,
        dropout: float = 0.0,
        use_causal_mask: bool = True,
        deterministic: bool = True,
        training: bool = True
    ) -> torch.Tensor:
        assert scale is not None
        p = dropout if training else 0.0

        if cu_seqlens_q is None:
            y, softmax_lse, rng_state = _flash_attention_fwd(
                q, k, v, scale, p, use_causal_mask,
            )
        else:
            fq = torch.flatten(q, 0, 1)
            fk = torch.flatten(k, 0, 1)
            fv = torch.flatten(v, 0, 1)
            y, softmax_lse, rng_state = _flash_attention_varlen_fwd(
                fq, fk, fv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, p, use_causal_mask,
            )
            y = y.view(q.shape)

        ctx.save_for_backward(q, k, v, y, softmax_lse, rng_state, cu_seqlens_q, cu_seqlens_k)
        # Non-Tensor attributes
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.scale = scale
        ctx.dropout = dropout
        ctx.use_causal_mask = use_causal_mask
        ctx.determinstic = deterministic
        return y

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        y_grad: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               None, None, None, None, None, None, None, None, None]:

        q, k, v, y, softmax_lse, rng_state, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        max_seqlen_q = ctx.max_seqlen_q
        max_seqlen_k = ctx.max_seqlen_k
        scale = ctx.scale
        dropout = ctx.dropout
        use_causal_mask = ctx.use_causal_mask
        determinstic = ctx.determinstic

        if cu_seqlens_q is None:
            q_grad, k_grad, v_grad = _flash_attention_bwd(
                y_grad, y, q, k, v, softmax_lse, scale, dropout, rng_state, use_causal_mask, determinstic,
            )
        else:
            fq = torch.flatten(q, 0, 1)
            fk = torch.flatten(k, 0, 1)
            fv = torch.flatten(v, 0, 1)
            y = torch.flatten(y, 0, 1)
            y_grad = torch.flatten(y_grad, 0, 1)
            q_grad, k_grad, v_grad = _flash_attention_varlen_bwd(
                y_grad, y, fq, fk, fv, softmax_lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                scale, dropout, rng_state, use_causal_mask, determinstic,
            )
            q_grad = q_grad.view(q.shape)
            k_grad = k_grad.view(k.shape)
            v_grad = v_grad.view(v.shape)

        return q_grad, k_grad, v_grad, None, None, None, None, None, None, None, None, None


flash_attention = FlashAttentionFunc.apply


def _flash_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    dropout: float = 0.0,
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert q.shape[3] % 8 == 0

    if FLASH_ATTN_4:
        out, softmax_lse, *rest = _flash_attn_4_fwd(
            q, k, v, softmax_scale=scale, causal=causal, return_lse=True,
            window_size_left=-1, window_size_right=-1
        )
        rng_state = None
    elif FLASH_ATTN_3:
        out, softmax_lse, *rest = flash_attn_gpu.fwd(
            q, k, v, None, None, None, None, None, None, None,  # k_new, v_new, qv, out, cu_seqlens_q/k/k_new
            None, None, None, None, None, None, None,  # seqused_q/k, max_seqlen_q/k, page_table, kv_batch_idx, leftpad_k,
            None, None, None, None, None, None,  # rotary_cos/sin, seqlens_rotary, q_descale, k_descale, v_descale,
            scale, causal, -1, -1, 0, 0.0,  # softmax_scale, causal, window_size, attn_chunk, softcap,
            True, None, 1, None, 0,  # rotary_interleaved, scheduler_metadata, num_splits, pack_gqa, sm_margin
        )
        rng_state = None
    else:
        out, softmax_lse, _, rng_state = flash_attn_gpu.fwd(
            q, k, v, None, None, dropout, scale, causal, -1, -1, 0.0, False, None
        )

    return out, softmax_lse, rng_state


def _flash_attention_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scale: float,
    dropout: float = 0.0,
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert q.shape[2] % 8 == 0

    if FLASH_ATTN_4:
        out, softmax_lse, *rest = _flash_attn_4_fwd(
            q, k, v, softmax_scale=scale, causal=causal, return_lse=True,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            window_size_left=-1, window_size_right=-1
        )
        rng_state = None
    elif FLASH_ATTN_3:
        out, softmax_lse, *rest = flash_attn_gpu.fwd(
            q, k, v, None, None, None, None,  # k_new, v_new, qv, out,
            cu_seqlens_q, cu_seqlens_k, None, None, None,  # cu_seqlens_k_new, seqused_q/k
            max_seqlen_q, max_seqlen_k, None, None, None,  # page_table, kv_batch_idx, leftpad_k,
            None, None, None, None, None, None,  # rotary_cos/sin, seqlens_rotary, q_descale, k_descale, v_descale,
            scale, causal, -1, -1, 0, 0.0,  # softmax_scale, causal, window_size, attn_chunk, softcap,
            True, None, 1, None, 0,  # rotary_interleaved, scheduler_metadata, num_splits, pack_gqa, sm_margin
        )
        rng_state = None
    else:
        out, softmax_lse, _, rng_state = flash_attn_gpu.varlen_fwd(
            q, k, v, None, cu_seqlens_q, cu_seqlens_k,
            None, None, None, None, max_seqlen_q, max_seqlen_k,
            dropout, scale, False, causal, -1, -1, 0.0, False, None,
        )

    return out, softmax_lse, rng_state


def _flash_attention_bwd(
    out_grad: torch.Tensor,
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_lse: torch.Tensor,
    scale: float,
    dropout: float = 0.0,
    rng_state: Optional[torch.Tensor] = None,
    causal: bool = True,
    deterministic: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert out_grad.shape[3] % 8 == 0

    q_grad, k_grad, v_grad = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    if FLASH_ATTN_4:
        with _fa4_vmm_safe_alloc_ctx():
            _flash_attn_4_bwd(
                q, k, v, out, out_grad, softmax_lse, scale, causal,
                dq=q_grad, dk=k_grad, dv=v_grad, deterministic=deterministic,
                window_size_left=-1, window_size_right=-1
            )
    elif FLASH_ATTN_3:
        flash_attn_gpu.bwd(
            out_grad, q, k, v, out, softmax_lse, q_grad, k_grad, v_grad,
            None, None, None, None, None, None,  # cu_seqlens_q/k, seqused_q/k, max_seqlen_q/k
            scale, causal, -1, -1, 0.0, deterministic, 0,
        )
    else:
        flash_attn_gpu.bwd(
            out_grad, q, k, v, out, softmax_lse, q_grad, k_grad, v_grad,
            None, dropout, scale, causal, -1, -1, 0.0, deterministic, None, rng_state,
        )

    return q_grad, k_grad, v_grad


def _flash_attention_varlen_bwd(
    out_grad: torch.Tensor,
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scale: float,
    dropout: float = 0.0,
    rng_state: Optional[torch.Tensor] = None,
    causal: bool = True,
    deterministic: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert out_grad.shape[2] % 8 == 0

    q_grad, k_grad, v_grad = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    if FLASH_ATTN_4:
        with _fa4_vmm_safe_alloc_ctx():
            _flash_attn_4_bwd(
                q, k, v, out, out_grad, softmax_lse, scale, causal,
                dq=q_grad, dk=k_grad, dv=v_grad, deterministic=deterministic,
                cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
                window_size_left=-1, window_size_right=-1
            )
    elif FLASH_ATTN_3:
        flash_attn_gpu.bwd(
            out_grad, q, k, v, out, softmax_lse, q_grad, k_grad, v_grad,
            cu_seqlens_q, cu_seqlens_k, None, None, max_seqlen_q, max_seqlen_k,  # seqused_q/k
            scale, causal, -1, -1, 0.0, deterministic, 0,
        )
    else:
        flash_attn_gpu.varlen_bwd(
            out_grad, q, k, v, out, softmax_lse, q_grad, k_grad, v_grad,
            cu_seqlens_q, cu_seqlens_k, None, max_seqlen_q, max_seqlen_k,
            dropout, scale, False, causal, -1, -1, 0.0, deterministic, None, rng_state,
        )

    return q_grad, k_grad, v_grad


def flash_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    scale: float,
    dropout: float = 0.0,
    use_causal_mask: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if cu_seqlens_q is None:
        y, softmax_lse, rng_state = _flash_attention_fwd(q, k, v, scale, dropout, use_causal_mask)
    else:
        fq = torch.flatten(q, 0, 1)
        fk = torch.flatten(k, 0, 1)
        fv = torch.flatten(v, 0, 1)
        y, softmax_lse, rng_state = _flash_attention_varlen_fwd(
            fq, fk, fv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, dropout, use_causal_mask
        )
        y = y.view(q.shape)

    return y, softmax_lse, rng_state


def flash_attention_bwd(
    out_grad: torch.Tensor,
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    scale: float,
    dropout: float = 0.0,
    rng_state: Optional[torch.Tensor] = None,
    use_causal_mask: bool = True,
    deterministic: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if cu_seqlens_q is None:
        q_grad, k_grad, v_grad = _flash_attention_bwd(
            out_grad, out, q, k, v, softmax_lse, scale, dropout, rng_state, use_causal_mask, deterministic,
        )
    else:
        fq = torch.flatten(q, 0, 1)
        fk = torch.flatten(k, 0, 1)
        fv = torch.flatten(v, 0, 1)
        out = torch.flatten(out, 0, 1)
        out_grad = torch.flatten(out_grad, 0, 1)
        q_grad, k_grad, v_grad = _flash_attention_varlen_bwd(
            out_grad, out, fq, fk, fv, softmax_lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            scale, dropout, rng_state, use_causal_mask, deterministic,
        )
        q_grad = q_grad.view(q.shape)
        k_grad = k_grad.view(k.shape)
        v_grad = v_grad.view(v.shape)

    return q_grad, k_grad, v_grad
