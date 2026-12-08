from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

from .flash import flash_attention_fwd, flash_attention_bwd
from .xattn import xattn_causal_flash_attn_fwd, xattn_causal_flash_attn_bwd
from .sca import sliding_chunk_attention_fwd, sliding_chunk_attention_bwd


def _lse_to_blh(lse: Tensor, bs: int, slen: int, n_heads: int) -> Tensor:
    if lse.ndim == 2 and lse.shape == (n_heads, bs * slen):
        return lse.transpose(0, 1).view(bs, slen, n_heads).float()
    if lse.ndim == 3 and lse.shape == (bs, n_heads, slen):
        return lse.transpose(1, 2).float()
    if lse.ndim == 3 and lse.shape == (bs, slen, n_heads):
        return lse.float()
    raise ValueError(
        f"Unexpected softmax_lse shape {tuple(lse.shape)} for (B={bs}, L={slen}, H={n_heads})"
    )


def _merge_sink_fwd(
    q: Tensor,
    y_real: Tensor,
    y_real_bwd: Optional[Tensor],
    lse_real: Tensor,
    scale: float,
    sink_logit: Optional[Tensor],
    sink_k: Optional[Tensor],
    sink_v: Optional[Tensor],
    keep_fp32_bwd: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor], Tensor]:
    bs, slen, n_heads, _ = q.shape
    lse_blh = _lse_to_blh(lse_real, bs, slen, n_heads)
    y_real_fp32 = y_real_bwd.float() if y_real_bwd is not None else y_real.float()

    if sink_logit is not None:
        lse_sink = sink_logit.float().view(1, 1, n_heads)
        p_real = torch.sigmoid(lse_blh - lse_sink)
        p_sink = torch.sigmoid(lse_sink - lse_blh)
        y_tot_fp32 = p_real.unsqueeze(-1) * y_real_fp32
        w_sink = None
    else:
        assert sink_k is not None and sink_v is not None
        q_fp32 = q.float()
        sk_fp32 = sink_k.float()
        sv_fp32 = sink_v.float()
        # (B, L, H, D) x (H, M, D) -> (B, L, H, M)
        sink_scores = torch.einsum("blhd,hmd->blhm", q_fp32, sk_fp32) * scale
        lse_sink = torch.logsumexp(sink_scores, dim=-1)
        w_sink = torch.softmax(sink_scores, dim=-1)
        y_sink_fp32 = torch.einsum("blhm,hmd->blhd", w_sink, sv_fp32)
        p_real = torch.sigmoid(lse_blh - lse_sink)
        p_sink = torch.sigmoid(lse_sink - lse_blh)
        y_tot_fp32 = p_real.unsqueeze(-1) * y_real_fp32 + p_sink.unsqueeze(-1) * y_sink_fp32

    y_out = y_tot_fp32.to(y_real.dtype)
    y_tot_for_bwd = y_tot_fp32 if keep_fp32_bwd else y_out
    return y_out, y_tot_for_bwd, p_real, p_sink, w_sink, y_tot_fp32


def _merge_sink_bwd(
    dy_out: Tensor,
    q: Tensor,
    y_tot_fp32: Tensor,
    p_real: Tensor,
    p_sink: Tensor,
    w_sink: Optional[Tensor],
    scale: float,
    sink_logit: Optional[Tensor],
    sink_k: Optional[Tensor],
    sink_v: Optional[Tensor],
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    dy_fp32 = dy_out.float()
    dy_real_eff = (p_real.unsqueeze(-1) * dy_fp32).to(dy_out.dtype)
    D_tot = torch.sum(dy_fp32 * y_tot_fp32, dim=-1)  # (B, L, H)

    if sink_logit is not None:
        d_sink_logit = -torch.sum(p_sink * D_tot, dim=(0, 1)).to(sink_logit.dtype)
        return dy_real_eff, None, d_sink_logit, None, None

    assert sink_k is not None and sink_v is not None and w_sink is not None
    q_fp32 = q.float()
    sk_fp32 = sink_k.float()
    sv_fp32 = sink_v.float()

    w_tot_sink = p_sink.unsqueeze(-1) * w_sink  # (B, L, H, M)
    d_sv = torch.einsum("blhm,blhd->hmd", w_tot_sink, dy_fp32).to(sink_v.dtype)
    d_w_sink = torch.einsum("blhd,hmd->blhm", dy_fp32, sv_fp32)
    d_sink_scores = w_tot_sink * (d_w_sink - D_tot.unsqueeze(-1))
    dq_sink = torch.einsum("blhm,hmd->blhd", d_sink_scores, sk_fp32) * scale
    d_sk = (torch.einsum("blhm,blhd->hmd", d_sink_scores, q_fp32) * scale).to(sink_k.dtype)
    return dy_real_eff, dq_sink, None, d_sk, d_sv


class FlashSinkAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sink_logit: Optional[Tensor],
        sink_k: Optional[Tensor],
        sink_v: Optional[Tensor],
        cu_seqlens_q: Optional[Tensor],
        cu_seqlens_k: Optional[Tensor],
        max_seqlen_q: Optional[int],
        max_seqlen_k: Optional[int],
        scale: float,
        dropout: float = 0.0,
        use_causal_mask: bool = True,
        deterministic: bool = True,
        training: bool = True,
    ) -> Tensor:
        assert scale is not None
        p = dropout if training else 0.0
        y_real, softmax_lse, rng_state = flash_attention_fwd(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, p, use_causal_mask
        )
        y_out, y_tot_for_bwd, p_real, p_sink, w_sink, y_tot_fp32 = _merge_sink_fwd(
            q, y_real, None, softmax_lse, scale, sink_logit, sink_k, sink_v, keep_fp32_bwd=False
        )
        ctx.save_for_backward(
            q, k, v, y_tot_for_bwd, y_tot_fp32, softmax_lse, rng_state,
            cu_seqlens_q, cu_seqlens_k, sink_logit, sink_k, sink_v, p_real, p_sink, w_sink,
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.scale = scale
        ctx.dropout = p
        ctx.use_causal_mask = use_causal_mask
        ctx.deterministic = deterministic
        return y_out

    @staticmethod
    def backward(ctx: FunctionCtx, dy_out: Tensor):
        (
            q, k, v, y_tot_for_bwd, y_tot_fp32, softmax_lse, rng_state,
            cu_seqlens_q, cu_seqlens_k, sink_logit, sink_k, sink_v, p_real, p_sink, w_sink,
        ) = ctx.saved_tensors
        dy_real_eff, dq_sink, d_sink_logit, d_sk, d_sv = _merge_sink_bwd(
            dy_out, q, y_tot_fp32, p_real, p_sink, w_sink, ctx.scale, sink_logit, sink_k, sink_v
        )
        q_grad, k_grad, v_grad = flash_attention_bwd(
            dy_real_eff, y_tot_for_bwd, q, k, v, softmax_lse,
            cu_seqlens_q, cu_seqlens_k, ctx.max_seqlen_q, ctx.max_seqlen_k,
            ctx.scale, ctx.dropout, rng_state, ctx.use_causal_mask, ctx.deterministic,
        )
        if dq_sink is not None:
            q_grad = (q_grad.float() + dq_sink).to(q.dtype)
        return (
            q_grad, k_grad, v_grad, d_sink_logit, d_sk, d_sv,
            None, None, None, None, None, None, None, None, None,
        )


class XAttnSinkAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sink_logit: Optional[Tensor],
        sink_k: Optional[Tensor],
        sink_v: Optional[Tensor],
        scale: float,
        bos_mask: Optional[Tensor],
        segment_idx: Optional[Tensor],
        high_precision_level: int = 0,
        deterministic: bool = False,
    ) -> Tensor:
        assert scale is not None
        # requires_grad=True ensures lse is returned even during eval/no_grad
        y_real, y_real_bwd, lse = xattn_causal_flash_attn_fwd(
            q, k, v, scale, bos_mask, segment_idx, high_precision_level, requires_grad=True
        )
        keep_fp32 = high_precision_level != 0
        y_out, y_tot_for_bwd, p_real, p_sink, w_sink, y_tot_fp32 = _merge_sink_fwd(
            q, y_real, y_real_bwd, lse, scale, sink_logit, sink_k, sink_v, keep_fp32_bwd=keep_fp32
        )
        ctx.save_for_backward(
            q, k, v, y_tot_for_bwd, y_tot_fp32, lse, bos_mask, segment_idx,
            sink_logit, sink_k, sink_v, p_real, p_sink, w_sink,
        )
        ctx.scale = scale
        ctx.high_precision_level = high_precision_level
        ctx.deterministic = deterministic
        return y_out

    @staticmethod
    def backward(ctx: FunctionCtx, dy_out: Tensor):
        (
            q, k, v, y_tot_for_bwd, y_tot_fp32, lse, bos_mask, segment_idx,
            sink_logit, sink_k, sink_v, p_real, p_sink, w_sink,
        ) = ctx.saved_tensors
        dy_real_eff, dq_sink, d_sink_logit, d_sk, d_sv = _merge_sink_bwd(
            dy_out, q, y_tot_fp32, p_real, p_sink, w_sink, ctx.scale, sink_logit, sink_k, sink_v
        )
        q_grad, k_grad, v_grad = xattn_causal_flash_attn_bwd(
            dy_real_eff, q, k, v, y_tot_for_bwd, lse,
            ctx.scale, bos_mask, segment_idx, ctx.high_precision_level, ctx.deterministic,
        )
        if dq_sink is not None:
            q_grad = (q_grad.float() + dq_sink).to(q.dtype)
        return (
            q_grad, k_grad, v_grad, d_sink_logit, d_sk, d_sv,
            None, None, None, None, None,
        )


class SlidingChunkSinkAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sink_logit: Optional[Tensor],
        sink_k: Optional[Tensor],
        sink_v: Optional[Tensor],
        chunk_size: int,
        scale: float,
        prev_k: Optional[Tensor] = None,
        prev_v: Optional[Tensor] = None,
        bos_mask: Optional[Tensor] = None,
        segment_idx: Optional[Tensor] = None,
        dropout: float = 0.0,
        high_precision_level: int = 0,
        deterministic: bool = True,
        backend: str = "xattn",
        training: bool = True,
    ) -> Tensor:
        assert scale is not None
        if backend not in ("xattn", "flash"):
            raise ValueError(
                f"SlidingChunkSinkAttentionFunc requires backend in ('xattn', 'flash'), got {backend!r}"
            )
        p = dropout if training else 0.0
        # requires_grad=True ensures lse is returned even during eval/no_grad
        y_real, y_real_bwd, lse = sliding_chunk_attention_fwd(
            q, k, v, chunk_size, scale, prev_k, prev_v, bos_mask,
            segment_idx, p, high_precision_level, backend, requires_grad=True,
        )
        keep_fp32 = high_precision_level != 0
        y_out, y_tot_for_bwd, p_real, p_sink, w_sink, y_tot_fp32 = _merge_sink_fwd(
            q, y_real, y_real_bwd, lse, scale, sink_logit, sink_k, sink_v, keep_fp32_bwd=keep_fp32
        )
        ctx.save_for_backward(
            q, k, v, y_tot_for_bwd, y_tot_fp32, lse, prev_k, prev_v, bos_mask, segment_idx,
            sink_logit, sink_k, sink_v, p_real, p_sink, w_sink,
        )
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.high_precision_level = high_precision_level
        ctx.deterministic = deterministic
        ctx.backend = backend
        return y_out

    @staticmethod
    def backward(ctx: FunctionCtx, dy_out: Tensor):
        (
            q, k, v, y_tot_for_bwd, y_tot_fp32, lse, prev_k, prev_v, bos_mask, segment_idx,
            sink_logit, sink_k, sink_v, p_real, p_sink, w_sink,
        ) = ctx.saved_tensors
        dy_real_eff, dq_sink, d_sink_logit, d_sk, d_sv = _merge_sink_bwd(
            dy_out, q, y_tot_fp32, p_real, p_sink, w_sink, ctx.scale, sink_logit, sink_k, sink_v
        )
        q_grad, k_grad, v_grad, prev_k_grad, prev_v_grad = sliding_chunk_attention_bwd(
            dy_real_eff, q, k, v, y_tot_for_bwd, lse, ctx.chunk_size, ctx.scale,
            prev_k, prev_v, bos_mask, segment_idx, ctx.high_precision_level,
            ctx.deterministic, ctx.backend,
        )
        if dq_sink is not None:
            q_grad = (q_grad.float() + dq_sink).to(q.dtype)
        return (
            q_grad, k_grad, v_grad, d_sink_logit, d_sk, d_sv,
            None, None, prev_k_grad, prev_v_grad, None, None, None, None, None, None, None,
        )


flash_sink_attention = FlashSinkAttentionFunc.apply
xattn_causal_flash_sink_attn = XAttnSinkAttentionFunc.apply
sliding_chunk_sink_attention = SlidingChunkSinkAttentionFunc.apply
