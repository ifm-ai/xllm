from functools import partial
import math
import torch
from torch.nn import functional as F
from einops import rearrange

from xllm.distributed import (
    get_context_parallel_rank,
    get_context_parallel_world_size,
)
from xllm.distributed.utils import reshape_gathered_tensor_along_specific_dim
from xllm.health_metrics import get_active_health_collector
from xllm.modules.fused_ops import (
    memory_efficient_dropout_fwd,
    multi_group_matmul_fwd,
    multi_group_matmul_bwd,
)
from xllm.modules.moe.permute import fused_segment_y
from xllm.modules.moe.router import (
    calc_probs,
    dynamic_qb_routing_scores,
    dynamic_qb_select,
    dynamic_qb_weights_fwd,
    dynamic_qb_weights_bwd,
    update_dynamic_qb_bias,
)
from .utils import (
    layer_or_rmsnorm_bwd,
    rmsnorm_fwd,
    rmsnorm_bwd,
    fused_permute_y_fwd,
    fused_permute_y_bwd_y_grad,
    fused_permute_y_bwd_scores_grad,
    fused_segment_y_bwd_y_grad,
    fused_segment_y_bwd_weights_grad,
    flash_attention_fwd,
    flash_attention_bwd,
    recompute_flash_attention,
    softdelta_attn_fwd,
    softdelta_attn_bwd,
    recompute_softdelta_attn,
    apply_rope,
    apply_ropes
)
from .distributed import (
    reduce_scatter,
    all_gather,
    scatter,
    all_reduce,
)


def mova_fwd(
    layer_id, mx, freqs_cis, bos_mask, segments, wq, wk, wv, wr, wo, q_norm_w, k_norm_w,
    head_dim, rope_head_dim, apply_nope, local_heads, local_kv_heads, eps,
    router_w, router_bias, routing_score_func, routing_scaling_factor, router_load_balancing_type,
    n_values, topk, router_type, router_qb_globalnorm, value_backend, moe_permutation_backend,
    attn_act_func, apply_attn_gate, attn_gate_func,
    dropout, attention_dropout, hidden_dropout,
    causal_attn_backend, stability_control, recompute_attn,
):
    bsz, seq_len, _ = mx.shape
    nk = {"softmax": 1, "softdelta": 2}[attn_act_func]
    attn_gate_fn = {"silu": F.silu, "softplus": partial(F.softplus, beta=math.log(2))}[attn_gate_func]
    assert nk is not None and attn_gate_fn is not None

    sx = mx
    mx, handle_mx = all_gather(mx, parallel_region='model', async_op=True)

    # router
    # B x L x N
    routing_logits = F.linear(sx, router_w).to(torch.float32)
    routing_logits, handle_router = all_reduce(routing_logits, parallel_region='model', async_op=True)

    # Router indices
    if routing_score_func == 'softmax':
        routing_score_fn = partial(F.softmax, dim=-1, dtype=torch.float32)
    elif routing_score_func == 'sigmoid':
        routing_score_fn = torch.sigmoid
    else:
        raise ValueError(f"Unknown score function: {routing_score_func}.")

    if handle_router is not None:
        handle_router.wait()
    # B x L x N
    routing_scores = routing_score_fn(routing_logits)
    original_scores = routing_scores
    if router_type == 'topk':
        if router_bias is not None:
            routing_scores = routing_scores + router_bias.to(routing_scores)
        # B x L x K
        routing_indices = torch.topk(routing_scores, topk, dim=-1)[1]
        org_topk_scores = torch.gather(original_scores, dim=-1, index=routing_indices)
        topk_scores = org_topk_scores / org_topk_scores.sum(dim=-1, keepdim=True) if topk > 1 else org_topk_scores
        topk_scores = (topk_scores * routing_scaling_factor if routing_scaling_factor else topk_scores).to(sx)
        # B*L*K
        routing_indices_flat = routing_indices.flatten()
        # N
        tokens_per_expert = torch.bincount(routing_indices_flat, minlength=n_values)
    elif router_type == 'dynamic_qb':
        # The thresholds (router_bias) balance the load, so there is no auxiliary loss, whatever the load balancing type.
        router_load_balancing_type = None
        routing_scores, _ = dynamic_qb_routing_scores(original_scores, routing_score_func, router_qb_globalnorm)
        # One entry per route, with the routes grouped by value: routing_indices holds their tokens.
        value_indices, routing_indices, org_topk_scores = dynamic_qb_select(routing_scores, router_bias)
        # kept in fp32
        topk_scores = dynamic_qb_weights_fwd(
            org_topk_scores, routing_indices, bsz * seq_len, not router_qb_globalnorm and topk > 1, routing_scaling_factor
        )
        # N
        tokens_per_expert = torch.bincount(value_indices, minlength=n_values)
    else:
        raise ValueError(f"Unknown router type: {router_type}.")

    if router_load_balancing_type is None:
        aux_loss = None
    else:
        # B x L x N
        probs, _ = calc_probs(original_scores, routing_score_func)
        prob_per_expert = probs.mean(dim=(0, 1))
        freq_per_expert = tokens_per_expert / (bsz * seq_len * topk)
        if router_load_balancing_type == 'dot':
            aux_loss = torch.dot(freq_per_expert, prob_per_expert) * n_values
        elif router_load_balancing_type == 'entropy':
            aux_loss = torch.dot(freq_per_expert - (1.0 / n_values), torch.log(prob_per_expert))
        else:
            raise ValueError(f"Unknown load balancing type: {router_load_balancing_type}.")

    if router_type == 'topk':
        # B*L*K
        sorted_indices = torch.argsort(routing_indices_flat, stable=True)
        permute_indices = sorted_indices // topk
    else:
        permute_indices = routing_indices
    # N
    group_sizes = tokens_per_expert.tolist()
    # B*L*K x D/TP
    permuted_sx = torch.index_select(sx.view(bsz * seq_len, -1), 0, permute_indices)
    # B*L*K x V
    wv = rearrange(wv, '(n v) d -> n v d', n=n_values)
    xv = multi_group_matmul_fwd(permuted_sx, wv, group_sizes, True, value_backend)
    # B*L*K x V/TP
    xv, handle_xv = reduce_scatter(xv, parallel_region='model', async_op=True)

    if handle_mx is not None:
        handle_mx.wait()
        mx = reshape_gathered_tensor_along_specific_dim(mx, gather_dim=2)

    attn_scale = 1.0 / math.sqrt(head_dim)
    end_seq = (get_context_parallel_rank() + 1) * seq_len

    # compute k
    xk = F.linear(mx, wk)
    xk_ = rmsnorm_fwd(xk, k_norm_w, local_kv_heads * nk, eps)[0] if k_norm_w is not None else xk
    xk_ = rearrange(xk_, 'b l (k s) -> b l k s', k=local_kv_heads)
    if attn_act_func == 'softmax':
        if apply_nope:
            assert freqs_cis is None
        else:
            xk_ = apply_rope(xk_, freqs_cis, head_dim, rope_head_dim, False)
        kq_ = None
    else:
        assert attn_act_func == 'softdelta'
        kq_ = xk_[:, :, :, :head_dim]
        xk_ = xk_[:, :, :, head_dim:]
        if apply_nope:
            assert freqs_cis is None
        else:
            kq_, xk_ = apply_ropes(kq_, xk_, freqs_cis, head_dim, rope_head_dim, False)
    local_xk = xk_  # the all-gather below replaces xk_ with every context rank's keys
    xk_, handle_xk = all_gather(xk_, parallel_region='context', async_op=True)

    # compute r
    if wr is not None:
        rg = rearrange(F.linear(mx, wr, None), 'b l (h s) -> b l h s', h=local_heads)
        # B x L x H*S
        if apply_attn_gate:
            r = rearrange(rg[:, :, :, :head_dim], 'b l h s -> b l (h s)')
            r = attn_gate_fn(r)
        else:
            r = None
        # B x L x H
        g = rg[:, :, :, -1] if attn_act_func == 'softdelta' else None
    else:
        r = g = None

    # compute v
    if handle_xv is not None:
        handle_xv.wait()

    # permute xv
    if router_type == 'topk':
        xv_, _ = fused_permute_y_fwd(
            sorted_indices, F.silu(xv), topk_scores, bsz, seq_len, topk, moe_permutation_backend,
        )
    else:
        xv_ = fused_segment_y(routing_indices, F.silu(xv), topk_scores, bsz * seq_len, moe_permutation_backend)
    # B x L x H x D
    xv_ = xv_.view(bsz, seq_len, local_kv_heads, head_dim)
    xv_, handle_xv = all_gather(xv_, parallel_region='context', async_op=True)

    # compute q
    xq = F.linear(mx, wq)
    xq_ = rmsnorm_fwd(xq, q_norm_w, local_heads, eps)[0] if q_norm_w is not None else xq
    xq_ = rearrange(xq_, 'b l (h s) -> b l h s', h=local_heads)
    if not apply_nope:
        xq_ = apply_rope(xq_, freqs_cis, head_dim, rope_head_dim, False)
    health_collector = get_active_health_collector()
    if health_collector is not None and layer_id is not None:
        # Local post-qk-norm, post-RoPE heads, before K is gathered across context ranks.
        health_collector.record_query_key_stats(layer_id, xq_, local_xk)

    if handle_xk is not None:
        handle_xk.wait()
        xk_ = reshape_gathered_tensor_along_specific_dim(xk_, gather_dim=1)[:, :end_seq]
    if handle_xv is not None:
        handle_xv.wait()
        xv_ = reshape_gathered_tensor_along_specific_dim(xv_, gather_dim=1)[:, :end_seq]

    if attn_act_func == 'softmax':
        attn_readers = None
        attn_out, attn_lse, flash_rng_state, attn_rng_state = flash_attention_fwd(
            xq_, xk_, xv_, bos_mask, segments, attn_scale, attention_dropout, stability_control,
            backend=causal_attn_backend, save_aux=not recompute_attn
        )
    elif attn_act_func == 'softdelta':
        attn_out, attn_readers, attn_lse, flash_rng_state, attn_rng_state = softdelta_attn_fwd(
            xq_, kq_, xk_, xv_, g, bos_mask, segments, attn_scale, attention_dropout, stability_control,
            backend=causal_attn_backend, save_aux=not recompute_attn
        )
    else:
        raise NotImplementedError

    attn = rearrange(attn_out, 'b l h v -> b l (h v)')
    if r is not None:
        attn = torch.mul(attn, r, out=r)
    attn, attn_out_rng_state = memory_efficient_dropout_fwd(attn, hidden_dropout, True)

    xh, _ = reduce_scatter(F.linear(attn, wo, None), parallel_region='model', async_op=False)
    xh, xh_rng_state = memory_efficient_dropout_fwd(xh, dropout, True)

    return (
        (xq, xk, xv), (attn_out, attn_readers, attn_lse), xh, aux_loss,
        (flash_rng_state, attn_rng_state, attn_out_rng_state, xh_rng_state),
        (original_scores, routing_indices, org_topk_scores, tokens_per_expert, group_sizes),
        end_seq
    )


def mova_bwd(
    attn_grad, r_grad, aux_loss_grad, attn_for_bwd, attn_readers, attn_lse, xq_, kq_, xk_, xv_,
    total_seqlen_k, end_seq, freqs_cis, bos_mask, segments, local_kv_heads, rope_head_dim, apply_nope,
    xq, xk, xv, xvv_, xq_rstd, xk_rstd, rmx, g, mx, q_norm_w, k_norm_w, wq, wk, wv, wr,
    attn_scale, attn_act_func, apply_attn_gate, attn_gate_func, attention_dropout, flash_rng_state,
    causal_attn_backend, stability_control, deterministic,
    sx, permuted_sx, original_scores, routing_indices, org_topk_scores, tokens_per_expert,
    sorted_indices, inverse_indices, group_sizes, router_w, router_bias, router_bias_update_rate,
    routing_score_func, routing_scaling_factor, router_load_balancing_type, n_values, topk,
    router_type, router_qb_estimator, router_qb_decay, router_qb_globalnorm,
    value_backend, moe_permutation_backend, x_, x_mean, x_invvar,
    attn_norm_w, attn_norm_b, norm_groups, apply_rmsnorm,
):
    # B x L x D -> B x L x H x D/H
    bsz, seq_len, local_heads, head_dim = attn_grad.shape
    nk = {"softmax": 1, "softdelta": 2}[attn_act_func]
    attn_gate_fn_bwd = {
        "silu": torch.ops.aten.silu_backward,
        "softplus": partial(torch.ops.aten.softplus_backward, beta=math.log(2), threshold=20)
    }[attn_gate_func]

    if attn_act_func == 'softmax':
        xq_grad, xk_grad_, xv_grad_ = flash_attention_bwd(
            attn_grad, attn_for_bwd, xq_, xk_, xv_, attn_lse, bos_mask, segments,
            attn_scale, attention_dropout, flash_rng_state,
            stability_control, deterministic, causal_attn_backend
        )
        kq_grad = g_grad = None
    elif attn_act_func == 'softdelta':
        xq_grad, kq_grad, xk_grad_, xv_grad_, g_grad = softdelta_attn_bwd(
            attn_grad, attn_for_bwd, xq_, kq_, xk_, xv_, g, attn_readers, attn_lse,
            bos_mask, segments, attn_scale, attention_dropout, flash_rng_state,
            stability_control, deterministic, causal_attn_backend
        )
    else:
        raise NotImplementedError

    tail_seq = get_context_parallel_world_size() * seq_len - end_seq
    pre_seq = 0 if total_seqlen_k is None else end_seq - total_seqlen_k
    padded_grad = torch.zeros(bsz, max(pre_seq, tail_seq), local_kv_heads, head_dim, device=xk_grad_.device, dtype=xk_grad_.dtype)
    xv_grad_ = torch.cat([padded_grad[:, :pre_seq], xv_grad_, padded_grad[:, :tail_seq]], dim=1)
    xv_grad_, handle_xv = reduce_scatter(xv_grad_, parallel_region='context', dim=1, async_op=True)
    xk_grad_ = torch.cat([padded_grad[:, :pre_seq], xk_grad_, padded_grad[:, :tail_seq]], dim=1)
    xk_grad, handle_xk = reduce_scatter(xk_grad_, parallel_region='context', dim=1, async_op=True)

    if router_type == 'topk':
        if topk > 1:
            topk_scores_denom = org_topk_scores.sum(dim=-1, keepdim=True)
            topk_scores = org_topk_scores / topk_scores_denom
        else:
            topk_scores_denom = None
            topk_scores = org_topk_scores
        scaled_topk_scores = (topk_scores * routing_scaling_factor if routing_scaling_factor else topk_scores).to(mx)
    elif router_type == 'dynamic_qb':
        # The thresholds (router_bias) balance the load, so there is no auxiliary loss, whatever the load balancing type.
        router_load_balancing_type, aux_loss_grad = None, None
        # One entry per route, with the routes grouped by value: routing_indices holds their tokens.
        scaled_topk_scores = dynamic_qb_weights_fwd(
            org_topk_scores, routing_indices, bsz * seq_len, not router_qb_globalnorm and topk > 1, routing_scaling_factor
        )
    else:
        raise ValueError(f"Unknown router type: {router_type}.")

    # compute xq_grad
    if not apply_nope:
        xq_grad = apply_rope(xq_grad, freqs_cis, head_dim, rope_head_dim, True)
    if q_norm_w is not None:
        xq_grad = rearrange(xq_grad, 'b l h s -> b l (h s)')
        xq_grad, q_norm_w_grad = rmsnorm_bwd(xq_grad, xq, xq_rstd, q_norm_w, local_heads)
    else:
        q_norm_w_grad = None
    # B*L x H*D/H
    xq_grad = xq_grad.view(bsz * seq_len, local_heads * head_dim)
    mx_grad = xq_grad.matmul(wq)

    # compute xv_grad
    if handle_xv is not None:
        handle_xv.wait()
    # B x L x D/TP
    xv_grad_ = xv_grad_.view(bsz, seq_len, -1)
    if router_type == 'topk':
        xvv_grad_, _ = fused_permute_y_bwd_y_grad(
            xv_grad_, sorted_indices, scaled_topk_scores, bsz, seq_len, topk, moe_permutation_backend
        )
    else:
        xvv_grad_ = fused_segment_y_bwd_y_grad(
            xv_grad_.flatten(end_dim=-2), routing_indices, scaled_topk_scores, moe_permutation_backend
        )
    xv_grad = torch.ops.aten.silu_backward(xvv_grad_, xv)
    # B*L*K x D
    xv_grad, handle_xv = all_gather(xv_grad, parallel_region='model', async_op=True)

    # compute rmx_grad
    # B x L x H
    if apply_attn_gate:
        # B x L x H x S
        r_grad = rearrange(r_grad, 'b l (h s) -> b l h s', h=local_heads)
        r_grad = attn_gate_fn_bwd(r_grad, rmx)
        rmx_grad = r_grad if g_grad is None else torch.cat([r_grad, g_grad[..., None]], dim=-1)
    else:
        rmx_grad = g_grad

    if rmx_grad is not None:
        rmx_grad = rmx_grad.view(bsz * seq_len, -1)
        mx_grad = torch.addmm(mx_grad, rmx_grad, wr, out=mx_grad)

    # compute xk_grad
    if handle_xk is not None:
        handle_xk.wait()
    if not apply_nope:
        xk_grad = apply_rope(xk_grad, freqs_cis, head_dim, rope_head_dim, True)
    if kq_ is not None:
        if not apply_nope:
            kq_grad = apply_rope(kq_grad, freqs_cis, head_dim, rope_head_dim, True)
        xk_grad = torch.cat([kq_grad, xk_grad], dim=-1)

    if k_norm_w is not None:
        xk_grad = rearrange(xk_grad, 'b l k s -> b l (k s)')
        xk_grad, k_norm_w_grad = rmsnorm_bwd(xk_grad, xk, xk_rstd, k_norm_w, local_kv_heads * nk)
    else:
        k_norm_w_grad = None
    # B*L x H*D/H
    xk_grad = xk_grad.view(bsz * seq_len, local_kv_heads * head_dim * nk)
    mx_grad = torch.addmm(mx_grad, xk_grad, wk, out=mx_grad)

    # router grad
    if router_type == 'topk':
        topk_scores_grad = fused_permute_y_bwd_scores_grad(
            xv_grad_, inverse_indices, xvv_, bsz, seq_len, topk, moe_permutation_backend
        )
        topk_scores_grad = topk_scores_grad.float()
        if routing_scaling_factor is not None:
            topk_scores_grad = topk_scores_grad * routing_scaling_factor

        if topk > 1:
            topk_scores_grad = (topk_scores_grad - (topk_scores_grad * topk_scores).sum(dim=-1, keepdim=True)) / topk_scores_denom

        original_scores_grad = torch.zeros_like(original_scores).scatter(-1, routing_indices, topk_scores_grad)
    else:
        topk_scores_grad = fused_segment_y_bwd_weights_grad(
            xv_grad_.flatten(end_dim=-2), routing_indices, xvv_, moe_permutation_backend
        )
        # the routes are grouped by value
        value_indices = torch.repeat_interleave(tokens_per_expert)
        routing_scores, routing_scores_denom = dynamic_qb_routing_scores(
            original_scores, routing_score_func, router_qb_globalnorm
        )
        original_scores_grad = dynamic_qb_weights_bwd(
            topk_scores_grad, routing_scores, routing_scores_denom, org_topk_scores, value_indices, routing_indices,
            not router_qb_globalnorm and topk > 1, routing_scaling_factor,
        )
    original_scores_grad, handle_scores = all_reduce(original_scores_grad, parallel_region='model', async_op=True)

    if router_load_balancing_type is None:
        assert aux_loss_grad is None
        original_scores_grad_aux = None
    else:
        # B x L x N
        probs, org_scores_denom = calc_probs(original_scores, routing_score_func)
        freq_per_expert = tokens_per_expert / (bsz * seq_len * topk)
        if router_load_balancing_type == 'dot':
            coeff = n_values / (bsz * seq_len)
            probs_grad = (aux_loss_grad * freq_per_expert * coeff).view(1, 1, n_values)
        elif router_load_balancing_type == 'entropy':
            prob_per_expert = probs.sum(dim=(0, 1))
            freq_per_expert = freq_per_expert - (1.0 / n_values)
            probs_grad = (aux_loss_grad * freq_per_expert).div(prob_per_expert).view(1, 1, n_values)
        else:
            raise ValueError(f"Unknown load balancing type: {router_load_balancing_type}.")

        if routing_score_func == 'softmax':
            original_scores_grad_aux = probs_grad
        elif routing_score_func == 'sigmoid':
            original_scores_grad_aux = (probs_grad - (probs_grad * probs).sum(dim=-1, keepdim=True)) / org_scores_denom
        else:
            raise ValueError(f"Unknown score function: {routing_score_func}.")

    # reduce tokens/expert for router bias updating
    if router_bias is not None and router_type == 'topk':
        tokens_per_expert, handle_bias = all_reduce(tokens_per_expert, parallel_region='hybrid_shard', async_op=True)
    else:
        handle_bias = None

    if handle_xv is not None:
        handle_xv.wait()
        xv_grad = reshape_gathered_tensor_along_specific_dim(xv_grad, gather_dim=1)
    # B*L*K x D/TP
    wv = rearrange(wv, '(n v) d -> n v d', n=n_values)
    psx_grad, wv_grad = multi_group_matmul_bwd(xv_grad, wv, permuted_sx, group_sizes, True, value_backend)
    wv_grad = rearrange(wv_grad, 'n v d -> (n v) d')
    if router_type == 'topk':
        sx_grad = torch.index_select(psx_grad, 0, inverse_indices)
        # B x L x K x D/TP -> B x L x D/TP
        sx_grad = sx_grad.view(bsz, seq_len, topk, -1).sum(2)
    else:
        # the sum of the routes of every token: routes x D/TP -> B x L x D/TP
        sx_grad = fused_segment_y(
            routing_indices, psx_grad, torch.ones_like(scaled_topk_scores), bsz * seq_len, moe_permutation_backend
        ).view(bsz, seq_len, -1)

    if handle_scores is not None:
        handle_scores.wait()

    if original_scores_grad_aux is not None:
        original_scores_grad = original_scores_grad + original_scores_grad_aux

    if routing_score_func == 'softmax':
        routing_logits_grad = torch.ops.aten._softmax_backward_data(
            original_scores_grad, original_scores, -1, torch.float32
        )
    elif routing_score_func == 'sigmoid':
        routing_logits_grad = torch.ops.aten.sigmoid_backward(original_scores_grad, original_scores)
    else:
        raise ValueError(f"Unknown score function: {routing_score_func}.")

    routing_logits_grad = routing_logits_grad.to(sx)
    # (B x L x N) x (N x D/TP) -> B x L x D/TP
    sx_grad_router = routing_logits_grad.matmul(router_w)
    sx_grad = torch.add(sx_grad, sx_grad_router, out=sx_grad)

    # B x L x D
    mx_grad = mx_grad.view(bsz, seq_len, -1)
    mx_grad, handle_smx = reduce_scatter(mx_grad, parallel_region='model', async_op=True)

    mx_flat = mx.flatten(end_dim=-2)
    wq_grad = xq_grad.t().matmul(mx_flat)
    wr_grad = None if rmx_grad is None else rmx_grad.t().matmul(mx_flat)

    # update router bias
    if router_type == 'dynamic_qb':
        update_dynamic_qb_bias(router_bias, routing_scores, topk, router_qb_estimator, router_qb_decay)
    elif router_bias is not None:
        if handle_bias is not None:
            handle_bias.wait()
        average_tokens = tokens_per_expert.sum() / n_values
        bias_update = torch.sign(average_tokens - tokens_per_expert)
        router_bias.add_(bias_update, alpha=router_bias_update_rate)

    if handle_smx is not None:
        handle_smx.wait()

    mx_grad = torch.add(mx_grad, sx_grad, out=mx_grad)
    x_grad, attn_norm_w_grad, attn_norm_b_grad = layer_or_rmsnorm_bwd(
        mx_grad, x_, x_mean, x_invvar, attn_norm_w, attn_norm_b, norm_groups, apply_rmsnorm
    )

    wk_grad = xk_grad.t().matmul(mx_flat)
    # B*L x N
    routing_logits_grad = routing_logits_grad.view(bsz * seq_len, -1)
    # (N x B*L) x (B*L x D/TP) -> N x D/TP
    router_w_grad = routing_logits_grad.t().matmul(sx.flatten(end_dim=-2))

    return x_grad, wq_grad, wk_grad, wv_grad, wr_grad, q_norm_w_grad, k_norm_w_grad, attn_norm_w_grad, attn_norm_b_grad, router_w_grad


def mova_recompute(
    attn_out, attn_readers, attn_lse, xq, xk, xv, end_seq, sx,
    original_scores, routing_indices, org_topk_scores, group_sizes,
    router_w, routing_score_func, routing_scaling_factor,
    n_values, topk, router_type, router_qb_globalnorm, value_backend, moe_permutation_backend,
    mx, freqs_cis, bos_mask, segments, wq, wk, wv, wr, q_norm_w, k_norm_w,
    head_dim, rope_head_dim, apply_nope, local_heads, local_kv_heads, eps,
    attn_scale, attn_act_func, apply_attn_gate, attn_gate_func,
    attention_dropout, attn_rng_state, causal_attn_backend, stability_control
):
    bsz, seq_len, _ = mx.shape
    nk = {"softmax": 1, "softdelta": 2}[attn_act_func]
    attn_gate_fn = {"silu": F.silu, "softplus": partial(F.softplus, beta=math.log(2))}[attn_gate_func]

    # recompute router
    if original_scores is None:
        # B x L x N
        routing_logits = F.linear(sx, router_w).to(torch.float32)
        routing_logits, handle_router = all_reduce(routing_logits, parallel_region='model', async_op=True)
    else:
        routing_logits, handle_router = None, None

    if router_type == 'topk':
        topk_scores = org_topk_scores / org_topk_scores.sum(dim=-1, keepdim=True) if topk > 1 else org_topk_scores
        topk_scores = (topk_scores * routing_scaling_factor if routing_scaling_factor else topk_scores).to(sx)

        # B*L*K
        sorted_indices = torch.argsort(routing_indices.flatten(), stable=True)
        permute_indices = sorted_indices // topk
    elif router_type == 'dynamic_qb':
        # One entry per route, with the routes grouped by value: routing_indices holds their tokens.
        topk_scores = dynamic_qb_weights_fwd(
            org_topk_scores, routing_indices, bsz * seq_len, not router_qb_globalnorm and topk > 1, routing_scaling_factor
        )
        sorted_indices = None
        permute_indices = routing_indices
    else:
        raise ValueError(f"Unknown router type: {router_type}.")
    # recompute psx
    # B*L*K x D/TP
    permuted_sx = torch.index_select(sx.view(bsz * seq_len, -1), 0, permute_indices)

    # recompute v
    if xv is None:
        assert xk is None
        # compute v
        wv = rearrange(wv, '(n v) d -> n v d', n=n_values)
        xv = multi_group_matmul_fwd(permuted_sx, wv, group_sizes, True, value_backend)
        # B*L*K x V/TP
        xv, handle_xv = reduce_scatter(xv, parallel_region='model', async_op=True)
        # compute k
        xk = F.linear(mx, wk)
    else:
        handle_xv = None

    xk_, xk_rstd = rmsnorm_fwd(xk, k_norm_w, local_kv_heads * nk, eps) if k_norm_w is not None else (xk, None)
    xk_ = rearrange(xk_, 'b l (k s) -> b l k s', k=local_kv_heads)
    if attn_act_func == 'softmax':
        if not apply_nope:
            xk_ = apply_rope(xk_, freqs_cis, head_dim, rope_head_dim, False)
        kq_ = None
    else:
        assert attn_act_func == 'softdelta'
        kq_ = xk_[:, :, :, :head_dim]
        xk_ = xk_[:, :, :, head_dim:]
        if not apply_nope:
            kq_, xk_ = apply_ropes(kq_, xk_, freqs_cis, head_dim, rope_head_dim, False)
    xk_, handle_xk = all_gather(xk_, parallel_region='context', async_op=True)

    if original_scores is None:
        # Router indices
        if routing_score_func == 'softmax':
            routing_score_fn = partial(F.softmax, dim=-1, dtype=torch.float32)
        elif routing_score_func == 'sigmoid':
            routing_score_fn = torch.sigmoid
        else:
            raise ValueError(f"Unknown score function: {routing_score_func}.")

        if handle_router is not None:
            handle_router.wait()
        # B x L x N
        original_scores = routing_score_fn(routing_logits)

    # compute v, cont
    if handle_xv is not None:
        handle_xv.wait()

    xvv_ = F.silu(xv)
    # permute xv
    if router_type == 'topk':
        xv_, inverse_indices = fused_permute_y_fwd(
            sorted_indices, xvv_, topk_scores, bsz, seq_len, topk, moe_permutation_backend,
        )
    else:
        xv_ = fused_segment_y(routing_indices, xvv_, topk_scores, bsz * seq_len, moe_permutation_backend)
        inverse_indices = None
    # B x L x H x D
    xv_ = xv_.view(bsz, seq_len, local_kv_heads, head_dim)
    xv_, handle_xv = all_gather(xv_, parallel_region='context', async_op=True)

    # compute q
    if xq is None:
        xq = F.linear(mx, wq)
    xq_, xq_rstd = rmsnorm_fwd(xq, q_norm_w, local_heads, eps) if q_norm_w is not None else (xq, None)
    xq_ = rearrange(xq_, 'b l (h s) -> b l h s', h=local_heads)
    if not apply_nope:
        xq_ = apply_rope(xq_, freqs_cis, head_dim, rope_head_dim, False)

    if wr is not None:
        rg = rearrange(F.linear(mx, wr, None), 'b l (h s) -> b l h s', h=local_heads)
        if apply_attn_gate:
            # B x L x H x S
            rmx = rg[:, :, :, :head_dim]
            r = rearrange(attn_gate_fn(rmx), 'b l h s -> b l (h s)')
        else:
            r, rmx = None, None
        # B x L x H
        g = rg[:, :, :, -1] if attn_act_func == 'softdelta' else None
    else:
        r = rmx = g = None

    # recompute attention output
    if attn_out is None:
        assert attn_readers is None and attn_lse is None

        if handle_xk is not None:
            handle_xk.wait()
            handle_xk = None
            xk_ = reshape_gathered_tensor_along_specific_dim(xk_, gather_dim=1)[:, :end_seq]

        if handle_xv is not None:
            handle_xv.wait()
            handle_xv = None
            xv_ = reshape_gathered_tensor_along_specific_dim(xv_, gather_dim=1)[:, :end_seq]

        if attn_act_func == 'softmax':
            attn_readers = None
            attn_out, attn_lse, _ = recompute_flash_attention(
                xq_, xk_, xv_, bos_mask, segments, attn_scale, attention_dropout,
                attn_rng_state, stability_control, backend=causal_attn_backend
            )
        elif attn_act_func == 'softdelta':
            attn_out, attn_readers, attn_lse, _ = recompute_softdelta_attn(
                xq_, kq_, xk_, xv_, g, bos_mask, segments, attn_scale, attention_dropout,
                attn_rng_state, stability_control, backend=causal_attn_backend
            )
        else:
            raise NotImplementedError

    return (
        (attn_out, attn_readers, attn_lse), (xq, xq_, xq_rstd), (xk, kq_, xk_, xk_rstd), (xv, xvv_, xv_),
        (handle_xk, handle_xv), (rmx, r, g), (permuted_sx, original_scores, sorted_indices, inverse_indices)
    )
