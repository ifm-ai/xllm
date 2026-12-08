from typing import Optional, Tuple, Any
import math
import torch
from einops import rearrange

from xllm.distributed.utils import reshape_gathered_tensor_along_specific_dim
from xllm.health_metrics import get_active_health_collector
from xllm.modules.fused_ops import (
    memory_efficient_dropout_fwd,
    memory_efficient_dropout_bwd,
)
from xllm.models.fused_blocks.utils import (
    layer_or_rmsnorm_fwd,
    layer_or_rmsnorm_bwd,
)
from xllm.models.fused_blocks.moe import (
    moe_fwd,
    moe_bwd,
)
from xllm.models.fused_blocks.mova import (
    mova_fwd,
    mova_recompute,
    mova_bwd,
)
from xllm.models.fused_blocks.distributed import (
    scatter,
    all_gather,
)


class TransformerMoVABlockFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        layer_id: int,
        x: torch.Tensor,  # (bsz, slen, d/MP)
        freqs_cis: Optional[torch.Tensor],  # (slen, d)
        bos_mask: Optional[torch.Tensor],
        segments: Optional[Any],
        attn_norm_w: torch.Tensor,  # (d/MP)
        attn_norm_b: Optional[torch.Tensor],  # (d/MP)
        wq: torch.Tensor,  # (d/MP, d)
        wk: torch.Tensor,  # (d/MP, d)
        wv: torch.Tensor,  # (n, v, d/MP)
        wr: Optional[torch.Tensor],  # (d/MP, d)
        wo: torch.Tensor,  # (d, v/MP)
        q_norm_w: Optional[torch.Tensor],  # (d/MP)
        k_norm_w: Optional[torch.Tensor],  # (d/MP)
        local_heads: int,
        local_kv_heads: int,
        head_dim: int,
        rope_head_dim: int,
        apply_nope: bool,
        mova_router_w: torch.Tensor,
        n_values: int,
        mova_topk: int,
        mova_router_type: str,
        mova_router_bias: Optional[torch.Tensor],
        value_backend: str,
        attn_act_func: str,
        apply_attn_gate: bool,
        attn_gate_func: str,
        causal_attn_backend: str,
        moe_norm_w: torch.Tensor,  # (d)
        moe_norm_b: Optional[torch.Tensor],  # (d)
        norm_local_groups: int,
        fc1_w: Optional[torch.Tensor],
        fc2_w: Optional[torch.Tensor],
        fc3_w: Optional[torch.Tensor],
        w_down: Optional[torch.Tensor],  # (z, d/MP)
        w_up: Optional[torch.Tensor],  # (d, z/MP)
        latent_norm_w: Optional[torch.Tensor],  # (z/MP)
        latent_post_rmsnorm: bool,
        moe_router_w: torch.Tensor,
        n_experts: int,
        n_local_experts: int,
        expert_start_idx: int,
        expert_end_idx: int,
        moe_topk: int,
        moe_permutation_backend: str,
        routing_score_func: str,
        moe_router_type: str,
        moe_router_bias: Optional[torch.Tensor],
        router_bias_update_rate: Optional[float],
        router_qb_estimator: Optional[str],
        router_qb_decay: Optional[float],
        router_qb_globalnorm: Optional[bool],
        routing_scaling_factor: Optional[float],
        router_load_balancing_type: Optional[str],
        expert_w1: torch.Tensor,
        expert_w2: torch.Tensor,
        expert_w3: torch.Tensor,
        expert_backend: str,
        dropout: float,
        attention_dropout: float,
        hidden_dropout: float,
        stream_norm_eps: float,
        rmsnorm_eps: float,
        apply_rmsnorm: bool,
        residual_func: str,
        residual_heads: Optional[int],
        attn_stability_control: int,
        deterministic: bool,
        recompute_q: bool,
        recompute_kv: bool,
        recompute_attention: bool,
        recompute_fc1_out: bool,
        recompute_fc3_out: bool,
        recompute_router: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], None]:

        bsz, seq_len, _ = x.size()
        residual = x

        x_ = x
        mx, _, _ = layer_or_rmsnorm_fwd(
            x_, attn_norm_w, attn_norm_b, norm_local_groups, stream_norm_eps, apply_rmsnorm
        )

        # MoVA forward
        xqkv, attn_out, xh, aux_loss_mova, rng_states, routing_state, end_seq = mova_fwd(
            layer_id, mx, freqs_cis, bos_mask, segments, wq, wk, wv, wr, wo, q_norm_w, k_norm_w,
            head_dim, rope_head_dim, apply_nope, local_heads, local_kv_heads, rmsnorm_eps,
            mova_router_w, mova_router_bias, routing_score_func, routing_scaling_factor, router_load_balancing_type,
            n_values, mova_topk, mova_router_type, router_qb_globalnorm, value_backend, moe_permutation_backend,
            attn_act_func, apply_attn_gate, attn_gate_func,
            dropout, attention_dropout, hidden_dropout, causal_attn_backend, attn_stability_control, recompute_attention,
        )
        xq, xk, xv = xqkv
        attn_out, attn_readers, attn_lse = attn_out
        flash_rng_state, attn_rng_state, attn_out_rng_state, xh_rng_state = rng_states
        v_original_scores, v_routing_indices, v_org_topk_scores, v_tokens_per_expert, v_group_sizes = routing_state
        health_collector = get_active_health_collector()
        if health_collector is not None:
            health_collector.record_router_stats(
                "mova", layer_id, v_tokens_per_expert, v_org_topk_scores, mova_router_bias, aux_loss_mova,
            )

        if segments is not None:
            if causal_attn_backend == 'flash':
                seg1, seg2, max_seqlen_q, max_seqlen_k, total_seqlen_k = segments
            elif causal_attn_backend == 'xattn':
                seg1, total_seqlen_k = segments
                seg2, max_seqlen_q, max_seqlen_k = None, None, None
            else:
                raise ValueError(f"Unknown causal attention backend: {causal_attn_backend}")
        else:
            seg1, seg2, max_seqlen_q, max_seqlen_k, total_seqlen_k = None, None, None, None, None

        # residual
        xo = torch.add(xh, residual, out=xh)
        residual = xo

        xo_ = xo
        xf, _, _ = layer_or_rmsnorm_fwd(
            xo_, moe_norm_w, moe_norm_b, norm_local_groups, stream_norm_eps, apply_rmsnorm
        )

        # MoE forward
        out, aux_loss_moe, routing_out, shared_hiddens, routing_state, rng_states, latent_out = moe_fwd(
            xf, moe_router_w,  moe_router_bias, routing_score_func, routing_scaling_factor, router_load_balancing_type,
            fc1_w, fc2_w, fc3_w, w_down, w_up, latent_norm_w, latent_post_rmsnorm, rmsnorm_eps,
            n_experts, n_local_experts, expert_start_idx, expert_end_idx, moe_topk,
            moe_router_type, router_qb_globalnorm,
            expert_w1, expert_w2, expert_w3, expert_backend, moe_permutation_backend,
            hidden_dropout, recompute_fc1_out, recompute_fc3_out
        )
        original_scores, routing_indices, org_topk_scores, tokens_per_expert = routing_out
        health_collector = get_active_health_collector()
        if health_collector is not None:
            health_collector.record_router_stats(
                "moe", layer_id, tokens_per_expert, org_topk_scores, moe_router_bias, aux_loss_moe,
            )
        h1, h3 = shared_hiddens
        group_sizes, input_splits, output_splits, curr_bsz = routing_state
        expert_hidden_rng_state, shared_hidden_rng_state = rng_states

        out, out_rng_state = memory_efficient_dropout_fwd(out, dropout, True)
        # residual
        out = torch.add(out, residual, out=out)
        # the mean over the routers with an auxiliary loss: dynamic QB routers have none
        if aux_loss_mova is None or aux_loss_moe is None:
            aux_loss = aux_loss_moe if aux_loss_mova is None else aux_loss_mova
        else:
            aux_loss = (aux_loss_mova + aux_loss_moe) * 0.5

        ctx.save_for_backward(
            x,  # (bsz, slen, d/MP)
            freqs_cis,  # (slen, s)
            bos_mask,  # (bsz, slen)
            seg1,
            seg2,
            attn_norm_w,  # (d/MP)
            attn_norm_b,  # (d/MP)
            wq,  # (d/MP, d)
            wk,  # (d/MP, d)
            wv,  # (n, v, d/MP)
            wr,  # (d/MP, d)
            wo,  # (d, v/MP)
            q_norm_w,  # (d/MP)
            k_norm_w,  # (d/MP)
            mova_router_w,
            mova_router_bias,
            moe_norm_w,  # (d)
            moe_norm_b,  # (d)
            fc1_w,
            fc2_w,
            fc3_w,
            w_down,
            w_up,
            latent_norm_w,
            moe_router_w,
            moe_router_bias,
            expert_w1,
            expert_w2,
            expert_w3,
            xq if not recompute_q else None,  # (bsz, slen, n_heads, head_dim)
            xk if not recompute_kv else None,  # (bsz, slen, n_kv_heads, head_dim)
            xv if not recompute_kv else None,  # (bsz, slen, n_kv_heads, head_dim)
            v_original_scores if not recompute_router else None,  # (bsz, slen, n_values)
            v_routing_indices,  # (bsz, slen, topk), or (routes) for dynamic QB
            v_org_topk_scores,  # (bsz, slen, topk), or (routes) for dynamic QB
            v_tokens_per_expert,  # (n_experts)
            attn_out if not recompute_attention else None,  # (bsz, slen, n_heads, head_dim)
            attn_readers if not recompute_attention else None,  # (bsz, slen, n_kv_heads, head_dim)
            attn_lse if not recompute_attention else None,  # (bsz, h/MP, slen, slen)
            flash_rng_state,
            xo,  # (bsz, slen, d/MP)
            original_scores if not recompute_router else None,  # (bsz, slen, n_experts)
            routing_indices,  # (bsz, slen, topk), or (routes) for dynamic QB
            org_topk_scores,  # (bsz, slen, topk), or (routes) for dynamic QB
            tokens_per_expert,  # (n_experts)
            h1 if not recompute_fc1_out else None,  # (bsz, slen, v/MP)
            h3 if not recompute_fc3_out else None,  # (bsz, slen, v/MP)
            latent_out,  # (bsz, slen, z/MP)
        )
        ctx.local_heads = local_heads
        ctx.local_kv_heads = local_kv_heads
        ctx.head_dim = head_dim
        ctx.rope_head_dim = rope_head_dim
        ctx.apply_nope = apply_nope
        ctx.norm_local_groups = norm_local_groups
        ctx.value_backend = value_backend
        # MoVA
        ctx.n_values = n_values
        ctx.mova_topk = mova_topk
        ctx.mova_router_type = mova_router_type
        ctx.v_group_sizes = v_group_sizes
        # MoE
        ctx.latent_post_rmsnorm = latent_post_rmsnorm
        ctx.n_experts = n_experts
        ctx.n_local_experts = n_local_experts
        ctx.expert_start_idx = expert_start_idx
        ctx.expert_end_idx = expert_end_idx
        ctx.expert_backend = expert_backend
        ctx.moe_topk = moe_topk
        ctx.moe_permutation_backend = moe_permutation_backend
        ctx.routing_score_func = routing_score_func
        ctx.moe_router_type = moe_router_type
        ctx.router_bias_update_rate = router_bias_update_rate
        ctx.router_qb_estimator = router_qb_estimator
        ctx.router_qb_decay = router_qb_decay
        ctx.router_qb_globalnorm = router_qb_globalnorm
        ctx.routing_scaling_factor = routing_scaling_factor
        ctx.router_load_balancing_type = router_load_balancing_type
        ctx.group_sizes = group_sizes
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits
        ctx.curr_bsz = curr_bsz
        # misc
        ctx.stream_norm_eps = stream_norm_eps
        ctx.rmsnorm_eps = rmsnorm_eps
        ctx.attn_act_func = attn_act_func
        ctx.apply_attn_gate = apply_attn_gate
        ctx.attn_gate_func = attn_gate_func
        ctx.dropout = dropout
        ctx.attention_dropout = attention_dropout
        ctx.hidden_dropout = hidden_dropout
        ctx.apply_rmsnorm = apply_rmsnorm
        ctx.causal_attn_backend = causal_attn_backend
        ctx.residual_func = residual_func
        ctx.residual_heads = residual_heads
        ctx.attn_stability_control = attn_stability_control
        ctx.deterministic = deterministic
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.total_seqlen_k = total_seqlen_k
        ctx.end_seq = end_seq

        ctx.attn_rng_state = attn_rng_state
        ctx.attn_out_rng_state = attn_out_rng_state
        ctx.xh_rng_state = xh_rng_state
        ctx.expert_hidden_rng_state = expert_hidden_rng_state
        ctx.shared_hidden_rng_state = shared_hidden_rng_state
        ctx.out_rng_state = out_rng_state

        return out, aux_loss, None

    @staticmethod
    def backward(ctx, out_grad, aux_loss_grad, cache):
        assert cache is None

        (
            x,  # (bsz, slen, d/MP)
            freqs_cis,  # (slen, s)
            bos_mask,  # (bsz, slen)
            seg1,
            seg2,
            attn_norm_w,  # (d/MP)
            attn_norm_b,  # (d/MP)
            wq,  # (d/MP, d)
            wk,  # (d/MP, d)
            wv,  # (n, v, d/MP)
            wr,  # (d/MP, d)
            wo,  # (d, v/MP)
            q_norm_w,  # (d/MP)
            k_norm_w,  # (d/MP)
            mova_router_w,
            mova_router_bias,
            moe_norm_w,  # (d)
            moe_norm_b,  # (d)
            fc1_w,
            fc2_w,
            fc3_w,
            w_down,
            w_up,
            latent_norm_w,
            moe_router_w,
            moe_router_bias,
            expert_w1,
            expert_w2,
            expert_w3,
            xq,  # (bsz, slen, n_heads, head_dim)
            xk,  # (bsz, slen, n_kv_heads, head_dim)
            xv,  # (bsz, slen, n_kv_heads, head_dim)
            v_original_scores,  # (bsz, slen, n_values)
            v_routing_indices,  # (bsz, slen, topk), or (routes) for dynamic QB
            v_org_topk_scores,  # (bsz, slen, topk), or (routes) for dynamic QB
            v_tokens_per_expert,  # (n_experts)
            attn_out,  # (bsz, slen, n_heads, head_dim)
            attn_readers,  # (bsz, slen, n_kv_heads, head_dim)
            attn_lse,  # (bsz, h/MP, slen, slen)
            flash_rng_state,
            xo,  # (bsz, slen, d/MP)
            original_scores,  # (bsz, slen, n_experts)
            routing_indices,  # (bsz, slen, topk), or (routes) for dynamic QB
            org_topk_scores,  # (bsz, slen, topk), or (routes) for dynamic QB
            tokens_per_expert,  # (n_experts)
            h1,  # (bsz, slen, v/MP)
            h3,  # (bsz, slen, v/MP)
            latent_out,  # (bsz, slen, z/MP)
        ) = ctx.saved_tensors

        local_heads = ctx.local_heads
        local_kv_heads = ctx.local_kv_heads
        head_dim = ctx.head_dim
        rope_head_dim = ctx.rope_head_dim
        apply_nope = ctx.apply_nope
        norm_local_groups = ctx.norm_local_groups

        # MoVA
        n_values = ctx.n_values
        mova_topk = ctx.mova_topk
        mova_router_type = ctx.mova_router_type
        v_group_sizes = ctx.v_group_sizes
        value_backend = ctx.value_backend
        # MoE
        latent_post_rmsnorm = ctx.latent_post_rmsnorm
        n_experts = ctx.n_experts
        n_local_experts = ctx.n_local_experts
        moe_topk = ctx.moe_topk
        expert_start_idx = ctx.expert_start_idx
        expert_end_idx = ctx.expert_end_idx
        expert_backend = ctx.expert_backend
        moe_permutation_backend = ctx.moe_permutation_backend
        routing_score_func = ctx.routing_score_func
        moe_router_type = ctx.moe_router_type
        router_bias_update_rate = ctx.router_bias_update_rate
        router_qb_estimator = ctx.router_qb_estimator
        router_qb_decay = ctx.router_qb_decay
        router_qb_globalnorm = ctx.router_qb_globalnorm
        routing_scaling_factor = ctx.routing_scaling_factor
        router_load_balancing_type = ctx.router_load_balancing_type
        group_sizes = ctx.group_sizes
        input_splits = ctx.input_splits
        output_splits = ctx.output_splits
        curr_bsz = ctx.curr_bsz

        dropout = ctx.dropout
        attention_dropout = ctx.attention_dropout
        hidden_dropout = ctx.hidden_dropout
        stream_norm_eps = ctx.stream_norm_eps
        rmsnorm_eps = ctx.rmsnorm_eps
        apply_rmsnorm = ctx.apply_rmsnorm
        causal_attn_backend = ctx.causal_attn_backend
        attn_act_func = ctx.attn_act_func
        apply_attn_gate = ctx.apply_attn_gate
        attn_gate_func = ctx.attn_gate_func
        residual_func = ctx.residual_func
        residual_heads = ctx.residual_heads
        attn_stability_control = ctx.attn_stability_control
        deterministic = ctx.deterministic
        max_seqlen_q = ctx.max_seqlen_q
        max_seqlen_k = ctx.max_seqlen_k
        total_seqlen_k = ctx.total_seqlen_k
        end_seq = ctx.end_seq

        attn_rng_state = ctx.attn_rng_state
        attn_out_rng_state = ctx.attn_out_rng_state
        xh_rng_state = ctx.xh_rng_state
        expert_hidden_rng_state = ctx.expert_hidden_rng_state
        shared_hidden_rng_state = ctx.shared_hidden_rng_state
        out_rng_state = ctx.out_rng_state

        attn_scale = 1.0 / math.sqrt(head_dim)
        bsz, seq_len, _ = xo.size()
        residual_grad = out_grad

        # recompute xf
        xf, xo_mean, xo_invvar = layer_or_rmsnorm_fwd(
            xo, moe_norm_w, moe_norm_b, norm_local_groups, stream_norm_eps, apply_rmsnorm
        )

        xf_flat = xf.flatten(end_dim=-2)
        # output dropout
        out_grad = memory_efficient_dropout_bwd(out_grad, dropout, out_rng_state)
        # Not in place: autograd hands the same aux-loss grad tensor to every layer whose aux losses were summed.
        # None without a load-balancing loss (the forward returns no aux loss).
        # The aux loss is the mean over the top-k routers: a dynamic QB router has none and ignores the grad.
        if aux_loss_grad is not None and mova_router_type == 'topk' and moe_router_type == 'topk':
            aux_loss_grad = aux_loss_grad * 0.5

        # recompute mx
        mx, x_mean, x_invvar = layer_or_rmsnorm_fwd(
            x, attn_norm_w, attn_norm_b, norm_local_groups, stream_norm_eps, apply_rmsnorm
        )
        sx = mx
        mx, handle_mx = all_gather(mx, parallel_region='model', async_op=True)

        # MoE backward
        xf_grad, ew1_grad, ew2_grad, ew3_grad, fc1_w_grad, fc2_w_grad, fc3_w_grad, moe_router_w_grad, \
            w_down_grad, w_up_grad, latent_norm_w_grad = moe_bwd(
            out_grad, aux_loss_grad, xf, xf_flat, original_scores, routing_indices, org_topk_scores, tokens_per_expert,
            moe_router_w, moe_router_bias, router_bias_update_rate, routing_score_func, routing_scaling_factor, router_load_balancing_type,
            h1, h3, latent_out, fc1_w, fc2_w, fc3_w, w_down, w_up, latent_norm_w, latent_post_rmsnorm, rmsnorm_eps,
            n_experts, n_local_experts, moe_topk,
            moe_router_type, router_qb_estimator, router_qb_decay, router_qb_globalnorm, expert_w1, expert_w2, expert_w3,
            expert_backend, moe_permutation_backend, hidden_dropout, group_sizes, input_splits, output_splits, curr_bsz,
            expert_hidden_rng_state, shared_hidden_rng_state, False,
        )

        xo_grad, moe_norm_w_grad, moe_norm_b_grad = layer_or_rmsnorm_bwd(
            xf_grad, xo, xo_mean, xo_invvar, moe_norm_w, moe_norm_b, norm_local_groups, apply_rmsnorm
        )

        residual_grad = torch.add(xo_grad, residual_grad, out=xo_grad)
        xh_grad = residual_grad
        xh_grad = memory_efficient_dropout_bwd(xh_grad, dropout, xh_rng_state)
        xh_grad, handle_xh = all_gather(xh_grad, parallel_region='model', async_op=True)

        if bos_mask is not None:
            if causal_attn_backend == 'flash':
                segments = seg1, seg2, max_seqlen_q, max_seqlen_k, total_seqlen_k
            elif causal_attn_backend == 'xattn':
                segments = seg1, total_seqlen_k
            else:
                raise ValueError(f"Unknown causal attention backend: {causal_attn_backend}")
        else:
            segments = None

        if handle_mx is not None:
            handle_mx.wait()
            mx = reshape_gathered_tensor_along_specific_dim(mx, gather_dim=2)

        attn_outs, q_outs, k_outs, v_outs, handle_kv, attn_gate_outs, router_outs = mova_recompute(
            attn_out, attn_readers, attn_lse, xq, xk, xv, end_seq, sx,
            v_original_scores, v_routing_indices, v_org_topk_scores, v_group_sizes,
            mova_router_w, routing_score_func, routing_scaling_factor,
            n_values, mova_topk, mova_router_type, router_qb_globalnorm, value_backend, moe_permutation_backend,
            mx, freqs_cis, bos_mask, segments, wq, wk, wv, wr, q_norm_w, k_norm_w,
            head_dim, rope_head_dim, apply_nope, local_heads, local_kv_heads, rmsnorm_eps,
            attn_scale, attn_act_func, apply_attn_gate, attn_gate_func,
            attention_dropout, attn_rng_state, causal_attn_backend, attn_stability_control
        )
        attn_out, attn_readers, attn_lse = attn_outs
        xq, xq_, xq_rstd = q_outs
        xk, kq_, xk_, xk_rstd = k_outs
        xv, xvv_, xv_ = v_outs
        handle_xk, handle_xv = handle_kv
        rmx, r, g = attn_gate_outs
        permuted_sx, v_original_scores, v_sorted_indices, v_inverse_indices = router_outs

        # B x L x H x V -> B x L x H*V
        attn = rearrange(attn_out, 'b l h v -> b l (h v)')
        gattn = attn * r if r is not None else attn
        gattn, attn_noise = memory_efficient_dropout_fwd(gattn, hidden_dropout, True, attn_out_rng_state)

        if handle_xh is not None:
            handle_xh.wait()
            xh_grad = reshape_gathered_tensor_along_specific_dim(xh_grad, gather_dim=2)
        # B x L x D
        attn_grad = xh_grad.matmul(wo)
        attn_grad = memory_efficient_dropout_bwd(attn_grad, hidden_dropout, attn_out_rng_state, attn_noise)
        attn_r_grad = torch.mul(attn_grad, r, out=r) if r is not None else attn_grad
        r_grad = torch.mul(attn_grad, attn, out=attn_grad) if r is not None else None

        # grads for wh2
        attn_flat = gattn.flatten(end_dim=-2)
        wo_grad = xh_grad.flatten(end_dim=-2).t().matmul(attn_flat)

        if handle_xv is not None:
            assert handle_xk is not None
            handle_xk.wait()
            xk_ = reshape_gathered_tensor_along_specific_dim(xk_, gather_dim=1)[:, :end_seq]
            handle_xv.wait()
            xv_ = reshape_gathered_tensor_along_specific_dim(xv_, gather_dim=1)[:, :end_seq]
            if total_seqlen_k is not None:
                xk_ = xk_[:, -total_seqlen_k:]
                xv_ = xv_[:, -total_seqlen_k:]

        # MHA backward
        # B x L x D -> B x L x H x D/H
        attn_r_grad = attn_r_grad.view(bsz, seq_len, local_heads, head_dim)
        x_grad, wq_grad, wk_grad, wv_grad, wr_grad, \
        q_norm_w_grad, k_norm_w_grad, attn_norm_w_grad, attn_norm_b_grad, mova_router_w_grad = mova_bwd(
            attn_r_grad, r_grad, aux_loss_grad, attn_out, attn_readers, attn_lse, xq_, kq_, xk_, xv_,
            total_seqlen_k, end_seq, freqs_cis, bos_mask, segments,local_kv_heads, rope_head_dim, apply_nope,
            xq, xk, xv, xvv_, xq_rstd , xk_rstd, rmx, g, mx, q_norm_w, k_norm_w, wq, wk, wv, wr,
            attn_scale, attn_act_func, apply_attn_gate, attn_gate_func, attention_dropout,
            flash_rng_state, causal_attn_backend, attn_stability_control, deterministic,
            sx, permuted_sx, v_original_scores, v_routing_indices, v_org_topk_scores, v_tokens_per_expert,
            v_sorted_indices, v_inverse_indices, v_group_sizes, mova_router_w, mova_router_bias, router_bias_update_rate,
            routing_score_func, routing_scaling_factor, router_load_balancing_type, n_values, mova_topk,
            mova_router_type, router_qb_estimator, router_qb_decay, router_qb_globalnorm,
            value_backend, moe_permutation_backend, x, x_mean, x_invvar,
            attn_norm_w, attn_norm_b, norm_local_groups, apply_rmsnorm,
        )

        # residual connection
        x_grad = torch.add(x_grad, residual_grad, out=x_grad)

        return (
            None,  # layer_id
            x_grad,
            None,  # freqs_cis
            None,  # bos mask
            None,  # segments
            attn_norm_w_grad,
            attn_norm_b_grad,
            wq_grad,
            wk_grad,
            wv_grad,
            wr_grad,
            wo_grad,
            q_norm_w_grad,
            k_norm_w_grad,
            None,  # local_heads
            None,  # local_kv_heads
            None,  # head_dim
            None,  # rope_head_dim
            None,  # apply_nope
            mova_router_w_grad,
            None,  # n_values
            None,  # mova_topk
            None,  # mova_router_type
            None,  # mova_router_bias
            None,  # value_backend
            None,  # attn_act_func
            None,  # apply_attn_gate
            None,  # attn_gate_func
            None,  # causal_attn_backend
            moe_norm_w_grad,
            moe_norm_b_grad,
            None,  # norm_local_groups
            fc1_w_grad,
            fc2_w_grad,
            fc3_w_grad,
            w_down_grad,
            w_up_grad,
            latent_norm_w_grad,
            None,  # latent_post_rmsnorm
            moe_router_w_grad,
            None,  # n_experts
            None,  # n_local_experts
            None,  # expert_start_idx
            None,  # expert_end_idx
            None,  # moe_topk
            None,  # moe_permutation_backend
            None,  # routing_score_func
            None,  # moe_router_type
            None,  # router_bias
            None,  # router_bias_update_rate
            None,  # router_qb_estimator
            None,  # router_qb_decay
            None,  # router_qb_globalnorm
            None,  # routing_scaling_factor
            None,  # router_load_balancing_type
            ew1_grad,
            ew2_grad,
            ew3_grad,
            None,  # moe expert backend
            None,  # dropout
            None,  # attention_dropout
            None,  # hidden_dropout
            None,  # stream_norm_eps
            None,  # rmsnorm_eps
            None,  # apply_rmsnorm
            None,  # residual_func
            None,  # residual_heads
            None,  # attn_stability_control
            None,  # deterministic
            None,  # recompute_q
            None,  # recompute_kv
            None,  # recompute_attention
            None,  # recompute_fc1_out
            None,  # recompute_fc3_out
            None,  # recompute_router
        )
