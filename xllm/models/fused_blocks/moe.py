from functools import partial
import torch
from torch.nn import functional as F
from einops import rearrange

from xllm.distributed import (
    get_model_parallel_rank,
    get_model_parallel_world_size
)
from xllm.distributed.utils import reshape_gathered_tensor_along_specific_dim
from xllm.modules.fused_ops import (
    memory_efficient_dropout_fwd,
    memory_efficient_dropout_bwd,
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
    fused_permute_y_fwd,
    fused_permute_y_bwd_y_grad,
    fused_permute_y_bwd_scores_grad,
    fused_segment_y_bwd_y_grad,
    fused_segment_y_bwd_weights_grad,
    grouped_experts_fwd,
    grouped_experts_bwd,
    rmsnorm_fwd,
    rmsnorm_bwd,
)
from .distributed import (
    all_gather,
    all_reduce,
    all_to_all,
    reduce_scatter,
    scatter,
)


def latent_norm_fwd(latent, weight, eps):
    # RMSNorm over the full latent width: B x L x Z/TP -> B x L x Z/TP
    latent, _ = all_gather(latent, parallel_region='model', async_op=False)
    if weight is not None:
        weight, _ = all_gather(weight, parallel_region='model', async_op=False)
    out, rstd = rmsnorm_fwd(latent, weight, 1, eps)
    return scatter(out, parallel_region='model').contiguous(), (latent, rstd, weight)


def latent_norm_bwd(out_grad, latent, rstd, weight):
    out_grad, _ = all_gather(out_grad, parallel_region='model', async_op=False)
    latent_grad, weight_grad = rmsnorm_bwd(out_grad, latent, rstd, weight, 1)
    latent_grad = scatter(latent_grad, parallel_region='model').contiguous()
    if weight_grad is not None:
        weight_grad = scatter(weight_grad, parallel_region='model').contiguous()
    return latent_grad, weight_grad


def moe_fwd(
    xf, router_w, router_bias, routing_score_func, routing_scaling_factor, router_load_balancing_type,
    fc1_w, fc2_w, fc3_w, w_down, w_up, latent_norm_w, latent_post_rmsnorm, rmsnorm_eps,
    n_experts, n_local_experts, expert_start_idx, expert_end_idx, topk,
    router_type, router_qb_globalnorm,
    expert_w1, expert_w2, expert_w3, expert_backend, moe_permutation_backend,
    hidden_dropout, recompute_fc1_out, recompute_fc3_out,
):
    bsz, seq_len, _ = xf.size()
    # Router logits
    # B x L x N
    routing_logits = F.linear(xf, router_w).to(torch.float32)
    routing_logits, handle_router = all_reduce(routing_logits, parallel_region='model', async_op=True)

    if fc1_w is not None:
        h1, handle_h1 = all_reduce(F.linear(xf, fc1_w), parallel_region='model', async_op=True)
    else:
        h1, handle_h1 = None, None

    # LatentMoE: the routed experts read the down-projection of the input
    if w_down is not None:
        # B x L x Z/TP
        latent_x, handle_latent_x = reduce_scatter(F.linear(xf, w_down), parallel_region='model', async_op=True)
    else:
        latent_x, handle_latent_x = xf, None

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
        topk_scores = (topk_scores * routing_scaling_factor if routing_scaling_factor else topk_scores).to(xf)
        # B*L*K
        routing_indices_flat = routing_indices.flatten()
        # N
        tokens_per_expert = torch.bincount(routing_indices_flat, minlength=n_experts)
        sorted_indices = torch.argsort(routing_indices_flat, stable=True)
        permute_indices = sorted_indices // topk
    elif router_type == 'dynamic_qb':
        # The thresholds (router_bias) balance the load, so there is no auxiliary loss, whatever the load balancing type.
        router_load_balancing_type = None
        routing_scores, _ = dynamic_qb_routing_scores(original_scores, routing_score_func, router_qb_globalnorm)
        # One entry per route, with the routes grouped by expert: routing_indices holds their tokens.
        expert_indices, routing_indices, org_topk_scores = dynamic_qb_select(routing_scores, router_bias)
        # kept in fp32
        topk_scores = dynamic_qb_weights_fwd(
            org_topk_scores, routing_indices, bsz * seq_len, not router_qb_globalnorm and topk > 1, routing_scaling_factor
        )
        # N
        tokens_per_expert = torch.bincount(expert_indices, minlength=n_experts)
        permute_indices = routing_indices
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
            aux_loss = torch.dot(freq_per_expert, prob_per_expert) * n_experts
        elif router_load_balancing_type == 'entropy':
            aux_loss = torch.dot(freq_per_expert - (1.0 / n_experts), torch.log(prob_per_expert))
        else:
            raise ValueError(f"Unknown load balancing type: {router_load_balancing_type}.")

    rank = get_model_parallel_rank()
    world_size = get_model_parallel_world_size()
    group_sizes = tokens_per_expert[expert_start_idx:expert_end_idx].tolist()
    input_splits = tokens_per_expert.view(-1, n_local_experts).sum(dim=1).tolist()
    curr_bsz = input_splits[rank]
    output_splits = [curr_bsz for _ in range(world_size)]

    if handle_latent_x is not None:
        handle_latent_x.wait()

    # B*L*K x D/TP
    permuted_x = torch.index_select(latent_x.view(bsz * seq_len, -1), 0, permute_indices)
    xp, handle_xp = all_to_all(permuted_x, input_splits, output_splits, parallel_region='model', async_op=True)

    if fc3_w is not None:
        h3, handle_h3 = all_reduce(F.linear(xf, fc3_w), parallel_region='model', async_op=True)
    else:
        h3, handle_h3 = None, None

    if h1 is not None:
        if handle_h1 is not None:
            handle_h1.wait()
        h1s = F.silu(h1)
    else:
        h1s = None

    if handle_xp is not None:
        handle_xp.wait()

    # B' x D
    if curr_bsz > 0:
        ew1 = rearrange(expert_w1, '(n s) d -> n s d', n=n_local_experts)
        ew2 = rearrange(expert_w2, '(n s) d -> n s d', n=n_local_experts)
        ew3 = rearrange(expert_w3, '(n s) d -> n s d', n=n_local_experts)
        xp = rearrange(xp, '(w b) d -> b (w d)', w=world_size)
        y2, _, _, _, _, expert_hidden_rng_state = grouped_experts_fwd(
            xp, ew1, ew2, ew3, group_sizes, expert_backend,
            memory_efficient=True, dropout=hidden_dropout,
        )
        y2 = rearrange(y2, 'b (w d) -> (w b) d', w=world_size)
    else:
        y2 = xp
        expert_hidden_rng_state = None

    y2, handle_y2 = all_to_all(y2, output_splits, input_splits, parallel_region='model', async_op=True)

    if h3 is not None:
        assert h1s is not None
        if handle_h3 is not None:
            handle_h3.wait()
        hidden, shared_hidden_rng_state = memory_efficient_dropout_fwd(h1s * h3, hidden_dropout, True)
        y1 = F.linear(hidden, fc2_w)
        if not recompute_fc1_out:
            h1 = torch.chunk(h1, world_size, dim=-1)[rank].contiguous()
        if not recompute_fc3_out:
            h3 = torch.chunk(h3, world_size, dim=-1)[rank].contiguous()
    else:
        assert h1 is None
        y1, shared_hidden_rng_state = None, None

    if handle_y2 is not None:
        handle_y2.wait()

    # permute y2
    if router_type == 'topk':
        y2, _ = fused_permute_y_fwd(sorted_indices, y2, topk_scores, bsz, seq_len, topk, moe_permutation_backend)
    else:
        y2 = fused_segment_y(routing_indices, y2, topk_scores, bsz * seq_len, moe_permutation_backend)
        y2 = y2.view(bsz, seq_len, -1)

    # LatentMoE: project the routed mixture back up
    if w_up is not None:
        if latent_post_rmsnorm:
            # B x L x Z/TP: the input of the norm is kept for the backward
            latent_out = y2
            y2, _ = latent_norm_fwd(latent_out, latent_norm_w, rmsnorm_eps)
        else:
            latent_out = None
        # B x L x D/TP
        y2, _ = reduce_scatter(F.linear(y2, w_up), parallel_region='model', async_op=False)
    else:
        latent_out = None

    # combine shared expert
    out = torch.add(y1, y2, out=y2) if y1 is not None else y2

    return (
        out, aux_loss, (original_scores, routing_indices, org_topk_scores, tokens_per_expert), (h1, h3),
        (group_sizes, input_splits, output_splits, curr_bsz), (expert_hidden_rng_state, shared_hidden_rng_state),
        latent_out
    )


def moe_bwd(
    out_grad, aux_loss_grad, xf, xf_flat, original_scores, routing_indices, org_topk_scores, tokens_per_expert,
    router_w, router_bias, router_bias_update_rate, routing_score_func, routing_scaling_factor, router_load_balancing_type,
    h1, h3, latent_out, fc1_w, fc2_w, fc3_w, w_down, w_up, latent_norm_w, latent_post_rmsnorm, rmsnorm_eps,
    n_experts, n_local_experts, topk,
    router_type, router_qb_estimator, router_qb_decay, router_qb_globalnorm, expert_w1, expert_w2, expert_w3,
    expert_backend, moe_permutation_backend, hidden_dropout, group_sizes, input_splits, output_splits, curr_bsz,
    expert_hidden_rng_state, shared_hidden_rng_state, gather_before_norm,
):
    bsz, seq_len, _ = xf.size()
    world_size = len(output_splits)
    # LatentMoE: recompute the down-projection, and gather the output grad for the up-projection
    if w_down is not None:
        # B x L x Z/TP
        latent_x, handle_latent_x = reduce_scatter(F.linear(xf, w_down), parallel_region='model', async_op=True)
        # B x L x D
        out_grad_full, handle_out_grad = all_gather(out_grad, parallel_region='model', async_op=True)
    else:
        latent_x, handle_latent_x = xf, None

    # recompute router
    if original_scores is None:
        routing_logits = F.linear(xf, router_w).to(torch.float32)
        routing_logits, handle_router = all_reduce(routing_logits, parallel_region='model', async_op=True)
    else:
        routing_logits, handle_router = None, None

    # recompute h1
    if fc1_w is not None:
        if h1 is None:
            h1, handle_h1 = all_reduce(F.linear(xf, fc1_w), parallel_region='model', async_op=True)
        else:
            h1, handle_h1 = all_gather(h1, parallel_region='model', async_op=True)
    else:
        handle_h1 = None

    # recompute h3
    if fc3_w is not None:
        if h3 is None:
            h3, handle_h3 = all_reduce(F.linear(xf, fc3_w), parallel_region='model', async_op=True)
        else:
            h3, handle_h3 = all_gather(h3, parallel_region='model', async_op=True)
    else:
        handle_h3 = None

    if router_type == 'topk':
        if topk > 1:
            topk_scores_denom = org_topk_scores.sum(dim=-1, keepdim=True)
            topk_scores = org_topk_scores / topk_scores_denom
        else:
            topk_scores_denom = None
            topk_scores = org_topk_scores
        scaled_topk_scores = (topk_scores * routing_scaling_factor if routing_scaling_factor else topk_scores).to(xf)

        # B*L*K
        sorted_indices = torch.argsort(routing_indices.flatten(), stable=True)
        permute_indices = sorted_indices // topk
    elif router_type == 'dynamic_qb':
        # The thresholds (router_bias) balance the load, so there is no auxiliary loss, whatever the load balancing type.
        router_load_balancing_type, aux_loss_grad = None, None
        # One entry per route, with the routes grouped by expert: routing_indices holds their tokens.
        scaled_topk_scores = dynamic_qb_weights_fwd(
            org_topk_scores, routing_indices, bsz * seq_len, not router_qb_globalnorm and topk > 1, routing_scaling_factor
        )
        permute_indices = routing_indices
    else:
        raise ValueError(f"Unknown router type: {router_type}.")

    # recompute xp
    if handle_latent_x is not None:
        handle_latent_x.wait()
    # B*L*K x D/TP
    permuted_x = torch.index_select(latent_x.view(bsz * seq_len, -1), 0, permute_indices)
    xp, handle_xp = all_to_all(permuted_x, input_splits, output_splits, parallel_region='model', async_op=True)

    # grad of the routed mixture
    if w_up is not None:
        if handle_out_grad is not None:
            handle_out_grad.wait()
            out_grad_full = reshape_gathered_tensor_along_specific_dim(out_grad_full, gather_dim=2)
        # (B x L x D) x (D x Z/TP) -> B x L x Z/TP
        y2_out_grad = out_grad_full.matmul(w_up)
        if latent_post_rmsnorm:
            latent_out, latent_norm_saved = latent_norm_fwd(latent_out, latent_norm_w, rmsnorm_eps)
            y2_out_grad, latent_norm_w_grad = latent_norm_bwd(y2_out_grad, *latent_norm_saved)
            # (D x B*L) x (B*L x Z/TP) -> D x Z/TP
            w_up_grad = out_grad_full.flatten(end_dim=-2).t().matmul(latent_out.flatten(end_dim=-2))
        else:
            # w_up_grad needs the mixture, recomputed below from the outputs of the experts
            latent_norm_w_grad = None
    else:
        y2_out_grad = out_grad
        w_up_grad, latent_norm_w_grad = None, None

    # B*L*K x D/TP
    if router_type == 'topk':
        y2_grad, inverse_indices = fused_permute_y_bwd_y_grad(
            y2_out_grad, sorted_indices, scaled_topk_scores, bsz, seq_len, topk, moe_permutation_backend
        )
    else:
        y2_grad = fused_segment_y_bwd_y_grad(
            y2_out_grad.flatten(end_dim=-2), routing_indices, scaled_topk_scores, moe_permutation_backend
        )
    y2_grad, handle_y2_grad = all_to_all(y2_grad, input_splits, output_splits, parallel_region='model', async_op=True)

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

    # B x L x D/TP
    if fc1_w is not None:
        if handle_h1 is not None:
            handle_h1.wait()
            if h1.dim() == 4:
                h1 = reshape_gathered_tensor_along_specific_dim(h1, gather_dim=2)
        h1s = F.silu(h1)

        if handle_h3 is not None:
            handle_h3.wait()
            if h3.dim() == 4:
                h3 = reshape_gathered_tensor_along_specific_dim(h3, gather_dim=2)

        y1_grad = out_grad
        h, h_noise = memory_efficient_dropout_fwd(h1s * h3, hidden_dropout, True, shared_hidden_rng_state)
        h_grad = y1_grad.matmul(fc2_w)
        h_grad, handle_h = all_reduce(h_grad, parallel_region='model', async_op=True)
        h = h.flatten(end_dim=-2)
        fc2_w_grad = y1_grad.flatten(end_dim=-2).t().matmul(h)
    else:
        assert h1 is None and h3 is None
        h_grad, fc2_w_grad, h1s = None, None, None
        handle_h, h_noise = None, None

    if handle_xp is not None:
        handle_xp.wait()

    # B' x D
    if curr_bsz > 0:
        ew1 = rearrange(expert_w1, '(n s) d -> n s d', n=n_local_experts)
        ew2 = rearrange(expert_w2, '(n s) d -> n s d', n=n_local_experts)
        ew3 = rearrange(expert_w3, '(n s) d -> n s d', n=n_local_experts)
        xp = rearrange(xp, '(w b) d -> b (w d)', w=world_size)
        y2, eh1, eh1s, eh3, eh, expert_hidden_noise = grouped_experts_fwd(
            xp, ew1, ew2, ew3, group_sizes, expert_backend, False, hidden_dropout, expert_hidden_rng_state
        )
        y2 = rearrange(y2, 'b (w d) -> (w b) d', w=world_size)
    else:
        y2 = xp
        eh1, eh1s, eh3, eh = None, None, None, None
        ew1, ew2, ew3 = None, None, None
        expert_hidden_noise = None

    y2, handle_y2 = all_to_all(y2, output_splits, input_splits, parallel_region='model', async_op=True)

    if handle_y2_grad is not None:
        handle_y2_grad.wait()

    # B*L*K x D/TP
    if curr_bsz > 0:
        y2_grad = rearrange(y2_grad, '(w b) d -> b (w d)', w=world_size)
        xp_grad, ew1_grad, ew2_grad, ew3_grad = grouped_experts_bwd(
            y2_grad, xp, ew1, ew2, ew3, eh1, eh1s, eh3, eh, group_sizes, expert_backend,
            True, hidden_dropout, expert_hidden_rng_state, expert_hidden_noise
        )
        xp_grad = rearrange(xp_grad, 'b (w d) -> (w b) d', w=world_size)
        ew1_grad = rearrange(ew1_grad, 'n s d -> (n s) d')
        ew2_grad = rearrange(ew2_grad, 'n s d -> (n s) d')
        ew3_grad = rearrange(ew3_grad, 'n s d -> (n s) d')
    else:
        xp_grad = y2_grad
        # FSDP must reduce the same parameters even when this rank has no expert tokens.
        ew1_grad = torch.zeros_like(expert_w1)
        ew2_grad = torch.zeros_like(expert_w2)
        ew3_grad = torch.zeros_like(expert_w3)

    xp_grad, handle_xp_grad = all_to_all(xp_grad, output_splits, input_splits, parallel_region='model', async_op=True)

    if fc1_w is not None:
        if handle_h is not None:
            handle_h.wait()
        h_grad = memory_efficient_dropout_bwd(h_grad, hidden_dropout, shared_hidden_rng_state, h_noise)
        h1s_grad = h_grad * h3
        h1_grad = torch.ops.aten.silu_backward(h1s_grad, h1)
        h3_grad = h_grad * h1s
        # xf_grad from shared experts
        xf_grad_shared = h1_grad.matmul(fc1_w) + h3_grad.matmul(fc3_w)
        fc1_w_grad = h1_grad.flatten(end_dim=-2).t().matmul(xf_flat)
        fc3_w_grad = h3_grad.flatten(end_dim=-2).t().matmul(xf_flat)
    else:
        xf_grad_shared = None
        fc1_w_grad, fc3_w_grad = None, None

    if handle_y2 is not None:
        handle_y2.wait()

    # router grad
    if router_type == 'topk':
        topk_scores_grad = fused_permute_y_bwd_scores_grad(
            y2_out_grad, inverse_indices, y2, bsz, seq_len, topk, moe_permutation_backend
        )
        topk_scores_grad = topk_scores_grad.float()
        if routing_scaling_factor is not None:
            topk_scores_grad = topk_scores_grad * routing_scaling_factor

        if topk > 1:
            topk_scores_grad = (topk_scores_grad - (topk_scores_grad * topk_scores).sum(dim=-1, keepdim=True)) / topk_scores_denom

        original_scores_grad = torch.zeros_like(original_scores).scatter(-1, routing_indices, topk_scores_grad)
    else:
        topk_scores_grad = fused_segment_y_bwd_weights_grad(
            y2_out_grad.flatten(end_dim=-2), routing_indices, y2, moe_permutation_backend
        )
        # the routes are grouped by expert
        expert_indices = torch.repeat_interleave(tokens_per_expert)
        routing_scores, routing_scores_denom = dynamic_qb_routing_scores(
            original_scores, routing_score_func, router_qb_globalnorm
        )
        original_scores_grad = dynamic_qb_weights_bwd(
            topk_scores_grad, routing_scores, routing_scores_denom, org_topk_scores, expert_indices, routing_indices,
            not router_qb_globalnorm and topk > 1, routing_scaling_factor,
        )
    original_scores_grad, handle_scores = all_reduce(original_scores_grad, parallel_region='model', async_op=True)

    # LatentMoE without the norm: recompute the routed mixture
    if w_up is not None and not latent_post_rmsnorm:
        # B x L x Z/TP
        if router_type == 'topk':
            latent_out, _ = fused_permute_y_fwd(
                sorted_indices, y2, scaled_topk_scores, bsz, seq_len, topk, moe_permutation_backend
            )
        else:
            latent_out = fused_segment_y(
                routing_indices, y2, scaled_topk_scores, bsz * seq_len, moe_permutation_backend
            )
        # (D x B*L) x (B*L x Z/TP) -> D x Z/TP
        w_up_grad = out_grad_full.flatten(end_dim=-2).t().matmul(latent_out.flatten(end_dim=-2))

    if router_load_balancing_type is None:
        assert aux_loss_grad is None
        original_scores_grad_aux = None
    else:
        # B x L x N
        probs, org_scores_denom = calc_probs(original_scores, routing_score_func)
        freq_per_expert = tokens_per_expert / (bsz * seq_len * topk)
        if router_load_balancing_type == 'dot':
            coeff = n_experts / (bsz * seq_len)
            probs_grad = (aux_loss_grad * freq_per_expert * coeff).view(1, 1, n_experts)
        elif router_load_balancing_type == 'entropy':
            prob_per_expert = probs.sum(dim=(0, 1))
            freq_per_expert = freq_per_expert - (1.0 / n_experts)
            probs_grad = (aux_loss_grad * freq_per_expert).div(prob_per_expert).view(1, 1, n_experts)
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

    # xf grad from expert
    if handle_xp_grad is not None:
        handle_xp_grad.wait()
    if router_type == 'topk':
        # re-order
        xp_grad = torch.index_select(xp_grad, 0, inverse_indices)
        # B x L x K x D/TP -> B x L x D/TP
        xf_grad = xp_grad.view(bsz, seq_len, topk, -1).sum(dim=2)
    else:
        # the sum of the routes of every token: routes x D/TP -> B x L x D/TP
        xf_grad = fused_segment_y(
            routing_indices, xp_grad, torch.ones_like(scaled_topk_scores), bsz * seq_len, moe_permutation_backend
        ).view(bsz, seq_len, -1)

    # LatentMoE: back through the down-projection
    if w_down is not None:
        # B x L x Z
        latent_x_grad, _ = all_gather(xf_grad, parallel_region='model', async_op=False)
        # (B x L x Z) x (Z x D/TP) -> B x L x D/TP
        xf_grad = latent_x_grad.matmul(w_down)
        # (Z x B*L) x (B*L x D/TP) -> Z x D/TP
        w_down_grad = latent_x_grad.flatten(end_dim=-2).t().matmul(xf_flat)
    else:
        w_down_grad = None

    if xf_grad_shared is not None:
        xf_grad = torch.add(xf_grad, xf_grad_shared, out=xf_grad)

    if handle_scores is not None:
        handle_scores.wait()

    if original_scores_grad_aux is not None:
        original_scores_grad = torch.add(original_scores_grad, original_scores_grad_aux, out=original_scores_grad)

    if routing_score_func == 'softmax':
        routing_logits_grad = torch.ops.aten._softmax_backward_data(
            original_scores_grad, original_scores, -1, torch.float32
        )
    elif routing_score_func == 'sigmoid':
        routing_logits_grad = torch.ops.aten.sigmoid_backward(original_scores_grad, original_scores)
    else:
        raise ValueError(f"Unknown score function: {routing_score_func}.")

    routing_logits_grad = routing_logits_grad.to(xf)
    # (B x L x N) x (N x D/TP) -> B x L x D/TP
    xf_grad_router = routing_logits_grad.matmul(router_w)
    xf_grad = torch.add(xf_grad, xf_grad_router, out=xf_grad)

    if gather_before_norm:
        xf_grad, handle_xf = all_gather(xf_grad, parallel_region='model', async_op=True)
    else:
        handle_xf = None

    # B*L x N
    routing_logits_grad = routing_logits_grad.view(bsz * seq_len, -1)
    # (N x B*L) x (B*L x D/TP) -> N x D/TP
    router_w_grad = routing_logits_grad.t().matmul(xf_flat)

    # update router bias
    if router_type == 'dynamic_qb':
        update_dynamic_qb_bias(router_bias, routing_scores, topk, router_qb_estimator, router_qb_decay)
    elif router_bias is not None:
        if handle_bias is not None:
            handle_bias.wait()
        average_tokens = tokens_per_expert.sum() / n_experts
        bias_update = torch.sign(average_tokens - tokens_per_expert)
        router_bias.add_(bias_update, alpha=router_bias_update_rate)

    if handle_xf is not None:
        handle_xf.wait()
        xf_grad = reshape_gathered_tensor_along_specific_dim(xf_grad, gather_dim=2)

    return (
        xf_grad, ew1_grad, ew2_grad, ew3_grad, fc1_w_grad, fc2_w_grad, fc3_w_grad, router_w_grad,
        w_down_grad, w_up_grad, latent_norm_w_grad
    )
