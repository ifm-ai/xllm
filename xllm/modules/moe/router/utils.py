from functools import partial

import torch
from torch import Tensor
import torch.nn.functional as F

from xllm.distributed import (
    get_hybrid_shard_data_parallel_group,
    get_hybrid_shard_data_parallel_world_size
)


def all_reduce(x: Tensor, world_size: int, group: torch.distributed.ProcessGroup, async_op: bool = False):
    if world_size == 1:
        return x, None
    # All-reduce.
    handle = torch.distributed.all_reduce(x, group=group, async_op=async_op)
    return x, handle


def calc_scores(logits: Tensor, score_func: str):
    if score_func == 'softmax':
        score_fn = partial(F.softmax, dim=-1, dtype=torch.float32)
    elif score_func == 'sigmoid':
        score_fn = torch.sigmoid
    else:
        raise ValueError(f"Unknown score function: {score_func}.")

    return score_fn(logits)


def calc_probs(scores: Tensor, score_func: str):
    # B x L x N
    if score_func == 'softmax':
        denom = None
        probs = scores
    elif score_func == 'sigmoid':
        denom = scores.sum(dim=-1, keepdim=True)
        probs = scores / denom
    else:
        raise ValueError(f"Unknown score function: {score_func}.")

    return probs, denom


def calc_aux_loss(
    x, load_balancing_type, n_experts, n_activated_experts, scores, score_func, tokens_per_expert
):
    bsz, seq_len, _ = x.shape
    total_tokens = bsz * seq_len * n_activated_experts

    if load_balancing_type is None:
        aux_loss = None
    else:
        # B x L x N
        probs, _ = calc_probs(scores, score_func)
        prob_per_expert = probs.mean(dim=(0, 1))
        freq_per_expert = tokens_per_expert / total_tokens
        if load_balancing_type == 'dot':
            aux_loss = torch.dot(freq_per_expert, prob_per_expert) * n_experts
        elif load_balancing_type == 'entropy':
            aux_loss = torch.dot(freq_per_expert - (1.0 / n_experts), torch.log(prob_per_expert))
        else:
            raise ValueError(f"Unknown load balancing type: {load_balancing_type}.")

    return aux_loss


def calc_grad_from_aux_loss(
    x, aux_loss_grad, load_balancing_type, n_experts, n_activated_experts, scores, score_func, tokens_per_expert
):
    bsz, seq_len, _ = x.shape

    # aux loss grad
    if load_balancing_type is None:
        assert aux_loss_grad is None
        scores_grad_aux = None
    else:
        # B x L x N
        probs, org_scores_denom = calc_probs(scores, score_func)
        freq_per_expert = tokens_per_expert / (bsz * seq_len * n_activated_experts)
        if load_balancing_type == 'dot':
            coeff = n_experts / (bsz * seq_len)
            probs_grad = (aux_loss_grad * freq_per_expert * coeff).view(1, 1, n_experts)
        elif load_balancing_type == 'entropy':
            prob_per_expert = probs.sum(dim=(0, 1))
            freq_per_expert = freq_per_expert - (1.0 / n_experts)
            probs_grad = (aux_loss_grad * freq_per_expert).div(prob_per_expert).view(1, 1, n_experts)
        else:
            raise ValueError(f"Unknown load balancing type: {load_balancing_type}.")

        if score_func == 'softmax':
            scores_grad_aux = probs_grad
        elif score_func == 'sigmoid':
            scores_grad_aux = (probs_grad - (probs_grad * probs).sum(dim=-1, keepdim=True)) / org_scores_denom
        else:
            raise ValueError(f"Unknown score function: {score_func}.")

    return scores_grad_aux


def update_router_bias(
    router_bias: Tensor, tokens_per_expert: Tensor, n_experts: int,
    update: str, update_rate: float, router_bias_momentum: Tensor,
    smebu_scaling_factor: float, smebu_momentum: float
):
    if update in ["sign", "sign_ctr"]:
        average_tokens = tokens_per_expert.sum() / n_experts
        bias_update = torch.sign(average_tokens - tokens_per_expert)
        router_bias.add_(bias_update, alpha=update_rate)
        if update == "sign_ctr":
            bias_mean = router_bias.mean()
            router_bias.sub_(bias_mean)
    elif update == "smebu":
        average_tokens = tokens_per_expert.sum() / n_experts
        violation = (average_tokens - tokens_per_expert) / average_tokens
        violation = torch.tanh(violation * smebu_scaling_factor)
        bias_update = (violation - violation.mean()) * update_rate
        torch.lerp(bias_update, router_bias_momentum, smebu_momentum, out=router_bias_momentum)
        router_bias.add_(router_bias_momentum)
    elif update == "qb":
        pass
    else:
        raise ValueError(f"Unknown update method: {update}")


def defer_update_router_bias(
    router_bias: Tensor, tokens_per_expert: Tensor, n_experts: int,
    update: str, update_rate: float, router_bias_momentum: Tensor,
    smebu_scaling_factor: float, smebu_momentum: float
):
    tpe_copy = tokens_per_expert.detach().clone()

    def _sync_and_update_router_bias(
            tpe: torch.Tensor = tpe_copy,
            bias: torch.Tensor = router_bias,
            num_exp: int = n_experts,
            update: str = update,
            rate: float = update_rate,
            bias_m: torch.Tensor = router_bias_momentum,
            smebu_f: float = smebu_scaling_factor,
            smebu_m: float = smebu_momentum
    ) -> None:
        with torch.no_grad():
            group = get_hybrid_shard_data_parallel_group()
            tpe, _ = all_reduce(
                tpe, get_hybrid_shard_data_parallel_world_size(), group, async_op=False
            )
            update_router_bias(bias, tpe, num_exp, update, rate, bias_m, smebu_f, smebu_m)

    torch.autograd.Variable._execution_engine.queue_callback(_sync_and_update_router_bias)
