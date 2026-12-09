from typing import Optional, Tuple

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from einops import rearrange

from xllm.distributed import (
    get_model_parallel_rank,
    get_model_parallel_world_size,
)
from xllm.modules.model_parallel import (
    RowParallelLinear,
    ColumnParallelLinear,
    scatter_to_model_parallel_region,
)
from xllm.modules.moe import all_to_all_expert_parallel_region
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.residual import build_residual
from xllm.health_metrics import get_active_health_collector
from xllm.utils import get_init_fn
from xllm.optim.muon_spec import register_muon
from .router import build_router
from .expert import Expert


class NormalizedLatentMoE(nn.Module):
    """NormalizedMoE whose routed experts run in a latent space of the residual stream.

    The router and the shared experts read the normalized input. The routed experts read its
    down-projection to latent_dim, and their mixture is projected back up, optionally after an RMSNorm.
    """

    def __init__(
        self,
        layer_id: int,
        model_dim: int,
        latent_dim: int,
        expert_inter_dim: int,
        num_experts: int,
        num_activated_experts: int,
        num_shared_experts: int,
        latent_post_rmsnorm: bool = False,
        expert_backend: str = 'sequential',
        permutation_backend: str = 'torch',
        router_score_func: str = 'sigmoid',
        router_bias: bool = False,
        router_bias_update_rate: Optional[float] = None,
        router_scaling_factor: Optional[float] = None,
        router_type: str = 'topk',
        router_qb_estimator: str = 'average',
        router_qb_decay: float = 0.3,
        router_qb_globalnorm: bool = True,
        dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        norm_num_groups: int = 1,
        norm_affine: bool = True,
        layernorm_eps: float = 1e-5,
        rmsnorm_eps: float = 1e-6,
        stream_eps_scale: float = 1.0,
        memory_efficient_norm: bool = False,
        apply_rmsnorm: bool = False,
        residual_func: str = 'base',
        residual_heads: Optional[int] = None,
        init_mode: str = 'gaussian',
        init_std: Optional[float] = None,
    ):
        super().__init__()
        self.layer_id = layer_id

        assert 0 < latent_dim < model_dim, f"Invalid latent dim: {latent_dim} / {model_dim}"
        self.model_dim = model_dim
        self.latent_dim = latent_dim
        self.inter_dim = expert_inter_dim
        self.n_experts = num_experts
        self.topk = num_activated_experts
        self.n_shared_experts = num_shared_experts
        self.dropout = dropout
        self.hidden_dropout = hidden_dropout
        self.permutation_backend = permutation_backend
        self.init_mode = init_mode
        self.init_std = init_std

        rank = get_model_parallel_rank()
        world_size = get_model_parallel_world_size()
        self.n_local_experts = divide_and_check_no_remainder(num_experts, world_size)
        self.expert_start_idx = rank * self.n_local_experts
        self.expert_end_idx = (rank + 1) * self.n_local_experts

        norm_cls = GroupRMSNorm if apply_rmsnorm else GroupLayerNorm
        norm_eps = (rmsnorm_eps if apply_rmsnorm else layernorm_eps) * stream_eps_scale
        self.norm = norm_cls(
            model_dim,
            num_groups=norm_num_groups,
            elementwise_affine=norm_affine,
            eps=norm_eps,
            memory_efficient=memory_efficient_norm,
            disable_input_reduce=True
        )
        init_fn = get_init_fn(init_mode, dim=model_dim, std=init_std)
        # router
        self.router = build_router(
            router_type,
            model_dim,
            self.n_experts,
            self.topk,
            bias=router_bias,
            bias_update_rate=router_bias_update_rate,
            qb_estimator=router_qb_estimator,
            qb_decay=router_qb_decay,
            qb_globalnorm=router_qb_globalnorm,
            score_func=router_score_func,
            scaling_factor=router_scaling_factor,
            init_method=init_fn
        )
        # latent projections of the routed experts
        self.w_down = RowParallelLinear(
            model_dim,
            latent_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=init_fn
        )

        # the latent space is not the residual stream: its eps is not scaled
        self.latent_norm = GroupRMSNorm(
            latent_dim,
            num_groups=1,
            elementwise_affine=norm_affine,
            eps=rmsnorm_eps,
            memory_efficient=memory_efficient_norm,
            disable_input_reduce=True
        ) if latent_post_rmsnorm else None

        self.w_up = RowParallelLinear(
            latent_dim,
            model_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=get_init_fn(init_mode, dim=latent_dim, std=init_std)
        )

        # routed experts
        self.experts = Expert(
            latent_dim,
            expert_inter_dim,
            num_experts,
            backend=expert_backend,
            hidden_dropout=hidden_dropout,
            init_mode=init_mode,
            init_std=init_std
        )

        # shared experts
        ffn_hidden_dim = self.inter_dim * self.n_shared_experts
        self.fc1 = RowParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=False,
            init_method=init_fn
        ) if ffn_hidden_dim > 0 else None

        self.fc2 = ColumnParallelLinear(
            ffn_hidden_dim,
            model_dim,
            bias=False,
            input_is_parallel=False,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=ffn_hidden_dim, std=init_std),
        ) if ffn_hidden_dim > 0 else None

        self.fc3 = RowParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=False,
            init_method=init_fn
        ) if ffn_hidden_dim > 0 else None

        self.residual = build_residual(
            residual_func, 2 * layer_id + 2, model_dim, num_heads=residual_heads,
            num_features=model_dim, eps=rmsnorm_eps * stream_eps_scale, init_std=init_std
        )

        for fc, tp_dim in ((self.fc1, 1), (self.fc2, 0), (self.fc3, 1)):  # row, column, row parallel
            if fc is not None:
                register_muon(fc, tp_dim=tp_dim)  # Muon, shared experts as whole matrices (xllm/optim/muon.py)
        for proj in (self.w_down, self.w_up):  # row parallel
            register_muon(proj, tp_dim=1)  # Muon, latent projections as whole matrices
        # TODO: register role

    def forward(
        self,
        x: Tensor,
        load_balancing_type: Optional[str] = None
    ) -> Tuple[Tensor, Optional[Tensor]]:
        bsz, slen, _ = x.shape
        # B x L x D/TP
        residual = x
        x = self.norm(x)
        if self.norm.gather_input:
            x = scatter_to_model_parallel_region(x)

        # shared experts
        if self.fc1 is not None:
            # B x L x H*s
            hidden = F.silu(self.fc1(x)) * self.fc3(x)
            # B x L x D/TP
            y1 = self.fc2(memory_efficient_dropout(hidden, self.hidden_dropout, self.training))
        else:
            y1 = None

        rank = get_model_parallel_rank()
        world_size = get_model_parallel_world_size()
        # B x L x K for top-k, or one entry per route for dynamic QB
        routing_scores, routing_indices, tokens_per_expert, aux_loss = self.router(x, load_balancing_type)
        health_collector = get_active_health_collector()
        if health_collector is not None:
            health_collector.record_router_stats(
                "moe", self.layer_id, tokens_per_expert, routing_scores, self.router.bias, aux_loss,
            )
        # B x L x Z/TP
        x = self.w_down(x)
        # B*L x Z/TP
        x = x.view(bsz * slen, -1)
        # the token of every route, grouped by expert
        permute_indices, combine_state = self.router.dispatch(routing_indices)
        # N
        group_sizes = tokens_per_expert[self.expert_start_idx:self.expert_end_idx].tolist()
        input_splits = tokens_per_expert.view(-1, self.n_local_experts).sum(dim=1).tolist()
        curr_bsz = input_splits[rank]
        output_splits = [curr_bsz for _ in range(world_size)]

        # routed experts
        # B*L*K x Z/TP
        permuted_x = torch.index_select(x, 0, permute_indices)
        x = all_to_all_expert_parallel_region(permuted_x, input_splits, output_splits)
        # B' x Z
        if curr_bsz > 0:
            x = rearrange(x, '(w b) d -> b (w d)', w=world_size)
            y2 = self.experts(x, group_sizes)
            y2 = rearrange(y2, 'b (w d) -> (w b) d', w=world_size)
        else:
            y2 = x
        y2 = all_to_all_expert_parallel_region(y2, output_splits, input_splits)
        # permute y2
        y2 = self.router.combine(y2, routing_scores, combine_state, bsz, slen, self.permutation_backend)
        if self.latent_norm is not None:
            y2 = self.latent_norm(y2)
            if self.latent_norm.gather_input:
                y2 = scatter_to_model_parallel_region(y2)
        # B x L x D/TP
        y2 = self.w_up(y2)

        # combine shared expert
        y = y1 + y2 if y1 is not None else y2
        y = memory_efficient_dropout(y, self.dropout, self.training)
        # residual
        out = self.residual(y, residual, c=y)
        return out, aux_loss

    def extra_repr(self) -> str:
        return 'mdim={}, ldim={}, edim={}, experts={} ({}, {}), init={} ({})'.format(
            self.model_dim, self.latent_dim, self.inter_dim, self.n_experts, self.topk,
            self.n_shared_experts, self.init_mode, self.init_std
        )
