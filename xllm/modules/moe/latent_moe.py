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
)
from xllm.modules.moe import all_to_all_expert_parallel_region
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.residual import build_residual
from xllm.metrics import health
from xllm.utils import get_init_fn
from xllm.optim.muon_spec import register_muon
from xllm.optim.roles import register_role
from .router import build_router
from .expert import Expert
from .permute import fused_permute_y


class NormalizedLatentMoE(nn.Module):
    def __init__(
        self,
        layer_id: int,
        model_dim: int,
        expert_inter_dim: int,
        num_experts: int,
        num_activated_experts: int,
        num_shared_experts: int,
        latent_split: int,
        expert_backend: str = 'sequential',
        permutation_backend: str = 'torch',
        router_type: str = "topk",
        router_score_func: str = 'sigmoid',
        router_bias_update: str = 'sign',
        router_bias_update_rate: Optional[float] = None,
        router_scaling_factor: Optional[float] = None,
        smebu_scaling_factor: Optional[float] = None,
        smebu_momentum: Optional[float] = None,
        router_init_std: Optional[float] = None,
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
        residual_stream_width: int = 1,
        residual_heads: Optional[int] = None,
        init_mode: str = 'gaussian',
        init_std: Optional[float] = None,
    ):
        super().__init__()
        self.layer_id = layer_id

        self.model_dim = model_dim
        self.latent_dim = model_dim // latent_split
        self.inter_dim = expert_inter_dim
        self.n_experts = num_experts * latent_split
        self.topk = num_activated_experts * latent_split
        self.n_shared_experts = num_shared_experts
        self.dropout = dropout
        self.hidden_dropout = hidden_dropout
        self.permutation_backend = permutation_backend
        self.init_mode = init_mode
        self.init_std = init_std

        rank = get_model_parallel_rank()
        world_size = get_model_parallel_world_size()
        assert norm_num_groups % world_size == 0, f"Latent MoE requires grouped normalization: {norm_num_groups}/{world_size}"

        self.n_local_experts = divide_and_check_no_remainder(self.n_experts, world_size)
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
        )

        init_fn = get_init_fn(init_mode, dim=model_dim, std=init_std)
        # router
        self.router = build_router(
            router_type,
            model_dim,
            self.n_experts,
            self.topk,
            score_func=router_score_func,
            scaling_factor=router_scaling_factor,
            bias_update=router_bias_update,
            bias_update_rate=router_bias_update_rate,
            smebu_scaling_factor=smebu_scaling_factor,
            smebu_momentum=smebu_momentum,
            init_std=router_init_std
        )

        # latent projections of the routed experts
        self.w_down = RowParallelLinear(
            model_dim,
            self.latent_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=init_fn
        )

        # routed experts
        self.experts = Expert(
            self.latent_dim,
            expert_inter_dim,
            self.n_experts,
            backend=expert_backend,
            hidden_dropout=hidden_dropout,
            init_mode=init_mode,
            init_std=init_std
        )

        # the latent space is not the residual stream: its eps is not scaled
        self.latent_norm = GroupRMSNorm(
            self.latent_dim,
            num_groups=norm_num_groups,
            elementwise_affine=False,
            eps=rmsnorm_eps,
            memory_efficient=True
        )

        self.w_up = ColumnParallelLinear(
            self.latent_dim,
            model_dim,
            bias=False,
            input_is_parallel=True,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=self.latent_dim, std=init_std)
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

        self.res_read, self.res_write = build_residual(
            residual_func, model_dim, residual_stream_width, residual_heads, rmsnorm_eps * stream_eps_scale
        )

        # Muon (xllm/optim/muon.py): one Newton-Schulz block per expert, named as forward rearranges them
        # (experts are split over the tensor-parallel group along dim 0)
        for fc, tp_dim in ((self.fc1, 1), (self.fc2, 0), (self.fc3, 1)):  # row, column, row parallel
            if fc is not None:
                register_muon(fc, tp_dim=tp_dim)  # Muon, shared experts as whole matrices (xllm/optim/muon.py)

        register_muon(self.w_down, tp_dim=1)
        register_muon(self.w_up, tp_dim=0)

        register_muon(self.experts, "weight1", "(n s) d", fan_out="s", fan_in="d", s=self.inter_dim, tp_dim=0)
        register_muon(self.experts, "weight3", "(n s) d", fan_out="s", fan_in="d", s=self.inter_dim, tp_dim=0)
        register_muon(self.experts, "weight2", "(n s) d", fan_out="s", fan_in="d", s=self.latent_dim, tp_dim=0)  # s = model dim here

        # roles (xllm/optim/roles.py): the matrices are Muon's and carry no role (optim.muon's values)
        register_role(self.norm, "weight", "affine_vector")
        register_role(self.norm, "bias", "bias_vector")
        register_role(self.router, "weight", "router")

    def forward(
        self,
        streams: Tensor,
        load_balancing_type: Optional[str] = None
    ) -> Tuple[Tensor, Optional[Tensor]]:
        # read from residual streams
        x = self.res_read(streams)
        bsz, slen, _ = x.shape

        x = self.norm(x)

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
        # B x L x K
        routing_scores, routing_indices, tokens_per_expert, aux_loss = self.router(x, load_balancing_type)
        health.record_router_stats("moe", self.layer_id, tokens_per_expert, routing_scores, self.router.bias, aux_loss)

        # B x L x Z/TP
        x = self.w_down(x)
        # B*L x Z/TP
        x = x.view(bsz * slen, -1)

        # B*L*K
        routing_indices = routing_indices.flatten()
        # B*L*K
        sorted_indices = torch.argsort(routing_indices, stable=True)
        permute_indices = sorted_indices // self.topk
        # N
        group_sizes = tokens_per_expert[self.expert_start_idx:self.expert_end_idx].tolist()
        input_splits = tokens_per_expert.view(-1, self.n_local_experts).sum(dim=1).tolist()
        curr_bsz = input_splits[rank]
        output_splits = [curr_bsz for _ in range(world_size)]

        # routed experts
        # B*L*K x Z/TP
        permuted_x = torch.index_select(x, 0, permute_indices)
        x = all_to_all_expert_parallel_region(permuted_x, input_splits, output_splits)
        # B' x D
        x = rearrange(x, '(w b) d -> b (w d)', w=world_size)
        y2 = self.experts(x, group_sizes)
        y2 = rearrange(y2, 'b (w d) -> (w b) d', w=world_size)
        y2 = all_to_all_expert_parallel_region(y2, output_splits, input_splits)
        # permute y2
        y2 = fused_permute_y(sorted_indices, y2, routing_scores, bsz, slen, self.topk, self.permutation_backend)

        # B x L x D/TP
        # latent rmsnorm
        y2 = self.w_up(self.latent_norm(y2))

        # combine shared expert
        y = y1 + y2 if y1 is not None else y2
        y = memory_efficient_dropout(y, self.dropout, self.training)

        # write to residual streams
        streams = self.res_write(y, streams)
        return streams, aux_loss

    def extra_repr(self) -> str:
        return 'mdim={} ({}), edim={}, experts={} ({}, {}), init={} ({})'.format(
            self.model_dim, self.latent_dim, self.inter_dim, self.n_experts, self.topk,
            self.n_shared_experts, self.init_mode, self.init_std
        )
