from typing import Optional, Tuple, Any
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from xllm.health_metrics import get_active_health_collector
from xllm.utils import get_init_fn
from xllm.modules.model_parallel import GroupRowParallelLinear
from xllm.modules.gated_delta_attention import GatedDeltaAttention
from xllm.optim.muon_spec import register_muon
from xllm.optim.roles import register_role
from .router import TopKRouter
from .permute.permute_ops import fused_permute_y


class MOVGatedDeltaAttention(GatedDeltaAttention):
    """
    Mixture-of-value Gated Delta Attention: GatedDeltaAttention whose value projection is routed, as in
    MOVAttention. A router picks top-k of num_values value projections per token; the value fed to the
    causal conv (and from there to SCA and AWM) is the score-weighted sum of silu(W_v_i x), plus a bias
    shared by all value projections (the dense GDA's wv bias). Everything else is GatedDeltaAttention.
    """
    def __init__(
        self,
        num_values: int,
        num_activated_values: int,
        value_backend: str,
        permutation_backend: str,
        router_score_func: str = 'sigmoid',
        router_bias: bool = False,
        router_bias_update_rate: Optional[float] = None,
        router_scaling_factor: Optional[float] = None,
        **gda_kwargs: Any,
    ):
        super().__init__(**gda_kwargs)
        self.n_values = num_values
        self.topk = num_activated_values
        self.value_backend = value_backend
        self.permutation_backend = permutation_backend

        mdim = self.mdim
        vdim = self.num_kv_heads * self.v_head_dim
        init_fn = get_init_fn(self.init_mode, dim=mdim, std=self.init_std)
        # the routed value projections replace the dense wv (and its Muon spec, which lives on that module)
        del self.wv
        self.router = TopKRouter(
            mdim,
            self.n_values,
            self.topk,
            bias=router_bias,
            bias_update_rate=router_bias_update_rate,
            score_func=router_score_func,
            scaling_factor=router_scaling_factor,
            init_method=init_fn
        )
        self.wv = GroupRowParallelLinear(
            mdim,
            vdim,
            self.n_values,
            backend=self.value_backend,
            input_is_parallel=True,
            parallel_output=True,
            init_method=init_fn
        )
        # B x L x V/TP, like the dense wv's bias (zero init)
        self.v_bias = Parameter(torch.zeros(self.local_kv_heads * self.v_head_dim))

        # Muon: one Newton-Schulz block per value projection and kv head, as in MOVAttention; router stays with AdamW
        register_muon(self.wv, layout="(n h d) m", fan_out="d", fan_in="m",
                      h=self.num_kv_heads, d=self.v_head_dim, tp_dim=1)
        # roles (xllm/optim/roles.py): the value bias is the dense wv's bias, a hidden vector as in GatedDeltaAttention
        register_role(self, "v_bias", "hidden_vector")

    def _project_value(
        self, x: Tensor, mx: Tensor, load_balancing_type: Optional[str]
    ) -> Tuple[Tensor, Optional[Tensor]]:
        bsz, slen, _ = x.shape
        # B x L x K
        routing_scores, routing_indices, tokens_per_expert, aux_loss = self.router(x, load_balancing_type)
        health_collector = get_active_health_collector()
        if health_collector is not None:
            health_collector.record_router_stats(
                "mova", self.layer_id, tokens_per_expert, routing_scores, self.router.bias, aux_loss,
            )
        # B*L*K
        sorted_indices = torch.argsort(routing_indices.flatten(), stable=True)
        permute_indices = sorted_indices // self.topk
        # N
        group_sizes = tokens_per_expert.tolist()
        # B*L*K x D/TP
        permuted_x = torch.index_select(x.reshape(bsz * slen, -1), 0, permute_indices)
        # B*L*K x V/TP
        xv = F.silu(self.wv(permuted_x, group_sizes))
        # B x L x V/TP: score-weighted sum over each token's top-k value projections
        xv = fused_permute_y(sorted_indices, xv, routing_scores, bsz, slen, self.topk, self.permutation_backend)
        xv = xv + self.v_bias.to(xv)
        return xv, aux_loss

    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor],
        bos_mask: Optional[Tensor] = None,
        segment_idx: Optional[Tensor] = None,
        prev_segment_count: Optional[Tensor] = None,
        stability_control: int = 0,
        deterministic: bool = True,
        cache: Optional[Tuple[Tuple[Tensor, Tensor, int],
                              Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
                              Tuple[Tensor, Tensor, Tensor],
                              Tuple[Tensor, Tensor, Tensor]]] = None,
        load_balancing_type: Optional[str] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        return self._forward(
            x, freqs_cis, bos_mask, segment_idx, prev_segment_count, stability_control, deterministic, cache,
            load_balancing_type,
        )

    def extra_repr(self) -> str:
        return super().extra_repr() + ', values={} ({}), backends=({}, {})'.format(
            self.n_values, self.topk, self.value_backend, self.permutation_backend
        )
