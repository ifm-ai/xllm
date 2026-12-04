from typing import Optional, Tuple, Any
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from einops import rearrange

from xllm.health_metrics import get_active_health_collector
from xllm.utils import get_init_fn
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.distributed import (
    get_model_parallel_world_size,
)
from xllm.modules.model_parallel import (
    RowParallelLinear,
    ColumnParallelLinear,
    GroupRowParallelLinear,
    scatter_to_model_parallel_region,
    gather_copy_model_parallel_region
)
from xllm.modules.context_parallel import (
    should_send_to_next,
    should_recv_from_prev,
    send_to_next_context_parallel_region,
)
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.timestep_decay_norm import TimestepDecayNorm
from xllm.modules.complex_exponential_moving_average import MultiHeadComplexEMA
from xllm.modules.causal_conv import CausalConv1d
from xllm.modules.sliding_chunk_attention import (
    SlidingChunkSoftmaxAttention,
    SlidingChunkSoftdeltaAttention,
)
from xllm.modules.adaptive_working_memory import AdaptiveWorkingMemory
from xllm.modules.gates import ForgetGate
from xllm.modules.residual import build_residual
from xllm.modules.moving_average_gated_attention import MovingAverageGatedAttention
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.optim.muon_spec import register_muon
from .router import TopKRouter
from .permute.permute_ops import fused_permute_y


class MovingAverageGatedMoVAttention(MovingAverageGatedAttention):
    """
    Moving Average Mixture-of-value Attention: Mega whose value projection is routed,
    as in MoVAttention. A router picks top-k of num_values value projections per token;
    """

    def __init__(
        self,
        layer_id: int,
        mdim: int,
        n_heads: int,
        n_kv_heads: Optional[int],
        head_dim: int,
        v_head_dim: int,
        rope_head_dim: Optional[int],
        ndim: int,
        chunk_size: int,
        num_values: int,
        num_activated_values: int,
        attn_act_func: str,
        attn_gate_func: str,
        awm_forget_gate: bool,
        awm_orthogonal_update: bool,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        cema_backend: str = 'cub',
        apply_causal_conv: bool = False,
        causal_conv_width: int = 4,
        causal_conv_backend: str = 'triton',
        causal_conv_weight_normalization: bool = True,
        sca_backend: str = 'xattn',
        value_backend: str = 'torch',
        permutation_backend: str = 'triton',
        timenorm_num_groups: Optional[int] = None,
        timenorm_beta1: float = 0.999,
        timenorm_beta2: float = 0.9999,
        timenorm_backend: str = 'lookback',
        timenorm_eps: float = 1e-5,
        rmsnorm_eps: float = 1e-6,
        stream_eps_scale: float = 1.0,
        apply_bias_term: bool = False,
        memory_efficient_norm: bool = False,
        router_score_func: str = 'sigmoid',
        router_bias: bool = False,
        router_bias_update_rate: Optional[float] = None,
        router_scaling_factor: Optional[float] = None,
        residual_func: str = 'base',
        residual_heads: Optional[int] = None,
        init_mode: str = 'he',
        init_std: Optional[float] = None,
    ):
        super(MovingAverageGatedAttention, self).__init__()
        self.layer_id = layer_id

        self.mdim = mdim
        self.ndim = ndim
        self.num_heads = n_heads
        self.num_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = mdim // n_heads if head_dim is None else head_dim
        self.v_head_dim = self.head_dim if v_head_dim is None else v_head_dim
        self.rope_head_dim = self.head_dim if rope_head_dim is None else rope_head_dim
        self.attn_act_func = attn_act_func
        self.apply_bias_term = apply_bias_term
        self.causal_conv = apply_causal_conv
        self.n_values = num_values
        self.topk = num_activated_values

        assert self.num_heads % self.num_kv_heads == 0
        assert 0 <= self.rope_head_dim <= self.head_dim

        # Divide the weight matrix along the last dimension.
        model_parallel_world_size = get_model_parallel_world_size()
        self.local_mdim = divide_and_check_no_remainder(mdim, model_parallel_world_size)
        self.local_heads = divide_and_check_no_remainder(n_heads, model_parallel_world_size)
        self.local_kv_heads = divide_and_check_no_remainder(self.num_kv_heads, model_parallel_world_size)

        self.chunk_size = chunk_size
        self.timenorm_backend = timenorm_backend
        self.cema_backend = cema_backend
        self.causal_conv_backend = causal_conv_backend
        self.sca_backend = sca_backend
        self.attn_gate_fn = attn_gate_func
        self.awm_forget_gate = awm_forget_gate
        self.awm_orthogonal_update = awm_orthogonal_update
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout

        self.value_backend = value_backend
        self.permutation_backend = permutation_backend
        self.init_mode = init_mode
        self.init_std = init_std

        kdim = self.head_dim * self.num_kv_heads
        vdim = self.v_head_dim * self.num_kv_heads
        hdim = self.v_head_dim * self.num_heads

        self.timenorm = TimestepDecayNorm(
            mdim, timenorm_num_groups, timenorm_beta1, timenorm_beta2,
            eps=timenorm_eps * stream_eps_scale, backend=timenorm_backend,
            memory_efficient=memory_efficient_norm
        )

        self.cema = MultiHeadComplexEMA(mdim, ndim, cema_backend)
        self.cema_norm = GroupRMSNorm(
            mdim,
            num_groups=self.num_kv_heads,
            elementwise_affine=False,
            eps=rmsnorm_eps,
            memory_efficient=True,
        )

        init_fn = get_init_fn(init_mode, dim=mdim, std=init_std)
        # router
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

        # query project
        self.wq = ColumnParallelLinear(
            mdim,
            self.num_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )
        # key & value projections
        self.wk = ColumnParallelLinear(
            mdim,
            kdim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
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
        # v shortconv
        self.v_conv = CausalConv1d(
            vdim,
            causal_conv_width,
            bias=False,
            apply_weight_normalization=causal_conv_weight_normalization,
            activation=None,
            backend=causal_conv_backend,
        ) if apply_causal_conv else None

        # qk-norm
        self.query_norm = GroupRMSNorm(
            self.num_heads * self.head_dim,
            num_groups=self.num_heads,
            elementwise_affine=True,
            eps=rmsnorm_eps,
            memory_efficient=False,
        )
        self.key_norm = GroupRMSNorm(
            kdim,
            num_groups=self.num_kv_heads,
            elementwise_affine=True,
            eps=rmsnorm_eps,
            memory_efficient=False,
        )

        self.wr = ColumnParallelLinear(
            mdim,
            hdim,
            bias=apply_bias_term,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        if self.attn_act_func == "softmax":
            sca_cls = SlidingChunkSoftmaxAttention
        elif self.attn_act_func == "softdelta":
            sca_cls = SlidingChunkSoftdeltaAttention
        else:
            raise ValueError(f"Unknown attention activation function: {self.attn_act_func}")

        self.sliding_chunk_attention = sca_cls(
            self.layer_id,
            self.local_heads,
            self.local_kv_heads,
            self.head_dim,
            self.v_head_dim,
            self.rope_head_dim,
            self.chunk_size,
            None,
            self.attention_dropout,
            sca_backend
        )
        self.adaptive_working_memory = AdaptiveWorkingMemory(
            self.layer_id,
            self.local_heads,
            self.local_kv_heads,
            self.head_dim,
            self.v_head_dim,
            self.chunk_size,
            awm_forget_gate,
            awm_orthogonal_update,
            rmsnorm_eps,
        )
        self.forget_gate = ForgetGate(
            self.layer_id,
            mdim,
            kdim,
            self.chunk_size,
            init_std
        ) if awm_forget_gate else None

        self.attn_norm = GroupRMSNorm(
            hdim,
            num_groups=self.num_heads,
            elementwise_affine=False,
            eps=rmsnorm_eps,
            memory_efficient=True,
        )

        # output projection
        self.wo = RowParallelLinear(
            hdim,
            mdim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=get_init_fn(init_mode, dim=hdim, std=init_std)
        )

        self.residual = build_residual(
            residual_func, 2 * layer_id + 1, mdim, num_heads=residual_heads,
            num_features=hdim, eps=rmsnorm_eps * stream_eps_scale, init_std=init_std
        )

        register_muon(self.wq, layout="(h d) m", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0)
        register_muon(self.wk, layout="(h d) m", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0)
        register_muon(
            self.wv, layout="(n h d) m", fan_out="d", fan_in="m", h=self.n_kv_heads, d=self.head_dim, tp_dim=1
        )
        register_muon(self.wr, layout="(h d) m", fan_out="d", fan_in="m", d=self.v_head_dim, tp_dim=0)
        if self.forget_gate is not None:
            register_muon(self.forget_gate, layout="m (h d)", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0)
        register_muon(self.wo, tp_dim=1)
        # TODO: register role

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
                              Tensor, Tensor]] = None,
        load_balancing_type: Optional[str] = None
    ) -> Tuple[Tensor, Optional[Any]]:
        bsz, seq_len, _ = x.size()
        residual = x