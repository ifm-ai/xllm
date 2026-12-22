from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    GatedChunkMoVAttention,
    NormalizedMoE,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.models.blocks.gca_ffn import (
    gca_non_matmul_flops_per_token
)
from xllm.models.blocks.mha_moe import moe_num_params


class GekkoMoVABlock(nn.Module):
    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.residual_func = cfg.residual_func
        self.residual_stream_width = cfg.residual_stream_width
        self.residual_heads = cfg.residual_heads
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_sca = cfg.recompute_attention
        self.recompute_awk = cfg.recompute_awk
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps

        self.gca = GatedChunkMoVAttention(
            layer_id=layer_id,
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            v_head_dim=cfg.v_head_dim,
            rope_head_dim=cfg.rope_head_dim,
            chunk_size=cfg.chunk_size,
            num_values=cfg.num_values,
            num_activated_values=cfg.num_activated_values,
            attn_act_func=cfg.attn_act_func,
            attn_gate_func=cfg.attn_gate_func,
            awm_forget_gate=cfg.apply_awm_gate,
            awm_orthogonal_update=cfg.awm_orthogonal_update,
            causal_conv_width=cfg.causal_conv_width,
            causal_conv_backend=cfg.causal_conv_backend,
            causal_conv_weight_normalization=cfg.causal_conv_weight_normalization,
            sca_backend=cfg.sca_backend,
            value_backend=cfg.mova_backend,
            permutation_backend=cfg.moe_permutation_backend,
            dropout=cfg.dropout,
            attention_dropout=cfg.attention_dropout,
            hidden_dropout=cfg.hidden_dropout,
            timenorm_num_groups=cfg.timenorm_num_groups,
            timenorm_beta1=cfg.timenorm_beta1,
            timenorm_beta2=cfg.timenorm_beta2,
            timenorm_backend=cfg.timenorm_backend,
            timenorm_eps=cfg.timenorm_eps,
            rmsnorm_eps=cfg.rmsnorm_eps,
            stream_eps_scale=cfg.stream_eps_scale,
            apply_bias_term=cfg.apply_bias_term,
            memory_efficient_norm=cfg.memory_efficient_norm,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            residual_func=cfg.residual_func,
            residual_stream_width=cfg.residual_stream_width,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
            use_mxfp8_attn_proj=cfg.mxfp8_attn_proj_enabled,
            use_mxfp8_mova=cfg.mxfp8_mova_enabled,
            mxfp8_weight_scale=cfg.mxfp8_weight_scale,
            use_mxfp8_weight_cache=cfg.use_mxfp8_weight_cache,
            mxfp8_attn_proj_keep_wo_bf16=cfg.mxfp8_attn_proj_keep_wo_bf16,
            mxfp8_attn_proj_skip_layers=cfg.mxfp8_attn_proj_skip_layers,
        )

        self.moe = NormalizedMoE(
            layer_id=layer_id,
            model_dim=cfg.model_dim,
            expert_inter_dim=cfg.expert_inter_dim,
            num_experts=cfg.num_experts,
            num_activated_experts=cfg.num_activated_experts,
            num_shared_experts=cfg.num_shared_experts,
            expert_backend=cfg.moe_expert_backend,
            permutation_backend=cfg.moe_permutation_backend,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            dropout=cfg.dropout,
            hidden_dropout=cfg.hidden_dropout,
            norm_num_groups=cfg.layernorm_num_groups,
            norm_affine=cfg.norm_affine,
            layernorm_eps=cfg.layernorm_eps,
            rmsnorm_eps=cfg.rmsnorm_eps,
            stream_eps_scale=cfg.stream_eps_scale,
            memory_efficient_norm=cfg.memory_efficient_norm,
            apply_rmsnorm=cfg.apply_rmsnorm,
            residual_func=cfg.residual_func,
            residual_stream_width=cfg.residual_stream_width,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
            use_mxfp8_moe=cfg.mxfp8_moe_enabled,
            use_mxfp8_shared_expert=cfg.mxfp8_shared_expert_enabled,
            mxfp8_weight_scale=cfg.mxfp8_weight_scale,
            use_mxfp8_weight_cache=cfg.use_mxfp8_weight_cache,
        )

    def forward(
        self,
        streams: Tensor,
        freqs_cis: Optional[Tensor],
        bos_mask: Optional[Tensor] = None,
        segment_idx: Optional[Tensor] = None,
        prev_segment_count: Optional[Tensor] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        attn_stability_control: int = 0,
        deterministic: bool = True,
        cache: Optional[Tuple[Tuple[Tensor, Tensor, int],
                              Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
                              Tuple[Tensor, Tensor, Tensor],
                              Tuple[Tensor, Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:

        if self.fused_block and self.training:
            raise NotImplementedError

        streams, aux_loss_mova, cache = self.gca(
            streams, freqs_cis, bos_mask, segment_idx, prev_segment_count, attn_stability_control,
            deterministic, cache, moe_router_load_balancing_type
        )

        # MoE
        streams, aux_loss_moe = self.moe(streams, moe_router_load_balancing_type)
        aux_loss = None if aux_loss_mova is None else (aux_loss_mova + aux_loss_moe) * 0.5

        return streams, aux_loss, cache

    def num_parameters(self):
        model_dim = self.gca.mdim
        head_dim = self.gca.head_dim
        v_head_dim = self.gca.v_head_dim
        n_heads = self.gca.num_heads
        n_kv_heads = self.gca.num_kv_heads
        apply_bias_term = self.gca.apply_bias_term
        conv_width = self.gca.q_conv.kernel_size
        attn_act_func = self.gca.attn_act_func
        n_values = self.gca.n_values
        n_activated_values = self.gca.topk
        fgate = self.gca.awm_forget_gate
        expert_inter_dim = self.moe.inter_dim
        n_shared_experts = self.moe.n_shared_experts
        n_experts = self.moe.n_experts
        n_activated_experts = self.moe.topk

        # GCA
        total_gca_params, activated_gca_params = gca_mova_num_params(
            model_dim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
            conv_width, n_values, n_activated_values, fgate, apply_bias_term,
            self.residual_func, self.residual_stream_width, self.residual_heads
        )

        # MoE
        total_moe_params, activated_moe_params = moe_num_params(
            model_dim, expert_inter_dim, n_experts, n_activated_experts, n_shared_experts,
            self.apply_rmsnorm, self.residual_func, self.residual_stream_width, self.residual_heads
        )

        activated_params = activated_gca_params + activated_moe_params
        total_params = total_gca_params + total_moe_params

        return total_params, activated_params

    def tflops_per_token(self, seq_len: int):
        chunk_size = self.gca.chunk_size
        model_dim = self.gca.mdim
        head_dim = self.gca.head_dim
        v_head_dim = self.gca.v_head_dim
        n_heads = self.gca.num_heads
        n_kv_heads = self.gca.num_kv_heads
        conv_width = self.gca.q_conv.kernel_size
        attn_act_func = self.gca.attn_act_func

        # TFLoPs
        _, tflops_per_token = self.num_parameters()
        tflops_per_token = tflops_per_token + gca_non_matmul_flops_per_token(
            chunk_size, model_dim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads, conv_width
        )

        return tflops_per_token


def gca_mova_num_params(
    model_dim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
    conv_width, n_values, n_activated_values, fgate, apply_bias_term,
    residual_func, residual_stream_width, residual_heads
):
    # GCA
    gca_params = model_dim * (n_heads * (head_dim + v_head_dim) + n_kv_heads * head_dim)
    # AWM forget gate
    if fgate:
        gca_params += (model_dim + 2) * n_kv_heads * head_dim
    # out proj
    gca_params += model_dim * n_heads * v_head_dim
    # bias term
    if apply_bias_term:
        gca_params += n_heads * v_head_dim
    # residual
    gca_params += num_params_in_residual(residual_func, model_dim, residual_stream_width, residual_heads)

    # Value
    routed_value_params = model_dim * n_kv_heads * v_head_dim * n_values
    activated_value_params = model_dim * n_kv_heads * v_head_dim * n_activated_values
    router_params = model_dim * n_values
    # conv params
    conv_params = conv_width * (n_heads * head_dim + n_kv_heads * (head_dim + v_head_dim))
    # norm params
    norm_params = model_dim * 2 + head_dim * (n_heads + n_kv_heads)

    activated_params = gca_params + conv_params + norm_params + activated_value_params + router_params
    total_params = gca_params + conv_params + norm_params + routed_value_params + router_params

    return total_params, activated_params
