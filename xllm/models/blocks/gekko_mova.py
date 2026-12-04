from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    MOVGatedDeltaAttention,
    NormalizedMoE,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.models.blocks.gekko_ffn import (
    gda_num_parameters,
    gda_non_matmul_flops_per_token,
)


class GekkoMoVABlock(nn.Module):
    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.residual_func = cfg.residual_func
        self.residual_heads = cfg.residual_heads
        self.fused_block = cfg.fused_block
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps

        self.gda = MOVGatedDeltaAttention(
            num_values=cfg.num_values,
            num_activated_values=cfg.num_activated_values,
            value_backend=cfg.mova_backend,
            permutation_backend=cfg.moe_permutation_backend,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            layer_id=layer_id,
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            v_head_dim=cfg.v_head_dim,
            rope_head_dim=cfg.rope_head_dim,
            chunk_size=cfg.chunk_size,
            attn_act_func=cfg.attn_act_func,
            attn_gate_func=cfg.attn_gate_func,
            awm_forget_gate=cfg.apply_awm_gate,
            awm_orthogonal_update=cfg.awm_orthogonal_update,
            causal_conv_width=cfg.causal_conv_width,
            causal_conv_backend=cfg.causal_conv_backend,
            causal_conv_weight_normalization=cfg.causal_conv_weight_normalization,
            sca_backend=cfg.sca_backend,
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
            residual_func=cfg.residual_func,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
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
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )

    def forward(
        self,
        x: Tensor,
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
                              Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        if self.fused_block and self.training:
            raise NotImplementedError("GekkoMoVABlock does not support fused_block yet.")
        y, aux_loss_mova, cache = self.gda(
            x, freqs_cis, bos_mask, segment_idx, prev_segment_count, attn_stability_control, deterministic, cache,
            moe_router_load_balancing_type,
        )
        out, aux_loss_moe = self.moe(y, moe_router_load_balancing_type)
        aux_loss = None if aux_loss_mova is None else (aux_loss_mova + aux_loss_moe) * 0.5
        return out, aux_loss, cache

    def num_parameters(self):
        model_dim = self.gda.mdim
        expert_inter_dim = self.moe.inter_dim
        n_shared_experts = self.moe.n_shared_experts
        n_experts = self.moe.n_experts
        n_activated_experts = self.moe.topk

        # GDA (attention, convs, timenorm and qk-norms)
        gda_params = gda_num_parameters(self.gda, self.residual_func, self.residual_heads)
        # MoE input norm
        norm_params = model_dim * (1 if self.apply_rmsnorm else 2)
        activated_params = gda_params + norm_params
        total_params = activated_params
        # MoVA
        value_params = model_dim * self.gda.num_kv_heads * self.gda.v_head_dim
        value_bias_params = self.gda.num_kv_heads * self.gda.v_head_dim  # the dense wv bias, which MoVA does not have
        value_router_params = model_dim * self.gda.n_values
        activated_params += value_params * (self.gda.topk - 1) + value_router_params - value_bias_params
        total_params += value_params * (self.gda.n_values - 1) + value_router_params - value_bias_params
        # MoE
        shared_expert_params = model_dim * expert_inter_dim * n_shared_experts * 3
        routed_expert_params = model_dim * expert_inter_dim * n_experts * 3
        activated_expert_params = model_dim * expert_inter_dim * n_activated_experts * 3
        router_params = model_dim * n_experts
        residual_params = num_params_in_residual(self.residual_func, model_dim, self.residual_heads, model_dim)
        activated_params += shared_expert_params + activated_expert_params + router_params + residual_params
        total_params += shared_expert_params + routed_expert_params + router_params + residual_params

        return total_params, activated_params

    def tflops_per_token(self, seq_len: int):
        _, tflops_per_token = self.num_parameters()
        return tflops_per_token + gda_non_matmul_flops_per_token(self.gda)
