from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    MovingAverageGatedMoVAttention,
    NormalizedMoE,
    NormalizedLatentMoE,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.models.blocks.mega_ffn import (
    mega_non_matmul_flops_per_token
)
from xllm.models.blocks.mha_moe import moe_num_params


class GekkoMoVABlock(nn.Module):
    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.residual_func = cfg.residual_func
        self.residual_heads = cfg.residual_heads
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_sca = cfg.recompute_attention
        self.recompute_awk = cfg.recompute_awk
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.apply_causal_conv = cfg.apply_conv_in_sca
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps
        self.norm_affine = cfg.norm_affine
        self.moe_latent_dim = cfg.moe_latent_dim
        self.moe_latent_post_rmsnorm = cfg.moe_latent_post_rmsnorm

        self.mega = MovingAverageGatedMoVAttention(
            layer_id=layer_id,
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            v_head_dim=cfg.v_head_dim,
            rope_head_dim=cfg.rope_head_dim,
            ndim=cfg.cema_ndim,
            chunk_size=cfg.chunk_size,
            num_values=cfg.num_values,
            num_activated_values=cfg.num_activated_values,
            attn_act_func=cfg.attn_act_func,
            attn_gate_func=cfg.attn_gate_func,
            awm_forget_gate=cfg.apply_awm_gate,
            awm_orthogonal_update=cfg.awm_orthogonal_update,
            cema_backend=cfg.cema_backend,
            sca_backend=cfg.sca_backend,
            cema_residual=cfg.cema_residual,
            value_backend=cfg.mova_backend,
            permutation_backend=cfg.moe_permutation_backend,
            apply_causal_conv=cfg.apply_conv_in_sca,
            causal_conv_width=cfg.causal_conv_width,
            causal_conv_backend=cfg.causal_conv_backend,
            causal_conv_weight_normalization=cfg.causal_conv_weight_normalization,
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
            router_type=cfg.mova_value_router_type,
            router_qb_estimator=cfg.moe_router_qb_estimator,
            router_qb_decay=cfg.moe_router_qb_decay,
            router_qb_globalnorm=cfg.moe_router_qb_globalnorm,
            residual_func=cfg.residual_func,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )

        # the routed experts run in the residual stream, or in a latent space of it
        moe_cls, latent_kwargs = NormalizedMoE, {}
        if cfg.moe_latent_alpha is not None:
            moe_cls = NormalizedLatentMoE
            latent_kwargs = dict(latent_dim=cfg.moe_latent_dim, latent_post_rmsnorm=cfg.moe_latent_post_rmsnorm)
        self.moe = moe_cls(
            layer_id=layer_id,
            model_dim=cfg.model_dim,
            expert_inter_dim=cfg.expert_inter_dim,
            num_experts=cfg.effective_num_experts,
            num_activated_experts=cfg.effective_num_activated_experts,
            num_shared_experts=cfg.num_shared_experts,
            expert_backend=cfg.moe_expert_backend,
            permutation_backend=cfg.moe_permutation_backend,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            router_type=cfg.moe_router_type,
            router_qb_estimator=cfg.moe_router_qb_estimator,
            router_qb_decay=cfg.moe_router_qb_decay,
            router_qb_globalnorm=cfg.moe_router_qb_globalnorm,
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
            **latent_kwargs,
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
        Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        if self.fused_block and self.training:
            raise NotImplementedError

        y, aux_loss_mova, cache = self.mega(
            x, freqs_cis, bos_mask, segment_idx, prev_segment_count, attn_stability_control,
            deterministic, cache, moe_router_load_balancing_type
        )

        # MoE
        out, aux_loss_moe = self.moe(y, moe_router_load_balancing_type)
        # the mean over the routers with an auxiliary loss: dynamic QB routers have none
        if aux_loss_mova is None or aux_loss_moe is None:
            aux_loss = aux_loss_moe if aux_loss_mova is None else aux_loss_mova
        else:
            aux_loss = (aux_loss_mova + aux_loss_moe) * 0.5

        return out, aux_loss, cache

    def num_parameters(self):
        model_dim = self.mega.mdim
        cema_ndim = self.mega.cema.ndim
        head_dim = self.mega.head_dim
        v_head_dim = self.mega.v_head_dim
        n_heads = self.mega.num_heads
        n_kv_heads = self.mega.num_kv_heads
        apply_bias_term = self.mega.apply_bias_term
        fgate = self.mega.awm_forget_gate
        apply_causal_conv = self.mega.causal_conv
        conv_width = self.mega.v_conv.kernel_size if apply_causal_conv else 0
        n_values = self.mega.n_values
        n_activated_values = self.mega.topk
        attn_act_func = self.mega.attn_act_func
        expert_inter_dim = self.moe.inter_dim
        n_shared_experts = self.moe.n_shared_experts
        n_experts = self.moe.n_experts
        n_activated_experts = self.moe.topk

        # MEGA
        total_mega_params, activated_mega_params = mega_mova_num_params(
            model_dim, cema_ndim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
            fgate, conv_width, n_values, n_activated_values, apply_bias_term,
            self.residual_func, self.residual_heads
        )

        # MoE
        total_moe_params, activated_moe_params = moe_num_params(
            model_dim, expert_inter_dim, n_experts, n_activated_experts, n_shared_experts,
            self.apply_rmsnorm, self.residual_func, self.residual_heads,
            self.moe_latent_dim, self.moe_latent_post_rmsnorm and self.norm_affine
        )

        activated_params = activated_mega_params + activated_moe_params
        total_params = total_mega_params + total_moe_params

        return total_params, activated_params

    def tflops_per_token(self, seq_len: int):
        chunk_size = self.mega.chunk_size
        model_dim = self.mega.mdim
        head_dim = self.mega.head_dim
        v_head_dim = self.mega.v_head_dim
        n_heads = self.mega.num_heads
        n_kv_heads = self.mega.num_kv_heads
        apply_causal_conv = self.mega.causal_conv
        conv_width = self.mega.v_conv.kernel_size if apply_causal_conv else 0
        attn_act_func = self.mega.attn_act_func

        # TFLoPs
        _, tflops_per_token = self.num_parameters()
        tflops_per_token = tflops_per_token + mega_non_matmul_flops_per_token(
            chunk_size, model_dim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
            conv_width, self.residual_func, self.residual_heads
        )

        return tflops_per_token


def mega_mova_num_params(
    model_dim, cema_ndim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
    fgate, conv_width, n_values, n_activated_values, apply_bias_term, residual_func, residual_heads
):
    # MEGA: wq, wk, wr (the value projection is routed and counted below)
    mega_params = model_dim * (n_heads * (head_dim + v_head_dim) + n_kv_heads * head_dim)
    cema_params = model_dim * cema_ndim * 4 + model_dim
    # AWM forget gate
    if fgate:
        mega_params += (model_dim + 2) * n_kv_heads * head_dim
    # out proj
    mega_params += model_dim * n_heads * v_head_dim
    # bias term
    if apply_bias_term:
        mega_params += n_heads * v_head_dim

    # Value
    routed_value_params = model_dim * n_kv_heads * v_head_dim * n_values
    activated_value_params = model_dim * n_kv_heads * v_head_dim * n_activated_values
    router_params = model_dim * n_values
    # residual
    mega_params += num_params_in_residual(residual_func, model_dim, residual_heads, n_heads * v_head_dim)
    # conv params
    conv_params = conv_width * n_kv_heads * v_head_dim
    # norm params
    norm_params = model_dim * 2 + head_dim * (n_heads + n_kv_heads)

    activated_params = mega_params + cema_params + conv_params + norm_params + activated_value_params + router_params
    total_params = mega_params + cema_params + conv_params + norm_params + routed_value_params + router_params

    return total_params, activated_params
