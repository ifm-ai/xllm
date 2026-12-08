from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    MoVAttention,
    NormalizedMoE,
    NormalizedLatentMoE,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.models.fused_blocks import (
    TransformerMoVABlockFunction,
)
from xllm.models.blocks.mha_ffn import mha_non_matmul_flops_per_token
from xllm.models.blocks.mha_moe import moe_num_params


class TransformerMoVABlock(nn.Module):

    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.residual_func = cfg.residual_func
        self.residual_heads = cfg.residual_heads
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_attention = cfg.recompute_attention
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.recompute_router = cfg.recompute_router
        self.dropout = cfg.dropout
        self.apply_nope = cfg.apply_nope_in_causal_attn
        self.apply_causal_conv = cfg.apply_conv_in_causal_attn
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps
        self.norm_affine = cfg.norm_affine
        self.moe_latent_dim = cfg.moe_latent_dim
        self.moe_latent_post_rmsnorm = cfg.moe_latent_post_rmsnorm

        if self.fused_block:
            assert cfg.causal_attn_backend in ['flash', 'xattn'], f"flash or xattn attention backend is required for fused block."

        self.mova = MoVAttention(
            layer_id=layer_id,
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.rope_head_dim,
            apply_nope=cfg.apply_nope_in_causal_attn,
            attn_act_func=cfg.attn_act_func,
            num_values=cfg.num_values,
            num_activated_values=cfg.num_activated_values,
            qknorm=cfg.qknorm,
            apply_causal_conv=cfg.apply_conv_in_causal_attn,
            causal_conv_width=cfg.causal_conv_width,
            causal_conv_backend=cfg.causal_conv_backend,
            causal_conv_weight_normalization=cfg.causal_conv_weight_normalization,
            norm_num_groups=cfg.layernorm_num_groups,
            norm_affine=cfg.norm_affine,
            layernorm_eps=cfg.layernorm_eps,
            rmsnorm_eps=cfg.rmsnorm_eps,
            stream_eps_scale=cfg.stream_eps_scale,
            memory_efficient_norm=cfg.memory_efficient_norm,
            apply_rmsnorm=cfg.apply_rmsnorm,
            apply_attn_gate=cfg.apply_attn_gate,
            attn_gate_func=cfg.attn_gate_func,
            causal_attn_backend=cfg.causal_attn_backend,
            value_backend=cfg.mova_backend,
            permutation_backend=cfg.moe_permutation_backend,
            dropout=cfg.dropout,
            attention_dropout=cfg.attention_dropout,
            hidden_dropout=cfg.hidden_dropout,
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
        segments: Optional[Any] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        attn_stability_control: int = 0,
        deterministic: bool = True,
        cache: Optional[Tuple[Tuple[Tensor, Tensor, int],
                              Tuple[Tensor, Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        if self.fused_block and self.training:
            fn = TransformerMoVABlockFunction
            # the settings of a router type are shared by the routers of the values and of the experts
            routers = {router.routing_type: router for router in (self.mova.router, self.moe.router)}
            topk_router, qb_router = routers.get('topk'), routers.get('dynamic_qb')
            latent = self.moe_latent_dim is not None
            return fn.apply(
                self.layer_id,
                x,
                None if self.apply_nope else freqs_cis,
                bos_mask,
                segments,
                self.mova.norm.weight,
                self.mova.norm.bias,
                self.mova.wq.weight,
                self.mova.wk.weight,
                self.mova.wv.weight,
                self.mova.wr.weight if self.mova.wr is not None else None,
                self.mova.wo.weight,
                self.mova.query_norm.weight if self.mova.qknorm else None,
                self.mova.key_norm.weight if self.mova.qknorm else None,
                self.mova.local_heads,
                self.mova.local_kv_heads,
                self.mova.head_dim,
                self.mova.rope_head_dim,
                self.apply_nope,
                self.mova.router.weight,
                self.mova.n_values,
                self.mova.topk,
                self.mova.router.routing_type,
                self.mova.router.bias,
                self.mova.value_backend,
                self.mova.attn_act_func,
                self.mova.apply_attn_gate,
                self.mova.attn_gate_fn,
                self.mova.causal_attn_backend,
                self.moe.norm.weight,
                self.moe.norm.bias,
                self.moe.norm.groups_per_partition,
                self.moe.fc1.weight if self.moe.fc1 is not None else None,
                self.moe.fc2.weight if self.moe.fc2 is not None else None,
                self.moe.fc3.weight if self.moe.fc3 is not None else None,
                self.moe.w_down.weight if latent else None,
                self.moe.w_up.weight if latent else None,
                self.moe.latent_norm.weight if self.moe_latent_post_rmsnorm else None,
                self.moe_latent_post_rmsnorm,
                self.moe.router.weight,
                self.moe.n_experts,
                self.moe.n_local_experts,
                self.moe.expert_start_idx,
                self.moe.expert_end_idx,
                self.moe.topk,
                self.moe.permutation_backend,
                self.moe.router.score_func,
                self.moe.router.routing_type,
                self.moe.router.bias,
                topk_router.bias_update_rate if topk_router is not None else None,
                qb_router.estimator if qb_router is not None else None,
                qb_router.decay if qb_router is not None else None,
                qb_router.globalnorm if qb_router is not None else None,
                self.moe.router.scaling_factor,
                moe_router_load_balancing_type,
                self.moe.experts.weight1,
                self.moe.experts.weight2,
                self.moe.experts.weight3,
                self.moe.experts.backend,
                self.dropout,
                self.mova.attention_dropout,
                self.mova.hidden_dropout,
                self.moe.norm.eps,
                self.rmsnorm_eps,
                self.apply_rmsnorm,
                self.residual_func,
                self.residual_heads,
                attn_stability_control,
                deterministic,
                self.recompute_q,
                self.recompute_kv,
                self.recompute_attention,
                self.recompute_fc1_out,
                self.recompute_fc3_out,
                self.recompute_router,
            )

        y, aux_loss_mova, cache = self.mova(
            x, freqs_cis, bos_mask, segments, attn_stability_control, deterministic, cache, moe_router_load_balancing_type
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
        model_dim = self.mova.mdim
        attn_act_func = self.mova.attn_act_func
        head_dim = self.mova.head_dim
        n_heads = self.mova.n_heads
        n_kv_heads = self.mova.n_kv_heads
        apply_attn_gate = self.mova.apply_attn_gate
        qknorm = self.mova.qknorm
        conv_width = self.mova.q_conv.kernel_size if self.apply_causal_conv else 0
        n_values = self.mova.n_values
        n_activated_values = self.mova.topk
        expert_inter_dim = self.moe.inter_dim
        n_shared_experts = self.moe.n_shared_experts
        n_experts = self.moe.n_experts
        n_activated_experts = self.moe.topk

        # MoVA
        total_mova_params, activated_mova_params = mova_num_params(
            model_dim, attn_act_func, head_dim, n_heads, n_kv_heads, conv_width,
            n_values, n_activated_values, apply_attn_gate, qknorm,
            self.apply_rmsnorm, self.residual_func, self.residual_heads
        )

        # MoE
        total_moe_params, activated_moe_params = moe_num_params(
            model_dim, expert_inter_dim, n_experts, n_activated_experts, n_shared_experts,
            self.apply_rmsnorm, self.residual_func, self.residual_heads,
            self.moe_latent_dim, self.moe_latent_post_rmsnorm and self.norm_affine
        )

        activated_params = activated_mova_params + activated_moe_params
        total_params = total_mova_params + total_moe_params

        return total_params, activated_params

    def tflops_per_token(self, seq_len: int):
        model_dim = self.mova.mdim
        attn_act_func = self.mova.attn_act_func
        head_dim = self.mova.head_dim
        n_heads = self.mova.n_heads
        n_kv_heads = self.mova.n_kv_heads
        qknorm = self.mova.qknorm
        conv_width = self.mova.q_conv.kernel_size if self.apply_causal_conv else 0

        _, tflops_per_token = self.num_parameters()
        tflops_per_token = tflops_per_token + mha_non_matmul_flops_per_token(
            seq_len, model_dim, attn_act_func, head_dim, n_heads, n_kv_heads,
            conv_width, qknorm, self.residual_func, self.residual_heads
        )
        return tflops_per_token


def mova_num_params(
    model_dim, attn_act_func, head_dim, n_heads, n_kv_heads, conv_width,
    n_values, n_activated_values, apply_attn_gate, qknorm,
    apply_rmsnorm, residual_func, residual_heads
):
    # Norm
    norm_params = model_dim * (1 if apply_rmsnorm else 2)
    if qknorm:
        norm_params += (n_heads + n_kv_heads) * head_dim
    # conv params
    conv_params = conv_width * (n_heads * head_dim + 2 * n_kv_heads * head_dim)
    activated_params = norm_params + conv_params
    total_params = activated_params
    # MoVA
    mova_qko_params = model_dim * (n_heads * 2 + n_kv_heads) * head_dim
    if apply_attn_gate:
        mova_qko_params += model_dim * n_heads * head_dim

    mova_qko_params += num_params_in_residual(residual_func, model_dim, residual_heads, n_heads * head_dim)
    # Value
    routed_value_params = model_dim * n_kv_heads * head_dim * n_values
    activated_value_params = model_dim * n_kv_heads * head_dim * n_activated_values
    router_params = model_dim * n_values
    activated_params += mova_qko_params + activated_value_params + router_params
    total_params += mova_qko_params + routed_value_params + router_params

    return total_params, activated_params
