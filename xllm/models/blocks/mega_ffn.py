from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    MovingAverageGatedAttention,
    NormalizedFeedForwardNetwork,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.models.blocks.mha_ffn import ffn_num_params


class GekkoBlock(nn.Module):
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
        self.apply_causal_conv = cfg.apply_conv_in_sca,
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps

        self.mega = MovingAverageGatedAttention(
            layer_id=layer_id,
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            v_head_dim=cfg.v_head_dim,
            rope_head_dim=cfg.rope_head_dim,
            ndim=cfg.cema_ndim,
            chunk_size=cfg.chunk_size,
            attn_act_func=cfg.attn_act_func,
            attn_gate_func=cfg.attn_gate_func,
            awm_forget_gate=cfg.apply_awm_gate,
            awm_orthogonal_update=cfg.awm_orthogonal_update,
            cema_backend=cfg.cema_backend,
            cema_residual=cfg.cema_residual,
            sca_backend=cfg.sca_backend,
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
            timenorm_centered_rms=cfg.timenorm_centered_rms,
            timenorm_qkv_surprise_scale=cfg.timenorm_qkv_surprise_scale,
            timenorm_compile=cfg.timenorm_compile,
            rmsnorm_eps=cfg.rmsnorm_eps,
            stream_eps_scale=cfg.stream_eps_scale,
            apply_bias_term=cfg.apply_bias_term,
            memory_efficient_norm=cfg.memory_efficient_norm,
            residual_func=cfg.residual_func,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )

        self.nffn = NormalizedFeedForwardNetwork(
            layer_id=layer_id,
            model_dim=cfg.model_dim,
            ffn_hidden_dim=cfg.ffn_hidden_dim,
            swiglu=cfg.swiglu,
            dropout=cfg.dropout,
            hidden_dropout=cfg.hidden_dropout,
            norm_num_groups=cfg.layernorm_num_groups,
            norm_affine=cfg.norm_affine,
            layernorm_eps=cfg.layernorm_eps,
            rmsnorm_eps=cfg.rmsnorm_eps,
            stream_eps_scale=cfg.stream_eps_scale,
            apply_rmsnorm=cfg.apply_rmsnorm,
            memory_efficient_norm=cfg.memory_efficient_norm,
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
                              Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        if self.fused_block and self.training:
            raise NotImplementedError

        y, cache = self.mega(
            x, freqs_cis, bos_mask, segment_idx, prev_segment_count, attn_stability_control, deterministic, cache
        )
        out = self.nffn(y)
        return out, None, cache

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
        attn_act_func = self.mega.attn_act_func
        ffn_hidden_dim = self.nffn.hidden_dim
        swiglu = self.nffn.swiglu
        # MEGA
        mega_params = mega_num_params(
            model_dim, cema_ndim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
            fgate, conv_width, apply_bias_term, self.residual_func, self.residual_heads
        )
        # FFN
        ffn_params = ffn_num_params(
            model_dim, ffn_hidden_dim, swiglu, self.apply_rmsnorm, self.residual_func, self.residual_heads
        )

        activated_params = mega_params + ffn_params
        return activated_params, activated_params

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


def mega_num_params(
    model_dim, cema_ndim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
    fgate, conv_width, apply_bias_term, residual_func, residual_heads
):
    # MEGA
    mega_params = model_dim * (n_heads + n_kv_heads) * (head_dim + v_head_dim)
    cema_params = model_dim * cema_ndim * 4 + model_dim
    # AWM forget gate
    if fgate:
        mega_params += (model_dim + 2) * n_kv_heads * head_dim
    # out proj
    mega_params += model_dim * n_heads * v_head_dim
    # bias term
    if apply_bias_term:
        mega_params += n_heads * v_head_dim
    # residual
    mega_params += num_params_in_residual(residual_func, model_dim, residual_heads, n_heads * v_head_dim)
    # conv params
    conv_params = conv_width * n_kv_heads * v_head_dim
    # norm params
    norm_params = model_dim * 2 + head_dim * (n_heads + n_kv_heads)

    return mega_params + cema_params + conv_params + norm_params


def mega_non_matmul_flops_per_token(
    chunk_size, model_dim, attn_act_func, head_dim, v_head_dim, n_heads, n_kv_heads,
    conv_width, residual_func, residual_heads
):
    qdim = n_heads * head_dim
    kdim = n_kv_heads * head_dim
    vdim = n_kv_heads * v_head_dim
    hdim = n_heads * v_head_dim
    # norm flops
    norm_flops = model_dim * 8 + hdim * 2 + qdim + kdim
    # conv flops
    conv_flops = conv_width * vdim * 2
    # SCA flops
    if attn_act_func == 'softmax':
        tflops_per_token = (qdim + hdim) * chunk_size * 1.5
    elif attn_act_func == 'softdelta':
        tflops_per_token = (qdim + hdim + kdim) * chunk_size * 1.5
    else:
        raise ValueError(f"Unknown attention activation function: {attn_act_func}")
    # AWM flops
    tflops_per_token += (kdim * 2 + qdim) * v_head_dim
    # residual
    # TODO
    res_flops = 0.0

    tflops_per_token += norm_flops + conv_flops + res_flops
    return tflops_per_token
