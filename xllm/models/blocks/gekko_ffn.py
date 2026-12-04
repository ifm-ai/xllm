from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    GatedDeltaAttention,
    NormalizedFeedForwardNetwork,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.metrics import health
from xllm.models.fused_blocks import GekkoBlockFunction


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
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps

        self.gda = GatedDeltaAttention(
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
                              Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        if self.fused_block and self.training:
            fn = GekkoBlockFunction
            return fn.apply(
                self.layer_id,
                x,
                freqs_cis,
                bos_mask,
                segment_idx,
                prev_segment_count,
                self.gda.timenorm.weight,
                self.gda.timenorm.bias,
                self.gda.timenorm.prior_count,
                self.gda.timenorm.prior_mean,
                self.gda.timenorm.prior_var,
                self.gda.timenorm.groups_per_partition,
                self.gda.timenorm.beta1,
                self.gda.timenorm.beta2,
                self.gda.timenorm_backend,
                self.gda.wq.weight,
                self.gda.wk.weight,
                self.gda.wv.weight,
                self.gda.wv.bias,
                self.gda.wr.weight,
                self.gda.wr.bias,
                self.gda.wo.weight,
                self.gda.q_conv.weight,
                self.gda.k_conv.weight,
                self.gda.v_conv.weight,
                self.gda.causal_conv_backend,
                self.gda.q_conv.normalize_weight,
                self.gda.query_norm.weight,
                self.gda.key_norm.weight,
                self.gda.local_heads,
                self.gda.local_kv_heads,
                self.gda.chunk_size,
                self.gda.head_dim,
                self.gda.v_head_dim,
                self.gda.rope_head_dim,
                self.gda.attn_act_func,
                self.gda.attn_gate_fn,
                self.gda.sca_backend,
                self.gda.awm_orthogonal_update,
                self.nffn.norm.weight,
                self.nffn.norm.bias,
                self.nffn.norm.groups_per_partition,
                self.nffn.fc1.weight,
                self.nffn.fc2.weight,
                self.nffn.fc3.weight if self.nffn.swiglu else None,
                self.gda.dropout,
                self.gda.attention_dropout,
                self.gda.hidden_dropout,
                self.nffn.swiglu,
                self.gda.timenorm.eps,
                self.nffn.norm.eps,
                self.rmsnorm_eps,
                self.apply_rmsnorm,
                self.residual_func,
                self.residual_heads,
                attn_stability_control,
                deterministic,
                self.recompute_q,
                self.recompute_kv,
                self.recompute_sca,
                self.recompute_awk,
                self.recompute_fc1_out,
                self.recompute_fc3_out,
            )

        y, cache = self.gda(
            x, freqs_cis, bos_mask, segment_idx, prev_segment_count, attn_stability_control, deterministic, cache
        )
        health.record_activation(self.layer_id, y, "post_attention")
        out = self.nffn(y)
        return out, None, cache

    def num_parameters(self):
        model_dim = self.gda.mdim
        ffn_hidden_dim = self.nffn.hidden_dim
        swiglu = self.nffn.swiglu
        # GDA (attention, convs, timenorm and qk-norms)
        gda_params = gda_num_parameters(self.gda, self.residual_func, self.residual_heads)
        # FFN input norm
        norm_params = model_dim * (1 if self.apply_rmsnorm else 2)
        # FFN
        ffn_params = model_dim * ffn_hidden_dim * (3 if swiglu else 2)
        ffn_params += num_params_in_residual(self.residual_func, model_dim, self.residual_heads, ffn_hidden_dim)

        activated_params = gda_params + norm_params + ffn_params
        total_params = activated_params
        return total_params, activated_params

    def tflops_per_token(self, seq_len: int):
        _, tflops_per_token = self.num_parameters()
        return tflops_per_token + gda_non_matmul_flops_per_token(self.gda)


def gda_num_parameters(gda: GatedDeltaAttention, residual_func: str, residual_heads: Optional[int]) -> int:
    """Parameters of a GatedDeltaAttention sublayer, including its timenorm and qk-norms.

    Shared by the Gekko blocks; the FFN / MoE sublayer (and its input norm) is counted by each block.
    """
    model_dim = gda.mdim
    head_dim = gda.head_dim
    v_head_dim = gda.v_head_dim
    n_heads = gda.num_heads
    n_kv_heads = gda.num_kv_heads
    apply_bias_term = gda.apply_bias_term
    conv_width = gda.q_conv.kernel_size
    attn_act_func = gda.attn_act_func
    # q, k, v projections
    gda_params = model_dim * (n_heads + n_kv_heads) * (head_dim + v_head_dim)
    # AWM forget gate
    if gda.forget_gate:
        gda_params += (model_dim + 2) * n_kv_heads * head_dim
    # out proj
    gda_params += model_dim * n_heads * v_head_dim
    # bias term
    gda_params += (n_kv_heads + n_heads) * v_head_dim if apply_bias_term else n_kv_heads * v_head_dim
    # residual
    gda_params += num_params_in_residual(residual_func, model_dim, residual_heads, n_heads * v_head_dim)
    # conv params
    conv_params = conv_width * (n_heads * head_dim + n_kv_heads * (head_dim + v_head_dim))
    # norm params: timenorm (weight & bias) + qk-norms
    norm_params = model_dim * 2 + head_dim * (n_heads + n_kv_heads)
    if attn_act_func == 'softdelta':
        gda_params += model_dim * (n_kv_heads * head_dim + n_heads)
        conv_params += conv_width * n_kv_heads * head_dim
        norm_params += n_kv_heads * head_dim
    return gda_params + conv_params + norm_params


def gda_non_matmul_flops_per_token(gda: GatedDeltaAttention) -> float:
    """Per-token FLOPs of a Gekko block beyond its activated weight matmuls: norms, convs, SCA and AWM."""
    chunk_size = gda.chunk_size
    model_dim = gda.mdim
    head_dim = gda.head_dim
    v_head_dim = gda.v_head_dim
    n_heads = gda.num_heads
    n_kv_heads = gda.num_kv_heads
    conv_width = gda.q_conv.kernel_size
    attn_act_func = gda.attn_act_func

    qdim = n_heads * head_dim
    kdim = n_kv_heads * head_dim
    vdim = n_kv_heads * v_head_dim
    hdim = n_heads * v_head_dim
    # norm flops
    flops = model_dim * 8 + hdim * 2 + qdim + kdim
    # conv flops
    flops += conv_width * (qdim + kdim + vdim) * 2
    # SCA flops
    if attn_act_func == 'softmax':
        flops += (qdim + hdim) * chunk_size * 1.5
    elif attn_act_func == 'softdelta':
        flops += (qdim + hdim + kdim) * chunk_size * 1.5
    else:
        raise ValueError(f"Unknown attention activation function: {attn_act_func}")
    # AWM flops
    flops += (kdim * 2 + qdim) * v_head_dim
    # residual
    # TODO
    return flops
