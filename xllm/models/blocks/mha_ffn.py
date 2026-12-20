from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    MultiheadAttention,
    NormalizedFeedForwardNetwork,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf

from xllm.models.fused_blocks import TransformerBlockFunction
from xllm.models.fused_blocks.residual import build_fused_residual


class TransformerBlock(nn.Module):

    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.residual_func = cfg.residual_func
        self.residual_stream_width = cfg.residual_stream_width
        self.residual_heads = cfg.residual_heads
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_attention = cfg.recompute_attention
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.dropout = cfg.dropout
        self.apply_nope = cfg.apply_nope_in_causal_attn
        self.apply_causal_conv = cfg.apply_conv_in_causal_attn
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps

        if self.fused_block:
            assert cfg.causal_attn_backend in ['flash', 'xattn'], f"flash or xattn attention backend is required for fused block."

        self.attention = MultiheadAttention(
            layer_id=layer_id,
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.rope_head_dim,
            apply_nope=cfg.apply_nope_in_causal_attn,
            attn_act_func=cfg.attn_act_func,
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
            dropout=cfg.dropout,
            attention_dropout=cfg.attention_dropout,
            hidden_dropout=cfg.hidden_dropout,
            residual_func=cfg.residual_func,
            residual_stream_width=cfg.residual_stream_width,
            residual_heads=cfg.residual_heads,
            hc_backend=cfg.hc_backend,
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
            memory_efficient_norm=cfg.memory_efficient_norm,
            apply_rmsnorm=cfg.apply_rmsnorm,
            residual_func=cfg.residual_func,
            residual_stream_width=cfg.residual_stream_width,
            residual_heads=cfg.residual_heads,
            hc_backend=cfg.hc_backend,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )
        if self.fused_block:
            self.attn_res, self.ffn_res = build_fused_residual(cfg, layer_id)

    def forward(
        self,
        streams: Tensor,
        freqs_cis: Optional[Tensor],
        bos_mask: Optional[Tensor] = None,
        segments: Optional[Any] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        attn_stability_control: int = 0,
        deterministic: bool = True,
        cache: Optional[Tuple[Tuple[Tensor, Tensor, int],
                              Tuple[Tensor, Tensor, Tensor]]] = None,
        residual_state=None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        if self.fused_block and self.training:
            fn = TransformerBlockFunction
            return fn.apply(
                self.layer_id,
                streams,
                None if self.apply_nope else freqs_cis,
                bos_mask,
                segments,
                self.attention.norm.weight,
                self.attention.norm.bias,
                self.attention.wq.weight,
                self.attention.wk.weight,
                self.attention.wv.weight,
                self.attention.wr.weight if self.attention.wr is not None else None,
                self.attention.wo.weight,
                self.attention.query_norm.weight if self.attention.qknorm else None,
                self.attention.key_norm.weight if self.attention.qknorm else None,
                self.attention.local_heads,
                self.attention.local_kv_heads,
                self.attention.head_dim,
                self.attention.rope_head_dim,
                self.apply_nope,
                self.attention.attn_act_func,
                self.attention.apply_attn_gate,
                self.attention.attn_gate_fn,
                self.attention.causal_attn_backend,
                self.nffn.norm.weight,
                self.nffn.norm.bias,
                self.nffn.norm.groups_per_partition,
                self.nffn.fc1.weight,
                self.nffn.fc2.weight,
                self.nffn.fc3.weight if self.nffn.swiglu else None,
                self.dropout,
                self.attention.attention_dropout,
                self.attention.hidden_dropout,
                self.nffn.swiglu,
                self.nffn.norm.eps,  # both pre-norms' eps
                self.rmsnorm_eps,
                self.apply_rmsnorm,
                self.attention.norm.gather_input,
                attn_stability_control,
                deterministic,
                self.recompute_q,
                self.recompute_kv,
                self.recompute_attention,
                self.recompute_fc1_out,
                self.recompute_fc3_out,
                self.attn_res,
                self.attention.res_read.weight,
                self.attention.res_read.bias,
                self.attention.res_read.scale,
                self.ffn_res,
                self.nffn.res_read.weight,
                self.nffn.res_read.bias,
                self.nffn.res_read.scale,
                residual_state,
            )

        streams, cache = self.attention(
            streams, freqs_cis, bos_mask, segments, attn_stability_control, deterministic, cache
        )
        # FFN
        streams = self.nffn(streams)

        return streams, None, cache

    def num_parameters(self):
        model_dim = self.attention.mdim
        attn_act_func = self.attention.attn_act_func
        head_dim = self.attention.head_dim
        n_heads = self.attention.n_heads
        n_kv_heads = self.attention.n_kv_heads
        apply_attn_gate = self.attention.apply_attn_gate
        qknorm = self.attention.qknorm
        conv_width = self.attention.q_conv.kernel_size if self.apply_causal_conv else 0
        ffn_hidden_dim = self.nffn.hidden_dim
        swiglu = self.nffn.swiglu

        # MHA
        mha_params = mha_num_params(
            model_dim, attn_act_func, head_dim, n_heads, n_kv_heads, conv_width, apply_attn_gate,
            qknorm, self.apply_rmsnorm, self.residual_func, self.residual_stream_width, self.residual_heads
        )

        # FFN
        ffn_params = ffn_num_params(
            model_dim, ffn_hidden_dim, swiglu, self.apply_rmsnorm,
            self.residual_func, self.residual_stream_width, self.residual_heads
        )

        activated_params = mha_params + ffn_params
        return activated_params, activated_params

    def tflops_per_token(self, seq_len: int):
        model_dim = self.attention.mdim
        attn_act_func = self.attention.attn_act_func
        head_dim = self.attention.head_dim
        n_heads = self.attention.n_heads
        n_kv_heads = self.attention.n_kv_heads
        qknorm = self.attention.qknorm
        conv_width = self.attention.q_conv.kernel_size if self.apply_causal_conv else 0

        _, tflops_per_token = self.num_parameters()
        tflops_per_token = tflops_per_token + mha_non_matmul_flops_per_token(
            seq_len, model_dim, attn_act_func, head_dim, n_heads, n_kv_heads, conv_width, qknorm
        )
        return tflops_per_token


def mha_num_params(
    model_dim, attn_act_func, head_dim, n_heads, n_kv_heads, conv_width, apply_attn_gate,
    qknorm, apply_rmsnorm, residual_func, residual_stream_width, residual_heads
):
    # MHA
    attn_params = model_dim * (n_heads * 2 + n_kv_heads * 2) * head_dim
    if apply_attn_gate:
        attn_params += model_dim * n_heads * head_dim
    attn_params += num_params_in_residual(residual_func, model_dim, residual_stream_width, residual_heads)
    # Norm
    norm_params = model_dim * (1 if apply_rmsnorm else 2)
    if qknorm:
        norm_params += (n_heads + n_kv_heads) * head_dim
    # conv params
    conv_params = conv_width * (n_heads * head_dim + 2 * n_kv_heads * head_dim)

    return attn_params + norm_params + conv_params


def ffn_num_params(
    model_dim, ffn_hidden_dim, swiglu, apply_rmsnorm, residual_func, residual_stream_width, residual_heads
):
    # Norm
    norm_params = model_dim * (1 if apply_rmsnorm else 2)
    # FFN
    ffn_params = model_dim * ffn_hidden_dim * (3 if swiglu else 2)
    ffn_params += num_params_in_residual(residual_func, model_dim, residual_stream_width, residual_heads)

    return ffn_params + norm_params


def mha_non_matmul_flops_per_token(
    seq_len, model_dim, attn_act_func, head_dim, n_heads, n_kv_heads, conv_width, qknorm
):
    qdim = n_heads * head_dim
    kdim = vdim = n_kv_heads * head_dim

    if attn_act_func == 'softmax':
        tflops_per_token = n_heads * head_dim * seq_len
    elif attn_act_func == 'softdelta':
        tflops_per_token = (n_heads + n_kv_heads) * head_dim * seq_len  # qkv - kkv
    else:
        raise ValueError(f"Unknown attention activation function: {attn_act_func}")

    # norm flops
    norm_flops = model_dim * 2 + ((qdim + kdim) if qknorm else 0)
    # conv flops
    conv_flops = conv_width * (qdim + kdim + vdim) * 2

    tflops_per_token += norm_flops + conv_flops
    return tflops_per_token
