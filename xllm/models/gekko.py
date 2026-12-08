from typing import Optional, Tuple, List, Any
import torch
from torch import Tensor
from torch import nn
from torch.utils.checkpoint import checkpoint

from xllm.configuration import ConfStore
from xllm.data.dataset_streamer.tokenizer import Tokenizer
from xllm.modules import (
    GatedDeltaAttention,
    NormalizedFeedForwardNetwork,
    RotaryEmbedding,
    TimestepDecayNorm,
)
from xllm.modules.residual import num_params_in_residual
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.model_parallel import (
    ParallelEmbedding,
    ColumnParallelLinear,
    vocab_parallel_cross_entropy,
)
from xllm.config import ModelConf
from xllm.health_metrics import get_active_health_collector
from xllm.distributed import (
    get_context_parallel_world_size,
    get_context_parallel_rank,
)
from xllm.modules.context_parallel import (
    should_send_to_next,
    should_recv_from_prev,
    send_to_next_context_parallel_region,
    recv_from_prev_context_parallel_region,
    gather_from_context_parallel_region,
)
from xllm.modules.utils import (
    get_bos_mask,
    get_segment_idx_from_bos_mask
)
from xllm.models.xllm import XLLModel
from xllm.models.transformer import Transformer, TransformerBlock, TransformerOutputLayer
from xllm.models.fused_blocks import (
    GekkoBlockFunction,
    GekkoOutputLayerFunction
)
from xllm.utils import get_init_fn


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
        self.timenorm_eps = cfg.timenorm_eps
        self.layernorm_eps = cfg.layernorm_eps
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
            apply_bias_term=cfg.apply_bias_term,
            memory_efficient_norm=cfg.memory_efficient_norm,
            residual_func=cfg.residual_func,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
            qkv_bias=cfg.gekko_qkv_bias,
            num_attn_sink_tokens=cfg.gekko_num_attn_sink_tokens,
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
            apply_rmsnorm=cfg.apply_rmsnorm,
            memory_efficient_norm=cfg.memory_efficient_norm,
            residual_func=cfg.residual_func,
            residual_heads=cfg.residual_heads,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
            ffn_bias=cfg.ffn_bias,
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
                              Tuple[Tensor, Tensor, Tensor],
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
                self.gda.wg.weight if self.gda.attn_act_func == 'softdelta' else None,
                self.gda.wo.weight,
                self.gda.q_conv.weight,
                self.gda.k_conv.weight,
                self.gda.v_conv.weight,
                self.gda.causal_conv_backend,
                self.gda.q_conv.normalize_weight,
                self.gda.query_norm.weight,
                self.gda.local_heads,
                self.gda.local_kv_heads,
                self.gda.chunk_size,
                self.gda.head_dim,
                self.gda.v_head_dim,
                self.gda.rope_head_dim,
                self.gda.attn_gate_fn,
                self.gda.sca_backend,
                self.gda.awm_orthogonal_update,
                None,
                self.nffn.norm.weight,
                self.nffn.norm.bias,
                self.nffn.norm.groups_per_partition,
                self.nffn.fc1.weight,
                self.nffn.fc2.weight,
                self.nffn.fc3.weight if self.nffn.swiglu else None,
                None,
                self.gda.dropout,
                self.gda.attention_dropout,
                self.gda.hidden_dropout,
                self.nffn.swiglu,
                self.timenorm_eps,
                self.layernorm_eps,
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
        out = self.nffn(y)
        return out, None, cache


def gekko_layer_ids(model: nn.Module) -> list[int]:
    """Decoder layers that are GekkoBlocks (not hybrid full-attention), read from the built (possibly FSDP-wrapped) model."""
    return sorted(module.layer_id for module in model.modules() if isinstance(module, GekkoBlock))


class GekkoOutputLayer(nn.Module):
    def __init__(self, cfg: ModelConf):
        super().__init__()

        self.model_dim = cfg.model_dim
        self.output_size = cfg.vocab_size
        self.recompute_logits = cfg.recompute_logits

        self.final_norm = TimestepDecayNorm(
            self.model_dim, cfg.timenorm_num_groups, cfg.timenorm_beta1, cfg.timenorm_beta2,
            eps=cfg.timenorm_eps, backend=cfg.timenorm_backend,
            memory_efficient=cfg.memory_efficient_norm
        )

        init_fn = get_init_fn('gaussian', dim=self.model_dim, std=cfg.init_logits_std)
        self.output = ColumnParallelLinear(self.model_dim, self.output_size, bias=cfg.output_bias,
                                           input_is_parallel=True, gather_output=False, init_method=init_fn)

        self.context_parallel_rank = get_context_parallel_rank()

    def _receive_prev_count(self, x, bos_mask):
        bsz, seq_len, _ = x.size()
        if bos_mask is None:
            prev_count = torch.full((bsz,), seq_len * self.context_parallel_rank, dtype=torch.int64, device=x.device)
        else:
            prev_count = torch.empty(bsz, dtype=torch.int64, device=x.device)
            prev_count = recv_from_prev_context_parallel_region(prev_count)
        return prev_count

    def _receive_prev_tensors(self, x):
        bsz, seq_len, _ = x.size()
        n_groups = self.final_norm.groups_per_partition
        prev_tensor = torch.empty((bsz, n_groups * 2), dtype=x.dtype, device=x.device, requires_grad=self.training)
        prev_tensor = recv_from_prev_context_parallel_region(prev_tensor)
        return prev_tensor

    def _pack_prev_tensors(self, prev_mean, prev_var):
        # B x (G*2)
        prev_tensor = torch.cat([prev_mean, prev_var], dim=-1)
        return prev_tensor

    def _unpack_prev_tensors(self, x, prev_tensor):
        n_groups = self.final_norm.groups_per_partition
        prev_mean, prev_var = torch.split(prev_tensor, [n_groups, n_groups], dim=-1)
        prev_mean = prev_mean
        prev_var = prev_var
        return prev_mean, prev_var

    def forward(
        self,
        x: Tensor,
        y: Optional[Tensor],
        mask: Optional[Tensor] = None,
        bos_mask: Optional[Tensor] = None,
        cache: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
        logit_z_loss_coeff: float = 0.0,
    ):
        bsz, seq_len, _ = x.size()
        if bos_mask is not None:
            bos_mask = bos_mask[:, -seq_len:]

        if self.training:
            assert y is not None
            fn = GekkoOutputLayerFunction
            return fn.apply(
                x,
                y,
                mask,
                bos_mask,
                self.final_norm.weight,
                self.final_norm.bias,
                self.final_norm.prior_count,
                self.final_norm.prior_mean,
                self.final_norm.prior_var,
                self.final_norm.groups_per_partition,
                self.final_norm.beta1,
                self.final_norm.beta2,
                self.final_norm.backend,
                self.output.weight,
                self.final_norm.eps,
                self.recompute_logits,
                self.output.bias,
                logit_z_loss_coeff,
            )

        if cache is not None:
            prev_count, prev_mean, prev_var = cache
        elif should_recv_from_prev():
            prev_count = self._receive_prev_count(x, bos_mask)
            prev_tensor = self._receive_prev_tensors(x)
            prev_mean, prev_var = self._unpack_prev_tensors(x, prev_tensor)
        else:
            prev_count, prev_mean, prev_var = None, None, None

        x, prev_count, prev_mean, prev_var = self.final_norm(x, bos_mask, prev_count, prev_mean, prev_var)

        if cache is not None:
            cache = (prev_count.detach(), prev_mean.detach(), prev_var.detach())
        elif should_send_to_next():
            if bos_mask is not None:
                send_to_next_context_parallel_region(prev_count)
            prev_tensor = self._pack_prev_tensors(prev_mean, prev_var)
            prev_tensor = send_to_next_context_parallel_region(prev_tensor)
            x = x + prev_tensor.to(x).mean() * 0

        logits = self.output(x).float()
        if y is None:
            return logits, cache
        else:
            loss = vocab_parallel_cross_entropy(logits, y)
            if mask is not None:
                loss = loss * mask.to(loss)
            return loss, cache



class Gekko(XLLModel):
    """
    Gekko Architecture in
    """
    def __init__(self, cfg: ModelConf, tokenizer: Tokenizer):
        super().__init__(cfg, tokenizer)

        self.chunk_size = cfg.chunk_size
        self.context_parallel_size = get_context_parallel_world_size()
        self.context_parallel_rank = get_context_parallel_rank()
        self.full_attention_layers = tuple(
            range(0, self.num_layers, cfg.full_attention_interval)
        ) if cfg.full_attention_interval else ()

        if cfg.ddp_backend == 'fsdp1':
            from torch.distributed.fsdp.wrap import wrap
        else:
            assert cfg.ddp_backend == 'fsdp2'
            from xllm.distributed.wrap import wrap

        init_fn = get_init_fn('gaussian', dim=self.model_dim, std=cfg.init_embed_std)
        self.embed = wrap(ParallelEmbedding(
            self.vocab_size, self.model_dim, scale_emb=cfg.scale_emb, gather_output=False, init_method=init_fn
        ))
        self.causal_conv_width = cfg.causal_conv_width
        self.apply_bias_term = cfg.apply_bias_term
        self.qkv_bias = cfg.qkv_bias
        self.ffn_bias = cfg.ffn_bias
        self.output_bias = cfg.output_bias
        self.attn_sink = cfg.attn_sink
        self.num_attn_sink_tokens = cfg.num_attn_sink_tokens
        self.gekko_qkv_bias = cfg.gekko_qkv_bias
        self.gekko_num_attn_sink_tokens = cfg.gekko_num_attn_sink_tokens

        if self.rope_head_dim > 0:
            self.rope = RotaryEmbedding(self.rope_head_dim, cfg.chunk_size * 16, base=cfg.rope_base)
        else:
            self.rope = None

        self.layers = nn.ModuleList()
        for layer_id in range(self.num_layers):
            block_cls = TransformerBlock if layer_id in self.full_attention_layers else GekkoBlock
            layer = block_cls(cfg, layer_id)
            self.layers.append(wrap(layer))

        output_cls = TransformerOutputLayer if self.full_attention_layers else GekkoOutputLayer
        self.output = wrap(output_cls(cfg))

    def forward(
        self,
        tokens: Tensor,
        multi_segments: bool,
        targets: Optional[Tensor] = None,
        token_mask: Optional[Tensor] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        attn_stability_control: int = 0,
        deterministic: bool = True,
        cache: Optional[Tuple[List[Tuple[Tuple[Tensor, Tensor, int],
                                         Tuple[Tensor, Tensor, Tensor, Tensor],
                                         Tuple[Tensor, Tensor, Tensor],
                                         Tuple[Tensor, Tensor, Tensor]]],
                              Tuple[Tensor, Tensor, Tensor],
                              Tuple[Tensor, Tensor, Tensor]]] = None,
        logit_z_loss_coeff: float = 0.0,
    ):

        bsz, seq_len = tokens.shape

        if targets is None:
            assert token_mask is None

        if multi_segments:
            bos_mask = get_bos_mask(tokens, self.eos_id, use_eos=True)
            segment_idx = get_segment_idx_from_bos_mask(bos_mask)
            prev_segment_count = None
        else:
            bos_mask = None
            segment_idx = None
            prev_segment_count = None

        full_bos_mask = bos_mask
        full_segments = None
        if self.full_attention_layers and multi_segments:
            if cache is not None:
                raise ValueError('Hybrid full attention does not support packed inference with cache')
            full_segments = Transformer.get_segment_arg(self, full_bos_mask)

        if self.training:
            assert cache is None, "training model does not support kv cache."
            assert seq_len % self.context_parallel_size == 0
            seq_len = seq_len // self.context_parallel_size
            assert seq_len % self.chunk_size == 0
            # split tokens into chunks
            cache_layers, cache_output, cache_segment = None, None, None
            start = self.context_parallel_rank * seq_len
            prev = max(0, start - self.chunk_size)
            end = (self.context_parallel_rank + 1) * seq_len
            if full_bos_mask is not None:
                full_bos_mask = full_bos_mask[:, :end]
            tokens = tokens[:, start:end]
            if bos_mask is not None:
                if self.context_parallel_rank > 0:
                    prev_segment_count = segment_idx[:, max(prev - 1, 0)]
                segment_idx = segment_idx[:, prev:end]
                bos_mask = bos_mask[:, prev:end]
            if targets is not None:
                targets = targets[:, start:end]
                token_mask = token_mask[:, start:end] if token_mask is not None else None
        else:
            assert self.context_parallel_size == 1, "inference mode does not support context parallel."
            if cache is None:
                # Cache-free full-window pass, e.g. packed PPL eval with hybrid full-attention
                # layers (support_multi_segments_with_cache() is False, so inference() passes no cache).
                cache_layers = cache_output = cache_segment = None
                start, end = 0, seq_len
            else:
                cache_layers, cache_output, cache_segment = cache
                if self.full_attention_layers:
                    start = cache_layers[0][-1]
                else:
                    start = 0 if cache_layers[0][0] is None else cache_layers[0][0][-1]
                end = start + seq_len
                if seq_len >= self.chunk_size:
                    assert start % self.chunk_size == 0 and end % self.chunk_size == 0
                elif seq_len > 1:
                    assert start % self.chunk_size == 0

                if bos_mask is not None:
                    prev_bos_mask, prev_segment_idx, prev_segment_count = cache_segment
                    if prev_bos_mask is not None:
                        bos_mask = torch.cat([prev_bos_mask, bos_mask], dim=1)
                        segment_idx = torch.cat([prev_segment_idx, segment_idx + prev_segment_idx[:, -1:]], dim=1)

        # embeddings
        emb = self.embed(tokens)
        x = memory_efficient_dropout(emb, self.dropout, self.training)
        # rope frequencies
        freq_cis = None if self.rope is None else self.rope.get_freqs_cis(start, end, x.device)

        aux_loss_sum = None
        health_collector = get_active_health_collector()
        for i, layer in enumerate(self.layers):
            layer_cache = cache_layers[i] if cache is not None else None
            if i in self.full_attention_layers:
                args = (x, freq_cis, full_bos_mask, full_segments,
                        moe_router_load_balancing_type, attn_stability_control,
                        deterministic, layer_cache)
            else:
                args = (x, freq_cis, bos_mask, segment_idx, prev_segment_count,
                        moe_router_load_balancing_type, attn_stability_control,
                        deterministic, layer_cache)
            if self.layerwise_ckpt:
                x, aux_loss, layer_cache = checkpoint(
                    layer, *args, use_reentrant=False, preserve_rng_state=True
                )
            else:
                x, aux_loss, layer_cache = layer(*args)

            if health_collector is not None:
                health_collector.record_activation(i, x)

            if aux_loss is not None:
                aux_loss_sum = aux_loss if aux_loss_sum is None else aux_loss_sum + aux_loss

            if cache is not None:
                cache_layers[i] = layer_cache

        if self.full_attention_layers:
            logits_or_loss = self.output(x, targets, token_mask, logit_z_loss_coeff=logit_z_loss_coeff)
        else:
            logits_or_loss, cache_output = self.output(
                x, targets, token_mask, bos_mask, cache_output, logit_z_loss_coeff=logit_z_loss_coeff
            )
        if targets is not None and self.context_parallel_size > 1:
            logits_or_loss = gather_from_context_parallel_region(logits_or_loss)

        if cache is not None:
            if bos_mask is not None:
                prev_bos_mask = bos_mask
                prev_segment_idx = segment_idx
                if prev_segment_count is None:
                    prev_segment_count = segment_idx[:, 0]

                if end % self.chunk_size == 0:
                    length = prev_segment_idx.shape[1]
                    prev_segment_count = prev_segment_idx[:, max(length - self.chunk_size - 1, 0)]
                    prev_segment_idx = prev_segment_idx[:, length - self.chunk_size:]
                    prev_bos_mask = prev_bos_mask[:, length - self.chunk_size:]

                cache_segment = (prev_bos_mask, prev_segment_idx, prev_segment_count)
            cache = (cache_layers, cache_output, cache_segment)

        return logits_or_loss, aux_loss_sum, cache

    def support_multi_segments_with_cache(self) -> bool:
        return not self.full_attention_layers

    def num_parameters(self):
        embed_params = self.model_dim * self.vocab_size * 2

        # ---------------- GDA (linear-attention) block ----------------
        gda_params_per_block = self.model_dim * (self.num_heads + self.num_kv_heads) * (self.head_dim + self.v_head_dim)
        # out proj
        gda_params_per_block += self.model_dim * self.num_heads * self.v_head_dim
        if self.apply_bias_term:
            gda_params_per_block += (self.num_kv_heads + self.num_heads) * self.v_head_dim
        else:
            gda_params_per_block += self.num_kv_heads * self.v_head_dim
        if getattr(self, 'gekko_qkv_bias', False):
            nq = 2 if self.attn_act_func == 'softdelta' else 1
            gda_params_per_block += (self.num_heads * nq + self.num_kv_heads) * self.head_dim
        if getattr(self, 'gekko_num_attn_sink_tokens', 0) > 0:
            gda_params_per_block += self.num_heads * self.gekko_num_attn_sink_tokens * (self.head_dim + self.v_head_dim)
        gda_params_per_block += num_params_in_residual(self.residual_func, self.model_dim, self.residual_heads, self.num_heads * self.v_head_dim)
        # conv params
        conv_params_per_block = self.causal_conv_width * (self.num_heads * self.head_dim + self.num_kv_heads * (self.head_dim + self.v_head_dim))
        # norm params
        gda_norm_params_per_block = self.model_dim * (3 if self.apply_rmsnorm else 4) + self.head_dim * self.num_heads
        if self.attn_act_func == 'softdelta':
            gda_params_per_block += self.model_dim * self.num_heads * (self.head_dim + 1)
            conv_params_per_block += self.causal_conv_width * self.num_heads * self.head_dim
            gda_norm_params_per_block += self.head_dim * self.num_heads
        gda_layer_params = gda_params_per_block + conv_params_per_block + gda_norm_params_per_block

        # ---------------- Full (softmax) attention block ----------------
        attn_params_per_block = self.model_dim * (self.num_heads + self.num_kv_heads) * self.head_dim * 2
        if self.attn_act_func == 'softdelta':
            attn_params_per_block += self.model_dim * self.num_heads * (self.head_dim + 1)
        if getattr(self, 'apply_attn_gate', False):
            attn_params_per_block += self.model_dim * self.num_heads * self.head_dim
        if getattr(self, 'qkv_bias', False):
            nq = 2 if self.attn_act_func == 'softdelta' else 1
            attn_params_per_block += (self.num_heads * nq + 2 * self.num_kv_heads) * self.head_dim
        if getattr(self, 'attn_sink', False):
            attn_params_per_block += self.num_heads
        if getattr(self, 'num_attn_sink_tokens', 0) > 0:
            attn_params_per_block += 2 * self.num_heads * self.num_attn_sink_tokens * self.head_dim
        attn_params_per_block += num_params_in_residual(self.residual_func, self.model_dim, self.residual_heads, self.num_heads * self.head_dim)
        attn_norm_params_per_block = self.model_dim * (2 if self.apply_rmsnorm else 4)
        if getattr(self, 'qknorm', False):
            attn_norm_params_per_block += self.head_dim * self.num_heads
        attn_layer_params = attn_params_per_block + attn_norm_params_per_block

        # ---------------- Layer mix ----------------
        full_attn_ids = set(self.full_attention_layers or ())
        assert all(0 <= i < self.num_layers for i in full_attn_ids), \
            f"full_attention_layers {sorted(full_attn_ids)} out of range for num_layers={self.num_layers}"
        num_full_attn_layers = len(full_attn_ids)
        num_gda_layers = self.num_layers - num_full_attn_layers

        # ---------------- FFN ----------------
        ffn_params_per_block = self.model_dim * self.ffn_hidden_dim * (3 if self.swiglu else 2)
        if getattr(self, 'ffn_bias', False):
            ffn_params_per_block += self.model_dim + self.ffn_hidden_dim * (2 if self.swiglu else 1)
        ffn_params_per_block += num_params_in_residual(self.residual_func, self.model_dim, self.residual_heads, self.ffn_hidden_dim)

        activated_params = gda_layer_params * num_gda_layers + attn_layer_params * num_full_attn_layers
        activated_params += ffn_params_per_block * self.num_dense_layers + embed_params
        total_params = activated_params
        if self.num_experts > 0:
            shared_expert_params = self.model_dim * self.expert_inter_dim * self.num_shared_experts * 3
            routed_expert_params = self.model_dim * self.expert_inter_dim * self.num_experts * 3
            activated_expert_params = self.model_dim * self.expert_inter_dim * self.num_activated_experts * 3
            router_params = self.model_dim * self.num_experts
            activated_params += (shared_expert_params + activated_expert_params + router_params) * (self.num_layers - self.num_dense_layers)
            total_params += (shared_expert_params + routed_expert_params + router_params) * (self.num_layers - self.num_dense_layers)
        # final norm
        activated_params += self.model_dim * 2
        total_params += self.model_dim * 2
        if getattr(self, 'output_bias', False):
            activated_params += self.vocab_size
            total_params += self.vocab_size
        return total_params, activated_params, embed_params

    def tflops_per_token(self, seq_len: int):
        expansion_factor = 6
        q_dim = self.num_heads * self.head_dim
        k_dim = self.num_kv_heads * self.head_dim
        v_dim = self.num_kv_heads * self.v_head_dim
        h_dim = self.num_heads * self.v_head_dim
        embed_flops = self.model_dim + self.vocab_size
        logits_flops = self.model_dim * self.vocab_size
        # norm flops
        norm_flops = self.model_dim * (2 if self.apply_rmsnorm else 4) + h_dim * 2
        norm_flops += (q_dim + k_dim) * 2
        timestep_norm_flops = self.model_dim * 8
        # residual flops
        # TODO
        res_flops = 0.0
        conv_flops = self.causal_conv_width * (q_dim + k_dim + v_dim) * 2
        sca_flops = self.model_dim * (q_dim + k_dim + v_dim + h_dim)
        sca_flops += (q_dim + h_dim) * self.chunk_size * 1.5
        awk_flops = (k_dim * 2 + q_dim) * self.v_head_dim
        attn_flops = sca_flops + awk_flops + self.model_dim * h_dim
        ffn_flops = self.model_dim * self.ffn_hidden_dim * (3 if self.swiglu else 2)
        moe_flops = self.model_dim * self.expert_inter_dim * (self.num_activated_experts + self.num_shared_experts) * 3
        moe_flops += self.model_dim * self.num_experts

        total_tflops = embed_flops + logits_flops + timestep_norm_flops
        total_tflops += self.num_layers * (norm_flops + timestep_norm_flops + conv_flops + attn_flops + res_flops)
        total_tflops += self.num_dense_layers * ffn_flops
        total_tflops += (self.num_layers - self.num_dense_layers) * moe_flops
        total_tflops = total_tflops * expansion_factor / 10 ** 12
        if self.full_attention_layers:
            # Replace the per-layer Gekko estimate with the existing full-attention estimate.
            full_attn_flops = self.model_dim * (q_dim + k_dim + v_dim + h_dim)
            full_attn_flops += (q_dim + h_dim) * seq_len
            delta = full_attn_flops - (timestep_norm_flops + conv_flops + attn_flops)
            total_tflops += len(self.full_attention_layers) * delta * expansion_factor / 10 ** 12
        return total_tflops


# register some models configurations
# fmt: off

ConfStore["gekko-0.9B"] = ModelConf(arch='gekko', num_layers=28, model_dim=1536, num_heads=8, num_kv_heads=4,
                                    head_dim=256, v_head_dim=256, rope_head_dim=128, rope_base=500000, chunk_size=4096,
                                    causal_conv_width=4, causal_conv_weight_normalization=True, ffn_hidden_dim=4096, swiglu=True,
                                    layernorm_num_groups=2, timenorm_num_groups=24, timenorm_eps=1e-5, layernorm_eps=1e-5, rmsnorm_eps=1e-6)

ConfStore["gekko-4B"] = ModelConf(arch='gekko', num_layers=36, model_dim=2560, num_heads=32, num_kv_heads=8,
                                  head_dim=128, v_head_dim=128, rope_head_dim=128, rope_base=500000, chunk_size=4096,
                                  causal_conv_width=4, causal_conv_weight_normalization=True, ffn_hidden_dim=9216, swiglu=True,
                                  layernorm_num_groups=2, timenorm_num_groups=40, timenorm_eps=1e-5, layernorm_eps=1e-5, rmsnorm_eps=1e-6)

ConfStore["gekko-7.1B"] = ModelConf(arch='gekko', num_layers=32, model_dim=4096, num_heads=4, num_kv_heads=4, head_dim=256, v_head_dim=2048,
                                    causal_conv_width=4, chunk_size=4096, rope_base=500000, ffn_hidden_dim=8192, swiglu=True,
                                    layernorm_num_groups=4, timenorm_num_groups=64, timenorm_eps=1e-5, layernorm_eps=1e-5, rmsnorm_eps=1e-6)

# fmt: on
