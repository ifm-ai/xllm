from typing import Optional, Tuple, Any
import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from einops import rearrange

from xllm.distributed import (
    get_model_parallel_world_size,
    get_context_parallel_rank,
)
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.health_metrics import get_active_health_collector
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.timestep_decay_norm import TimestepDecayNorm
from xllm.modules.crms_qkv_torch import crms_and_qkv_tanh
from xllm.modules.causal_conv import CausalConv1d
from xllm.modules.sliding_chunk_attention import (
    SlidingChunkSoftmaxAttention,
    SlidingChunkSoftdeltaAttention,
)
from xllm.modules.gates import ForgetGate
from xllm.modules.adaptive_working_memory import AdaptiveWorkingMemory
from xllm.modules.residual import build_residual
from xllm.modules.model_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    gather_copy_model_parallel_region,
)
from xllm.modules.context_parallel import (
    finite_zero_anchor,
    should_send_to_next,
    should_recv_from_prev,
    send_to_next_context_parallel_region,
    recv_from_prev_context_parallel_region,
)
from xllm.modules.fused_ops import (
    memory_efficient_dropout,
)
from xllm.utils import get_init_fn
from xllm.optim.muon_spec import register_muon
from xllm.optim.roles import register_role


class GatedChunkAttention(nn.Module):
    """
        Gated Chunk Attention: gated sliding chunk attention with AWM
    """

    def __init__(
        self,
        layer_id: int,
        mdim: int,
        n_heads: int,
        n_kv_heads: Optional[int],
        head_dim: Optional[int],
        v_head_dim: Optional[int],
        rope_head_dim: Optional[int],
        chunk_size: int,
        attn_act_func: str,
        attn_gate_func: str,
        awm_forget_gate: bool,
        awm_orthogonal_update: bool,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        causal_conv_width: int = 4,
        causal_conv_backend: str = 'triton',
        causal_conv_weight_normalization: bool = True,
        sca_backend: str = 'xattn',
        timenorm_num_groups: Optional[int] = None,
        timenorm_beta1: float = 0.999,
        timenorm_beta2: float = 0.9999,
        timenorm_backend: str = 'lookback',
        timenorm_eps: float = 1e-5,
        timenorm_centered_rms: bool = False,
        timenorm_qkv_surprise_scale: float = 0.0,
        timenorm_compile: bool = True,
        rmsnorm_eps: float = 1e-6,
        stream_eps_scale: float = 1.0,
        apply_bias_term: bool = False,
        memory_efficient_norm: bool = False,
        residual_func: str = 'base',
        residual_heads: Optional[int] = None,
        init_mode: str = 'he',
        init_std: Optional[float] = None,
    ):
        super().__init__()
        self.layer_id = layer_id

        self.mdim = mdim
        self.num_heads = n_heads
        self.num_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = mdim // n_heads if head_dim is None else head_dim
        self.v_head_dim = self.head_dim if v_head_dim is None else v_head_dim
        self.rope_head_dim = self.head_dim if rope_head_dim is None else rope_head_dim
        self.attn_act_func = attn_act_func
        self.apply_bias_term = apply_bias_term

        assert self.num_heads % self.num_kv_heads == 0
        assert 0 <= self.rope_head_dim <= self.head_dim

        kdim = self.head_dim * self.num_kv_heads
        vdim = self.v_head_dim * self.num_kv_heads
        hdim = self.v_head_dim * self.num_heads

        self.init_mode = init_mode
        self.init_std = init_std

        # Divide the weight matrix along the last dimension.
        model_parallel_world_size = get_model_parallel_world_size()
        self.local_heads = divide_and_check_no_remainder(n_heads, model_parallel_world_size)
        self.local_kv_heads = divide_and_check_no_remainder(self.num_kv_heads, model_parallel_world_size)

        self.chunk_size = chunk_size
        self.timenorm_backend = timenorm_backend
        self.timenorm_centered_rms = timenorm_centered_rms
        self.timenorm_qkv_surprise_scale = timenorm_qkv_surprise_scale
        self.timenorm_compile = timenorm_compile
        self.causal_conv_backend = causal_conv_backend
        self.sca_backend = sca_backend
        self.attn_gate_fn = attn_gate_func
        self.awm_forget_gate = awm_forget_gate
        self.awm_orthogonal_update = awm_orthogonal_update
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout

        self.timenorm = TimestepDecayNorm(
            mdim, timenorm_num_groups, timenorm_beta1, timenorm_beta2,
            eps=timenorm_eps * stream_eps_scale, backend=timenorm_backend,
            memory_efficient=memory_efficient_norm
        )

        init_fn = get_init_fn(init_mode, dim=mdim, std=init_std)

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
        self.wv = ColumnParallelLinear(
            mdim,
            vdim,
            bias=True,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        # qkv shortconvs
        self.q_conv = CausalConv1d(
            self.num_heads * self.head_dim,
            causal_conv_width,
            bias=False,
            apply_weight_normalization=causal_conv_weight_normalization,
            activation=None,
            backend=causal_conv_backend,
        )
        self.k_conv = CausalConv1d(
            kdim,
            causal_conv_width,
            bias=False,
            apply_weight_normalization=causal_conv_weight_normalization,
            activation=None,
            backend=causal_conv_backend,
        )
        self.v_conv = CausalConv1d(
            vdim,
            causal_conv_width,
            bias=False,
            apply_weight_normalization=causal_conv_weight_normalization,
            activation='silu',
            backend=causal_conv_backend,
        )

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

        # attention gate projection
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

        # Muon (xllm/optim/muon.py): one Newton-Schulz block per head (each of a kv head's two softdelta
        # keys is its own block; wr holds a head's gate rows and, for softdelta, its forget logit; the AWM
        # forget gate, stored [in, out], one per kv head's head_dim output columns); wo is whole
        register_muon(self.wq, layout="(h d) m", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0)
        register_muon(self.wk, layout="(h d) m", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0)
        register_muon(self.wv, layout="(h d) m", fan_out="d", fan_in="m", d=self.v_head_dim, tp_dim=0)
        register_muon(self.wr, layout="(h d) m", fan_out="d", fan_in="m", d=self.v_head_dim, tp_dim=0)
        if self.forget_gate is not None:
            register_muon(self.forget_gate, layout="m (h d)", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0)
        register_muon(self.wo, tp_dim=1)

        # roles (xllm/optim/roles.py): the matrices are Muon's and carry no role (optim.muon's values)
        register_role(self.timenorm, "weight", "hidden_vector")
        register_role(self.timenorm, "bias", "hidden_vector")
        # register qknorm weights as hidden vectors
        register_role(self.query_norm, "weight", "hidden_vector")
        register_role(self.key_norm, "weight", "hidden_vector")
        # bias in wr
        register_role(self.wr, "bias", "hidden_vector")
        # alphabet in AWM forget gate
        if self.forget_gate is not None:
            register_role(self.forget_gate, "alphabet", "hidden_vector")

    def _receive_prev_count(self, x, bos_mask):
        bsz, seq_len, _ = x.size()
        context_rank = get_context_parallel_rank()
        if bos_mask is None:
            prev_count = torch.full((bsz,), seq_len * context_rank, dtype=torch.int64, device=x.device)
        else:
            prev_count = torch.empty(bsz, dtype=torch.int64, device=x.device)
            prev_count = recv_from_prev_context_parallel_region(prev_count)
        return prev_count

    def _receive_prev_tensors(self, x):
        bsz, seq_len, _ = x.size()
        nk = {"softmax": 1, "softdelta": 2}[self.attn_act_func]
        n_groups = self.timenorm.groups_per_partition
        csize = self.chunk_size
        width = self.q_conv.kernel_size - 1
        cdim = self.local_heads * self.head_dim + self.local_kv_heads * (self.head_dim * nk + self.v_head_dim)
        sdim = self.local_kv_heads * (self.head_dim * 3 + self.v_head_dim)
        adim = self.local_kv_heads * (self.head_dim * self.v_head_dim + self.head_dim + (self.head_dim if self.awm_forget_gate else 0))
        prev_tensor = torch.empty(
            (bsz, n_groups * 2 + width * cdim + csize * sdim + adim),
            dtype=torch.float32, device=x.device, requires_grad=self.training
        )
        prev_tensor = recv_from_prev_context_parallel_region(prev_tensor)
        return prev_tensor

    def _pack_prev_tensors(
        self, prev_mean, prev_var, conv_state_q, conv_state_k, conv_state_v,
        prev_sk, prev_aqk, prev_akk, prev_v, prev_ag, memory, log_norm_term
    ):
        # B x (W-1) x D-> B x (W-1)*D
        conv_q = conv_state_q.flatten(1)
        conv_k = conv_state_k.flatten(1)
        conv_v = conv_state_v.flatten(1)
        k1 = prev_sk.flatten(1)
        k2 = prev_aqk.flatten(1)
        k3 = prev_akk.flatten(1)
        v = prev_v.flatten(1)
        m = memory.flatten(1)
        l = log_norm_term.flatten(1)
        if self.awm_forget_gate:
            g = prev_ag.flatten(1)
            prev_tensor = torch.cat([prev_mean, prev_var, conv_q, conv_k, conv_v, k1, k2, k3, v, g, m, l], dim=-1)
        else:
            assert prev_ag is None
            prev_tensor = torch.cat([prev_mean, prev_var, conv_q, conv_k, conv_v, k1, k2, k3, v, m, l], dim=-1)
        return prev_tensor

    def _unpack_prev_tensors(self, x, prev_tensor):
        bsz = x.size(0)
        nk = {"softmax": 1, "softdelta": 2}[self.attn_act_func]
        n_groups = self.timenorm.groups_per_partition
        csize = self.chunk_size
        width = self.q_conv.kernel_size - 1
        n_heads = self.local_heads
        n_kv_heads = self.local_kv_heads
        kdim = self.head_dim
        vdim = self.v_head_dim
        conv_q_size = width * n_heads * kdim
        conv_k_size = width * n_kv_heads * kdim * nk
        conv_v_size = width * n_kv_heads * vdim
        ksize = csize * n_kv_heads * kdim
        vsize = csize * n_kv_heads * vdim
        agsize = n_kv_heads * kdim if self.awm_forget_gate else 0
        msize = n_kv_heads * kdim * vdim
        lntsize = n_kv_heads * kdim
        prev_mean, prev_var, conv_q, conv_k, conv_v, prev_sk, prev_aqk, prev_akk, prev_v, prev_ag, mem, lnt = torch.split(
            prev_tensor,
            [n_groups, n_groups, conv_q_size, conv_k_size, conv_v_size, ksize, ksize, ksize, vsize, agsize, msize, lntsize],
            dim=-1
        )
        conv_q = conv_q.view(bsz, width, n_heads * kdim).to(x)
        conv_k = conv_k.view(bsz, width, n_kv_heads * kdim * nk).to(x)
        conv_v = conv_v.view(bsz, width, n_kv_heads * vdim).to(x)
        prev_sk = prev_sk.view(bsz, csize, n_kv_heads, kdim).to(x)
        prev_aqk = prev_aqk.view(bsz, n_kv_heads, csize, kdim).to(x)
        prev_akk = prev_akk.view(bsz, n_kv_heads, csize, kdim).to(x)
        prev_v = prev_v.view(bsz, csize, n_kv_heads, vdim).to(x)
        prev_ag = prev_ag.view(bsz, n_kv_heads, kdim) if self.awm_forget_gate else None
        mem = mem.view(bsz, n_kv_heads, kdim, vdim).to(x)
        lnt = lnt.view(bsz, n_kv_heads, kdim)
        return prev_mean, prev_var, conv_q, conv_k, conv_v, prev_sk, prev_aqk, prev_akk, prev_v, prev_ag, mem, lnt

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
    ) -> Tuple[Tensor, Optional[Any]]:
        bsz, seq_len, _ = x.size()
        residual = x

        if cache is not None:
            cache_sca, cache_awk, cache_norm, cache_conv = cache
            prev_count, prev_mean, prev_var = cache_norm
            conv_state_q, conv_state_k, conv_state_v = cache_conv
            prev_sk, prev_v, kv_count = cache_sca
            prev_aqk, prev_akk, prev_ag, memory, log_norm_term = cache_awk
        elif should_recv_from_prev():
            prev_count = self._receive_prev_count(x, bos_mask)
            prev_tensor = self._receive_prev_tensors(x)
            (
                prev_mean, prev_var, conv_state_q, conv_state_k, conv_state_v,
                prev_sk, prev_aqk, prev_akk, prev_v, prev_ag, memory, log_norm_term
            ) = self._unpack_prev_tensors(x, prev_tensor)
            kv_count = None
            cache_sca, cache_awk, cache_norm, cache_conv = None, None, None, None
        else:
            prev_count, prev_mean, prev_var = None, None, None
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            prev_sk, prev_v, kv_count = None, None, None
            prev_aqk, prev_akk, prev_ag, memory, log_norm_term = None, None, None, None, None
            cache_sca, cache_awk, cache_norm, cache_conv = None, None, None, None

        if bos_mask is not None:
            full_length = bos_mask.shape[1]
            curr = full_length - seq_len
            prev = curr if prev_v is None else curr - self.chunk_size
            bos_mask_curr = bos_mask[:, curr:]
            bos_mask = bos_mask[:, prev:]
            segment_idx = segment_idx[:, prev:]
        else:
            bos_mask_curr = None

        # B x L x D/TP
        if self.timenorm_centered_rms:
            tn_count = prev_count if prev_count is not None else self.timenorm.prior_count.expand(bsz).contiguous()
            tn_mean = prev_mean if prev_mean is not None else self.timenorm.prior_mean.expand(bsz, -1).float().contiguous()
            tn_var = prev_var if prev_var is not None else self.timenorm.prior_var.expand(bsz, -1).float().contiguous()
            x, prev_count, prev_mean, prev_var, g_qkv = crms_and_qkv_tanh(
                x,
                bos_mask_curr,
                tn_count,
                tn_mean,
                tn_var,
                self.timenorm.weight + 1.0,
                self.timenorm.bias,
                self.timenorm.groups_per_partition,
                padding_mask=None,
                beta1=self.timenorm.beta1,
                beta2_slow=self.timenorm.beta2,
                c_scale=self.timenorm_qkv_surprise_scale,
                eps=self.timenorm.eps,
                use_compile=self.timenorm_compile,
            )
        else:
            x, prev_count, prev_mean, prev_var = self.timenorm(x, bos_mask_curr, prev_count, prev_mean, prev_var)
            g_qkv = None

        # awm gate
        prev_length = prev_akk.shape[2] if prev_akk is not None else 0
        ag = self.forget_gate(x, prev_length) if self.awm_forget_gate else None

        # B x L x D
        mx = gather_copy_model_parallel_region(x)
        if g_qkv is not None:
            g_qkv_full = gather_copy_model_parallel_region(g_qkv.squeeze(-1)).unsqueeze(-1)
            mx_qkv = (mx.view(bsz, seq_len, self.timenorm.num_groups, -1) * g_qkv_full).view_as(mx)
        else:
            mx_qkv = mx

        output_final_state = cache_conv is not None or should_send_to_next()
        # B x L x Q/TP
        xq, conv_state_q = self.q_conv(
            self.wq(mx_qkv), conv_state_q, bos_mask_curr, output_final_state, deterministic
        )
        # B x L x K/TP
        xk, conv_state_k = self.k_conv(
            self.wk(mx_qkv), conv_state_k, bos_mask_curr, output_final_state, deterministic
        )
        # B x L x V/TP
        v, conv_state_v = self.v_conv(
            self.wv(mx_qkv), conv_state_v, bos_mask_curr, output_final_state, deterministic
        )

        # qk-norm
        sq = self.query_norm(xq)
        sk = self.key_norm(xk)

        r = self.wr(mx)
        if self.attn_gate_fn == "silu":
            r = F.silu(r)
        elif self.attn_gate_fn == "softplus":
            r = F.softplus(r, beta=math.log(2))
        else:
            raise ValueError(f"Unknown attention gate function {self.attn_gate_fn}")

        health_collector = get_active_health_collector()
        if health_collector is not None:
            sca_key_l2 = None
            if health_collector.enable_gekko_stats:
                sca_key_l2 = torch.linalg.vector_norm(
                    sk.detach().unflatten(-1, (self.local_kv_heads, self.head_dim)),
                    dim=-1, dtype=torch.float32,
                )
            health_collector.record_gekko_query_key_stats(
                self.layer_id, xq.unflatten(-1, (self.local_heads, self.head_dim)),
                xk.unflatten(-1, (self.local_kv_heads, self.head_dim)),
                sq.unflatten(-1, (self.local_heads, self.head_dim)),
                sca_key_l2=sca_key_l2,
            )

        prev_sv = prev_v
        prev_av = prev_v.transpose(1, 2) if prev_v is not None else None
        # SCA
        sca, prev_sk, prev_v = self.sliding_chunk_attention(
            sq, sk, v, freqs_cis, prev_sk, prev_sv,
            bos_mask, segment_idx, stability_control, deterministic
        )
        # AWM
        awk, memory, log_norm_term, prev_aqk, prev_akk, _, prev_ag = self.adaptive_working_memory(
            xq, xk, v, ag, memory, log_norm_term, prev_aqk, prev_akk, prev_av, prev_ag, segment_idx, prev_segment_count,
        )

        if health_collector is not None:
            health_collector.record_gekko_branches(self.layer_id, sca, awk, r)

        # B x L x E/TP
        attn = self.attn_norm(sca + awk) * r
        attn = memory_efficient_dropout(attn, self.hidden_dropout, self.training)

        if cache is not None:
            cache_norm = (prev_count.detach(), prev_mean.detach(), prev_var.detach())
            cache_conv = (conv_state_q.detach(), conv_state_k.detach(), conv_state_v.detach())
            prev_sk = prev_sk.detach()
            prev_v = prev_v.detach()
            prev_aqk = prev_aqk.detach()
            prev_akk = prev_akk.detach()
            prev_ag = prev_ag.detach() if prev_ag is not None else prev_ag
            memory = memory.detach() if memory is not None else memory
            log_norm_term = log_norm_term.detach() if log_norm_term is not None else log_norm_term
            kv_count = kv_count + seq_len
            if kv_count % self.chunk_size == 0:
                prev_sk = prev_sk[:, -self.chunk_size:]
                prev_v = prev_v[:, -self.chunk_size:]
                prev_aqk = prev_aqk[:, :, -self.chunk_size:]
                prev_akk = prev_akk[:, :, -self.chunk_size:]
            cache_sca = (prev_sk, prev_v, kv_count)
            cache_awk = (prev_aqk, prev_akk, prev_ag, memory, log_norm_term)
        elif should_send_to_next():
            if bos_mask is not None:
                send_to_next_context_parallel_region(prev_count)
            prev_tensor = self._pack_prev_tensors(
                prev_mean, prev_var, conv_state_q, conv_state_k, conv_state_v,
                prev_sk, prev_aqk, prev_akk, prev_v, prev_ag, memory, log_norm_term
            )
            prev_tensor = send_to_next_context_parallel_region(prev_tensor)
            attn = attn + finite_zero_anchor(prev_tensor, attn)

        # B x L x D/TP
        h = self.wo(attn)
        h = memory_efficient_dropout(h, self.dropout, self.training)
        # residual
        out = self.residual(h, residual, c=attn)

        if cache is not None:
            cache = (cache_sca, cache_awk, cache_norm, cache_conv)

        return out, cache

    def extra_repr(self) -> str:
        return 'dim={}, heads={} ({}), head_dim={} ({}), v_head_dim={}, chunk={}, backends=({}, {}, {}), gate={}, init={} ({})'.format(
            self.mdim, self.num_heads, self.num_kv_heads, self.head_dim, self.rope_head_dim, self.v_head_dim, self.chunk_size,
            self.timenorm_backend, self.causal_conv_backend, self.sca_backend, self.attn_gate_fn, self.init_mode, self.init_std
        )
