from typing import Callable, List, Optional, Tuple
import torch
from torch import Tensor
from torch import nn

from xllm.modules import (
    GroupLayerNorm,
    GroupRMSNorm,
    TimestepDecayNorm,
)
from xllm.modules.model_parallel import (
    ColumnParallelLinear,
    vocab_parallel_cross_entropy,
    gather_copy_model_parallel_region,
)
from xllm.modules.context_parallel import (
    finite_zero_anchor,
    should_send_to_next,
    should_recv_from_prev,
    send_to_next_context_parallel_region,
    recv_from_prev_context_parallel_region,
)
from xllm.config import ModelConf
from xllm.metrics import health
from xllm.distributed import get_context_parallel_rank
from xllm.models.fused_blocks import (
    TransformerOutputLayerFunction,
    GekkoOutputLayerFunction
)
from xllm.utils import get_init_fn
from xllm.optim.roles import register_role


class TransformerOutputLayer(nn.Module):
    def __init__(self, cfg: ModelConf):
        super().__init__()

        self.model_dim = cfg.model_dim
        self.output_size = cfg.vocab_size
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.recompute_logits = cfg.recompute_logits

        norm_cls = GroupRMSNorm if cfg.apply_rmsnorm else GroupLayerNorm
        norm_eps = (cfg.rmsnorm_eps if self.apply_rmsnorm else cfg.layernorm_eps) * cfg.stream_eps_scale
        self.final_norm = norm_cls(
            cfg.model_dim,
            num_groups=cfg.layernorm_num_groups,
            elementwise_affine=cfg.norm_affine,
            eps=norm_eps,
            memory_efficient=cfg.memory_efficient_norm
        )

        init_fn = get_init_fn('gaussian', dim=self.model_dim, std=cfg.init_logits_std)
        self.output = ColumnParallelLinear(
            self.model_dim,
            self.output_size,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )
        # roles (xllm/optim/roles.py)
        register_role(self.final_norm, "weight", "final_norm")
        register_role(self.final_norm, "bias", "final_norm")
        register_role(self.output, "weight", "readout")
        # multi-token prediction (xllm/modules/mtp.py): a final norm per module, next to the shared output weight so
        # that they are gathered with this layer; empty without it
        self.mtp_norms = nn.ModuleList(
            norm_cls(
                cfg.model_dim,
                num_groups=cfg.layernorm_num_groups,
                elementwise_affine=cfg.norm_affine,
                eps=norm_eps,
                memory_efficient=cfg.memory_efficient_norm
            ) for _ in range(cfg.mtp_depth)
        )
        for mtp_norm in self.mtp_norms:
            register_role(mtp_norm, "weight", "final_norm")
            register_role(mtp_norm, "bias", "final_norm")

    def _loss(self, norm: nn.Module, x: Tensor, y: Tensor, mask: Optional[Tensor]) -> Tensor:
        return TransformerOutputLayerFunction.apply(
            x,
            y,
            mask,
            norm.weight,
            norm.bias,
            norm.groups_per_partition,
            self.output.weight,
            norm.eps,
            self.apply_rmsnorm,
            norm.gather_input,
            self.recompute_logits,
        )

    def mtp_loss(self, k: int, x: Tensor, y: Tensor, mask: Tensor) -> Tensor:
        """The token losses of multi-token prediction module k, with its final norm: one more call of the fused
        loss, so that each loss gets its own (uniform) gradient scale in backward."""
        return self._loss(self.mtp_norms[k - 1], x, y, mask)

    def forward(
        self,
        x: Tensor,
        y: Optional[Tensor],
        mask: Optional[Tensor] = None,
        mtp: Optional[Callable[[nn.Module], List[Tensor]]] = None,
    ):
        """mtp: in training only, runs the multi-token prediction modules inside this forward, where the norms are
        gathered, and returns their token losses; then the token losses are returned as (main, mtp(self))."""
        if self.training:
            assert y is not None
            loss = self._loss(self.final_norm, x, y, mask)
            if mtp is None:
                return loss
            return loss, mtp(self)

        x = self.final_norm(x)
        if not self.final_norm.gather_input:
            x = gather_copy_model_parallel_region(x)
        logits = self.output(x).float()
        health.record_logits(logits, y, mask)
        if y is None:
            return logits
        else:
            loss = vocab_parallel_cross_entropy(logits, y)
            if mask is not None:
                loss = loss * mask.to(loss)
            return loss

    def num_parameters(self):
        embed_params = self.model_dim * self.output_size * 2
        # final norm
        norm_params = self.model_dim * (1 if self.apply_rmsnorm else 2)

        total_params = embed_params + norm_params
        return total_params, embed_params

    def tflops_per_token(self, seq_len: int):
        embed_flops = self.model_dim + self.output_size
        logits_flops = self.model_dim * self.output_size
        norm_flops = self.model_dim * (2 if self.apply_rmsnorm else 4)

        return embed_flops + logits_flops + norm_flops


class GekkoOutputLayer(nn.Module):
    def __init__(self, cfg: ModelConf):
        super().__init__()

        self.model_dim = cfg.model_dim
        self.output_size = cfg.vocab_size
        self.recompute_logits = cfg.recompute_logits

        self.final_norm = TimestepDecayNorm(
            self.model_dim, cfg.timenorm_num_groups, cfg.timenorm_beta1, cfg.timenorm_beta2,
            eps=cfg.timenorm_eps * cfg.stream_eps_scale, backend=cfg.timenorm_backend,
            memory_efficient=cfg.memory_efficient_norm, surprise_gain_control=cfg.timenorm_sgc
        )

        init_fn = get_init_fn('gaussian', dim=self.model_dim, std=cfg.init_logits_std)
        self.output = ColumnParallelLinear(self.model_dim, self.output_size, bias=False,
                                           input_is_parallel=True, gather_output=False, init_method=init_fn)
        # roles (xllm/optim/roles.py)
        register_role(self.final_norm, "weight", "final_norm")
        register_role(self.final_norm, "bias", "final_norm")
        register_role(self.output, "weight", "readout")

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
        prev_tensor = torch.empty((bsz, n_groups * 2), dtype=torch.float32, device=x.device, requires_grad=self.training)
        prev_tensor = recv_from_prev_context_parallel_region(prev_tensor)
        return prev_tensor

    def _pack_prev_tensors(self, prev_mean, prev_var):
        # B x (G*2)
        prev_tensor = torch.cat([prev_mean, prev_var], dim=-1)
        return prev_tensor

    def _unpack_prev_tensors(self, prev_tensor):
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
                self.final_norm.surprise_gain_control,
                self.final_norm.backend,
                self.output.weight,
                self.final_norm.eps,
                self.recompute_logits,
            )

        if cache is not None:
            prev_count, prev_mean, prev_var = cache
        elif should_recv_from_prev():
            prev_count = self._receive_prev_count(x, bos_mask)
            prev_tensor = self._receive_prev_tensors(x)
            prev_mean, prev_var = self._unpack_prev_tensors(prev_tensor)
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
            x = x + finite_zero_anchor(prev_tensor, x)

        logits = self.output(x).float()
        health.record_logits(logits, y, mask)
        if y is None:
            return logits, cache
        else:
            loss = vocab_parallel_cross_entropy(logits, y)
            if mask is not None:
                loss = loss * mask.to(loss)
            return loss, cache

    def num_parameters(self):
        embed_params = self.model_dim * self.output_size * 2
        # final norm
        norm_params = self.model_dim * 2

        total_params = embed_params + norm_params
        return total_params, embed_params

    def tflops_per_token(self, seq_len: int):
        embed_flops = self.model_dim + self.output_size
        logits_flops = self.model_dim * self.output_size
        norm_flops = self.model_dim * 8

        return embed_flops + logits_flops + norm_flops
