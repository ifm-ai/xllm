from typing import Optional

from torch import nn, Tensor
import torch.nn.functional as F

from xllm.modules.model_parallel import (
    RowParallelLinear,
    ColumnParallelLinear,
    gather_copy_model_parallel_region,
)
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.residual import build_residual
from xllm.utils import get_init_fn
from xllm.optim.muon_spec import register_muon
from xllm.optim.roles import register_role


class NormalizedFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        layer_id: int,
        model_dim: int,
        ffn_hidden_dim: int,
        dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        swiglu: bool = False,
        norm_num_groups: int = 1,
        norm_affine: bool = True,
        layernorm_eps: float = 1e-5,
        rmsnorm_eps: float = 1e-6,
        stream_eps_scale: float = 1.0,
        memory_efficient_norm: bool = False,
        apply_rmsnorm: bool = False,
        residual_func: str = 'base',
        residual_stream_width: int = 1,
        residual_heads: Optional[int] = None,
        init_mode: str = 'gaussian',
        init_std: Optional[float] = None,
        use_mxfp8: bool = False,
        mxfp8_weight_scale: str = "1x32",
        use_mxfp8_weight_cache: bool = True,
    ):
        super().__init__()
        self.layer_id = layer_id

        self.model_dim = model_dim
        self.hidden_dim = ffn_hidden_dim
        self.dropout = dropout
        self.hidden_dropout = hidden_dropout
        self.swiglu = swiglu
        self.init_mode = init_mode
        self.init_std = init_std
        self.use_mxfp8 = bool(use_mxfp8)
        self.mxfp8_weight_scale = mxfp8_weight_scale
        self.use_mxfp8_weight_cache = bool(use_mxfp8_weight_cache)

        norm_cls = GroupRMSNorm if apply_rmsnorm else GroupLayerNorm
        norm_eps = (rmsnorm_eps if apply_rmsnorm else layernorm_eps) * stream_eps_scale
        self.norm = norm_cls(
            model_dim,
            num_groups=norm_num_groups,
            elementwise_affine=norm_affine,
            eps=norm_eps,
            memory_efficient=memory_efficient_norm
        )

        # layers
        self.fc1 = ColumnParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=model_dim, std=init_std),
            use_mxfp8=self.use_mxfp8,
            mxfp8_weight_scale=self.mxfp8_weight_scale,
            use_mxfp8_weight_cache=self.use_mxfp8_weight_cache,
        )
        self.fc2 = RowParallelLinear(
            ffn_hidden_dim,
            model_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=get_init_fn(init_mode, dim=ffn_hidden_dim, std=init_std),
            use_mxfp8=self.use_mxfp8,
            mxfp8_weight_scale=self.mxfp8_weight_scale,
            use_mxfp8_weight_cache=self.use_mxfp8_weight_cache,
        )
        self.fc3 = ColumnParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=model_dim, std=init_std),
            use_mxfp8=self.use_mxfp8,
            mxfp8_weight_scale=self.mxfp8_weight_scale,
            use_mxfp8_weight_cache=self.use_mxfp8_weight_cache,
        ) if self.swiglu else None

        self.res_read, self.res_write = build_residual(
            residual_func, model_dim, residual_stream_width, residual_heads, rmsnorm_eps * stream_eps_scale
        )

        for fc, tp_dim in ((self.fc1, 0), (self.fc2, 1), (self.fc3, 0)):  # column, row, column parallel
            if fc is not None:
                register_muon(fc, tp_dim=tp_dim)  # Muon, one matrix (xllm/optim/muon.py); Muon's weights have no role
        register_role(self.norm, "weight", "hidden_vector")
        register_role(self.norm, "bias", "hidden_vector")

    def forward(
        self,
        streams: Tensor,
    ) -> Tensor:
        # read from residual streams
        # B x L x D
        x = self.res_read(streams)

        x = self.norm(x)
        if not self.norm.gather_input:
            x = gather_copy_model_parallel_region(x)

        # fc1 & fc3
        if self.swiglu:
            from xllm.modules.moe.mxfp8_sm90 import sm90_act_qd_dedup_scope
            with sm90_act_qd_dedup_scope(x):
                hidden = F.silu(self.fc1(x)) * self.fc3(x)
            hidden = memory_efficient_dropout(hidden, self.hidden_dropout, self.training)
        else:
            hidden = F.silu(self.fc1(x))
            hidden = memory_efficient_dropout(hidden, self.hidden_dropout, self.training)

        # fc2
        y = self.fc2(hidden)
        y = memory_efficient_dropout(y, self.dropout, self.training)

        # write to residual streams
        streams = self.res_write(y, streams)

        return streams

    def extra_repr(self) -> str:
        return 'dim={}, hdim={}, swiglu={}, init={} ({})'.format(
            self.model_dim, self.hidden_dim, self.swiglu, self.init_mode, self.init_std,
        )
