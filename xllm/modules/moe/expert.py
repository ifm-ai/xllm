from typing import Optional, Callable, List, Sequence, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from einops import rearrange

from xllm.distributed import (
    get_model_parallel_rank,
    get_model_parallel_world_size,
)
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.utils import get_init_fn
from xllm.optim.muon_spec import register_muon
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.fused_ops import mgmm


def _init_affine_weight(
    weight,
    n_experts: int,
    out_features: int,
    in_features: int,
    init_method: Callable[[torch.Tensor], torch.Tensor],
):
    assert weight.dim() == 2, f"weight dim is not 2, {weight.dim()}"
    rank = get_model_parallel_rank()
    world_size = get_model_parallel_world_size()
    n_local_experts = divide_and_check_no_remainder(n_experts, world_size)
    expert_start_idx = rank * n_local_experts
    expert_end_idx = (rank + 1) * n_local_experts

    my_weight_list = []
    for i in range(n_experts):
        w = torch.empty(out_features, in_features, dtype=weight.dtype, requires_grad=False)
        init_method(w)
        if expert_start_idx <= i < expert_end_idx:
            my_weight_list.append(w)
        else:
            del w

    with torch.no_grad():
        assert len(my_weight_list) == n_local_experts
        torch.cat(my_weight_list, dim=0, out=weight)
    # clear master weights
    del my_weight_list


class _NoRows(torch.autograd.Function):
    """The experts' output when they receive no rows. The weights get zero gradients, so that FSDP reduces
    the same parameters on this rank as on the ranks whose experts received rows."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        ctx.weight_specs = [(w.shape, w.dtype, w.device) for w in weights]
        return x.new_empty(x.shape)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return (grad, *(torch.zeros(shape, dtype=dtype, device=device) for shape, dtype, device in ctx.weight_specs))


class Expert(nn.Module):
    def __init__(
        self,
        model_dim: int,
        expert_inter_dim: int,
        num_experts: int,
        backend: str = 'sequential',
        hidden_dropout: float = 0.0,
        init_mode: str = 'gaussian',
        init_std: Optional[float] = None,
        use_mxfp8: bool = False,
        mxfp8_weight_scale: str = "1x32",
        use_mxfp8_weight_cache: bool = True,
    ):
        super().__init__()

        self.model_dim = model_dim
        self.inter_dim = expert_inter_dim
        self.n_experts = num_experts
        self.backend = backend
        self.hidden_dropout = hidden_dropout
        self.init_mode = init_mode
        self.init_std = init_std
        assert mxfp8_weight_scale in ("1x32", "32x32"), (
            f"mxfp8_weight_scale must be '1x32' or '32x32', got {mxfp8_weight_scale!r}"
        )
        self.use_mxfp8 = bool(use_mxfp8) or (backend == "mxfp8_sm90")
        self.mxfp8_weight_scale = mxfp8_weight_scale
        self.use_mxfp8_weight_cache = bool(use_mxfp8_weight_cache)
        world_size = get_model_parallel_world_size()
        self.n_local_experts = divide_and_check_no_remainder(num_experts, world_size)

        self.weight1 = Parameter(torch.empty(self.n_local_experts * self.inter_dim, self.model_dim))
        self.weight2 = Parameter(torch.empty(self.n_local_experts * self.model_dim, self.inter_dim))
        self.weight3 = Parameter(torch.empty(self.n_local_experts * self.inter_dim, self.model_dim))

        # init w1 & w3
        init_fn = get_init_fn(init_mode, dim=model_dim, std=init_std)
        _init_affine_weight(self.weight1, num_experts, self.inter_dim, self.model_dim, init_fn)
        _init_affine_weight(self.weight3, num_experts, self.inter_dim, self.model_dim, init_fn)
        # init w2
        init_fn = get_init_fn(init_mode, dim=expert_inter_dim, std=init_std)
        _init_affine_weight(self.weight2, num_experts, self.model_dim, self.inter_dim, init_fn)

        # Muon (xllm/optim/muon.py): one Newton-Schulz block per expert, named as forward rearranges them
        # (experts are split over the tensor-parallel group along dim 0)
        register_muon(self, "weight1", "(n s) d", fan_out="s", fan_in="d", s=self.inter_dim, tp_dim=0)
        register_muon(self, "weight3", "(n s) d", fan_out="s", fan_in="d", s=self.inter_dim, tp_dim=0)
        register_muon(self, "weight2", "(n s) d", fan_out="s", fan_in="d", s=self.model_dim, tp_dim=0)  # s = model dim here

    def _use_mxfp8_path(self, x: torch.Tensor) -> bool:
        if (
            not self.use_mxfp8
            or not x.is_cuda
            or self.hidden_dropout != 0.0
            or (self.model_dim % 32 != 0)
            or (self.inter_dim % 32 != 0)
            or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return False
        from .mxfp8_sm90 import sm90_mxfp8_available
        return bool(sm90_mxfp8_available(x.device, allow_any_cuda=True))

    def forward(self, x: torch.Tensor, group_sizes: Union[Sequence[int], torch.Tensor]) -> torch.Tensor:
        """Run routed experts forward.

        ``group_sizes`` may be a Python ``Sequence[int]`` or a 1D integer ``Tensor``.
        Under CUDA Graph capture, live dynamic routing with CUDA or contiguous pinned CPU tensors
        is supported on the SM90 MXFP8 path (pinned CPU sources must remain alive for the lifetime
        of any captured graph); non-empty calls that reach the fallback ``mgmm`` backends only
        accept capture-time-constant Python sequences and reject tensor ``group_sizes`` during
        active capture.
        """
        if x.size(0) == 0:
            return _NoRows.apply(x, self.weight1, self.weight2, self.weight3)
        if self._use_mxfp8_path(x):
            from .mxfp8_sm90 import should_cache_mxfp8_weight, sm90_mxfp8_grouped_experts_fn
            return sm90_mxfp8_grouped_experts_fn(
                x,
                group_sizes,
                self.n_local_experts,
                self.weight2,
                w1=self.weight1,
                w3=self.weight3,
                use_32x32_weights=(self.mxfp8_weight_scale == "32x32"),
                cache_mxfp8_weights=should_cache_mxfp8_weight(self, self.use_mxfp8_weight_cache),
            )
        mgmm_backend = (
            ("torch" if x.is_cuda else "sequential")
            if self.backend == "mxfp8_sm90"
            else self.backend
        )
        if isinstance(group_sizes, torch.Tensor):
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "CUDA Graph capture with tensor `group_sizes` is only supported on the SM90 MXFP8 "
                            f"path; fallback mgmm backend ({mgmm_backend!r}) requires a Python Sequence[int]."
                        )
            gs_list = group_sizes.tolist()
        else:
            gs_list = list(group_sizes)
        w1 = rearrange(self.weight1, '(n s) d -> n s d', n=self.n_local_experts)
        w2 = rearrange(self.weight2, '(n s) d -> n s d', n=self.n_local_experts)
        w3 = rearrange(self.weight3, '(n s) d -> n s d', n=self.n_local_experts)
        h1 = F.silu(mgmm(x, w1, gs_list, True, mgmm_backend))
        h3 = mgmm(x, w3, gs_list, True, mgmm_backend)
        hidden = memory_efficient_dropout(h1 * h3, self.hidden_dropout, self.training)
        y = mgmm(hidden, w2, gs_list, True, mgmm_backend)
        return y

    def extra_repr(self) -> str:
        return 'mdim={}, edim={}, expert={} ({}), backend={}, init={} ({})'.format(
            self.model_dim, self.inter_dim, self.n_experts, self.n_local_experts, self.backend, self.init_mode, self.init_std
        )
