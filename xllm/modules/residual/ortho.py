from torch import Tensor
from einops import rearrange

from xllm.distributed import (
    get_model_parallel_world_size,
)
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.fused_ops import rejection
from .base import ResidualWrite, _accept_streams


class OrthoResidualWrite(ResidualWrite):
    """
    Orthogonal Residual in: https://arxiv.org/abs/2505.11881
    """
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        eps: float,
    ):
        super().__init__()

        model_parallel_world_size = get_model_parallel_world_size()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = divide_and_check_no_remainder(model_dim, num_heads)
        self.n_local_heads = divide_and_check_no_remainder(num_heads, model_parallel_world_size)

        self.norm = GroupRMSNorm(
            model_dim,
            num_groups=num_heads,
            elementwise_affine=False,
            eps=eps,
            memory_efficient=True,
        )

    @_accept_streams
    def forward(self, y: Tensor, context: Tensor) -> Tensor:
        bsz, slen, _ = y.shape
        # B*L x N x S
        k = rearrange(self.norm(context), 'b l (n s) -> (b l) n s', n=self.n_local_heads)
        y = rearrange(y, 'b l (n s) -> (b l) n s', n=self.n_local_heads)
        # B*L x N x S
        rej = rejection(y, k)
        # B x L x D
        out = rearrange(rej, '(b l) n s -> b l (n s)', b=bsz) + context
        return out

    def extra_repr(self) -> str:
        return 'dim={}, heads={} ({}), head_dim={}'.format(
            self.model_dim, self.num_heads, self.n_local_heads, self.head_dim
        )
