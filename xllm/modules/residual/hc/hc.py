from abc import ABC

import torch
from torch import Tensor

from xllm.distributed import (
    get_model_parallel_world_size,
)
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.residual.base import (
    ResidualRead,
    ResidualWrite
)


class HyperConnectionRead(ResidualRead, ABC):
    """
    base class of HC variants
    """

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__()

        model_parallel_world_size = get_model_parallel_world_size()
        self.model_dim = model_dim
        self.width = stream_width
        self.n_heads = num_heads
        self.head_dim = divide_and_check_no_remainder(model_dim, num_heads)
        self.n_local_heads = divide_and_check_no_remainder(num_heads, model_parallel_world_size)
        self.eps = eps


class HyperConnectionWrite(ResidualWrite, ABC):
    """
    base class of HC variants
    """

    def __init__(self, model_dim: int, stream_width: int, num_heads: int, eps: float):
        super().__init__()

        model_parallel_world_size = get_model_parallel_world_size()
        self.model_dim = model_dim
        self.width = stream_width
        self.n_heads = num_heads
        self.head_dim = divide_and_check_no_remainder(model_dim, num_heads)
        self.n_local_heads = divide_and_check_no_remainder(num_heads, model_parallel_world_size)
        self.eps = eps
