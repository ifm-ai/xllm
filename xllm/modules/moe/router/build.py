from typing import Callable, Optional

from torch import Tensor
from .router import Router
from .topk import TopKRouter


def build_router(
    routing_type: str,
    in_features: int,
    num_experts: int,
    num_activated_experts: int,
    score_func: str = 'sigmoid',
    scaling_factor: Optional[float] = None,
    bias_update: Optional[str] = None,
    bias_update_rate: Optional[float] = None,
    smebu_scaling_factor: Optional[float] = None,
    smebu_momentum: Optional[float] = None,
    init_method: Callable[[Tensor], Tensor] = None,
) -> Router:
    if routing_type == 'topk':
        return TopKRouter(
            in_features, num_experts, num_activated_experts, score_func, scaling_factor,
            bias_update, bias_update_rate, smebu_scaling_factor, smebu_momentum, init_method
        )
    elif routing_type == 'dynamic':
        raise NotImplementedError
    else:
        raise ValueError(f"Unknown routing function: {routing_type}")
