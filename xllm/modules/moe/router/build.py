from typing import Callable, Optional

import torch
import torch.nn.init as init

from .topk import TopKRouter
from .dynamic_qb import DynamicQBRouter


def build_router(
    router_type: str,
    in_features: int,
    num_experts: int,
    topk: int,
    bias: bool = False,
    bias_update_rate: Optional[float] = None,
    qb_estimator: str = 'average',
    qb_decay: float = 0.3,
    qb_globalnorm: bool = True,
    score_func: str = 'sigmoid',
    scaling_factor: Optional[float] = None,
    init_method: Callable[[torch.Tensor], torch.Tensor] = init.xavier_normal_,
) -> torch.nn.Module:
    if router_type == 'topk':
        return TopKRouter(
            in_features, num_experts, topk, bias=bias, bias_update_rate=bias_update_rate,
            score_func=score_func, scaling_factor=scaling_factor, init_method=init_method
        )
    elif router_type == 'dynamic_qb':
        return DynamicQBRouter(
            in_features, num_experts, topk, estimator=qb_estimator, decay=qb_decay,
            globalnorm=qb_globalnorm, score_func=score_func, scaling_factor=scaling_factor,
            init_method=init_method
        )
    else:
        raise ValueError(f"Unknown router type: {router_type}")
