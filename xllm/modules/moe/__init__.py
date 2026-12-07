from .mappings import all_to_all_expert_parallel_region
from .expert import Expert
from .router import TopKRouter, DynamicQBRouter, build_router
from .latent_moe import NormalizedLatentMoE
from .moe import NormalizedMoE
from .mova_mha import MoVAttention
from .mova_mega import MovingAverageGatedMoVAttention

from typing import List
from torch import nn


def mova_layer_ids(model: nn.Module) -> List[int]:
    """Decoder layers that hold MoVA attention, read from the built (possibly FSDP-wrapped) model."""
    mova_cls = (MoVAttention, MovingAverageGatedMoVAttention)
    return sorted(module.layer_id for module in model.modules() if isinstance(module, mova_cls))
