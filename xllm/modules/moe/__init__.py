from .mappings import all_to_all_expert_parallel_region
from .expert import Expert
from .router import TopKRouter
from .moe import NormalizedMoE
from .latent_moe import NormalizedLatentMoE
from .mova_mha import MoVAttention
from .mova_mega import MovingAverageGatedMoVAttention
from .mova_gca import GatedChunkMoVAttention

from typing import List
from torch import nn


def moe_layer_ids(model: nn.Module) -> list[int]:
    """Decoder layers that hold an MoE, read from the built (possibly FSDP-wrapped) model."""
    moe_cls = (NormalizedMoE, NormalizedLatentMoE)
    return sorted(module.layer_id for module in model.modules() if isinstance(module, moe_cls))


def mova_layer_ids(model: nn.Module) -> List[int]:
    """Decoder layers that hold MoVA attention, read from the built (possibly FSDP-wrapped) model."""
    mova_cls = (MoVAttention, GatedChunkMoVAttention, MovingAverageGatedMoVAttention)
    return sorted(module.layer_id for module in model.modules() if isinstance(module, mova_cls))
