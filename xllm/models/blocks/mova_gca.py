from typing import Optional, Tuple, Any
from torch import Tensor
from torch import nn

from xllm.modules import (
    NormalizedMoE,
)
from xllm.modules.residual import num_params_in_residual
from xllm.config import ModelConf
from xllm.models.blocks.gca_ffn import (
    gca_non_matmul_flops_per_token
)
from xllm.models.blocks.mha_moe import moe_num_params


class GekkoMoVABlock(nn.Module):
    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.residual_func = cfg.residual_func
        self.residual_heads = cfg.residual_heads
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_sca = cfg.recompute_attention
        self.recompute_awk = cfg.recompute_awk
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.apply_rmsnorm = cfg.apply_rmsnorm
        self.rmsnorm_eps = cfg.rmsnorm_eps

