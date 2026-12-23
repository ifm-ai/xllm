"""Unit tests for TopKRouter weight initialization via build_router."""
import math

import pytest
import torch

from xllm.modules.moe.router import build_router
from xllm.modules.moe.router import topk as topk_mod


@pytest.mark.parametrize("init_std", [None, 0.0, 0.02])
def test_topk_router_init_std(init_std, monkeypatch):
    monkeypatch.setattr(topk_mod, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(topk_mod, "get_model_parallel_world_size", lambda: 1)
    torch.manual_seed(0)
    router = build_router(
        routing_type="topk",
        in_features=64,
        num_experts=8,
        num_activated_experts=2,
        init_std=init_std,
    )
    assert router.weight.shape == (8, 64)
    if init_std == 0.0:
        assert torch.count_nonzero(router.weight) == 0
    else:
        expected_std = 1.0 / math.sqrt(64) if init_std is None else init_std
        # Truncated normal clips at +-3 * std and has finite non-zero variance.
        assert router.weight.abs().max().item() <= 3.0 * expected_std + 1e-6
        assert router.weight.std().item() > 0.25 * expected_std


def test_topk_router_init_tp_shards_match_full(monkeypatch):
    monkeypatch.setattr(topk_mod, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(topk_mod, "get_model_parallel_world_size", lambda: 1)
    torch.manual_seed(42)
    full = build_router("topk", in_features=32, num_experts=4, num_activated_experts=2, init_std=None)

    shards = []
    for rank in (0, 1):
        monkeypatch.setattr(topk_mod, "get_model_parallel_rank", lambda r=rank: r)
        monkeypatch.setattr(topk_mod, "get_model_parallel_world_size", lambda: 2)
        torch.manual_seed(42)
        shards.append(
            build_router("topk", in_features=32, num_experts=4, num_activated_experts=2, init_std=None).weight
        )
    assert torch.equal(torch.cat(shards, dim=1), full.weight)
