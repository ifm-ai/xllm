"""Router bias under gradient accumulation: the micro-batches of a step make the update of the whole batch.

    PYTHONPATH=. pytest tests/moe/test_router_bias_accumulation.py
"""
import pytest
import torch

import tests.health.helpers  # noqa: F401  installs the CPU stubs before any xllm import
import xllm.modules.moe.router as router_module
from xllm.modules.moe.router import TopKRouter, accumulate_router_bias_updates

N_EXPERTS, TOPK, DIM, RATE = 8, 2, 16, 0.5
SCORE_FUNCS = ["sigmoid", "softmax"]


@pytest.fixture(autouse=True)
def one_data_parallel_rank(monkeypatch):
    # the backward reduces the tokens per expert over the data-parallel ranks: one rank, nothing to reduce
    monkeypatch.setattr(router_module, "get_hybrid_shard_data_parallel_group", lambda: None)
    monkeypatch.setattr(router_module, "get_hybrid_shard_data_parallel_world_size", lambda: 1)


def build(score_func):
    torch.manual_seed(0)
    router = TopKRouter(DIM, N_EXPERTS, TOPK, bias=True, bias_update_rate=RATE, score_func=score_func).double()
    # a bias that already moves tokens between experts, and inputs that load the experts unevenly
    router.bias.copy_(torch.linspace(-0.2, 0.2, N_EXPERTS))
    x = torch.randn(4, 12, DIM, dtype=torch.float64) + torch.randn(DIM, dtype=torch.float64)
    return router, x


def backward(router, x):
    scores, indices, tokens_per_expert, _ = router(x)
    # a loss that depends on the routing weights and on which experts are selected
    (scores * (indices + 1)).sum().backward()
    return tokens_per_expert


def whole_batch(score_func, x=None):
    router, default_x = build(score_func)
    backward(router, default_x if x is None else x)
    return router


@pytest.mark.parametrize("score_func", SCORE_FUNCS)
@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])  # 4: the whole batch in one backward
def test_micro_batches_make_the_update_of_the_whole_batch(score_func, micro_batch_size):
    reference = whole_batch(score_func)

    router, x = build(score_func)
    start = router.bias.clone()
    tokens = torch.zeros(N_EXPERTS, dtype=torch.int64)
    with accumulate_router_bias_updates():
        for micro_batch in x.split(micro_batch_size):
            tokens += backward(router, micro_batch)
            assert torch.equal(router.bias, start)  # every micro-batch is routed with the bias of the step

    assert not torch.equal(reference.bias, start)
    assert torch.equal(router.bias, reference.bias)
    assert torch.equal(router.bias, start + RATE * torch.sign(tokens.sum() / N_EXPERTS - tokens))
    torch.testing.assert_close(router.weight.grad, reference.weight.grad)


def test_an_update_per_micro_batch_is_not_the_update_of_the_whole_batch():
    # what the context prevents: the bias moves once per micro-batch, and later micro-batches are routed with it
    reference = whole_batch("sigmoid")

    router, x = build("sigmoid")
    for micro_batch in x.split(1):
        backward(router, micro_batch)

    assert not torch.equal(router.bias, reference.bias)


def test_each_router_accumulates_its_own_tokens():
    x = build("sigmoid")[1]
    inputs = [x, x.flip(-1) * 2.0]
    references = [whole_batch("sigmoid", router_input) for router_input in inputs]
    routers = [build("sigmoid")[0] for _ in inputs]

    with accumulate_router_bias_updates():
        for micro_batches in zip(*(router_input.split(2) for router_input in inputs)):
            for router, micro_batch in zip(routers, micro_batches):
                backward(router, micro_batch)

    assert not torch.equal(references[0].bias, references[1].bias)
    for router, reference in zip(routers, references):
        assert torch.equal(router.bias, reference.bias)


def test_the_context_is_left_clean():
    router, x = build("sigmoid")
    with pytest.raises(RuntimeError, match="stop"):
        with accumulate_router_bias_updates():
            backward(router, x)
            raise RuntimeError("stop")

    # outside the context the bias is updated in the backward again
    start = router.bias.clone()
    backward(router, x)
    assert not torch.equal(router.bias, start)
