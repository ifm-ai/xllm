"""IHC under data, sharded and context parallelism: same loss and gradients as one GPU on the whole batch.

    PYTHONPATH=. torchrun --nproc_per_node=4 -m pytest -q tests/test_ihc_parallel.py
"""
import os

import pytest
import torch
import torch.distributed as dist

from tests.test_fused_block_grads import TOK
from tests.test_ihc import GEKKO, MOE, MOVA, assert_same_up_to_rounding, conf, loss_and_grads
from xllm.distributed import (
    destroy_model_parallel,
    get_context_parallel_world_size,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    initialize_model_parallel,
)
from xllm.distributed.utils import reduce_scalar
from xllm.models.build import build_model

WORLD = int(os.environ.get('WORLD_SIZE', '1'))
pytestmark = pytest.mark.skipif(WORLD != 4, reason='run with torchrun --nproc_per_node=4')

LAYOUTS = {  # name: (context parallel size, fully sharded size, reshard after forward)
    'fsdp': (1, 4, True),
    'keep-params': (1, 4, False),
    'hybrid-shard': (1, 2, True),
    'cp2': (2, 2, True),
}


@pytest.fixture(scope='module', autouse=True)
def process_group():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    yield
    dist.destroy_process_group()


def noisy_gradients(cfg):
    return [loss_and_grads(cfg, shape=(4, 256), noise=2 ** -8, noise_seed=seed)[3] for seed in range(4)]


@pytest.fixture(scope='module', params=[None, 2, -1], ids=['checkpoint', 'replay', 'inversion'])
def reference(process_group, request):
    mode = dict(layerwise_ckpt=True) if request.param is None else dict(fused_block=True, recompute_stream=request.param)
    cfg = conf(num_layers=3, **mode)
    _, tokens, loss, grads = loss_and_grads(cfg, shape=(4, 256))
    noisy_grads = noisy_gradients(cfg)
    destroy_model_parallel()  # Clear the single-rank world sizes before setting up each layout.
    return cfg, tokens, loss, grads, noisy_grads


def loss_and_backward(model, tokens):
    """The loss scaling of train.py. Returns the mean loss over the whole batch."""
    cp, dp = get_context_parallel_world_size(), get_data_parallel_world_size()
    local = tokens.chunk(dp)[get_data_parallel_rank()]
    token_loss = model(local, multi_segments=False, targets=local.roll(-1, 1))[0].float()
    (token_loss.sum() / (token_loss.numel() / cp)).backward()
    return reduce_scalar(token_loss.mean().item(), op='mean')


def run_layout(layout, cfg, tokens):
    cp, sharded_size, reshard = LAYOUTS[layout]
    initialize_model_parallel(1, cp, timeout=600)
    assert get_context_parallel_world_size() == cp
    try:
        torch.manual_seed(0)
        model = build_model(cfg, 'bf16', sharded_size, True, reshard, False, TOK)
        loss = loss_and_backward(model, tokens)
        return loss, {name: p.grad.full_tensor() for name, p in model.named_parameters()}
    finally:
        destroy_model_parallel()


@pytest.mark.parametrize('layout', LAYOUTS)
def test_matches_one_gpu(layout, reference):
    cfg, tokens, ref_loss, ref_grads, noisy_grads = reference
    loss, grads = run_layout(layout, cfg, tokens)
    assert loss == pytest.approx(ref_loss, rel=1e-4)
    assert_same_up_to_rounding(grads, ref_grads, *noisy_grads)


@pytest.mark.parametrize('kwargs', [MOE, dict(MOVA, apply_attn_gate=True), GEKKO, dict(GEKKO, full_attn_layer_list='1')],
                         ids=['moe', 'mova', 'gca', 'hybrid'])
def test_fused_blocks_under_context_parallelism(kwargs):
    cfg = conf(num_layers=3, fused_block=True, **kwargs)
    _, tokens, ref_loss, ref_grads = loss_and_grads(cfg, shape=(4, 256))
    noisy_grads = noisy_gradients(cfg)
    destroy_model_parallel()
    loss, grads = run_layout('cp2', cfg, tokens)
    assert loss == pytest.approx(ref_loss, rel=1e-4)
    assert_same_up_to_rounding(grads, ref_grads, *noisy_grads)
