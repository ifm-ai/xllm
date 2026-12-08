"""Check the fused MoE against the unfused MoE under tensor parallelism, for each router and for LatentMoE.

Every TP rank builds the unfused module (NormalizedMoE or NormalizedLatentMoE) from the same seed, so the ranks hold
the shards of one model, and runs it and the fused forward and backward (moe_fwd / moe_bwd) on its shard of the same
input in fp32. On every rank the output, the gradients of the input and of every parameter shard, and the updated
thresholds or selection bias must agree. Launch one process per TP rank, from the root of the repository:

    torchrun --nproc_per_node 2 -m tests.moe.test_fused_moe_tp
"""
import os

import fire
import torch

from xllm.distributed import initialize_model_parallel
from tests.moe.test_fused_dynamic_qb import _compare, _moe
from tests.moe.test_fused_latent_moe import _latent_moe

ROUTERS = {
    'topk': dict(router_type='topk'),
    'topk bias': dict(router_type='topk', router_bias=True, router_bias_update_rate=1e-2, router_scaling_factor=2.5),
    'qb': dict(router_type='dynamic_qb'),
    'qb local norm': dict(router_type='dynamic_qb', router_qb_globalnorm=False, router_scaling_factor=2.5),
    'qb histogram': dict(router_type='dynamic_qb', router_qb_estimator='histogram'),
}
LATENTS = [None, 'no norm', 'weightless norm', 'norm']


def main(backend: str = 'triton'):
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.distributed.init_process_group('nccl')
    world_size = torch.distributed.get_world_size()
    initialize_model_parallel(world_size, 1, timeout=600)

    failed = False
    for router, router_kwargs in ROUTERS.items():
        for latent in LATENTS:
            for n_shared in (0, 1):
                if latent is None:
                    moe = _moe(router_kwargs, n_shared)
                else:
                    moe = _latent_moe(norm=latent, n_shared=n_shared, **router_kwargs)
                try:
                    _compare(moe, backend)
                    error = ''
                except AssertionError as e:
                    error = ' '.join(str(e).split())[:200]
                # the worst rank decides
                ok = torch.tensor(int(not error), device='cuda')
                torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
                failed |= not ok.item()
                if error or torch.distributed.get_rank() == 0:
                    rank = torch.distributed.get_rank()
                    print(f"tp={world_size} rank={rank} {router:14s} latent={str(latent):16s} shared={n_shared} "
                          f"{'ok' if ok.item() else 'FAIL'} {error}", flush=True)
    torch.distributed.destroy_process_group()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    fire.Fire(main)
