# coding=utf-8
import datetime
import inspect
import logging
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from .utils import ensure_divisibility

logger = logging.getLogger()

# Model parallel group that the current rank belongs to.
_MODEL_PARALLEL_GROUP: Optional[torch.distributed.ProcessGroup] = None
_MODEL_PARALLEL_RANK: Optional[int] = None
_MODEL_PARALLEL_WORLD_SIZE: Optional[int] = None
# Data parallel group that the current rank belongs to.
_DATA_PARALLEL_GROUP: Optional[torch.distributed.ProcessGroup] = None
_DATA_PARALLEL_RANK: Optional[int] = None
_DATA_PARALLEL_WORLD_SIZE: Optional[int] = None
# Context parallel group that the current rank belongs to.
_CONTEXT_PARALLEL_GROUP: Optional[torch.distributed.ProcessGroup] = None
_CONTEXT_PARALLEL_RANK: Optional[int] = None
_CONTEXT_PARALLEL_WORLD_SIZE: Optional[int] = None
# rank for the prev and next chunk in the context parallel group
_NEXT_CHUNK_RANK: Optional[int] = None
_PREV_CHUNK_RANK: Optional[int] = None
# HSDP group for checkpoint saving and loading.
_HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE: Optional[int] = None
_HYBRID_SHARD_DATA_PARALLEL_GROUP: Optional[torch.distributed.ProcessGroup] = None
# Whether process groups synchronize only their members when created (ft); also read by the groups built elsewhere.
_LOCAL_SYNCHRONIZATION: bool = False


def _create_parallel_group(
    rank_lists: list[list[int]],
    *,
    backend: str | None,
    timeout: datetime.timedelta,
) -> dist.ProcessGroup | None:
    """Create this rank's group from the same ordered rank lists on every rank."""
    rank = dist.get_rank()
    world_backend = str(dist.get_backend()).lower()
    group_backend = str(backend or world_backend).lower()
    try:
        parameters = inspect.signature(dist.new_group).parameters
    except (TypeError, ValueError):
        parameters = {}

    kwargs = {"backend": backend, "timeout": timeout}
    if group_backend == "nccl" and "device_id" in parameters:
        kwargs["device_id"] = torch.device("cuda", torch.cuda.current_device())

    # Each rank must participate exactly once. Finish the whole partition before
    # creating the next axis, whose groups can overlap the current ones.
    if (
        len(rank_lists) > 1
        and "use_local_synchronization" in parameters
        and "mpi" not in world_backend
        and "mpi" not in group_backend
        and all(rank_lists)
        and sorted(r for ranks in rank_lists for r in ranks) == list(range(dist.get_world_size()))
    ):
        members = next(ranks for ranks in rank_lists if rank in ranks)
        group = dist.new_group(members, use_local_synchronization=True, **kwargs)
        dist.barrier()
        return group

    # Keep the original collective order for backends without local sync and
    # layouts where some ranks would create a different number of groups.
    local_group = None
    for ranks in rank_lists:
        group = dist.new_group(ranks, **kwargs)
        if rank in ranks:
            local_group = group
    return local_group


def initialize_model_parallel(
    model_parallel_size: int,
    context_parallel_size: int,
    timeout: int,
    model_parallel_backend: Optional[str] = None,
    context_parallel_backend: Optional[str] = None,
    ddp_backend: Optional[str] = None,
    local_sync: bool = False,
) -> None:
    """
    Initialize parallel process groups.

    Arguments:
        model_parallel_size: number of GPUs used to parallelize model.
        context_parallel_size: number of GPUs used to parallelize context.
        timeout: timeout for process group.
        model_parallel_backend: model parallel backend,
        context_parallel_backend: context parallel backend,
        ddp_backend: data parallel backend
        local_sync: only the members of each group synchronize when it is created (used by ft, where
            groups are rebuilt on every restart and a global barrier per group grows with the world size);
            the groups created later (Muon's) follow it through get_local_synchronization()

    """
    # Get world size and rank. Ensure some consistencies.
    assert dist.is_initialized()
    world_size = dist.get_world_size()
    ensure_divisibility(world_size, model_parallel_size)
    ensure_divisibility(world_size, model_parallel_size * context_parallel_size)
    rank = dist.get_rank()

    global _LOCAL_SYNCHRONIZATION
    _LOCAL_SYNCHRONIZATION = local_sync

    data_parallel_size = world_size // (model_parallel_size * context_parallel_size)
    timeout = datetime.timedelta(seconds=timeout)

    if rank == 0:
        logger.info("> initializing data    parallel with size {}".format(data_parallel_size))
        logger.info("> initializing context parallel with size {}".format(context_parallel_size))
        logger.info("> initializing model   parallel with size {}".format(model_parallel_size))

    # The last dimension of each view lists the members of a single group.
    groups = torch.arange(world_size, device="cpu").reshape(
        data_parallel_size, context_parallel_size, model_parallel_size
    )

    global _DATA_PARALLEL_GROUP
    assert _DATA_PARALLEL_GROUP is None, "data parallel group is already initialized"
    _DATA_PARALLEL_GROUP = _create_parallel_group(
        groups.movedim(0, -1).reshape(-1, data_parallel_size).tolist(),
        timeout=timeout, backend=ddp_backend,
    )

    global _MODEL_PARALLEL_GROUP
    assert _MODEL_PARALLEL_GROUP is None, "model parallel group is already initialized"
    if model_parallel_size > 1:
        _MODEL_PARALLEL_GROUP = _create_parallel_group(
            groups.reshape(-1, model_parallel_size).tolist(),
            timeout=timeout, backend=model_parallel_backend,
        )

    global _CONTEXT_PARALLEL_GROUP, _CONTEXT_PARALLEL_RANK
    assert _CONTEXT_PARALLEL_GROUP is None, "context parallel group is already initialized"
    global _PREV_CHUNK_RANK, _NEXT_CHUNK_RANK
    assert _PREV_CHUNK_RANK is None and _NEXT_CHUNK_RANK is None, "chunk parallel group is already initialized"
    _CONTEXT_PARALLEL_RANK = (rank // model_parallel_size) % context_parallel_size
    if context_parallel_size > 1:
        _CONTEXT_PARALLEL_GROUP = _create_parallel_group(
            groups.transpose(1, 2).reshape(-1, context_parallel_size).tolist(),
            timeout=timeout, backend=context_parallel_backend,
        )
        if _CONTEXT_PARALLEL_RANK > 0:
            _PREV_CHUNK_RANK = rank - model_parallel_size
        if _CONTEXT_PARALLEL_RANK + 1 < context_parallel_size:
            _NEXT_CHUNK_RANK = rank + model_parallel_size

    # Keep a distinct communicator even when CP=1 gives DP and HSDP identical ranks.
    global _HYBRID_SHARD_DATA_PARALLEL_GROUP
    assert _HYBRID_SHARD_DATA_PARALLEL_GROUP is None, "hsdp group is already initialized"
    _HYBRID_SHARD_DATA_PARALLEL_GROUP = _create_parallel_group(
        groups.reshape(-1, model_parallel_size).t().tolist(),
        timeout=timeout, backend=ddp_backend,
    )


def get_local_synchronization() -> bool:
    """Whether new process groups must be created with use_local_synchronization (set by initialize_model_parallel)."""
    return _LOCAL_SYNCHRONIZATION


def model_parallel_is_initialized() -> bool:
    """Check if model and data parallel groups are initialized."""
    return _DATA_PARALLEL_GROUP is not None


def get_model_parallel_group() -> torch.distributed.ProcessGroup:
    """Get the model parallel group the caller rank belongs to."""
    return _MODEL_PARALLEL_GROUP


def get_model_parallel_world_size() -> int:
    """Return world size for the model parallel group."""
    global _MODEL_PARALLEL_WORLD_SIZE
    if _MODEL_PARALLEL_WORLD_SIZE is None:
        group = get_model_parallel_group()
        _MODEL_PARALLEL_WORLD_SIZE = 1 if group is None else torch.distributed.get_world_size(group=group)
    return _MODEL_PARALLEL_WORLD_SIZE


def get_model_parallel_rank() -> int:
    """Return my rank for the model parallel group."""
    global _MODEL_PARALLEL_RANK
    if _MODEL_PARALLEL_RANK is None:
        group = get_model_parallel_group()
        _MODEL_PARALLEL_RANK = 0 if group is None else torch.distributed.get_rank(group=group)
    return _MODEL_PARALLEL_RANK


def get_data_parallel_group() -> torch.distributed.ProcessGroup:
    """Get the data parallel group the caller rank belongs to."""
    assert _DATA_PARALLEL_GROUP is not None, "data parallel group is not initialized"
    return _DATA_PARALLEL_GROUP


def get_data_parallel_world_size() -> int:
    """Return world size for the data parallel group."""
    global _DATA_PARALLEL_WORLD_SIZE
    if _DATA_PARALLEL_WORLD_SIZE is None:
        _DATA_PARALLEL_WORLD_SIZE = torch.distributed.get_world_size(group=get_data_parallel_group())
    return _DATA_PARALLEL_WORLD_SIZE


def get_data_parallel_rank() -> int:
    """Return my rank for the data parallel group."""
    global _DATA_PARALLEL_RANK
    if _DATA_PARALLEL_RANK is None:
        _DATA_PARALLEL_RANK = torch.distributed.get_rank(group=get_data_parallel_group())
    return _DATA_PARALLEL_RANK


def get_context_parallel_group() -> torch.distributed.ProcessGroup:
    """Get the context parallel group the caller rank belongs to."""
    return _CONTEXT_PARALLEL_GROUP


def get_context_parallel_world_size() -> int:
    """Return world size for the context parallel group."""
    global _CONTEXT_PARALLEL_WORLD_SIZE
    if _CONTEXT_PARALLEL_WORLD_SIZE is None:
        group = get_context_parallel_group()
        _CONTEXT_PARALLEL_WORLD_SIZE = 1 if group is None else torch.distributed.get_world_size(group=group)
    return _CONTEXT_PARALLEL_WORLD_SIZE


def get_context_parallel_rank() -> int:
    """Return my rank for the context parallel group."""
    global _CONTEXT_PARALLEL_RANK
    if _CONTEXT_PARALLEL_RANK is None:
        group = get_context_parallel_group()
        _CONTEXT_PARALLEL_RANK = 0 if group is None else torch.distributed.get_rank(group=group)
    return _CONTEXT_PARALLEL_RANK


def get_context_parallel_prev_rank() -> Optional[int]:
    """Return the previous rank for the context parallel group."""
    assert _CONTEXT_PARALLEL_RANK is not None, "context parallel group is not initialized"
    return _PREV_CHUNK_RANK


def get_context_parallel_next_rank() -> Optional[int]:
    """Return the next rank for the context parallel group."""
    assert _CONTEXT_PARALLEL_RANK is not None, "context parallel group is not initialized"
    return _NEXT_CHUNK_RANK


def get_hybrid_shard_data_parallel_group() -> torch.distributed.ProcessGroup:
    """Return world size for the hybrid shard data parallel group."""
    assert _HYBRID_SHARD_DATA_PARALLEL_GROUP is not None, "hsdp group is not initialized"
    return _HYBRID_SHARD_DATA_PARALLEL_GROUP


def get_hybrid_shard_data_parallel_world_size() -> int:
    """Return world size for the hybrid shard data parallel group world size."""
    global _HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE
    if _HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE is None:
        _HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE = torch.distributed.get_world_size(group=get_hybrid_shard_data_parallel_group())
    return _HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE


def get_parallel_region(parallel_region: str) -> Tuple[int, int, torch.distributed.ProcessGroup]:
    if parallel_region == 'data':
        rank = get_data_parallel_rank()
        world_size = get_data_parallel_world_size()
        group = get_data_parallel_group()
    elif parallel_region == 'model':
        rank = get_model_parallel_rank()
        world_size = get_model_parallel_world_size()
        group = get_model_parallel_group()
    elif parallel_region == 'context':
        rank = get_context_parallel_rank()
        world_size = get_context_parallel_world_size()
        group = get_context_parallel_group()
    elif parallel_region == 'hybrid_shard':
        rank = None
        world_size = get_hybrid_shard_data_parallel_world_size()
        group = get_hybrid_shard_data_parallel_group()
    else:
        raise ValueError(f'Unknown parallel region: {parallel_region}')

    return rank, world_size, group


def destroy_model_parallel() -> None:
    """Set the groups to none."""
    global _MODEL_PARALLEL_GROUP
    _MODEL_PARALLEL_GROUP = None
    global _MODEL_PARALLEL_WORLD_SIZE
    _MODEL_PARALLEL_WORLD_SIZE = None
    global _MODEL_PARALLEL_RANK
    _MODEL_PARALLEL_RANK = None

    global _DATA_PARALLEL_GROUP
    _DATA_PARALLEL_GROUP = None
    global _DATA_PARALLEL_WORLD_SIZE
    _DATA_PARALLEL_WORLD_SIZE = None
    global _DATA_PARALLEL_RANK
    _DATA_PARALLEL_RANK = None

    global _CONTEXT_PARALLEL_GROUP
    _CONTEXT_PARALLEL_GROUP = None
    global _CONTEXT_PARALLEL_WORLD_SIZE
    _CONTEXT_PARALLEL_WORLD_SIZE = None
    global _CONTEXT_PARALLEL_RANK
    _CONTEXT_PARALLEL_RANK = None
    global _PREV_CHUNK_RANK
    _PREV_CHUNK_RANK = None
    global _NEXT_CHUNK_RANK
    _NEXT_CHUNK_RANK = None

    global _HYBRID_SHARD_DATA_PARALLEL_GROUP, _HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE
    _HYBRID_SHARD_DATA_PARALLEL_GROUP = None
    _HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE = None

    global _LOCAL_SYNCHRONIZATION
    _LOCAL_SYNCHRONIZATION = False
