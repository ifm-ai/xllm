import contextlib
import threading
from typing import Any, Generator, Optional
import weakref
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, fully_shard


_MISSING_ATTR = object()


def _is_fsdp_unit(mod: Any) -> bool:
    """Return True if ``mod`` is an FSDP2 or FSDP1 wrapper unit."""
    if isinstance(mod, FSDPModule):
        return True
    get_state = getattr(mod, "_get_fsdp_state", None)
    if callable(get_state):
        try:
            if get_state() is not None:
                return True
        except Exception:
            return True
    try:
        from torch.distributed.fsdp._fully_shard._fully_shard import _get_module_fsdp_state

        if _get_module_fsdp_state(mod) is not None:
            return True
    except Exception:
        pass
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1

        if isinstance(mod, FSDP1):
            return True
    except Exception:
        pass
    return False


def _is_fsdp_module_resharded_after_forward(mod: Any) -> Optional[bool]:
    """Return whether FSDP unit ``mod`` reshards/offloads after forward (``False`` => resident, ``None`` => unknown)."""
    # FSDP2 inspection via _get_fsdp_state / _get_module_fsdp_state -> post_forward_mesh_info
    state = None
    get_state = getattr(mod, "_get_fsdp_state", None)
    if callable(get_state):
        state = get_state()
    if state is None:
        try:
            from torch.distributed.fsdp._fully_shard._fully_shard import _get_module_fsdp_state

            state = _get_module_fsdp_state(mod)
        except Exception:
            state = None
    if state is not None:
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups:
            vals = [getattr(g, "post_forward_mesh_info", _MISSING_ATTR) for g in groups]
            if any(v is _MISSING_ATTR for v in vals):
                return None
            return any(v is not None for v in vals)
        single = getattr(state, "_fsdp_param_group", None)
        if single is not None:
            val = getattr(single, "post_forward_mesh_info", _MISSING_ATTR)
            if val is _MISSING_ATTR:
                return None
            return val is not None
        return None

    # FSDP1 inspection (sharding_strategy + cpu_offload)
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1, ShardingStrategy

        if isinstance(mod, FSDP1):
            cpu_offload = getattr(mod, "cpu_offload", None)
            if getattr(cpu_offload, "offload_params", False):
                return True
            strategy = getattr(mod, "sharding_strategy", None)
            if strategy in (ShardingStrategy.FULL_SHARD, ShardingStrategy.HYBRID_SHARD):
                return True
            if strategy in (
                ShardingStrategy.SHARD_GRAD_OP,
                ShardingStrategy._HYBRID_SHARD_ZERO2,
                ShardingStrategy.NO_SHARD,
            ):
                return False
            return None
    except Exception:
        pass
    return None


def _bind_fsdp_owner_refs(fsdp_unit: nn.Module) -> None:
    """Attach a weakref to ``fsdp_unit`` on each non-FSDP descendant it manages."""
    owner_ref = weakref.ref(fsdp_unit)
    ignored = getattr(fsdp_unit, "_ignored_modules", None)
    ignored_ids = {id(m) for m in ignored} if ignored else set()
    visited: set[int] = {id(fsdp_unit)}
    stack = list(fsdp_unit._modules.values())
    while stack:
        child = stack.pop()
        if child is None or id(child) in visited or id(child) in ignored_ids or _is_fsdp_unit(child):
            continue
        visited.add(id(child))
        setattr(child, "_fsdp_owner_ref", owner_ref)
        stack.extend(child._modules.values())


def _resolve_fsdp_owner(module: nn.Module) -> Optional[nn.Module]:
    """Return ``module`` if it is an FSDP1/FSDP2 unit, or its nearest owning FSDP ancestor."""
    cur: Optional[nn.Module] = module
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _is_fsdp_unit(cur):
            return cur
        owner_ref = getattr(cur, "_fsdp_owner_ref", None)
        if callable(owner_ref):
            owner = owner_ref()
            if owner is None:
                return None
            cur = owner
            continue
        owner = getattr(cur, "_fsdp_owner", None) or getattr(cur, "_owning_fsdp_module", None)
        if isinstance(owner, nn.Module):
            cur = owner
            continue
        return None
    return None


def _get_module_reshard_after_forward(module: nn.Module) -> Optional[bool]:
    """Return the owning FSDP unit's ``reshard_after_forward`` policy (``None`` if unknown)."""
    owner = _resolve_fsdp_owner(module)
    if owner is None:
        return None
    return _is_fsdp_module_resharded_after_forward(owner)


@contextlib.contextmanager
def enable_wrap(
    **wrapper_kwargs: Any
) -> Generator[None, None, None]:
    """
    Context manager to wrap modules using a wrapper.

    Usage::

        with enable_wrap(wrapper_cls, **params):
            # Wraps layer in FSDP by default if within context
            self.l1 = wrap(torch.nn.Linear(5, 5))

    Args:
        wrapper_cls:
            Class that `wrap` annotation will `wrap` modules with, such as
            `FullyShardedDataParallel`.
        **wrapper_kwargs:
            Configuration settings that will be passed to all ``wrap``
            instances inside the context
    """
    with _ConfigAutoWrap(**wrapper_kwargs):
        yield


def wrap(module: nn.Module, **wrap_overrides: Any) -> nn.Module:
    if _ConfigAutoWrap.is_in_autowrap_context():
        wrap_overrides = {**_ConfigAutoWrap.get_kwargs(), **wrap_overrides}
        wrapped = fully_shard(module, **wrap_overrides)
        _bind_fsdp_owner_refs(wrapped)
        return wrapped
    return module


class _ConfigAutoWrap:
    """
    Helper class to wrap modules based on default config args via a context manager.
    Uses thread-local state so concurrent model construction across threads cannot collide.
    See :func:`enable_wrap` for more information.
    """

    _tls = threading.local()

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs

    @classmethod
    def is_in_autowrap_context(cls) -> bool:
        return bool(getattr(cls._tls, "in_autowrap_context", False))

    @classmethod
    def get_kwargs(cls) -> dict[str, Any]:
        return getattr(cls._tls, "kwargs", {})

    @classmethod
    def enable_autowrap_context(cls, kwargs: Any) -> None:
        if cls.is_in_autowrap_context():
            raise NotImplementedError(
                "You are already within an autowrap context and we currently do not supported nested autowrap."
            )
        cls._tls.in_autowrap_context = True
        cls._tls.kwargs = kwargs

    @classmethod
    def disable_autowrap_context(cls) -> None:
        cls._tls.in_autowrap_context = False
        cls._tls.kwargs = {}

    def __enter__(self) -> None:
        self.enable_autowrap_context(self.kwargs)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disable_autowrap_context()
