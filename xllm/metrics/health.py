import math
from logging import getLogger
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

from xllm.data import IGNORE_INDEX
from xllm.distributed.initialize import get_model_parallel_rank
from xllm.metrics.matrix_norms import (
    MatrixSlice,
    dtensor_squared_l2,
    flat_slice_squared_l2,
    matrix_counts,
    matrix_slices,
    squared_l2,
)

if TYPE_CHECKING:
    from xllm.metrics.metric_logger import MetricLogger

logger = getLogger()

_ACTIVE_COLLECTOR: Optional["HealthMetricCollector"] = None
_LocalStats = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]

_MATRIX_PARAMETER_PATHS = (
    ("attention.wq.weight", "attention/q_proj"),
    ("attention.wk.weight", "attention/k_proj"),
    ("attention.wv.weight", "attention/v_proj"),
    ("attention.wo.weight", "attention/o_proj"),
    ("nffn.fc1.weight", "mlp/gate_proj"),
    ("nffn.fc3.weight", "mlp/up_proj"),
    ("nffn.fc2.weight", "mlp/down_proj"),
)

# Gekko and Hare layers log every parameter they hold. ``{mixer}`` is the attribute the block keeps its
# mixer under: ``gca`` in a GekkoBlock, ``mega`` in a HareBlock.
_GEKKO_MATRIX_PARAMETER_PATHS = (
    ("{mixer}.wq.weight", "attention/q_proj"),
    ("{mixer}.wk.weight", "attention/k_proj"),
    ("{mixer}.wv.weight", "attention/v_proj"),
    ("{mixer}.wo.weight", "attention/o_proj"),
    ("{mixer}.wr.weight", "attention/output_gate"),
    ("{mixer}.query_norm.weight", "attention/query_norm"),
    ("{mixer}.key_norm.weight", "attention/key_norm"),
    ("{mixer}.timenorm.weight", "attention/time_norm/weight"),
    ("{mixer}.timenorm.bias", "attention/time_norm/bias"),
    ("nffn.fc1.weight", "mlp/gate_proj"),
    ("nffn.fc3.weight", "mlp/up_proj"),
    ("nffn.fc2.weight", "mlp/down_proj"),
)

# What only one of the two mixers holds.
_GEKKO_MIXER_MATRIX_PARAMETER_PATHS = {
    "gca": (
        ("gca.q_conv.weight", "attention/q_conv"),
        ("gca.k_conv.weight", "attention/k_conv"),
        ("gca.v_conv.weight", "attention/v_conv"),
    ),
    "mega": (
        ("mega.cema.alpha", "attention/cema/alpha"),
        ("mega.cema.delta", "attention/cema/delta"),
        ("mega.cema.theta", "attention/cema/theta"),
        ("mega.cema.gamma", "attention/cema/gamma"),
    ),
}

# Logged only when the layer has them (the gate bias, the AWM forget gate and an affine MLP norm).
_GEKKO_OPTIONAL_MATRIX_PARAMETER_PATHS = (
    ("{mixer}.wr.bias", "attention/output_gate/bias"),
    ("{mixer}.forget_gate.weight", "attention/forget_gate"),
    ("{mixer}.forget_gate.alphabet", "attention/forget_gate/alphabet"),
    ("nffn.norm.weight", "mlp/norm/weight"),
    ("nffn.norm.bias", "mlp/norm/bias"),
)

# Residual-stream points each decoder layer records, in packing order, and the metric name each
# gets. A point is the stream after that sublayer has been added back into it, x + attn(x), not
# the sublayer's own output. Only "post_ffn", the layer output, is required; any other point is
# presence-driven, like kq: every layer records it or no layer does. On MoE and MoVA layers
# "post_ffn" is after the MoE.
#
# Every decoder block has to record every point, in its unfused forward and in its fused
# autograd.Function alike. A model built only from blocks that do not record a point logs no keys
# for it, silently; a model mixing blocks that do and do not records it for some layers only,
# which skips all health metrics on every sampled step, with a warning.
_ACTIVATION_POINTS = ("post_attention", "post_ffn")
_REQUIRED_ACTIVATION_POINT = "post_ffn"
_MatrixParameterPaths = Tuple[Tuple[str, str], ...]
_MatrixNormBlock = Tuple[Tuple[str, ...], torch.Tensor, Optional[str]]


class _MatrixNormLayout(NamedTuple):
    """What one parameter's norms look like; built on the first sampled step, it never changes."""
    selections: list  # the logical matrices it holds (MatrixSlice)
    names: Dict[str, Tuple[str, ...]]  # family -> one metric name per logical matrix
    prefixes: Dict[str, Optional[str]]  # family -> dashboard prefix for routed experts / MoVA values
    partitions: dict  # packed-slice boundaries, keyed by shard layout


class _RouterFamily(NamedTuple):
    utilization: str
    inactive_routes: str
    confidence: str
    bias: str
    auxiliary_loss: str


_ROUTER_FAMILIES = {
    "moe": _RouterFamily(
        "moe_utilization_stats", "zero_experts", "moe_router_confidence_stats",
        "moe_router_bias_stats", "moe_auxiliary_loss",
    ),
    "mova": _RouterFamily(
        "mova_value_utilization", "dead_values", "mova_router_confidence_stats",
        "mova_router_bias_stats", "mova_auxiliary_loss",
    ),
}


class _RouterRecord(NamedTuple):
    packet: torch.Tensor
    num_routes: int
    has_auxiliary_loss: bool
    bias: Optional[torch.Tensor]


class LogitsStats(NamedTuple):
    sum: torch.Tensor
    count: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor


def _gekko_mixer(layer: Any) -> Optional[str]:
    """The attribute a Gekko or Hare layer keeps its mixer under; None for a Transformer layer."""
    return next((mixer for mixer in _GEKKO_MIXER_MATRIX_PARAMETER_PATHS if hasattr(layer, mixer)), None)


def _matrix_parameter_paths(layer: Any, fqns: list[str]) -> _MatrixParameterPaths:
    """Resolve the norm parameter set of one decoder layer from its parameter names."""
    mixer = _gekko_mixer(layer)
    if mixer is None:
        return _MATRIX_PARAMETER_PATHS

    def named(paths: _MatrixParameterPaths) -> _MatrixParameterPaths:
        return tuple((suffix.format(mixer=mixer), matrix_path) for suffix, matrix_path in paths)

    return named(_GEKKO_MATRIX_PARAMETER_PATHS) + _GEKKO_MIXER_MATRIX_PARAMETER_PATHS[mixer] + tuple(
        (suffix, matrix_path)
        for suffix, matrix_path in named(_GEKKO_OPTIONAL_MATRIX_PARAMETER_PATHS)
        if any(fqn.endswith(suffix) for fqn in fqns)
    )


def _matrix_metric_path(
    layer_idx: int, fqn: str, paths: _MatrixParameterPaths,
) -> Optional[str]:
    for suffix, matrix_path in paths:
        if fqn.endswith(suffix):
            return f"layer_{layer_idx:03d}/{matrix_path}"
    return None


def _matrix_norm_replica_count(model: Any) -> int:
    fsdp_size = int(model.world_size)
    data_parallel_size = int(model.data_parallel_world_size)
    if fsdp_size <= 0 or data_parallel_size % fsdp_size != 0:
        raise RuntimeError(
            "Invalid FSDP topology for matrix norms: "
            f"data_parallel_size={data_parallel_size}, fsdp_size={fsdp_size}"
        )
    replica_count = data_parallel_size // fsdp_size * int(model.context_parallel_world_size)
    if dist.is_available() and dist.is_initialized():
        model_parallel_size = int(model.model_parallel_world_size)
        expected_world_size = fsdp_size * replica_count * model_parallel_size
        if expected_world_size != dist.get_world_size():
            raise RuntimeError(
                "Matrix norm topology does not match the distributed world: "
                f"expected={expected_world_size}, actual={dist.get_world_size()}"
            )
    return replica_count


def _dtensor_squared_l2_contributions(
    x: DTensor, selections: list[MatrixSlice], partitions: dict,
) -> torch.Tensor:
    """Squared l2 of this rank's part of each logical matrix in ``selections``."""
    replica_count = 1
    for mesh_dim, placement in enumerate(x.placements):
        if isinstance(placement, Replicate):
            replica_count *= x.device_mesh.size(mesh_dim)
        elif not isinstance(placement, Shard) or (
            # Slicing a packed matrix needs plain Shard offsets, not strided or custom shards.
            selections[0].dim is not None and type(placement) is not Shard
        ):
            raise RuntimeError(
                f"Unsupported DTensor placement for matrix norms: {placement}"
            )
    values = dtensor_squared_l2(x, selections, partitions)
    return values if replica_count == 1 else values / replica_count


def _layer_matrix_selections(
    layer: Any, layer_idx: int, fqn: str, shape: Any, paths: _MatrixParameterPaths,
) -> list[MatrixSlice]:
    """Logical matrices stored in one parameter: one for a dense matrix, one per expert/value for packed ones."""
    dense_path = _matrix_metric_path(layer_idx, fqn, paths)
    if _gekko_mixer(layer) is not None:
        # Gekko and Hare layers are dense (enforced in config); their paths already include the output gate.
        return [] if dense_path is None else [MatrixSlice(dense_path)]
    return matrix_slices(layer, layer_idx, fqn, shape, dense_path)


def _layer_matrix_counts(layer: Any, paths: _MatrixParameterPaths) -> Tuple[int, int]:
    """(parameters that hold logged matrices, logical matrices logged) for one decoder layer."""
    if _gekko_mixer(layer) is not None:
        return len(paths), len(paths)
    return matrix_counts(layer, len(_MATRIX_PARAMETER_PATHS))


def record_activation(layer_idx: int, x: torch.Tensor, point: str = "post_ffn") -> None:
    if _ACTIVE_COLLECTOR is not None:
        _ACTIVE_COLLECTOR.record_activation(layer_idx, x, point)


def record_query_key_stats(
    layer_idx: Optional[int], q: torch.Tensor, k: torch.Tensor, kq: Optional[torch.Tensor] = None,
) -> None:
    if _ACTIVE_COLLECTOR is not None and layer_idx is not None:
        _ACTIVE_COLLECTOR.record_query_key_stats(layer_idx, q, k, kq=kq)


def record_router_stats(
    family: str, layer_idx: int, tokens_per_route: torch.Tensor, topk_scores: torch.Tensor,
    router_bias: Optional[torch.Tensor] = None, aux_loss: Optional[torch.Tensor] = None,
) -> None:
    if _ACTIVE_COLLECTOR is not None:
        _ACTIVE_COLLECTOR.record_router_stats(family, layer_idx, tokens_per_route, topk_scores, router_bias, aux_loss)


def gekko_stats_enabled() -> bool:
    return _ACTIVE_COLLECTOR is not None and _ACTIVE_COLLECTOR.enable_gekko_stats


def record_gekko_query_key_stats(
    layer_idx: int, query: torch.Tensor, key: torch.Tensor, sca_query: torch.Tensor, sca_key_l2: Optional[torch.Tensor],
) -> None:
    if _ACTIVE_COLLECTOR is not None:
        _ACTIVE_COLLECTOR.record_gekko_query_key_stats(layer_idx, query, key, sca_query, sca_key_l2)


def record_gekko_update_ratio(layer_idx: Optional[int], ratio: torch.Tensor) -> None:
    if _ACTIVE_COLLECTOR is not None and layer_idx is not None:
        _ACTIVE_COLLECTOR.record_gekko_update_ratio(layer_idx, ratio)


def record_gekko_branches(layer_idx: int, sca: torch.Tensor, awk: torch.Tensor, output_gate: torch.Tensor) -> None:
    if _ACTIVE_COLLECTOR is not None:
        _ACTIVE_COLLECTOR.record_gekko_branches(layer_idx, sca, awk, output_gate)


def logits_stats_enabled() -> bool:
    return _ACTIVE_COLLECTOR is not None and _ACTIVE_COLLECTOR.enable_logits_stats


def record_logits(logits: torch.Tensor, targets: Optional[torch.Tensor], mask: Optional[torch.Tensor]) -> None:
    """Record logit statistics over tokens that have a target and are not masked out."""
    if not logits_stats_enabled() or targets is None:
        return
    # Diagnostics must not change tensors saved for checkpoint recomputation.
    logits = logits.detach()
    valid = targets.ne(IGNORE_INDEX)
    if mask is not None:
        valid.logical_and_(mask.to(torch.bool))
    minimums, maximums = torch.aminmax(logits, dim=-1)
    record_logits_stats(LogitsStats(
        sum=logits.sum(dim=-1).masked_fill(~valid, 0.0).sum(),
        count=valid.sum() * logits.shape[-1],
        minimum=minimums.masked_fill(~valid, float("inf")).min(),
        maximum=maximums.masked_fill(~valid, -float("inf")).max(),
    ))


def record_logits_stats(stats: LogitsStats) -> None:
    if _ACTIVE_COLLECTOR is not None:
        _ACTIVE_COLLECTOR.record_logits_stats(stats.sum, stats.count, stats.minimum, stats.maximum)


def gekko_stats_layer_ids(model: Any) -> list[int]:
    """Decoder layers that record Gekko statistics: Gekko and Hare layers, whose mixer has a working memory.

    Resolved once, when the collector is built, so a model with nothing to log fails at launch.
    """
    # Imported here: xllm.modules imports this module, so a module-level import would be circular.
    from xllm.modules.adaptive_working_memory import AdaptiveWorkingMemory

    layers = sorted(module.layer_id for module in model.modules() if isinstance(module, AdaptiveWorkingMemory))
    if not layers:
        raise ValueError("health.gekko_stats is on but the model has no Gekko or Hare layer")
    return layers


def _norm_gain_path(module_name: str) -> str:
    """The metric path of one norm module: layers.7.attention.norm -> layer_007/attention/norm."""
    parts = module_name.split(".")
    if parts[0] == "layers":
        return "/".join((f"layer_{int(parts[1]):03d}", *parts[2:]))
    return "/".join(parts[1:] if parts[0] == "output" else parts)


def norm_gain_modules(model: Any) -> Dict[str, Any]:
    """Metric path -> module for every norm in the model that has a gain.

    Resolved once, when the collector is built, so a model with nothing to log fails at launch.
    """
    # Imported here: xllm.modules imports this module, so a module-level import would be circular.
    from xllm.modules.layer_norm import GroupLayerNorm
    from xllm.modules.rms_norm import GroupRMSNorm
    from xllm.modules.timestep_decay_norm import TimestepDecayNorm

    norms: Dict[str, Any] = {}
    for name, module in model.named_modules():
        # Every norm class stores its gain as an offset from 1 and applies weight + 1.0.
        if isinstance(module, (GroupRMSNorm, GroupLayerNorm, TimestepDecayNorm)) and module.weight is not None:
            path = _norm_gain_path(name)
            if path in norms:
                raise ValueError(f"Two norms would log their gain as {path}")
            norms[path] = module
    if not norms:
        raise ValueError("health.norm_gains is on but the model has no norm with a gain")
    return norms


def _pack_extrema(values: list[torch.Tensor]) -> torch.Tensor:
    by_dtype = {}
    for index, value in enumerate(values):
        by_dtype.setdefault(value.dtype, []).append(index)
    if len(by_dtype) == 1:
        return torch.stack(values).float()

    # Mixed-dtype CUDA stacks can fall back to individual scalar copies.
    packed = values[0].new_empty(len(values), dtype=torch.float32)
    for indices in by_dtype.values():
        group = torch.stack([values[index] for index in indices]).float()
        positions = torch.tensor(indices, device=packed.device)
        packed.index_copy_(0, positions, group)
    return packed


class HealthMetricCollector:
    """Collect health summaries on sampled training steps."""

    def __init__(
        self,
        enabled: bool,
        freq: int,
        num_layers: int,
        enable_query_key_stats: bool = False,
        enable_weight_norms: bool = False,
        enable_gradient_norms: bool = False,
        enable_logits_stats: bool = False,
        gekko_stats_layers: Optional[list[int]] = None,
        norm_gains: Optional[Dict[str, Any]] = None,
        router_stats_layers: Optional[Dict[str, list[int]]] = None,
    ):
        self.enabled = enabled
        self.freq = freq
        self.num_layers = num_layers
        self.gekko_stats_layers = sorted(gekko_stats_layers or [])  # from gekko_stats_layer_ids(model)
        self.enable_gekko_stats = bool(self.gekko_stats_layers)
        self.enable_query_key_stats = enable_query_key_stats or self.enable_gekko_stats
        self.enable_weight_norms = enable_weight_norms
        self.enable_gradient_norms = enable_gradient_norms
        self.enable_logits_stats = enable_logits_stats
        self.norm_gains = norm_gains or {}  # from norm_gain_modules(model); empty when the family is off
        self.router_stats_layers = {
            family: sorted(layers) for family, layers in (router_stats_layers or {}).items()
        }
        unknown = set(self.router_stats_layers) - set(_ROUTER_FAMILIES)
        if unknown:
            raise ValueError(f"Unknown router statistics families: {sorted(unknown)}")
        self.step: Optional[int] = None
        self.recording = False
        self.decoder_layer_activation_records: Dict[str, Dict[int, _LocalStats]] = {}
        self.query_key_stats_records: Dict[int, Dict[str, _LocalStats]] = {}
        self.gekko_stats_records: Dict[int, Dict[str, _LocalStats]] = {}
        # One block per parameter: (metric names, squared l2 of each logical matrix in it, dashboard prefix).
        self.matrix_norm_blocks: List[_MatrixNormBlock] = []
        self.expected_matrix_norm_records: Optional[int] = None
        self.matrix_norm_layouts: Dict[Tuple[int, str], _MatrixNormLayout] = {}
        self.matrix_norm_names_checked = False
        self.logits_stats_record: Optional[Tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        ]] = None
        self.router_stats_records: Dict[str, Dict[int, _RouterRecord]] = {}
        self.norm_gain_records: Dict[str, _LocalStats] = {}

    def begin_step(self, step: int) -> None:
        global _ACTIVE_COLLECTOR
        self.step = step
        self.decoder_layer_activation_records = {}
        self.query_key_stats_records = {}
        self.gekko_stats_records = {}
        self.matrix_norm_blocks = []
        self.expected_matrix_norm_records = None
        self.logits_stats_record = None
        self.router_stats_records = {}
        self.norm_gain_records = {}
        self.recording = self.enabled and step % self.freq == 0
        _ACTIVE_COLLECTOR = self if self.recording else None

    def end_forward(self) -> None:
        global _ACTIVE_COLLECTOR
        _ACTIVE_COLLECTOR = None

    @staticmethod
    def _local_stats(x: torch.Tensor) -> _LocalStats:
        x = x.detach()
        min_, max_ = torch.aminmax(x)
        return x.sum(dtype=torch.float32), min_, max_, x.numel()

    @torch.no_grad()
    def record_activation(self, layer_idx: int, x: torch.Tensor, point: str = "post_ffn") -> None:
        """Record the residual stream after one sublayer: "post_attention", or "post_ffn" for the layer."""
        if not self.recording:
            return
        if point not in _ACTIVATION_POINTS:
            raise RuntimeError(f"Unknown activation point {point!r} for layer {layer_idx}")
        records = self.decoder_layer_activation_records.setdefault(point, {})
        if layer_idx in records:
            raise RuntimeError(f"Duplicate activation statistics for layer {layer_idx} ({point})")
        if x.numel() == 0:
            raise RuntimeError(f"Empty activation tensor for layer {layer_idx}")

        records[layer_idx] = self._local_stats(x)

    @torch.no_grad()
    def record_query_key_stats(
        self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, kq: Optional[torch.Tensor] = None,
    ) -> None:
        """Record Q/K; kq is softdelta's second query set and is logged as kq_stats when given."""
        if not self.recording or not self.enable_query_key_stats:
            return
        if layer_idx in self.query_key_stats_records:
            raise RuntimeError(f"Duplicate query/key statistics for layer {layer_idx}")
        tensors = {"q": q, "k": k} if kq is None else {"q": q, "k": k, "kq": kq}
        if any(x.numel() == 0 for x in tensors.values()):
            raise RuntimeError(f"Empty query/key tensor for layer {layer_idx}")
        if any(x.ndim == 0 for x in tensors.values()):
            raise RuntimeError(f"Query/key tensors must have a head dimension for layer {layer_idx}")

        layer_stats: Dict[str, _LocalStats] = {}
        for name, x in tensors.items():
            layer_stats[name] = self._local_stats(x)
            layer_stats[f"{name}_vector_l2"] = self._local_stats(
                torch.linalg.vector_norm(x.detach(), dim=-1, dtype=torch.float32)
            )
        self.query_key_stats_records[layer_idx] = layer_stats

    @torch.no_grad()
    def record_gekko_query_key_stats(
        self, layer_idx: int, query: torch.Tensor, key: torch.Tensor,
        sca_query: torch.Tensor, sca_key_l2: Optional[torch.Tensor],
    ) -> None:
        """Record Q/K; key vector norms are captured before in-place partial RoPE."""
        self.record_query_key_stats(layer_idx, query, key)
        if not self.recording or not self.enable_gekko_stats:
            return
        if layer_idx in self.gekko_stats_records:
            raise RuntimeError(f"Duplicate Gekko queries for layer {layer_idx}")
        assert sca_key_l2 is not None
        sca_query_l2 = torch.linalg.vector_norm(sca_query.detach(), dim=-1, dtype=torch.float32)
        layer_stats: Dict[str, _LocalStats] = {
            "sca_query_l2": self._local_stats(sca_query_l2),
            "sca_key_l2": self._local_stats(sca_key_l2),
        }
        # Some CP ranks have no update (for example, a single cold-start chunk).
        zero = query.new_zeros((), dtype=torch.float32)
        layer_stats["awk_update_ratio"] = (zero, zero + float("inf"), zero - float("inf"), 0)
        self.gekko_stats_records[layer_idx] = layer_stats

    @torch.no_grad()
    def record_gekko_update_ratio(self, layer_idx: int, ratio: torch.Tensor) -> None:
        if not self.recording or not self.enable_gekko_stats:
            return
        layer_stats = self.gekko_stats_records[layer_idx]
        total, minimum, maximum, count = layer_stats["awk_update_ratio"]
        update_sum, update_min, update_max, update_count = self._local_stats(ratio)
        layer_stats["awk_update_ratio"] = (
            total + update_sum, torch.minimum(minimum, update_min),
            torch.maximum(maximum, update_max), count + update_count,
        )

    @torch.no_grad()
    def record_gekko_branches(
        self, layer_idx: int, sca: torch.Tensor, awk: torch.Tensor,
        output_gate: torch.Tensor,
    ) -> None:
        if not self.recording or not self.enable_gekko_stats:
            return
        layer_stats = self.gekko_stats_records[layer_idx]
        if "output_gate" in layer_stats:
            raise RuntimeError(f"Duplicate Gekko branches for layer {layer_idx}")
        # Reduce squared coordinates globally before deriving branch RMS/energy share.
        for name, branch in (("sca_squared", sca), ("awk_squared", awk)):
            branch_squared_l2 = squared_l2(branch)
            # Only sum/count are used; avoid a full FP32 activation copy for RMS.
            layer_stats[name] = (branch_squared_l2, branch_squared_l2, branch_squared_l2, branch.numel())
        layer_stats["output_gate"] = self._local_stats(output_gate)
        for name, mask in (
            ("gate_near_zero", output_gate.detach().abs().lt(1e-3)),
        ):
            # Only sum/count are consumed for fractions, not coordinate extrema.
            count = mask.sum(dtype=torch.float32)
            layer_stats[name] = (count, count, count, mask.numel())

    def _record_fsdp2_matrix_norms(
        self,
        model: Any,
        gradient_scale: float,
    ) -> None:
        layers = getattr(model, "layers", None)
        if layers is None or len(layers) != self.num_layers:
            raise RuntimeError("FSDP2 decoder layers are unavailable for matrix norms")

        num_matrices = 0
        for layer_idx, layer in enumerate(layers):
            named_parameters = list(layer.named_parameters())
            paths = _matrix_parameter_paths(layer, [fqn for fqn, _ in named_parameters])
            num_parameters, num_logical_matrices = _layer_matrix_counts(layer, paths)
            num_matrices += num_logical_matrices
            num_layer_matrices = 0
            for fqn, weight in named_parameters:
                layout = self._matrix_norm_layout(
                    layer, layer_idx, fqn, getattr(weight, "shape", None), paths,
                )
                if not layout.selections:
                    continue
                num_layer_matrices += 1
                if not isinstance(weight, DTensor):
                    raise RuntimeError(
                        f"FSDP2 parameter is not a DTensor: layer {layer_idx}, {fqn}"
                    )

                if self.enable_weight_norms:
                    squares = _dtensor_squared_l2_contributions(
                        weight, layout.selections, layout.partitions,
                    )
                    self._add_matrix_norms("weight_norms", layout, squares)
                if self.enable_gradient_norms:
                    gradient = weight.grad
                    if not isinstance(gradient, DTensor):
                        raise RuntimeError(
                            "FSDP2 gradient is unavailable or is not a DTensor: "
                            f"layer {layer_idx}, {fqn}"
                        )
                    squares = _dtensor_squared_l2_contributions(
                        gradient, layout.selections, layout.partitions,
                    )
                    if gradient_scale != 1:
                        squares = squares / gradient_scale ** 2
                    self._add_matrix_norms("gradient_norms", layout, squares)

            if num_layer_matrices != num_parameters:
                raise RuntimeError(
                    f"Expected {num_parameters} matrix parameters for layer "
                    f"{layer_idx}, found {num_layer_matrices}"
                )

        self._check_matrix_norm_records(num_matrices)

    def _matrix_norm_layout(
        self, layer: Any, layer_idx: int, fqn: str, shape: Any, paths: _MatrixParameterPaths,
    ) -> _MatrixNormLayout:
        key = (layer_idx, fqn)
        if key not in self.matrix_norm_layouts:
            selections = _layer_matrix_selections(layer, layer_idx, fqn, shape, paths)
            parts = selections[0].path.split("/") if selections else []
            # Dashboards get statistics over the routed experts or MoVA values, not one curve each.
            routed = len(selections) > 1 and parts[-3] in ("experts", "values")
            families = ("weight_norms", "gradient_norms")
            self.matrix_norm_layouts[key] = _MatrixNormLayout(
                selections,
                {f: tuple(f"{f}/{selection.path}/l2" for selection in selections) for f in families},
                {f: "/".join([f] + parts[:-2] + parts[-1:]) if routed else None for f in families},
                {},
            )
        return self.matrix_norm_layouts[key]

    def _add_matrix_norms(self, family: str, layout: _MatrixNormLayout, squares: torch.Tensor) -> None:
        """Record one parameter's squared l2 contributions, one per logical matrix it holds."""
        names = layout.names[family]
        self.matrix_norm_blocks.append((names, squares.reshape(len(names)), layout.prefixes[family]))

    def _num_matrix_norm_records(self) -> int:
        return sum(len(names) for names, _, _ in self.matrix_norm_blocks)

    def _check_matrix_norm_records(self, num_matrices: int) -> None:
        num_enabled_norms = (
            int(self.enable_weight_norms) + int(self.enable_gradient_norms)
        )
        expected_records = num_matrices * num_enabled_norms
        if not self.matrix_norm_names_checked:  # names never change, so the first step settles it
            names = [name for block_names, _, _ in self.matrix_norm_blocks for name in block_names]
            if len(set(names)) != len(names):
                raise RuntimeError("Duplicate matrix norm metrics")
            self.matrix_norm_names_checked = True
        num_records = self._num_matrix_norm_records()
        if num_records != expected_records:
            raise RuntimeError(
                f"Expected {expected_records} matrix norm records, found {num_records}"
            )
        self.expected_matrix_norm_records = expected_records

    @torch.no_grad()
    def record_router_stats(
        self,
        family: str,
        layer_idx: int,
        tokens_per_route: torch.Tensor,
        topk_scores: torch.Tensor,
        router_bias: Optional[torch.Tensor] = None,
        aux_loss: Optional[torch.Tensor] = None,
    ) -> None:
        if not self.recording or family not in self.router_stats_layers:
            return
        records = self.router_stats_records.setdefault(family, {})
        if layer_idx in records:
            raise RuntimeError(f"Duplicate {family} router statistics for layer {layer_idx}")
        if tokens_per_route.ndim != 1 or tokens_per_route.numel() == 0:
            raise RuntimeError(
                f"Expected 1-D {family} route loads for layer {layer_idx}, "
                f"got shape {tuple(tokens_per_route.shape)}"
            )
        if topk_scores.ndim == 0 or topk_scores.numel() == 0:
            raise RuntimeError(f"Empty {family} top-k router scores for layer {layer_idx}")
        if aux_loss is not None and aux_loss.numel() != 1:
            raise RuntimeError(f"{family} auxiliary loss must be a scalar for layer {layer_idx}")

        # Renormalizing makes the entropy independent of any positive routing scale.
        scores = topk_scores.detach().double().reshape(-1, topk_scores.shape[-1])
        probabilities = scores / scores.sum(dim=-1, keepdim=True)
        entropy_sum = -(
            probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()
        ).sum()
        # The packet and bias are copies: backward all-reduces the loads and updates the bias in place.
        parts = [
            tokens_per_route.detach().to(torch.float64),
            torch.stack((entropy_sum, entropy_sum.new_tensor(float(scores.shape[0])))),
        ]
        if aux_loss is not None:
            aux = aux_loss.detach().to(torch.float64).reshape(1)
            parts.append(torch.cat((aux, aux.new_ones(1))))
        packet = torch.cat([part.to(parts[0].device) for part in parts])
        if get_model_parallel_rank() != 0:
            packet.zero_()
        is_output_rank = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        records[layer_idx] = _RouterRecord(
            packet,
            tokens_per_route.numel(),
            aux_loss is not None,
            router_bias.detach().float().clone() if router_bias is not None and is_output_rank else None,
        )

    @staticmethod
    def _router_metrics(
        names: _RouterFamily, layer_idx: int, record: _RouterRecord, values: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        layer = f"layer_{layer_idx:03d}"
        loads = values[:record.num_routes]
        entropy_sum, token_count = values[record.num_routes:record.num_routes + 2]
        # No routed tokens anywhere gives 0/0 = NaN rather than invented numbers.
        probabilities = loads / loads.sum()
        if record.num_routes > 1:
            load_entropy = -(
                probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()
            ).sum() / math.log(record.num_routes)
        else:
            load_entropy = probabilities.sum()
        metrics = {
            f"{names.utilization}/{layer}/load_max_over_mean": loads.max() / loads.mean(),
            f"{names.utilization}/{layer}/load_entropy_normalized": load_entropy,
            f"{names.utilization}/{layer}/{names.inactive_routes}": (loads == 0).sum().double(),
            f"{names.confidence}/{layer}/topk_entropy_mean": entropy_sum / token_count,
        }
        if record.has_auxiliary_loss:
            aux_sum, aux_count = values[record.num_routes + 2:record.num_routes + 4]
            metrics[f"{names.auxiliary_loss}/{layer}/value"] = aux_sum / aux_count
        if record.bias is not None:
            bias = record.bias.double()
            minimum, maximum = torch.aminmax(bias)
            metrics.update({
                f"{names.bias}/{layer}/mean": bias.mean(),
                f"{names.bias}/{layer}/rms": bias.square().mean().sqrt(),
                f"{names.bias}/{layer}/min": minimum,
                f"{names.bias}/{layer}/max": maximum,
                f"{names.bias}/{layer}/max_abs": torch.maximum(minimum.abs(), maximum.abs()),
            })
        return metrics

    @torch.no_grad()
    def record_logits_stats(
        self,
        logits_sum: torch.Tensor,
        logits_count: torch.Tensor,
        logits_minimum: torch.Tensor,
        logits_maximum: torch.Tensor,
    ) -> None:
        if not self.recording or not self.enable_logits_stats:
            return
        if self.logits_stats_record is not None:
            raise RuntimeError("Duplicate logit statistics")
        if any(value.numel() != 1 for value in (
            logits_sum, logits_count, logits_minimum, logits_maximum,
        )):
            raise RuntimeError("Logit statistics must be scalars")
        self.logits_stats_record = (
            logits_sum.detach().float(),
            logits_count.detach().double(),
            logits_minimum.detach().float(),
            logits_maximum.detach().float(),
        )

    @torch.no_grad()
    def record_matrix_norms(self, model: Any, gradient_scale: float = 1.0) -> None:
        if not self.recording or not (
            self.enable_weight_norms or self.enable_gradient_norms
        ):
            return
        if self.enable_gradient_norms and (
            gradient_scale <= 0.0 or not math.isfinite(gradient_scale)
        ):
            raise ValueError(f"gradient_scale must be finite and positive, got {gradient_scale}")
        if self.matrix_norm_blocks:
            raise RuntimeError("Duplicate matrix norm records")

        handles = getattr(model, "_all_handles", None)
        if handles is None:
            self._record_fsdp2_matrix_norms(model, gradient_scale)
            return

        replica_count = float(_matrix_norm_replica_count(model))
        gradient_squared_l2_divisor = replica_count * gradient_scale ** 2
        num_matrices = 0
        seen_layers = set()
        for handle in handles:
            module = getattr(handle, "_fully_sharded_module", None)
            layer_idx = getattr(module, "layer_id", None)
            if layer_idx is None:
                continue
            layer_idx = int(layer_idx)
            if layer_idx in seen_layers:
                raise RuntimeError(f"Duplicate FSDP1 decoder layer {layer_idx}")
            seen_layers.add(layer_idx)

            flat_param = handle.flat_param
            fqns = getattr(flat_param, "_fqns", None)
            shard_infos = getattr(flat_param, "_shard_param_infos", None)
            if fqns is None or shard_infos is None or len(fqns) != len(shard_infos):
                raise RuntimeError(
                    f"FSDP1 parameter shard metadata is unavailable for layer {layer_idx}"
                )
            paths = _matrix_parameter_paths(module, list(fqns))
            num_parameters, num_logical_matrices = _layer_matrix_counts(module, paths)
            num_matrices += num_logical_matrices
            shapes = getattr(flat_param, "_shapes", None)
            if shapes is None or len(shapes) != len(fqns):
                raise RuntimeError(
                    f"FSDP1 parameter shape metadata is unavailable for layer {layer_idx}"
                )
            weight_shard = getattr(flat_param, "_local_shard", None)
            if self.enable_weight_norms and weight_shard is None:
                raise RuntimeError(
                    f"FSDP1 local parameter shard is unavailable for layer {layer_idx}"
                )
            weight_shard = (
                None if weight_shard is None else weight_shard.detach().reshape(-1)
            )
            gradient_shard = flat_param.grad
            if self.enable_gradient_norms and gradient_shard is None:
                raise RuntimeError(
                    f"FSDP1 gradient shard is unavailable for layer {layer_idx}"
                )
            gradient_shard = (
                None if gradient_shard is None else gradient_shard.detach().reshape(-1)
            )

            def local_squared_l2(
                shard: torch.Tensor,
                shard_info: Any,
                shape: Any,
                selection: MatrixSlice,
            ) -> torch.Tensor:
                if not shard_info.in_shard:
                    return shard.new_zeros((), dtype=torch.float32)
                start = int(shard_info.offset_in_shard)
                end = start + int(shard_info.numel_in_shard)
                if start < 0 or end > shard.numel():
                    raise RuntimeError(
                        f"FSDP1 shard metadata points outside layer {layer_idx}: "
                        f"[{start}, {end}) vs {shard.numel()}"
                    )
                # A packed slice is located by where this fragment starts inside its parameter.
                param_offset = (
                    int(shard_info.intra_param_start_idx) if selection.dim is not None else 0
                )
                return flat_slice_squared_l2(shard[start:end], param_offset, shape, selection)

            num_layer_matrices = 0
            for fqn, shard_info, shape in zip(fqns, shard_infos, shapes):
                layout = self._matrix_norm_layout(module, layer_idx, fqn, shape, paths)
                if not layout.selections:
                    continue
                num_layer_matrices += 1

                if self.enable_weight_norms:
                    assert weight_shard is not None
                    squares = torch.stack([
                        local_squared_l2(weight_shard, shard_info, shape, selection)
                        for selection in layout.selections
                    ])
                    self._add_matrix_norms(
                        "weight_norms", layout,
                        squares if replica_count == 1 else squares / replica_count,
                    )
                if self.enable_gradient_norms:
                    assert gradient_shard is not None
                    squares = torch.stack([
                        local_squared_l2(gradient_shard, shard_info, shape, selection)
                        for selection in layout.selections
                    ])
                    self._add_matrix_norms(
                        "gradient_norms", layout,
                        squares if gradient_squared_l2_divisor == 1
                        else squares / gradient_squared_l2_divisor,
                    )

            if num_layer_matrices != num_parameters:
                raise RuntimeError(
                    f"Expected {num_parameters} matrix parameters for layer "
                    f"{layer_idx}, found {num_layer_matrices}"
                )

        if seen_layers != set(range(self.num_layers)):
            raise RuntimeError(
                f"Expected FSDP1 decoder layers 0..{self.num_layers - 1}, "
                f"found {sorted(seen_layers)}"
            )
        self._check_matrix_norm_records(num_matrices)

    @torch.no_grad()
    def record_norm_gains(self) -> None:
        """Record every norm gain: one value per channel, so summarise each as RMS and extrema."""
        if not self.recording or not self.norm_gains:
            return
        if self.norm_gain_records:
            raise RuntimeError("Duplicate norm gain records")
        for path, module in self.norm_gains.items():
            weight = module.weight
            # Each rank holds a shard; its sum of squares and count inflate together under
            # replication, so their ratio, and the extrema, survive the packed reductions exactly.
            gains = (weight.to_local() if isinstance(weight, DTensor) else weight).detach().float() + 1.0
            empty = gains.new_tensor(float("inf"))  # a rank with no elements of this gain
            minimum, maximum = torch.aminmax(gains) if gains.numel() else (empty, -empty)
            self.norm_gain_records[path] = (gains.square().sum(), minimum, maximum, gains.numel())

    def _clear_records(self) -> None:
        self.decoder_layer_activation_records = {}
        self.query_key_stats_records = {}
        self.gekko_stats_records = {}
        self.matrix_norm_blocks = []
        self.expected_matrix_norm_records = None
        self.logits_stats_record = None
        self.router_stats_records = {}
        self.norm_gain_records = {}

    @staticmethod
    def _packed_norm_summaries(
        blocks: list[Tuple[Tuple[str, ...], Optional[str]]], norms: torch.Tensor,
    ) -> Dict[str, float]:
        """Mean/min/max/std over the experts or values of each packed parameter, in one transfer."""
        stats, prefixes, offset = [], [], 0
        for names, prefix in blocks:
            if prefix is not None:
                block = norms[offset:offset + len(names)]
                stats.append(torch.stack((block.mean(), block.min(), block.max(), block.std())))
                prefixes.append(prefix)
            offset += len(names)
        if not stats:
            return {}
        values = torch.stack(stats).cpu().tolist()
        return {
            f"{prefix}/l2_{name}": value
            for prefix, row in zip(prefixes, values)
            for name, value in zip(("mean", "min", "max", "std"), row)
        }

    def flush(self, mlogger: "MetricLogger", step: int) -> None:
        if not self.recording:
            return

        self.recording = False
        layers = list(range(self.num_layers))
        problems = []
        if step != self.step:
            problems.append(f"Recorded step {self.step} but flushed at step {step}")
        activation_points = []
        for point in _ACTIVATION_POINTS:
            recorded = sorted(self.decoder_layer_activation_records.get(point, {}))
            if recorded == layers:
                activation_points.append(point)
            elif recorded or point == _REQUIRED_ACTIVATION_POINT:
                problems.append(
                    f"Expected {self.num_layers} activation records ({point}) at step {self.step}, "
                    f"got layers {recorded} at step {step}"
                )
        if self.enable_query_key_stats and sorted(self.query_key_stats_records) != layers:
            problems.append(
                f"Expected {self.num_layers} query/key records at step {self.step}, "
                f"got layers {sorted(self.query_key_stats_records)} at step {step}"
            )
        elif self.enable_query_key_stats:
            # kq is presence-driven; every rank packs the same layout only if every layer agrees.
            with_kq = [i for i in layers if "kq" in self.query_key_stats_records[i]]
            if with_kq and len(with_kq) != len(layers):
                problems.append(
                    f"Second-query (kq) records at step {step} cover layers {with_kq} only"
                )
        if self.enable_logits_stats and self.logits_stats_record is None:
            problems.append(f"Missing logit statistics at step {step}")
        if self.norm_gains and not self.norm_gain_records:
            problems.append(f"Missing norm gain records at step {step}")
        if (self.enable_weight_norms or self.enable_gradient_norms) and (
            self.expected_matrix_norm_records is None
            or self._num_matrix_norm_records() != self.expected_matrix_norm_records
        ):
            problems.append(
                f"Expected {self.expected_matrix_norm_records} matrix norm records "
                f"at step {self.step}, "
                f"got {self._num_matrix_norm_records()} records at step {step}"
            )
        if self.enable_gekko_stats:
            if sorted(self.gekko_stats_records) != self.gekko_stats_layers:
                problems.append(f"Missing Gekko statistics at step {step}")
            else:
                problems.extend(
                    f"Missing Gekko branch statistics for layer {layer_idx}"
                    for layer_idx in self.gekko_stats_layers
                    if "output_gate" not in self.gekko_stats_records[layer_idx]
                )

        for family, expected in self.router_stats_layers.items():
            records = self.router_stats_records.get(family, {})
            if sorted(records) != expected:
                problems.append(
                    f"Expected {family} router statistics for layers {expected} at step {self.step}, "
                    f"got layers {sorted(records)} at step {step}"
                )
            elif len({record.has_auxiliary_loss for record in records.values()}) > 1:
                # The aux loss rides in the shared packet, so every layer must agree on it.
                problems.append(f"{family} auxiliary loss recorded for only some layers at step {step}")

        # Every rank must skip together, or the reductions below would hang.
        skip_step = bool(problems)
        if dist.is_available() and dist.is_initialized():
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available() else torch.device("cpu")
            )
            invalid = torch.tensor([float(skip_step)], device=device)
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
            skip_step = invalid.item() > 0
        if skip_step:
            for problem in problems:
                logger.warning(f"Skipping health metrics: {problem}")
            if not problems:
                logger.warning(
                    f"Skipping health metrics at step {step}: another rank reported a problem"
                )
            self._clear_records()
            return

        entries = []
        for layer_idx in layers:
            layer = f"layer_{layer_idx:03d}"
            for point in activation_points:
                entries.append((
                    f"activation_stats/{layer}/{point}",
                    ("mean", "min", "max"),
                    self.decoder_layer_activation_records[point][layer_idx],
                ))
            if self.enable_query_key_stats:
                qk_stats = self.query_key_stats_records[layer_idx]
                for name in ("q", "k", *(("kq",) if "kq" in qk_stats else ())):
                    prefix = f"{name}_stats/{layer}"
                    entries.append((prefix, ("mean", "min", "max"), qk_stats[name]))
                    entries.append((
                        prefix,
                        ("vector_l2_mean", "vector_l2_min", "vector_l2_max"),
                        qk_stats[f"{name}_vector_l2"],
                    ))

        if self.enable_gekko_stats:
            for layer_idx in self.gekko_stats_layers:
                layer_stats = self.gekko_stats_records[layer_idx]
                for name, stats in layer_stats.items():
                    entries.append((
                        f"gekko_stats/layer_{layer_idx:03d}/{name}",
                        ("mean", "min", "max"), stats,
                    ))

        norm_gains = [(f"norm_gains/{path}", stats) for path, stats in self.norm_gain_records.items()]
        entries.extend((prefix, ("rms", "min", "max"), stats) for prefix, stats in norm_gains)
        sums = torch.stack([stats[0] for _, _, stats in entries]).double()
        counts = torch.tensor(
            [stats[3] for _, _, stats in entries],
            dtype=torch.float64,
            device=sums.device,
        )
        logits_index = None
        logits_extrema = None
        if self.logits_stats_record is not None:
            logits_index = len(entries)
            logits_sum, logits_count, logits_minimum, logits_maximum = (
                self.logits_stats_record
            )
            sums = torch.cat((sums, logits_sum.reshape(1).double()))
            counts = torch.cat((counts, logits_count.reshape(1)))
            logits_extrema = logits_minimum, logits_maximum
        # Every rank records the same parameters in the same order, so blocks pack identically.
        matrix_blocks = [(names, prefix) for names, _, prefix in self.matrix_norm_blocks]
        matrix_squared_l2_start = sums.numel()
        if matrix_blocks:
            matrix_squared_l2_values = torch.cat(
                [squares for _, squares, _ in self.matrix_norm_blocks]
            ).double()
            sums = torch.cat((sums, matrix_squared_l2_values))
        router_start = sums.numel()
        router_records = [
            (family, layer_idx, self.router_stats_records[family][layer_idx])
            for family in sorted(self.router_stats_layers)
            for layer_idx in self.router_stats_layers[family]
        ]
        if router_records:
            sums = torch.cat((sums, *(record.packet.to(sums.device) for _, _, record in router_records)))
        num_sum_values = sums.numel()
        sum_packet = torch.cat((sums, counts))
        mins = _pack_extrema([stats[1] for _, _, stats in entries])
        maxs = _pack_extrema([stats[2] for _, _, stats in entries])
        if logits_extrema is not None:
            logits_minimum, logits_maximum = logits_extrema
            mins = torch.cat((mins, logits_minimum.reshape(1)))
            maxs = torch.cat((maxs, logits_maximum.reshape(1)))
        self._clear_records()

        if dist.is_available() and dist.is_initialized():
            dist.reduce(sum_packet, dst=0, op=dist.ReduceOp.SUM)
            dist.reduce(mins, dst=0, op=dist.ReduceOp.MIN)
            dist.reduce(maxs, dst=0, op=dist.ReduceOp.MAX)
            if dist.get_rank() != 0:
                return

        reduced_sums = sum_packet[:num_sum_values]
        reduced_counts = sum_packet[num_sum_values:]
        num_stat_entries = len(entries)
        means = reduced_sums[:num_stat_entries] / reduced_counts[:num_stat_entries]
        values = torch.stack((
            means.float(), mins[:num_stat_entries], maxs[:num_stat_entries],
        ), dim=1).cpu().tolist()
        metrics = {}
        for (prefix, names, _), stats in zip(entries, values):
            metrics.update({
                f"{prefix}/{name}": value for name, value in zip(names, stats)
            })
        if self.enable_gekko_stats:
            entry_counts = dict(zip(
                (prefix for prefix, _, _ in entries),
                reduced_counts[:num_stat_entries].cpu().tolist(),
            ))
            for layer_idx in self.gekko_stats_layers:
                prefix = f"gekko_stats/layer_{layer_idx:03d}"
                sca_squared = metrics[f"{prefix}/sca_squared/mean"]
                awk_squared = metrics[f"{prefix}/awk_squared/mean"]
                metrics[f"{prefix}/sca_rms"] = math.sqrt(sca_squared)
                metrics[f"{prefix}/awk_rms"] = math.sqrt(awk_squared)
                total_energy = sca_squared + awk_squared
                metrics[f"{prefix}/awk_energy_fraction"] = (
                    awk_squared / total_energy if total_energy > 0 else float("nan")
                )
                for name in ("sca_squared", "awk_squared", "gate_near_zero"):
                    for stat in ("min", "max"):
                        del metrics[f"{prefix}/{name}/{stat}"]
                del metrics[f"{prefix}/sca_squared/mean"], metrics[f"{prefix}/awk_squared/mean"]
                metrics[f"{prefix}/output_gate/near_zero_fraction"] = metrics.pop(f"{prefix}/gate_near_zero/mean")
                ratio_count = entry_counts[f"{prefix}/awk_update_ratio"]
                metrics[f"{prefix}/awk_update_ratio/count"] = ratio_count
                if ratio_count == 0:
                    for stat in ("mean", "min", "max"):
                        metrics[f"{prefix}/awk_update_ratio/{stat}"] = float("nan")

        for prefix, _ in norm_gains:  # the entry packed squares, so its mean is still to be rooted
            metrics[f"{prefix}/rms"] = math.sqrt(max(metrics[f"{prefix}/rms"], 0.0))

        if logits_index is not None:
            logit_sum, logit_count, logit_minimum, logit_maximum = torch.stack((
                reduced_sums[logits_index], reduced_counts[logits_index],
                mins[logits_index], maxs[logits_index],
            )).cpu().tolist()
            if logit_count <= 0:
                logger.warning(f"No valid logits at step {step}; logging NaN logit statistics")
                logit_sum = logit_minimum = logit_maximum = float("nan")
                logit_count = 1.0
            metrics["logits_stats/mean"] = logit_sum / logit_count
            metrics["logits_stats/min"] = logit_minimum
            metrics["logits_stats/max"] = logit_maximum
        dashboard_metrics = None
        if matrix_blocks:
            norms = reduced_sums[matrix_squared_l2_start:router_start].clamp_min(0).sqrt()
            metrics.update(zip(
                (name for names, _ in matrix_blocks for name in names), norms.cpu().tolist(),
            ))
            summaries = self._packed_norm_summaries(matrix_blocks, norms)
            if summaries:
                # Per-expert / per-value norms go to the jsonl only; dashboards get their statistics.
                packed = {name for names, prefix in matrix_blocks if prefix is not None for name in names}
                dashboard_metrics = {k: v for k, v in metrics.items() if k not in packed}
                dashboard_metrics.update(summaries)
        if router_records:
            router_metrics = {}
            offset = router_start
            for family, layer_idx, record in router_records:
                end = offset + record.packet.numel()
                router_metrics.update(self._router_metrics(
                    _ROUTER_FAMILIES[family], layer_idx, record, reduced_sums[offset:end],
                ))
                offset = end
            values = torch.stack(list(router_metrics.values())).cpu().tolist()
            metrics.update(zip(router_metrics, values))
            if dashboard_metrics is not None:
                dashboard_metrics.update(zip(router_metrics, values))
        if dashboard_metrics is None:
            mlogger.log(metrics, step)
        else:
            mlogger.log(metrics, step, dashboard_metrics=dashboard_metrics)
