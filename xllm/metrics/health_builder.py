"""Builds the health collector for a model.

Apart from health.py: model code imports that module for its hooks, and this one imports model code.
"""
from typing import Any

from xllm.config import HealthConf
from xllm.metrics.health import HealthMetricCollector, norm_gain_modules
from xllm.modules.adaptive_working_memory import AdaptiveWorkingMemory
from xllm.modules.moe import moe_layer_ids, mova_layer_ids


def gekko_stats_layer_ids(model: Any) -> list[int]:
    """Decoder layers that record Gekko statistics: Gekko and Hare layers, whose mixer has a working memory."""
    layers = sorted(module.layer_id for module in model.modules() if isinstance(module, AdaptiveWorkingMemory))
    if not layers:
        raise ValueError("health.gekko_stats is on but the model has no Gekko or Hare layer")
    return layers


def build_health_collector(cfg: HealthConf, model: Any, num_layers: int, enabled: bool) -> HealthMetricCollector:
    """The collector of a training run.

    What a family needs from the model is resolved here, once, so a model it cannot log fails at launch.
    """
    if not enabled:
        return HealthMetricCollector(enabled=False, freq=cfg.log_freq, num_layers=num_layers)
    router_stats_layers = {}
    if cfg.moe_stats:
        router_stats_layers["moe"] = moe_layer_ids(model)
    if cfg.mova_stats:
        router_stats_layers["mova"] = mova_layer_ids(model)
    return HealthMetricCollector(
        enabled=True,
        freq=cfg.log_freq,
        num_layers=num_layers,
        enable_query_key_stats=cfg.query_key_stats,
        enable_weight_norms=cfg.weight_norms,
        enable_gradient_norms=cfg.gradient_norms,
        enable_logits_stats=cfg.logits_stats,
        gekko_stats_layers=gekko_stats_layer_ids(model) if cfg.gekko_stats else None,
        norm_gains=norm_gain_modules(model) if cfg.norm_gains else None,
        router_stats_layers=router_stats_layers,
    )
