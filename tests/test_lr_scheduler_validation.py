import math
from types import SimpleNamespace

import pytest
import torch

from xllm.optim.lr_scheduler import (
    build_lr_fn,
    build_lr_scheduler,
    lr_constant,
    lr_cosine,
    lr_linear,
    lr_wsd,
)


TOTAL_STEPS = 1000
WARMUP = 100
DECAY_DURATION = 200
CHECK_STEPS = [
    0,
    1,
    WARMUP - 1,
    WARMUP,
    WARMUP + 1,
    TOTAL_STEPS - DECAY_DURATION,
    TOTAL_STEPS - DECAY_DURATION + 1,
    TOTAL_STEPS - 1,
    TOTAL_STEPS,
    TOTAL_STEPS + 1,
]


def make_cfg(**overrides):
    values = dict(
        scheduler="wsd",
        warmup=WARMUP,
        cycles=0.5,
        lr_init_ratio=0.01,
        lr_end_ratio=0.1,
        wsd_decay_duration_steps=DECAY_DURATION,
        wsd_decay_style="cosine",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_optimizer(lr: float = 1.0):
    param = torch.zeros(1, requires_grad=True)
    return torch.optim.SGD([param], lr=lr)


def test_wsd_invalid_decay_style_raises_at_build_time():
    cfg = make_cfg(wsd_decay_style="cosin")
    with pytest.raises(ValueError, match="Unknown WSD decay style"):
        build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    with pytest.raises(ValueError, match="Unknown WSD decay style"):
        build_lr_scheduler(make_optimizer(), cfg, total_steps=TOTAL_STEPS)


def test_wsd_warmup_overlapping_decay_raises_at_build_time():
    # Decay starts at step 800, so a warmup of 850 overlaps the decay window.
    cfg = make_cfg(warmup=850)
    with pytest.raises(ValueError, match="before the end of warm-up"):
        build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    with pytest.raises(ValueError, match="before the end of warm-up"):
        build_lr_scheduler(make_optimizer(), cfg, total_steps=TOTAL_STEPS)


def test_wsd_warmup_equal_to_decay_start_builds():
    # warmup == step_to_decay is the boundary the guard allows.
    cfg = make_cfg(warmup=TOTAL_STEPS - DECAY_DURATION)
    lr_fn = build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    assert lr_fn(TOTAL_STEPS - DECAY_DURATION) == pytest.approx(1.0)


def test_unknown_scheduler_raises_not_implemented():
    cfg = make_cfg(scheduler="sqrt")
    with pytest.raises(NotImplementedError, match="Unknown scheduler"):
        build_lr_fn(cfg, total_steps=TOTAL_STEPS)


@pytest.mark.parametrize("decay_style", ["cosine", "linear"])
def test_wsd_build_matches_lr_wsd_formula(decay_style):
    cfg = make_cfg(wsd_decay_style=decay_style)
    lr_fn = build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    for step in CHECK_STEPS:
        expected = lr_wsd(
            step,
            warmup=cfg.warmup,
            total_steps=TOTAL_STEPS,
            wsd_decay_duration_steps=cfg.wsd_decay_duration_steps,
            wsd_decay_style=decay_style,
            cycles=cfg.cycles,
            init_ratio=cfg.lr_init_ratio,
            end_ratio=cfg.lr_end_ratio,
        )
        assert lr_fn(step) == pytest.approx(expected)


def test_linear_build_matches_lr_linear_formula():
    cfg = make_cfg(scheduler="linear")
    lr_fn = build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    for step in CHECK_STEPS:
        expected = lr_linear(
            step,
            warmup=cfg.warmup,
            total_steps=TOTAL_STEPS,
            init_ratio=cfg.lr_init_ratio,
            end_ratio=cfg.lr_end_ratio,
        )
        assert lr_fn(step) == pytest.approx(expected)


def test_constant_build_matches_lr_constant_formula():
    cfg = make_cfg(scheduler="constant")
    lr_fn = build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    for step in CHECK_STEPS:
        expected = lr_constant(
            step,
            warmup=cfg.warmup,
            init_ratio=cfg.lr_init_ratio,
        )
        assert lr_fn(step) == pytest.approx(expected)


def test_cosine_build_matches_lr_cosine_formula():
    cfg = make_cfg(scheduler="cosine")
    lr_fn = build_lr_fn(cfg, total_steps=TOTAL_STEPS)
    for step in CHECK_STEPS:
        expected = lr_cosine(
            step,
            warmup=cfg.warmup,
            total_steps=TOTAL_STEPS,
            cycles=cfg.cycles,
            init_ratio=cfg.lr_init_ratio,
            end_ratio=cfg.lr_end_ratio,
        )
        assert lr_fn(step) == pytest.approx(expected)


def test_build_lr_scheduler_sets_initial_lr_from_warmup():
    cfg = make_cfg()
    base_lr = 1.0
    optimizer = make_optimizer(lr=base_lr)
    build_lr_scheduler(optimizer, cfg, total_steps=TOTAL_STEPS)
    expected_ratio = cfg.lr_init_ratio  # lr_wsd at step 0
    assert optimizer.param_groups[0]["lr"] == pytest.approx(base_lr * expected_ratio)
