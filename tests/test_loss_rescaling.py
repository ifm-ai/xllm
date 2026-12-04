"""Regression tests for dynamic loss scaling and gradient unscaling."""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from xllm.optim import update_loss_scale_and_unscale_grads

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _DummyState:
    scale: float
    scale_updates: int = 0


def _build_small_grad_model() -> tuple[torch.nn.Linear, torch.Tensor, torch.Tensor, float]:
    model = torch.nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    x = torch.tensor([[0.01, 0.01, 0.01, 0.01]])
    model.zero_grad()
    model(x).sum().backward()
    g_true = model.weight.grad.detach().clone()
    true_norm = g_true.norm().item()
    assert true_norm == pytest.approx(0.02, rel=1e-6)
    return model, x, g_true, true_norm


def test_scale_up_unscales_with_backward_scale_and_persists_next_scale():
    model, x, g_true, true_norm = _build_small_grad_model()
    state = _DummyState(scale=2.0)

    # Backward runs with scale=2.0 -> scaled grad_norm = 0.04 < 0.05 triggers growth to 4.0
    model.zero_grad()
    (state.scale * model(x).sum()).backward()
    scaled_norm = model.weight.grad.norm().item()
    assert scaled_norm == pytest.approx(0.04, rel=1e-6)

    overflow, unscaled_norm = update_loss_scale_and_unscale_grads(
        model=model,
        state=state,
        grad_norm=scaled_norm,
        loss_rescaling=True,
    )

    assert overflow is False
    assert torch.allclose(model.weight.grad, g_true, atol=1e-7)
    assert unscaled_norm == pytest.approx(true_norm, rel=1e-6)
    assert state.scale == 4.0
    assert state.scale_updates == 1


def test_scale_up_respects_max_scale_cap():
    model, x, g_true, true_norm = _build_small_grad_model()
    state = _DummyState(scale=4096.0)
    model.zero_grad()
    (state.scale * model(x).sum()).backward()
    # Force scaled norm below 0.05 to verify cap at 4096
    overflow, unscaled_norm = update_loss_scale_and_unscale_grads(
        model=model,
        state=state,
        grad_norm=0.04,
        loss_rescaling=True,
    )
    assert overflow is False
    assert torch.allclose(model.weight.grad, g_true, atol=1e-7)
    assert unscaled_norm == pytest.approx(0.04 / 4096.0, rel=1e-6)
    assert state.scale == 4096.0
    assert state.scale_updates == 0


@pytest.mark.parametrize("bad_norm", [501.0, float("inf"), float("nan")])
def test_overflow_halves_scale_and_skips_unscale(bad_norm: float):
    model, x, _, _ = _build_small_grad_model()
    state = _DummyState(scale=4.0)
    model.zero_grad()
    (state.scale * model(x).sum()).backward()
    before_grad = model.weight.grad.detach().clone()

    overflow, _ = update_loss_scale_and_unscale_grads(
        model=model,
        state=state,
        grad_norm=bad_norm,
        loss_rescaling=True,
    )
    assert overflow is True
    assert state.scale == 2.0
    assert state.scale_updates == 1
    assert torch.equal(model.weight.grad, before_grad)


def test_overflow_below_min_scale_raises():
    model, _, _, _ = _build_small_grad_model()
    state = _DummyState(scale=0.15)
    with pytest.raises(FloatingPointError, match="Minimum loss scale reached"):
        update_loss_scale_and_unscale_grads(
            model=model,
            state=state,
            grad_norm=600.0,
            loss_rescaling=True,
        )


def test_disabled_loss_rescaling_preserves_gradients_and_asserts_unit_scale():
    model, x, g_true, true_norm = _build_small_grad_model()
    state = _DummyState(scale=1.0)
    model.zero_grad()
    model(x).sum().backward()
    overflow, unscaled_norm = update_loss_scale_and_unscale_grads(
        model=model,
        state=state,
        grad_norm=true_norm,
        loss_rescaling=False,
    )
    assert overflow is False
    assert torch.allclose(model.weight.grad, g_true, atol=1e-7)
    assert unscaled_norm == pytest.approx(true_norm, rel=1e-6)

    with pytest.raises(AssertionError):
        update_loss_scale_and_unscale_grads(
            model=model,
            state=_DummyState(scale=2.0),
            grad_norm=true_norm,
            loss_rescaling=False,
        )


def test_train_delegates_to_update_loss_scale_and_unscale_grads():
    train_src = (REPO_ROOT / "train.py").read_text(encoding="utf-8")
    assert "update_loss_scale_and_unscale_grads(" in train_src
    assert "grad_norms.append(unscaled_grad_norm)" in train_src
    assert '"g_norm": unscaled_grad_norm' in train_src
    assert "rescale_grads(" not in train_src
