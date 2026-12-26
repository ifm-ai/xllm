import pytest
import torch

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def rel_err(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def assert_grads_close(actual, expected, rtol=1e-2):
    for grad, ref in zip(actual, expected, strict=True):
        err = rel_err(grad, ref)
        assert err < rtol, f"err={err:.3g}, limit={rtol:.3g}"
