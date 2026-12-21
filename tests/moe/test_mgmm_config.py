"""Unit tests for grouped GEMM backend config, legacy checkpoint migration, and cuBLASLt version guard."""
import importlib.util
import json
import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

# Allow running on CPU-only hosts where native GPU extensions are not installed.
_MISSING = {
    pkg for pkg in ("xllm_extension", "triton", "flash_attn_2_cuda", "fla")
    if pkg not in sys.modules and importlib.util.find_spec(pkg) is None
}
for _name in (
    "xllm_extension", "xllm_extension.ops", "triton", "triton.language", "flash_attn_2_cuda",
    "fla", "fla.ops", "fla.ops.utils", "fla.modules", "fla.modules.conv", "fla.modules.conv.triton",
):
    if _name.split(".")[0] in _MISSING:
        sys.modules.setdefault(_name, MagicMock())

from xllm.config import ModelConf  # noqa: E402
from xllm.modules.fused_ops.mgmm import torch_mgmm  # noqa: E402
from xllm.modules.fused_ops.mgmm.multi_group_matmul import multi_group_matmul_fwd  # noqa: E402
import xllm.reloading as reloading  # noqa: E402


def test_model_conf_defaults_and_rejects_te():
    cfg = ModelConf()
    assert cfg.moe_expert_backend == "torch"
    assert cfg.mova_backend == "torch"

    with pytest.raises(AssertionError):
        ModelConf(moe_expert_backend="te")
    with pytest.raises(AssertionError):
        ModelConf(mova_backend="te")


def test_multi_group_matmul_rejects_te():
    x = torch.zeros(4, 8)
    w = torch.zeros(2, 8, 8)
    with pytest.raises(ValueError, match="Unknown backend: te"):
        multi_group_matmul_fwd(x, w, [2, 2], True, "te")


def test_legacy_te_checkpoint_reloads_as_torch(tmp_path, monkeypatch):
    tok_path = tmp_path / "tokenizer"
    tok_path.mkdir()
    model_dict = ModelConf(vocab_size=32).to_dict()
    model_dict["moe_expert_backend"] = "te"
    model_dict["mova_backend"] = "te"
    cfg = {
        "model_parallel_size": 1,
        "context_parallel_size": 1,
        "slurm": {"world_size": 1},
        "tokenizer": {"path": str(tok_path), "type": "huggingface"},
        "model": model_dict,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(reloading, "build_tokenizer", lambda cfg: SimpleNamespace(vocab_size=32))

    _, _, model_cfg = reloading.reload_config_and_tokenizer(tmp_path)
    assert model_cfg.moe_expert_backend == "torch"
    assert model_cfg.mova_backend == "torch"


@pytest.mark.parametrize(
    "version,expected,expect_warn",
    [
        ((13, 10, 0), True, False),
        ((13, 8, 1), True, False),
        ((13, 3, 0), True, False),
        ((13, 6, 9), True, False),
        ((13, 7, 0), False, True),
        ((13, 8, 0), False, True),
        ((12, 8, 4), False, False),
        (None, False, False),
    ],
)
def test_enable_cublaslt_grouped_gemm_version_guard(monkeypatch, caplog, version, expected, expect_warn):
    if not hasattr(torch._C, "_set_cublaslt_prefer_grouped_gemm"):
        pytest.skip("PyTorch build does not expose prefer_cublaslt_grouped_gemm")

    prev_configured = torch_mgmm._CUBLASLT_CONFIGURED
    prev_flag = torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
    try:
        torch_mgmm._CUBLASLT_CONFIGURED = False
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = False
        monkeypatch.setattr(torch_mgmm, "_cublaslt_version", lambda: version)

        with caplog.at_level(logging.WARNING):
            result = torch_mgmm.enable_cublaslt_grouped_gemm()

        assert result is expected
        assert torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm is expected
        if expect_warn:
            assert "corruption bug" in caplog.text
        else:
            assert "corruption bug" not in caplog.text
    finally:
        torch_mgmm._CUBLASLT_CONFIGURED = prev_configured
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = prev_flag
