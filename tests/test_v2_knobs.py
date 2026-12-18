"""CPU unit tests for v2 causal knobs: init_std and freeze_preln_gains.

Runnable via pytest (`PYTHONPATH=. pytest -q tests/test_v2_knobs.py`) or standalone
(`PYTHONNOUSERSITE=1 PYTHONPATH=. python3 tests/test_v2_knobs.py`).
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

import scripts.v2_train_entrypoint as ep
from xllm.config import AdamWConf, AdamWRoleConf, ModelConf, MuonConf, OptimConf
from xllm.models.transformer import Transformer
from xllm.optim import build_optimizer
from xllm.optim.muon import build_muon
from xllm.optim.muon_spec import split_muon_params


_MODEL_BASE = dict(
    arch="transformer",
    ddp_backend="fsdp2",
    model_dim=64,
    num_layers=2,
    num_heads=4,
    num_kv_heads=4,
    head_dim=16,
    v_head_dim=16,
    ffn_hidden_dim=128,
    vocab_size=32,
    init_mode="gaussian",
    init_embed_std=0.051,
    init_logits_std=0.051,
    apply_rmsnorm=True,
    qknorm=True,
    swiglu=True,
)


class _OneRankMesh:
    ndim = 1

    def get_group(self):
        return None

    def size(self):
        return 1

    def get_local_rank(self):
        return 0


def _build_transformer(**overrides) -> Transformer:
    torch.manual_seed(0)
    cfg = ModelConf(**(_MODEL_BASE | overrides))
    return Transformer(cfg, SimpleNamespace(bos_id=1, eos_id=2, pad_id=0))


@contextlib.contextmanager
def _cpu_empty_patch():
    real_empty = torch.empty

    def _empty(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    with mock.patch.object(torch, "empty", side_effect=_empty):
        yield


def test_init_std_scales_body_weights_and_preserves_embed_logits() -> None:
    """--model.init_std scales all body projection matrices while keeping embed/logits stds fixed."""
    m_small = _build_transformer(init_std=0.01)
    m_large = _build_transformer(init_std=0.20)
    m_default = _build_transformer(init_std=None)

    def _body_stds(model: Transformer) -> dict[str, float]:
        out: dict[str, float] = {}
        for i, layer in enumerate(model.layers):
            for name, param in (
                (f"L{i}.wq", layer.attention.wq.weight),
                (f"L{i}.wk", layer.attention.wk.weight),
                (f"L{i}.wv", layer.attention.wv.weight),
                (f"L{i}.wo", layer.attention.wo.weight),
                (f"L{i}.fc1", layer.nffn.fc1.weight),
                (f"L{i}.fc2", layer.nffn.fc2.weight),
                (f"L{i}.fc3", layer.nffn.fc3.weight),
            ):
                out[name] = float(param.detach().std().item())
        return out

    # Truncated normal at [-3*std, +3*std] has std ~= 0.9866 * requested_std.
    for name, s in _body_stds(m_small).items():
        assert 0.008 <= s <= 0.012, f"{name} small std out of range: {s}"
    for name, s in _body_stds(m_large).items():
        assert 0.17 <= s <= 0.23, f"{name} large std out of range: {s}"

    # Default fan-in scaling gives fc2 (fan_in=128) smaller std than fc1 (fan_in=64).
    def_stds = _body_stds(m_default)
    assert def_stds["L0.fc1"] > def_stds["L0.fc2"] * 1.2

    # Embedding and readout weights keep their dedicated init_embed_std / init_logits_std (0.051).
    for model in (m_small, m_large, m_default):
        emb_std = float(model.embed.weight.detach().std().item())
        out_std = float(model.output.output.weight.detach().std().item())
        assert 0.04 <= emb_std <= 0.06, emb_std
        assert 0.04 <= out_std <= 0.06, out_std


def test_freeze_preln_gains_model_config_guards() -> None:
    """ModelConf rejects freeze_preln_gains=True on unsupported architectures/backends/norms."""
    for bad_kwargs in (
        {"arch": "gekko", "freeze_preln_gains": True, "apply_rmsnorm": True},
        {"arch": "transformer", "freeze_preln_gains": True, "apply_rmsnorm": False},
        {"arch": "transformer", "freeze_preln_gains": True, "ddp_backend": "fsdp1"},
        {"arch": "transformer", "freeze_preln_gains": True, "fused_block": True, "causal_attn_backend": "xattn"},
    ):
        try:
            ModelConf(**(_MODEL_BASE | bad_kwargs))
            raise AssertionError(f"Expected AssertionError for {bad_kwargs}")
        except AssertionError:
            pass


def test_freeze_preln_gains_params_and_optimizers_adamw_and_muon() -> None:
    """Pre-LN block norm weights stay 0.0 (gain=1.0) with requires_grad=False across AdamW & Muon steps."""
    # --- AdamW ---
    model_adam = _build_transformer(freeze_preln_gains=True)
    frozen_params = []
    for layer in model_adam.layers:
        for norm in (layer.attention.norm, layer.nffn.norm):
            assert norm.weight is not None
            assert norm.weight.requires_grad is False
            assert torch.equal(norm.weight, torch.zeros_like(norm.weight))
            frozen_params.append(norm.weight)
        assert layer.attention.query_norm.weight.requires_grad is True
        assert layer.attention.key_norm.weight.requires_grad is True
    assert model_adam.output.final_norm.weight.requires_grad is True
    assert len(frozen_params) == 2 * len(model_adam.layers)

    opt_cfg_adam = OptimConf(
        optimizer="adamw",
        adamw=AdamWConf(lr=0.1, weight_decay=0.5),
        warmup=0,
        scheduler="constant",
    )
    opt_adam, _ = build_optimizer(model_adam, opt_cfg_adam, total_steps=10, param_dtype="fp32")
    adam_param_ids = {id(p) for g in opt_adam.param_groups for p in g["params"]}
    for fp in frozen_params:
        assert id(fp) not in adam_param_ids

    # Apply non-zero gradients to all trainable params and step AdamW with weight decay.
    for p in model_adam.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    opt_adam.step()
    for fp in frozen_params:
        assert fp.grad is None
        assert torch.equal(fp, torch.zeros_like(fp))
    assert not torch.equal(
        model_adam.output.final_norm.weight,
        torch.zeros_like(model_adam.output.final_norm.weight),
    )
    for layer in model_adam.layers:
        assert not torch.equal(
            layer.attention.query_norm.weight,
            torch.zeros_like(layer.attention.query_norm.weight),
        )
        assert not torch.equal(
            layer.attention.key_norm.weight,
            torch.zeros_like(layer.attention.key_norm.weight),
        )

    # --- Muon with per-role AdamW groups ---
    model_muon = _build_transformer(freeze_preln_gains=True)
    mesh = _OneRankMesh()
    for p in model_muon.parameters():
        p.device_mesh = mesh
    frozen_muon = [
        norm.weight
        for layer in model_muon.layers
        for norm in (layer.attention.norm, layer.nffn.norm)
    ]
    muon_params, _, _, adamw_params = split_muon_params(model_muon)
    all_opt_ids = {id(p) for p in (*muon_params, *adamw_params)}
    for fp in frozen_muon:
        assert id(fp) not in all_opt_ids
        assert fp.requires_grad is False

    opt_cfg_muon = OptimConf(
        optimizer="muon",
        muon=MuonConf(lr=0.05, weight_decay=0.5, per_head=False),
        adamw=AdamWConf(
            lr=0.05,
            weight_decay=0.5,
            embed=AdamWRoleConf(lr=0.05, weight_decay=0.0),
            hidden_vector=AdamWRoleConf(lr=0.05, weight_decay=0.5),
            final_norm=AdamWRoleConf(lr=0.05, weight_decay=0.5),
            readout=AdamWRoleConf(lr=0.05, weight_decay=0.0),
        ),
        warmup=0,
        scheduler="constant",
    )
    with _cpu_empty_patch():
        opt_muon = build_muon(model_muon, opt_cfg_muon)
        muon_group_ids = {id(p) for g in opt_muon.param_groups for p in g["params"]}
        for fp in frozen_muon:
            assert id(fp) not in muon_group_ids
        # Verify final_norm & qk-norms ARE in optimizer groups and update on step().
        assert id(model_muon.output.final_norm.weight) in muon_group_ids
        assert id(model_muon.layers[0].attention.query_norm.weight) in muon_group_ids
        for p in model_muon.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        # Step only the AdamW role groups on CPU (Muon NS uses CUDA extension ops; frozen params aren't in any group).
        with torch.no_grad():
            for group in opt_muon.param_groups:
                if group["algorithm"] != "muon":
                    opt_muon._adamw_step(group)
        for fp in frozen_muon:
            assert fp.grad is None
            assert torch.equal(fp, torch.zeros_like(fp))
        assert not torch.equal(
            model_muon.output.final_norm.weight,
            torch.zeros_like(model_muon.output.final_norm.weight),
        )
        assert not torch.equal(
            model_muon.layers[0].attention.query_norm.weight,
            torch.zeros_like(model_muon.layers[0].attention.query_norm.weight),
        )


def test_freeze_preln_gains_preserved_across_fsdp2_fully_shard() -> None:
    """FSDP2 fully_shard preserves requires_grad=False on Pre-LN norm weights and True on final_norm/qk-norm."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    with tempfile.NamedTemporaryFile() as store_file:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{store_file.name}",
            rank=0,
            world_size=1,
        )
        try:
            mesh = init_device_mesh("cpu", (1,))
            model = _build_transformer(freeze_preln_gains=True)
            for i in range(len(model.layers)):
                model.layers[i] = fully_shard(model.layers[i], mesh=mesh)
            model.output = fully_shard(model.output, mesh=mesh)
            model = fully_shard(model, mesh=mesh)

            for layer in model.layers:
                for norm in (layer.attention.norm, layer.nffn.norm):
                    assert norm.weight.requires_grad is False
                    local = norm.weight.to_local()
                    assert torch.equal(local, torch.zeros_like(local))
                assert layer.attention.query_norm.weight.requires_grad is True
                assert layer.attention.key_norm.weight.requires_grad is True
            assert model.output.final_norm.weight.requires_grad is True

            # Optimizer exclusion still holds after FSDP2 DTensor wrapping.
            muon_params, _, _, adamw_params = split_muon_params(model)
            opt_ids = {id(p) for p in (*muon_params, *adamw_params)}
            for layer in model.layers:
                assert id(layer.attention.norm.weight) not in opt_ids
                assert id(layer.nffn.norm.weight) not in opt_ids
            assert id(model.output.final_norm.weight) in opt_ids
        finally:
            dist.destroy_process_group()


def test_v2_train_entrypoint_knobs_health_regex_and_freeze_invariant() -> None:
    """Entrypoint validates init_std & freeze_preln_gains, parses Pre-LN-only norms, and fails closed on drift."""
    meta, args = ep.resolve_train_config(
        {"train_steps": 20, "init_std": 0.04, "freeze_preln_gains": True},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta["init_std"] == 0.04
    assert meta["freeze_preln_gains"] is True
    assert args[args.index("--model.init_std") + 1] == "0.04"
    assert args[args.index("--model.freeze_preln_gains") + 1] == "true"

    meta_def, args_def = ep.resolve_train_config(
        {"train_steps": 20},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta_def["init_std"] is None
    assert meta_def["freeze_preln_gains"] is False
    assert "--model.init_std" not in args_def
    assert args_def[args_def.index("--model.freeze_preln_gains") + 1] == "false"

    for bad in (
        {"freeze_preln_gains": 1},
        {"freeze_preln_gains": 0},
        {"freeze_preln_gains": "true"},
        {"init_std": True},
        {"init_std": False},
        {"init_std": 9.9e-5},
        {"init_std": 1.0001},
        {"init_std": float("nan")},
        {"init_std": float("inf")},
    ):
        try:
            ep.resolve_train_config(
                bad,
                nproc=8,
                nnodes=1,
                dump_dir=Path("/tmp/d"),
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
            )
            raise AssertionError(f"Should have rejected {bad}")
        except ValueError:
            pass

    # _parse_health_row includes only Pre-LN block norms, excluding final_norm.
    parsed = ep._parse_health_row(
        {
            "weight_norms/layer_000/attention/norm/gain_rms": 1.0,
            "weight_norms/layer_000/mlp/norm/gain_rms": 1.0,
            "weight_norms/layer_001/attention/norm/rms": 1.0,
            "weight_norms/final_norm/gain_rms": 0.92,
            "weight_norms/final_norm/rms": 0.92,
        },
        n_layers=2,
    )
    assert math.isclose(parsed["rms_norm_scale_mean"], 1.0, abs_tol=1e-12)
    assert math.isclose(parsed["rms_norm_scale_max"], 1.0, abs_tol=1e-12)

    # collect_telemetry_records enforces freeze_preln_gains invariant fail-closed.
    with tempfile.TemporaryDirectory() as td:
        dump = Path(td)
        (dump / "metrics.train.jsonl").write_text(json.dumps({"step": 2, "loss": 5.0, "gnorm": 1.0}) + "\n")
        (dump / "metrics.optim.jsonl").write_text(json.dumps({"step": 2, "lr": 1e-3, "avg_loss": 5.0, "g_norm": 1.0}) + "\n")
        (dump / "metrics.eval.jsonl").write_text(json.dumps({"global_step": 2, "ppl/dom.jsonl": 100.0}) + "\n")
        (dump / "metrics.health.jsonl").write_text(
            json.dumps(
                {
                    "global_step": 2,
                    "weight_norms/layer_000/attention/q_proj/l2": 10.0,
                    "weight_norms/layer_000/attention/norm/gain_rms": 1.0,
                    "weight_norms/layer_000/mlp/norm/gain_rms": 1.0,
                    "weight_norms/final_norm/gain_rms": 0.95,
                }
            )
            + "\n"
        )
        ok_meta = dict(meta, steps=2, n_layers=1)
        recs = ep.collect_telemetry_records(dump, ok_meta)
        assert len(recs) == 1 and recs[0]["rms_norm_scale_mean"] == 1.0

        # Perturb Pre-LN gain -> must raise RuntimeError!
        (dump / "metrics.health.jsonl").write_text(
            json.dumps(
                {
                    "global_step": 2,
                    "weight_norms/layer_000/attention/q_proj/l2": 10.0,
                    "weight_norms/layer_000/attention/norm/gain_rms": 1.001,
                    "weight_norms/layer_000/mlp/norm/gain_rms": 1.0,
                }
            )
            + "\n"
        )
        try:
            ep.collect_telemetry_records(dump, ok_meta)
            raise AssertionError("Expected RuntimeError when frozen Pre-LN gain drifts")
        except RuntimeError as exc:
            assert "freeze_preln_gains=True invariant violated" in str(exc)


if __name__ == "__main__":
    for fn in (
        test_init_std_scales_body_weights_and_preserves_embed_logits,
        test_freeze_preln_gains_model_config_guards,
        test_freeze_preln_gains_params_and_optimizers_adamw_and_muon,
        test_freeze_preln_gains_preserved_across_fsdp2_fully_shard,
        test_v2_train_entrypoint_knobs_health_regex_and_freeze_invariant,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL V2 KNOB TESTS PASSED")
