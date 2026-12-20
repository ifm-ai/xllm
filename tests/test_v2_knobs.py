"""CPU unit tests for v2 causal knobs: init_std, freeze_preln_gains, d_model=384, n_layers,
freeze_readout, save_checkpoint_every, resume_from_run_id, and resume_from_step.

Runnable via pytest (`PYTHONPATH=. pytest -q tests/test_v2_knobs.py`) or standalone
(`PYTHONNOUSERSITE=1 PYTHONPATH=. python3 tests/test_v2_knobs.py`).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

import scripts.v2_train_entrypoint as ep
from xllm.config import AdamWConf, AdamWRoleConf, ModelConf, MuonConf, OptimConf
from xllm.models.transformer import Transformer, _freeze_readout_weight
from xllm.optim import build_optimizer
from xllm.optim.lr_scheduler import build_lr_fn
from xllm.optim.muon import build_muon
from xllm.optim.muon_spec import split_muon_params
from xllm.optim.optimizer import filter_optimizer_state_for_model, restore_fork_optimizer_config
from xllm.utils import (
    get_model_state,
    get_sharded_optimizer_state,
    set_model_state,
    set_sharded_optimizer_state,
)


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
    """ModelConf rejects freeze_preln_gains=True and freeze_readout=True on unsupported configs."""
    for bad_kwargs in (
        {"arch": "gekko", "freeze_preln_gains": True, "apply_rmsnorm": True},
        {"arch": "transformer", "freeze_preln_gains": True, "apply_rmsnorm": False},
        {"arch": "transformer", "freeze_preln_gains": True, "ddp_backend": "fsdp1"},
        {"arch": "transformer", "freeze_preln_gains": True, "fused_block": True, "causal_attn_backend": "xattn"},
        {"arch": "gekko", "freeze_readout": True},
        {"arch": "transformer", "freeze_readout": True, "ddp_backend": "fsdp1"},
    ):
        raised = False
        try:
            ModelConf(**(_MODEL_BASE | bad_kwargs))
        except AssertionError:
            raised = True
        assert raised, f"Expected AssertionError for {bad_kwargs}"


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


def _make_fake_ckpt(
    runs_root: Path,
    run_id: str,
    step: int,
    *,
    include_optim: bool = True,
    include_cfg: bool = True,
    include_training_state: bool = True,
    d_model: int = 384,
    n_layers: int = 8,
    ffn_hidden_dim: int = 1024,
    num_heads: int = 3,
    num_kv_heads: int = 3,
    head_dim: int = 128,
    vocab_size: int = 32256,
    optimizer: str = "muon",
    global_batch_size: int = 128,
    seq_len: int = 2048,
    world_size: int = 8,
) -> Path:
    ckpt = runs_root / run_id / "train_output" / "checkpoints" / f"checkpoint_{step:08d}"
    (ckpt / "sharded_model.tp00").mkdir(parents=True, exist_ok=True)
    if include_optim:
        (ckpt / "optimizer.tp00").mkdir(parents=True, exist_ok=True)
    if include_training_state:
        (ckpt / "training_state").mkdir(parents=True, exist_ok=True)
    if include_cfg:
        cfg_obj = {
            "steps": step,
            "batch_size": global_batch_size // world_size,
            "global_batch_size": global_batch_size,
            "seq_len": seq_len,
            "slurm": {"world_size": world_size},
            "optim": {"optimizer": optimizer},
            "model": {
                "arch": "transformer",
                "model_dim": d_model,
                "num_layers": n_layers,
                "ffn_hidden_dim": ffn_hidden_dim,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
            },
        }
        (ckpt / "config.json").write_text(json.dumps(cfg_obj) + "\n", encoding="utf-8")
    return ckpt


def test_d_model_384_and_n_layers_override_and_bounds() -> None:
    """d_model=384 and n_layers in [2, 64] resolve architecture, param count, and embed_mult."""
    meta384, args384 = ep.resolve_train_config(
        {"d_model": 384, "train_steps": 10},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta384["d_model"] == 384
    assert meta384["n_layers"] == 6
    assert meta384["ffn_hidden_dim"] == 1024
    assert meta384["num_heads"] == 3
    assert meta384["num_kv_heads"] == 3
    assert math.isclose(meta384["m_emb"], 1.0, rel_tol=1e-12)
    assert args384[args384.index("--model.model_dim") + 1] == "384"
    assert args384[args384.index("--model.num_layers") + 1] == "6"
    assert args384[args384.index("--model.ffn_hidden_dim") + 1] == "1024"
    assert args384[args384.index("--model.num_heads") + 1] == "3"
    assert args384[args384.index("--model.num_kv_heads") + 1] == "3"

    # Override n_layers=8 on d_model=384: keeps (384, 1024, 3, 3), updates param count & embed_mult.
    meta384_l8, args384_l8 = ep.resolve_train_config(
        {"d_model": 384, "n_layers": 8, "train_steps": 10},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta384_l8["n_layers"] == 8
    assert meta384_l8["ffn_hidden_dim"] == 1024
    assert meta384_l8["num_heads"] == 3
    assert meta384_l8["num_kv_heads"] == 3
    assert math.isclose(meta384_l8["m_emb"], math.sqrt(8.0 / 6.0), rel_tol=1e-12)
    assert meta384_l8["n_tot_params"] > meta384["n_tot_params"]
    assert args384_l8[args384_l8.index("--model.num_layers") + 1] == "8"
    assert args384_l8[args384_l8.index("--model.embed_multiplier") + 1] == f"{math.sqrt(8.0 / 6.0):.6f}"

    # Bounds & strict int checks for n_layers and d_model.
    for bad in (
        {"n_layers": 1},
        {"n_layers": 65},
        {"n_layers": 0},
        {"n_layers": -4},
        {"n_layers": True},
        {"n_layers": False},
        {"n_layers": 8.0},
        {"n_layers": "8"},
        {"d_model": True},
        {"d_model": 512},
    ):
        raised = False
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
        except ValueError:
            raised = True
        assert raised, f"Should have rejected {bad}"


def test_freeze_readout_tied_fail_closed_optimizers_and_fsdp2() -> None:
    """freeze_readout rejects tied embeddings, excludes output weight from AdamW/Muon, and survives FSDP2."""
    # Tied embeddings must fail closed.
    model_untied = _build_transformer(freeze_readout=False)
    model_untied.output.output.weight = model_untied.embed.weight
    raised = False
    try:
        _freeze_readout_weight(model_untied.output, model_untied.embed, ModelConf(**(_MODEL_BASE | {"freeze_readout": True})))
    except RuntimeError as exc:
        raised = "tied" in str(exc)
    assert raised, "Expected RuntimeError for tied embeddings"

    # Shared storage (same underlying storage, distinct Parameter) must also fail closed.
    model_shared = _build_transformer(freeze_readout=False)
    model_shared.output.output.weight = torch.nn.Parameter(model_shared.embed.weight.detach())
    raised = False
    try:
        _freeze_readout_weight(model_shared.output, model_shared.embed, ModelConf(**(_MODEL_BASE | {"freeze_readout": True})))
    except RuntimeError as exc:
        raised = "storage" in str(exc) or "tied" in str(exc)
    assert raised, "Expected RuntimeError for shared storage embeddings"

    # AdamW: output.output.weight is frozen & absent from optimizer; final_norm and embed still update.
    m_adam = _build_transformer(freeze_readout=True)
    ro_w = m_adam.output.output.weight
    ro_init = ro_w.detach().clone()
    assert ro_w.requires_grad is False
    assert m_adam.embed.weight.requires_grad is True
    assert m_adam.output.final_norm.weight.requires_grad is True

    opt_adam, _ = build_optimizer(
        m_adam,
        OptimConf(optimizer="adamw", adamw=AdamWConf(lr=0.1, weight_decay=0.5), warmup=0, scheduler="constant"),
        total_steps=10,
        param_dtype="fp32",
    )
    adam_ids = {id(p) for g in opt_adam.param_groups for p in g["params"]}
    assert id(ro_w) not in adam_ids
    assert id(m_adam.embed.weight) in adam_ids
    assert id(m_adam.output.final_norm.weight) in adam_ids

    for p in m_adam.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    opt_adam.step()
    assert ro_w.grad is None
    assert torch.equal(ro_w, ro_init)
    assert not torch.equal(m_adam.output.final_norm.weight, torch.zeros_like(m_adam.output.final_norm.weight))

    # Muon with roles: readout role group omitted, output weight unchanged after AdamW role steps.
    m_muon = _build_transformer(freeze_readout=True)
    mesh = _OneRankMesh()
    for p in m_muon.parameters():
        p.device_mesh = mesh
    ro_m = m_muon.output.output.weight
    ro_m_init = ro_m.detach().clone()
    muon_params, _, _, adamw_params = split_muon_params(m_muon)
    assert id(ro_m) not in {id(p) for p in (*muon_params, *adamw_params)}
    opt_cfg_muon = OptimConf(
        optimizer="muon",
        muon=MuonConf(lr=0.05, weight_decay=0.5, per_head=False),
        adamw=AdamWConf(
            lr=0.05,
            weight_decay=0.5,
            embed=AdamWRoleConf(lr=0.05, weight_decay=0.0),
            hidden_vector=AdamWRoleConf(lr=0.05, weight_decay=0.5),
            final_norm=AdamWRoleConf(lr=0.05, weight_decay=0.5),
            readout=AdamWRoleConf(lr=0.05, weight_decay=0.5),
        ),
        warmup=0,
        scheduler="constant",
    )
    with _cpu_empty_patch():
        opt_muon = build_muon(m_muon, opt_cfg_muon)
        roles_present = [g.get("role") for g in opt_muon.param_groups]
        assert "readout" not in roles_present
        assert "final_norm" in roles_present
        assert "embed" in roles_present
        assert id(ro_m) not in {id(p) for g in opt_muon.param_groups for p in g["params"]}
        for p in m_muon.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        with torch.no_grad():
            for group in opt_muon.param_groups:
                if group["algorithm"] != "muon":
                    opt_muon._adamw_step(group)
        assert ro_m.grad is None
        assert torch.equal(ro_m, ro_m_init)

    # FSDP2 fully_shard + DCP partial optimizer reload (parent freeze_readout=False -> fork freeze_readout=True).
    with tempfile.TemporaryDirectory() as td:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{td}/pg",
            rank=0,
            world_size=1,
        )
        try:
            fsdp_mesh = init_device_mesh("cpu", (1,))

            def _make_fsdp(freeze_ro: bool, opt_kind: str, lr: float, wd: float):
                m = _build_transformer(freeze_readout=freeze_ro)
                for i in range(len(m.layers)):
                    m.layers[i] = fully_shard(m.layers[i], mesh=fsdp_mesh)
                m.output = fully_shard(m.output, mesh=fsdp_mesh)
                m = fully_shard(m, mesh=fsdp_mesh)
                if opt_kind == "muon":
                    ocfg = OptimConf(
                        optimizer="muon",
                        muon=MuonConf(lr=lr, weight_decay=wd, per_head=False),
                        adamw=AdamWConf(
                            lr=0.002,
                            weight_decay=0.01,
                            embed=AdamWRoleConf(lr=0.032, weight_decay=0.0),
                            hidden_vector=AdamWRoleConf(lr=0.016, weight_decay=0.0),
                            final_norm=AdamWRoleConf(lr=0.002, weight_decay=0.0),
                            readout=AdamWRoleConf(lr=0.004, weight_decay=0.0),
                        ),
                        warmup=0,
                        scheduler="wsd",
                        wsd_decay_duration_steps=10,
                        wsd_decay_style="linear",
                        lr_end_ratio=0.0,
                    )
                else:
                    ocfg = OptimConf(
                        optimizer="adamw",
                        adamw=AdamWConf(lr=lr, weight_decay=wd),
                        warmup=0,
                        scheduler="wsd",
                        wsd_decay_duration_steps=10,
                        wsd_decay_style="linear",
                        lr_end_ratio=0.0,
                    )
                with _cpu_empty_patch():
                    opt, sched = build_optimizer(m, ocfg, total_steps=10, param_dtype="fp32")
                return m, opt, sched, ocfg

            for opt_kind in ("muon", "adamw"):
                parent_m, parent_opt, _, _ = _make_fsdp(False, opt_kind, lr=0.02, wd=0.1)
                for p in parent_m.parameters():
                    if p.requires_grad:
                        p.grad = torch.full_like(p, 0.25)
                with torch.no_grad():
                    if opt_kind == "muon":
                        for g in parent_opt.param_groups:
                            if g["algorithm"] == "muon":
                                for p in g["params"]:
                                    parent_opt.state[p]["momentum"] = torch.full_like(p, 2.5, dtype=torch.float32)
                            else:
                                parent_opt._adamw_step(g)
                    else:
                        parent_opt.step()

                ckpt_dir = Path(td) / f"ckpt_{opt_kind}"
                dcp.save(get_model_state(parent_m, full_state=False), checkpoint_id=ckpt_dir / "model")
                dcp.save(get_sharded_optimizer_state(parent_m, parent_opt, True), checkpoint_id=ckpt_dir / "optim")

                fork_m, fork_opt, fork_sched, fork_cfg = _make_fsdp(True, opt_kind, lr=0.007, wd=0.33)
                assert fork_m.output.output.weight.requires_grad is False

                msd = get_model_state(fork_m, full_state=False)
                dcp.load(msd, checkpoint_id=ckpt_dir / "model")
                set_model_state(fork_m, msd, full_state=False)
                assert fork_m.output.output.weight.requires_grad is False
                assert torch.equal(
                    fork_m.output.output.weight.to_local(),
                    parent_m.output.output.weight.to_local(),
                )

                osd = get_sharded_optimizer_state(fork_m, fork_opt, True)
                expected_groups = [list(g["params"]) for g in osd["param_groups"]]
                expected_ids = [(g.get("algorithm"), g.get("role")) for g in osd["param_groups"]]
                dcp.load(osd, checkpoint_id=ckpt_dir / "optim")
                filter_optimizer_state_for_model(osd, expected_groups, expected_group_identities=expected_ids)
                set_sharded_optimizer_state(fork_m, fork_opt, osd, True)
                restore_fork_optimizer_config(fork_opt, fork_sched, fork_cfg)

                assert fork_m.output.output.weight not in fork_opt.state
                trainable = [p for g in fork_opt.param_groups for p in g["params"]]
                assert len(fork_opt.state) == len(trainable)
                if opt_kind == "muon":
                    assert math.isclose(fork_opt.param_groups[0]["lr"], 0.007, rel_tol=1e-12)
                    assert math.isclose(fork_opt.param_groups[0]["weight_decay"], 0.33, rel_tol=1e-12)
                    sample_p = fork_opt.param_groups[0]["params"][0]
                    assert torch.equal(
                        fork_opt.state[sample_p]["momentum"].to_local(),
                        torch.full_like(sample_p.to_local(), 2.5, dtype=torch.float32),
                    )
                else:
                    assert math.isclose(fork_opt.param_groups[0]["lr"], 0.007, rel_tol=1e-12)
                    assert math.isclose(fork_opt.param_groups[0]["weight_decay"], 0.33, rel_tol=1e-12)
                    sample_p = fork_opt.param_groups[0]["params"][0]
                    assert "exp_avg" in fork_opt.state[sample_p]
                    assert float(fork_opt.state[sample_p]["step"].item()) == 1.0
        finally:
            dist.destroy_process_group()


def test_save_checkpoint_every_and_resume_validation_and_fork_schedules() -> None:
    """Validate save_checkpoint_every, resume_from_run_id/step containment & traversal rejection, and fork schedules."""
    # save_checkpoint_every maps to --dump_freq with --keep_n_last_checkpoints -1 and gcd log_freq.
    meta_ckpt, args_ckpt = ep.resolve_train_config(
        {"d_model": 384, "n_layers": 8, "train_steps": 1000, "save_checkpoint_every": 12},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta_ckpt["save_checkpoint_every"] == 12
    assert meta_ckpt["dump_freq"] == 12
    assert args_ckpt[args_ckpt.index("--dump_freq") + 1] == "12"
    assert args_ckpt[args_ckpt.index("--keep_n_last_checkpoints") + 1] == "-1"
    log_freq = int(args_ckpt[args_ckpt.index("--log_freq") + 1])
    eval_freq = int(args_ckpt[args_ckpt.index("--eval_freq") + 1])
    assert 12 % log_freq == 0
    assert eval_freq % log_freq == 0

    for bad_save in (0, -5, 10_000_001, True, False, 10.0, "10"):
        raised = False
        try:
            ep.resolve_train_config(
                {"save_checkpoint_every": bad_save},
                nproc=8,
                nnodes=1,
                dump_dir=Path("/tmp/d"),
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
            )
        except ValueError:
            raised = True
        assert raised, f"Should have rejected save_checkpoint_every={bad_save!r}"

    # freeze_readout strict bool rejection.
    for bad_ro in (1, 0, "true", "false", None):
        raised = False
        try:
            ep.resolve_train_config(
                {"freeze_readout": bad_ro},
                nproc=8,
                nnodes=1,
                dump_dir=Path("/tmp/d"),
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
            )
        except ValueError:
            raised = True
        assert raised, f"Should have rejected freeze_readout={bad_ro!r}"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "sealed_target"
        root.mkdir()
        outside = Path(td) / "outside_run"
        _make_fake_ckpt(outside.parent, "outside_run", 10)
        ckpt10 = _make_fake_ckpt(root, "parent_run_a", 10)
        _make_fake_ckpt(root, "parent_run_a", 20)

        # Valid explicit step fork with WSD cooldown_frac=1.0 -> warmup=0, lr_end_ratio=0.0, linear decay lr -> 0.
        meta_fork, args_fork = ep.resolve_train_config(
            {
                "d_model": 384,
                "n_layers": 8,
                "train_steps": 10,
                "resume_from_run_id": "parent_run_a",
                "resume_from_step": 10,
                "freeze_readout": True,
                "schedule": "wsd",
                "cooldown_frac": 1.0,
                "lr": 0.01,
            },
            nproc=8,
            nnodes=1,
            dump_dir=root / "fork_run_b" / "train_output",
            wandb_entity="mbzuai-llm",
            wandb_project="test",
            wandb_name="test",
            sealed_runs_root=root,
            current_run_id="fork_run_b",
        )
        assert meta_fork["warmup"] == 0
        assert meta_fork["cool"] == 10
        assert meta_fork["lr_end_ratio"] == 0.0
        assert meta_fork["freeze_readout"] is True
        assert meta_fork["resume_from_run_id"] == "parent_run_a"
        assert meta_fork["resume_from_step"] == 10
        assert meta_fork["parent_step"] == 10
        assert meta_fork["parent_tokens"] == 10 * 128 * 2048
        assert args_fork[args_fork.index("--base_model_dir") + 1] == str(ckpt10.resolve())
        assert args_fork[args_fork.index("--reload_base_optim_state") + 1] == "true"
        assert args_fork[args_fork.index("--reload_base_data_state") + 1] == "true"
        assert args_fork[args_fork.index("--optim.warmup") + 1] == "0"
        assert args_fork[args_fork.index("--optim.lr_end_ratio") + 1] == "0"
        assert args_fork[args_fork.index("--optim.wsd_decay_duration_steps") + 1] == "10"
        assert args_fork[args_fork.index("--model.freeze_readout") + 1] == "true"

        # Mismatched parent architecture (e.g. parent n_layers=8 vs fork n_layers=6) or optimizer must fail closed!
        for mismatch_knobs in (
            {"d_model": 384, "n_layers": 6, "train_steps": 10, "resume_from_run_id": "parent_run_a", "resume_from_step": 10},
            {"d_model": 768, "n_layers": 8, "train_steps": 10, "resume_from_run_id": "parent_run_a", "resume_from_step": 10},
            {"d_model": 384, "n_layers": 8, "optimizer": "adamw", "lr": 1e-3, "train_steps": 10, "resume_from_run_id": "parent_run_a", "resume_from_step": 10},
        ):
            raised = False
            try:
                ep.resolve_train_config(
                    mismatch_knobs,
                    nproc=8,
                    nnodes=1,
                    dump_dir=root / "fork_mismatch" / "train_output",
                    wandb_entity="mbzuai-llm",
                    wandb_project="test",
                    wandb_name="test",
                    sealed_runs_root=root,
                    current_run_id="fork_mismatch",
                )
            except ValueError as exc:
                raised = "does not match fork" in str(exc)
            assert raised, f"Should have rejected mismatched parent checkpoint for {mismatch_knobs!r}"

        # train.py _validate_base_checkpoint_config also fails closed on n_layers mismatch.
        import train as train_mod
        from xllm.config import DataLoaderConfig, SlurmConf, TokenizerConf, TrainerConf, ValidConf
        bad_fork_cfg = TrainerConf(
            slurm=SlurmConf(world_size=8),
            model=ModelConf(
                arch="transformer",
                model_dim=384,
                num_layers=6,
                ffn_hidden_dim=1024,
                num_heads=3,
                num_kv_heads=3,
                head_dim=128,
                vocab_size=32256,
            ),
            optim=OptimConf(optimizer="muon"),
            valid=ValidConf(),
            tokenizer=TokenizerConf(),
            dataloader=DataLoaderConfig(),
            dcp_for_optimizer=True,
            reload_base_optim_state=True,
            reload_base_data_state=True,
        )
        raised = False
        try:
            train_mod._validate_base_checkpoint_config(str(ckpt10), bad_fork_cfg)
        except RuntimeError as exc:
            raised = "num_layers" in str(exc)
        assert raised, "train._validate_base_checkpoint_config must reject n_layers mismatch"

        # Chained fork (parent checkpoint already has non-null base_model_dir) must fail closed in both entrypoint and train.py.
        ckpt_chained = _make_fake_ckpt(root, "chained_parent", 10)
        chained_cfg = json.loads((ckpt_chained / "config.json").read_text(encoding="utf-8"))
        chained_cfg["base_model_dir"] = "/some/earlier/checkpoint_00000010"
        (ckpt_chained / "config.json").write_text(json.dumps(chained_cfg) + "\n", encoding="utf-8")
        raised = False
        try:
            ep.resolve_train_config(
                {"d_model": 384, "n_layers": 8, "train_steps": 10, "resume_from_run_id": "chained_parent", "resume_from_step": 10},
                nproc=8,
                nnodes=1,
                dump_dir=root / "fork_chained" / "train_output",
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
                sealed_runs_root=root,
                current_run_id="fork_chained",
            )
        except ValueError as exc:
            raised = "Chained forks are forbidden" in str(exc)
        assert raised, "Entrypoint must reject chained fork"

        good_fork_cfg = TrainerConf(
            slurm=SlurmConf(world_size=8),
            model=ModelConf(
                arch="transformer",
                model_dim=384,
                num_layers=8,
                ffn_hidden_dim=1024,
                num_heads=3,
                num_kv_heads=3,
                head_dim=128,
                vocab_size=32256,
            ),
            optim=OptimConf(optimizer="muon"),
            valid=ValidConf(),
            tokenizer=TokenizerConf(),
            dataloader=DataLoaderConfig(),
            dcp_for_optimizer=True,
            reload_base_optim_state=True,
            reload_base_data_state=True,
        )
        raised = False
        try:
            train_mod._validate_base_checkpoint_config(str(ckpt_chained), good_fork_cfg)
        except RuntimeError as exc:
            raised = "Chained forks are forbidden" in str(exc)
        assert raised, "train._validate_base_checkpoint_config must reject chained fork"

        # Missing world_size in parent config.json must fail closed in both entrypoint and train.py.
        ckpt_no_ws = _make_fake_ckpt(root, "no_ws_parent", 10)
        no_ws_cfg = json.loads((ckpt_no_ws / "config.json").read_text(encoding="utf-8"))
        no_ws_cfg["slurm"] = {}
        (ckpt_no_ws / "config.json").write_text(json.dumps(no_ws_cfg) + "\n", encoding="utf-8")
        raised = False
        try:
            ep.resolve_train_config(
                {"d_model": 384, "n_layers": 8, "train_steps": 10, "resume_from_run_id": "no_ws_parent", "resume_from_step": 10},
                nproc=8,
                nnodes=1,
                dump_dir=root / "fork_no_ws" / "train_output",
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
                sealed_runs_root=root,
                current_run_id="fork_no_ws",
            )
        except ValueError as exc:
            raised = "world_size" in str(exc)
        assert raised, "Entrypoint must reject missing slurm.world_size"

        raised = False
        try:
            train_mod._validate_base_checkpoint_config(str(ckpt_no_ws), good_fork_cfg)
        except RuntimeError as exc:
            raised = "world_size" in str(exc)
        assert raised, "train._validate_base_checkpoint_config must reject missing slurm.world_size"

        # filter_optimizer_state_for_model must reject shifted role/algorithm identities.
        raised = False
        try:
            filter_optimizer_state_for_model(
                {"param_groups": [{"algorithm": "muon", "params": ["w"]}, {"algorithm": "adamw", "role": "final_norm", "params": ["n"]}], "state": {}},
                [["w"], ["n"]],
                expected_group_identities=[("muon", None), ("adamw", "embed")],
            )
        except RuntimeError as exc:
            raised = "identity mismatch" in str(exc)
        assert raised, "filter_optimizer_state_for_model must reject role identity shift"

        # Verify actual lr_wsd schedule decays linearly from 1.0*lr to 0.0 over 10 steps.
        wsd_fn = build_lr_fn(
            OptimConf(
                optimizer="muon",
                warmup=0,
                scheduler="wsd",
                wsd_decay_duration_steps=10,
                wsd_decay_style="linear",
                lr_end_ratio=0.0,
            ),
            total_steps=10,
        )
        for s in range(11):
            assert math.isclose(wsd_fn(s), 1.0 - s / 10.0, abs_tol=1e-12), (s, wsd_fn(s))

        # Omitting resume_from_step resolves latest completed checkpoint (step 20); constant schedule holds lr.
        meta_const, args_const = ep.resolve_train_config(
            {
                "d_model": 384,
                "n_layers": 8,
                "train_steps": 10,
                "resume_from_run_id": "parent_run_a",
                "schedule": "constant",
                "lr": 0.005,
                "wd": 0.2,
            },
            nproc=8,
            nnodes=1,
            dump_dir=root / "fork_const" / "train_output",
            wandb_entity="mbzuai-llm",
            wandb_project="test",
            wandb_name="test",
            sealed_runs_root=root,
            current_run_id="fork_const",
        )
        assert meta_const["resume_from_step"] == 20
        assert meta_const["warmup"] == 0
        assert args_const[args_const.index("--optim.warmup") + 1] == "0"
        const_fn = build_lr_fn(OptimConf(optimizer="muon", warmup=0, scheduler="constant"), total_steps=10)
        assert all(const_fn(s) == 1.0 for s in range(11))

        # Symlink attack inside sealed_runs_root must fail closed.
        os.symlink(outside, root / "symlink_parent")
        for bad_knobs in (
            {"resume_from_step": 10},  # missing resume_from_run_id
            {"resume_from_run_id": "../outside_run"},
            {"resume_from_run_id": "parent_run_a/train_output"},
            {"resume_from_run_id": "/etc/passwd"},
            {"resume_from_run_id": "bad;rm -rf /"},
            {"resume_from_run_id": "UPPERCASE"},
            {"resume_from_run_id": ""},
            {"resume_from_run_id": 123},
            {"resume_from_run_id": "fork_run_b"},  # self-resume
            {"resume_from_run_id": "nonexistent_run", "resume_from_step": 10},
            {"resume_from_run_id": "parent_run_a", "resume_from_step": 99},  # missing step
            {"resume_from_run_id": "parent_run_a", "resume_from_step": 0},
            {"resume_from_run_id": "parent_run_a", "resume_from_step": True},
            {"resume_from_run_id": "symlink_parent", "resume_from_step": 10},
        ):
            raised = False
            try:
                ep.resolve_train_config(
                    bad_knobs,
                    nproc=8,
                    nnodes=1,
                    dump_dir=root / "fork_run_b" / "train_output",
                    wandb_entity="mbzuai-llm",
                    wandb_project="test",
                    wandb_name="test",
                    sealed_runs_root=root,
                    current_run_id="fork_run_b",
                )
            except ValueError:
                raised = True
            assert raised, f"Should have rejected {bad_knobs!r}"

        # Missing optimizer.tp00 or training_state in checkpoint must fail closed.
        _make_fake_ckpt(root, "no_optim_run", 10, include_optim=False)
        _make_fake_ckpt(root, "no_ts_run", 10, include_training_state=False)
        for bad_run in ("no_optim_run", "no_ts_run"):
            raised = False
            try:
                ep.resolve_train_config(
                    {"d_model": 384, "n_layers": 8, "resume_from_run_id": bad_run, "resume_from_step": 10},
                    nproc=8,
                    nnodes=1,
                    dump_dir=root / "fork_run_b" / "train_output",
                    wandb_entity="mbzuai-llm",
                    wandb_project="test",
                    wandb_name="test",
                    sealed_runs_root=root,
                    current_run_id="fork_run_b",
                )
            except ValueError:
                raised = True
            assert raised, f"Should have rejected incomplete checkpoint {bad_run}"


def test_collect_telemetry_freeze_readout_and_fork_invariants() -> None:
    """collect_telemetry_records enforces readout invariance & fork optimizer verification fail-closed."""
    with tempfile.TemporaryDirectory() as td:
        dump = Path(td)
        (dump / "metrics.train.jsonl").write_text(json.dumps({"step": 2, "loss": 5.0, "gnorm": 1.0}) + "\n")
        (dump / "metrics.optim.jsonl").write_text(json.dumps({"step": 2, "lr": 1e-3, "avg_loss": 5.0, "g_norm": 1.0}) + "\n")
        (dump / "metrics.eval.jsonl").write_text(json.dumps({"global_step": 2, "ppl/dom.jsonl": 100.0}) + "\n")
        (dump / "metrics.health.jsonl").write_text(
            json.dumps({"global_step": 1, "weight_norms/layer_000/attention/q_proj/l2": 10.0, "weight_norms/output/l2": 123.45}) + "\n"
            + json.dumps({"global_step": 2, "weight_norms/layer_000/attention/q_proj/l2": 10.5, "weight_norms/output/l2": 123.45}) + "\n"
        )
        base_meta = {
            "steps": 2,
            "batch_size": 128,
            "seq_len": 2048,
            "wd": 0.04,
            "d_model": 384,
            "n_layers": 1,
            "vocab_size": 32256,
            "tpp": 0.1,
            "m_emb": 1.0,
            "n_eq": 0.1,
            "freeze_readout": True,
            "resume_from_run_id": "parent_a",
            "parent_step": 10,
            "parent_tokens": 10 * 128 * 2048,
        }
        sha = "a" * 64
        # Missing readout_invariance.json -> fail closed.
        raised = False
        try:
            ep.collect_telemetry_records(dump, base_meta)
        except RuntimeError:
            raised = True
        assert raised

        (dump / "readout_invariance.json").write_text(
            json.dumps({
                "freeze_readout": True,
                "init_sha256": sha,
                "final_sha256": sha,
                "hash_equal": True,
                "init_l2": 123.45,
                "final_l2": 123.45,
                "l2_delta": 0.0,
                "steps_completed": 2,
            })
        )
        # Missing fork_resume_verification.json -> fail closed.
        raised = False
        try:
            ep.collect_telemetry_records(dump, base_meta)
        except RuntimeError:
            raised = True
        assert raised

        # Missing data_state_restored=True -> fail closed.
        (dump / "fork_resume_verification.json").write_text(
            json.dumps({"reload_base_optim_state": True, "data_state_restored": False, "n_loaded_optim_state_params": 10})
        )
        raised = False
        try:
            ep.collect_telemetry_records(dump, base_meta)
        except RuntimeError:
            raised = True
        assert raised

        # Mismatched parent_step / parent_tokens -> fail closed.
        (dump / "fork_resume_verification.json").write_text(
            json.dumps({
                "reload_base_optim_state": True,
                "data_state_restored": True,
                "n_loaded_optim_state_params": 10,
                "parent_step": 99,
                "parent_tokens": 10 * 128 * 2048,
            })
        )
        raised = False
        try:
            ep.collect_telemetry_records(dump, base_meta)
        except RuntimeError:
            raised = True
        assert raised

        (dump / "fork_resume_verification.json").write_text(
            json.dumps({
                "reload_base_optim_state": True,
                "data_state_restored": True,
                "n_loaded_optim_state_params": 10,
                "parent_step": 10,
                "parent_tokens": 10 * 128 * 2048,
            })
        )
        recs = ep.collect_telemetry_records(dump, base_meta)
        assert len(recs) == 2
        assert recs[-1]["tokens_seen"] == (10 + 2) * 128 * 2048

        # Perturb l2_delta -> fail closed.
        (dump / "readout_invariance.json").write_text(
            json.dumps({
                "freeze_readout": True,
                "init_sha256": sha,
                "final_sha256": "b" * 64,
                "hash_equal": False,
                "init_l2": 123.45,
                "final_l2": 123.46,
                "l2_delta": 0.01,
                "steps_completed": 2,
            })
        )
        raised = False
        try:
            ep.collect_telemetry_records(dump, base_meta)
        except RuntimeError as exc:
            raised = "freeze_readout=True invariant violated" in str(exc)
        assert raised


def test_fused_output_layer_backward_respects_needs_input_grad() -> None:
    """TransformerOutputLayerFunction.backward returns None for wo_grad when wo.requires_grad=False."""
    import xllm.models.fused_blocks.transformer.transformer as tf_fused

    fake_ctx = SimpleNamespace(
        saved_tensors=(
            torch.zeros(1, 2, 4),
            None,
            None,
            torch.zeros(4),
            None,
            torch.zeros(8, 4),
            torch.zeros(1, 2, 4),
            torch.ones(8, 4),
        ),
        norm_local_groups=1,
        stream_norm_eps=1e-6,
        apply_rmsnorm=True,
        gather_before_norm=False,
        needs_input_grad=(True, False, False, True, False, False, False, False, False, False, False),
    )
    with mock.patch.object(
        tf_fused, "layer_or_rmsnorm_fwd", return_value=(torch.zeros(1, 2, 4), None, torch.ones(1, 2))
    ), mock.patch.object(
        tf_fused, "fused_linear_cross_entropy_bwd", return_value=(torch.ones(1, 2, 4), torch.ones(8, 4))
    ), mock.patch.object(
        tf_fused, "layer_or_rmsnorm_bwd", return_value=(torch.ones(1, 2, 4), torch.ones(4), None)
    ):
        grads = tf_fused.TransformerOutputLayerFunction.backward(fake_ctx, torch.ones(1, 2))
    assert grads[0] is not None  # x_grad
    assert grads[3] is not None  # final_norm_w_grad
    assert grads[6] is None      # wo_grad suppressed when needs_input_grad[6] is False

    fake_ctx.needs_input_grad = (True, False, False, True, False, False, True, False, False, False, False)
    with mock.patch.object(
        tf_fused, "layer_or_rmsnorm_fwd", return_value=(torch.zeros(1, 2, 4), None, torch.ones(1, 2))
    ), mock.patch.object(
        tf_fused, "fused_linear_cross_entropy_bwd", return_value=(torch.ones(1, 2, 4), torch.ones(8, 4))
    ), mock.patch.object(
        tf_fused, "layer_or_rmsnorm_bwd", return_value=(torch.ones(1, 2, 4), torch.ones(4), None)
    ):
        grads_trainable = tf_fused.TransformerOutputLayerFunction.backward(fake_ctx, torch.ones(1, 2))
    assert grads_trainable[6] is not None


def test_wsd_one_minus_sqrt_schedule_curve_and_p3_integral_parity() -> None:
    """Verify wsd_one_minus_sqrt exact 1 - sqrt(u) LR curve, entrypoint wiring, and #215 P3 dI parity."""
    from xllm.optim.lr_scheduler import lr_wsd

    # 1. Exact 1 - sqrt(u) LR curve with lr_end_ratio floor convention (matching #215 P3).
    lr_end_ratio = 0.01
    total_steps = 12000
    warmup = 240
    cool = 2400
    t_cd = total_steps - cool  # 9600
    fn_p3 = build_lr_fn(
        OptimConf(
            optimizer="muon",
            warmup=warmup,
            scheduler="wsd",
            wsd_decay_duration_steps=cool,
            wsd_decay_style="one_minus_sqrt",
            lr_end_ratio=lr_end_ratio,
        ),
        total_steps=total_steps,
    )
    # Warmup & plateau
    assert math.isclose(fn_p3(0), 1e-4, rel_tol=1e-12)
    assert math.isclose(fn_p3(warmup), 1.0, rel_tol=1e-12)
    assert math.isclose(fn_p3(t_cd), 1.0, rel_tol=1e-12)
    # Exact cooldown curve alpha(u) = lr_end_ratio + (1 - lr_end_ratio) * (1 - sqrt(u))
    for step in (9600, 9601, 9840, 10200, 10800, 11400, 11999, 12000):
        u = (step - t_cd) / float(cool)
        expected = lr_end_ratio + (1.0 - lr_end_ratio) * (1.0 - math.sqrt(u))
        assert math.isclose(fn_p3(step), expected, rel_tol=1e-12, abs_tol=1e-12), (step, fn_p3(step), expected)
    # Past total_steps stays floored at lr_end_ratio
    assert math.isclose(fn_p3(total_steps + 50), lr_end_ratio, rel_tol=1e-12)

    # 2. Exact dI integral parity with #215 P3 (d=768, L=12, T=12000, 20% 1 - sqrt(u) cooldown):
    # Analytic integral of alpha(u) on [0, 1] is lr_end_ratio + (1 - lr_end_ratio) * (1/3) = 0.34.
    lr_peak = 0.005526
    wd = 0.045241
    di_analytic = lr_peak * wd * cool * (lr_end_ratio + (1.0 - lr_end_ratio) / 3.0)
    # Discrete trapezoidal rule over steps 9600..12000 using lr_wsd directly:
    di_trapz = lr_peak * wd * sum(
        0.5 * (fn_p3(s) + fn_p3(s + 1)) for s in range(t_cd, total_steps)
    )
    assert math.isclose(di_analytic, 0.2040, abs_tol=5e-5), di_analytic
    assert abs(di_trapz - di_analytic) < 1e-4, (di_trapz, di_analytic)

    # 3. 10-step smoke schedule (cooldown_frac=0.5 -> warmup=1, cool=5, t_cd=5): steps 6..10 exact.
    meta_smoke, args_smoke = ep.resolve_train_config(
        {
            "d_model": 384,
            "n_layers": 6,
            "schedule": "wsd_one_minus_sqrt",
            "cooldown_frac": 0.5,
            "save_checkpoint_every": 5,
            "lr": 0.01,
            "wd": 0.045241,
            "train_steps": 10,
        },
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d_smoke_sqrt"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta_smoke["schedule"] == "wsd_one_minus_sqrt"
    assert meta_smoke["wsd_decay_style"] == "one_minus_sqrt"
    assert meta_smoke["warmup"] == 1
    assert meta_smoke["cool"] == 5
    assert meta_smoke["lr_end_ratio"] == 0.01
    assert args_smoke[args_smoke.index("--optim.scheduler") + 1] == "wsd"
    assert args_smoke[args_smoke.index("--optim.wsd_decay_style") + 1] == "one_minus_sqrt"
    assert args_smoke[args_smoke.index("--optim.wsd_decay_duration_steps") + 1] == "5"

    fn_smoke = build_lr_fn(
        OptimConf(
            optimizer="muon",
            warmup=meta_smoke["warmup"],
            scheduler="wsd",
            wsd_decay_duration_steps=meta_smoke["cool"],
            wsd_decay_style="one_minus_sqrt",
            lr_end_ratio=meta_smoke["lr_end_ratio"],
        ),
        total_steps=10,
    )
    for step in range(6, 11):
        u = (step - 5) / 5.0
        exp_alpha = 0.01 + 0.99 * (1.0 - math.sqrt(u))
        assert math.isclose(fn_smoke(step), exp_alpha, rel_tol=1e-12, abs_tol=1e-12)

    # 4. P3 12k-step entrypoint config + default cooldown_frac=0.20 + zero-decay edge case.
    meta_p3, args_p3 = ep.resolve_train_config(
        {"d_model": 768, "n_layers": 12, "schedule": "wsd_one_minus_sqrt"},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d_p3"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta_p3["cool"] == 2400
    assert meta_p3["warmup"] == 240
    assert args_p3[args_p3.index("--optim.scheduler") + 1] == "wsd"
    assert args_p3[args_p3.index("--optim.wsd_decay_style") + 1] == "one_minus_sqrt"

    # Zero decay duration (cooldown_frac=0.0) must not divide by zero.
    fn_zero = build_lr_fn(
        OptimConf(
            optimizer="muon",
            warmup=2,
            scheduler="wsd",
            wsd_decay_duration_steps=0,
            wsd_decay_style="one_minus_sqrt",
            lr_end_ratio=0.01,
        ),
        total_steps=10,
    )
    assert all(fn_zero(s) == 1.0 for s in range(2, 11))

    # Reject cooldown_frac on cosine/constant, invalid cooldown_frac, and invalid wsd_decay_style.
    for bad_knobs in (
        {"schedule": "cosine", "cooldown_frac": 0.2},
        {"schedule": "constant", "cooldown_frac": 0.2},
        {"schedule": "wsd_one_minus_sqrt", "cooldown_frac": -0.1},
        {"schedule": "wsd_one_minus_sqrt", "cooldown_frac": 1.1},
        {"schedule": "wsd_one_minus_sqrt", "cooldown_frac": True},
    ):
        raised = False
        try:
            ep.resolve_train_config(
                bad_knobs,
                nproc=8,
                nnodes=1,
                dump_dir=Path("/tmp/d_bad"),
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
            )
        except ValueError:
            raised = True
        assert raised, f"Should have rejected {bad_knobs!r}"

    raised_style = False
    try:
        lr_wsd(10, 2, 10, 5, "bogus_style", 1.0, 1e-4, 0.01)
    except ValueError:
        raised_style = True
    assert raised_style

    raised_cfg = False
    try:
        OptimConf(scheduler="wsd", wsd_decay_style="bogus_style")
    except AssertionError:
        raised_cfg = True
    assert raised_cfg


def test_muon_momentum_knob_validation_formatting_and_cli_parse() -> None:
    """Validate muon_momentum default '0.90', explicit values, bounds/type rejection, and adamw fail-closed."""
    from xllm.configuration import cfg_from_cli
    from xllm.config import DataLoaderConfig, SlurmConf, TokenizerConf, TrainerConf, ValidConf

    # 1. Default omitted -> exact "0.90" CLI string and meta["muon_momentum"] == 0.90.
    meta_def, args_def = ep.resolve_train_config(
        {"train_steps": 10},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d_mm_def"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta_def["muon_momentum"] == 0.90
    assert args_def[args_def.index("--optim.muon.momentum") + 1] == "0.90"

    # 2. Explicit valid values: 0.5, 0.0, -0.0 (normalized to 0.0), 0.999, int 0 -> CLI & TrainerConf parse.
    for raw_val, expected_float, expected_str in (
        (0.5, 0.5, "0.5"),
        (0.0, 0.0, "0"),
        (-0.0, 0.0, "0"),
        (0, 0.0, "0"),
        (0.999, 0.999, "0.999"),
        (0.95, 0.95, "0.95"),
    ):
        meta_v, args_v = ep.resolve_train_config(
            {"train_steps": 10, "muon_momentum": raw_val},
            nproc=8,
            nnodes=1,
            dump_dir=Path("/tmp/d_mm_val"),
            wandb_entity="mbzuai-llm",
            wandb_project="test",
            wandb_name="test",
        )
        assert meta_v["muon_momentum"] == expected_float
        assert args_v[args_v.index("--optim.muon.momentum") + 1] == expected_str

        cli_argv = list(args_v)
        ppl_idx = cli_argv.index("--valid.ppl_file_list")
        cli_argv[ppl_idx + 1] = ""
        cfg = TrainerConf(
            tokenizer=TokenizerConf(),
            slurm=SlurmConf(),
            model=ModelConf(),
            optim=OptimConf(),
            valid=ValidConf(),
            dataloader=DataLoaderConfig(),
        )
        with mock.patch("sys.argv", ["train.py", *cli_argv]):
            parsed = cfg_from_cli(cfg)
        assert math.isclose(parsed.optim.muon.momentum, expected_float, rel_tol=0.0, abs_tol=1e-12)

    # 3. AdamW without muon_momentum succeeds (meta["muon_momentum"] is None, no --optim.muon.momentum flag).
    meta_adam, args_adam = ep.resolve_train_config(
        {"train_steps": 10, "optimizer": "adamw", "lr": 1e-3},
        nproc=8,
        nnodes=1,
        dump_dir=Path("/tmp/d_mm_adam"),
        wandb_entity="mbzuai-llm",
        wandb_project="test",
        wandb_name="test",
    )
    assert meta_adam["muon_momentum"] is None
    assert "--optim.muon.momentum" not in args_adam

    # 4. Out-of-range, non-finite, bool/non-numeric, and AdamW fail-closed rejection.
    for bad in (
        {"muon_momentum": -0.01},
        {"muon_momentum": 1.0},
        {"muon_momentum": 1.5},
        {"muon_momentum": float("nan")},
        {"muon_momentum": float("inf")},
        {"muon_momentum": float("-inf")},
        {"muon_momentum": True},
        {"muon_momentum": False},
        {"muon_momentum": "0.5"},
        {"muon_momentum": None},
        {"optimizer": "adamw", "lr": 1e-3, "muon_momentum": 0.5},
        {"optimizer": "adamw", "lr": 1e-3, "muon_momentum": 0.9},
        {"optimizer": "adamw", "lr": 1e-3, "muon_momentum": 0.0},
    ):
        raised = False
        try:
            ep.resolve_train_config(
                bad,
                nproc=8,
                nnodes=1,
                dump_dir=Path("/tmp/d_mm_bad"),
                wandb_entity="mbzuai-llm",
                wandb_project="test",
                wandb_name="test",
            )
        except ValueError:
            raised = True
        assert raised, f"Should have rejected {bad!r}"


if __name__ == "__main__":
    for fn in (
        test_init_std_scales_body_weights_and_preserves_embed_logits,
        test_freeze_preln_gains_model_config_guards,
        test_freeze_preln_gains_params_and_optimizers_adamw_and_muon,
        test_freeze_preln_gains_preserved_across_fsdp2_fully_shard,
        test_v2_train_entrypoint_knobs_health_regex_and_freeze_invariant,
        test_d_model_384_and_n_layers_override_and_bounds,
        test_freeze_readout_tied_fail_closed_optimizers_and_fsdp2,
        test_save_checkpoint_every_and_resume_validation_and_fork_schedules,
        test_collect_telemetry_freeze_readout_and_fork_invariants,
        test_fused_output_layer_backward_respects_needs_input_grad,
        test_wsd_one_minus_sqrt_schedule_curve_and_p3_integral_parity,
        test_muon_momentum_knob_validation_formatting_and_cli_parse,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL V2 KNOB TESTS PASSED")
