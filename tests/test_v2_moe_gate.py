"""0-GPU CPU + multi-rank Gloo unit tests for xllm_v2_moe (#217 Item 7 & #219 Items 2/4).

Runnable via pytest (`PYTHONPATH=. pytest -q tests/test_v2_moe_gate.py`).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import socket
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard


@contextmanager
def _assert_raises(exc_type, match: str | None = None):
    try:
        yield
    except exc_type as exc:
        if match is not None and not re.search(match, str(exc)):
            raise AssertionError(f"Expected {exc_type.__name__} matching {match!r}, got {str(exc)!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")

import scripts.v2_train_entrypoint as ep
from xllm.config import (
    DataLoaderConfig,
    ModelConf,
    OptimConf,
    SlurmConf,
    TokenizerConf,
    TrainerConf,
    ValidConf,
)
from xllm.configuration import cfg_from_cli
from xllm.distributed.desync_monitor import DesyncMonitor, classify_replicated_tensors
from xllm.health_metrics import HealthMetricCollector
from xllm.models.transformer import Transformer
from xllm.modules.moe.router import TopKRouter
from xllm.optim.roles import param_roles


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _moe_tiny_cfg(**overrides) -> ModelConf:
    base = dict(
        arch="transformer",
        ddp_backend="fsdp2",
        num_layers=2,
        model_dim=64,
        chunk_size=64,
        num_heads=2,
        num_kv_heads=2,
        head_dim=32,
        v_head_dim=32,
        rope_head_dim=16,
        qknorm=True,
        apply_rmsnorm=True,
        swiglu=True,
        ffn_hidden_dim=128,
        num_experts=8,
        num_activated_experts=2,
        num_shared_experts=0,
        num_dense_layers=0,
        expert_inter_dim=32,
        moe_expert_backend="sequential",
        moe_permutation_backend="torch",
        moe_router_score_func="sigmoid",
        moe_router_bias=True,
        moe_router_bias_mode="sigmas_dp",
        moe_router_bias_alpha=0.25,
        moe_router_bias_update_rate=None,
        fused_block=False,
        init_mode="gaussian",
        init_embed_std=0.051,
        init_logits_std=0.051,
        vocab_size=64,
    )
    return ModelConf(**(base | overrides))


def _flag_val(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def test_exact_moe_param_counts_match_spec() -> None:
    expected = {
        "moe:536m": (536_151_040, 183_829_504, 66_060_288),
        "moe:1p74b": (1_744_897_024, 184_615_936, 66_060_288),
        "moe:1p74b_k4": (1_745_945_600, 185_664_512, 66_060_288),
        "moe:3p36b": (3_356_558_336, 185_664_512, 66_060_288),
    }
    for name, (exp_tot, exp_act, exp_emb) in expected.items():
        spec = ep.PINNED_MOE_ARCHS[name]
        n_tot, n_act, emb = ep._moe_param_count(
            spec.d_model,
            spec.n_layers,
            spec.num_heads,
            spec.num_kv_heads,
            spec.num_experts,
            spec.topk,
            spec.expert_inter_dim,
            spec.num_shared_experts,
            ep.DEFAULT_VOCAB_SIZE,
        )
        assert (n_tot, n_act, emb) == (exp_tot, exp_act, exp_emb), name
    # Also check moe:tiny (not in PINNED_MOE_ARCHS)
    assert "moe:tiny" not in ep.PINNED_MOE_ARCHS
    assert "moe:tiny" not in ep.PINNED_ARCHS
    assert ep._moe_param_count(256, 4, 2, 2, 8, 2, 256, 0, 32256) == (23_867_648, 19_149_056, 16_515_072)


def test_resolve_train_config_moe_all_archs_and_modes_and_cli_parse() -> None:
    with tempfile.TemporaryDirectory() as td:
        dump = Path(td) / "out"
        for arch in ("moe:536m", "moe:1p74b", "moe:1p74b_k4", "moe:3p36b"):
            for mode in ("sigmas_dp", "prop", "sign", "none"):
                knobs: dict = {
                    "arch": arch,
                    "lr": 0.004,
                    "train_steps": 20,
                    "moe_router_bias_mode": mode,
                }
                if mode == "sigmas_dp":
                    knobs["moe_router_bias_alpha"] = 0.30
                elif mode in ("prop", "sign"):
                    knobs["moe_router_bias_rate"] = 0.005

                meta, argv = ep.resolve_train_config(
                    knobs,
                    nproc=8,
                    nnodes=2,
                    dump_dir=dump,
                    wandb_entity="mbzuai-llm",
                    wandb_project="v2-test",
                    wandb_name="test_run",
                )
                assert meta["is_moe"] is True
                assert meta["arch"] == arch
                assert meta["fully_sharded_size"] == 8
                assert _flag_val(argv, "--fully_sharded_size") == "8"
                assert _flag_val(argv, "--fp32_reduce_scatter") == "true"
                assert _flag_val(argv, "--reshard_after_forward") == "true"
                assert _flag_val(argv, "--model.fused_block") == "false"
                assert _flag_val(argv, "--health_moe_stats") == "true"
                assert _flag_val(argv, "--desync_check_every") == "500"
                assert _flag_val(argv, "--desync_abort_on_violation") == "true"
                assert _flag_val(argv, "--sync_check_freq") == "10000"
                assert _flag_val(argv, "--model.num_dense_layers") == "0"
                assert _flag_val(argv, "--moe_aux_loss_coeff") == "0.0"

                if mode == "none":
                    assert _flag_val(argv, "--model.moe_router_bias") == "false"
                    assert "--model.moe_router_bias_mode" not in argv
                    assert "--model.moe_router_bias_update_rate" not in argv
                elif mode == "sigmas_dp":
                    assert _flag_val(argv, "--model.moe_router_bias") == "true"
                    assert _flag_val(argv, "--model.moe_router_bias_mode") == "sigmas_dp"
                    assert _flag_val(argv, "--model.moe_router_bias_alpha") == "0.3"
                    assert "--model.moe_router_bias_update_rate" not in argv
                else:
                    assert _flag_val(argv, "--model.moe_router_bias") == "true"
                    assert _flag_val(argv, "--model.moe_router_bias_mode") == mode
                    assert _flag_val(argv, "--model.moe_router_bias_update_rate") == "0.005"
                    assert "--model.moe_router_bias_alpha" not in argv

                # Parse via real xllm cfg_from_cli + ModelConf.__post_init__ + TrainerConf.__post_init__!
                # Strip valid.ppl_file_list since test environment may not have /mnt/weka val files mocked.
                cli_argv = list(argv)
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
                assert parsed.model.num_experts == ep.PINNED_MOE_ARCHS[arch].num_experts
                assert parsed.model.num_activated_experts == ep.PINNED_MOE_ARCHS[arch].topk
                assert parsed.desync_check_every == 500


def test_resolve_train_config_rejects_invalid_combinations() -> None:
    with tempfile.TemporaryDirectory() as td:
        dump = Path(td) / "out"
        bad_cases = [
            {"arch": "moe:tiny", "lr": 0.004},
            {"arch": "moe:536m"},  # missing lr
            {"arch": "moe:536m", "lr": 0.004, "d_model": 768},
            {"arch": "moe:536m", "lr": 0.004, "n_layers": 8},
            {"arch": "moe:536m", "lr": 0.004, "e_over_k": 32.0},
            {"arch": "moe:536m", "lr": 0.004, "moe_router_bias_mode": "sigmas_dp", "moe_router_bias_rate": 0.004},
            {"arch": "moe:536m", "lr": 0.004, "moe_router_bias_mode": "prop", "moe_router_bias_alpha": 0.25},
            {"arch": "moe:536m", "lr": 0.004, "moe_router_bias_mode": "none", "moe_router_bias_rate": 0.004},
            {"arch": "moe:536m", "lr": 0.004, "desync_check_every": 0},
            {"arch": "moe:536m", "lr": 0.004, "desync_check_every": 501},
            {"arch": "moe:536m", "lr": 0.004, "freeze_readout": True, "ro_lr": 0.001},
            {"d_model": 768, "moe_router_bias_mode": "sigmas_dp"},
            {"d_model": 768, "e_over_k": 8.0},
            {"arch": "dense:768", "d_model": 384},
        ]
        for knobs in bad_cases:
            with _assert_raises(ValueError):
                ep.resolve_train_config(
                    knobs,
                    nproc=8,
                    nnodes=2,
                    dump_dir=dump,
                    wandb_entity="mbzuai-llm",
                    wandb_project="v2-test",
                    wandb_name="test_bad",
                )


def test_model_conf_and_router_build_all_four_modes_and_roles_and_freezes() -> None:
    tok = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
    # All 4 router modes build cleanly (B1 fix)
    for mode, bias, rate in (
        ("sigmas_dp", True, None),
        ("prop", True, 0.004),
        ("sign", True, 0.004),
        ("sign", False, None),
    ):
        cfg = _moe_tiny_cfg(
            moe_router_bias=bias,
            moe_router_bias_mode=mode,
            moe_router_bias_update_rate=rate,
        )
        model = Transformer(cfg, tok)
        roles = param_roles(model)
        for layer in model.layers:
            assert roles[id(layer.moe.norm.weight)] == "hidden_vector"
            assert roles[id(layer.moe.router.weight)] is None

    # fused_block=True with sigmas_dp or prop fails closed
    for mode in ("sigmas_dp", "prop"):
        with _assert_raises(AssertionError):
            _moe_tiny_cfg(
                moe_router_bias=True,
                moe_router_bias_mode=mode,
                moe_router_bias_update_rate=0.004 if mode == "prop" else None,
                fused_block=True,
                causal_attn_backend="xattn",
            )

    # freeze_preln_gains + freeze_readout on MoE
    m_frozen = Transformer(_moe_tiny_cfg(freeze_preln_gains=True, freeze_readout=True), tok)
    for layer in m_frozen.layers:
        assert layer.attention.norm.weight.requires_grad is False
        assert layer.moe.norm.weight.requires_grad is False
        assert torch.equal(layer.moe.norm.weight, torch.zeros_like(layer.moe.norm.weight))
    assert m_frozen.output.output.weight.requires_grad is False


def test_parse_health_row_moe_and_zero_forbidden_leaks() -> None:
    row = {
        "weight_norms/layer_000/attention/q_proj/l2": 3.0,
        "weight_norms/layer_000/attention/o_proj/l2": 4.0,
        "weight_norms/layer_000/moe/router/l2": 1.0,
        "weight_norms/layer_000/moe/experts/expert_000/gate_proj/l2": 2.0,
        "weight_norms/layer_000/moe/experts/expert_000/up_proj/l2": 2.0,
        "weight_norms/layer_000/moe/experts/expert_000/down_proj/l2": 6.0,
        "weight_norms/layer_000/attention/norm/gain_rms": 1.0,
        "weight_norms/layer_000/moe/norm/gain_rms": 1.0,
        "gradient_norms/layer_000/moe/experts/expert_000/down_proj/l2": 0.5,
        # Forbidden-looking keys emitted when --health_moe_stats true (must NOT leak!)
        "moe_utilization_stats/layer_000/load_entropy_normalized": 0.99,
        "moe_auxiliary_loss/layer_000/value": 0.01,
        "moe_router_bias_stats/layer_000/rms": 0.02,
    }
    parsed = ep._parse_health_row(row, n_layers=1)
    assert math.isclose(parsed["w_attn_frob"], 5.0)
    assert math.isclose(parsed["w_mlp_frob"], math.sqrt(1.0 + 4.0 + 4.0 + 36.0))
    assert math.isclose(parsed["w_body_frob"], math.sqrt(25.0 + 45.0))
    assert math.isclose(parsed["g_body_frob"], 0.5)
    assert math.isclose(parsed["dn_up_norm_ratio"], 3.0)
    assert math.isclose(parsed["rms_norm_scale_mean"], 1.0)
    assert math.isclose(parsed["rms_norm_scale_max"], 1.0)
    for k in parsed:
        assert "entropy" not in k
        assert "auxiliary" not in k
        assert "bias" not in k


def test_collect_telemetry_records_desync_receipts_and_n5_exemption() -> None:
    def _write_base(d: Path, final_step: int = 20) -> dict:
        meta = {
            "is_moe": True,
            "arch": "moe:536m",
            "e_over_k": 8.0,
            "desync_check_every": 10,
            "d_model": 1024,
            "n_layers": 16,
            "vocab_size": 32256,
            "batch_size": 128,
            "seq_len": 2048,
            "steps": final_step,
            "wd": 0.04,
            "tpp": 1.0,
            "m_emb": 1.632993,
            "n_eq": 0.1,
            "tau_epoch": 20.0,
            "parent_tokens": 0,
        }
        (d / "metrics.optim.jsonl").write_text(
            json.dumps({"step": final_step, "lr": 0.004, "g_norm": 1.0, "avg_loss": 3.5}) + "\n"
        )
        (d / "metrics.health.jsonl").write_text(
            json.dumps({
                "global_step": final_step,
                "weight_norms/layer_000/attention/q_proj/l2": 3.0,
                "weight_norms/layer_000/moe/router/l2": 1.0,
            }) + "\n"
        )
        (d / "metrics.eval.jsonl").write_text(
            json.dumps({"global_step": final_step, "ppl/val.jsonl": 20.0}) + "\n"
        )
        return meta

    def _ok_desync(step: int, attempt_start: int, phase: str) -> dict:
        return {
            "global_step": step,
            "attempt_start_step": attempt_start,
            "phase": phase,
            "violated": False,
            "all_finite": True,
            "max_rank_diff/router_bias": 0.0,
            "max_rank_diff/router_bias_bit_mismatches": 0.0,
            "max_rank_diff/all_buffers": 0.0,
            "max_rank_diff/replicated_params_rel": 0.0,
        }

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        meta = _write_base(d, final_step=20)
        # Missing desync file -> fail closed
        with _assert_raises(RuntimeError, match="Missing or empty desync monitor receipt"):
            ep.collect_telemetry_records(d, meta)

        # Fresh run + resumed attempt at step 10 -> passes
        rows = [
            _ok_desync(1, 0, "step"),
            _ok_desync(10, 0, "step"),
            _ok_desync(10, 10, "post_reload"),
            _ok_desync(11, 10, "step"),
            _ok_desync(20, 10, "step"),
        ]
        (d / "metrics.desync.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        recs = ep.collect_telemetry_records(d, meta)
        assert any(r["step"] == 20 and r["e_over_k"] == 8.0 for r in recs)

        # N5: Resumed at attempt_start_step == final_step (20) with post_reload@20 -> passes without step 21!
        rows_n5 = rows + [_ok_desync(20, 20, "post_reload")]
        (d / "metrics.desync.jsonl").write_text("\n".join(json.dumps(r) for r in rows_n5) + "\n")
        recs_n5 = ep.collect_telemetry_records(d, meta)
        assert any(r["step"] == 20 for r in recs_n5)

        # Missing step 11 after resume at 10 -> fails closed
        rows_bad = [_ok_desync(1, 0, "step"), _ok_desync(10, 10, "post_reload"), _ok_desync(20, 10, "step")]
        (d / "metrics.desync.jsonl").write_text("\n".join(json.dumps(r) for r in rows_bad) + "\n")
        with _assert_raises(RuntimeError, match="step=11"):
            ep.collect_telemetry_records(d, meta)

        # Non-zero router_bias diff -> fails closed
        rows_nz = [_ok_desync(1, 0, "step"), _ok_desync(20, 0, "step")]
        rows_nz[1]["max_rank_diff/router_bias"] = 1e-7
        (d / "metrics.desync.jsonl").write_text("\n".join(json.dumps(r) for r in rows_nz) + "\n")
        with _assert_raises(RuntimeError, match="router_bias diff"):
            ep.collect_telemetry_records(d, meta)


def _gloo_worker_router_and_desync(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. Test TopKRouting bit-exactness across ranks with DIFFERENT inputs per rank in all 3 modes!
        for mode, rate in (("sigmas_dp", None), ("prop", 0.004), ("sign", 0.004)):
            torch.manual_seed(77)
            router = TopKRouter(
                in_features=16,
                num_experts=8,
                topk=2,
                bias=True,
                bias_update_rate=rate,
                bias_mode=mode,
                bias_alpha=0.25,
                score_func="sigmoid",
            )
            # Patch hsdp group to WORLD for CPU Gloo test
            with (
                mock.patch("xllm.modules.moe.router.get_hybrid_shard_data_parallel_group", return_value=None),
                mock.patch("xllm.modules.moe.router.get_hybrid_shard_data_parallel_world_size", return_value=world_size),
            ):
                for step in range(5):
                    gen = torch.Generator()
                    gen.manual_seed(1000 * rank + step)
                    x = torch.randn(2, 8, 16, generator=gen, requires_grad=True)
                    scores, _idx, _tpe, _aux = router(x)
                    scores.sum().backward()
                    router.weight.grad = None

            # Verify bit-exact router.bias across all ranks!
            gathered = [torch.empty_like(router.bias) for _ in range(world_size)]
            dist.all_gather(gathered, router.bias)
            for other in gathered[1:]:
                assert torch.equal(gathered[0], other), f"mode={mode} bias diverged across ranks!"
            assert router.bias.abs().sum().item() > 0.0, f"mode={mode} bias did not update!"

        # 2. Build 2-D HSDP (Replicate=2, Shard=2) MoE Transformer on 4 Gloo ranks, check DesyncMonitor & HealthMetricCollector
        torch.manual_seed(99)
        tok = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
        cfg = _moe_tiny_cfg(moe_router_bias_mode="sigmas_dp", moe_router_bias_update_rate=None)
        model = Transformer(cfg, tok)
        mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("rep", "shard"))
        for layer in model.layers:
            fully_shard(layer, mesh=mesh_2d)
        fully_shard(model, mesh=mesh_2d)

        entries = classify_replicated_tensors(model)
        buf_entries = [e for e in entries if e.kind == "buffer"]
        param_entries = [e for e in entries if e.kind == "param"]
        assert len(buf_entries) == cfg.num_layers  # router.bias per layer
        assert len(param_entries) > 0  # HSDP Replicate() params

        # Clean check passes (including GroupRMSNorm.weight == 0.0 at init — no false positive!)
        mon = DesyncMonitor(model, param_atol=1e-6, param_rtol=1e-5, abort_on_violation=True)
        rec = mon.check(step=1, attempt_start_step=0, phase="step")
        assert rec["violated"] is False
        assert rec["max_rank_diff/router_bias"] == 0.0
        assert rec["max_rank_diff/norm_gains"] == 0.0
        assert rec["max_rank_diff/replicated_params"] == 0.0

        # 2-D HSDP HealthMetricCollector records MoE matrix norms + moe.norm cleanly!
        hc = HealthMetricCollector(
            enabled=True,
            freq=1,
            num_layers=cfg.num_layers,
            enable_weight_norms=True,
            enable_gradient_norms=False,
        )
        hc.begin_step(1)
        for li in range(cfg.num_layers):
            hc.record_activation(li, torch.ones(2, 4, cfg.model_dim))
        hc.end_forward()
        hc.record_matrix_norms(model, gradient_scale=1.0)
        logged: list[dict] = []

        class _CaptureLogger:
            def log(self, metrics, step, dashboard_metrics=None):
                logged.append(dict(metrics))

        hc.flush(_CaptureLogger(), step=1)
        if rank == 0:
            assert len(logged) == 1
            parsed = ep._parse_health_row(logged[0], n_layers=cfg.num_layers)
            assert parsed["w_body_frob"] > 0.0
            assert parsed["w_mlp_frob"] > 0.0
            assert parsed["dn_up_norm_ratio"] > 0.0
            assert math.isclose(parsed["rms_norm_scale_mean"], 1.0, rel_tol=1e-5)

        # TP 1: Perturb GroupRMSNorm weight by 1e-4 on rank 0 -> aborts on ALL ranks
        norm_p = model.layers[0].moe.norm.weight
        with torch.no_grad():
            if rank == 0:
                norm_p.to_local().add_(1e-4)
        aborted_param = False
        try:
            mon.check(step=2, attempt_start_step=0, phase="step")
        except RuntimeError as exc:
            assert "DESYNC_ABORT" in str(exc)
            aborted_param = True
        assert aborted_param, f"rank {rank} failed to abort on 1e-4 norm gain desync"
        with torch.no_grad():
            if rank == 0:
                norm_p.to_local().sub_(1e-4)

        # TP 2: Perturb router.bias by 1e-7 on rank 1 -> aborts on ALL ranks
        with torch.no_grad():
            if rank == 1:
                model.layers[0].moe.router.bias[0].add_(1e-7)
        aborted_buf = False
        try:
            mon.check(step=3, attempt_start_step=0, phase="step")
        except RuntimeError as exc:
            assert "DESYNC_ABORT" in str(exc)
            assert "kind=buffer" in str(exc)
            aborted_buf = True
        assert aborted_buf, f"rank {rank} failed to abort on 1e-7 router.bias desync"
    finally:
        dist.destroy_process_group()


def test_gloo_multirank_router_desync_and_hsdp_health() -> None:
    port = _find_free_port()
    mp.spawn(_gloo_worker_router_and_desync, args=(4, port), nprocs=4, join=True)


if __name__ == "__main__":
    for fn in (
        test_exact_moe_param_counts_match_spec,
        test_resolve_train_config_moe_all_archs_and_modes_and_cli_parse,
        test_resolve_train_config_rejects_invalid_combinations,
        test_model_conf_and_router_build_all_four_modes_and_roles_and_freezes,
        test_parse_health_row_moe_and_zero_forbidden_leaks,
        test_collect_telemetry_records_desync_receipts_and_n5_exemption,
        test_gloo_multirank_router_desync_and_hsdp_health,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL V2 MOE GATE TESTS PASSED")
