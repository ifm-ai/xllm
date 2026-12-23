#!/usr/bin/env python3
"""Pre-launch replicated-state certification harness for xLLM MoE (#219 Item 2).

Runs the real Transformer MoE model (`moe:tiny`: d=256, L=4, h=kv=2, hd=128, rope=64,
E=8, k=2, h_e=256, vocab=32256), real Muon + per-role AdamW, real FSDP2/HSDP, real
TopKRouter + NormalizedMoE, and deterministic per-dp-rank distinct synthetic token
batches across multi-node GPUs.

Sub-tests:
  - Test A (Primary): 200 steps, production HSDP (fss=min(world, local_world), rep=world//fss, mp=1),
    router bias mode `sigmas_dp` (alpha=0.25); checks buffers + params + optimizer states at
    steps 1, 50, 100, 150, 200.
  - Test B (Cross-Node Param Replica): 20 steps, pure DDP FSDP2 mesh (fss=1, rep=world, mp=1),
    `sigmas_dp`; closes xllm's intra-node HSDP pair loophole by forcing Replicate() across ALL nodes.
  - Test C1/C2/C3 (Modes & EP/MP): 20 steps each for `prop`, `sign`, and `mp=2` (EP=2) with `sigmas_dp`.
  - Test D (Negative Control — Fault Injection): 2 steps with `router.bias` perturbed by +1e-7 on rank 1;
    verifies DesyncMonitor aborts on all ranks with `DESYNC_ABORT`.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import gc
import json
from logging import getLogger
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from xllm.config import AdamWConf, AdamWRoleConf, ModelConf, MuonConf, MuonRoleConf, OptimConf
from xllm.distributed import (
    destroy_model_parallel,
    get_data_parallel_group,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    init_torch_distributed,
    initialize_model_parallel,
)
from xllm.distributed.desync_monitor import DesyncMonitor
from xllm.logger import initialize_logger
from xllm.models import build_model
from xllm.optim import build_optimizer, rescale_grads
from xllm.utils import clip_grad_norm_, set_random_seed

try:
    import wandb

    has_wandb = True
except ImportError:
    has_wandb = False

logger = getLogger()

MOE_TINY_VOCAB = 32256
MOE_TINY_SEQ_LEN = 512
MOE_TINY_BATCH = 4
MUON_ARMS = {
    "A0_unif": (0.002894, 0.009002, 0.002894, 0.009002),
    "A1_proB": (0.003951, 0.012288, 0.002253, 0.007008),
    "A3_rho_ctrl": (0.003951, 0.006594, 0.002253, 0.011562),
}

DEFAULT_LINT_TARGETS = [
    "xllm/modules/moe",
    "xllm/models/fused_blocks/moe.py",
    "xllm/models/fused_blocks/transformer/moe.py",
    "xllm/modules/rms_norm.py",
    "xllm/modules/layer_norm.py",
]


def _build_moe_tiny_model_cfg(
    *,
    bias_mode: str,
    bias_alpha: float = 0.25,
    bias_update_rate: Optional[float] = None,
    seq_len: int = MOE_TINY_SEQ_LEN,
) -> ModelConf:
    return ModelConf(
        arch="transformer",
        ddp_backend="fsdp2",
        num_layers=4,
        model_dim=256,
        chunk_size=seq_len,
        num_heads=2,
        num_kv_heads=2,
        head_dim=128,
        v_head_dim=128,
        rope_head_dim=64,
        rope_base=500000,
        qknorm=True,
        apply_rmsnorm=True,
        rmsnorm_eps=1e-6,
        layernorm_eps=1e-5,
        layernorm_num_groups=1,
        swiglu=True,
        ffn_hidden_dim=512,
        num_experts=8,
        num_activated_experts=2,
        num_shared_experts=0,
        num_dense_layers=0,
        expert_inter_dim=256,
        moe_expert_backend="torch",
        moe_permutation_backend="triton",
        moe_router_score_func="sigmoid",
        moe_router_bias=True,
        moe_router_bias_mode=bias_mode,
        moe_router_bias_alpha=bias_alpha,
        moe_router_bias_update_rate=bias_update_rate,
        causal_attn_backend="xattn",
        sca_backend="xattn",
        fused_block=False,
        layerwise_ckpt=False,
        init_mode="gaussian",
        init_embed_std=0.051,
        init_logits_std=0.051,
        embed_multiplier=math.sqrt(4.0 / 6.0),
        vocab_size=MOE_TINY_VOCAB,
    )


def _build_optim_cfg(muon_arm: Optional[str] = None, split_roles: bool = True) -> OptimConf:
    cfg = OptimConf(
        optimizer="muon",
        muon=MuonConf(
            lr=0.004,
            weight_decay=0.04,
            momentum=0.90,
            nesterov=False,
            adjust_lr="rms_norm",
            per_head=False,
            scale_shape="block",
        ),
        adamw=AdamWConf(
            lr=0.002,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.98,
            epsilon=1e-8,
            embed=AdamWRoleConf(lr=0.032, epsilon=1e-8, weight_decay=0.0),
            hidden_vector=AdamWRoleConf(lr=0.016, epsilon=1e-8, weight_decay=0.0),
            final_norm=AdamWRoleConf(lr=0.002, epsilon=1e-8, weight_decay=0.0),
            readout=AdamWRoleConf(lr=0.004, epsilon=1e-8, weight_decay=0.0),
        ),
        warmup=5,
        clip=1.0,
        scheduler="constant",
    )
    if muon_arm is not None:
        attn_lr, attn_wd, expert_lr, expert_wd = MUON_ARMS[muon_arm]
        cfg.muon.lr, cfg.muon.weight_decay = attn_lr, attn_wd
        if split_roles:
            cfg.muon.attn = MuonRoleConf(lr=attn_lr, weight_decay=attn_wd)
            cfg.muon.expert = MuonRoleConf(lr=expert_lr, weight_decay=expert_wd)
    return cfg


def _pairwise_bit_mismatches(model, ref_model, optimizer, ref_optimizer, loss, ref_loss) -> int:
    """One local count, reduced over ranks in the caller; no persistent runtime parameter identities."""
    pairs = [(p, q) for (_, p), (_, q) in zip(model.named_parameters(), ref_model.named_parameters())]
    for (_, p), (_, q) in zip(model.named_parameters(), ref_model.named_parameters()):
        if set(optimizer.state[p]) != set(ref_optimizer.state[q]):
            raise RuntimeError("MUON269_OPTIMIZER_STATE_KEYS")
        pairs.extend((state, ref_optimizer.state[q][key]) for key, state in optimizer.state[p].items()
                     if torch.is_tensor(state))
    count = sum(not torch.equal(a.detach().to_local() if hasattr(a, "to_local") else a,
                              b.detach().to_local() if hasattr(b, "to_local") else b) for a, b in pairs)
    count_keys = all(len(optimizer.state[p]) == len(ref_optimizer.state[q])
                     for (_, p), (_, q) in zip(model.named_parameters(), ref_model.named_parameters()))
    return int(count + (0 if count_keys else 1) + (0 if torch.equal(loss, ref_loss) else 1))


def _make_synthetic_batch(
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    dp_rank: int,
    step: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-dp-rank distinct token batch (identical across MP ranks in the same DP rank)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 10007 * int(dp_rank) + 31 * int(step))
    tokens = torch.randint(3, vocab_size, (batch_size, seq_len), generator=gen, device=device, dtype=torch.int64)
    tokens[:, 0] = 1  # bos_id
    targets = torch.roll(tokens, shifts=-1, dims=1)
    targets[:, -1] = 2  # eos_id
    return tokens, targets


def _expected_all_to_all_calls(optimizer, reference, steps: int) -> int:
    """Local plans have no transport; each cross-rank Muon plan has two passes per step."""
    return (2 * optimizer.has_remote + (2 * reference[1].has_remote if reference is not None else 0)) * steps


def _count_muon_transport(optimizer, reference):
    """Count only each optimizer's own fused pass, excluding EP token transport and monitors."""
    counts = {"orthogonalize": 0, "all_to_all": 0}
    active = False
    real_all_to_all = dist.all_to_all_single

    def wrap(step, count_orthogonalize):
        def counted_step():
            nonlocal active
            if count_orthogonalize:
                counts["orthogonalize"] += 1
            active = True
            try:
                step()
            finally:
                active = False
        return counted_step

    optimizer._orthogonalize = wrap(optimizer._orthogonalize, True)
    if reference is not None:
        reference[1]._orthogonalize = wrap(reference[1]._orthogonalize, False)

    def counted_all_to_all(*args, **kwargs):
        if active:
            counts["all_to_all"] += 1
        return real_all_to_all(*args, **kwargs)

    return counts, counted_all_to_all


def _run_subtest(
    *,
    name: str,
    steps: int,
    muon_arm: Optional[str] = None,
    check_steps: set[int],
    mp_size: int,
    fully_sharded_size: int,
    bias_mode: str,
    bias_alpha: float = 0.25,
    bias_update_rate: Optional[float] = None,
    include_optimizer: bool = False,
    max_param_rel_tol: float = 0.0,
    fault_inject_step: Optional[int] = None,
    expect_abort: bool = False,
    seed: int = 1234,
    seq_len: int = MOE_TINY_SEQ_LEN,
    batch_size: int = MOE_TINY_BATCH,
    wandb_step_offset: int = 0,
    log_wandb: bool = False,
    is_master: bool = False,
) -> Dict[str, Any]:
    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    assert world_size % mp_size == 0, f"world_size={world_size} not divisible by mp_size={mp_size}"
    dp_size = world_size // mp_size
    assert dp_size % fully_sharded_size == 0, f"dp_size={dp_size} not divisible by fss={fully_sharded_size}"
    replicated_size = dp_size // fully_sharded_size

    if is_master:
        logger.info(
            f"[Subtest {name}] starting: world={world_size}, mp={mp_size}, dp={dp_size}, "
            f"fss={fully_sharded_size}, rep={replicated_size}, steps={steps}, bias_mode={bias_mode}, "
            f"max_param_rel_tol={max_param_rel_tol}, fault_inject_step={fault_inject_step}"
        )

    destroy_model_parallel()
    initialize_model_parallel(model_parallel_size=mp_size, context_parallel_size=1, timeout=600)
    dp_rank = get_data_parallel_rank()
    device = torch.device("cuda", torch.cuda.current_device())

    # Synchronize RNG across all ranks before model init so every rank starts bit-identical.
    set_random_seed(seed)
    model_cfg = _build_moe_tiny_model_cfg(
        bias_mode=bias_mode,
        bias_alpha=bias_alpha,
        bias_update_rate=bias_update_rate,
        seq_len=seq_len,
    )
    tokenizer = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0, vocab_size=MOE_TINY_VOCAB)
    model = build_model(
        model_cfg,
        dtype="bf16",
        fully_sharded_size=fully_sharded_size,
        fp32_reduce_scatter=True,
        reshard_after_forward=True,
        forward_prefetch=False,
        tokenizer=tokenizer,
    )
    optim_cfg = _build_optim_cfg(muon_arm)
    optimizer, scheduler = build_optimizer(model, optim_cfg, total_steps=steps, param_dtype="bf16")
    reference = None
    if muon_arm == "A0_unif" and include_optimizer:
        set_random_seed(seed)
        ref_model = build_model(
            copy.deepcopy(model_cfg),
            dtype="bf16",
            fully_sharded_size=fully_sharded_size,
            fp32_reduce_scatter=True,
            reshard_after_forward=True,
            forward_prefetch=False,
            tokenizer=tokenizer,
        )
        reference = (ref_model, *build_optimizer(ref_model, _build_optim_cfg(muon_arm, split_roles=False),
                                                total_steps=steps, param_dtype="bf16"))

    transport_counts, counted_all_to_all = _count_muon_transport(optimizer, reference)
    real_all_to_all = dist.all_to_all_single

    fqn_sha256 = hashlib.sha256("\n".join(optimizer._muon_fqns).encode()).hexdigest()
    role_hyperparameters = {
        g["role"]: {"lr": g["lr"], "weight_decay": g["weight_decay"], "initial_lr": g["initial_lr"]}
        for g in optimizer.param_groups if g.get("role", "").startswith("muon_")
    }
    expected_all_to_all_calls = _expected_all_to_all_calls(optimizer, reference, steps)
    has_remote = optimizer.has_remote
    dist.all_to_all_single = counted_all_to_all
    monitor = DesyncMonitor(
        model,
        param_atol=0.0,
        param_rtol=0.0,
        abort_on_violation=True,
        strict_params=True,
        max_param_rel_tol=max_param_rel_tol,
        optim_atol=max_param_rel_tol,
    )

    max_buf_diff = 0.0
    max_buf_bit_mismatches = 0
    max_param_bit_mismatches = 0
    max_param_rel = 0.0
    max_optim_diff = 0.0
    max_router_diff = 0.0
    all_finite = True
    violated = False
    legacy_parity_bit_mismatches = 0
    aborted_with_desync = False
    abort_msg: Optional[str] = None
    checks_run: List[int] = []

    try:
        for step in range(1, steps + 1):
            x, y = _make_synthetic_batch(
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=MOE_TINY_VOCAB,
                seed=seed,
                dp_rank=dp_rank,
                step=step,
                device=device,
            )
            tok_loss, _aux_loss, _ = model(
                tokens=x,
                targets=y,
                token_mask=None,
                multi_segments=True,
                moe_router_load_balancing_type=None,
                attn_stability_control=0,
                deterministic=True,
            )
            finite = torch.isfinite(tok_loss).all().to(dtype=torch.int64)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            all_finite = all_finite and finite.item() == 1
            if finite.item() != 1:
                raise RuntimeError(f"[Subtest {name}] MUON269_NONFINITE_LOSS at step {step}")
            num_tokens = torch.tensor(tok_loss.numel(), dtype=torch.int64, device=device)
            dist.all_reduce(num_tokens, group=get_data_parallel_group())
            num_tokens_per_rank = num_tokens / float(get_data_parallel_world_size())
            loss = tok_loss.sum() / (num_tokens_per_rank + 1e-6).to(tok_loss)
            loss.backward()
            ref_loss = None
            if reference is not None:
                ref_model, ref_optimizer, ref_scheduler = reference
                ref_tok_loss, _, _ = ref_model(
                    tokens=x, targets=y, token_mask=None, multi_segments=True,
                    moe_router_load_balancing_type=None, attn_stability_control=0, deterministic=True,
                )
                ref_loss = ref_tok_loss.sum() / (num_tokens_per_rank + 1e-6).to(tok_loss)
                ref_loss.backward()
                clip_grad_norm_(fsdp_module=ref_model, max_norm=optim_cfg.clip)
                rescale_grads(ref_model, scale=1.0)
                ref_optimizer.step()
                ref_scheduler.step()
                ref_optimizer.zero_grad()

            clip_grad_norm_(fsdp_module=model, max_norm=optim_cfg.clip)
            rescale_grads(model, scale=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if reference is not None:
                differences = torch.tensor(_pairwise_bit_mismatches(
                    model, ref_model, optimizer, ref_optimizer, tok_loss, ref_tok_loss,
                ), dtype=torch.int64, device=device)
                dist.all_reduce(differences, op=dist.ReduceOp.SUM)
                legacy_parity_bit_mismatches += int(differences.item())

            if fault_inject_step is not None and step == fault_inject_step:
                # Negative control: perturb router.bias by 1e-7 strictly on global_rank == 1
                if global_rank == 1:
                    with torch.no_grad():
                        model.layers[0].moe.router.bias[0].add_(1e-7)

            if step in check_steps:
                rec = monitor.check(
                    step=step,
                    attempt_start_step=0,
                    phase="step",
                    mlogger=None,
                    optimizer=optimizer if include_optimizer else None,
                    include_optimizer=include_optimizer,
                )
                checks_run.append(step)
                all_finite = all_finite and bool(rec["all_finite"])
                violated = violated or bool(rec["violated"])
                max_router_diff = max(max_router_diff, float(rec["max_rank_diff/router_bias"]))
                max_buf_diff = max(max_buf_diff, float(rec["max_rank_diff/all_buffers"]))
                max_buf_bit_mismatches = max(
                    max_buf_bit_mismatches,
                    int(rec["max_rank_diff/router_bias_bit_mismatches"]),
                    int(rec["max_rank_diff/all_buffers_bit_mismatches"]),
                )
                max_param_bit_mismatches = max(
                    max_param_bit_mismatches, int(rec["max_rank_diff/replicated_params_bit_mismatches"]),
                )
                max_param_rel = max(max_param_rel, float(rec["max_rank_diff/replicated_params_rel"]))
                max_optim_diff = max(max_optim_diff, float(rec["max_rank_diff/optim_max_diff"]))

                if log_wandb and is_master and has_wandb and wandb.run is not None:
                    wb_payload = {
                        k: float(v)
                        for k, v in rec.items()
                        if k.startswith("max_rank_diff/") and isinstance(v, (int, float))
                    }
                    wb_payload.update({
                        "legacy_parity/weights_momenta_loss_bit_mismatches": float(legacy_parity_bit_mismatches),
                        f"subtest_{name}/orthogonalize_calls": float(transport_counts["orthogonalize"]),
                        f"subtest_{name}/all_to_all_calls": float(transport_counts["all_to_all"]),
                        **{f"lr/{g['role']}": float(g["lr"]) for g in optimizer.param_groups
                           if g.get("role", "").startswith("muon_")},
                        f"subtest_{name}/router_bias_diff": float(rec["max_rank_diff/router_bias"]),
                        f"subtest_{name}/replicated_params_rel": float(rec["max_rank_diff/replicated_params_rel"]),
                    })
                    wandb.log(wb_payload, step=wandb_step_offset + step)

                if is_master:
                    logger.info(
                        f"[Subtest {name}] step={step}/{steps} PASS: "
                        f"router_bias={rec['max_rank_diff/router_bias']:.3e}, "
                        f"rb_bmm={int(rec['max_rank_diff/router_bias_bit_mismatches'])}, "
                        f"rep_params_rel={rec['max_rank_diff/replicated_params_rel']:.3e}, "
                        f"optim_diff={rec['max_rank_diff/optim_max_diff']:.3e}, "
                        f"wall_ms={rec['max_rank_diff/check_wall_ms']:.1f}"
                    )
    except RuntimeError as exc:
        if "DESYNC_ABORT" in str(exc) and expect_abort:
            aborted_with_desync = True
            abort_msg = str(exc)
        else:
            raise
    finally:
        dist.all_to_all_single = real_all_to_all
        if reference is not None:
            del ref_model, ref_optimizer, ref_scheduler
        del reference
        del optimizer, scheduler, model, monitor
        destroy_model_parallel()
        gc.collect()
        torch.cuda.empty_cache()

    if expect_abort:
        flag = torch.tensor([1 if aborted_with_desync else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        all_aborted = bool(flag.item() == 1)
        if not all_aborted:
            raise RuntimeError(
                f"[Subtest {name}] NEGATIVE CONTROL FAILED: DesyncMonitor did not abort on all ranks!"
            )
        if is_master:
            logger.info(f"[Subtest {name}] NEGATIVE CONTROL PASS: all ranks raised DESYNC_ABORT ({abort_msg})")
        return {
            "name": name,
            "steps": steps,
            "mp_size": mp_size,
            "fully_sharded_size": fully_sharded_size,
            "replicated_size": replicated_size,
            "bias_mode": bias_mode,
            "fault_injection_aborted": True,
            "abort_message": abort_msg,
        }

    passed = (all_finite and not violated and legacy_parity_bit_mismatches == 0
              and max_buf_diff == max_buf_bit_mismatches == max_param_bit_mismatches == 0
              and max_router_diff == max_param_rel == max_optim_diff == 0.0
              and include_optimizer and transport_counts["orthogonalize"] == steps
              and transport_counts["all_to_all"] == expected_all_to_all_calls)
    if not passed:
        raise RuntimeError(
            f"[Subtest {name}] MUON269_CERTIFICATION_FAILED: finite={all_finite}, violated={violated}, "
            f"parity_bits={legacy_parity_bit_mismatches}, buffer={max_buf_diff}, bits={max_buf_bit_mismatches}, "
            f"router={max_router_diff}, params={max_param_rel}, optimizer={max_optim_diff}, "
            f"orthogonalize_calls={transport_counts['orthogonalize']}/{steps}, "
            f"all_to_all_calls={transport_counts['all_to_all']}/{expected_all_to_all_calls}"
        )
    return {
        "name": name,
        "steps": steps,
        "check_steps": checks_run,
        "mp_size": mp_size,
        "fully_sharded_size": fully_sharded_size,
        "replicated_size": replicated_size,
        "bias_mode": bias_mode,
        "include_optimizer": include_optimizer,
        "strict_params": True,
        "muon_arm": muon_arm,
        "muon_canonical_fqn_sha256": fqn_sha256,
        "muon_role_hyperparameters": role_hyperparameters,
        "fused_newton_schulz_calls": transport_counts["orthogonalize"],
        "has_remote_transport": bool(has_remote),
        "actual_all_to_all_calls": transport_counts["all_to_all"],
        "expected_all_to_all_calls": expected_all_to_all_calls,
        "legacy_parity_weights_momenta_loss_bit_mismatches": legacy_parity_bit_mismatches,
        "all_finite": all_finite,
        "violated": violated,
        "max_rank_diff/router_bias": max_router_diff,
        "max_rank_diff/replicated_param_bit_mismatches": max_param_bit_mismatches,
        "max_rank_diff/replicated_params_rel": max_param_rel,
        "max_rank_diff/optim_max_diff": max_optim_diff,
        "max_buffer_diff": max_buf_diff,
        "max_buffer_bit_mismatches": max_buf_bit_mismatches,
        "max_param_rel_diff": max_param_rel,
        "max_optim_diff": max_optim_diff,
        "passed": True,
    }


def _git_head_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return os.environ.get("XLLM_CODE_SHA", "unknown")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.tmp.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    parser = argparse.ArgumentParser(description="Pre-launch replicated-state certification harness for xLLM MoE.")
    parser.add_argument("--subtest", choices=("all", "A", "B", "C1", "C2", "C3", "D"), default="all")
    parser.add_argument("--steps-a", type=int, default=200)
    parser.add_argument("--muon-arm", choices=tuple(MUON_ARMS), default="A0_unif")
    parser.add_argument("--steps-short", type=int, default=20)
    parser.add_argument("--max-param-rel-tol", type=float, default=0.0)
    parser.add_argument("--cert-out", type=Path, default=None)
    parser.add_argument("--code-repo", type=str, default="ifm-ai/xllm")
    parser.add_argument("--code-sha", type=str, default="")
    parser.add_argument("--container-sha256", type=str, default="")
    parser.add_argument("--distributed-lint-exit-code", type=int, default=0)
    parser.add_argument("--log_wandb", type=str, default="false")
    parser.add_argument("--wandb_entity", type=str, default="mbzuai-llm")
    parser.add_argument("--wandb_project", type=str, default="v2-moe-gate-cert")
    parser.add_argument("--wandb_name", type=str, default="")
    args = parser.parse_args(argv)
    if args.subtest == "all" and args.muon_arm != "A0_unif":
        parser.error("The A/B/C1/C2/C3/D certificate uses A0_unif; run individual A1/A3 smokes with --subtest A.")
    if args.subtest in ("all", "A") and args.steps_a < (20 if args.muon_arm == "A0_unif" else 50):
        parser.error("A0 needs >=20 parity steps; A1/A3 smokes need >=50 steps.")

    initialize_logger()
    _is_slurm, global_rank, world_size = init_torch_distributed(timeout=600)
    local_world_size = int(
        os.environ.get("LOCAL_WORLD_SIZE")
        or os.environ.get("SLURM_GPUS_ON_NODE")
        or str(torch.cuda.device_count())
    )
    nnodes = max(1, world_size // max(1, local_world_size))
    is_master = global_rank == 0

    if world_size < 2:
        raise RuntimeError(f"replicated_state_test requires world_size >= 2, got {world_size}")

    enable_wandb = args.log_wandb.lower() == "true" and has_wandb and is_master
    wandb_url: Optional[str] = None
    if enable_wandb:
        slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
        run_name = args.wandb_name or f"replicated_state_cert_j{slurm_job_id}"
        wb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config={
                "subtest": args.subtest,
                "muon_arm": args.muon_arm,
                "steps_a": args.steps_a,
                "steps_short": args.steps_short,
                "world_size": world_size,
                "local_world_size": local_world_size,
                "nodes": nnodes,
                "max_param_rel_tol": args.max_param_rel_tol,
                "slurm_job_id": slurm_job_id,
            },
        )
        if wb_run is not None:
            wandb_url = getattr(wb_run, "url", None)

    primary_fss = min(world_size, local_world_size)
    if primary_fss == world_size and world_size >= 2:
        # Single-node fallback: force replicated_size=2 so HSDP param replication is exercised
        primary_fss = world_size // 2
    primary_rep = world_size // primary_fss

    subtests_out: Dict[str, Any] = {}
    step_cursor = 0

    run_list = (
        ["A", "B", "C1", "C2", "C3", "D"]
        if args.subtest == "all"
        else [args.subtest]
    )

    for st_name in run_list:
        if st_name == "A":
            steps_a = args.steps_a
            checks_a = {1, steps_a} | {s for s in (50, 100, 150) if s < steps_a}
            res = _run_subtest(
                name="A",
                steps=steps_a,
                check_steps=checks_a,
                mp_size=1,
                fully_sharded_size=primary_fss,
                bias_mode="sigmas_dp",
                bias_alpha=0.25,
                include_optimizer=True,
                max_param_rel_tol=args.max_param_rel_tol,
                wandb_step_offset=step_cursor,
                log_wandb=enable_wandb,
                muon_arm=args.muon_arm,
                is_master=is_master,
            )
            step_cursor += steps_a
        elif st_name == "B":
            steps_b = args.steps_short
            checks_b = {1, max(1, steps_b // 2), steps_b}
            res = _run_subtest(
                name="B",
                steps=steps_b,
                check_steps=checks_b,
                mp_size=1,
                fully_sharded_size=1,
                bias_mode="sigmas_dp",
                bias_alpha=0.25,
                include_optimizer=True,
                max_param_rel_tol=args.max_param_rel_tol,
                wandb_step_offset=step_cursor,
                log_wandb=enable_wandb,
                muon_arm=args.muon_arm,
                is_master=is_master,
            )
            step_cursor += steps_b
        elif st_name == "C1":
            steps_c = args.steps_short
            checks_c = {1, max(1, steps_c // 2), steps_c}
            res = _run_subtest(
                name="C1",
                steps=steps_c,
                check_steps=checks_c,
                mp_size=1,
                fully_sharded_size=primary_fss,
                bias_mode="prop",
                bias_update_rate=0.004,
                include_optimizer=True,
                max_param_rel_tol=args.max_param_rel_tol,
                wandb_step_offset=step_cursor,
                log_wandb=enable_wandb,
                muon_arm=args.muon_arm,
                is_master=is_master,
            )
            step_cursor += steps_c
        elif st_name == "C2":
            steps_c = args.steps_short
            checks_c = {1, max(1, steps_c // 2), steps_c}
            res = _run_subtest(
                name="C2",
                steps=steps_c,
                check_steps=checks_c,
                mp_size=1,
                fully_sharded_size=primary_fss,
                bias_mode="sign",
                bias_update_rate=0.004,
                include_optimizer=True,
                max_param_rel_tol=args.max_param_rel_tol,
                wandb_step_offset=step_cursor,
                log_wandb=enable_wandb,
                muon_arm=args.muon_arm,
                is_master=is_master,
            )
            step_cursor += steps_c
        elif st_name == "C3":
            if world_size < 4 or (world_size // 2) % 2 != 0:
                raise RuntimeError(f"Subtest C3 (mp=2, rep=2) requires world_size >= 4 divisible by 4, got {world_size}")
            steps_c = args.steps_short
            checks_c = {1, max(1, steps_c // 2), steps_c}
            c3_dp = world_size // 2
            c3_fss = c3_dp // 2
            res = _run_subtest(
                name="C3",
                steps=steps_c,
                check_steps=checks_c,
                mp_size=2,
                fully_sharded_size=c3_fss,
                bias_mode="sigmas_dp",
                bias_alpha=0.25,
                include_optimizer=True,
                max_param_rel_tol=args.max_param_rel_tol,
                wandb_step_offset=step_cursor,
                log_wandb=enable_wandb,
                muon_arm=args.muon_arm,
                is_master=is_master,
            )
            step_cursor += steps_c
        elif st_name == "D":
            # In standalone `--subtest D`, let DESYNC_ABORT propagate (non-zero exit).
            # In `--subtest all`, catch & verify all ranks aborted cleanly so cert can be written.
            res = _run_subtest(
                name="D",
                steps=2,
                check_steps={1, 2},
                mp_size=1,
                fully_sharded_size=primary_fss,
                bias_mode="sigmas_dp",
                bias_alpha=0.25,
                include_optimizer=True,
                max_param_rel_tol=args.max_param_rel_tol,
                fault_inject_step=1,
                expect_abort=(args.subtest == "all"),
                wandb_step_offset=step_cursor,
                log_wandb=False,
                muon_arm=args.muon_arm,
                is_master=is_master,
            )
        else:
            raise ValueError(f"Unknown subtest: {st_name}")

        subtests_out[st_name] = res
        if is_master:
            logger.info(f"MUON269_RESULT {json.dumps(res, sort_keys=True)}")
        dist.barrier()

    if is_master and args.cert_out is not None and args.subtest == "all":
        repo_root = Path(__file__).resolve().parents[2]
        code_sha = args.code_sha.strip() or _git_head_sha(repo_root)
        pass_subtests = [subtests_out[k] for k in ("A", "B", "C1", "C2", "C3")]
        all_finite = all(s["all_finite"] for s in pass_subtests)
        violated = any(s["violated"] for s in pass_subtests)
        parity_bits = max(s["legacy_parity_weights_momenta_loss_bit_mismatches"] for s in pass_subtests)
        cert_payload: Dict[str, Any] = {
            "schema_version": 1,
            "code_repo": args.code_repo,
            "code_sha": code_sha,
            "container_sha256": args.container_sha256.strip(),
            "distributed_lint_exit_code": int(args.distributed_lint_exit_code),
            "distributed_lint_targets": list(DEFAULT_LINT_TARGETS),
            "steps": int(args.steps_a),
            "dp_ranks": int(world_size),
            "nodes": int(nnodes),
            "fully_sharded_size": int(primary_fss),
            "replicated_size": int(primary_rep),
            "cross_node_param_replica_verified": bool(nnodes >= 2 and subtests_out["B"]["passed"]),
            "mp_ep_verified": bool(subtests_out["C3"]["passed"]),
            "fault_injection_aborted": bool(subtests_out["D"]["fault_injection_aborted"]),
            "router_bias_modes_tested": ["sigmas_dp", "prop", "sign"],
            "max_buffer_diff": max(float(s["max_buffer_diff"]) for s in pass_subtests),
            "max_buffer_bit_mismatches": max(int(s["max_buffer_bit_mismatches"]) for s in pass_subtests),
            "max_param_bit_mismatches": max(int(s["max_rank_diff/replicated_param_bit_mismatches"])
                                            for s in pass_subtests),
            "max_param_rel_diff": max(float(s["max_param_rel_diff"]) for s in pass_subtests),
            "max_param_rel_tol": float(args.max_param_rel_tol),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
            "wandb_url": wandb_url or "",
            "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "subtests": subtests_out,
        }
        cert_payload.update({
            "muon_groups_arm": args.muon_arm,
            "muon_canonical_fqn_sha256": subtests_out["A"]["muon_canonical_fqn_sha256"],
            "muon_role_hyperparameters": subtests_out["A"]["muon_role_hyperparameters"],
            "all_finite": all_finite,
            "violated": violated,
            "include_optimizer": all(s["include_optimizer"] for s in pass_subtests),
            "strict_params": all(s["strict_params"] for s in pass_subtests),
            "max_legacy_parity_bit_mismatches": parity_bits,
            "one_fused_newton_schulz_pass_per_step": all(
                s["fused_newton_schulz_calls"] == s["steps"]
                and s["actual_all_to_all_calls"] == s["expected_all_to_all_calls"]
                for s in pass_subtests
            ),
            "max_rank_diff": {
                key: max(float(s[f"max_rank_diff/{key}"]) for s in pass_subtests)
                for key in ("router_bias", "replicated_params_rel", "optim_max_diff")
            },
        })
        cert_payload["max_rank_diff"]["all_buffers"] = max(float(s["max_buffer_diff"]) for s in pass_subtests)
        cert_payload["certification_passed"] = (
            all(s["passed"] for s in pass_subtests)
            and subtests_out["D"]["fault_injection_aborted"]
            and all_finite and not violated and parity_bits == 0
            and cert_payload["include_optimizer"] and cert_payload["strict_params"]
            and cert_payload["one_fused_newton_schulz_pass_per_step"]
            and cert_payload["distributed_lint_exit_code"] == 0
            and cert_payload["max_buffer_bit_mismatches"] == 0 and cert_payload["max_param_bit_mismatches"] == 0
            and all(value == 0.0 for value in cert_payload["max_rank_diff"].values())
            and len({s["muon_canonical_fqn_sha256"] for s in pass_subtests}) == 1
        )
        if not cert_payload["certification_passed"]:
            raise RuntimeError(f"MUON269_CERTIFICATION_FAILED: {cert_payload}")
        _atomic_write_json(args.cert_out, cert_payload)
        logger.info(f"MUON269_CERTIFICATION_OK {args.cert_out}")

    if enable_wandb and wandb.run is not None:
        wandb.finish()

    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
