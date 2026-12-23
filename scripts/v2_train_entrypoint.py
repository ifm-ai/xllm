#!/usr/bin/env python3
"""v2 sealed runner trainer entrypoint for xllm (Dense-384/768/1280 & MoE-536M/1.74B/3.36B pinned base configs).

Invoked by v2/pinned_trainer.py with:
  --knob-diff-json <path>
  --telemetry-out <path>
  --log_wandb true
  --wandb_entity mbzuai-llm
  --wandb_project <v2-sealed-target_id>

Maps validated knob_diff.json onto the pinned Dense or MoE base config, rejects any unhandled
or conflicting knob, launches torchrun --nproc_per_node=<gpus> against this snapshot's train.py
(injecting top-level W&B metadata), enforces runtime DesyncMonitor receipts on MoE runs, and
collects exact FIELD_SCHEMA_V1 weight/grad/norm/drift measurements plus sealed train/eval loss
into --telemetry-out (JSONL).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import socket
import stat
import subprocess
import sys
import tempfile
from typing import Any


TOKENIZER_PATH = "/mnt/weka/shrd/k2m/xuezhe.ma/data/tokenizers/jais32k_enx10_codex6.5_arax5_3digits"

VAL_FILES = (
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/High__jsonl.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/Medium-High__jsonl.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/TxT360-QA.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/opencoder.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/stack-edu-jsonl.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/math_rewrite_dataset.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/arabic.val.jsonl,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/VAL/reasoning.val.jsonl"
)

DATA_MIX = (
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/nltk-web-QS-shuffled-High-randomized-questions_merged:0.04:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/High-Quality:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/High-Quality-Synthetic:0.05:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Medium-High:0.043:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Medium-High-Quality:0.02:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Medium-High-Quality-Synthetic:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Nemotron-CC-v2.1-above-medium:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Diverse-QA:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/TxT360-QA:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/opencoder:0.08:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Nemotron-Pretraining-Code:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Nemotron-CC-Code-v1:0.019:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/stack-edu-jsonl:0.005:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/code_solutions_no_reasoning_8k_clean_oss_removal:0.035:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/code_solutions_no_reasoning_8k-hard_clean_oss_removal:0.027:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/code_solutions_with_reasoning_16k_clean_oss_removal:0.0185:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/code_solutions_with_reasoning_16k-hard_clean_oss_removal:0.0115:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/synthetic_code_solutions_opencoder_with_think_cleaned_oss_removal:0.02:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/code_prompts_all_knobs_8k_dataset_cleaned_oss_removal:0.005:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Nemotron-CC-Math-v1:0.012:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/math_qwen_no_think_dataset_filtered:0.04:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/math_oss_dataset_filtered_clean:0.05:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/math_rewrite_dataset:0.026:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/math_dialogue_dataset_100k_chunks:0.01:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/agentic-math-dialogue_cleaned_oss_removal_v2:0.005:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/nemotron_merged_no_think:0.0175:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/pretrain_output_cleaned_oss_removal:0.004:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Nemotron-Pretraining-SFT:0.022:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/3efforts_pretrain_16k:0.005:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/reasoning:0.0525:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/general_full:0.03:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/planning:0.041:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/ai:0.0155:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/games:0.007:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/shaurya-other:0.018:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/rewrite:0.02:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/codeio:0.0015:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/arabic:0.022:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/french:0.015:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/hindi:0.004:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/Translated-Diverse-QA-merged:0.014:text:text,"
    "/mnt/weka/shrd/k2m/mikhail.yurochkin/merged_sources/bbq/fineweb2:0.014:text:text"
)

# Pinned Dense-135M arm5 defaults (matching PR #169 / daemon_v4_self_similar_tpp_and_phi_wd_theory)
DEFAULT_VOCAB_SIZE = 32256
DEFAULT_SEQ_LEN = 2048
DEFAULT_HEAD_DIM = 128
DEFAULT_GLOBAL_BATCH = 128  # 16/GPU on 8 GPUs
DEFAULT_VALID_N_BATCHES = 64
DEFAULT_STEPS = 12000
DEFAULT_COOLDOWN_FRAC = 0.20
DEFAULT_ALPHA_MIN = 0.01
DEFAULT_INIT_EMBED_STD = 0.051
DEFAULT_INIT_LOGITS_STD = 0.051
DEFAULT_LR_MAT = 0.005526
DEFAULT_WD_MAT = 0.045241
DEFAULT_MUON_MOMENTUM = 0.90
DEFAULT_RO_LR = 0.004000
DEFAULT_RO_WD = 0.0
DEFAULT_MOE_ROUTER_BIAS_MODE = "sigmas_dp"
DEFAULT_MOE_ROUTER_BIAS_ALPHA = 0.25
DEFAULT_MOE_ROUTER_BIAS_RATE = 0.004
DEFAULT_MOE_DESYNC_CHECK_EVERY = 500
DEFAULT_MOE_FFN_HIDDEN_DIM = 2048

# Strict allowlist of knob_diff keys honoured by this pinned entrypoint (any other key fails closed)
SUPPORTED_KNOB_KEYS: frozenset[str] = frozenset(
    {
        "arch",
        "lr",
        "wd",
        "tau_epoch",
        "n_eq",
        "batch_size",
        "tpp",
        "m_emb",
        "d_model",
        "n_layers",
        "vocab_size",
        "e_over_k",
        "seed",
        "train_steps",
        "cooldown_frac",
        "optimizer",
        "muon_momentum",
        "muon_attn_lr",
        "muon_attn_wd",
        "muon_expert_lr",
        "muon_expert_wd",
        "schedule",
        "init_std",
        "freeze_preln_gains",
        "freeze_readout",
        "save_checkpoint_every",
        "resume_from_run_id",
        "resume_from_step",
        "moe_router_bias_mode",
        "moe_router_bias_alpha",
        "moe_router_bias_rate",
        "ro_lr",
        "ro_wd",
        "desync_check_every",
    }
)

PINNED_DENSE_ARCHS: dict[int, tuple[int, int, int, int, int]] = {
    384: (384, 6, 1024, 3, 3),
    768: (768, 12, 2048, 6, 6),
    1280: (1280, 24, 3584, 10, 10),
}


@dataclass(frozen=True)
class MoEArchSpec:
    name: str
    d_model: int
    n_layers: int
    num_heads: int
    num_kv_heads: int
    num_experts: int
    topk: int
    expert_inter_dim: int
    num_shared_experts: int
    num_dense_layers: int
    default_ro_lr: float

    @property
    def e_over_k(self) -> float:
        return float(self.num_experts) / float(self.topk)


PINNED_MOE_ARCHS: dict[str, MoEArchSpec] = {
    "moe:536m": MoEArchSpec(
        name="moe:536m",
        d_model=1024,
        n_layers=16,
        num_heads=8,
        num_kv_heads=8,
        num_experts=16,
        topk=2,
        expert_inter_dim=512,
        num_shared_experts=0,
        num_dense_layers=0,
        default_ro_lr=0.0015,
    ),
    "moe:1p74b": MoEArchSpec(
        name="moe:1p74b",
        d_model=1024,
        n_layers=16,
        num_heads=8,
        num_kv_heads=8,
        num_experts=64,
        topk=2,
        expert_inter_dim=512,
        num_shared_experts=0,
        num_dense_layers=0,
        default_ro_lr=0.002708,
    ),
    "moe:1p74b_k4": MoEArchSpec(
        name="moe:1p74b_k4",
        d_model=1024,
        n_layers=16,
        num_heads=8,
        num_kv_heads=8,
        num_experts=128,
        topk=4,
        expert_inter_dim=256,
        num_shared_experts=0,
        num_dense_layers=0,
        default_ro_lr=0.003,
    ),
    "moe:3p36b": MoEArchSpec(
        name="moe:3p36b",
        d_model=1024,
        n_layers=16,
        num_heads=8,
        num_kv_heads=8,
        num_experts=128,
        topk=2,
        expert_inter_dim=512,
        num_shared_experts=0,
        num_dense_layers=0,
        default_ro_lr=0.003,
    ),
}

PINNED_DENSE_ARCH_NAMES: frozenset[str] = frozenset({f"dense:{d}" for d in PINNED_DENSE_ARCHS})
PINNED_MOE_ARCH_NAMES: frozenset[str] = frozenset(PINNED_MOE_ARCHS.keys())
PINNED_ARCHS: frozenset[str] = PINNED_DENSE_ARCH_NAMES | PINNED_MOE_ARCH_NAMES
VALID_MOE_ROUTER_BIAS_MODES: frozenset[str] = frozenset({"sigmas_dp", "prop", "sign", "none"})

_RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}\Z", re.ASCII)
_CKPT_DIR_RE = re.compile(r"^checkpoint_(\d+)\Z", re.ASCII)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z", re.ASCII)


def _reject_symlink_components(path: Path) -> None:
    cur = Path("/") if path.is_absolute() else Path(".")
    for part in path.parts:
        if part in {"/", ""}:
            continue
        cur = cur / part
        if os.path.lexists(cur):
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Symlink component forbidden in path: {cur}")


def _check_contained_dir(path: Path, root_real: Path, label: str) -> Path:
    _reject_symlink_components(path)
    if not os.path.lexists(path):
        raise ValueError(f"{label} does not exist: {path}")
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} must be a regular non-symlink directory: {path}")
    real = Path(os.path.realpath(path))
    if not real.is_relative_to(root_real):
        raise ValueError(f"{label} escapes trusted sealed runs root: {real}")
    return real


def _check_contained_file(path: Path, root_real: Path, label: str) -> Path:
    _reject_symlink_components(path)
    if not os.path.lexists(path):
        raise ValueError(f"{label} does not exist: {path}")
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} must be a regular non-symlink file: {path}")
    real = Path(os.path.realpath(path))
    if not real.is_relative_to(root_real):
        raise ValueError(f"{label} escapes trusted sealed runs root: {real}")
    return real


def _resolve_resume_checkpoint_dir(
    sealed_runs_root: Path,
    resume_from_run_id: str,
    resume_from_step: int | None,
    *,
    current_run_id: str | None = None,
    expected_arch: dict[str, Any] | None = None,
    expected_optimizer: str | None = None,
    expected_world_size: int | None = None,
) -> tuple[Path, int, dict[str, Any]]:
    """Resolve and validate a parent run checkpoint strictly inside the trusted sealed runs root."""
    if type(resume_from_run_id) is not str or not _RUN_ID_RE.match(resume_from_run_id):
        raise ValueError(
            f"knob_diff['resume_from_run_id'] must match {_RUN_ID_RE.pattern!r}, got {resume_from_run_id!r}"
        )
    if current_run_id is not None and resume_from_run_id == current_run_id:
        raise ValueError(
            f"knob_diff['resume_from_run_id'] cannot match current run_id {current_run_id!r}"
        )
    if resume_from_step is not None:
        if type(resume_from_step) is not int or resume_from_step < 1 or resume_from_step > 10_000_000:
            raise ValueError(
                f"knob_diff['resume_from_step'] must be int in [1, 10000000], got {resume_from_step!r}"
            )

    _reject_symlink_components(sealed_runs_root)
    if not os.path.lexists(sealed_runs_root):
        raise ValueError(f"sealed_runs_root does not exist: {sealed_runs_root}")
    st_root = os.lstat(sealed_runs_root)
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise ValueError(f"sealed_runs_root must be a regular directory: {sealed_runs_root}")
    runs_root_real = Path(os.path.realpath(sealed_runs_root))

    parent_run_dir = sealed_runs_root / resume_from_run_id
    parent_real = _check_contained_dir(parent_run_dir, runs_root_real, "resume parent run dir")
    if parent_real.parent != runs_root_real:
        raise ValueError(
            f"resume parent run dir must be a direct sibling under {runs_root_real}: {parent_real}"
        )

    checkpoints_dir = parent_run_dir / "train_output" / "checkpoints"
    _check_contained_dir(checkpoints_dir, runs_root_real, "resume checkpoints dir")

    if resume_from_step is not None:
        ckpt_dir = checkpoints_dir / f"checkpoint_{resume_from_step:08d}"
        resolved_step = resume_from_step
    else:
        candidates: list[tuple[int, Path]] = []
        for entry in checkpoints_dir.iterdir():
            m = _CKPT_DIR_RE.match(entry.name)
            if not m:
                continue
            st_ent = os.lstat(entry)
            if stat.S_ISLNK(st_ent.st_mode) or not stat.S_ISDIR(st_ent.st_mode):
                continue
            cfg_file = entry / "config.json"
            if os.path.lexists(cfg_file):
                st_cfg = os.lstat(cfg_file)
                if not stat.S_ISLNK(st_cfg.st_mode) and stat.S_ISREG(st_cfg.st_mode):
                    candidates.append((int(m.group(1)), entry))
        if not candidates:
            raise ValueError(
                f"No completed checkpoints found in {checkpoints_dir} for resume_from_run_id={resume_from_run_id!r}"
            )
        candidates.sort(key=lambda pair: pair[0])
        resolved_step, ckpt_dir = candidates[-1]

    ckpt_real = _check_contained_dir(ckpt_dir, runs_root_real, "resume checkpoint dir")
    cfg_real = _check_contained_file(ckpt_dir / "config.json", runs_root_real, "resume checkpoint config.json")

    sharded_model = ckpt_dir / "sharded_model.tp00"
    full_model = ckpt_dir / "full_model.tp00"
    if os.path.lexists(sharded_model):
        _check_contained_dir(sharded_model, runs_root_real, "resume checkpoint sharded_model.tp00")
    elif os.path.lexists(full_model):
        _check_contained_dir(full_model, runs_root_real, "resume checkpoint full_model.tp00")
    else:
        raise ValueError(f"Resume checkpoint missing model weights dir in {ckpt_dir}")

    _check_contained_dir(ckpt_dir / "optimizer.tp00", runs_root_real, "resume checkpoint optimizer.tp00")
    _check_contained_dir(ckpt_dir / "training_state", runs_root_real, "resume checkpoint training_state")

    try:
        parent_cfg = json.loads(cfg_real.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable resume checkpoint config.json {cfg_real}: {exc}") from exc
    if not isinstance(parent_cfg, dict):
        raise ValueError(f"Resume checkpoint config.json must be a JSON object: {cfg_real}")

    if parent_cfg.get("base_model_dir") is not None:
        raise ValueError(
            f"Chained forks are forbidden: resume parent checkpoint already has "
            f"base_model_dir={parent_cfg.get('base_model_dir')!r} ({cfg_real})"
        )

    if expected_arch is not None:
        p_model = parent_cfg.get("model")
        if not isinstance(p_model, dict):
            raise ValueError(f"Resume checkpoint config.json missing 'model' object: {cfg_real}")
        dense_zero_fields = {"num_experts", "num_activated_experts", "num_shared_experts", "expert_inter_dim"}
        for field_name, exp_val in expected_arch.items():
            if field_name in dense_zero_fields and exp_val == 0:
                act_val = p_model.get(field_name, 0)
            else:
                act_val = p_model.get(field_name)
            if act_val != exp_val:
                raise ValueError(
                    f"Resume checkpoint model.{field_name}={act_val!r} does not match fork "
                    f"model.{field_name}={exp_val!r} ({cfg_real})"
                )

    if expected_optimizer is not None:
        p_optim = parent_cfg.get("optim")
        act_opt = p_optim.get("optimizer") if isinstance(p_optim, dict) else None
        if act_opt != expected_optimizer:
            raise ValueError(
                f"Resume checkpoint optim.optimizer={act_opt!r} does not match fork "
                f"optim.optimizer={expected_optimizer!r} ({cfg_real})"
            )

    p_slurm = parent_cfg.get("slurm")
    p_world_size = p_slurm.get("world_size") if isinstance(p_slurm, dict) else None
    if expected_world_size is not None:
        if p_world_size is None or type(p_world_size) is not int or p_world_size != int(expected_world_size):
            raise ValueError(
                f"Resume checkpoint slurm.world_size={p_world_size!r} must exist and match fork "
                f"world_size={expected_world_size!r} ({cfg_real})"
            )

    p_gb = parent_cfg.get("global_batch_size")
    if p_gb is None and parent_cfg.get("batch_size") is not None:
        ws_for_gb = int(p_world_size) if p_world_size is not None else int(expected_world_size or 1)
        p_gb = int(parent_cfg["batch_size"]) * ws_for_gb
    p_seq_len = parent_cfg.get("seq_len", DEFAULT_SEQ_LEN)
    if type(p_gb) is not int or p_gb <= 0 or type(p_seq_len) is not int or p_seq_len <= 0:
        raise ValueError(
            f"Resume checkpoint config.json missing valid batch_size/seq_len: "
            f"global_batch_size={p_gb!r}, seq_len={p_seq_len!r} ({cfg_real})"
        )
    parent_info = {
        "parent_step": int(resolved_step),
        "parent_global_batch": int(p_gb),
        "parent_seq_len": int(p_seq_len),
        "parent_tokens": int(resolved_step) * int(p_gb) * int(p_seq_len),
    }
    return ckpt_real, resolved_step, parent_info


def _dense_arch_for_d_model(d_model: int) -> tuple[int, int, int, int, int]:
    """Return (d, L, H_e, h, kv) for pinned dense architectures (fail-closed on unsupported widths)."""
    if d_model not in PINNED_DENSE_ARCHS:
        raise ValueError(
            f"Unsupported d_model={d_model!r} for pinned dense entrypoint; "
            f"supported: {sorted(PINNED_DENSE_ARCHS)}"
        )
    return PINNED_DENSE_ARCHS[d_model]


def _dense_param_count(d: int, n_layers: int, h_e: int, h: int, kv: int, vocab_size: int) -> int:
    emb_readout = 2 * vocab_size * d
    attn = d * (h * DEFAULT_HEAD_DIM) + 2 * d * (kv * DEFAULT_HEAD_DIM) + (h * DEFAULT_HEAD_DIM) * d
    ffn = 3 * d * h_e
    return emb_readout + n_layers * (attn + ffn)


def _moe_param_count(
    d: int,
    n_layers: int,
    h: int,
    kv: int,
    num_experts: int,
    topk: int,
    expert_inter_dim: int,
    num_shared_experts: int,
    vocab_size: int,
    *,
    head_dim: int = DEFAULT_HEAD_DIM,
) -> tuple[int, int, int]:
    """Exact (N_tot, N_act, embed_readout) matching mha_moe.py:189-253 + llm_head.py:122-128."""
    embed_readout = 2 * vocab_size * d
    final_norm = d
    mha = d + d * (h + 2 * kv) * head_dim + (h * head_dim) * d + (h * head_dim + kv * head_dim)
    moe_norm = d
    shared = 3 * d * expert_inter_dim * num_shared_experts
    routed_tot = 3 * d * expert_inter_dim * num_experts
    routed_act = 3 * d * expert_inter_dim * topk
    router = d * num_experts
    n_tot = embed_readout + final_norm + n_layers * (mha + moe_norm + shared + routed_tot + router)
    n_act = embed_readout + final_norm + n_layers * (mha + moe_norm + shared + routed_act + router)
    return n_tot, n_act, embed_readout


def _parse_gpus_on_node() -> int:
    for key in ("SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        m = re.search(r"(\d+)", raw)
        if m:
            val = int(m.group(1))
            if val > 0:
                return val
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        devs = [x for x in cvd.split(",") if x.strip()]
        if devs:
            return len(devs)
    raise RuntimeError(
        "Could not determine GPU count per node from SLURM_GPUS_ON_NODE, SLURM_GPUS_PER_NODE, or CUDA_VISIBLE_DEVICES"
    )


def _resolve_master_addr_port() -> tuple[str, int]:
    addr = os.environ.get("MASTER_ADDR", "").strip()
    if not addr:
        nodelist = os.environ.get("SLURM_JOB_NODELIST", "").strip()
        if nodelist:
            try:
                out = subprocess.check_output(
                    ["scontrol", "show", "hostnames", nodelist],
                    text=True,
                ).strip()
                if out:
                    addr = out.splitlines()[0].strip()
            except Exception as exc:
                sys.stderr.write(f"WARN: scontrol hostname lookup failed ({exc}); falling back to local hostname\n")
                addr = ""
        if not addr:
            addr = socket.gethostname() or "127.0.0.1"

    port_raw = os.environ.get("MASTER_PORT", "").strip()
    if port_raw.isdigit() and int(port_raw) > 1024:
        port = int(port_raw)
    else:
        job_raw = os.environ.get("SLURM_JOB_ID", "0").strip()
        job_num = int(job_raw) if job_raw.isdigit() else os.getpid()
        port = 15000 + (job_num % 10000)
    return addr, port


def resolve_train_config(
    knob_diff: dict[str, Any],
    *,
    nproc: int,
    nnodes: int,
    dump_dir: Path,
    wandb_entity: str,
    wandb_project: str,
    wandb_name: str,
    sealed_runs_root: Path | None = None,
    current_run_id: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Map validated knob_diff onto the pinned Dense/MoE config and build train.py CLI argv."""
    if not isinstance(knob_diff, dict):
        raise ValueError("knob_diff must be a dict")
    unsupported = sorted(set(knob_diff.keys()) - SUPPORTED_KNOB_KEYS)
    if unsupported:
        raise ValueError(
            f"Unsupported knob_diff key(s) for pinned entrypoint: {unsupported}; "
            f"supported: {sorted(SUPPORTED_KNOB_KEYS)}"
        )

    world_size = max(1, nproc * nnodes)

    raw_arch = knob_diff.get("arch")
    if raw_arch is not None:
        if type(raw_arch) is not str or raw_arch not in PINNED_ARCHS:
            raise ValueError(
                f"knob_diff['arch'] must be one of {sorted(PINNED_ARCHS)}, got {raw_arch!r}"
            )
    is_moe = isinstance(raw_arch, str) and raw_arch.startswith("moe:")

    moe_spec: MoEArchSpec | None = None
    moe_router_bias_mode: str | None = None
    moe_router_bias_alpha: float | None = None
    moe_router_bias_rate: float | None = None
    e_over_k_val: float | None = None

    if is_moe:
        assert raw_arch is not None
        moe_spec = PINNED_MOE_ARCHS[raw_arch]
        d = moe_spec.d_model
        n_layers = moe_spec.n_layers
        h_e = DEFAULT_MOE_FFN_HIDDEN_DIM
        h = moe_spec.num_heads
        kv = moe_spec.num_kv_heads
        e_over_k_val = moe_spec.e_over_k
        arch_name = moe_spec.name

        if "d_model" in knob_diff:
            raw_d_model = knob_diff["d_model"]
            if type(raw_d_model) is not int or raw_d_model != d:
                raise ValueError(
                    f"knob_diff['d_model']={raw_d_model!r} conflicts with arch={arch_name!r} (expected {d})"
                )
        if "n_layers" in knob_diff:
            raw_n_layers = knob_diff["n_layers"]
            if type(raw_n_layers) is not int or raw_n_layers != n_layers:
                raise ValueError(
                    f"knob_diff['n_layers']={raw_n_layers!r} conflicts with arch={arch_name!r} (expected {n_layers})"
                )
        if "e_over_k" in knob_diff:
            raw_ek = knob_diff["e_over_k"]
            if type(raw_ek) not in (int, float) or not math.isfinite(float(raw_ek)):
                raise ValueError(f"knob_diff['e_over_k'] must be finite numeric, got {raw_ek!r}")
            if abs(float(raw_ek) - e_over_k_val) > 1e-9:
                raise ValueError(
                    f"knob_diff['e_over_k']={raw_ek!r} conflicts with arch={arch_name!r} (expected {e_over_k_val})"
                )

        if "lr" not in knob_diff:
            raise ValueError(
                f"knob_diff['lr'] is required for MoE arch={arch_name!r} (refusing to inherit Dense-135M default lr)"
            )
        raw_lr = knob_diff["lr"]
        if type(raw_lr) not in (int, float) or not math.isfinite(float(raw_lr)) or float(raw_lr) <= 0.0:
            raise ValueError(f"knob_diff['lr'] must be positive finite numeric, got {raw_lr!r}")

        raw_mode = knob_diff.get("moe_router_bias_mode", DEFAULT_MOE_ROUTER_BIAS_MODE)
        if type(raw_mode) is not str or raw_mode not in VALID_MOE_ROUTER_BIAS_MODES:
            raise ValueError(
                f"knob_diff['moe_router_bias_mode'] must be one of {sorted(VALID_MOE_ROUTER_BIAS_MODES)}, got {raw_mode!r}"
            )
        moe_router_bias_mode = raw_mode

        if "moe_router_bias_alpha" in knob_diff:
            if moe_router_bias_mode != "sigmas_dp":
                raise ValueError(
                    f"knob_diff['moe_router_bias_alpha'] is only allowed when moe_router_bias_mode='sigmas_dp', "
                    f"got {moe_router_bias_mode!r}"
                )
            raw_alpha = knob_diff["moe_router_bias_alpha"]
            if (
                type(raw_alpha) not in (int, float)
                or not math.isfinite(float(raw_alpha))
                or float(raw_alpha) < 0.01
                or float(raw_alpha) > 2.0
            ):
                raise ValueError(
                    f"knob_diff['moe_router_bias_alpha'] must be finite in [0.01, 2.0], got {raw_alpha!r}"
                )
            moe_router_bias_alpha = float(raw_alpha)
        elif moe_router_bias_mode == "sigmas_dp":
            moe_router_bias_alpha = DEFAULT_MOE_ROUTER_BIAS_ALPHA

        if "moe_router_bias_rate" in knob_diff:
            if moe_router_bias_mode not in ("prop", "sign"):
                raise ValueError(
                    f"knob_diff['moe_router_bias_rate'] is only allowed when moe_router_bias_mode in ('prop', 'sign'), "
                    f"got {moe_router_bias_mode!r}"
                )
            raw_rate = knob_diff["moe_router_bias_rate"]
            if (
                type(raw_rate) not in (int, float)
                or not math.isfinite(float(raw_rate))
                or float(raw_rate) < 1e-6
                or float(raw_rate) > 0.1
            ):
                raise ValueError(
                    f"knob_diff['moe_router_bias_rate'] must be finite in [1e-6, 0.1], got {raw_rate!r}"
                )
            moe_router_bias_rate = float(raw_rate)
        elif moe_router_bias_mode in ("prop", "sign"):
            moe_router_bias_rate = DEFAULT_MOE_ROUTER_BIAS_RATE

        if "desync_check_every" in knob_diff:
            raw_dc = knob_diff["desync_check_every"]
            if type(raw_dc) is not int or raw_dc < 1 or raw_dc > 500:
                raise ValueError(
                    f"knob_diff['desync_check_every'] must be int in [1, 500], got {raw_dc!r}"
                )
            desync_check_every = raw_dc
        else:
            desync_check_every = DEFAULT_MOE_DESYNC_CHECK_EVERY
    else:
        for forbidden_moe_key in ("moe_router_bias_mode", "moe_router_bias_alpha", "moe_router_bias_rate"):
            if forbidden_moe_key in knob_diff:
                raise ValueError(
                    f"knob_diff[{forbidden_moe_key!r}] is forbidden for Dense architecture"
                )
        if "e_over_k" in knob_diff:
            raw_ek = knob_diff["e_over_k"]
            if type(raw_ek) not in (int, float) or not math.isfinite(float(raw_ek)):
                raise ValueError(f"knob_diff['e_over_k'] must be finite numeric, got {raw_ek!r}")
            if abs(float(raw_ek) - 1.0) > 1e-9:
                raise ValueError(
                    f"knob_diff['e_over_k']={raw_ek!r} must equal 1.0 for Dense architecture"
                )

        if raw_arch is not None:
            arch_d = int(raw_arch.split(":", 1)[1])
            if "d_model" in knob_diff:
                raw_d_model = knob_diff["d_model"]
                if type(raw_d_model) is not int or raw_d_model != arch_d:
                    raise ValueError(
                        f"knob_diff['d_model']={raw_d_model!r} conflicts with arch={raw_arch!r}"
                    )
            else:
                raw_d_model = arch_d
        else:
            raw_d_model = knob_diff.get("d_model", 768)
            if type(raw_d_model) is not int:
                raise ValueError(f"knob_diff['d_model'] must be int, got {raw_d_model!r}")
        d, n_layers, h_e, h, kv = _dense_arch_for_d_model(raw_d_model)
        arch_name = f"dense:{d}"

        if "n_layers" in knob_diff:
            raw_n_layers = knob_diff["n_layers"]
            if type(raw_n_layers) is not int or raw_n_layers < 2 or raw_n_layers > 64:
                raise ValueError(
                    f"knob_diff['n_layers'] must be int in [2, 64], got {raw_n_layers!r}"
                )
            n_layers = raw_n_layers

        if "desync_check_every" in knob_diff:
            raw_dc = knob_diff["desync_check_every"]
            if type(raw_dc) is not int or raw_dc < 1 or raw_dc > 500:
                raise ValueError(
                    f"knob_diff['desync_check_every'] must be int in [1, 500], got {raw_dc!r}"
                )
            desync_check_every = raw_dc
        else:
            desync_check_every = 0

    vocab_size = int(knob_diff.get("vocab_size", DEFAULT_VOCAB_SIZE))
    if vocab_size != DEFAULT_VOCAB_SIZE:
        raise ValueError(
            f"Unsupported vocab_size={vocab_size!r}; pinned tokenizer requires {DEFAULT_VOCAB_SIZE}"
        )

    seq_len = DEFAULT_SEQ_LEN
    seed = int(knob_diff.get("seed", 1))
    if is_moe:
        assert moe_spec is not None
        n_tot_raw, n_act_raw, _ = _moe_param_count(
            d,
            n_layers,
            h,
            kv,
            moe_spec.num_experts,
            moe_spec.topk,
            moe_spec.expert_inter_dim,
            moe_spec.num_shared_experts,
            vocab_size,
        )
    else:
        n_tot_raw = _dense_param_count(d, n_layers, h_e, h, kv, vocab_size)
        n_act_raw = n_tot_raw

    # Global batch size (unambiguous: matches FIELD_SCHEMA_V1['batch_size']; must divide evenly across world_size)
    global_batch = int(knob_diff.get("batch_size", DEFAULT_GLOBAL_BATCH))
    if global_batch < world_size or global_batch % world_size != 0:
        raise ValueError(
            f"knob_diff['batch_size']={global_batch} (global batch size) must be >= world_size={world_size} "
            f"and divisible by world_size"
        )
    per_gpu_batch = global_batch // world_size

    # Horizon resolution: train_steps and/or tpp (fail-closed on conflict)
    has_train_steps = "train_steps" in knob_diff
    has_tpp = "tpp" in knob_diff
    if has_train_steps and has_tpp:
        steps = max(1, int(knob_diff["train_steps"]))
        tpp_req = float(knob_diff["tpp"])
        tpp_actual = (global_batch * seq_len * steps) / float(n_tot_raw)
        if abs(tpp_actual - tpp_req) / max(tpp_req, 1e-9) > 0.02:
            raise ValueError(
                f"Conflicting knob_diff['train_steps']={steps} (tpp={tpp_actual:.4f}) "
                f"and knob_diff['tpp']={tpp_req:.4f}"
            )
    elif has_tpp:
        tpp_req = float(knob_diff["tpp"])
        steps = max(1, int(round((tpp_req * float(n_tot_raw)) / float(global_batch * seq_len))))
    elif has_train_steps:
        steps = max(1, int(knob_diff["train_steps"]))
    else:
        steps = DEFAULT_STEPS

    optimizer_knob = str(knob_diff.get("optimizer", "muonw")).lower()
    if optimizer_knob not in ("muonw", "adamw"):
        raise ValueError(f"Unsupported optimizer={optimizer_knob!r}; expected 'muonw' or 'adamw'")
    xllm_optimizer = "muon" if optimizer_knob == "muonw" else "adamw"

    schedule_knob = str(knob_diff.get("schedule", "wsd")).lower()
    if schedule_knob not in ("wsd", "wsd_one_minus_sqrt", "cosine", "constant"):
        raise ValueError(
            f"Unsupported schedule={schedule_knob!r}; expected 'wsd', 'wsd_one_minus_sqrt', 'cosine', or 'constant'"
        )
    is_wsd_schedule = schedule_knob in ("wsd", "wsd_one_minus_sqrt")
    xllm_scheduler = "wsd" if is_wsd_schedule else schedule_knob
    wsd_decay_style = "one_minus_sqrt" if schedule_knob == "wsd_one_minus_sqrt" else "linear"

    if not is_wsd_schedule and "cooldown_frac" in knob_diff:
        raise ValueError(
            f"knob_diff['cooldown_frac'] is only supported for schedule='wsd' or 'wsd_one_minus_sqrt', "
            f"got schedule={schedule_knob!r}"
        )
    if "cooldown_frac" in knob_diff:
        raw_cf = knob_diff["cooldown_frac"]
        if type(raw_cf) not in (int, float) or not math.isfinite(float(raw_cf)) or float(raw_cf) < 0.0 or float(raw_cf) > 1.0:
            raise ValueError(
                f"knob_diff['cooldown_frac'] must be finite numeric in [0.0, 1.0], got {raw_cf!r}"
            )
        cooldown_frac = float(raw_cf)
    else:
        cooldown_frac = DEFAULT_COOLDOWN_FRAC if is_wsd_schedule else 0.0

    if "resume_from_step" in knob_diff and "resume_from_run_id" not in knob_diff:
        raise ValueError("knob_diff['resume_from_step'] requires knob_diff['resume_from_run_id']")

    resume_from_run_id: str | None = None
    resume_from_step: int | None = None
    resume_ckpt_dir: Path | None = None
    parent_info: dict[str, Any] = {}
    if "resume_from_run_id" in knob_diff:
        raw_resume_run = knob_diff["resume_from_run_id"]
        if type(raw_resume_run) is not str or not _RUN_ID_RE.match(raw_resume_run):
            raise ValueError(
                f"knob_diff['resume_from_run_id'] must match {_RUN_ID_RE.pattern!r}, got {raw_resume_run!r}"
            )
        resume_from_run_id = raw_resume_run
        if "resume_from_step" in knob_diff:
            raw_resume_step = knob_diff["resume_from_step"]
            if type(raw_resume_step) is not int or raw_resume_step < 1 or raw_resume_step > 10_000_000:
                raise ValueError(
                    f"knob_diff['resume_from_step'] must be int in [1, 10000000], got {raw_resume_step!r}"
                )
            resume_from_step = raw_resume_step
        if sealed_runs_root is None:
            raise ValueError("resume_from_run_id requires sealed_runs_root")
        expected_arch: dict[str, Any] = {
            "arch": "transformer",
            "model_dim": d,
            "num_layers": n_layers,
            "ffn_hidden_dim": h_e,
            "num_heads": h,
            "num_kv_heads": kv,
            "head_dim": DEFAULT_HEAD_DIM,
            "vocab_size": vocab_size,
            "num_experts": moe_spec.num_experts if moe_spec is not None else 0,
            "num_activated_experts": moe_spec.topk if moe_spec is not None else 0,
            "num_shared_experts": moe_spec.num_shared_experts if moe_spec is not None else 0,
            "expert_inter_dim": moe_spec.expert_inter_dim if moe_spec is not None else 0,
        }
        if moe_spec is not None:
            expected_arch["moe_router_bias"] = moe_router_bias_mode != "none"
            expected_arch["moe_router_bias_mode"] = (
                "sign" if moe_router_bias_mode == "none" else moe_router_bias_mode
            )
        resume_ckpt_dir, resume_from_step, parent_info = _resolve_resume_checkpoint_dir(
            sealed_runs_root,
            resume_from_run_id,
            resume_from_step,
            current_run_id=current_run_id,
            expected_arch=expected_arch,
            expected_optimizer=xllm_optimizer,
            expected_world_size=world_size,
        )
    is_fork = resume_ckpt_dir is not None
    if is_fork and has_tpp:
        raise ValueError(
            "knob_diff['tpp'] is ambiguous on a fork; specify explicit knob_diff['train_steps'] with resume_from_run_id"
        )

    save_checkpoint_every: int | None = None
    if "save_checkpoint_every" in knob_diff:
        raw_save_every = knob_diff["save_checkpoint_every"]
        if type(raw_save_every) is not int or raw_save_every < 1 or raw_save_every > 10_000_000:
            raise ValueError(
                f"knob_diff['save_checkpoint_every'] must be int in [1, 10000000], got {raw_save_every!r}"
            )
        save_checkpoint_every = raw_save_every

    # Warmup / cooldown / eval / dump / health frequencies (matching setup.py invariants)
    if steps == DEFAULT_STEPS:
        warmup = 0 if is_fork else 240
        cool = int(round(steps * cooldown_frac)) if is_wsd_schedule else 0
        eval_freq = 600
        log_freq = 25
        health_log_freq = 25
        s_cool = steps - cool
        if s_cool == 9600:
            dump_freq = 9600
        elif s_cool >= log_freq:
            dump_freq = (s_cool // log_freq) * log_freq
        else:
            dump_freq = steps
        valid_n_batches = DEFAULT_VALID_N_BATCHES
    elif steps <= 100:
        # Short / 20-step smoke cadence (matches setup.py smoke_specs)
        warmup = 0 if is_fork else min(2, max(1, steps // 10))
        if not is_wsd_schedule or cooldown_frac == 0.0:
            cool = 0
        else:
            cool = min(max(0, steps - warmup), max(1, int(round(steps * cooldown_frac))))
        log_freq = 1
        health_log_freq = max(1, min(10, steps // 2))
        eval_freq = steps
        dump_freq = steps
        valid_n_batches = min(DEFAULT_VALID_N_BATCHES, 16)
    else:
        warmup = 0 if is_fork else max(1, int(round(0.02 * steps)))
        cool = min(max(0, steps - warmup), int(round(steps * cooldown_frac))) if is_wsd_schedule else 0
        log_freq = 25 if steps % 25 == 0 else (10 if steps % 10 == 0 else 1)
        health_log_freq = log_freq
        eval_freq = max(log_freq, (steps // 10 // log_freq) * log_freq) if steps >= 10 * log_freq else steps
        while eval_freq > log_freq and eval_freq % health_log_freq != 0:
            eval_freq -= log_freq
        s80 = int(round(0.80 * steps))
        dump_freq = max(log_freq, (s80 // log_freq) * log_freq) if s80 >= log_freq else steps
        valid_n_batches = DEFAULT_VALID_N_BATCHES

    if warmup > steps - cool:
        warmup = max(0, steps - cool)

    if save_checkpoint_every is not None:
        dump_freq = save_checkpoint_every
        log_freq = math.gcd(log_freq, dump_freq)
        if eval_freq > 0:
            log_freq = math.gcd(log_freq, eval_freq)

    lr_end_ratio = 0.0 if (is_fork and is_wsd_schedule) else DEFAULT_ALPHA_MIN

    # LR & WD resolution (require explicit lr for adamw; fail-closed on conflicting wd / tau_epoch / n_eq)
    if xllm_optimizer == "adamw" and "lr" not in knob_diff:
        raise ValueError("knob_diff['lr'] is required when optimizer='adamw' (refusing to inherit Muon default lr)")
    lr_mat = float(knob_diff["lr"]) if "lr" in knob_diff else DEFAULT_LR_MAT
    wd_candidates: list[tuple[str, float]] = []
    if "wd" in knob_diff:
        wd_candidates.append(("wd", float(knob_diff["wd"])))
    if "tau_epoch" in knob_diff:
        tau_req = float(knob_diff["tau_epoch"])
        if tau_req <= 0.0:
            raise ValueError(f"tau_epoch must be > 0, got {tau_req!r}")
        wd_candidates.append(("tau_epoch", (2.0 / tau_req) / max(1e-12, 2.0 * lr_mat * steps)))
    if "n_eq" in knob_diff:
        neq_req = float(knob_diff["n_eq"])
        wd_candidates.append(("n_eq", neq_req / max(1e-12, 2.0 * lr_mat * steps)))

    if not wd_candidates:
        wd_mat = DEFAULT_WD_MAT
    else:
        wd_mat = wd_candidates[0][1]
        for label, cand in wd_candidates[1:]:
            denom = max(abs(wd_mat), abs(cand), 1e-9)
            if abs(cand - wd_mat) / denom > 1e-3:
                raise ValueError(
                    f"Conflicting weight-decay knobs: {wd_candidates[0][0]} implies wd={wd_mat:.8g}, "
                    f"but {label} implies wd={cand:.8g}"
                )

    init_std: float | None = None
    if "init_std" in knob_diff:
        raw_init_std = knob_diff["init_std"]
        if type(raw_init_std) not in (int, float):
            raise ValueError(f"knob_diff['init_std'] must be numeric (not bool), got {raw_init_std!r}")
        init_std = float(raw_init_std)
        if not math.isfinite(init_std) or init_std < 1e-4 or init_std > 1.0:
            raise ValueError(f"knob_diff['init_std'] must be finite in [1e-4, 1.0], got {raw_init_std!r}")

    freeze_preln_gains = False
    if "freeze_preln_gains" in knob_diff:
        raw_freeze = knob_diff["freeze_preln_gains"]
        if type(raw_freeze) is not bool:
            raise ValueError(f"knob_diff['freeze_preln_gains'] must be bool, got {raw_freeze!r}")
        freeze_preln_gains = raw_freeze

    freeze_readout = False
    if "freeze_readout" in knob_diff:
        raw_freeze_ro = knob_diff["freeze_readout"]
        if type(raw_freeze_ro) is not bool:
            raise ValueError(f"knob_diff['freeze_readout'] must be bool, got {raw_freeze_ro!r}")
        freeze_readout = raw_freeze_ro

    default_ro_lr = moe_spec.default_ro_lr if moe_spec is not None else DEFAULT_RO_LR
    if "ro_lr" in knob_diff:
        raw_ro_lr = knob_diff["ro_lr"]
        if (
            type(raw_ro_lr) not in (int, float)
            or not math.isfinite(float(raw_ro_lr))
            or float(raw_ro_lr) < 0.0
            or float(raw_ro_lr) > 1.0
        ):
            raise ValueError(f"knob_diff['ro_lr'] must be finite in [0.0, 1.0], got {raw_ro_lr!r}")
        ro_lr = float(raw_ro_lr)
        if freeze_readout and ro_lr > 0.0:
            raise ValueError(f"knob_diff['ro_lr']={ro_lr!r} > 0 conflicts with freeze_readout=True")
    else:
        ro_lr = default_ro_lr

    if "ro_wd" in knob_diff:
        raw_ro_wd = knob_diff["ro_wd"]
        if (
            type(raw_ro_wd) not in (int, float)
            or not math.isfinite(float(raw_ro_wd))
            or float(raw_ro_wd) < 0.0
            or float(raw_ro_wd) > 10.0
        ):
            raise ValueError(f"knob_diff['ro_wd'] must be finite in [0.0, 10.0], got {raw_ro_wd!r}")
        ro_wd = float(raw_ro_wd)
    else:
        ro_wd = DEFAULT_RO_WD

    muon_momentum: float | None = None
    if "muon_momentum" in knob_diff:
        if xllm_optimizer == "adamw":
            raise ValueError(
                "knob_diff['muon_momentum'] is not supported when optimizer='adamw'"
            )
        raw_muon_momentum = knob_diff["muon_momentum"]
        if (
            type(raw_muon_momentum) not in (int, float)
            or not math.isfinite(float(raw_muon_momentum))
            or float(raw_muon_momentum) < 0.0
            or float(raw_muon_momentum) > 0.999
        ):
            raise ValueError(
                f"knob_diff['muon_momentum'] must be finite in [0.0, 0.999], got {raw_muon_momentum!r}"
            )
        muon_momentum = float(raw_muon_momentum)
        if muon_momentum == 0.0:
            muon_momentum = 0.0
    elif xllm_optimizer == "muon":
        muon_momentum = DEFAULT_MUON_MOMENTUM

    muon_role_values = {}
    for name, flag, upper in (
        ("muon_attn_lr", "--optim.muon.attn.lr", 1.0),
        ("muon_expert_lr", "--optim.muon.expert.lr", 1.0),
        ("muon_attn_wd", "--optim.muon.attn.weight_decay", 10.0),
        ("muon_expert_wd", "--optim.muon.expert.weight_decay", 10.0),
    ):
        value = knob_diff.get(name)
        muon_role_values[name] = None
        if name not in knob_diff:
            continue
        if xllm_optimizer == "adamw":
            raise ValueError(f"knob_diff[{name!r}] is not supported when optimizer='adamw'")
        if type(value) not in (int, float) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= upper:
            raise ValueError(f"knob_diff[{name!r}] must be finite in [0.0, {upper}], got {value!r}")
        muon_role_values[name] = (float(value), flag)

    embed_mult = float(knob_diff.get("m_emb", math.sqrt(n_layers / 6.0)))

    parent_step = int(parent_info["parent_step"]) if is_fork else 0
    parent_tokens = int(parent_info["parent_tokens"]) if is_fork else 0
    d_tokens_fork = global_batch * seq_len * steps
    d_tokens_total = parent_tokens + d_tokens_fork
    tpp_tot = d_tokens_total / float(n_tot_raw)
    tpp_act = d_tokens_total / float(n_act_raw)
    tpp_geom = d_tokens_total / math.sqrt(float(n_tot_raw) * float(n_act_raw))
    n_eq_val = 2.0 * lr_mat * wd_mat * steps
    tau_epoch_val = (2.0 / n_eq_val) if n_eq_val > 0.0 else None

    wd_mat_str = f"{wd_mat:.8g}" if wd_mat != 0.0 else "0.0"
    fully_sharded_size = min(world_size, nproc) if is_moe else world_size

    train_args: list[str] = [
        "--async_checkpointing", "false",
        "--batch_size", str(per_gpu_batch),
        "--cluster_check_level", "1",
        "--context_parallel_size", "1",
        "--data", DATA_MIX,
        "--dataloader.buffer_size", "16384",
        "--dataloader.packing_type", "bestfit",
        "--dcp_for_optimizer", "true",
        "--desync_abort_on_violation", "true",
        "--desync_check_every", str(desync_check_every),
        "--desync_param_atol", "1e-6",
        "--desync_param_rtol", "1e-5",
        "--deterministic", "true",
        "--disable_workers_print", "true",
        "--dtype", "bf16",
        "--dump_dir", str(dump_dir),
        "--dump_freq", str(dump_freq),
        "--eval_freq", str(eval_freq),
        "--forward_prefetch", "false",
        "--fp32_reduce_scatter", "true",
        "--fully_sharded_size", str(fully_sharded_size),
        "--health_gradient_norms", "true",
        "--health_log_freq", str(health_log_freq),
        "--health_logits_stats", "true",
        "--health_metrics", "true",
        "--health_moe_stats", "true" if is_moe else "false",
        "--health_query_key_stats", "true",
        "--health_weight_norms", "true",
        "--keep_eval_checkpoints", "false",
        "--keep_n_last_checkpoints", "-1",
        "--log_freq", str(log_freq),
        "--log_wandb", "true",
        "--model.apply_rmsnorm", "true",
        "--model.arch", "transformer",
        "--model.attention_dropout", "0.0",
        "--model.causal_attn_backend", "xattn",
        "--model.chunk_size", str(seq_len),
        "--model.ddp_backend", "fsdp2",
        "--model.embed_multiplier", f"{embed_mult:.6f}",
        "--model.expert_inter_dim", str(moe_spec.expert_inter_dim if moe_spec is not None else 0),
        "--model.ffn_hidden_dim", str(h_e),
        "--model.fused_block", "false",
        "--model.head_dim", str(DEFAULT_HEAD_DIM),
        "--model.hidden_dropout", "0.0",
        "--model.init_embed_std", f"{DEFAULT_INIT_EMBED_STD:.6g}",
        "--model.init_logits_std", f"{DEFAULT_INIT_LOGITS_STD:.6g}",
        "--model.init_mode", "gaussian",
        "--model.freeze_preln_gains", "true" if freeze_preln_gains else "false",
        "--model.freeze_readout", "true" if freeze_readout else "false",
        "--model.layernorm_eps", "1e-5",
        "--model.layernorm_num_groups", "1",
        "--model.layerwise_ckpt", "false",
        "--model.memory_efficient_norm", "false",
        "--model.model_dim", str(d),
        "--model.num_activated_experts", str(moe_spec.topk if moe_spec is not None else 0),
        "--model.num_experts", str(moe_spec.num_experts if moe_spec is not None else 0),
        "--model.num_heads", str(h),
        "--model.num_kv_heads", str(kv),
        "--model.num_layers", str(n_layers),
        "--model.num_shared_experts", str(moe_spec.num_shared_experts if moe_spec is not None else 0),
        "--model.qknorm", "true",
        "--model.rmsnorm_eps", "1e-6",
        "--model.rope_base", "500000",
        "--model.rope_head_dim", "64",
        "--model.sca_backend", "xattn",
        "--model.swiglu", "true",
        "--model.v_head_dim", str(DEFAULT_HEAD_DIM),
        "--model.vocab_size", str(vocab_size),
        "--model_parallel_size", "1",
        "--multi_segments", "true",
        "--nccl_timeout", "600",
        "--optim.adamw.beta1", "0.9",
        "--optim.adamw.beta2", "0.98",
        "--optim.adamw.epsilon", "1e-08",
        "--optim.clip", "1.0",
        "--optim.lr_end_ratio", f"{lr_end_ratio:.6g}",
        "--optim.optimizer", xllm_optimizer,
        "--optim.scheduler", xllm_scheduler,
        "--optim.warmup", str(warmup),
        "--reshard_after_forward", "true",
        "--seed", str(seed),
        "--seq_len", str(seq_len),
        "--steps", str(steps),
        "--sync_check_freq", "10000",
        "--tokenizer.path", TOKENIZER_PATH,
        "--tokenizer.type", "huggingface",
        "--valid.batch_size", "8",
        "--valid.n_batches", str(valid_n_batches),
        "--valid.ppl_file_list", VAL_FILES,
        "--valid.seq_len", str(seq_len),
        "--valid.task_list", "",
        "--wandb_entity", wandb_entity,
        "--wandb_name", wandb_name,
        "--wandb_project", wandb_project,
    ]

    if is_moe:
        assert moe_spec is not None and moe_router_bias_mode is not None
        train_args.extend([
            "--model.num_dense_layers", str(moe_spec.num_dense_layers),
            "--model.moe_expert_backend", "torch",
            "--model.moe_permutation_backend", "triton",
            "--model.moe_router_score_func", "sigmoid",
            "--model.moe_router_bias", "false" if moe_router_bias_mode == "none" else "true",
            "--moe_aux_loss_coeff", "0.0",
        ])
        if moe_router_bias_mode != "none":
            train_args.extend(["--model.moe_router_bias_mode", moe_router_bias_mode])
        if moe_router_bias_mode == "sigmas_dp":
            assert moe_router_bias_alpha is not None
            train_args.extend(["--model.moe_router_bias_alpha", f"{moe_router_bias_alpha:.8g}"])
        elif moe_router_bias_mode in ("prop", "sign"):
            assert moe_router_bias_rate is not None
            train_args.extend(["--model.moe_router_bias_update_rate", f"{moe_router_bias_rate:.8g}"])

    if init_std is not None:
        train_args.extend(["--model.init_std", f"{init_std:.8g}"])

    if resume_ckpt_dir is not None:
        train_args.extend([
            "--base_model_dir", str(resume_ckpt_dir),
            "--reload_base_optim_state", "true",
            "--reload_base_data_state", "true",
        ])

    if is_wsd_schedule:
        train_args.extend([
            "--optim.wsd_decay_duration_steps", str(cool),
            "--optim.wsd_decay_style", wsd_decay_style,
        ])

    if xllm_optimizer == "muon":
        train_args.extend([
            "--optim.adamw.embed.epsilon", "1e-08",
            "--optim.adamw.embed.lr", "0.032",
            "--optim.adamw.embed.weight_decay", "0.0",
            "--optim.adamw.final_norm.epsilon", "1e-08",
            "--optim.adamw.final_norm.lr", "0.002",
            "--optim.adamw.final_norm.weight_decay", "0.0",
            "--optim.adamw.hidden_vector.epsilon", "1e-08",
            "--optim.adamw.hidden_vector.lr", "0.016",
            "--optim.adamw.hidden_vector.weight_decay", "0.0",
            "--optim.adamw.lr", "0.002",
            "--optim.adamw.readout.epsilon", "1e-08",
            "--optim.adamw.readout.lr", f"{ro_lr:.6g}",
            "--optim.adamw.readout.weight_decay", f"{ro_wd:.6g}",
            "--optim.adamw.weight_decay", "0.01",
            "--optim.muon.adjust_lr", "rms_norm",
            "--optim.muon.lr", f"{lr_mat:.8g}",
            "--optim.muon.momentum", ("0.90" if "muon_momentum" not in knob_diff else f"{muon_momentum:.6g}"),
            "--optim.muon.nesterov", "false",
            "--optim.muon.per_head", "false",
            "--optim.muon.scale_shape", "block",
            "--optim.muon.weight_decay", wd_mat_str,
        ])
    else:
        train_args.extend([
            "--optim.adamw.lr", f"{lr_mat:.8g}",
            "--optim.adamw.weight_decay", wd_mat_str,
        ])

    for name, value in muon_role_values.items():
        if value is not None:
            number, flag = value
            train_args.extend([flag, f"{number:.8g}"])

    meta: dict[str, Any] = {
        "arch": arch_name,
        "is_moe": is_moe,
        "e_over_k": e_over_k_val,
        "num_experts": moe_spec.num_experts if moe_spec is not None else 0,
        "topk": moe_spec.topk if moe_spec is not None else 0,
        "expert_inter_dim": moe_spec.expert_inter_dim if moe_spec is not None else 0,
        "num_shared_experts": moe_spec.num_shared_experts if moe_spec is not None else 0,
        "moe_router_bias_mode": moe_router_bias_mode,
        "moe_router_bias_alpha": moe_router_bias_alpha,
        "moe_router_bias_rate": moe_router_bias_rate,
        "ro_lr": ro_lr,
        "ro_wd": ro_wd,
        "desync_check_every": desync_check_every,
        "fully_sharded_size": fully_sharded_size,
        "d_model": d,
        "n_layers": n_layers,
        "ffn_hidden_dim": h_e,
        "num_heads": h,
        "num_kv_heads": kv,
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "batch_size": global_batch,
        "per_gpu_batch": per_gpu_batch,
        "steps": steps,
        "warmup": warmup,
        "cool": cool,
        "cooldown_frac": cooldown_frac,
        "lr": lr_mat,
        "wd": wd_mat,
        "n_eq": n_eq_val,
        "tau_epoch": tau_epoch_val,
        "tpp": tpp_tot,
        "tpp_act": tpp_act,
        "tpp_geom": tpp_geom,
        "m_emb": embed_mult,
        "seed": seed,
        "optimizer": optimizer_knob,
        "muon_momentum": muon_momentum,
        **{name: value[0] if value is not None else None for name, value in muon_role_values.items()},
        "schedule": schedule_knob,
        "wsd_decay_style": wsd_decay_style if is_wsd_schedule else None,
        "init_std": init_std,
        "freeze_preln_gains": freeze_preln_gains,
        "freeze_readout": freeze_readout,
        "save_checkpoint_every": save_checkpoint_every,
        "dump_freq": dump_freq,
        "log_freq": log_freq,
        "resume_from_run_id": resume_from_run_id,
        "resume_from_step": resume_from_step,
        "parent_step": parent_step,
        "parent_tokens": parent_tokens,
        "lr_end_ratio": lr_end_ratio,
        "n_tot_params": n_tot_raw,
        "n_act_params": n_act_raw,
    }
    return meta, train_args


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _parse_health_row(row: dict[str, Any], n_layers: int) -> dict[str, Any]:
    """Map exact xllm metrics.health.jsonl norms onto FIELD_SCHEMA_V1 field names (zero proxy mislabelling)."""
    out: dict[str, Any] = {}

    w_attn_sq = 0.0
    w_mlp_sq = 0.0
    w_qkv_sq = 0.0
    w_o_sq = 0.0
    g_body_sq = 0.0
    layer_w_sq: dict[int, float] = {}
    dn_up_ratios: list[float] = []
    norm_scales: list[float] = []
    moe_expert_dn: dict[tuple[int, int], float] = {}
    moe_expert_up: dict[tuple[int, int], float] = {}

    for k, v in row.items():
        fv = _finite(v)
        if fv is None:
            continue
        m_w = re.match(r"^weight_norms/layer_(\d+)/(attention|mlp)/([^/]+)/l2$", k)
        if m_w:
            li = int(m_w.group(1))
            block = m_w.group(2)
            proj = m_w.group(3)
            if proj == "norm":
                continue
            sq = fv * fv
            layer_w_sq[li] = layer_w_sq.get(li, 0.0) + sq
            if block == "attention":
                w_attn_sq += sq
                if proj in ("q_proj", "k_proj", "v_proj"):
                    w_qkv_sq += sq
                elif proj == "o_proj":
                    w_o_sq += sq
            elif block == "mlp":
                w_mlp_sq += sq
            continue

        m_moe_w = re.match(
            r"^weight_norms/layer_(\d+)/moe/(?:router|experts/expert_(\d+)/(gate_proj|up_proj|down_proj)|shared_experts/expert_\d+/(?:gate_proj|up_proj|down_proj))/l2$",
            k,
        )
        if m_moe_w:
            li = int(m_moe_w.group(1))
            sq = fv * fv
            layer_w_sq[li] = layer_w_sq.get(li, 0.0) + sq
            w_mlp_sq += sq
            if m_moe_w.group(2) is not None:
                e_idx = int(m_moe_w.group(2))
                e_proj = m_moe_w.group(3)
                if e_proj == "down_proj":
                    moe_expert_dn[(li, e_idx)] = fv
                elif e_proj == "up_proj":
                    moe_expert_up[(li, e_idx)] = fv
            continue

        m_g = re.match(r"^gradient_norms/layer_(\d+)/(attention|mlp)/([^/]+)/l2$", k)
        if m_g and m_g.group(3) != "norm":
            g_body_sq += fv * fv
            continue

        if re.match(
            r"^gradient_norms/layer_(\d+)/moe/(?:router|experts/expert_\d+/(?:gate_proj|up_proj|down_proj)|shared_experts/expert_\d+/(?:gate_proj|up_proj|down_proj))/l2$",
            k,
        ):
            g_body_sq += fv * fv
            continue

        if re.match(r"^weight_norms/layer_\d+/(attention|mlp|moe)/norm/(?:gain_rms|rms)$", k):
            norm_scales.append(fv)
            continue

    w_body_sq = w_attn_sq + w_mlp_sq
    if w_body_sq > 0.0:
        out["w_body_frob"] = math.sqrt(w_body_sq)
    if w_attn_sq > 0.0:
        out["w_attn_frob"] = math.sqrt(w_attn_sq)
    if w_mlp_sq > 0.0:
        out["w_mlp_frob"] = math.sqrt(w_mlp_sq)
    if w_qkv_sq > 0.0:
        out["w_qkv_frob"] = math.sqrt(w_qkv_sq)
    if w_o_sq > 0.0:
        out["w_o_frob"] = math.sqrt(w_o_sq)
    if layer_w_sq:
        out["w_frob_by_layer"] = [math.sqrt(layer_w_sq[i]) for i in sorted(layer_w_sq)]
    if g_body_sq > 0.0:
        out["g_body_frob"] = math.sqrt(g_body_sq)

    w_head = _finite(row.get("weight_norms/output/l2"))
    w_emb = _finite(row.get("weight_norms/tok_embeddings/l2"))
    if w_head is not None:
        out["w_head_frob"] = w_head
    if w_emb is not None:
        out["w_emb_frob"] = w_emb
    if w_body_sq > 0.0 or w_head is not None or w_emb is not None:
        tot_sq = w_body_sq + (w_head * w_head if w_head is not None else 0.0) + (w_emb * w_emb if w_emb is not None else 0.0)
        if tot_sq > 0.0:
            out["param_norm"] = math.sqrt(tot_sq)
    if w_head is not None and w_body_sq > 0.0:
        out["norm_homeostasis_ratio"] = w_head / math.sqrt(w_body_sq)

    g_head = _finite(row.get("gradient_norms/output/l2"))
    g_emb = _finite(row.get("gradient_norms/tok_embeddings/l2"))
    if g_head is not None:
        out["g_head_frob"] = g_head
    if g_emb is not None:
        out["g_emb_frob"] = g_emb

    for li in range(n_layers):
        dn = _finite(row.get(f"weight_norms/layer_{li:03d}/mlp/down_proj/l2"))
        up = _finite(row.get(f"weight_norms/layer_{li:03d}/mlp/up_proj/l2"))
        if dn is not None and up is not None and up > 0.0:
            dn_up_ratios.append(dn / up)
    for key in sorted(moe_expert_dn.keys() & moe_expert_up.keys()):
        up = moe_expert_up[key]
        if up > 0.0:
            dn_up_ratios.append(moe_expert_dn[key] / up)
    if dn_up_ratios:
        out["dn_up_norm_ratio"] = sum(dn_up_ratios) / len(dn_up_ratios)

    if norm_scales:
        out["rms_norm_scale_mean"] = sum(norm_scales) / len(norm_scales)
        out["rms_norm_scale_max"] = max(norm_scales)

    return out


def collect_telemetry_records(dump_dir: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect exact FIELD_SCHEMA_V1 weight/grad/norm metrics + sealed loss/eval records (fail-closed if incomplete)."""
    train_rows = _read_jsonl(dump_dir / "metrics.train.jsonl")
    optim_rows = _read_jsonl(dump_dir / "metrics.optim.jsonl")
    health_rows = _read_jsonl(dump_dir / "metrics.health.jsonl")
    eval_rows = _read_jsonl(dump_dir / "metrics.eval.jsonl")

    by_step: dict[int, dict[str, Any]] = {}

    parent_tokens = int(meta.get("parent_tokens") or 0)

    def _ensure_step(step: int) -> dict[str, Any]:
        rec = by_step.get(step)
        if rec is None:
            rec = {
                "step": int(step),
                "tokens_seen": parent_tokens + int(step) * int(meta["batch_size"]) * int(meta["seq_len"]),
                "wd": float(meta["wd"]),
                "batch_size": int(meta["batch_size"]),
                "seq_len": int(meta["seq_len"]),
                "d_model": int(meta["d_model"]),
                "n_layers": int(meta["n_layers"]),
                "vocab_size": int(meta["vocab_size"]),
                "tpp": float(meta["tpp"]),
                "m_emb": float(meta["m_emb"]),
                "n_eq": float(meta["n_eq"]),
            }
            if meta.get("tau_epoch") is not None and math.isfinite(float(meta["tau_epoch"])):
                rec["tau_epoch"] = float(meta["tau_epoch"])
            if meta.get("e_over_k") is not None and math.isfinite(float(meta["e_over_k"])):
                rec["e_over_k"] = float(meta["e_over_k"])
            by_step[step] = rec
        return rec

    for row in optim_rows:
        step = int(row.get("step", row.get("global_step", 0)))
        if step <= 0:
            continue
        rec = _ensure_step(step)
        lr_v = _finite(row.get("lr"))
        if lr_v is not None:
            rec["lr"] = lr_v
        gn_v = _finite(row.get("g_norm"))
        if gn_v is not None:
            rec["grad_norm"] = gn_v
        loss_v = _finite(row.get("avg_loss"))
        if loss_v is not None:
            rec["train_loss"] = loss_v

    for row in train_rows:
        step = int(row.get("step", row.get("global_step", 0)))
        if step <= 0:
            continue
        rec = _ensure_step(step)
        gn_v = _finite(row.get("gnorm"))
        if gn_v is not None:
            rec["grad_norm"] = gn_v
        loss_v = _finite(row.get("loss"))
        if loss_v is not None:
            rec["train_loss"] = loss_v

    for row in health_rows:
        step = int(row.get("global_step", row.get("step", 0)))
        if step <= 0:
            continue
        rec = _ensure_step(step)
        rec.update(_parse_health_row(row, int(meta["n_layers"])))

    for row in eval_rows:
        step = int(row.get("global_step", row.get("step", 0)))
        if step <= 0:
            continue
        rec = _ensure_step(step)
        ppls: dict[str, float] = {}
        log_ppls: list[float] = []
        for k, v in row.items():
            if not k.startswith("ppl/"):
                continue
            fv = _finite(v)
            if fv is not None and fv > 0.0:
                dom = Path(k[len("ppl/"):]).name
                ppls[dom] = fv
                log_ppls.append(math.log(fv))
        if log_ppls:
            rec["valid_loss"] = sum(log_ppls) / len(log_ppls)
            rec["valid_ppl_by_domain"] = ppls

    final_step = int(meta["steps"])
    final_rec = by_step.get(final_step)
    if final_rec is None:
        raise RuntimeError(f"Training produced no metrics for final step {final_step} in {dump_dir}")
    if _finite(final_rec.get("train_loss")) is None:
        raise RuntimeError(f"Final step {final_step} missing finite train_loss in {dump_dir}")
    if _finite(final_rec.get("valid_loss")) is None:
        raise RuntimeError(f"Final step {final_step} missing finite valid_loss in {dump_dir}")
    if not any(_finite(rec.get("w_body_frob")) is not None for rec in by_step.values()):
        raise RuntimeError(f"Training produced no measured health weight norms (w_body_frob) in {dump_dir}")

    if meta.get("freeze_preln_gains"):
        norm_means = [
            _finite(rec.get("rms_norm_scale_mean"))
            for rec in by_step.values()
            if rec.get("rms_norm_scale_mean") is not None
        ]
        norm_maxs = [
            _finite(rec.get("rms_norm_scale_max"))
            for rec in by_step.values()
            if rec.get("rms_norm_scale_max") is not None
        ]
        if not norm_means or not norm_maxs:
            raise RuntimeError(
                f"freeze_preln_gains=True produced no measured Pre-LN rms_norm_scale_mean/max in {dump_dir}"
            )
        for val in (*norm_means, *norm_maxs):
            if val is None or abs(val - 1.0) > 1e-6:
                raise RuntimeError(
                    f"freeze_preln_gains=True invariant violated: observed Pre-LN gain {val!r} != 1.0 in {dump_dir}"
                )

    if meta.get("freeze_readout"):
        inv_path = dump_dir / "readout_invariance.json"
        if not inv_path.is_file():
            raise RuntimeError(
                f"freeze_readout=True missing readout invariance proof {inv_path}"
            )
        try:
            inv = json.loads(inv_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"freeze_readout=True unreadable readout invariance proof {inv_path}: {exc}"
            ) from exc
        if not isinstance(inv, dict) or inv.get("freeze_readout") is not True:
            raise RuntimeError(f"freeze_readout=True malformed invariance proof in {inv_path}")
        init_sha = inv.get("init_sha256")
        final_sha = inv.get("final_sha256")
        if (
            not isinstance(init_sha, str)
            or not _SHA256_RE.match(init_sha)
            or not isinstance(final_sha, str)
            or not _SHA256_RE.match(final_sha)
        ):
            raise RuntimeError(f"freeze_readout=True invalid sha256 in {inv_path}")
        init_l2 = _finite(inv.get("init_l2"))
        final_l2 = _finite(inv.get("final_l2"))
        l2_delta = _finite(inv.get("l2_delta"))
        if init_l2 is None or final_l2 is None or l2_delta is None or init_l2 <= 0.0:
            raise RuntimeError(f"freeze_readout=True missing/invalid readout L2 norm in {inv_path}")
        if (
            inv.get("hash_equal") is not True
            or init_sha != final_sha
            or l2_delta != 0.0
            or final_l2 != init_l2
        ):
            raise RuntimeError(
                f"freeze_readout=True invariant violated: readout weight changed "
                f"(hash_equal={inv.get('hash_equal')}, l2_delta={l2_delta!r}) in {dump_dir}"
            )
        if inv.get("steps_completed") != final_step:
            raise RuntimeError(
                f"freeze_readout=True invariance proof steps_completed={inv.get('steps_completed')!r} "
                f"!= final_step={final_step} in {inv_path}"
            )

        w_heads = [
            _finite(rec.get("w_head_frob"))
            for rec in by_step.values()
            if rec.get("w_head_frob") is not None
        ]
        if not w_heads or any(v is None for v in w_heads):
            raise RuntimeError(
                f"freeze_readout=True produced no measured w_head_frob health norms in {dump_dir}"
            )
        valid_heads = [v for v in w_heads if v is not None]
        tol = 1e-4 * max(1.0, init_l2)
        if max(valid_heads) - min(valid_heads) > tol:
            raise RuntimeError(
                f"freeze_readout=True invariant violated: health w_head_frob drifted "
                f"({min(valid_heads)}..{max(valid_heads)}) in {dump_dir}"
            )
        if abs(valid_heads[0] - init_l2) > tol:
            raise RuntimeError(
                f"freeze_readout=True health w_head_frob={valid_heads[0]} inconsistent with "
                f"invariance proof init_l2={init_l2} in {dump_dir}"
            )
        for rec in by_step.values():
            g_head = _finite(rec.get("g_head_frob"))
            if g_head is not None and g_head != 0.0:
                raise RuntimeError(
                    f"freeze_readout=True invariant violated: non-zero g_head_frob={g_head} at step {rec.get('step')}"
                )

    if meta.get("resume_from_run_id"):
        fork_verif_path = dump_dir / "fork_resume_verification.json"
        if not fork_verif_path.is_file():
            raise RuntimeError(
                f"resume_from_run_id={meta['resume_from_run_id']!r} missing fork_resume_verification.json in {dump_dir}"
            )
        try:
            fork_verif = json.loads(fork_verif_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Unreadable fork_resume_verification.json in {dump_dir}: {exc}"
            ) from exc
        if (
            not isinstance(fork_verif, dict)
            or fork_verif.get("reload_base_optim_state") is not True
            or fork_verif.get("data_state_restored") is not True
            or type(fork_verif.get("n_loaded_optim_state_params")) is not int
            or fork_verif["n_loaded_optim_state_params"] <= 0
            or type(fork_verif.get("parent_step")) is not int
            or fork_verif["parent_step"] != int(meta["parent_step"])
            or type(fork_verif.get("parent_tokens")) is not int
            or fork_verif["parent_tokens"] != int(meta["parent_tokens"])
        ):
            raise RuntimeError(
                f"resume_from_run_id={meta['resume_from_run_id']!r} fork verification mismatch: {fork_verif}"
            )

    if meta.get("is_moe") or int(meta.get("desync_check_every") or 0) > 0:
        desync_path = dump_dir / "metrics.desync.jsonl"
        desync_rows = _read_jsonl(desync_path)
        if not desync_rows:
            raise RuntimeError(
                f"Missing or empty desync monitor receipt {desync_path} "
                f"(required for MoE / desync_check_every={meta.get('desync_check_every')})"
            )

        observed_attempts: set[int] = set()
        passing_step_checks: set[tuple[int, int]] = set()  # (attempt_start_step, step)
        passing_post_reload: set[tuple[int, int]] = set()  # (attempt_start_step, step)
        passing_any_steps: set[int] = set()

        for row in desync_rows:
            step = int(row.get("global_step", row.get("step", -1)))
            phase = row.get("phase")
            attempt_start = row.get("attempt_start_step")
            if type(attempt_start) is not int or attempt_start < 0:
                raise RuntimeError(
                    f"Malformed metrics.desync.jsonl row at step {step}: invalid attempt_start_step={attempt_start!r}"
                )
            if row.get("violated") is not False:
                raise RuntimeError(
                    f"DesyncMonitor recorded violation at step {step} (phase={phase!r}): {row.get('violation_detail')!r}"
                )
            if row.get("all_finite") is not True:
                raise RuntimeError(
                    f"DesyncMonitor recorded non-finite state at step {step} (phase={phase!r})"
                )
            rb_diff = _finite(row.get("max_rank_diff/router_bias"))
            rb_bmm = _finite(row.get("max_rank_diff/router_bias_bit_mismatches"))
            buf_diff = _finite(row.get("max_rank_diff/all_buffers"))
            if rb_diff is None or rb_diff != 0.0:
                raise RuntimeError(
                    f"DesyncMonitor router_bias diff != 0.0 at step {step}: {rb_diff!r}"
                )
            if rb_bmm is None or rb_bmm != 0.0:
                raise RuntimeError(
                    f"DesyncMonitor router_bias_bit_mismatches != 0 at step {step}: {rb_bmm!r}"
                )
            if buf_diff is None or buf_diff != 0.0:
                raise RuntimeError(
                    f"DesyncMonitor all_buffers diff != 0.0 at step {step}: {buf_diff!r}"
                )

            observed_attempts.add(attempt_start)
            if phase == "step":
                passing_step_checks.add((attempt_start, step))
                passing_any_steps.add(step)
            elif phase == "post_reload":
                passing_post_reload.add((attempt_start, step))
                passing_any_steps.add(step)
            else:
                raise RuntimeError(
                    f"Malformed metrics.desync.jsonl row at step {step}: unknown phase={phase!r}"
                )

            if step > 0:
                rec = _ensure_step(step)
                for dk, dv in row.items():
                    if dk.startswith("max_rank_diff/"):
                        fdv = _finite(dv)
                        if fdv is not None:
                            rec[dk] = fdv

        if not observed_attempts:
            raise RuntimeError(f"No valid DesyncMonitor attempts recorded in {desync_path}")
        for att_start in sorted(observed_attempts):
            if att_start > 0 and (att_start, att_start) not in passing_post_reload:
                raise RuntimeError(
                    f"DesyncMonitor missing passing post_reload receipt at resumed attempt_start_step={att_start} in {desync_path}"
                )
            # N5: exempt attempt_start_step == final_step (resuming a run already at cfg.steps)
            if att_start < final_step and (att_start, att_start + 1) not in passing_step_checks:
                raise RuntimeError(
                    f"DesyncMonitor missing passing step receipt at step={att_start + 1} "
                    f"for attempt_start_step={att_start} in {desync_path}"
                )
        if final_step not in passing_any_steps:
            raise RuntimeError(
                f"DesyncMonitor missing passing receipt at final_step={final_step} in {desync_path}"
            )

    return [by_step[s] for s in sorted(by_step)]


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.tmp.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _run_worker(worker_args: list[str]) -> int:
    """Worker shim invoked by torchrun: injects prereg_hash/slurm_job_id into wandb.init, runs train.py."""
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    if not os.environ.get("WANDB_CONFIG_PATHS", "").strip():
        os.environ.pop("WANDB_CONFIG_PATHS", None)

    try:
        import wandb

        orig_init = wandb.init

        def _v2_wandb_init(*args: Any, **kwargs: Any) -> Any:
            cfg = dict(kwargs.get("config") or {})
            prereg_hash = os.environ.get("V2_PREREG_HASH", "").strip()
            if prereg_hash:
                cfg["prereg_hash"] = prereg_hash
            slurm_job_id = os.environ.get("SLURM_JOB_ID", "unknown").strip() or "unknown"
            cfg["slurm_job_id"] = slurm_job_id
            meta_json = os.environ.get("V2_RUN_META_JSON", "").strip()
            if meta_json:
                try:
                    meta_obj = json.loads(meta_json)
                    if isinstance(meta_obj, dict):
                        for k, v in meta_obj.items():
                            if v is not None:
                                cfg[f"v2_{k}"] = v
                                cfg.setdefault(k, v)
                except Exception as exc:
                    sys.stderr.write(f"WARN: failed parsing V2_RUN_META_JSON: {exc}\n")
            kwargs["config"] = cfg
            return orig_init(*args, **kwargs)

        wandb.init = _v2_wandb_init  # type: ignore[assignment]
    except ImportError:
        pass

    train_py = str(repo_root / "train.py")
    if worker_args and worker_args[0] == "--":
        worker_args = worker_args[1:]
    sys.argv = [train_py, *worker_args]
    runpy.run_path(train_py, run_name="__main__")

    try:
        import wandb as _wandb

        if getattr(_wandb, "run", None) is not None:
            _wandb.finish()
    except Exception as exc:
        sys.stderr.write(f"WARN: wandb.finish() failed: {exc}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--_worker":
        return _run_worker(raw_argv[1:])

    parser = argparse.ArgumentParser(description="v2 sealed runner entrypoint for xllm.")
    parser.add_argument("--knob-diff-json", type=Path, required=True)
    parser.add_argument("--telemetry-out", type=Path, required=True)
    parser.add_argument("--log_wandb", required=True)
    parser.add_argument("--wandb_entity", required=True)
    parser.add_argument("--wandb_project", required=True)
    args = parser.parse_args(raw_argv)

    if args.log_wandb != "true":
        raise ValueError(f"Expected --log_wandb true, got {args.log_wandb!r}")

    knob_raw = args.knob_diff_json.read_text(encoding="utf-8")
    knob_diff = json.loads(knob_raw)
    if not isinstance(knob_diff, dict):
        raise ValueError("knob_diff.json must contain a JSON object")

    nproc = _parse_gpus_on_node()
    nnodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
    node_rank = int(os.environ.get("SLURM_NODEID", "0"))
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "0").strip() or "0"
    master_addr, master_port = _resolve_master_addr_port()

    sealed_run_dir = args.telemetry_out.resolve().parent
    run_id = sealed_run_dir.name
    dump_dir = sealed_run_dir / "train_output"
    dump_dir.mkdir(parents=True, exist_ok=True)

    knob_diff_sha256 = hashlib.sha256(knob_raw.encode("utf-8")).hexdigest()
    prereg_hash = (
        os.environ.get("V2_PREREG_HASH", "").strip()
        or os.environ.get("P3_PREREG_HASH", "").strip()
        or knob_diff_sha256
    )

    meta, train_args = resolve_train_config(
        knob_diff,
        nproc=nproc,
        nnodes=nnodes,
        dump_dir=dump_dir,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_name=f"{run_id}_j{slurm_job_id}",
        sealed_runs_root=sealed_run_dir.parent,
        current_run_id=run_id,
    )
    meta["run_id"] = run_id
    meta["wandb_project"] = args.wandb_project
    meta["knob_diff_sha256"] = knob_diff_sha256

    repo_root = Path(__file__).resolve().parents[1]
    child_env = dict(os.environ)
    child_env.pop("WANDB_CONFIG_PATHS", None)
    child_env.pop("BBQ2_DISABLE_CUSTOM_HOOKS", None)
    child_env["PYTHONPATH"] = str(repo_root)
    child_env["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "1800"
    child_env["NCCL_IB_HCA"] = "mlx5"
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    child_env["TRITON_CACHE_DIR"] = os.path.join(
        os.environ.get("TMPDIR", "/tmp"),
        f"triton-cache-{slurm_job_id}-{run_id}",
    )
    child_env["WANDB_MODE"] = "online"
    child_env["WANDB_ENTITY"] = args.wandb_entity
    child_env["WANDB_PROJECT"] = args.wandb_project
    child_env["V2_PREREG_HASH"] = prereg_hash
    child_env["V2_RUN_META_JSON"] = json.dumps(meta, sort_keys=True)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        f"--node_rank={node_rank}",
        f"--nproc_per_node={nproc}",
        f"--nnodes={nnodes}",
        f"--rdzv_endpoint={master_addr}:{master_port}",
        "--rdzv_conf=timeout=2700",
        str(Path(__file__).resolve()),
        "--_worker",
        "--",
        *train_args,
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), env=child_env, check=False)
    if proc.returncode != 0:
        return int(proc.returncode)

    if node_rank == 0:
        records = collect_telemetry_records(dump_dir, meta)
        _atomic_write_jsonl(args.telemetry_out, records)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
