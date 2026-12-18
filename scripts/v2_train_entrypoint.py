#!/usr/bin/env python3
"""v2 sealed runner trainer entrypoint for xllm (Dense-135M arm5 pinned base config).

Invoked by v2/pinned_trainer.py with:
  --knob-diff-json <path>
  --telemetry-out <path>
  --log_wandb true
  --wandb_entity mbzuai-llm
  --wandb_project <v2-sealed-target_id>

Maps validated knob_diff.json onto the pinned Dense-135M arm5 base config, launches
torchrun --nproc_per_node=<gpus> against this snapshot's train.py (injecting top-level
prereg_hash and slurm_job_id into W&B config), and collects FIELD_SCHEMA_V1 + #178
spectral/health/eval telemetry into --telemetry-out (JSONL).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import socket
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
DEFAULT_PER_GPU_BATCH = 16
DEFAULT_VALID_N_BATCHES = 64
DEFAULT_STEPS = 12000
DEFAULT_COOLDOWN_FRAC = 0.20
DEFAULT_ALPHA_MIN = 0.01
DEFAULT_INIT_EMBED_STD = 0.051
DEFAULT_INIT_LOGITS_STD = 0.051
DEFAULT_LR_MAT = 0.005526
DEFAULT_WD_MAT = 0.045241
DEFAULT_RO_LR = 0.004000
DEFAULT_RO_WD = 0.0


def _dense_arch_for_d_model(d_model: int) -> tuple[int, int, int, int, int]:
    """Return (d, L, H_e, h, kv) for Dense-135M (768), Dense-570M (1280), or scaled width."""
    if d_model == 768:
        return 768, 12, 2048, 6, 6
    if d_model == 1280:
        return 1280, 24, 3584, 10, 10
    h = max(1, d_model // DEFAULT_HEAD_DIM)
    kv = h
    h_e = max(256, int(round((8.0 * d_model / 3.0) / 128.0)) * 128)
    n_layers = 12
    return d_model, n_layers, h_e, h, kv


def _dense_param_count(d: int, n_layers: int, h_e: int, h: int, kv: int, vocab_size: int) -> int:
    emb_readout = 2 * vocab_size * d
    attn = d * (h * DEFAULT_HEAD_DIM) + 2 * d * (kv * DEFAULT_HEAD_DIM) + (h * DEFAULT_HEAD_DIM) * d
    ffn = 3 * d * h_e
    return emb_readout + n_layers * (attn + ffn)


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
    return 8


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
            except Exception:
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
) -> tuple[dict[str, Any], list[str]]:
    """Map validated knob_diff onto the pinned Dense-135M arm5 config and build train.py CLI argv."""
    world_size = max(1, nproc * nnodes)
    d_model = int(knob_diff.get("d_model", 768))
    d, n_layers, h_e, h, kv = _dense_arch_for_d_model(d_model)
    vocab_size = int(knob_diff.get("vocab_size", DEFAULT_VOCAB_SIZE))
    seq_len = DEFAULT_SEQ_LEN
    seed = int(knob_diff.get("seed", 1))

    # Steps (supports train_steps from ALLOWED_KNOB_SPECS, plus steps/smoke_steps aliases)
    steps_raw = knob_diff.get("train_steps", knob_diff.get("steps", knob_diff.get("smoke_steps", DEFAULT_STEPS)))
    steps = max(1, int(steps_raw))

    # Batch size: default 16/GPU (global 128 on 8 GPUs). If knob_diff['batch_size'] is global (>=64 and divisible
    # by world_size), convert to per-GPU microbatch; otherwise use directly as per-GPU microbatch.
    if "batch_size" in knob_diff:
        bs_knob = int(knob_diff["batch_size"])
        if bs_knob >= 64 and bs_knob % world_size == 0:
            per_gpu_batch = max(1, bs_knob // world_size)
        else:
            per_gpu_batch = max(1, bs_knob)
    else:
        per_gpu_batch = DEFAULT_PER_GPU_BATCH
    global_batch = per_gpu_batch * world_size

    optimizer_knob = str(knob_diff.get("optimizer", "muonw")).lower()
    xllm_optimizer = "muon" if optimizer_knob in ("muonw", "muon") else "adamw"

    schedule_knob = str(knob_diff.get("schedule", "wsd")).lower()
    if schedule_knob not in ("wsd", "cosine", "constant"):
        schedule_knob = "wsd"

    cooldown_frac = float(knob_diff.get("cooldown_frac", DEFAULT_COOLDOWN_FRAC))
    if schedule_knob == "constant":
        cooldown_frac = 0.0

    # Warmup / cooldown / eval / dump / health frequencies (matching setup.py invariants)
    if steps == DEFAULT_STEPS:
        warmup = int(knob_diff.get("warmup_steps", 240))
        cool = int(knob_diff.get("cooldown_steps", int(round(steps * cooldown_frac))))
        eval_freq = 600
        log_freq = 25
        health_log_freq = 25
        dump_freq = 9600 if steps - cool == 9600 else max(log_freq, ((steps - cool) // log_freq) * log_freq)
        if dump_freq <= 0 or dump_freq > steps:
            dump_freq = steps
        valid_n_batches = DEFAULT_VALID_N_BATCHES
    elif steps <= 100:
        # Short / 20-step smoke cadence (matches setup.py smoke_specs)
        warmup = int(knob_diff.get("warmup_steps", min(2, max(1, steps // 10))))
        cool = int(knob_diff.get("cooldown_steps", min(max(0, steps - warmup), max(1, int(round(steps * cooldown_frac))))))
        if schedule_knob == "constant":
            cool = 0
        log_freq = 1
        health_log_freq = max(1, min(10, steps // 2))
        eval_freq = steps
        dump_freq = steps
        valid_n_batches = min(DEFAULT_VALID_N_BATCHES, 16)
    else:
        warmup = int(knob_diff.get("warmup_steps", max(1, int(round(0.02 * steps)))))
        cool = int(knob_diff.get("cooldown_steps", min(max(0, steps - warmup), int(round(steps * cooldown_frac)))))
        if schedule_knob == "constant":
            cool = 0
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

    # LR & WD resolution
    lr_mat = float(knob_diff.get("lr", DEFAULT_LR_MAT))
    if "wd" in knob_diff:
        wd_mat = float(knob_diff["wd"])
    elif "tau_epoch" in knob_diff and float(knob_diff["tau_epoch"]) > 0.0:
        n_eq_target = 2.0 / float(knob_diff["tau_epoch"])
        wd_mat = n_eq_target / max(1e-12, 2.0 * lr_mat * steps)
    elif "n_eq" in knob_diff:
        wd_mat = float(knob_diff["n_eq"]) / max(1e-12, 2.0 * lr_mat * steps)
    else:
        wd_mat = DEFAULT_WD_MAT

    embed_mult = float(knob_diff.get("m_emb", math.sqrt(n_layers / 6.0)))
    n_tot_raw = _dense_param_count(d, n_layers, h_e, h, kv, vocab_size)
    d_tokens_total = global_batch * seq_len * steps
    tpp_tot = d_tokens_total / float(n_tot_raw)
    n_eq_val = 2.0 * lr_mat * wd_mat * steps
    tau_epoch_val = (2.0 / n_eq_val) if n_eq_val > 0.0 else None

    wd_mat_str = f"{wd_mat:.8g}" if wd_mat != 0.0 else "0.0"

    train_args: list[str] = [
        "--async_checkpointing", "false",
        "--batch_size", str(per_gpu_batch),
        "--cluster_check_level", "1",
        "--context_parallel_size", "1",
        "--data", DATA_MIX,
        "--dataloader.buffer_size", "16384",
        "--dataloader.packing_type", "bestfit",
        "--dcp_for_optimizer", "true",
        "--deterministic", "true",
        "--disable_workers_print", "true",
        "--dtype", "bf16",
        "--dump_dir", str(dump_dir),
        "--dump_freq", str(dump_freq),
        "--eval_freq", str(eval_freq),
        "--forward_prefetch", "false",
        "--fully_sharded_size", str(world_size),
        "--health_gradient_norms", "true",
        "--health_log_freq", str(health_log_freq),
        "--health_logits_stats", "true",
        "--health_metrics", "true",
        "--health_moe_stats", "false",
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
        "--model.ffn_hidden_dim", str(h_e),
        "--model.head_dim", str(DEFAULT_HEAD_DIM),
        "--model.hidden_dropout", "0.0",
        "--model.init_embed_std", f"{DEFAULT_INIT_EMBED_STD:.6g}",
        "--model.init_logits_std", f"{DEFAULT_INIT_LOGITS_STD:.6g}",
        "--model.init_mode", "gaussian",
        "--model.layernorm_eps", "1e-5",
        "--model.layernorm_num_groups", "1",
        "--model.layerwise_ckpt", "false",
        "--model.memory_efficient_norm", "false",
        "--model.model_dim", str(d),
        "--model.num_activated_experts", "0",
        "--model.num_experts", "0",
        "--model.num_heads", str(h),
        "--model.num_kv_heads", str(kv),
        "--model.num_layers", str(n_layers),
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
        "--optim.lr_end_ratio", f"{DEFAULT_ALPHA_MIN:.6g}",
        "--optim.optimizer", xllm_optimizer,
        "--optim.scheduler", schedule_knob,
        "--optim.warmup", str(warmup),
        "--seed", str(seed),
        "--seq_len", str(seq_len),
        "--steps", str(steps),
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

    if schedule_knob == "wsd":
        train_args.extend([
            "--optim.wsd_decay_duration_steps", str(cool),
            "--optim.wsd_decay_style", "linear",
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
            "--optim.adamw.readout.lr", f"{DEFAULT_RO_LR:.6f}",
            "--optim.adamw.readout.weight_decay", f"{DEFAULT_RO_WD:.6g}",
            "--optim.adamw.weight_decay", "0.01",
            "--optim.muon.adjust_lr", "rms_norm",
            "--optim.muon.lr", f"{lr_mat:.8g}",
            "--optim.muon.momentum", "0.90",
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

    meta: dict[str, Any] = {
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
        "m_emb": embed_mult,
        "seed": seed,
        "optimizer": optimizer_knob,
        "schedule": schedule_knob,
        "n_tot_params": n_tot_raw,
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
    """Map xllm metrics.health.jsonl keys onto FIELD_SCHEMA_V1 field names."""
    out: dict[str, Any] = {}

    w_attn_sq = 0.0
    w_mlp_sq = 0.0
    w_qkv_sq = 0.0
    w_o_sq = 0.0
    g_body_sq = 0.0
    layer_w_sq: dict[int, float] = {}
    dn_up_ratios: list[float] = []
    norm_scales: list[float] = []
    act_vals: dict[int, float] = {}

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

        m_g = re.match(r"^gradient_norms/layer_(\d+)/(attention|mlp)/([^/]+)/l2$", k)
        if m_g and m_g.group(3) != "norm":
            g_body_sq += fv * fv
            continue

        if k.startswith("weight_norms/") and k.endswith("/norm/gain_rms"):
            norm_scales.append(fv)
            continue

        m_a = re.match(r"^activation_stats/layer_(\d+)/max$", k)
        if m_a:
            act_vals[int(m_a.group(1))] = abs(fv)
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
    if w_emb is not None and w_body_sq > 0.0:
        out["emb_to_resid_norm_ratio"] = w_emb / math.sqrt(w_body_sq)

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
    if dn_up_ratios:
        out["dn_up_norm_ratio"] = sum(dn_up_ratios) / len(dn_up_ratios)

    if norm_scales:
        out["rms_norm_scale_mean"] = sum(norm_scales) / len(norm_scales)
        out["rms_norm_scale_max"] = max(norm_scales)

    if act_vals:
        ordered_acts = [act_vals[i] for i in sorted(act_vals)]
        out["act_rms_by_layer"] = ordered_acts
        out["act_rms_mean"] = sum(ordered_acts) / len(ordered_acts)
        out["act_rms_max"] = max(ordered_acts)
        if ordered_acts[0] > 0.0:
            out["res_stream_norm_ratio"] = ordered_acts[-1] / ordered_acts[0]

    return out


def _fit_power_law_slope(values: list[float]) -> float | None:
    """Log-log OLS slope -d log(y) / d log(k) over positive sorted descending spectrum."""
    pos = [v for v in values if math.isfinite(v) and v > 0.0]
    if len(pos) < 4:
        return None
    pos.sort(reverse=True)
    xs = [math.log(i + 1.0) for i in range(len(pos))]
    ys = [math.log(v) for v in pos]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return None
    slope = -sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return slope if math.isfinite(slope) else None


def _extract_dcp_spectral_metrics(ckpt_dir: Path) -> tuple[dict[str, Any], Any]:
    """Load sharded_model.tp00 + optimizer.tp00 on CPU via DCP and compute #178 spectral fields."""
    metrics: dict[str, Any] = {}
    readout_vec = None
    try:
        import torch
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata
    except Exception:
        return metrics, readout_vec

    def _load_dcp_dir(dpath: Path) -> dict[str, Any]:
        if not dpath.is_dir() or not (dpath / ".metadata").is_file():
            return {}
        reader = dcp.FileSystemReader(str(dpath))
        meta = reader.read_metadata()
        state: dict[str, Any] = {}
        for fqn, item in meta.state_dict_metadata.items():
            if isinstance(item, TensorStorageMetadata):
                state[fqn] = torch.empty(item.size, dtype=item.properties.dtype, device="cpu")
        if not state:
            return {}
        dcp.load(state, storage_reader=reader, no_dist=True)
        return state

    model_sd = _load_dcp_dir(ckpt_dir / "sharded_model.tp00")
    optim_sd = _load_dcp_dir(ckpt_dir / "optimizer.tp00")
    if not model_sd:
        return metrics, readout_vec

    # Compute exact weight Frobenius norms and readout vector
    w_norms_sq: dict[str, float] = {}
    w_body_sq = 0.0
    w_head_sq = 0.0
    w_emb_sq = 0.0
    for fqn, tensor in model_sd.items():
        if not hasattr(tensor, "float"):
            continue
        t = tensor.float()
        nsq = float((t * t).sum().item())
        if not math.isfinite(nsq):
            continue
        w_norms_sq[fqn] = nsq
        if "layers." in fqn and t.ndim == 2 and "norm" not in fqn:
            w_body_sq += nsq
        elif "output.weight" in fqn or fqn.endswith("output.output.weight"):
            w_head_sq += nsq
            readout_vec = t.reshape(-1).clone()
        elif "tok_embeddings" in fqn or "embed.weight" in fqn:
            w_emb_sq += nsq

    if w_body_sq > 0.0:
        metrics["w_body_frob"] = math.sqrt(w_body_sq)
    if w_head_sq > 0.0:
        metrics["w_head_frob"] = math.sqrt(w_head_sq)
    if w_emb_sq > 0.0:
        metrics["w_emb_frob"] = math.sqrt(w_emb_sq)

    if optim_sd:
        h_tr = 0.0
        h_lmax = 0.0
        fisher_tr = 0.0
        mom_sq_svs: list[float] = []
        head_diag_fisher: list[float] = []

        for fqn, tensor in optim_sd.items():
            if not hasattr(tensor, "float"):
                continue
            if fqn.endswith(".momentum"):
                # Match corresponding parameter key
                param_key = fqn[:-len(".momentum")]
                if param_key.startswith("state."):
                    param_key = param_key[len("state."):]
                w_sq = w_norms_sq.get(param_key)
                if w_sq is None:
                    for k_cand, v_cand in w_norms_sq.items():
                        if k_cand.endswith(param_key) or param_key.endswith(k_cand):
                            w_sq = v_cand
                            break
                m_t = tensor.float()
                m_sq = float((m_t * m_t).sum().item())
                if w_sq is not None and math.isfinite(m_sq):
                    h_tr += w_sq * m_sq
                    mean_sq = m_sq / max(1, m_t.numel())
                    if mean_sq > h_lmax:
                        h_lmax = mean_sq
                    if m_t.ndim == 2 and min(m_t.shape) <= 2048 and len(mom_sq_svs) < 256:
                        try:
                            svs = torch.linalg.svdvals(m_t)
                            top = (svs[:32] ** 2).tolist()
                            mom_sq_svs.extend(float(x) for x in top if math.isfinite(float(x)) and x > 0.0)
                        except Exception:
                            pass
            elif fqn.endswith(".exp_avg_sq"):
                f_t = tensor.float()
                f_sum = float(f_t.clamp_min(0.0).sum().item())
                if math.isfinite(f_sum):
                    fisher_tr += f_sum
                if ("output" in fqn) and not head_diag_fisher:
                    flat = f_t.reshape(-1)
                    k_top = min(256, flat.numel())
                    if k_top > 0:
                        vals = torch.topk(flat, k_top).values.tolist()
                        head_diag_fisher = [float(x) for x in vals if math.isfinite(float(x)) and x > 0.0]

        if h_tr > 0.0 and math.isfinite(h_tr):
            metrics["hessian_trace"] = h_tr
        if h_lmax > 0.0 and math.isfinite(h_lmax):
            metrics["hessian_lambda_max"] = h_lmax
        if fisher_tr >= 0.0 and math.isfinite(fisher_tr):
            metrics["fisher_trace"] = fisher_tr
        m_slope = _fit_power_law_slope(mom_sq_svs)
        if m_slope is not None:
            metrics["fisher_spectral_slope"] = m_slope
        h_slope = _fit_power_law_slope(head_diag_fisher)
        if h_slope is not None:
            metrics["hessian_spectral_slope"] = h_slope
        metrics.setdefault("grad_noise_scale", 0.0)

    return metrics, readout_vec


def collect_telemetry_records(dump_dir: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect FIELD_SCHEMA_V1 + #178 spectral/health + sealed loss/eval records from dump_dir."""
    train_rows = _read_jsonl(dump_dir / "metrics.train.jsonl")
    optim_rows = _read_jsonl(dump_dir / "metrics.optim.jsonl")
    health_rows = _read_jsonl(dump_dir / "metrics.health.jsonl")
    eval_rows = _read_jsonl(dump_dir / "metrics.eval.jsonl")

    by_step: dict[int, dict[str, Any]] = {}

    def _ensure_step(step: int) -> dict[str, Any]:
        rec = by_step.get(step)
        if rec is None:
            rec = {
                "step": int(step),
                "tokens_seen": int(step) * int(meta["batch_size"]) * int(meta["seq_len"]),
                "lr": float(meta["lr"]),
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

    # Extract #178 spectral/curvature metrics from saved DCP checkpoints
    ckpt_root = dump_dir / "checkpoints"
    if ckpt_root.is_dir():
        ckpt_dirs = sorted(
            [p for p in ckpt_root.iterdir() if p.is_dir() and re.match(r"^checkpoint_\d+$", p.name)],
            key=lambda p: int(p.name.split("_")[1]),
        )
        first_ro_vec = None
        for ckpt_dir in ckpt_dirs:
            step = int(ckpt_dir.name.split("_")[1])
            spec_metrics, ro_vec = _extract_dcp_spectral_metrics(ckpt_dir)
            if ro_vec is not None:
                if first_ro_vec is None:
                    first_ro_vec = ro_vec
                    spec_metrics.setdefault("readout_angular_drift", 0.0)
                else:
                    try:
                        import torch
                        cos_sim = float(
                            torch.nn.functional.cosine_similarity(
                                first_ro_vec.unsqueeze(0), ro_vec.unsqueeze(0)
                            ).item()
                        )
                        drift = max(0.0, 1.0 - max(-1.0, min(1.0, cos_sim)))
                        if math.isfinite(drift):
                            spec_metrics["readout_angular_drift"] = drift
                    except Exception:
                        pass
            if spec_metrics:
                rec = _ensure_step(step)
                rec.update(spec_metrics)

    if not by_step:
        _ensure_step(int(meta["steps"]))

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

    # Never allow empty WANDB_CONFIG_PATHS to crash wandb pydantic Settings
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
                                cfg.setdefault(k, v)
                except Exception:
                    pass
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
    except Exception:
        pass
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

    prereg_hash = (
        os.environ.get("V2_PREREG_HASH", "").strip()
        or os.environ.get("P3_PREREG_HASH", "").strip()
        or hashlib.sha256(knob_raw.encode("utf-8")).hexdigest()
    )

    meta, train_args = resolve_train_config(
        knob_diff,
        nproc=nproc,
        nnodes=nnodes,
        dump_dir=dump_dir,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_name=f"{run_id}_j{slurm_job_id}",
    )
    meta["run_id"] = run_id
    meta["wandb_project"] = args.wandb_project

    repo_root = Path(__file__).resolve().parents[1]
    child_env = dict(os.environ)
    child_env.pop("WANDB_CONFIG_PATHS", None)
    child_env["PYTHONPATH"] = str(repo_root)
    child_env["TORCH_NCCL_HEARTBEAT_TIMEOUT_TIMEOUT"] = "600"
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
