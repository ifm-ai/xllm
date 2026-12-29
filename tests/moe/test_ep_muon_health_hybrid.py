"""End-to-end multi-GPU tests for EP > TP with Muon, HealthMetricCollector matrix norms, and HybridModel (Gekko MoE).

Launch on 8 GPUs:
    torchrun --nproc_per_node=8 tests/moe/test_ep_muon_health_hybrid.py
"""
import os
import shutil
import tempfile

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import FSDPModule

from tests.optim_conf import optim_conf
from xllm.config import ModelConf
import xllm.distributed.initialize as parallel_state
from xllm.distributed import (
    destroy_model_parallel,
    get_data_parallel_rank,
    get_expert_outer_group,
    get_expert_outer_world_size,
    get_hybrid_shard_data_parallel_group,
    get_model_parallel_group,
    get_model_parallel_rank,
    get_model_parallel_world_size,
    initialize_model_parallel,
)
from xllm.metrics.health import HealthMetricCollector, norm_gain_modules
from xllm.models.build import build_model_fsdp2
from xllm.modules.moe.expert import routed_expert_parameters
from xllm.optim.muon import build_muon
from xllm.utils import (
    get_model_state,
    get_sharded_optimizer_state,
    set_model_state,
    set_sharded_optimizer_state,
)


class _DummyTokenizer:
    bos_id = 1
    eos_id = 2
    pad_id = 0


class _CaptureLogger:
    def __init__(self):
        self.metrics = None
        self.dashboard = None

    def log(self, metrics, step, dashboard_metrics=None):
        self.metrics = dict(metrics)
        self.dashboard = None if dashboard_metrics is None else dict(dashboard_metrics)


def _log(msg: str) -> None:
    if dist.get_rank() == 0:
        print(msg, flush=True)


def _transformer_moe_cfg(fused_block: bool = False, layerwise_ckpt: bool = False) -> ModelConf:
    return ModelConf(
        arch="transformer",
        vocab_size=256,
        num_layers=2,
        num_dense_layers=0,
        chunk_size=16,
        model_dim=128,
        num_heads=4,
        num_kv_heads=4,
        head_dim=32,
        rope_head_dim=32,
        rope_base=10000,
        ffn_hidden_dim=256,
        swiglu=True,
        num_experts=8,
        num_activated_experts=2,
        num_shared_experts=1,
        expert_inter_dim=64,
        moe_expert_backend="sequential",
        moe_permutation_backend="torch",
        moe_router_type="topk",
        moe_router_score_func="sigmoid",
        moe_router_scaling_factor=2.5,
        moe_router_bias_update="sign",
        moe_router_bias_update_rate=1e-3,
        apply_rmsnorm=True,
        layernorm_num_groups=2,
        rmsnorm_eps=1e-6,
        causal_attn_backend=None,
        ddp_backend="fsdp2",
        fused_block=fused_block,
        layerwise_ckpt=layerwise_ckpt,
        init_mode="gaussian",
        init_std=0.02,
    )


def _hybrid_gekko_moe_cfg(layerwise_ckpt: bool = False) -> ModelConf:
    return ModelConf(
        arch="hybrid",
        efficient_attention_layer="gekko",
        vocab_size=256,
        num_layers=2,
        num_dense_layers=0,
        full_attn_layer_list="1",
        chunk_size=16,
        model_dim=128,
        num_heads=4,
        num_kv_heads=4,
        head_dim=32,
        v_head_dim=32,
        rope_head_dim=32,
        rope_base=10000,
        apply_attn_gate=True,
        attn_gate_func="softplus",
        apply_nope_in_causal_attn=True,
        causal_conv_width=4,
        causal_conv_weight_normalization=True,
        apply_conv_in_causal_attn=False,
        ffn_hidden_dim=256,
        swiglu=True,
        num_experts=8,
        num_activated_experts=2,
        num_shared_experts=1,
        expert_inter_dim=64,
        moe_expert_backend="sequential",
        moe_permutation_backend="torch",
        moe_router_type="topk",
        moe_router_score_func="sigmoid",
        moe_router_scaling_factor=2.5,
        moe_router_bias_update="sign",
        moe_router_bias_update_rate=1e-3,
        layernorm_num_groups=2,
        timenorm_num_groups=4,
        apply_rmsnorm=True,
        timenorm_eps=1e-5,
        layernorm_eps=1e-5,
        rmsnorm_eps=1e-6,
        causal_attn_backend=None,
        sca_backend="swift",
        timenorm_backend="cub",
        causal_conv_backend="triton",
        ddp_backend="fsdp2",
        fused_block=False,
        layerwise_ckpt=layerwise_ckpt,
        init_mode="gaussian",
        init_std=0.02,
    )


def _gather_global_params(model) -> dict[str, torch.Tensor]:
    """Gather all parameters into a rank-0-comparable global view (experts assembled across E_out and TP)."""
    tp = get_model_parallel_world_size()
    e_out = get_expert_outer_world_size()
    expert_ids = {id(p) for p in routed_expert_parameters(model)}
    out = {}
    for name, p in model.named_parameters():
        full = p.full_tensor().detach().float().contiguous()
        if id(p) in expert_ids:
            if e_out > 1:
                parts = [torch.empty_like(full) for _ in range(e_out)]
                dist.all_gather(parts, full, group=get_expert_outer_group())
                full = torch.cat(parts, dim=0)
            if tp > 1:
                parts = [torch.empty_like(full) for _ in range(tp)]
                dist.all_gather(parts, full, group=get_model_parallel_group())
                full = torch.cat(parts, dim=0)
        out[name] = full.cpu()
    return out


def _make_batch(dp_size: int, seq_len: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(1234 + step)
    tokens_all = torch.randint(3, 250, (dp_size, 2, seq_len + 1), generator=gen)
    dp_rank = get_data_parallel_rank()
    batch = tokens_all[dp_rank].cuda()
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


def _reset_mp() -> None:
    groups = {
        id(g): g
        for name in dir(parallel_state)
        if name.endswith("_GROUP")
        for g in [getattr(parallel_state, name)]
        if g is not None
    }
    for g in groups.values():
        dist.destroy_process_group(g)
    destroy_model_parallel()


def _run_model_steps(
    cfg: ModelConf,
    tp: int,
    cp: int,
    ep: int,
    fs: int | None,
    opt_cfg,
    steps: int = 2,
    collect_health: bool = False,
    save_ckpt_dir: str | None = None,
    load_ckpt_dir: str | None = None,
):
    _reset_mp()
    initialize_model_parallel(tp, cp, timeout=600, expert_parallel_size=ep)
    world = dist.get_world_size()
    dp = world // (tp * cp)
    torch.manual_seed(77)
    torch.cuda.manual_seed(77)
    model = build_model_fsdp2(
        cfg, dtype="fp32", fully_sharded_size=fs, fp32_reduce_scatter=True,
        reshard_after_forward=True, forward_prefetch=False, tokenizer=_DummyTokenizer(),
    )
    if ep > tp:
        for layer in model.layers:
            if hasattr(layer, "moe"):
                assert isinstance(layer.moe.experts, FSDPModule), "routed experts must be their own FSDP2 unit"
    opt = build_muon(model, opt_cfg)

    if load_ckpt_dir is not None:
        hsdp_group = get_hybrid_shard_data_parallel_group()
        tp_rank = get_model_parallel_rank()
        m_state = get_model_state(model, full_state=False, cpu_offload=True)
        dcp.load(m_state, checkpoint_id=os.path.join(load_ckpt_dir, f"model_tp{tp_rank}"), process_group=hsdp_group)
        set_model_state(model, m_state, full_state=False, cpu_offload=True)
        o_state = get_sharded_optimizer_state(model, opt, dcp=True)
        dcp.load(o_state, checkpoint_id=os.path.join(load_ckpt_dir, f"optim_tp{tp_rank}"), process_group=hsdp_group)
        set_sharded_optimizer_state(model, opt, o_state, dcp=True)

    collector = None
    cap = _CaptureLogger()
    if collect_health:
        collector = HealthMetricCollector(
            enabled=True,
            freq=1,
            num_layers=cfg.num_layers,
            enable_weight_norms=True,
            enable_gradient_norms=True,
            norm_gains=norm_gain_modules(model),
            router_stats_layers={"moe": list(range(cfg.num_layers))},
        )

    losses, grad_norms = [], []
    seq_len = cfg.chunk_size * 2 * cp
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        if collector is not None and step == 0:
            collector.begin_step(1)
        x, y = _make_batch(dp, seq_len, step)
        loss_vec, aux_loss, _ = model(
            x, multi_segments=False, targets=y, moe_router_load_balancing_type="dot", deterministic=True,
        )
        loss = loss_vec.mean()
        if aux_loss is not None:
            loss = loss + 1e-2 * aux_loss
        loss.backward()
        if collector is not None and step == 0:
            collector.record_matrix_norms(model)
            collector.record_norm_gains()
            collector.flush(cap, 1)
        gnorm = model.clip_grad_norm_(1.0)
        opt.step()
        losses.append(loss.detach().float().item())
        grad_norms.append(float(gnorm))

    if save_ckpt_dir is not None:
        hsdp_group = get_hybrid_shard_data_parallel_group()
        tp_rank = get_model_parallel_rank()
        m_state = get_model_state(model, full_state=False, cpu_offload=True)
        dcp.save(m_state, checkpoint_id=os.path.join(save_ckpt_dir, f"model_tp{tp_rank}"), process_group=hsdp_group)
        o_state = get_sharded_optimizer_state(model, opt, dcp=True)
        dcp.save(o_state, checkpoint_id=os.path.join(save_ckpt_dir, f"optim_tp{tp_rank}"), process_group=hsdp_group)
        dist.barrier()

    params = _gather_global_params(model)
    return losses, grad_norms, params, cap.metrics, cap.dashboard


def _compare_params(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor], label: str, tol: float = 3e-2):
    assert set(got) == set(ref)
    max_err = 0.0
    worst = ""
    for k in sorted(ref):
        diff = (got[k] - ref[k]).abs().max().item()
        denom = ref[k].abs().max().item() + 1e-6
        rel = diff / denom
        if rel > max_err:
            max_err = rel
            worst = k
    assert max_err < tol, f"{label}: param {worst} max rel diff {max_err:.3e} >= {tol:.3e}"
    _log(f"  OK {label}: max param rel diff = {max_err:.3e} ({worst})")


def check_ep_muon_synthetic_bitwise():
    """With identical full-rank synthetic gradients, EP > TP and EP = TP Muon steps must match tightly (zero bug in
    plane sharding, block ownership, or block/whole fan scaling)."""
    from torch.distributed.tensor import distribute_tensor
    cfg = _transformer_moe_cfg()
    for scale_shape in ("block", "whole"):
        opt_cfg = optim_conf(
            optimizer="muon", lr=1e-3, muon_lr=0.01, muon_momentum=0.95,
            weight_decay=0.01, muon_scale_shape=scale_shape,
        )
        for tp, cp, eps in ((1, 1, (2, 8)), (2, 1, (4, 8)), (2, 2, (4,))):
            def run_synth(ep):
                _reset_mp()
                initialize_model_parallel(tp, cp, timeout=600, expert_parallel_size=ep)
                torch.manual_seed(77)
                model = build_model_fsdp2(
                    cfg, dtype="fp32", fully_sharded_size=None, fp32_reduce_scatter=True,
                    reshard_after_forward=True, forward_prefetch=False, tokenizer=_DummyTokenizer(),
                )
                opt = build_muon(model, opt_cfg)
                for step in range(2):
                    for name, p in model.named_parameters():
                        # deterministic gradient from the parameter's own values: identical per expert across all EP
                        full_w = p.full_tensor().detach()
                        g_full = torch.sin(full_w * (step + 1) * 17.0) + 0.1 * torch.cos(full_w * 31.0)
                        p.grad = distribute_tensor(g_full, p.device_mesh, p.placements)
                    opt.step()
                return _gather_global_params(model)

            ref = run_synth(tp)
            for ep in eps:
                got = run_synth(ep)
                _compare_params(got, ref, f"Muon-synthetic({scale_shape}) tp={tp} cp={cp} ep={ep} vs ep={tp}", tol=1e-5)


def check_ep_muon_and_health():
    opt_cfg = optim_conf(
        optimizer="muon", lr=1e-3, muon_lr=0.01, muon_momentum=0.95,
        weight_decay=0.01, muon_scale_shape="block",
    )
    # Test TP=1 (EP=1 vs EP=2 [S_expert=4] and EP=8 [S_expert=1]), TP=2 (EP=2 vs EP=4, EP=8), TP=2 CP=2 (EP=2 vs EP=4)
    for tp, cp, eps in ((1, 1, (2, 8)), (2, 1, (4, 8)), (2, 2, (4,))):
        cfg = _transformer_moe_cfg()
        ref_losses, ref_gnorms, ref_params, ref_metrics, ref_dash = _run_model_steps(
            cfg, tp, cp, ep=tp, fs=None, opt_cfg=opt_cfg, steps=2, collect_health=True,
        )
        for ep in eps:
            got_losses, got_gnorms, got_params, got_metrics, got_dash = _run_model_steps(
                cfg, tp, cp, ep=ep, fs=None, opt_cfg=opt_cfg, steps=2, collect_health=True,
            )
            for s in range(len(ref_losses)):
                assert abs(got_losses[s] - ref_losses[s]) < 5e-4, (tp, cp, ep, s, got_losses[s], ref_losses[s])
                assert abs(got_gnorms[s] - ref_gnorms[s]) / (ref_gnorms[s] + 1e-6) < 2e-3, (
                    tp, cp, ep, s, got_gnorms[s], ref_gnorms[s]
                )
            _compare_params(got_params, ref_params, f"Muon(block) tp={tp} cp={cp} ep={ep} vs ep={tp}")
            if dist.get_rank() == 0:
                assert set(got_metrics) == set(ref_metrics), "health metric key mismatch"
                assert set(got_dash) == set(ref_dash), "dashboard metric key mismatch"
                max_w_err = max_g_err = 0.0
                for k, rv in ref_metrics.items():
                    gv = got_metrics[k]
                    rel = abs(gv - rv) / (abs(rv) + 1e-6)
                    if k.startswith("weight_norms/"):
                        max_w_err = max(max_w_err, rel)
                        assert rel < 1e-4, f"weight norm mismatch {k}: {gv} vs {rv}"
                    elif k.startswith("gradient_norms/"):
                        max_g_err = max(max_g_err, rel)
                        assert rel < 2e-3, f"grad norm mismatch {k}: {gv} vs {rv}"
                _log(f"  OK Health norms tp={tp} cp={cp} ep={ep} vs ep={tp}: "
                     f"weight rel={max_w_err:.2e}, grad rel={max_g_err:.2e}, keys={len(got_metrics)}")
            dist.barrier()

    # DCP checkpoint save at EP=4 (TP=2) -> load at EP=2 (TP=2) with Muon momentum state
    opt_cfg = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.01, muon_momentum=0.95, weight_decay=0.01)
    cfg = _transformer_moe_cfg()
    tmp_dir = [tempfile.mkdtemp(prefix="xllm_ep_muon_ckpt_") if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(tmp_dir, src=0)
    ckpt_dir = tmp_dir[0]
    try:
        # Save after 1 step at EP=4, then resume at EP=2 for 1 more step; compare against 2 continuous steps at EP=2.
        _, _, ref_2steps, _, _ = _run_model_steps(cfg, tp=2, cp=1, ep=2, fs=None, opt_cfg=opt_cfg, steps=2)
        _run_model_steps(cfg, tp=2, cp=1, ep=4, fs=None, opt_cfg=opt_cfg, steps=1, save_ckpt_dir=ckpt_dir)
        # Step 1 after loading uses step=0 batch in _run_model_steps; run step 1 explicitly via a 1-step resume check:
        _reset_mp()
        initialize_model_parallel(2, 1, timeout=600, expert_parallel_size=2)
        torch.manual_seed(999)
        model = build_model_fsdp2(
            cfg, dtype="fp32", fully_sharded_size=None, fp32_reduce_scatter=True,
            reshard_after_forward=True, forward_prefetch=False, tokenizer=_DummyTokenizer(),
        )
        opt = build_muon(model, opt_cfg)
        hsdp_group = get_hybrid_shard_data_parallel_group()
        tp_rank = get_model_parallel_rank()
        m_state = get_model_state(model, full_state=False, cpu_offload=True)
        dcp.load(m_state, checkpoint_id=os.path.join(ckpt_dir, f"model_tp{tp_rank}"), process_group=hsdp_group)
        set_model_state(model, m_state, full_state=False, cpu_offload=True)
        o_state = get_sharded_optimizer_state(model, opt, dcp=True)
        dcp.load(o_state, checkpoint_id=os.path.join(ckpt_dir, f"optim_tp{tp_rank}"), process_group=hsdp_group)
        set_sharded_optimizer_state(model, opt, o_state, dcp=True)
        # Take step 1 (matching step=1 of ref_2steps)
        opt.zero_grad(set_to_none=True)
        x, y = _make_batch(dist.get_world_size() // 2, cfg.chunk_size * 2, step=1)
        loss_vec, aux_loss, _ = model(
            x, multi_segments=False, targets=y, moe_router_load_balancing_type="dot", deterministic=True,
        )
        (loss_vec.mean() + 1e-2 * aux_loss).backward()
        model.clip_grad_norm_(1.0)
        opt.step()
        resumed_params = _gather_global_params(model)
        _compare_params(resumed_params, ref_2steps, "Muon DCP ckpt EP=4 -> EP=2 resume")
    finally:
        dist.barrier()
        if dist.get_rank() == 0:
            shutil.rmtree(ckpt_dir, ignore_errors=True)


def check_ep_hybrid_gekko():
    opt_cfg = optim_conf(optimizer="muon", lr=1e-3, muon_lr=0.01, muon_momentum=0.95, weight_decay=0.01)
    for layerwise_ckpt in (False, True):
        cfg = _hybrid_gekko_moe_cfg(layerwise_ckpt=layerwise_ckpt)
        ref_losses, ref_gnorms, ref_params, _, _ = _run_model_steps(
            cfg, tp=2, cp=1, ep=2, fs=None, opt_cfg=opt_cfg, steps=2,
        )
        got_losses, got_gnorms, got_params, _, _ = _run_model_steps(
            cfg, tp=2, cp=1, ep=4, fs=None, opt_cfg=opt_cfg, steps=2,
        )
        for s in range(len(ref_losses)):
            assert abs(got_losses[s] - ref_losses[s]) < 5e-4, (layerwise_ckpt, s, got_losses[s], ref_losses[s])
            assert abs(got_gnorms[s] - ref_gnorms[s]) / (ref_gnorms[s] + 1e-6) < 2e-3, (
                layerwise_ckpt, s, got_gnorms[s], ref_gnorms[s]
            )
        _compare_params(got_params, ref_params, f"HybridModel(Gekko MoE, ckpt={layerwise_ckpt}) tp=2 ep=4 vs ep=2")


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        check_ep_muon_synthetic_bitwise()
        check_ep_muon_and_health()
        check_ep_hybrid_gekko()
        _log("EP_MUON_HEALTH_HYBRID_OK")
    finally:
        destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
